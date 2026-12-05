"""Read four frozen JEPA token vectors through learned digit embedding slots."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch.nn.functional import normalize

from .exact_codes import FIELD, ROOT, UNKNOWN, read_rows, scored, sha256, write_archive, write_json
from .latent_store import LatentStore
from .models import Encoder
from .reader import MARK, MAX_NEW, Reader, checkpoint_identity
from .view_search import render


def ingest(encoder, records, batch_size):
    """Expose digit boundaries at ingestion and gather the four contextual states."""
    encoded = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        prefix = [f"The access code of unit {r['subject']} is " for r in batch]
        text = [begin + " ".join(record["value"]) + "." for begin, record in zip(prefix, batch, strict=True)]
        tokens = encoder.tokenizer(text, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offsets = tokens.pop("offset_mapping").tolist()
        gather = []
        for begin, positions in zip(prefix, offsets, strict=True):
            token_by_offset = {tuple(span): index for index, span in enumerate(positions)}
            gather.append([token_by_offset[(pos, pos + 1)] for pos in range(len(begin), len(begin) + 8, 2)])
        with torch.inference_mode():
            hidden = encoder.model(**tokens.to(encoder.device)).last_hidden_state
            index = torch.tensor(gather, device=encoder.device)
            states = hidden[torch.arange(len(batch), device=encoder.device)[:, None], index]
        encoded.append(states.cpu().to(torch.bfloat16))
    return torch.cat(encoded).float()


def fit_ridge(vectors, labels, embeddings):
    x = vectors.flatten(0, 1).double()
    y = embeddings[torch.tensor(labels, dtype=torch.long)].double()
    mx, my = x.mean(dim=0), y.mean(dim=0)
    x, y = x - mx, y - my
    gram = x.T @ x
    # Regularize at one tenth of the average coordinate energy in the fit data.
    penalty = 0.1 * gram.diag().mean()
    gram.diagonal().add_(penalty)
    weight = torch.linalg.solve(gram, x.T @ y)
    return weight.float(), (my - mx @ weight).float(), float(penalty)


def prompt_parts(reader, subject, question):
    evidence = f"The access code of unit {subject} is {MARK}."
    prompt = reader.tokenizer.apply_chat_template(
        [{"role": "user", "content": (
            f"Evidence: {evidence}\nQuestion: {question}\n"
            "Reply with only the exact answer from the evidence. "
            "Do not add punctuation or explanation."
        )}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    before, after = prompt.split(MARK)
    encode = reader.tokenizer.encode
    return encode(before, add_special_tokens=False), encode(after, add_special_tokens=False)


@torch.inference_mode()
def generate_slots(reader, requests, slots, batch_size):
    records = []
    for start in range(0, len(requests), batch_size):
        batch = requests[start:start + batch_size]
        pieces = [prompt_parts(reader, r["evidence_subject"], r["question"]) for r in batch]
        lengths = [len(pre) + 4 + len(post) for pre, post in pieces]
        width = max(lengths)
        ids = torch.full((len(batch), width), reader.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        positions = []
        for i, ((pre, post), length) in enumerate(zip(pieces, lengths, strict=True)):
            begin = width - length
            end_pre = begin + len(pre)
            ids[i, begin:end_pre] = torch.tensor(pre)
            ids[i, end_pre + 4:] = torch.tensor(post)
            mask[i, begin:] = 1
            positions.append([end_pre + j for j in range(4)])
        embed = reader.embeddings(ids.to(reader.device))
        embed[torch.arange(len(batch), device=reader.device)[:, None],
              torch.tensor(positions, device=reader.device)] = slots[start:start + len(batch)].to(embed)
        ids = reader.decoder.generate(
            inputs_embeds=embed, attention_mask=mask.to(reader.device), do_sample=False,
            max_new_tokens=MAX_NEW, use_cache=True, pad_token_id=reader.pad,
        )
        for sequence in ids.tolist():
            stop = next((i for i, token in enumerate(sequence) if token in reader.stops), None)
            records.append({
                "completion": reader.tokenizer.decode(sequence[:stop], skip_special_tokens=False),
                "generated_ids": sequence, "truncated": stop is None and len(sequence) == MAX_NEW,
            })
    return records


def fresh_records(plan):
    records, requests = [], []
    for row in plan:
        subject = row["subject"]
        for operation in ("write", "replace"):
            value = row[operation]
            event = f"{subject}/{operation}"
            records.append({"id": event, "subject": subject, "value": value})
            requests.append({"id": event, "event_id": event, "panel": "fresh", "answer": value,
                             "cohort": operation, "evidence_subject": subject,
                             "question": f"Which access code is recorded for unit {subject}?"})
    # Hold the subject fixed while exchanging the final positions of 0739.
    subject = plan[0]["subject"]
    value = "0793"
    records.append({"id": "literal-contrast", "subject": subject, "value": value})
    requests.append({"id": "literal-contrast", "event_id": "literal-contrast", "panel": "fresh",
                     "answer": value, "cohort": "literal-contrast", "evidence_subject": subject,
                     "question": f"Which access code is recorded for unit {subject}?"})
    return records, requests


def stream_records(source):
    events = {r["event_id"]: r for r in read_rows(source / "events.jsonl.gz")}
    accepted = {r["id"]: r["accepted_id"] for r in read_rows(source / "ranked.jsonl.gz")}
    records, present, missing = {}, [], []
    for row in read_rows(source / "questions.jsonl.gz"):
        if row["field"] != FIELD:
            continue
        event_id = accepted[row["id"]]
        request = {"id": row["id"], "event_id": event_id, "panel": "stream", "answer": row["answer"],
                   "cohort": row["cohort"], "question": row["text"]}
        if event_id is None:
            missing.append(request)
            continue
        event = events[event_id]
        records[event_id] = {"id": event_id, "subject": event["subject"], "value": event["value"]}
        present.append({**request, "evidence_subject": event["subject"]})
    return list(records.values()), present, missing


def generate_and_score(reader, requests, slots, batch_size, condition):
    # The generator receives no scoring labels or ingested digit strings.
    prompts = [{k: row[k] for k in ("question", "evidence_subject")} for row in requests]
    outputs = generate_slots(reader, prompts, slots, batch_size)
    rows = []
    for row, output in zip(requests, outputs, strict=True):
        completion = output.pop("completion")
        rows.append(scored(row, condition, completion, **output))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/exact_codes")
    parser.add_argument("--stream", type=Path, default=ROOT / "results/frozen_stream")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()
    e2_path = ROOT / "results/e2/facts.jsonl"
    plan_path = args.out / "fresh-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bootstrap = [r for r in read_rows(e2_path) if r["family"] == "code" and r["split"] == "bootstrap"]
    training = [{"id": row["id"], "subject": row["subject"], "value": row["answer"]} for row in bootstrap]
    fresh, fresh_requests = fresh_records(plan)
    stream, stream_requests, missing = stream_records(args.stream)
    assert not {r["value"] for r in training} & {r["value"] for r in fresh + stream}
    assert not {r["subject"] for r in training} & {r["subject"] for r in fresh + stream}
    encoder = Encoder("jepa", args.device)
    train_features = ingest(encoder, training, args.batch_size)
    features = ingest(encoder, fresh + stream, args.batch_size)
    del encoder
    with LatentStore(args.db) as store:
        store.write("jepa/digit-position", [r["id"] for r in fresh + stream], features.flatten(1))
    with LatentStore(args.db) as store:
        fresh_features = store.read("jepa/digit-position", [r["event_id"] for r in fresh_requests]).float()
        stream_features = store.read("jepa/digit-position", [r["event_id"] for r in stream_requests]).float()
    print("Stored and reopened all evaluation position vectors", flush=True)
    reader = Reader(args.device)
    if args.device == "cpu":
        reader.decoder.to(torch.bfloat16)
        reader.dtype = torch.bfloat16
    digit_ids = [reader.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(token) == 1 for token in digit_ids)
    with torch.inference_mode():
        prototypes = reader.embeddings(torch.tensor(digit_ids, device=reader.device).flatten()).float().cpu()
    # Check that the four-slot tokenization is the same as the canonical literal form.
    for row in fresh_requests:
        prefix, suffix = prompt_parts(reader, row["evidence_subject"], row["question"])
        literal = {"statement": render("canonical", row["evidence_subject"], FIELD, row["answer"]),
                   "question": row["question"]}
        full, _suffix, _labels = reader.parts(literal, "text", False)
        assert prefix + [digit_ids[int(d)][0] for d in row["answer"]] + suffix == full
    weight, offset, penalty = fit_ridge(
        train_features, [int(digit) for record in training for digit in record["value"]], prototypes,
    )
    results = []
    for panel, requests, data in (("fresh", fresh_requests, fresh_features),
                                   ("stream", stream_requests, stream_features)):
        slots = data.reshape(len(requests), 4, -1) @ weight + offset
        near = (normalize(slots, dim=-1) @ normalize(prototypes, dim=-1).T).argmax(dim=-1)
        for condition, source in (
            ("learned-ridge", slots),
            ("nearest-digit-embedding", prototypes[near]),
            ("swap-final-two", slots[:, [0, 1, 3, 2]]),
            ("zero-slots", torch.zeros_like(slots)),
        ):
            results.extend(generate_and_score(reader, requests, source, args.batch_size, condition))
            print(f"{panel}: {condition} complete", flush=True)
    missing_outputs = reader.generate([{"question": row["question"]} for row in missing],
                                      "empty", batch_size=args.batch_size)
    for row, output in zip(missing, missing_outputs, strict=True):
        results.append(scored(row, "empty-evidence", output["completion"],
                              generated_ids=output["generated_ids"], truncated=output["truncated"]))
    counts = {}
    for row in results:
        stratum = "missing" if row["answer"] == UNKNOWN else "leading-zero" if row["answer"][0] == "0" else "other"
        for key in (f"{row['panel']}/{row['condition']}", f"{row['panel']}/{row['condition']}/{stratum}"):
            counter = counts.setdefault(key, Counter())
            counter.update(n=1, correct=row["correct"])
    write_archive(args.out / "learned-slot-predictions.jsonl.gz", results)
    write_json(args.out / "learned-slot-report.json", {
        "command": ["python", "-m", "pcl.learned_codes", "--device", args.device, "--batch-size", args.batch_size],
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch": torch.__version__, "decoder_dtype": str(reader.dtype), "checkpoints": {arm: checkpoint_identity(arm) for arm in ("jepa", "qwen")},
        "implementation_sha256": sha256(Path(__file__)),
        "input_sha256": {name: sha256(path) for name, path in {
            "e2": e2_path, "fresh_plan": plan_path,
            **{name: args.stream / f"{name}.jsonl.gz" for name in ("events", "questions", "ranked")},
        }.items()},
        "bootstrap_codes": len(training), "ridge_penalty": penalty, "seconds": time.monotonic() - started,
        "payload_dimension": 4 * features.shape[-1], "payload_bytes_bfloat16": 8 * features.shape[-1],
        "counts": counts,
    })


if __name__ == "__main__":
    main()
