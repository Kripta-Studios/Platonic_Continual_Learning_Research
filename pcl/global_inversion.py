"""Exhaustive zero-padded code recovery for the pinned synthetic stream only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from .frozen_stream import payload_digest, sentence, write_rows
from .latent_store import LatentStore
from .models import Encoder
from .reader import Projector, Reader, checkpoint_identity, digest, write_json
from .stream import Event
from .view_search import render

SOURCE = Path("results/frozen_stream")
SOURCE_DB = Path("runs/frozen-stream-88022/memory.sqlite")
WORK = Path("runs/global-inversion")
OUT = Path("results/global_inversion")
DERIVED_DB = WORK / "derived-targets.sqlite"
FIXTURE_SUBJECT = "device-fix-a71c"
FIXTURE_CODES = ("0739", "0793")
CODES = tuple(f"{value:04d}" for value in range(10000))
MPNET = "mpnet/native"
JEPA = "jepa/canonical"
VALUE_FIRST = "jepa/value_first"
LANES = (MPNET, JEPA, VALUE_FIRST)
ARCHIVE_SHA = {
    "events.jsonl.gz": "1006eb9f61d9068c439c288a41a3a355562fe06bce16826495bba026fb8319f4",
    "predictions.jsonl.gz": "e361a793a6e51fa140276ebacaa01110f4b29482ff46f3acbe8722bf1328f726",
    "questions.jsonl.gz": "4803f752aefebf5d1ed9974c8a69b831d518042e08bee7facf8b03d4dee9e459",
    "ranked.jsonl.gz": "891040d5c3357078361542cb71fb7158c8925f799baa6ca1a963dd7b16529b71",
}
ARCHIVE_PAYLOAD_SHA = {
    MPNET: "b14df0316e5461634dfcf0999469488c923d205d20cbd6783fbf403b4efe609d",
    VALUE_FIRST: "072f85236ef52818563c3bc30838cb37386e858331dfc7f233613867ede918d1",
}


def read_archive(name):
    file = SOURCE / name
    if digest(file) != ARCHIVE_SHA[name]:
        raise ValueError(f"Synthetic source archive failed digest check: {name}")
    with gzip.open(file, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def load_targets():
    events = {row["event_id"]: Event(**row) for row in read_archive("events.jsonl.gz")}
    ranking = {row["id"]: row for row in read_archive("ranked.jsonl.gz")}
    rows = [row for row in read_archive("questions.jsonl.gz") if row["field"] == "access code"
            and row["evidence_id"] is not None]
    assert len(rows) == 200 and len({row["subject"] for row in rows}) == 152
    post = []
    for row in rows:
        rank = ranking[row["id"]]
        assert rank["accepted_id"] == row["evidence_id"]
        event = events[row["evidence_id"]]
        assert (event.subject, event.value) == (row["subject"], row["answer"])
        if rank["encoder"] == VALUE_FIRST:
            post.append(row)
    assert len(post) == 40
    return events, {MPNET: rows, JEPA: rows, VALUE_FIRST: post}


def bounded_targets(inputs):
    """Select twelve subjects from the verified archive before computing any scores."""
    groups = defaultdict(list)
    for row in inputs[MPNET]:
        groups[row["subject"]].append(row)
    post = defaultdict(list)
    for row in inputs[VALUE_FIRST]:
        post[row["subject"]].append(row)
    leading = lambda rows: any(row["answer"].startswith("0") for row in rows)
    chosen = {}

    def pick(label, eligible, count):
        names = sorted((name for name in eligible if name not in chosen),
                       key=lambda name: (not leading(eligible[name]), name))
        assert len(names) >= count
        chosen.update((name, label) for name in names[:count])

    pick("value-first-leading-zero", {s: rows for s, rows in post.items() if leading(rows)}, 2)
    pick("value-first-other", {s: rows for s, rows in post.items() if not leading(rows)}, 2)
    pick("multiple-written-versions", {s: rows for s, rows in groups.items()
                                       if s not in post and len({r["evidence_id"] for r in rows}) > 1}, 4)
    pick("other-canonical", {s: rows for s, rows in groups.items() if s not in post}, 4)
    return {lane: [row for row in rows if row["subject"] in chosen] for lane, rows in inputs.items()}, chosen


def candidate_statement(lane, subject, code):
    return render("value_first" if lane == VALUE_FIRST else "canonical", subject, "access code", code)


def fixture_rows():
    return [{"id": f"pair-{code}", "evidence_id": f"pair-{code}", "answer": code,
             "subject": FIXTURE_SUBJECT, "field": "access code", "cohort": "transposition-fixture",
             "text": f"Which access code is recorded for unit {FIXTURE_SUBJECT}?"} for code in FIXTURE_CODES]


def read_vectors(lane, rows):
    ids = [row["evidence_id"] for row in rows]
    fixture = rows[0]["subject"] == FIXTURE_SUBJECT
    if fixture or lane == JEPA:
        path, version = DERIVED_DB, "mpnet/canonical" if lane == MPNET else lane
    else:
        path, version = SOURCE_DB, lane
    with LatentStore(path) as database:
        return database.read(version, ids)


def prepare_targets(encoder, lane, rows, events, batch):
    if lane == VALUE_FIRST:
        return
    version = "mpnet/canonical" if lane == MPNET else lane
    unique = {row["evidence_id"]: row for row in rows} if lane == JEPA else {}
    unique.update({row["evidence_id"]: row for row in fixture_rows()})
    with LatentStore(DERIVED_DB) as database:
        written = {event_id for event_id, in database.db.execute(
            "SELECT event FROM vectors WHERE version=?", (version,))}
        new = [event_id for event_id in unique if event_id not in written]
        if new:
            expected = [sentence(events[event_id]) if event_id in events else
                        candidate_statement(lane, FIXTURE_SUBJECT, unique[event_id]["answer"])
                        for event_id in new]
            database.write(version, new, encoder.encode(expected, batch))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def bank(encoder, lane, subject, targets, batch):
    """Use Encoder pooling in device batches without repeatedly copying full vectors to CPU."""
    device = torch.device(encoder.device)
    queries = normalize(targets.float().to(device))
    statements = [candidate_statement(lane, subject, code) for code in CODES]
    synchronize(device)
    started = time.perf_counter()
    tokens = encoder.tokenizer(statements, return_tensors="pt", padding=True, truncation=False)
    assert tokens.input_ids.shape[1] <= 64
    scores = []
    stored = []
    for start in range(0, len(CODES), batch):
        inputs = {key: value[start:start + batch].to(device) for key, value in tokens.items()}
        hidden = encoder.model(**inputs).last_hidden_state
        if lane == MPNET:
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = normalize((hidden * mask).sum(1) / mask.sum(1))
        else:
            pooled = hidden[:, 0]
        # Match the vector store resolution, then calculate cosine in float32.
        quantized = pooled.to(torch.bfloat16)
        stored.append(quantized.view(torch.int16).cpu().numpy())
        candidates = normalize(quantized.float())
        scores.append(queries @ candidates.T)
    score_matrix = torch.cat(scores, dim=1).cpu().numpy()
    synchronize(device)
    seconds = time.perf_counter() - started
    keys = [row.tobytes() for chunk in stored for row in chunk]
    sizes = Counter(keys)
    same_bytes = [sizes[row.numpy().tobytes()] for row in targets.contiguous().view(torch.int16)]
    return score_matrix, seconds, same_bytes, len(sizes), sum(size > 1 for size in sizes.values())


def contest(scores, gold):
    """Finalize the unlabeled prediction and only then consult the gold value."""
    top = int(scores.argmax())
    top_score = float(scores[top])
    alternatives = scores.copy()
    alternatives[top] = -np.inf
    runner_up = int(alternatives.argmax())
    selected = CODES[top]
    gold_idx = int(gold)
    gold_score = float(scores[gold_idx])
    greater = int((scores > gold_score).sum())
    tied_before = int((scores[:gold_idx] == gold_score).sum())
    return {"prediction": selected, "exact": selected == gold, "score": top_score,
            "runner_up": CODES[runner_up], "runner_up_score": float(scores[runner_up]),
            "top_margin": top_score - float(scores[runner_up]),
            "top_ties": int((scores == top_score).sum()), "gold_score": gold_score,
            "gold_rank_lexicographic": 1 + greater + tied_before,
            "gold_ties": int((scores == gold_score).sum()), "hypotheses": len(CODES)}


def bank_file(lane, subject):
    return WORK / "banks" / (lane.replace("/", "-") + "__" + subject + ".npz")


def recover_lane(encoder, lane, rows, batch):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(row)
    predictions, costs = [], []
    for bank_number, (subject, queries) in enumerate(grouped.items(), 1):
        unique = list({row["evidence_id"]: row for row in queries}.values())
        ids = [row["evidence_id"] for row in unique]
        file = bank_file(lane, subject)
        if file.exists():
            with np.load(file, allow_pickle=False) as archive:
                assert archive["ids"].tolist() == ids
                score_matrix = archive["scores"]
                seconds = float(archive["seconds"].item())
                same_bytes = archive["same_bytes"].tolist()
                distinct = int(archive["distinct"].item())
                collisions = int(archive["collisions"].item())
        else:
            targets = read_vectors(lane, unique)
            score_matrix, seconds, same_bytes, distinct, collisions = bank(encoder, lane, subject, targets, batch)
            temp = file.with_suffix(".pending")
            with temp.open("wb") as target:
                np.savez(target, ids=ids, scores=score_matrix, seconds=seconds, same_bytes=same_bytes,
                         distinct=distinct, collisions=collisions)
            temp.replace(file)
        assert score_matrix.shape == (len(ids), len(CODES)) and np.isfinite(score_matrix).all()
        scores = dict(zip(ids, score_matrix, strict=True))
        byte_matches = dict(zip(ids, same_bytes, strict=True))
        for query in queries:
            predictions.append({"lane": lane, "query_id": query["id"], "evidence_id": query["evidence_id"],
                                "subject": subject, "cohort": query["cohort"], "cutoff": query.get("cutoff"),
                                "answer": query["answer"], "candidate_byte_matches": byte_matches[query["evidence_id"]],
                                **contest(scores[query["evidence_id"]], query["answer"])})
        costs.append({"subject": subject, "queries": len(queries), "targets": len(ids),
                      "hypotheses_encoded": len(CODES), "seconds": seconds,
                      "fixture": subject == FIXTURE_SUBJECT, "distinct_bf16": distinct,
                      "bf16_collision_groups": collisions})
        if bank_number == 1 or bank_number % 10 == 0 or bank_number == len(grouped):
            recent = sum(row["seconds"] for row in costs)
            print(f"{lane} {bank_number}/{len(grouped)} banks, {recent:.1f} cumulative bank seconds", flush=True)
    return predictions, costs


def attached_decodes(rows, lane, reader, projector, device, batch):
    rows_by_subject = defaultdict(list)
    for row in rows:
        rows_by_subject[row["subject"] == FIXTURE_SUBJECT].append(row)
    output = {}
    seconds = 0.0
    for group in rows_by_subject.values():
        vectors = read_vectors(lane, group).float().to(device)
        prompts = [{"question": row["text"]} for row in group]
        synchronize(torch.device(device))
        started = time.perf_counter()
        generated = reader.generate(prompts, "latent", projector, vectors, batch)
        synchronize(torch.device(device))
        if group[0]["subject"] != FIXTURE_SUBJECT:
            seconds += time.perf_counter() - started
        output.update({row["id"]: raw for row, raw in zip(group, generated, strict=True)})
    return output, seconds


def primary_counts(rows):
    metrics = {}
    for row in rows:
        subsets = ["all", row["cohort"]]
        if row["answer"].startswith("0"):
            subsets.append("leading-zero")
        for selection in subsets:
            count = metrics.setdefault(selection, Counter())
            score = row["reader"]["completion"].strip()
            count.update(n=1, vector_exact=row["exact"], qwen_exact=score == row["answer"],
                         top_tie=row["top_ties"] > 1, gold_top_5=row["gold_rank_lexicographic"] <= 5,
                         leading_zero=row["answer"].startswith("0"))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "banks").mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE_DB.is_file():
        parser.error("Recreate the frozen-stream SQLite store with the documented work directory.")
    if (OUT / "report.json").is_file():
        parser.error("The published inversion report already exists.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    with LatentStore(SOURCE_DB) as source:
        assert {lane: payload_digest(source, lane) for lane in ARCHIVE_PAYLOAD_SHA} == ARCHIVE_PAYLOAD_SHA
    events, all_inputs = load_targets()
    inputs, cohort = bounded_targets(all_inputs)
    write_json(OUT / "cohort.json", {"subjects": cohort, "query_ids": {lane: [row["id"] for row in rows]
                                                                      for lane, rows in inputs.items()}})
    results, costs = {}, {}
    repeated = {}
    for lane in LANES:
        encoder = Encoder(lane.split("/")[0], args.device)
        prepare_targets(encoder, lane, inputs[lane], events, args.batch)
        unique = list({row["evidence_id"]: row for row in inputs[lane]}.values())
        statements = [candidate_statement(lane, row["subject"], row["answer"]) for row in unique]
        together = encoder.encode(statements, args.batch).to(torch.bfloat16)
        alone = torch.cat([encoder.encode([statement]) for statement in statements]).to(torch.bfloat16)
        archived = read_vectors(lane, unique)
        repeated[lane] = {"n": len(unique), "exact_same_statement_across_batches": int((alone == together).all(1).sum()),
                          "exact_repeated_to_stored": int((archived == together).all(1).sum()),
                          "max_abs_across_batches": float((alone.float() - together.float()).abs().max())}
        rows = inputs[lane] + fixture_rows() if lane != VALUE_FIRST else inputs[lane]
        results[lane], costs[lane] = recover_lane(encoder, lane, rows, args.batch)
        write_rows(WORK / (lane.replace("/", "-") + "-predictions.jsonl.gz"), results[lane])
        del encoder
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    reader = Reader(args.device)
    before = reader.fingerprint()
    archive = {(row["condition"], row["question_id"]): row for row in read_archive("predictions.jsonl.gz")}
    projectors, hashes = {}, {}
    for name in ("mpnet", "jepa"):
        path = Path("results/e2") / f"{name}-projector.pt"
        projector = Projector(768, reader.embeddings.embedding_dim).to(args.device)
        projector.load_checkpoint(path)
        projectors[name] = projector.eval().requires_grad_(False)
        hashes[name] = digest(path)
    counts, fixtures, decode_times = {}, {}, {}
    for lane, predictions in results.items():
        name = lane.split("/")[0]
        qwen_rows = inputs[lane]
        if lane != VALUE_FIRST:
            qwen_rows = qwen_rows + fixture_rows()
        generations, seconds = attached_decodes(qwen_rows, lane, reader, projectors[name], args.device, 32)
        decode_times[lane] = {"seconds": seconds, "batch": 32, "n": len(inputs[lane])}
        if lane == MPNET:
            decode_times[lane]["archived_completion_matches"] = sum(
                generations[row["id"]]["completion"] == archive["native", row["id"]]["completion"]
                for row in inputs[lane])
            decode_times[lane]["archived_token_matches"] = sum(
                generations[row["id"]]["generated_ids"] == archive["native", row["id"]]["generated_ids"]
                for row in inputs[lane])
        for row in predictions:
            query_id = row["query_id"]
            answer = generations[query_id]
            row["reader"] = {key: answer[key] for key in ("completion", "generated_ids", "truncated")}
            row["reader"]["source"] = f"{name} E2 projector"
            if lane == VALUE_FIRST:
                row["original_stream_reader"] = {condition: archive[condition, query_id]["completion"]
                                                 for condition in ("mixed-unaligned", "mixed-aligned")}
        fixtures[lane] = [row for row in predictions if row["subject"] == FIXTURE_SUBJECT]
        counts[lane] = primary_counts([row for row in predictions if row["subject"] != FIXTURE_SUBJECT])
        write_rows(OUT / (lane.replace("/", "-") + ".jsonl.gz"), predictions)
    assert before == reader.fingerprint()
    write_rows(OUT / "costs.jsonl.gz", [{"lane": lane, **row} for lane, rows in costs.items() for row in rows])
    write_json(OUT / "report.json", {
        "counts": counts, "fixture": fixtures, "candidate_format": "0000..9999", "repeated_writes": repeated,
        "cohort_sha256": digest(OUT / "cohort.json"),
        "tie_policy": "Ascending lexicographic zero-padded code among exactly equal cosine scores",
        "source_archive_sha256": ARCHIVE_SHA, "source_payload_sha256": ARCHIVE_PAYLOAD_SHA,
        "projector_sha256": hashes, "decoder_before_and_after_sha256": before,
        "qwen_synchronized_baseline": decode_times,
        "checkpoints": {name: checkpoint_identity(name) for name in ("mpnet", "jepa", "qwen")},
        "costs": {lane: {"banks": len(rows) - sum(row["fixture"] for row in rows),
                          "actual_candidates": sum(row["hypotheses_encoded"] for row in rows if not row["fixture"]),
                          "naive_online_candidates": len(inputs[lane]) * len(CODES),
                          "bank_seconds": sum(row["seconds"] for row in rows if not row["fixture"]),
                          "online_equivalent_seconds": sum(row["seconds"] * row["queries"]
                                                           for row in rows if not row["fixture"])}
                  for lane, rows in costs.items()},
        "batch": args.batch, "device": args.device, "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "artifact_sha256": {file.name: digest(file) for file in sorted(OUT.glob("*.jsonl.gz"))},
    })


if __name__ == "__main__":
    main()
