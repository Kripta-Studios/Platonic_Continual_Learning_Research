"""Fit the digit-slot map once, then ingest and query the complete chronological stream."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .exact_codes import FIELD
from .frozen_stream import Query, retrieve, write_rows
from .latent_store import LatentStore
from .learned_codes import fit_ridge, generate_slots, ingest
from .models import Encoder
from .reader import Reader, checkpoint_identity, facts, write_json
from .stream import Event, Retriever, Store
from .trained_replay import rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/slot_stream"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    args.out.mkdir(parents=True, exist_ok=True)
    source = Path("results/frozen_stream")
    torch.set_num_threads(4)
    encoder = Encoder("jepa", args.device)
    reader = Reader(args.device)
    bootstrap = [r for r in facts("e2") if r["family"] == "code" and r["split"] == "bootstrap"]
    train = [{"subject": r["subject"], "value": r["answer"]} for r in bootstrap]
    digit_tokens = [reader.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(t) == 1 for t in digit_tokens)
    with torch.inference_mode():
        target = reader.embeddings(torch.tensor(digit_tokens, device=args.device).flatten()).float().cpu()
    weight, offset, penalty = fit_ridge(ingest(encoder, train, 64),
                                        [int(d) for row in train for d in row["value"]], target)
    checkpoints = {name: checkpoint_identity(name) for name in ("jepa", "qwen")}
    np.savez_compressed(args.out / "digit-map.npz", weight=weight.numpy(), offset=offset.numpy(),
                        checkpoints=json.dumps(checkpoints, sort_keys=True))
    decoder_before = reader.fingerprint()
    assert all(not p.requires_grad for p in encoder.model.parameters())
    events = [Event(**r) for r in rows(source / "events.jsonl.gz")]
    assert not {r["value"] for r in train} & {e.value for e in events if e.relation == FIELD}
    queries = [Query(**r) for r in rows(source / "questions.jsonl.gz") if r["field"] == FIELD]
    index_answers = {r["id"]: r["accepted_id"] for r in rows(source / "ranked.jsonl.gz")}
    store = Store(args.work / "events.jsonl")
    db_path = args.work / "slots.sqlite"
    outputs = []
    quantized = []
    for start in range(0, len(events), 1000):
        group = events[start:start + 1000]
        writes = [e for e in group if e.relation == FIELD and e.value is not None]
        vectors = ingest(encoder, [{"subject": e.subject, "value": e.value} for e in writes], 64)
        with LatentStore(db_path) as db:
            db.write("digit-slots", [e.event_id for e in writes], vectors.flatten(1))
        store.commit(group)
        index = Retriever(store)
        matched = []
        for q in (q for q in queries if q.cutoff == store.tick):
            _, evidence = retrieve(index, q)
            accepted = evidence.event_id if evidence else None
            assert accepted == index_answers[q.id]
            row = {"id": q.id, "cutoff": q.cutoff, "cohort": q.cohort, "accepted_id": accepted,
                   "answer": q.answer, "question": q.text}
            if evidence:
                matched.append(row | {"evidence_subject": evidence.subject})
            else:
                outputs.append(row | {"route": "structural-abstention", "completion": "unknown"})
        if matched:
            with LatentStore(db_path) as db:
                x = db.read("digit-slots", [r["accepted_id"] for r in matched]).float().reshape(len(matched), 4, -1)
            prompts = [{k: r[k] for k in ("question", "evidence_subject")} for r in matched]
            slots = x @ weight + offset
            generated = generate_slots(reader, prompts, slots, 32)
            outputs.extend(r | {"route": "frozen-qwen"} | pred for r, pred in zip(matched, generated, strict=True))
            cosine = torch.nn.functional.normalize(slots, dim=-1) @ torch.nn.functional.normalize(target, dim=-1).T
            snapped = generate_slots(reader, prompts, target[cosine.argmax(-1)], 32)
            quantized.extend(r | pred for r, pred in zip(matched, snapped, strict=True))
        print(f"Committed and evaluated tick {store.tick}", flush=True)
    with LatentStore(db_path) as db:
        count, nbytes = db.db.execute("SELECT COUNT(*), SUM(LENGTH(payload)) FROM vectors").fetchone()
    assert count == 5250 and len(outputs) == 320 and reader.fingerprint() == decoder_before
    counts = {}
    for r in outputs:
        r["correct"] = r["answer"] == r["completion"].strip()
        for key in ("all", r["route"], r["cohort"], str(r["cutoff"])):
            counts.setdefault(key, Counter()).update(n=1, correct=r["correct"])
    write_rows(args.out / "predictions.jsonl.gz", outputs)
    write_rows(args.out / "nearest-prototype.jsonl.gz", quantized)
    write_json(args.out / "report.json", {"decoder_sha256_before_and_after": decoder_before,
               "bootstrap_rows": len(train), "ridge_penalty": penalty, "writes": count,
               "vector_bytes_excluding_metadata": nbytes, "counts": counts,
               "nearest_prototype_answerable": {"n": len(quantized), "correct": sum(
                   r["answer"] == r["completion"].strip() for r in quantized)}})


if __name__ == "__main__":
    main()
