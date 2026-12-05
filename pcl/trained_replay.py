"""Replay the archived stream with the validation-selected training-view encoder."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch

from .frozen_stream import Query, SWITCH, retrieve, sentence, stats, write_rows
from .latent_store import LatentStore
from .models import Encoder
from .reader import Projector, Reader, digest, write_json
from .stream import Event, Retriever, Store
from .trained_views import Map


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def replay(work, out, device, source, calibration, models):
    selected = json.loads((calibration / "selection.json").read_text())["selected"]
    model = models / selected
    expected = json.loads((calibration / "report.json").read_text())
    model_hash = digest(model / "model.safetensors")
    if model_hash != expected["training"][selected]["model_sha256"]:
        raise ValueError("Selected encoder differs from the encoder used to fit the published map")
    os.environ["PCL_JEPA"] = str(model.resolve())
    maps = {}
    for budget in (10, 300):
        path = calibration / f"selected-map-{budget}.npz"
        if digest(path) != expected["artifacts"][path.name]:
            raise ValueError("Calibration map digest mismatch")
        with np.load(path) as data:
            maps[budget] = Map(**{k: torch.from_numpy(data[k]) for k in data.files})
    fitted_codes = {r["answer"] for r in rows(calibration / "facts.jsonl.gz")
                    if r["field"] == "access code" and r["split"] in ("anchor", "validation")}
    events = [Event(**r) for r in rows(source / "events.jsonl.gz")]
    queries = [Query(**r) for r in rows(source / "questions.jsonl.gz")]
    ranking = {r["id"]: r for r in rows(source / "ranked.jsonl.gz")}
    native = {r["question_id"]: r for r in rows(source / "predictions.jsonl.gz") if r["condition"] == "native"}
    work.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=True)
    encoder = Encoder("jepa", device)
    reader = Reader(device)
    fingerprint = reader.fingerprint()
    projector = Projector(768, reader.embeddings.embedding_dim).to(device)
    projector.load_checkpoint("results/e2/mpnet-projector.pt")
    projector.eval().requires_grad_(False)
    assert all(not p.requires_grad for p in encoder.model.parameters())
    ranked = []
    predictions = []
    store = Store()
    for start in range(0, len(events), 1000):
        group = events[start:start + 1000]
        store.commit(group)
        if start >= SWITCH:
            with LatentStore(work / "vectors.sqlite") as db:
                db.write(selected, [e.event_id for e in group], encoder.encode([sentence(e) for e in group], 96))
        if start == 0:
            continue
        index = Retriever(store)
        post = []
        for q in (q for q in queries if q.cutoff == store.tick):
            ids, support = retrieve(index, q)
            accepted = support.event_id if support else None
            assert (ids, accepted) == (ranking[q.id]["ranked_ids"], ranking[q.id]["accepted_id"])
            ranked.append({"id": q.id, "accepted_id": accepted, "ranked_ids": ids})
            if support and support.valid_from > SWITCH:
                post.append((q, accepted))
            else:
                for budget in (0, 10, 300):
                    predictions.append(dict(native[q.id], condition=f"trained-{budget}", reused_native=True))
        if post:
            with LatentStore(work / "vectors.sqlite") as db:
                x = db.read(selected, [event for _, event in post]).float()
            for budget in (0, 10, 300):
                v = maps[budget](x) if budget else x
                outputs = reader.generate([{"question": q.text} for q, _ in post], "latent", projector, v.to(device), 32)
                for (q, _), output in zip(post, outputs, strict=True):
                    answer = output["completion"].strip()
                    predictions.append(dict(native[q.id], **output) | {
                        "condition": f"trained-{budget}", "correct": answer == q.answer,
                        "obsolete_exact": q.obsolete is not None and answer == q.obsolete, "reused_native": False,
                        "value_seen_in_calibration_or_selection": q.answer in fitted_codes})
    assert len(predictions) == 3 * len(queries) and reader.fingerprint() == fingerprint
    write_rows(out / "predictions.jsonl.gz", predictions)
    write_rows(out / "ranked.jsonl.gz", ranked)
    write_json(out / "report.json", {"selected": selected, "decoder_hash": fingerprint,
               "checkpoint_hash": model_hash, "identical_rankings": len(ranked),
               "new_vectors_written": len(events) - SWITCH, "counts": stats(predictions),
               "code_queries_overlapping_calibration_post_switch_per_arm": dict(Counter(
                   r["condition"] for r in predictions if r["field"] == "access code"
                   and r.get("value_seen_in_calibration_or_selection")))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/trained_replay"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source", type=Path, default=Path("results/frozen_stream"))
    parser.add_argument("--calibration", type=Path, default=Path("results/trained_views"))
    parser.add_argument("--models", type=Path, default=Path("runs/trained-study"))
    args = parser.parse_args()
    replay(args.work, args.out, args.device, args.source, args.calibration, args.models)
