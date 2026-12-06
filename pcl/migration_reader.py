"""Phase 2 Track B, frozen direct readout of post-switch color payloads."""

import argparse
import gzip
import json
import random
from pathlib import Path

import torch
from torch.nn.functional import normalize

from .alignment import fit
from .geometry import Whitening
from .models import Encoder
from .protocol import SEEDS
from .reader import Projector, Reader, digest, write_json


def load(name):
    with gzip.open(Path("results/frozen_stream") / (name + ".jsonl.gz"), "rt") as source:
        return [json.loads(line) for line in source]


def run(out):
    events = {e["event_id"]: e for e in load("events") if e["relation"] == "color" and e["value"]}
    legacy = [
        q["evidence_id"]
        for q in load("questions")
        if q["evidence_id"] in events and events[q["evidence_id"]]["valid_from"] > 6000
    ]
    assert len(legacy) == 40
    excluded = {events[i]["subject"] for i in legacy}
    extra = {
        e["subject"]: i
        for i, e in events.items()
        if e["valid_from"] > 6000 and e["subject"] not in excluded
    }
    evaluation = legacy + random.Random(7051).sample(sorted(extra.values()), 256)
    excluded.update(events[i]["subject"] for i in evaluation)
    pool = {
        e["subject"]: i
        for i, e in events.items()
        if e["valid_from"] <= 6000 and e["subject"] not in excluded
    }
    calibration = random.Random(17021).sample(sorted(pool.values()), 512)
    rows = [
        {
            "id": i,
            "statement": f"The color of unit {events[i]['subject']} is {events[i]['value']}.",
            "question": f"Which color is recorded for unit {events[i]['subject']}?",
            "answer": events[i]["value"],
        }
        for i in calibration + evaluation
    ]
    values = {}
    for arm in ("jepa", "mpnet"):
        enc = Encoder(arm)
        values[arm] = enc.encode([r["statement"] for r in rows]).bfloat16().float()
        del enc
    reader = Reader("cuda")
    before = reader.fingerprint()
    path = Path("results/e2/mpnet-projector.pt")
    projector = Projector(768, reader.embeddings.embedding_dim).cuda()
    projector.load_checkpoint(path)
    projector.eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with gzip.open(out / "reader-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for seed in SEEDS:
            ids = torch.randperm(512, generator=torch.Generator().manual_seed(seed))[:300]
            sx, sy = [Whitening.fit(values[k][ids], 64, 0.1) for k in ("jepa", "mpnet")]
            mapped = fit(
                sx.transform(values["jepa"][ids]), sy.transform(values["mpnet"][ids]), "procrustes"
            )
            vec = normalize(sy.inverse(mapped(sx.transform(values["jepa"][512:]))).float())
            arms = {"migrated": vec, "shuffled": vec.roll(1, 0)}
            if seed == SEEDS[0]:
                arms["native"] = values["mpnet"][512:]
            for arm, vectors in arms.items():
                pred = reader.predict(rows[512:], "latent", projector, vectors.cuda())
                for i, r in enumerate(pred):
                    log.write(
                        json.dumps(
                            dict(**r, seed=seed, arm=arm, panel="legacy" if i < 40 else "heldout")
                        )
                        + "\n"
                    )
                report[f"{arm}/{seed}"] = [
                    sum(r["correct"] for r in part) for part in (pred[:40], pred[40:])
                ]
    assert before == reader.fingerprint()
    write_json(
        out / "reader.json",
        {
            "counts": report,
            "denominators": [40, 256],
            "decoder_sha256": before,
            "projector_sha256": digest(path),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(4)
    run(p.parse_args().out)
