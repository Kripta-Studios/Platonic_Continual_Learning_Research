"""Check whether anchor maps recover frozen-reader behavior after encoder substitution."""
import argparse
import gc
import json
from pathlib import Path
import random

import numpy as np
import torch

from .alignment import fit
from .models import Encoder
from .reader import COLORS, Projector, Reader, digest
from .temporal_reader import gate


def records(seed, count, paired):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        subject = f"X{seed}Q{i:04d}"
        for v, color in enumerate(rng.sample(COLORS, 2 if paired else 1)):
            rows.append({"subject": subject, "version": v, "answer": color,
                         "question": f"Which color is recorded for unit {subject}?",
                         "statement": f"The color of unit {subject} is {color}."})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.e2 / "summary.json").read_text())
    target = next((a for a in ("mpnet", "jepa") if a in metrics["arms"] and gate(metrics, a)), None)
    if target is None:
        parser.error("No category reader passed the transfer gate")
    source = "jepa" if target == "mpnet" else "mpnet"
    args.out.mkdir(parents=True, exist_ok=False)
    anchors = records(1571, 1000, False)
    test = records(1597, 128, True)
    vectors = {}
    for arm in (source, target):
        encoder = Encoder(arm)
        vectors[arm] = encoder.encode([r["statement"] for r in anchors + test])
        del encoder
    gc.collect()
    torch.cuda.empty_cache()
    reader = Reader("cuda", metrics.get("decoder_alias", "qwen"))
    weights = args.e2 / f"{target}-projector.pt"
    if digest(weights) != metrics["arms"][target]["projector_sha256"]:
        raise ValueError("Reference reader checksum mismatch")
    projector = Projector(768, reader.embeddings.embedding_dim).cuda()
    projector.load_checkpoint(weights)
    projector.eval().requires_grad_(False)
    reference = vectors[target][1000:]
    replacement = vectors[source][1000:]
    summary = {"reference_encoder": target, "replacement_encoder": source, "arms": {}}
    outcomes = {}

    def evaluate(name, values, n=0, rank=None):
        rows = reader.predict(test, "latent", projector, values.float().cuda())
        with (args.out / f"{name}.jsonl").open("x") as log:
            for row in rows:
                log.write(json.dumps(row) + "\n")
        scores = np.asarray([r["correct"] for r in rows]).reshape(-1, 2)
        outcomes[name] = scores
        summary["arms"][name] = {
            "accuracy": float(scores.mean()), "both_correct": int(scores.all(axis=1).sum()),
            "answers": int(scores.size), "subjects": len(scores), "anchors": n, "rank": rank,
            "rmse": float((values.double() - reference.double()).square().mean().sqrt())}

    evaluate("original", reference)
    evaluate("uncorrected", replacement)
    drift = float(outcomes["original"].mean() - outcomes["uncorrected"].mean())
    summary["observed_drift"] = drift
    if drift >= 0.10:
        torch.set_num_threads(4)
        for n in (10, 30, 100, 300, 1000):
            for method in ("ridge", "procrustes"):
                mapping = fit(vectors[source][:n], vectors[target][:n], method)
                evaluate(f"{method}-{n}", mapping(replacement), n, mapping.rank)
        delta = (outcomes["ridge-300"].mean(1) - outcomes["uncorrected"].mean(1))
        rng = np.random.default_rng(1673)
        samples = rng.choice(delta, (10000, len(delta)), replace=True).mean(1)
        summary["primary_difference"] = float(delta.mean())
        summary["paired_ci95"] = np.quantile(samples, [.025, .975]).tolist()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

