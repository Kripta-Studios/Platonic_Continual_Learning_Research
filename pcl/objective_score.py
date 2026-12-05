"""Rank the identical lexical-balanced binding-swap triplets after matched adaptation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from .binding_swap import generate, SEEDS, TEMPLATES
from .e1 import measure, write_jsonl
from .models import Encoder


def interval(rows, a, b):
    rng = np.random.default_rng(1673)
    cells = np.array([[[r["scores"][a]["score"] - r["scores"][b]["score"] for r in rows
                        if r["world"] == world and r["family"] == f]
                       for f in TEMPLATES] for world in SEEDS])
    samples = []
    w, f, n = cells.shape
    for _ in range(100):
        worlds = rng.integers(w, size=(100, w, 1, 1))
        subjects = rng.integers(n, size=(100, w, f, n))
        samples.extend(cells[worlds, np.arange(f)[None, None, :, None], subjects].mean((1, 2, 3)))
    return {"difference": float(cells.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "by_world": cells.mean((1, 2)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="Contains C0, C1, J1 and Jbad directories")
    parser.add_argument("--c0", type=Path, help="Reuse an existing unchanged C0 checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    rows, _ = generate()
    texts = [row[key] for row in rows for key in ("reference", "positive", "foil")]
    arms = ["C0", "C1", "J1", "Jbad"]
    summary = {"arms": {}}
    for arm in arms:
        folder = args.c0 if arm == "C0" and args.c0 is not None else args.models / arm
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["arm"] != arm:
            raise ValueError(f"Incorrect checkpoint for {arm}")
        os.environ["PCL_JEPA"] = str(folder.resolve())
        encoder = Encoder("jepa")
        encoded = torch.nn.functional.normalize(encoder.encode(texts, batch_size=96))
        del encoder
        for row, (ref, pos, foil) in zip(rows, encoded.reshape(len(rows), 3, -1)):
            row["scores"][arm] = measure(float(ref @ pos), float(ref @ foil))
        def avg(subset):
            return float(np.mean([r["scores"][arm]["score"] for r in subset]))
        summary["arms"][arm] = {
            "accuracy": avg(rows),
            "by_order": {k: avg([r for r in rows if r["order_stratum"] == k]) for k in ("same", "reversed")},
            "by_family": {k: avg([r for r in rows if r["family"] == k]) for k in TEMPLATES},
            "training": manifest, "weights_sha256": sha256((folder / "model.safetensors").read_bytes()).hexdigest()}
    summary["J1_minus_C1"] = interval(rows, "J1", "C1")
    summary["J1_minus_Jbad"] = interval(rows, "J1", "Jbad")
    write_jsonl(args.out / "paired.jsonl.gz", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

