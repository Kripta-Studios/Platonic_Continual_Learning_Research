"""Offline Stage 0. Fit and tune whitening on separate bootstrap subjects."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from .geometry import Whitening, describe, neighbors, overlap
from .models import Encoder
from .reader import checkpoint_identity, digest, write_json


def diagnostics(values, indices, mappings=None, center=False):
    matrices = {k: v[indices].double() for k, v in values.items()}
    if mappings:
        matrices = {k: mappings[k].transform(v) for k, v in matrices.items()}
    nearest = {k: neighbors(v, 10, center=center) for k, v in matrices.items()}
    return {
        "geometry": {k: describe(v) for k, v in matrices.items()},
        "overlap": {
            f"{a}/{b}": overlap(nearest[a], nearest[b]) for a, b in combinations(values, 2)
        },
    }


def run(device):
    path = Path("results/e2/facts.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = [i for i, r in enumerate(rows) if r["split"] == "bootstrap"]
    shuffle = torch.randperm(len(train), generator=torch.Generator().manual_seed(7)).tolist()
    fit, val = [train[i] for i in shuffle[:384]], [train[i] for i in shuffle[384:]]
    test = [i for i, r in enumerate(rows) if r["split"] == "evaluation" and r["version"] == 0]
    values, padding = {}, {}
    for name in ("jepa", "mpnet", "minilm"):
        encoder = Encoder(name, device, max_length=512)
        short = "The gate is green."
        long = " ".join(["a"] * (512 - encoder.tokenizer.num_special_tokens_to_add(pair=False)))
        assert len(encoder.tokenizer(long).input_ids) == 512
        single = encoder.encode([short, long], batch_size=1)
        padded = encoder.encode([short, long], batch_size=2)
        padding[name] = float((single - padded).abs().max())
        torch.testing.assert_close(single, padded, atol=2e-5, rtol=2e-4)
        values[name] = encoder.encode([r["statement"] for r in rows])
        del encoder
    result = {
        "facts_sha256": digest(path),
        "models": {k: checkpoint_identity(k) for k in values},
        "n_fit": len(fit),
        "n_validation": len(val),
        "n_test": len(test),
        "padding_max_absolute_error": padding,
        "arms": {},
    }
    for dtype in (torch.float32, torch.bfloat16):
        stored = {k: v.to(dtype).double() for k, v in values.items()}
        candidates = []
        for rank in (32, 64, 128):
            for shrinkage in (0.01, 0.1):
                maps = {k: Whitening.fit(v[fit], rank, shrinkage) for k, v in stored.items()}
                score = diagnostics(stored, val, maps)["overlap"]["jepa/mpnet"]
                candidates.append((score, rank, shrinkage, maps))
        score, rank, shrinkage, maps = max(candidates, key=lambda x: x[0])
        raw = diagnostics(stored, test)
        white = diagnostics(stored, test, maps)
        passed = (
            white["geometry"]["jepa"]["effective_covariance_rank"] >= 25
            and white["overlap"]["jepa/mpnet"] - raw["overlap"]["jepa/mpnet"] >= 0.10
        )
        result["arms"][str(dtype)] = {
            "rank": rank,
            "shrinkage": shrinkage,
            "validation_overlap": score,
            "raw": raw,
            "centered": diagnostics(stored, test, center=True),
            "whitened": white,
            "whitening_gate": passed,
        }
    result["migration_design"] = (
        "all_pairs"
        if all(a["whitening_gate"] for a in result["arms"].values())
        else "primary_mpnet_minilm_stress_jepa"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    report = run(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
