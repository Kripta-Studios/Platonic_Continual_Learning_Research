"""Descriptive geometry on the E2 bootstrap subjects; no fitted evaluation data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize


def describe(matrix):
    centered = matrix.double() - matrix.double().mean(0)
    power = torch.linalg.svdvals(centered).square()
    prob = power / power.sum()
    effective = torch.exp(-torch.special.xlogy(prob, prob).sum())
    return {"effective_covariance_rank": effective.item(),
            "top_component_variance_share": prob[0].item(),
            "total_centered_variance": (power.sum() / (len(matrix) - 1)).item()}


def neighbors(matrix, k):
    unit = normalize(matrix)
    sims = unit @ unit.T
    sims.fill_diagonal_(-torch.inf)
    return torch.topk(sims, k).indices.tolist()


def overlap(ref, other):
    return float(np.mean([len(set(a).intersection(b)) / len(a) for a, b in zip(ref, other)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = [json.loads(l) for l in (args.e2 / "facts.jsonl").read_text().splitlines()]
    train = [i for i, row in enumerate(rows) if row["split"] == "bootstrap"]
    if len({rows[i]["subject"] for i in train}) != len(train):
        raise ValueError("Bootstrap geometry requires unique subject identities")
    k = 10
    result = {"subjects": len(train), "k": k, "split": "bootstrap", "arms": {}}
    nearest = {}
    for arm in ("jepa", "mpnet"):
        data = torch.load(args.e2 / f"{arm}-vectors.pt", weights_only=True)
        if data["ids"] != [row["id"] for row in rows]:
            raise ValueError("Vector order differs from fact order")
        values = data["vectors"][train]
        nearest[arm] = neighbors(values, k)
        result["arms"][arm] = describe(values)
    result["shared_neighbor_fraction"] = overlap(nearest["jepa"], nearest["mpnet"])
    result["random_correspondence_expectation"] = k / (len(train) - 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

