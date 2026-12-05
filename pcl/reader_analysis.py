"""Matched checkpoint contrasts and digit diagnostics for the held-out E2 outputs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def paired(a, b, subjects):
    differences = np.array([a[s] - b[s] for s in subjects])
    rng = np.random.default_rng(10873)
    samples = rng.choice(differences, (10000, len(subjects)), replace=True).mean(axis=1)
    return {"subjects": len(subjects), "difference": float(differences.mean()),
            "ci95": np.quantile(samples, [.025, .975]).tolist()}


def scores(rows, family):
    by_subject = {}
    for r in rows:
        if r["family"] == family:
            by_subject.setdefault(r["subject"], {})[r["version"]] = int(r["correct"])
    if any(set(versions) != {0, 1} for versions in by_subject.values()):
        raise ValueError("Both intervention versions required per subject")
    return {s: np.mean(list(v.values())) for s, v in by_subject.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.e2
    inputs = {arm: read(base / f"{arm}-predictions.jsonl") for arm in ("jepa", "mpnet", "text", "empty")}
    intact = {a: [r for r in rows if r["condition"] in {"intact", "text", "empty"}]
              for a, rows in inputs.items()}
    result = {"subject_paired_contrasts": {}, "four_digit_screen": {}}
    for f in ("category", "code"):
        cells = {a: scores(rows, f) for a, rows in intact.items()}
        if len(set(frozenset(c) for c in cells.values())) != 1:
            raise ValueError("Different test subjects for the paired arms")
        result["subject_paired_contrasts"][f] = {
            f"{a}_minus_{b}": paired(cells[a], cells[b], sorted(cells[a]))
            for a, b in [("jepa", "mpnet"), ("jepa", "text"), ("mpnet", "text")]}
    for a, rows in inputs.items():
        for condition in sorted({r["condition"] for r in rows}):
            group = [r for r in rows if r["family"] == "code" and r["condition"] == condition]
            codes = [r["completion"].strip() for r in group]
            valid = [bool(re.fullmatch(r"[0-9]{4}", s)) for s in codes]
            result["four_digit_screen"][f"{a}/{condition}"] = {
                "n": len(codes), "four_digit_responses": sum(valid),
                "matching_digits_in_position": [
                    sum(ok and s[i] == r["answer"][i] for ok, s, r in zip(valid, codes, group))
                    for i in range(4)],
                "unique_completions": len(set(codes))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

