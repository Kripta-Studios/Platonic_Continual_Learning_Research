"""Independent held-out write-rendering evaluation on fixed synthetic codes."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .exact_codes import ROOT, read_rows, sha256, write_archive, write_json
from .global_inversion import (
    ARCHIVE_SHA, JEPA, MPNET, candidate_statement, fixture_rows, read_archive,
)
from .iterative_inversion import (
    BUDGETS, calibrate, normalized, probe, run_search, sha256_bytes, verify_e2,
)
from .latent_store import LatentStore
from .models import Encoder
from .reader import checkpoint_identity

SEED = 45172
FAMILIES = {
    "subject-fronted": "For unit {subject}, the recorded access code is {value}.",
    "possessive": "Unit {subject} uses {value} as its access code.",
    "field-label": "{subject} — access code {value}.",
}
CONTROLS = (("positional-probe", 0), ("edits", 64))


def population(e2):
    prior = list(e2)
    prior.extend(read_rows(ROOT / "results/view_search/facts.jsonl"))
    excluded = {row["answer"] for row in prior if row["family"] == "code"}
    excluded.update(row["value"] for row in read_archive("events.jsonl.gz")
                    if row["relation"] == "access code" and row["value"] is not None)
    excluded.update(row["answer"] for row in fixture_rows())
    rng = random.Random(SEED)
    values = []
    for interval in (range(0, 1000), range(1000, 10000)):
        candidates = [f"{i:04d}" for i in interval if f"{i:04d}" not in excluded]
        values.extend(rng.sample(candidates, 32))
    rng.shuffle(values)
    subjects = [f"device-hd{rng.getrandbits(48):012x}" for _ in values]
    assert len(set(subjects)) == len(set(values)) == 64
    return [{"subject": subject, "answer": value} for subject, value in zip(subjects, values, strict=True)]


def score_summary(rows):
    results = {}
    for row in rows:
        for budget, step in row["milestones"].items():
            for cohort in (row["panel"], "all"):
                for stratum in ("any", "leading-zero" if row["answer"].startswith("0") else "other"):
                    key = f"{cohort}/{row['method']}/{budget}/{stratum}"
                    counter = results.setdefault(key, Counter())
                    counter.update(n=1, correct=step["hypothesis"] == row["answer"])
    return results


def paired_contrasts(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], {})[row["query_id"]] = row
    treatment = groups["learned-correction"]
    contrasts = {}
    for method, budget in CONTROLS:
        control = groups[method]
        assert treatment.keys() == control.keys()
        scores = {}
        for query_id, row in treatment.items():
            first = row["milestones"][64]["hypothesis"] == row["answer"]
            second = control[query_id]["milestones"][budget]["hypothesis"] == row["answer"]
            scores.setdefault(row["subject"], []).append(int(first) - int(second))
        subject_scores = np.array([np.mean(group) for group in scores.values()])
        rng = np.random.default_rng(SEED + 1)
        draws = rng.choice(subject_scores, (10_000, len(subject_scores))).mean(axis=1)
        contrasts[method] = {"subjects": len(scores), "difference": float(subject_scores.mean()),
                             "paired_subject_bootstrap_95": np.quantile(draws, [.025, .975]).tolist()}
    return contrasts


def subject_gate(rows):
    contrasts = paired_contrasts(rows)
    per_template = {family: paired_contrasts([r for r in rows if r["panel"] == family]) for family in FAMILIES}
    return {"contrasts": contrasts, "per_template": per_template, "pass": all(
        contrast["difference"] >= .1 and contrast["paired_subject_bootstrap_95"][0] > 0
        for contrast in contrasts.values()
    )}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "runs/heldout-inversion.sqlite")
    parser.add_argument("--out", type=Path, default=ROOT / "results/iterative_inversion")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--encoder", choices=("mpnet", "jepa"), required=True)
    parser.add_argument("--design-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    e2_path = ROOT / "results/e2/facts.jsonl"
    e2_sha = verify_e2(e2_path)
    view_facts_sha = verify_e2(ROOT / "results/view_search/facts.jsonl")
    e2_rows = read_rows(e2_path)
    cases = population(e2_rows)
    manifest_path = args.out / "heldout-design.json"
    design = {"seed": SEED, "families": FAMILIES, "cases": cases,
              "candidate_rendering": "fixed canonical E2 rendering",
              "criterion": {"subjects": 64, "absolute_improvement": 0.1,
                            "lower_paired_subject_interval_above": 0,
                            "max_encoded_hypotheses": 64}}
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != design:
            raise ValueError("Held-out catalog differs from the frozen design")
    else:
        write_json(manifest_path, design)
    if args.design_only:
        return
    anchors = [row for row in e2_rows if row["family"] == "code" and row["split"] == "bootstrap"]
    lane = MPNET if args.encoder == "mpnet" else JEPA
    encoder = Encoder(args.encoder, args.device)
    before = time.perf_counter()
    initial, correction, scale = calibrate(encoder, lane, anchors, args.batch_size, candidate_statement)
    fit_seconds = time.perf_counter() - before
    raw_targets, costs, predictions = {}, {}, []
    for family, template in FAMILIES.items():
        panel = [{"query_id": f"{family}/{row['subject']}", "subject": row["subject"],
                  "panel": family, "answer": row["answer"]} for row in cases]
        ids = [row["query_id"] for row in panel]
        values = encoder.encode([template.format(subject=row["subject"], value=row["answer"])
                                 for row in panel], args.batch_size)
        with LatentStore(args.db) as store:
            store.write(lane, ids, values)
        with LatentStore(args.db) as store:
            raw_targets[family] = store.read(lane, ids)
        targets = normalized(raw_targets[family])
        rows, cost = probe(lane, panel, targets, initial)
        predictions.extend(rows)
        costs[family] = {"positional-probe": cost}
        for method in ("edits", "learned-correction"):
            rows, cost = run_search(encoder, lane, panel, targets, method, initial, correction, scale,
                                    args.batch_size, candidate_statement)
            predictions.extend(rows)
            costs[family][method] = cost
    del encoder
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    archive = args.out / f"heldout-{args.encoder}-predictions.jsonl.gz"
    write_archive(archive, predictions)
    write_json(args.out / f"heldout-{args.encoder}-report.json", {
        "seed": SEED, "lane": lane, "subjects": len(cases), "device": args.device,
        "budgets": BUDGETS, "batch_size": args.batch_size, "fit_seconds": fit_seconds,
        "encoder": checkpoint_identity(args.encoder),
        "implementation_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("heldout_inversion.py", "iterative_inversion.py", "global_inversion.py")
        },
        "source_sha256": {"e2": e2_sha, "stream": ARCHIVE_SHA,
                          "view_search": view_facts_sha},
        "target_payloads_sha256_in_query_order": {k: sha256_bytes(v) for k, v in raw_targets.items()},
        "design_sha256": sha256(manifest_path), "prediction_archive_sha256": sha256(archive),
        "costs": costs, "summary": score_summary(predictions), "gate": subject_gate(predictions),
    })


if __name__ == "__main__":
    main()
