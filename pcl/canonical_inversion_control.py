"""Post-hoc canonical-write control for the frozen held-out synthetic catalog."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from .exact_codes import ROOT, read_rows, sha256, write_archive, write_json
from .global_inversion import JEPA, MPNET, candidate_statement
from .heldout_inversion import FAMILIES, SEED, population
from .iterative_inversion import (
    BUDGETS, calibrate, normalized, run_search, sha256_bytes, verify_e2,
)
from .latent_store import LatentStore
from .models import Encoder
from .reader import checkpoint_identity

METHODS = ("edits", "learned-correction")


def compare(canonical, reserved):
    results = {}
    for method in METHODS:
        for budget in BUDGETS:
            before = {row["subject"]: int(row["milestones"][budget]["hypothesis"] == row["answer"])
                      for row in canonical if row["method"] == method}
            after = {}
            for row in reserved:
                if row["method"] == method:
                    success = int(row["milestones"][str(budget)]["hypothesis"] == row["answer"])
                    after.setdefault(row["subject"], []).append(success)
            assert before.keys() == after.keys()
            assert all(len(results) == len(FAMILIES) for results in after.values())
            differences = np.array([success - np.mean(after[subject]) for subject, success in before.items()])
            rng = np.random.default_rng(SEED + 2)
            draws = rng.choice(differences, (10_000, len(differences))).mean(axis=1)
            results[f"{method}/{budget}"] = {
                "subjects": len(before), "canonical_exact": sum(before.values()),
                "reserved_exact": sum(map(sum, after.values())), "reserved_rows": sum(map(len, after.values())),
                "canonical_minus_reserved_mean": float(differences.mean()),
                "paired_subject_bootstrap_95": np.quantile(draws, [.025, .975]).tolist(),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "runs/canonical-inversion-control.sqlite")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results/iterative_inversion"
    e2_path = ROOT / "results/e2/facts.jsonl"
    design_path = out / "heldout-design.json"
    e2_sha = verify_e2(e2_path)
    e2_rows = read_rows(e2_path)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    cases = design["cases"]
    assert cases == population(e2_rows) and design["families"] == FAMILIES
    anchors = [row for row in e2_rows if row["family"] == "code" and row["split"] == "bootstrap"]
    for lane in (MPNET, JEPA):
        name = lane.split("/")[0]
        reserved_path = out / f"heldout-{name}-predictions.jsonl.gz"
        reserved_report_path = out / f"heldout-{name}-report.json"
        reserved_report = json.loads(reserved_report_path.read_text(encoding="utf-8"))
        reserved_sha = sha256(reserved_path)
        design_sha = sha256(design_path)
        if reserved_sha != reserved_report["prediction_archive_sha256"] or design_sha != reserved_report["design_sha256"]:
            raise ValueError("Held-out comparison archive differs from the original run")
        if reserved_report["implementation_sha256"]["iterative_inversion.py"] != sha256(
            Path(__file__).with_name("iterative_inversion.py")
        ):
            raise ValueError("The paired runs must use the same search implementation")
        reserved = read_rows(reserved_path)
        panel = [{"query_id": f"canonical/{row['subject']}", "subject": row["subject"],
                  "panel": "post-hoc-canonical", "answer": row["answer"]} for row in cases]
        encoder = Encoder(name, args.device)
        if checkpoint_identity(name) != reserved_report["encoder"]:
            raise ValueError("The paired runs must use the same checkpoint")
        start = time.perf_counter()
        initial, correction, scale = calibrate(encoder, lane, anchors, args.batch_size, candidate_statement)
        fit_seconds = time.perf_counter() - start
        ids = [row["query_id"] for row in panel]
        values = encoder.encode([candidate_statement(lane, row["subject"], row["answer"])
                                 for row in panel], args.batch_size)
        with LatentStore(args.db) as store:
            store.write(lane, ids, values)
        with LatentStore(args.db) as store:
            raw_targets = store.read(lane, ids)
        targets = normalized(raw_targets)
        predictions, costs = [], {}
        for method in METHODS:
            rows, cost = run_search(encoder, lane, panel, targets, method, initial, correction, scale,
                                    args.batch_size, candidate_statement)
            predictions.extend(rows)
            costs[method] = cost
        del encoder
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        archive = out / f"posthoc-canonical-{name}-predictions.jsonl.gz"
        write_archive(archive, predictions)
        write_json(out / f"posthoc-canonical-{name}-report.json", {
            "analysis": "post-hoc paired canonical versus reserved write rendering",
            "lane": lane, "device": args.device, "batch_size": args.batch_size, "fit_seconds": fit_seconds,
            "encoder": checkpoint_identity(name), "e2_sha256": e2_sha, "design_sha256": design_sha,
            "reserved_report_sha256": sha256(reserved_report_path), "reserved_prediction_sha256": reserved_sha,
            "implementation_sha256": {file: sha256(Path(__file__).with_name(file)) for file in
                                      ("canonical_inversion_control.py", "iterative_inversion.py",
                                       "global_inversion.py", "heldout_inversion.py")},
            "target_payloads_sha256_in_query_order": sha256_bytes(raw_targets),
            "prediction_archive_sha256": sha256(archive), "costs": costs,
            "paired": compare(predictions, reserved),
        })


if __name__ == "__main__":
    main()
