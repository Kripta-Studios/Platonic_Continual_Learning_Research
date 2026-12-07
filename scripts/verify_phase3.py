"""Re-score Phase 3 evidence offline. Preserve a failed diagnostic as a valid stop."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pcl.protocol import SEEDS, validate_panel

FAMILIES = (
    ("A1", "A2", "A3", "A4"),
    ("B1", "B2"),
    ("T1", "T2", "T3", "T4"),
    ("Q1", "Q2"),
    ("Q3", "Q4"),
    ("E1", "E2", "E3"),
)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def paired_bootstrap(delta, draws=10000):
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2 or delta.shape[1] != 3 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Expected finite item by seed differences")
    values = delta.mean(axis=1)
    rng = np.random.default_rng(7051)
    samples = np.concatenate(
        [
            rng.choice(values, (min(128, draws - start), len(values))).mean(1)
            for start in range(0, draws, 128)
        ]
    )
    center = values.mean()
    # Null-centered paired bootstrap with the finite-resampling correction.
    p = (1 + np.count_nonzero(abs(samples - center) >= abs(center))) / (draws + 1)
    return dict(
        n=len(values),
        difference=float(center),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        p=float(p),
        draws=draws,
    )


def holm(results, family):
    missing = set(family) - results.keys()
    ordered = sorted(set(family) - missing, key=lambda k: results[k]["p"])
    last = 0.0
    for i, key in enumerate(ordered):
        last = max(last, min(1.0, (len(family) - i) * results[key]["p"]))
        results[key]["p_holm"] = last


def exact(raw, gold):
    aliases = [gold] if isinstance(gold, str) else gold
    return (
        any(raw.strip() == a.strip() for a in aliases),
        any(raw.strip().casefold() == a.strip().casefold() for a in aliases),
    )


def audit_contrasts(records):
    groups = defaultdict(list)
    for row in records:
        if row["contrast"] not in {k for family in FAMILIES for k in family}:
            raise ValueError("Unknown confirmatory contrast")
        groups[row["contrast"]].append(row)
    if not groups:
        raise ValueError("No item-level contrast evidence")
    summaries = {}
    for key, group in groups.items():
        minimum = 512 if key.startswith("A") else 256
        validate_panel(group, minimum)
        units = defaultdict(dict)
        for r in group:
            if r["seed"] not in SEEDS:
                raise ValueError("Unexpected seed")
            if "calibration_ids" in r and r["item"] in r["calibration_ids"]:
                raise ValueError("Calibration/test overlap")
            if "control_completion" in r:
                diff = int(exact(r["completion"], r["answer"])[1]) - int(
                    exact(r["control_completion"], r["answer"])[1]
                )
            else:
                diff = r["treatment"] - r["control"]
            units[r["item"]].setdefault(r["seed"], []).append(diff)
        summaries[key] = paired_bootstrap([[np.mean(v[s]) for s in SEEDS] for v in units.values()])
    for family in FAMILIES:
        holm(summaries, family)
    return summaries


def verify_diag(folder, *, recompute_ranks=False):
    from pcl.migration import compare_replay, run
    from pcl.migration_data import paws_audit
    from pcl.phase2_geometry import cpu_diag

    jepa = cpu_diag(58, ROOT / "results/e2")
    if read(folder / "diag-jepa.json") != jepa:
        # Parallel BLAS reductions may differ in the last few bits.
        stored = read(folder / "diag-jepa.json")
        for key, value in jepa.items():
            same = (
                np.isclose(stored[key], value, atol=1e-10, rtol=1e-10)
                if isinstance(value, float)
                else stored[key] == value
            )
            if not same:
                raise ValueError(f"JEPA diagnostic mismatch: {key}")
    replay = read(folder / "diag-migration-replay.json")
    if recompute_ranks:
        from tempfile import TemporaryDirectory
        import torch

        with TemporaryDirectory() as temporary:
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(4)
                rebuilt = run(
                    Path(temporary) / "replay.json", ROOT / "runs/phase2-migration", replay=True
                )
            finally:
                torch.set_num_threads(threads)
        if rebuilt["cells"] != replay["cells"]:
            raise ValueError("Phase 2 ranks do not match frozen tensor replay")
    parity = compare_replay(replay["cells"], read(ROOT / "results/phase2/migration.json")["cells"])
    if any(replay[k] != v for k, v in parity.items()):
        raise ValueError("Replay parity mismatch")
    paws = paws_audit()
    if read(folder / "paws-audit.json") != paws:
        raise ValueError("PAWS audit no longer matches pinned local parquet files")
    data_pass = parity["passed"] and paws["passed"]
    return {
        "jepa": jepa,
        "jepa_whitening_pass": jepa["passed"],
        "replay": parity,
        "paws": paws,
        "data_pass": data_pass,
    }


def check_system_integrity(report):
    """Verify the strict decision and derive hardware admission for accuracy runs."""
    from pcl.breakeven import CELLS, summarize
    from pcl.hardware import vram_cap

    valid = True
    integrity = True
    if set(report["models"]) != {"qwen", "qwen17"}:
        raise ValueError("Incomplete decoder grid")
    for decoder, model in report["models"].items():
        cells = model["cells"]
        tokens = model["graph_eager_parity_token_ids"]
        if len(tokens) != 12 or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Missing eager/graph token parity")
        flags = []
        if sorted((c["batch"], c["length"], c["output"]) for c in cells) != sorted(CELLS):
            raise ValueError("Incomplete hardware grid")
        for c in cells:
            if c.get("error"):
                if c["passes"]:
                    raise ValueError("Failed hardware cell marked eligible")
                valid = False
                integrity = False
                flags.append(False)
                continue
            orders = [tuple(row["order"]) for row in c["trials"]]
            direct, reverse = orders.count(("oracle", "text")), orders.count(("text", "oracle"))
            if direct + reverse != len(orders) or abs(direct - reverse) > 1:
                raise ValueError("Unbalanced single-cache measurement order")
            stats = {
                arm: summarize([r["samples"][arm] for r in c["trials"]])
                for arm in ("oracle", "text")
            }
            stable = max(s["thermal_ratio"] for s in stats.values()) <= 1.15
            safe = 0 < c["peak_reserved_bytes"] <= vram_cap(decoder)
            ratio = stats["oracle"]["p95"][2] / stats["text"]["p95"][2]
            flags.append(stable and safe and ratio <= 0.55)
            if flags[-1] != c["passes"] or not np.isclose(ratio, c["p95_ratio"]):
                raise ValueError("Hardware eligibility differs from measured traces")
            if stable != c["thermal_parity_pass"]:
                raise ValueError("Thermal parity differs from measured traces")
            valid &= stable and safe
            integrity &= safe
        if any(flags) != model["ghw_pass"]:
            raise ValueError("Incorrect hardware pre-gate")
        integrity &= any(flags)
    if report["pass"] != valid:
        raise ValueError("Incorrect G-SYS-0 decision")
    return bool(integrity)


def check_system(report):
    """Return the original strict gate after rescoring the entire hardware grid."""
    check_system_integrity(report)
    return report["pass"]


def verify_reader0(folder, hardware):
    from pcl.hardware import vram_cap
    from pcl.reader_gate import reader_choice, score_answer

    counts, ids = defaultdict(lambda: [0, 0, 0]), defaultdict(set)
    keys = ("decoder", "dataset", "thinking", "arm")
    summary = read(folder / "reader0-ep31.json")
    for r in rows(folder / "reader0-ep31.jsonl.gz"):
        key = tuple(r[k] for k in keys)
        item = r["item"], r["swapped"]
        if item in ids[key]:
            raise ValueError("Duplicate reader item")
        ids[key].add(item)
        score = score_answer(r["completion"], r["gold"], r["thinking"])
        if any(r[k] != v for k, v in score.items()):
            raise ValueError("Reader prediction parity mismatch")
        c = counts[key]
        c[0] += 1
        c[1] += score["correct_raw"]
        c[2] += score["correct_casefold"]
    cells = []
    for cell in summary["cells"]:
        key = tuple(cell[k] for k in keys)
        n, raw, fold = counts.pop(key)
        expected = 512 if cell["dataset"] == "binding" else 256
        if (
            (cell["n"], cell["raw_accuracy"], cell["accuracy"]) != (n, raw / n, fold / n)
            or n != expected
            or cell["peak_reserved_bytes"] > vram_cap(cell["decoder"])
        ):
            raise ValueError("Reader cell does not match the measured panel")
        cells.append(cell)
    design = {
        (d, ds, think, arm)
        for d in ("qwen", "qwen17")
        for think in (True, False)
        for ds in ("binding", "longstream-1024", "longstream-2048")
        for arm in (
            ("text", "empty")
            if ds == "binding"
            else ("text", "empty", "selective-300", "selective-1000")
        )
        if not (think and arm == "empty")
    }
    if set(ids) != design or counts:
        raise ValueError("Missing or unregistered reader cells")
    choice = reader_choice(cells, hardware)
    if any(summary[k] != v for k, v in choice.items()):
        raise ValueError("Reader gate outcome differs from the evidence")
    return choice


def require_stage_zero(out):
    """Resolve the lock for a Phase 3 runner and verify its CPU and reader pre-gates."""
    from pcl.breakeven import require_engineering_gate
    directory = out.resolve() if out.suffix != ".json" else out.resolve().parent
    folder = next((p for p in (directory, *directory.parents)
                   if (p / "lock_state.json").is_file()), None)
    if folder is None:
        raise ValueError("Phase 3 requires a pre-run lock")
    require_engineering_gate(folder)
    hardware = read(folder / "sys0-breakeven.json")
    if not check_system_integrity(hardware):
        raise ValueError("Stage 3.0B has not qualified")
    verify_reader0(folder, hardware)
    return folder


def verify_track_b(folder):
    from pcl.migration_reader import attribute_rows, eligible_directions
    from scripts.lock_phase3 import sha

    report = read(folder / "reader-v3.json")
    directions = eligible_directions(read(folder / "migration-v3.json")["cells"])
    if [list(d) for d in directions] != report["directions"]:
        raise ValueError("Unqualified Track B direction")
    if not directions:
        if report["status"] != "Track A below pre-gate":
            raise ValueError("Unexpected Track B run")
        return {"eligible": False}
    if (
        report["decoder_sha256"] != report["decoder_sha256_after"]
        or report["encoder_sha256"] != report["encoder_sha256_after"]
        or report["frozen_trainable_parameters"] != 0
        or any(sha(Path(p)) != h for p, h in report["projectors"].items())
    ):
        raise ValueError("Frozen weights changed")
    gold = {r["id"]: r for r in attribute_rows("Test", 256)}
    arms, retrieved, native = defaultdict(dict), {}, defaultdict(dict)
    for r in rows(folder / "reader-v3-paired.jsonl.gz"):
        g = gold[r["id"]]
        ok = exact(r["completion"], g["answer"])[1]
        if r["answer"] != g["answer"] or ok != r["correct"] or r["seed"] not in SEEDS:
            raise ValueError("Mismatched Track B row")
        key = (r["id"], r["seed"])
        if r["arm"] == "native":
            target = native[r["direction"]]
        else:
            group = r["direction"], r["anchors"], r["family"], r["wording"]
            target = arms[group, r["arm"]]
            if r["arm"] in {"coupled", "text"}:
                k = group, key
                if retrieved.setdefault(k, r["retrieved_id"]) != r["retrieved_id"]:
                    raise ValueError("Top-1 evidence differs between coupled and text arms")
        if key in target:
            raise ValueError("Duplicate Track B observation")
        target[key] = ok
    if report["status"] == "native OOD below pre-gate":
        if arms or not any(
            np.mean(
                [
                    score
                    for (idx, s), score in items.items()
                    if (s, gold[idx]["family"], gold[idx]["wording"]) == key
                ]
            )
            < 0.85
            for items in native.values()
            for key in {(s, gold[idx]["family"], gold[idx]["wording"]) for idx, s in items}
        ):
            raise ValueError("Invalid native OOD stop")
        return {"native_ood_pass": False}
    results = {}
    for src, dst in directions:
        for n in (50, 300):
            for family in ("materials", "roles"):
                for wording in (3, 4):
                    group = f"{src}-{dst}", n, family, wording
                    ids = sorted(
                        r["id"]
                        for r in gold.values()
                        if (r["family"], r["wording"]) == (family, wording)
                    )

                    def matrix(arm):
                        records = arms[group, arm]
                        if len(records) != len(SEEDS) * len(ids):
                            raise ValueError("Incomplete Track B arm")
                        return np.array([[records[i, s] for s in SEEDS] for i in ids], dtype=float)

                    native_hits = np.array([[native[dst][i, s] for s in SEEDS] for i in ids])
                    if min(native_hits.mean(0)) < 0.85:
                        raise ValueError("Track B continued past failed native gate")
                    oracle, coupled, control = [
                        matrix(a) for a in ("oracle", "coupled", "deranged")
                    ]
                    r1 = np.mean([retrieved[group, (i, s)] == i for i in ids for s in SEEDS])
                    tests = {
                        "B1": paired_bootstrap(oracle - control),
                        "B2": paired_bootstrap(coupled - control),
                    }
                    holm(tests, FAMILIES[1])
                    passed = (
                        oracle.mean() >= max(0.75, 0.85 * native_hits.mean())
                        and tests["B1"]["difference"] >= 0.60
                        and coupled.mean() >= 0.85 * r1 * oracle.mean()
                        and tests["B2"]["difference"] >= 0.50
                        and all(v["p_holm"] < 0.05 and v["ci95"][0] > 0 for v in tests.values())
                    )
                    results[str(group)] = dict(
                        tests=tests,
                        r1=float(r1),
                        passed=bool(passed),
                        text=float(matrix("text").mean()),
                        empty=float(matrix("empty").mean()),
                    )
    return results


def verify(folder):
    from scripts.lock_phase3 import sha, snapshot

    state = read(folder / "lock_state.json")
    blob, protocol = snapshot(ROOT)
    import hashlib

    if (
        state["exploratory"]
        or sha(folder / "pre_run_source.zip") != state["pre_run_source_sha256"]
        or hashlib.sha256(blob).hexdigest() != state["pre_run_source_sha256"]
        or protocol != state["protocol_sha256"]
    ):
        raise ValueError("Source or evaluation protocol changed")
    diag = verify_diag(folder, recompute_ranks=True)
    report = {"G-DIAG-J": diag, "protocol_sha256": protocol, "used_checkpoints": []}
    if not diag["data_pass"]:
        allowed = {
            "diag-jepa.json",
            "diag-migration-replay.json",
            "paws-audit.json",
            "pre_run_source.zip",
            "source.zip",
            "lock_state.json",
            "audit.json",
        }
        if any(
            p.is_file() and p.relative_to(folder).as_posix() not in allowed
            for p in folder.rglob("*")
        ):
            raise ValueError("Unexpected experimental evidence after failed Stage 3.0A gate")
        return {**report, "stop": "3.0A"}
    hardware = read(folder / "sys0-breakeven.json")
    integrity = check_system_integrity(hardware)
    report.update({"G-SYS-0": hardware["pass"], "G-SYS-0-integrity": integrity,
                   "used_checkpoints": ["qwen", "qwen17", "mpnet"]})
    if not integrity:
        return {**report, "stop": "3.0B"}
    report["G-READER-0"] = verify_reader0(folder, hardware)
    has_qcam = any((folder / name).exists() for name in ("qcam-v2.json", "qcam-longstream.json"))
    if has_qcam and report["G-READER-0"]["target_decoder"] is None:
        raise ValueError("Q-CAM evidence is forbidden after E-P3-1 outcome 0.3")
    from scripts.verify_phase3_migration import verify_migration
    from pcl.stream_v3 import verify_temporal

    report["G-MIG-v3"] = verify_migration(folder)
    report["used_checkpoints"].extend(["minilm", "jepa"])
    if (folder / "reader-v3.json").exists():
        report["G-READ-v3"] = verify_track_b(folder)
    report.update(verify_temporal(folder))
    if (folder / "oaks-diag.json").exists():
        from pcl.oaks_pilot import accepted, load_worlds

        worlds = load_worlds(ROOT / "runs/external/oaks-b.json")
        counts = defaultdict(lambda: [0, 0, 0])
        for r in read(folder / "oaks-diag.json")["predictions"]:
            gold = worlds[r["stream"]]["data"]["qas"][r["question"]]["chunk_to_answer"][
                str(r["tick"])
            ]
            for arm, pred in r["predictions"].items():
                if accepted(pred, gold) != r["correct"][arm]:
                    raise ValueError("OAKS exploratory score mismatch")
                cell = counts[str((r["panel"], arm, r["family"]))]
                raw, folded = exact(str(pred or ""), gold)
                cell[0] += 1
                cell[1] += raw
                cell[2] += folded
        report["G-OAKS-DIAG"] = dict(counts)
    if has_qcam:
        from pcl.qcam_v2 import verify_qcam

        report["qcam"] = verify_qcam(folder)
    if (folder / "external_manifest.json").exists():
        if not (report["G-TEMP-v3"] and report["G-EXTRACT-v3"]):
            raise ValueError("External data acquired without qualifying gates")
        report["G-EXT-v3"] = audit_contrasts(rows(folder / "external-contrasts.jsonl.gz"))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    from scripts.lock_phase3 import save

    save(args.out, verify(args.folder))
