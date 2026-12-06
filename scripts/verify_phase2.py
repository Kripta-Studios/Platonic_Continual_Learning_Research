"""Recompute Phase 2 gates from item-level predictions and verify sample identity."""

import argparse
import gzip
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def read(path):
    return json.loads(path.read_bytes())


def paired_ci(groups):
    rng = random.Random(7051)
    differences = [statistics.mean(items) for items in groups.values()]
    samples = sorted(
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000)
    )
    return {
        "units": len(differences),
        "delta": statistics.mean(differences),
        "ci95": [samples[49], samples[1949]],
    }


def verify_migration(folder, experiment):
    migration = read(folder / f"{experiment}.json")
    assert migration["store_size"] == 10000 and migration["bm25_r10"] < 0.30
    idx = {
        (r["source"], r["target"], r["anchors"], r["method"], r["metric"]): r
        for r in migration["cells"]
    }
    summaries = defaultdict(Counter)
    for r in rows(folder / f"{experiment}-paired.jsonl.gz"):
        key = (r["source"], r["target"], r["anchors"], r["method"], r["metric"])
        assert len(set(r["ids"])) == len(r["hits"]) == len(r["native"]) == 768
        s = summaries[key]
        assert r["seed"] in (7, 17, 29) and not s[r["seed"]]
        s[r["seed"]] = 1
        s.update(hit=sum(r["hits"][:512]), native=sum(r["native"][:512]), post=sum(r["hits"][512:]))
        if "rank_at_10" in r:
            ranks = r["rank_at_10"]
            if len(ranks) != 768 or any(type(n) != int or not 0 <= n <= 10 for n in ranks):
                raise ValueError("Invalid top-ten rank panel")
            if [int(0 < n <= 5) for n in ranks] != r["hits"]:
                raise ValueError("R@5 disagrees with stored ranks")
            s["rank_rows"] += 1
            for prefix, samples in (("", ranks[:512]), ("post_write_", ranks[512:])):
                for k in (1, 5, 10):
                    s[prefix + f"r{k}"] += sum(0 < n <= k for n in samples)
                s[prefix + "mrr10"] += sum(1 / n for n in samples if n)
    assert summaries.keys() == idx.keys()
    for key, s in summaries.items():
        cell = idx[key]
        assert all(s[seed] for seed in (7, 17, 29))
        assert cell["r5"] == s["hit"] / 1536 and cell["native_r5"] == s["native"] / 1536
        assert cell["post_write_r5"] == s["post"] / 768
        if s["rank_rows"] or "r1" in cell:
            if s["rank_rows"] != 3:
                raise ValueError("Missing complete retrieval ranks for a seed")
            for prefix, size in (("", 1536), ("post_write_", 768)):
                for name in ("r1", "r5", "r10", "mrr10"):
                    metric = prefix + name
                    if abs(cell[metric] - s[metric] / size) > 1e-12:
                        raise ValueError(f"Incorrect {metric} in migration summary")
    return idx


def verify(folder):
    geom = read(folder / "geometry.json")
    assert geom["n_test"] == 256 and len(geom["padding_max_absolute_error"]) == 3
    reader = read(folder / "reader.json")
    counts = defaultdict(lambda: [0, 0])
    sizes = Counter()
    outcomes = {}
    for r in rows(folder / "reader-paired.jsonl.gz"):
        key = f"{r['arm']}/{r['seed']}"
        idx = int(r["panel"] == "heldout")
        correct = r["answer"] == r["completion"].strip()
        assert correct == r["correct"]
        counts[key][idx] += correct
        sizes[key, idx] += 1
        outcomes[r["arm"], r["seed"], r["id"], r["panel"]] = int(correct)
    assert counts == reader["counts"] and all(
        n == (256 if idx else 40) for (_, idx), n in sizes.items()
    )
    report = {
        "reader_gate": all(
            a >= 28 and b >= 192 for k, (a, b) in counts.items() if k.startswith("migrated/")
        )
    }
    deltas = defaultdict(list)
    for (arm, seed, item, panel), value in outcomes.items():
        if arm == "migrated" and panel == "heldout":
            deltas[item].append(value - outcomes["shuffled", seed, item, panel])
    assert len(deltas) == 256 and all(len(v) == 3 for v in deltas.values())
    report["reader_vs_shuffled"] = paired_ci(deltas)
    idx = verify_migration(folder, "migration")
    legacy = verify_migration(folder, "migration-legacy")
    variants = verify_migration(folder, "migration-whitened")
    idx.update(verify_migration(folder, "migration-geodesic"))
    idx.update(
        {
            (a, b, n, method + "_dual", metric): v
            for (a, b, n, method, metric), v in variants.items()
        }
    )
    unpaired = read(folder / "unpaired.json")
    assert unpaired["n_questions"] >= 50000 and unpaired["seconds"] < 14400
    by_direction = defaultdict(list)
    for row in rows(folder / "unpaired-predictions.jsonl.gz"):
        assert row["r5"] == sum(row["hits"][:512]) / 512
        by_direction[row["source"], row["target"]].append(row)
    for (a, b), group in by_direction.items():
        assert {r["seed"] for r in group} == {7, 17, 29}
        idx[a, b, 0, "mini_vec2vec", "csls"] = {
            "r5": statistics.mean(r["r5"] for r in group),
            "native_r5": group[0]["native_r5"],
        }
    # Upper bound for qualification: report a failure even if allowed to choose the
    # best configuration retrospectively. A positive bound still needs validation.
    bounds = {}
    for src, dst in (
        ("mpnet", "minilm"),
        ("minilm", "mpnet"),
        ("mpnet", "jepa"),
        ("jepa", "mpnet"),
    ):
        candidates = [
            v
            for k, v in idx.items()
            if k[:2] == (src, dst) and 0 <= k[2] <= 50 and k[3] not in ("ridge", "untrained")
        ]
        satisfying = []
        for (a, b, n, method, metric), r in idx.items():
            if (a, b) != (src, dst) or n > 50 or method in ("ridge", "untrained"):
                continue
            control = legacy[a, b, n, "identity_prior_ridge" if n else "untrained", metric]
            if (
                r["r5"] - control["r5"] >= 0.15
                and r["r5"] >= (0.75 if "jepa" in (a, b) else 0.85) * r["native_r5"]
            ):
                satisfying.append([n, method, metric])
        best = max(candidates, key=lambda v: v["r5"])
        threshold = 0.75 if "jepa" in (src, dst) else 0.85
        bounds[src + "/" + dst] = {
            "qualifying_configurations": satisfying,
            "best_r5": best["r5"],
            "native_r5": best["native_r5"],
            "threshold": threshold,
            "passes_retention_bound": best["native_r5"] > 0
            and best["r5"] >= threshold * best["native_r5"],
        }
    report["migration_bounds"] = bounds
    report["migration_gate_possible"] = all(
        cell["qualifying_configurations"] for cell in bounds.values()
    )
    streams = {name: read(folder / f"{name}.json") for name in ("stream", "stream-misbinding")}
    for experiment, summary in streams.items():
        groups = defaultdict(Counter)
        paired = {}
        for row in rows(folder / f"{experiment}-paired.jsonl.gz"):
            key = str(row["noise"]), row["stratum"]
            groups[key].update(n=1, correct=row["prediction"] == row["truth"])
            if row["stratum"] in ("two_hop", "replace"):
                paired[key, row["seed"], row["item"]] = int(row["prediction"] == row["truth"])
        for (noise, group), s in groups.items():
            assert s == summary[noise][group] and s["n"] == 768
        for stratum in ("two_hop", "replace"):
            for noise in ("0.1", "0.25"):
                delta = {
                    i: [
                        paired[(noise, stratum), s, i] - paired[("0", stratum), s, i]
                        for s in (7, 17, 29)
                    ]
                    for i in range(256)
                }
                report.setdefault("noise_minus_clean", {})[f"{experiment}/{noise}/{stratum}"] = (
                    paired_ci(delta)
                )
    oaks = read(folder / "oaks.json")
    assert len({(r["qid"], r["tick"]) for r in oaks["predictions"]}) == 128
    report["oaks_delta"] = (
        sum(int(r["correct"]) - int(r["flat"]) for r in oaks["predictions"]) / 128
    )
    assert report["oaks_delta"] == oaks["delta"]
    oaks_clusters = defaultdict(list)
    for r in oaks["predictions"]:
        oaks_clusters[r["qid"].split("_")[0]].append(int(r["correct"]) - int(r["flat"]))
    report["oaks_by_stream"] = paired_ci(oaks_clusters)
    support = defaultdict(Counter)
    for r in rows(folder / "support-paired.jsonl.gz"):
        k = f"{r['noise']}/{r['seed']}"
        support[k].update(
            n=1,
            correct=r["truth"] == r["prediction"],
            unknown=r["truth"] is None,
            false_accept=r["truth"] is None and r["prediction"] is not None,
        )
    assert support == read(folder / "support.json")
    report["temporal_gate_by_noise"] = {}
    for noise, strata in streams["stream"].items():
        far = sum(support[f"{noise}/{seed}"]["false_accept"] for seed in (7, 17, 29)) / 1536
        replaced = strata["replace"]["correct"] / strata["replace"]["n"]
        two_hop = strata["two_hop"]["correct"] / strata["two_hop"]["n"]
        report["temporal_gate_by_noise"][noise] = {
            "replaced": replaced,
            "two_hop": two_hop,
            "far": far,
            "pass": replaced >= 0.85
            and two_hop >= 0.80
            and far <= 0.05
            and report["oaks_delta"] >= 0.15,
        }
    report["external_gate_possible"] = (
        report["migration_gate_possible"]
        and report["reader_gate"]
        and report["temporal_gate_by_noise"]["0"]["pass"]
    )
    docs = list(rows(folder / "longstream.jsonl.gz"))
    assert len(docs) == 768 and all(512 <= p["tokens"] <= 2048 for p in docs)
    for doc in docs:
        assert doc["sentences"][doc["evidence"][-1]].endswith("to " + doc["answer"] + ".")
    hardware = read(folder / "hardware.json")
    assert hardware["decoder_sha256"] == reader["decoder_sha256"]
    if "latency_pass" in hardware:
        assert len(hardware["graph_eager_parity_token_ids"]) == 12
        assert len({(c["batch"], c["length"], c["output"]) for c in hardware["cells"]}) == 45
        for cell in hardware["cells"]:
            if "samples" in cell:
                # Linear-interpolated p95 agrees with NumPy's default quantile.
                p95 = {
                    k: statistics.quantiles([t[2] for t in group], n=100, method="inclusive")[94]
                    for k, group in cell["samples"].items()
                }
                assert abs(cell["p95_ratio"] - p95["oracle"] / p95["text"]) < 1e-8
        report["hardware_latency_pass"] = any(c["passes"] for c in hardware["cells"])
        assert report["hardware_latency_pass"] == hardware["latency_pass"]
    if (folder / "binding-gate.json").exists():
        binding = read(folder / "binding-gate.json")
        gate = read(folder / "hardware-gate.json")
        assert gate["pass"] and gate["config"]["p95_ratio"] <= 0.55
        assert any(
            cell["passes"] and all(cell[k] == v for k, v in gate["config"].items())
            for cell in hardware["cells"]
        )
        assert any(
            p.get("peak_reserved", float("inf")) <= 7.5 * 2**30 for p in gate["memory_probes"]
        )
        assert binding["decoder_sha256"] == reader["decoder_sha256"]
        generated = list(rows(folder / "binding-paired.jsonl.gz"))
        foil = {
            (r["seed"], r["item"], r["swapped"]): int(r["correct"])
            for r in generated
            if r["arm"] == "shuffled"
        }
        differences = defaultdict(list)
        for seed, cell in binding["seeds"].items():
            assert cell["train_peak_reserved"] <= 7.5 * 2**30 and len(cell["losses"]) == 200
            obs = [r for r in generated if r["seed"] == int(seed) and r["arm"] == "latent"]
            assert len(obs) == 512 and len({r["item"] for r in obs}) == 256
            assert all((r["prediction"] == r["answer"]) == r["correct"] for r in obs)
            assert sum(r["correct"] for r in obs) == cell["latent"]["exact"]
            assert sum(r["correct"] for r in obs if r["swapped"]) == cell["latent"]["swapped_exact"]
            for r in obs:
                differences[r["item"]].append(
                    int(r["correct"]) - foil[r["seed"], r["item"], r["swapped"]]
                )
        report["binding_vs_shuffled"] = paired_ci(differences)
        report["binding_pass"] = all(
            s["latent"]["exact"] >= 410 and s["latent"]["swapped_exact"] >= 218
            for s in binding["seeds"].values()
        )
        assert report["binding_pass"] == binding["pass"]
    if (folder / "kv.json").exists():
        kv = read(folder / "kv.json")
        assert kv["decoder_sha256"] == reader["decoder_sha256"] and kv["single_block_parity"]
        obs = list(rows(folder / "kv-paired.jsonl.gz"))
        assert len({(r["item"], r["seed"]) for r in obs}) == len(obs) == 768
        assert {r["seed"] for r in obs} == set(kv["seeds"]) == {7, 17, 29}
        assert len({r["item"] for r in obs}) == 256
        for arm, key in (("text", "full_exact"), ("kv", "kv_exact")):
            assert sum(r[arm].casefold() == r["answer"].casefold() for r in obs) / 768 == kv[key]
        assert max(r["cache_bytes"] for r in obs) == kv["max_cache_bytes"] <= 256 * 2**20
        p95 = {
            arm: statistics.quantiles([r[arm + "_s"] for r in obs], n=100, method="inclusive")[94]
            for arm in ("text", "kv")
        }
        assert abs(kv["p95_ratio"] - p95["kv"] / p95["text"]) < 1e-8
        assert kv["gate"] == (
            kv["full_exact"] > 0
            and kv["kv_exact"] >= 0.95 * kv["full_exact"]
            and kv["p95_ratio"] <= 0.65
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("results/phase2"))
    print(json.dumps(verify(p.parse_args().folder), indent=2))
