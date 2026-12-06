"""Recompute the registered Track A contrasts from retrieved document IDs."""

import hashlib
import json
from itertools import product

import numpy as np

from pcl.migration import rank_metrics
from pcl.migration_data import PHASE3_CORPORA, corpus_rows, query_ids
from pcl.protocol import SEEDS
from scripts.verify_phase3 import holm, paired_bootstrap, read, rows

DIRECTIONS = (
    ("mpnet", "minilm"),
    ("minilm", "mpnet"),
    ("mpnet", "pca"),
    ("pca", "mpnet"),
    ("jepa", "mpnet"),
    ("mpnet", "jepa"),
)
METHODS = {
    "migration": ("zero_prior_ridge", "wip", "procrustes"),
    "migration-legacy": ("identity_prior_ridge",),
    "migration-whitened": ("wip_dual",),
    "migration-geodesic": ("geodesic",),
}


def ranks_from_documents(documents, ids):
    docs = np.asarray(documents)
    if (
        docs.shape != (len(ids), 10)
        or not np.issubdtype(docs.dtype, np.integer)
        or np.any(docs < 0)
        or np.any(docs >= 10000)
        or np.any(np.diff(np.sort(docs, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid top-ten document IDs")
    return ((docs == ids[:, None]) * np.arange(1, 11)).sum(axis=1)


def panels(folder, selection_digest):
    expected_ids = query_ids().numpy()
    panels = {}
    for corpus, (experiment, methods) in product(PHASE3_CORPORA, METHODS.items()):
        expected = {
            (src, dst, n, method, metric, seed)
            for (src, dst), n, method, metric, seed in product(
                DIRECTIONS, (5, 10, 50, 300), methods, ("csls", "cosine"), SEEDS
            )
            if "jepa" not in (src, dst) or method == "zero_prior_ridge"
        }
        if experiment in ("migration", "migration-legacy"):
            expected.update(
                (src, dst, 0, "untrained", metric, seed)
                for (src, dst), metric, seed in product(DIRECTIONS, ("csls", "cosine"), SEEDS)
                if "jepa" not in (src, dst)
            )
        path = folder / corpus / (experiment + "-paired.jsonl.gz")
        for r in rows(path):
            if r["selection_sha256"] != selection_digest:
                raise ValueError("Migration evidence used a different calibration freeze")
            src, dst, n, method, metric, seed = key = tuple(
                r[k] for k in ("source", "target", "anchors", "method", "metric", "seed")
            )
            if key not in expected or not np.array_equal(expected_ids, r["ids"]):
                raise ValueError(f"Unknown, duplicated or unpaired migration row in {path}")
            expected.remove(key)
            ranks = ranks_from_documents(r["top10_ids"], expected_ids)
            native = ranks_from_documents(r["native_top10_ids"], expected_ids)
            if (
                not np.array_equal(r["rank_at_10"], ranks)
                or not np.array_equal(r["hits"], (ranks > 0) & (ranks <= 5))
                or not np.array_equal(r["top1_ids"], np.array(r["top10_ids"])[:, 0])
            ):
                raise ValueError("Migration ranks disagree with the retrieved documents")
            if experiment == "migration-legacy" and n == 0:
                continue
            cell = panels.setdefault((corpus, src, dst, n, method, metric), {})
            cell[seed] = (ranks, native)
        if expected:
            raise ValueError(f"Missing {len(expected)} migration rows in {path}")
    return {k: np.stack([r[s] for s in SEEDS], axis=2) for k, r in panels.items()}


def scores(panel, k):
    return ((panel[:, :512, :] > 0) & (panel[:, :512, :] <= k)).astype(float)


def verify_migration(folder):
    blob = (folder / "migration-selection.json").read_bytes()
    selection = json.loads(blob)
    digest = hashlib.sha256(blob).hexdigest()
    expected_hash = hashlib.sha256(
        json.dumps(corpus_rows("paws")[:1024], ensure_ascii=False).encode()
    ).hexdigest()
    if (
        selection["cluster_sha256"] != expected_hash
        or selection["seeds"] != list(SEEDS)
        or selection["corpus"] != "paws"
        or selection["fit_clusters"] != 512
        or selection["validation_clusters"] != 512
        or selection["candidates"] != ["procrustes", "wip"]
    ):
        raise ValueError("Unexpected calibration split or candidate set")
    counts = selection["r5_counts"]
    if any(
        len(counts[name]) != 3 or any(type(n) != int or not 0 <= n <= 512 for n in counts[name])
        for name in selection["candidates"]
    ):
        raise ValueError("Invalid calibration counts")
    selected = max(selection["candidates"], key=lambda name: sum(counts[name]))
    if selected != selection["selected"]:
        raise ValueError("Selected method disagrees with frozen calibration")
    data = panels(folder, digest)
    summary = read(folder / "migration-v3.json")
    if (
        summary["selection_sha256"] != digest
        or summary["seeds"] != list(SEEDS)
        or sorted(summary["corpora"]) != sorted(PHASE3_CORPORA)
    ):
        raise ValueError("Incorrect seeds or corpora")
    seen = set()
    for row in summary["cells"]:
        key = tuple(row[k] for k in ("corpus", "source", "target", "anchors", "method", "metric"))
        if key in seen or key not in data:
            raise ValueError("Duplicate or unknown summary cell")
        seen.add(key)
        ranks, native = data[key]
        for prefix, samples in (
            ("", ranks[:512]),
            ("post_write_", ranks[512:]),
            ("native_", native[:512]),
        ):
            for metric, value in rank_metrics(samples).items():
                if not np.isclose(row[prefix + metric], value, atol=1e-14, rtol=0):
                    raise ValueError(f"Incorrect {key} {prefix}{metric}")
    if seen != set(data):
        raise ValueError("Missing summary cells")
    reports = {}
    for key, corpora, direction, n, cutoffs, fraction in (
        ("A1", ("paws",), ("mpnet", "minilm"), 50, (1, 5), 0.85),
        ("A2", PHASE3_CORPORA, ("mpnet", "minilm"), 300, (1, 5), 0.95),
        ("A4", PHASE3_CORPORA, ("minilm", "mpnet"), 300, (5,), 0.85),
    ):
        parts = []
        for corpus, k in product(corpora, cutoffs):
            actual, baseline = scores(data[corpus, *direction, n, "zero_prior_ridge", "csls"], k)
            delta = paired_bootstrap(actual - fraction * baseline)
            parts.append(
                {
                    **delta,
                    "corpus": corpus,
                    "k": k,
                    "native": baseline.mean().item(),
                    "observed": actual.mean().item(),
                    "fraction": fraction,
                }
            )
        # Both endpoints (and corpora, where specified) must meet retention.
        reports[key] = {
            "parts": parts,
            "p": max(p["p"] for p in parts),
            "pass": all(p["native"] > 0 and p["difference"] >= 0 for p in parts),
        }
    control = scores(data["paws", "mpnet", "minilm", 50, "zero_prior_ridge", "csls"], 5)[0]
    actual = scores(data["paws", "mpnet", "minilm", 50, selected, "csls"], 5)[0]
    reports["A3"] = {**paired_bootstrap(actual - control), "method": selected}
    holm(reports, ("A1", "A2", "A3", "A4"))
    reports["A3"]["pass"] = reports["A3"]["ci95"][0] > 0 and reports["A3"]["p_holm"] < 0.05
    directions = {}
    for src, dst in (("mpnet", "minilm"), ("minilm", "mpnet"), ("jepa", "mpnet")):
        metric = min(
            scores(data[c, src, dst, 300, "zero_prior_ridge", "csls"], 1)[0].mean()
            for c in PHASE3_CORPORA
        )
        if metric != summary[f"{src}_to_{dst}_n300_r1"]:
            raise ValueError("Track B R@1 pre-gate mismatch")
        directions[f"{src}/{dst}"] = {
            "r1": float(metric),
            "eligible": bool(metric >= 0.70),
        }
    return {
        "contrasts": reports,
        "directions": directions,
        "pass": all(r["pass"] for r in reports.values()),
    }
