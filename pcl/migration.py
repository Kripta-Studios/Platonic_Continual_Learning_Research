"""Zero-reindex migration across six encoder directions and the MPNet PCA control."""

import argparse
import gzip
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .alignment import fit
from .geometry import Whitening
from .migration_data import lexical_hits, pairs
from .models import Encoder
from .protocol import SEEDS
from .reader import write_json
from .stats import paired_interval


def spectral(x):
    a = normalize(x) @ normalize(x).T
    a.fill_diagonal_(-torch.inf)
    vals, ids = a.topk(10)
    graph = torch.zeros_like(a).scatter_(1, ids, (vals - 1).mul(8).exp())
    graph = torch.maximum(graph, graph.T)
    degree = graph.sum(1).rsqrt()
    _, basis = torch.linalg.eigh(degree[:, None] * graph * degree[None, :])
    return basis[:, -33:-1]


def mappings(x, y, train, sx, sy, gx, gy):
    a, b = x[train], y[train]
    za, zb = sx.transform(a), sy.transform(b)
    ridge = fit(a, b)
    rotation = fit(za, zb, "procrustes")

    def wip(q):
        return sy.inverse(rotation(sx.transform(q)))

    def prototypes(q):
        weights = (normalize(sx.transform(q)) @ normalize(za).T * 12).softmax(1)
        return sy.inverse(weights @ zb)

    # Infer correspondences on two unpaired bootstrap graphs. Only anchors
    # constrain the functional map. Bootstrap nodes never include test queries.
    transform = fit(gx[train], gy[train])
    affinities = normalize(transform(gx)) @ normalize(gy).T
    soft_targets = (affinities * 16).softmax(1) @ y.double()
    inductive = fit(x, soft_targets)
    return {
        "ridge": ridge,
        "procrustes": fit(a, b, "procrustes"),
        "wip": wip,
        "prototype_wip": prototypes,
        "lfm_distilled": inductive,
    }


def hits(q, bank, ids, correction=None):
    sim = normalize(q.float()) @ bank.T
    if correction is not None:
        sim = 2 * sim - correction
    return (sim.topk(5).indices == ids[:, None]).any(1)


def geodesic_map(x, y, sx, sy):
    a, b = normalize(sx.transform(x)), normalize(sy.transform(y))
    u, _, vh = torch.linalg.svd(a.T @ b)
    rotation = u @ vh
    labels = torch.arange(len(a))
    for _ in range(24):
        rotation.requires_grad_(True)
        cosine = ((a @ rotation) @ b.T).clamp(-1 + 1e-8, 1 - 1e-8)
        affinity = -cosine.acos().square() / 0.25
        loss = torch.nn.functional.cross_entropy(affinity, labels)
        (grad,) = torch.autograd.grad(loss, rotation)
        with torch.no_grad():
            u, _, vh = torch.linalg.svd(rotation - 0.1 * grad)
            rotation = u @ vh
    return lambda q: sy.inverse(sx.transform(q) @ rotation)


def whitened_scores(query, bank, norms, whitener):
    q = normalize(whitener.transform(query))
    dual = ((q / whitener.scales) @ whitener.axes.T).float()
    return (dual @ bank.T - (dual @ whitener.center.float())[:, None]) / norms


def run(out, cache, legacy_control=False, whitened_metric=False, geodesic=False):
    rows = pairs()
    docs, queries = zip(*rows)
    # 1024 calibration concepts, then 10k frozen document IDs; the last
    # 256 are evaluated separately as post-switch writes.
    ids = torch.cat(
        (
            torch.randperm(9744, generator=torch.Generator().manual_seed(7))[:512],
            torch.arange(9744, 10000),
        )
    )
    query_text = [queries[1024 + i] for i in ids.tolist()]
    lexical = lexical_hits(docs[1024:], query_text, ids.numpy()).mean()
    if lexical >= 0.30:
        raise ValueError(f"BM25 R@10 {lexical} exceeds corpus qualification")
    arms = {}
    cache.mkdir(parents=True, exist_ok=True)
    from .reader import checkpoint_identity
    from .stream import digest

    for arm in ("jepa", "mpnet", "minilm"):
        key = digest([docs, query_text, checkpoint_identity(arm)])
        path = cache / f"{arm}-{key}.pt"
        if not path.exists():
            enc = Encoder(arm)
            data = enc.encode(list(docs) + query_text, batch_size=64)
            del enc
            torch.save(data, path)
        arms[arm] = torch.load(path, weights_only=True)
    pca = Whitening.fit(arms["mpnet"][:1024], 384, 0.1)
    arms["pca"] = ((arms["mpnet"].double() - pca.center) @ pca.axes).float()
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "bm25_r10": float(lexical),
        "store_size": 10000,
        "seeds": SEEDS,
        "mini_vec2vec": "ineligible: fewer than 50000 diverse bootstrap documents",
        "cells": [],
    }
    transforms = {k: Whitening.fit(v[:1024], 64, 0.1) for k, v in arms.items()}
    graphs = {k: spectral(w.transform(arms[k][:1024])) for k, w in transforms.items()}
    directions = list(permutations(("mpnet", "minilm", "jepa"), 2)) + [
        ("mpnet", "pca"),
        ("pca", "mpnet"),
    ]
    experiment = (
        "migration-geodesic"
        if geodesic
        else "migration-legacy"
        if legacy_control
        else "migration-whitened"
        if whitened_metric
        else "migration"
    )
    with gzip.open(out / f"{experiment}-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for src, dst in directions:
            x, y = arms[src][:1024], arms[dst][:1024]
            oldbank = normalize(arms[dst][1024:11024].float())
            oldquery = arms[dst][11024:]
            newquery = arms[src][11024:]
            native = hits(oldquery, oldbank, ids)
            accum = {}
            for seed in SEEDS:
                perm = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))
                for n in (0, 5, 10, 50, 300):
                    if geodesic and n:
                        maps = {
                            "geodesic": geodesic_map(
                                x[perm[:n]], y[perm[:n]], transforms[src], transforms[dst]
                            )
                        }
                    elif legacy_control and n:
                        prior = torch.eye(x.size(1), y.size(1), dtype=x.dtype)
                        anchors = perm[:n]
                        residual = fit(x[anchors], y[anchors] - x[anchors] @ prior)
                        maps = {"identity_prior_ridge": lambda q, p=prior, r=residual: q @ p + r(q)}
                    elif n:
                        maps = mappings(
                            x,
                            y,
                            perm[:n],
                            transforms[src],
                            transforms[dst],
                            graphs[src],
                            graphs[dst],
                        )
                        if whitened_metric:
                            maps = {k: v for k, v in maps.items() if k in ("wip", "prototype_wip")}
                    else:
                        if whitened_metric or geodesic:
                            continue
                        # Explicit untrained coordinate baseline (rectangular identity).
                        eye = torch.eye(x.size(1), y.size(1))
                        maps = {"untrained": lambda q, p=eye: q @ p}
                    for method, mapping in maps.items():
                        # Preserve every existing index row; append mapped writes only.
                        bank = torch.cat(
                            (oldbank[:9744], normalize(mapping(arms[src][10768:11024]).float()))
                        )
                        mapped = mapping(newquery)
                        support = normalize(mapping(x[perm[512:]]).float())
                        if whitened_metric or geodesic:
                            whitening = transforms[dst]
                            # Reuse original stored vectors. Whitened inner products are
                            # equivalent to a query-time dual projection plus a row norm.
                            old = arms[dst][1024:10768]
                            writes = mapping(arms[src][10768:11024])
                            bank = torch.cat((old, writes.float()))
                            norms = (
                                torch.cat(
                                    [
                                        whitening.transform(block).norm(dim=1).float()
                                        for block in bank.split(512)
                                    ]
                                )
                                .half()
                                .float()
                                .clamp_min(1e-12)
                            )
                            similarity = whitened_scores(mapped, bank, norms, whitening)
                            density = whitened_scores(
                                mapping(x[perm[512:]]), bank, norms, whitening
                            )
                            correction = density.T.topk(10).values.mean(1)
                        else:
                            similarity = normalize(mapped.float()) @ bank.T
                            correction = (bank @ support.T).topk(10).values.mean(1)
                        for metric, adjust in (("cosine", None), ("csls", correction)):
                            score = similarity if adjust is None else 2 * similarity - adjust
                            result = (score.topk(5).indices == ids[:, None]).any(1)
                            key = (n, method, metric)
                            accum.setdefault(key, []).append(result.numpy())
                            log.write(
                                json.dumps(
                                    {
                                        "source": src,
                                        "target": dst,
                                        "anchors": n,
                                        "method": method,
                                        "metric": metric,
                                        "seed": seed,
                                        "ids": ids.tolist(),
                                        "hits": result.int().tolist(),
                                        "native": native.int().tolist(),
                                    }
                                )
                                + "\n"
                            )
            for (n, method, metric), samples in accum.items():
                values = np.stack(samples, axis=1)
                base = np.broadcast_to(native.numpy()[:, None], values.shape)
                summary["cells"].append(
                    {
                        "source": src,
                        "target": dst,
                        "anchors": n,
                        "method": method,
                        "metric": metric,
                        "r5": float(values[:512].mean()),
                        "native_r5": float(base[:512].mean()),
                        "post_write_r5": float(values[512:].mean()),
                        "paired_native": paired_interval(values[:512], base[:512]),
                    }
                )
            print(f"Finished {src} -> {dst}", flush=True)
    write_json(out / f"{experiment}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/phase2-migration"))
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--legacy-control", action="store_true")
    methods.add_argument("--whitened-metric", action="store_true")
    methods.add_argument("--geodesic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.out, args.cache, args.legacy_control, args.whitened_metric, args.geodesic)
