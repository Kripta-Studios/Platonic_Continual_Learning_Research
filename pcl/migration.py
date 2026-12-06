"""Zero-reindex migration across six encoder directions and the MPNet PCA control."""

import argparse
import gzip
import hashlib
import json
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .alignment import fit
from .geometry import Whitening
from .migration_data import (
    PHASE3_CORPORA,
    corpus_rows,
    lexical_hits,
    pairs,
    paws_audit,
    query_ids,
)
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


def anchor_spaces(source, target, n):
    rank = min(64, n - 1, len(source.scales), len(target.scales))
    return source.truncated(rank), target.truncated(rank)


def mappings(x, y, train, sx, sy, gx, gy, *, historical=False):
    a, b = x[train], y[train]
    if not historical:
        sx, sy = anchor_spaces(sx, sy, len(a))
    za, zb = sx.transform(a), sy.transform(b)
    ridge = fit(a, b)
    rotation = fit(za, zb, "procrustes" if historical else "ridge")

    def wip(q):
        return sy.inverse(rotation(sx.transform(q)))

    def prototypes(q):
        weights = (normalize(sx.transform(q)) @ normalize(za).T * 12).softmax(1)
        return sy.inverse(weights @ zb)

    if not historical:
        return {
            "zero_prior_ridge": ridge,
            "wip": wip,
            "procrustes": fit(a, b, "procrustes"),
        }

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


def top_ranks(scores, ids, *, historical=False):
    """One-based position among the top ten, with zero denoting a miss."""
    if not historical:
        # Break exact score ties by immutable document ID.
        target = scores.gather(1, ids[:, None])
        earlier = torch.arange(scores.size(1), device=scores.device) < ids[:, None]
        rank = 1 + ((scores > target) | ((scores == target) & earlier)).sum(1)
        return torch.where(rank <= 10, rank, 0)
    top = scores.topk(min(10, scores.shape[1])).indices
    matches = top == ids[:, None]
    return (matches * torch.arange(1, top.shape[1] + 1, device=top.device)).sum(1)


def retrieved_ids(scores):
    """Stable top ten by score and then by frozen document ID."""
    return scores.argsort(dim=1, descending=True, stable=True)[:, :10].contiguous()


def rank_metrics(ranks):
    ranks = np.asarray(ranks)
    return {
        **{f"r{k}": float(((ranks > 0) & (ranks <= k)).mean()) for k in (1, 5, 10)},
        "mrr10": float(np.where((ranks > 0) & (ranks <= 10), 1 / np.maximum(ranks, 1), 0).mean()),
    }


def compare_replay(cells, reference):
    def key(row):
        return tuple(row[k] for k in ("source", "target", "method", "anchors", "metric"))

    measured = {key(row): row for row in cells}
    if (
        len(cells) != len(measured)
        or set(measured) != {key(row) for row in reference}
        or len(measured) != len(reference)
    ):
        raise ValueError("Incomplete migration replay")
    errors = [
        abs(measured[key(row)][metric] - row[metric])
        for row in reference
        for metric in ("r5", "post_write_r5")
    ]
    return {
        "reference": "results/phase2/migration.json",
        "values_checked": len(errors),
        "identical": errors.count(0),
        "max_absolute_error": max(errors),
        "passed": all(error == 0 for error in errors),
    }


def hits(q, bank, ids, correction=None):
    sim = normalize(q.float()) @ bank.T
    if correction is not None:
        sim = 2 * sim - correction
    return (sim.topk(5).indices == ids[:, None]).any(1)


def geodesic_map(x, y, sx, sy):
    sx, sy = anchor_spaces(sx, sy, len(x))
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


def bounded_wip_diagnostic(arms, ids):
    """Fixed 50-anchor, closed-form correction on the historical synthetic cache."""
    rows = []
    x = arms["mpnet"]
    source = Whitening.fit(x[:1024], 64, 0.1)
    for name in ("jepa", "minilm"):
        y = arms[name]
        target = Whitening.fit(y[:1024], 58 if name == "jepa" else 64, 0.1)
        sx, sy = anchor_spaces(source, target, 50)
        for seed in SEEDS:
            train = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))[:50]
            mapper = fit(sx.transform(x[train]), sy.transform(y[train]))
            writes = sy.inverse(mapper(sx.transform(x[10768:11024])))
            query = sy.inverse(mapper(sx.transform(x[11024:])))
            bank = normalize(torch.cat((y[1024:10768], writes.float())))
            ranks = top_ranks(normalize(query.float()) @ bank.T, ids)
            rows.append(
                {
                    "source": "mpnet",
                    "target": name,
                    "anchors": 50,
                    "seed": seed,
                    "rank": len(sx.scales),
                    "metric": "cosine",
                    **rank_metrics(ranks[:512].numpy()),
                }
            )
    return rows


def run(
    out,
    cache,
    legacy_control=False,
    whitened_metric=False,
    geodesic=False,
    *,
    replay=False,
    corpus=None,
    selection_sha256=None,
):
    if corpus:
        rows = corpus_rows(corpus)
    else:
        rows = pairs()
    docs, queries = zip(*rows)
    # 1024 calibration concepts, then 10k frozen document IDs; the last
    # 256 are evaluated separately as post-switch writes.
    ids = query_ids()
    query_text = [queries[1024 + i] for i in ids.tolist()]
    lexical = lexical_hits(docs[1024:], query_text, ids.numpy()).mean()
    if corpus != "paws" and lexical >= 0.30:
        raise ValueError(f"BM25 R@10 {lexical} exceeds corpus qualification")
    arms = {}
    if not replay:
        cache.mkdir(parents=True, exist_ok=True)
    from .reader import checkpoint_identity
    from .stream import digest

    for arm in ("jepa", "mpnet", "minilm"):
        key = digest([docs, query_text, checkpoint_identity(arm)])
        path = cache / f"{arm}-{key}.pt"
        if replay and not path.is_file():
            raise FileNotFoundError(f"Missing historical vector cache {path}")
        if not path.exists():
            enc = Encoder(arm, max_length=512)
            data = enc.encode(list(docs) + query_text, batch_size=64)
            del enc
            torch.save(data, path)
        arms[arm] = torch.load(path, weights_only=True, map_location="cpu")
    pca = Whitening.fit(arms["mpnet"][:1024], 384, 0.1, adaptive=False)
    arms["pca"] = ((arms["mpnet"].double() - pca.center) @ pca.axes).float()
    (out.parent if replay else out).mkdir(parents=True, exist_ok=True)
    summary = {
        "bm25_r10": float(lexical),
        "store_size": 10000,
        "seeds": SEEDS,
        "mini_vec2vec": "ineligible: fewer than 50000 diverse bootstrap documents",
        "cells": [],
    }
    transforms = {
        k: Whitening.fit(v[:1024], 64, 0.1, adaptive=bool(corpus))
        for k, v in arms.items()
        if not corpus or k != "jepa"
    }
    graphs = (
        {} if corpus else {k: spectral(w.transform(arms[k][:1024])) for k, w in transforms.items()}
    )
    directions = list(permutations(("mpnet", "minilm", "jepa"), 2)) + [
        ("mpnet", "pca"),
        ("pca", "mpnet"),
    ]
    if corpus:
        directions = [d for d in directions if set(d) != {"jepa", "minilm"}]
    experiment = (
        "migration-geodesic"
        if geodesic
        else "migration-legacy"
        if legacy_control
        else "migration-whitened"
        if whitened_metric
        else "migration"
    )
    with (
        nullcontext(None)
        if replay
        else gzip.open(out / f"{experiment}-paired.jsonl.gz", "wt", encoding="utf-8")
    ) as log:
        for src, dst in directions:
            jepa_stress = corpus and "jepa" in (src, dst)
            if jepa_stress and experiment != "migration":
                continue
            x, y = arms[src][:1024], arms[dst][:1024]
            oldbank = normalize(arms[dst][1024:11024].float())
            oldquery = arms[dst][11024:]
            newquery = arms[src][11024:]
            native = hits(oldquery, oldbank, ids)
            accum = {}
            native_by_metric = {"cosine": [], "csls": []}
            native_scores = normalize(oldquery.float()) @ oldbank.T
            for seed in SEEDS:
                perm = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))
                native_density = (
                    (oldbank @ normalize(y[perm[512:]].float()).T).topk(10).values.mean(1)
                )
                native_top = {}
                for name, scores in (
                    ("cosine", native_scores),
                    ("csls", 2 * native_scores - native_density),
                ):
                    if corpus:
                        native_top[name] = retrieved_ids(scores).tolist()
                    native_by_metric[name].append(
                        top_ranks(scores, ids, historical=not corpus).numpy()
                    )
                for n in ((5, 10, 50, 300) if jepa_stress else (0, 5, 10, 50, 300)):
                    if jepa_stress:
                        maps = {"zero_prior_ridge": fit(x[perm[:n]], y[perm[:n]])}
                    elif geodesic and n:
                        maps = {
                            "geodesic": geodesic_map(
                                x[perm[:n]],
                                y[perm[:n]],
                                transforms[src],
                                transforms[dst],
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
                            graphs.get(src),
                            graphs.get(dst),
                            historical=not corpus,
                        )
                        if whitened_metric:
                            maps = (
                                {"wip_dual": maps["wip"]}
                                if corpus
                                else {
                                    k: v for k, v in maps.items() if k in ("wip", "prototype_wip")
                                }
                            )
                    else:
                        if whitened_metric or geodesic:
                            continue
                        # Explicit untrained coordinate baseline (rectangular identity).
                        eye = torch.eye(x.size(1), y.size(1))
                        maps = {"untrained": lambda q, p=eye: q @ p}
                    for method, mapping in maps.items():
                        # Preserve every existing index row; append mapped writes only.
                        bank = torch.cat(
                            (
                                oldbank[:9744],
                                normalize(mapping(arms[src][10768:11024]).float()),
                            )
                        )
                        mapped = mapping(newquery)
                        support = normalize(mapping(x[perm[512:]]).float())
                        if whitened_metric or geodesic:
                            whitening = (
                                transforms[dst].truncated(
                                    min(64, n - 1, len(transforms[src].scales))
                                )
                                if corpus
                                else transforms[dst]
                            )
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
                            ranks = top_ranks(score, ids, historical=not corpus)
                            result = (ranks > 0) & (ranks <= 5)
                            key = (n, method, metric)
                            accum.setdefault(key, []).append(ranks.numpy())
                            if log is None:
                                continue
                            evidence = {}
                            if corpus:
                                evidence = {
                                    "top10_ids": retrieved_ids(score).tolist(),
                                    "native_top10_ids": native_top[metric],
                                }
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
                                        "rank_at_10": ranks.tolist(),
                                        "selection_sha256": selection_sha256,
                                        **evidence,
                                        "top1_ids": score.argmax(1).tolist(),
                                        "native": (
                                            (native_by_metric[metric][-1] > 0)
                                            & (native_by_metric[metric][-1] <= 5)
                                        )
                                        .astype(int)
                                        .tolist()
                                        if corpus
                                        else native.int().tolist(),
                                    }
                                )
                                + "\n"
                            )
            for (n, method, metric), samples in accum.items():
                ranks = np.stack(samples, axis=1)
                values = (ranks > 0) & (ranks <= 5)
                base = np.broadcast_to(native.numpy()[:, None], values.shape)
                if corpus:
                    native_ranks = np.stack(native_by_metric[metric], axis=1)
                    base = (native_ranks > 0) & (native_ranks <= 5)
                summary["cells"].append(
                    {
                        "source": src,
                        "target": dst,
                        "anchors": n,
                        "method": method,
                        "metric": metric,
                        **rank_metrics(ranks[:512]),
                        **{
                            "post_write_" + key: val
                            for key, val in rank_metrics(ranks[512:]).items()
                        },
                        **{
                            "native_" + key: val
                            for key, val in rank_metrics(
                                np.stack(native_by_metric[metric])[:, :512]
                            ).items()
                        },
                        **(
                            {"corpus": corpus}
                            if corpus
                            else {"native_r5": float(base[:512].mean())}
                        ),
                        "paired_native": paired_interval(values[:512], base[:512]),
                    }
                )
            print(f"Finished {src} -> {dst}", flush=True)
    if replay:
        summary["bounded_wip"] = bounded_wip_diagnostic(arms, ids)
        expected = json.loads(Path("results/phase2/migration.json").read_text())["cells"]
        summary.update(compare_replay(summary["cells"], expected))
        write_json(out, summary)
    else:
        write_json(out / f"{experiment}.json", summary)
    return summary


def select_on_calibration(x, y, queries):
    """Choose one non-ridge candidate on 512 held-out PAWS calibration concepts."""
    if len(x) != 1024 or len(y) != 1024 or len(queries) != 512:
        raise ValueError("Method selection requires the registered calibration partition")
    sx, sy = [Whitening.fit(v[:512], 64, 0.1) for v in (x, y)]
    bank = normalize(y[512:].float())
    ids = torch.arange(512)
    candidates = ("procrustes", "wip")
    scores = {name: [] for name in candidates}
    for seed in SEEDS:
        train = torch.randperm(512, generator=torch.Generator().manual_seed(seed))[:50]
        methods = mappings(x[:512], y[:512], train, sx, sy, None, None)
        for name in candidates:
            mapping = methods[name]
            density = (bank @ normalize(mapping(x[:512]).float()).T).topk(10).values.mean(1)
            csls = 2 * normalize(mapping(queries).float()) @ bank.T - density
            ranks = top_ranks(csls, ids)
            scores[name].append(int(((ranks > 0) & (ranks <= 5)).sum()))
    # Tie break is fixed by the candidate list.
    return {
        "selected": max(candidates, key=lambda name: sum(scores[name])),
        "candidates": list(candidates),
        "r5_counts": scores,
        "seeds": SEEDS,
        "fit_clusters": 512,
        "validation_clusters": 512,
        "corpus": "paws",
    }


def freeze_selection(out):
    rows = corpus_rows("paws")[:1024]
    docs, queries = zip(*rows)
    encoder = Encoder("mpnet", max_length=512)
    x = encoder.encode(list(docs) + list(queries[512:]))
    del encoder
    encoder = Encoder("minilm", max_length=512)
    y = encoder.encode(list(docs))
    report = select_on_calibration(x[:1024], y, x[1024:])
    report["cluster_sha256"] = hashlib.sha256(
        json.dumps(rows, ensure_ascii=False).encode()
    ).hexdigest()
    blob = json.dumps(report, sort_keys=True, indent=2).encode()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "migration-selection.json"
    try:
        with path.open("xb") as target:
            target.write(blob)
    except FileExistsError:
        if path.read_bytes() != blob:
            raise ValueError("The frozen calibration selection differs")
    return hashlib.sha256(blob).hexdigest()


def phase3(out, cache, corpora):
    if len(set(corpora)) != len(corpora):
        raise ValueError("Duplicate corpus")
    selection = freeze_selection(out)
    cells = []
    for corpus in corpora:
        for mode in (
            {},
            {"legacy_control": True},
            {"whitened_metric": True},
            {"geodesic": True},
        ):
            summary = run(out / corpus, cache, corpus=corpus, selection_sha256=selection, **mode)
            cells.extend(
                row for row in summary["cells"] if not mode or row["method"] != "untrained"
            )
    report = {
        "cells": cells,
        "seeds": SEEDS,
        "corpora": list(corpora),
        "selection_sha256": selection,
    }
    for src, dst in (("mpnet", "minilm"), ("minilm", "mpnet"), ("jepa", "mpnet")):
        report[f"{src}_to_{dst}_n300_r1"] = min(
            row["r1"]
            for row in cells
            if (
                row["source"],
                row["target"],
                row["anchors"],
                row["method"],
                row["metric"],
            )
            == (src, dst, 300, "zero_prior_ridge", "csls")
        )
    write_json(out / "migration-v3.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--legacy-control", action="store_true")
    methods.add_argument("--whitened-metric", action="store_true")
    methods.add_argument("--geodesic", action="store_true")
    parser.add_argument("--corpus", choices=PHASE3_CORPORA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase3", action="store_true")
    parser.add_argument("--corpora", nargs="+", choices=PHASE3_CORPORA, default=PHASE3_CORPORA)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    mode.add_argument("--replay-phase2", type=Path)
    mode.add_argument("--audit-paws-cache", action="store_true")
    mode.add_argument("--diag-jepa", action="store_true")
    parser.add_argument("--exclude-qqp", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if tuple(args.seeds) != SEEDS:
        parser.error("Registered seeds are 7 17 29")
    cache = args.cache or Path(
        "runs/phase3-migration" if args.corpus or args.phase3 else "runs/phase2-migration"
    )
    if args.phase3:
        from scripts.verify_phase3 import require_stage_zero
        require_stage_zero(args.out)
        phase3(args.out, cache, args.corpora)
        raise SystemExit(0)
    if args.replay_phase2:
        report = run(args.out, args.replay_phase2, replay=True)
        raise SystemExit(0 if report["passed"] else 1)
    if args.audit_paws_cache:
        if not args.exclude_qqp:
            parser.error("PAWS audit requires --exclude-qqp")
        report = paws_audit()
        write_json(args.out, report)
        raise SystemExit(0 if report["passed"] else 1)
    if args.diag_jepa:
        from .phase2_geometry import cpu_diag

        write_json(args.out, cpu_diag(58))
    else:
        if args.corpus:
            from scripts.verify_phase3 import require_stage_zero
            require_stage_zero(args.out)
        run(
            args.out,
            cache,
            args.legacy_control,
            args.whitened_metric,
            args.geodesic,
            corpus=args.corpus,
        )
