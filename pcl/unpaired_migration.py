"""Bounded mini-vec2vec experiment with 50k diverse, unpaired local QQP questions."""

import argparse
import gzip
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.optimize import quadratic_assignment
from sklearn.cluster import MiniBatchKMeans
from torch.nn.functional import normalize

from .migration import hits
from .migration_data import pairs
from .models import Encoder
from .protocol import SEEDS
from .reader import checkpoint_identity, digest, write_json
from .stream import digest as dataset_digest


def questions(path, *, phase3=False):
    if phase3 and "qqp" in (part.casefold() for part in Path(path).parts) and Path(path).name.casefold().startswith("validation"):
        raise ValueError("Phase 3 excludes QQP validation")
    a = pq.read_table(path, columns=["question1", "question2"]).to_pydict()
    pool = sorted(
        {q.strip() for column in a.values() for q in column if q and 3 <= len(q.split()) <= 32}
    )
    if len(pool) < 50000:
        raise ValueError(f"Only {len(pool)} distinct questions qualify")
    return [pool[i] for i in np.random.default_rng(7051).choice(len(pool), 50000, replace=False)]


def run(folder, cache, source):
    start = time.monotonic()
    texts = questions(source)
    centers, axes, protos, features, bench = {}, {}, {}, {}, {}
    rows = pairs()
    ids = torch.cat(
        (
            torch.randperm(9744, generator=torch.Generator().manual_seed(7))[:512],
            torch.arange(9744, 10000),
        )
    )
    docs, queries = zip(*rows)
    query_text = [queries[1024 + i] for i in ids.tolist()]
    for arm in ("jepa", "mpnet", "minilm"):
        enc = Encoder(arm, max_length=512)
        key = dataset_digest([texts, checkpoint_identity(arm)])
        path = cache / f"qqp-{arm}-{key}.pt"
        if not path.exists():
            # Length bucketing avoids padding a batch to an isolated long question.
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            vectors = enc.encode([texts[i] for i in order], batch_size=96)
            torch.save(vectors[np.argsort(order)], path)
        del enc
        x = torch.load(path, weights_only=True).float()
        centers[arm] = x.mean(0)
        x -= centers[arm]
        _, axes[arm] = torch.linalg.eigh(x.T @ x)
        axes[arm] = axes[arm][:, -128:].contiguous()
        features[arm] = normalize(x @ axes[arm])
        key = dataset_digest([docs, query_text, checkpoint_identity(arm)])
        bench[arm] = torch.load(cache / f"{arm}-{key}.pt", weights_only=True)
    result = []
    with gzip.open(folder / "unpaired-predictions.jsonl.gz", "wt", encoding="utf-8") as log:
        for seed in SEEDS:
            for j, (arm, features_arm) in enumerate(features.items()):
                rng = np.random.default_rng(seed + j * 1024)
                data = features_arm[rng.permutation(len(texts))].numpy()
                km = MiniBatchKMeans(
                    128, batch_size=1024, random_state=seed + j, n_init=1, max_iter=60
                ).fit(data)
                protos[arm] = normalize(torch.from_numpy(km.cluster_centers_))
            for src, dst in permutations(bench, 2):
                if time.monotonic() - start >= 4 * 3600:
                    raise TimeoutError("Four-hour mini-vec2vec budget exhausted")
                a, b = protos[src], protos[dst]
                matching = quadratic_assignment(
                    (a @ a.T).numpy(),
                    (b @ b.T).numpy(),
                    options={"maximize": True, "rng": np.random.default_rng(seed), "maxiter": 30},
                )
                pairs_b = b[matching.col_ind]
                for step in range(8):
                    u, _, vh = torch.linalg.svd(a.T @ pairs_b)
                    rotation = u @ vh
                    pairs_b = b[(a @ rotation @ b.T).argmax(1)]

                def mapped(q, source=src, target=dst, rot=rotation):
                    return ((q - centers[source]) @ axes[source] @ rot) @ axes[target].T + centers[
                        target
                    ]

                bank = normalize(
                    torch.cat((bench[dst][1024:10768], mapped(bench[src][10768:11024])))
                )
                q = mapped(bench[src][11024:])
                correction = (bank @ normalize(mapped(bench[src][:512])).T).topk(10).values.mean(1)
                got = hits(q, bank, ids, correction)
                native = hits(bench[dst][11024:], normalize(bench[dst][1024:11024]), ids)
                result.append(
                    {
                        "source": src,
                        "target": dst,
                        "seed": seed,
                        "r5": float(got[:512].float().mean()),
                        "post_write_r5": float(got[512:].float().mean()),
                        "native_r5": float(native[:512].float().mean()),
                    }
                )
                log.write(
                    json.dumps(dict(**result[-1], ids=ids.tolist(), hits=got.int().tolist())) + "\n"
                )
    write_json(
        folder / "unpaired.json",
        {
            "n_questions": len(texts),
            "file_sha256": digest(source),
            "corpus_sha256": dataset_digest(texts),
            "seconds": time.monotonic() - start,
            "cells": result,
        },
    )


if __name__ == "__main__":
    from huggingface_hub.constants import HF_HUB_CACHE

    default = (
        Path(HF_HUB_CACHE)
        / "datasets--nyu-mll--glue/snapshots/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("runs/phase2-migration"))
    p.add_argument("--source", type=Path, default=default)
    torch.set_num_threads(4)
    args = p.parse_args()
    run(args.folder, args.cache, args.source)
