"""Offline Phase 3 migration contracts and frozen-vector regression tests."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn.functional import normalize

from pcl.alignment import fit
from pcl.geometry import Whitening
from pcl.migration import (
    anchor_spaces,
    compare_replay,
    mappings,
    rank_metrics,
    top_ranks,
)
from pcl.migration_data import (
    corpus_rows,
    lexical_hits,
    paws_audit,
    paws_components,
    query_ids,
    sentence_key,
)
from pcl.models import Encoder
from pcl.phase2_geometry import cpu_diag, split_subjects


def test_spectral_floor_and_partition_isolation():
    generator = torch.Generator().manual_seed(7)
    values = torch.randn(400, 80, generator=generator, dtype=torch.float64)
    values[:, 0] *= 100
    values[:, 10:] *= 0.0001
    w = Whitening.fit(values, 58, 0.1)
    spectrum = torch.linalg.svdvals(values - values.mean(0)).square() / 399
    assert len(w.scales) == min(58, int((spectrum >= 0.1 * spectrum.sum() / 80).sum()))
    assert w.transform(values).var(0).sum() <= 2 * len(w.scales)
    rows = [json.loads(line) for line in Path("results/e2/facts.jsonl").read_text().splitlines()]
    fit_ids, val, test = split_subjects(rows)
    assert (len(fit_ids), len(val), len(test)) == (384, 128, 256)
    rows[test[0]]["subject"] = rows[val[0]]["subject"]
    with pytest.raises(ValueError, match="share subjects"):
        split_subjects(rows)


def test_real_jepa_diagnostic_reports_observed_threshold():
    result = cpu_diag(58)
    assert result["rank"] == 58
    assert result["fit_var"] > 0
    assert result["variance_ratio"] == pytest.approx(result["test_var"] / result["fit_var"])
    assert result["passed"] == (result["test_var"] <= 2 * result["fit_var"])


@pytest.mark.parametrize("n", [5, 10, 50])
def test_anchor_rank_and_ridge(n):
    rng = torch.Generator().manual_seed(7)
    x, y = [torch.randn(100, d, generator=rng) for d in (65, 72)]
    wx, wy = [Whitening.fit(t, 64, 0.1) for t in (x, y)]
    sx, sy = anchor_spaces(wx, wy, n)
    assert len(sx.scales) == len(sy.scales) == n - 1
    train = torch.arange(n)
    methods = mappings(x, y, train, wx, wy, None, None)
    torch.testing.assert_close(methods["zero_prior_ridge"](x[n:]), fit(x[:n], y[:n])(x[n:]))
    actual = methods["wip"](x[n:])
    torch.testing.assert_close(sy.inverse(sy.transform(actual)), actual)


def test_cosine_csls_ties_and_metrics():
    # The zero score for all items verifies the frozen document-ID tie break.
    sim = torch.zeros(4, 12)
    target = torch.tensor([0, 4, 9, 10])
    cosine = top_ranks(sim, target)
    assert cosine.tolist() == [1, 5, 10, 0]
    assert rank_metrics(cosine) == {
        "r1": 0.25,
        "r5": 0.5,
        "r10": 0.75,
        "mrr10": (1 + 1 / 5 + 1 / 10) / 4,
    }
    density = torch.arange(12, 0, -1, dtype=torch.float32)
    assert top_ranks(2 * sim - density, target).tolist() == [0, 8, 3, 2]


def test_replay_historical_cache_without_encoder():
    cache = Path("runs/phase2-migration")
    target = torch.load(next(cache.glob("minilm-*.pt")), weights_only=True, map_location="cpu")
    source = torch.load(next(cache.glob("mpnet-*.pt")), weights_only=True, map_location="cpu")
    # The 0-anchor rectangular identity truncates each source vector to 384 coordinates.
    bank = normalize(torch.cat((target[1024:10768], source[10768:11024, : target.size(1)])))
    query = normalize(source[11024:, : target.size(1)])
    ranks = top_ranks(query @ bank.T, query_ids(), historical=True)
    ref = json.loads(Path("results/phase2/migration.json").read_text())
    cell = next(
        c
        for c in ref["cells"]
        if (c["source"], c["target"], c["method"], c["metric"])
        == ("mpnet", "minilm", "untrained", "cosine")
    )
    row = {
        **cell,
        **rank_metrics(ranks[:512]),
        "post_write_r5": rank_metrics(ranks[512:])["r5"],
    }
    assert compare_replay([row], [cell])["identical"] == 2
    assert not compare_replay([{**row, "r5": row["r5"] + 0.1}], [cell])["passed"]


def test_positive_components_and_distractor_exclusion():
    edges = [("a", " B", 1), ("b", "c", 1), ("D", "e", 1), ("a", "f", 0), ("d", "f", 0)]
    rows = [{"sentence1": a, "sentence2": b, "label": y} for a, b, y in edges]
    components, negatives = paws_components(rows)
    assert components == [("a", " B"), ("D", "e")]
    assert negatives == {sentence_key("f"): "f"}


def test_paws_partitions_and_qqp_exclusion():
    audit = paws_audit()
    assert audit["passed"] and audit["qqp_overlap"] == 0
    assert (audit["positive_clusters"], audit["negative_pairs"]) == (2228, 4464)
    assert audit["reserve_clusters"] == 436 and audit["negative_only_sentences"] == 939
    rows = corpus_rows("paws")
    ids = query_ids().tolist()
    groups = [
        rows[:1024],
        [rows[1024 + i] for i in ids[:512]],
        [rows[1024 + i] for i in ids[512:]],
    ]
    keys = [{sentence_key(t) for pair in group for t in pair} for group in groups]
    assert all(not (a & b) for i, a in enumerate(keys) for b in keys[i + 1 :])
    targets = set(ids)
    filler = {sentence_key(t) for i, (t, _) in enumerate(rows[1024:]) if i not in targets}
    assert len(filler) == 9232 and filler.isdisjoint(set.union(*keys))


def test_factual_qualification():
    rows = corpus_rows("factual")  # Includes exhaustive QQP hash-intersection check.
    docs, queries = zip(*rows)
    ids = query_ids().numpy()
    assert len(set(docs)) == len(set(queries)) == 11024
    assert lexical_hits(docs[1024:], [queries[1024 + i] for i in ids], ids).mean() < 0.3
    with pytest.raises(ValueError, match="Unregistered"):
        corpus_rows("qqp")


@pytest.mark.parametrize("name", ["mpnet", "minilm", "jepa"])
def test_padding_invariance_offline_512(name):
    encoder = Encoder(name, "cpu", max_length=512)
    count = 512 - encoder.tokenizer.num_special_tokens_to_add(pair=False)
    long = " ".join(["a"] * count)
    assert len(encoder.tokenizer(long).input_ids) == 512
    samples = ["The material of unit u1 is steel.", long]
    torch.testing.assert_close(
        encoder.encode(samples, batch_size=1),
        encoder.encode(samples, batch_size=2),
        atol=2e-5,
        rtol=2e-4,
    )


def test_track_a_reconstructed_ranks_and_selection():
    import numpy as np

    from pcl.migration import select_on_calibration
    from scripts.verify_phase3_migration import ranks_from_documents

    docs = np.arange(30).reshape(3, 10)
    ids = np.array([3, 11, 0])
    assert ranks_from_documents(docs, ids).tolist() == [4, 2, 0]
    docs[1, 0] = docs[1, 1]
    with pytest.raises(ValueError, match="Invalid top-ten"):
        ranks_from_documents(docs, ids)
    rng = torch.Generator().manual_seed(7)
    values = torch.randn(1024, 8, generator=rng)
    result = select_on_calibration(values, values, values[512:])
    assert result["selected"] in ("procrustes", "wip")
    assert result["r5_counts"][result["selected"]] == [512, 512, 512]
    with pytest.raises(ValueError, match="calibration partition"):
        select_on_calibration(values, values, values)


def test_phase2_verifier_reads_legacy_and_full_ranks(tmp_path):
    import gzip

    from scripts.verify_phase2 import verify_migration

    ranks = [1, 5, 8, 0] * 192
    hits = [int(0 < r <= 5) for r in ranks]
    unit = {
        "source": "mpnet",
        "target": "minilm",
        "method": "ridge",
        "metric": "csls",
        "anchors": 50,
    }
    summary = {**unit, "r5": 0.5, "post_write_r5": 0.5, "native_r5": 0.5}
    records = [
        {**unit, "seed": seed, "ids": list(range(768)), "hits": hits, "native": hits}
        for seed in (7, 17, 29)
    ]

    def write():
        (tmp_path / "migration.json").write_text(
            json.dumps({"store_size": 10000, "bm25_r10": 0.1, "cells": [summary]})
        )
        with gzip.open(tmp_path / "migration-paired.jsonl.gz", "wt") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")

    write()
    assert len(verify_migration(tmp_path, "migration")) == 1
    for row in records:
        row["rank_at_10"] = ranks
    for prefix in ("", "post_write_"):
        summary.update({prefix + k: v for k, v in rank_metrics(ranks).items()})
    write()
    assert len(verify_migration(tmp_path, "migration")) == 1
    summary["post_write_mrr10"] = 0.0
    write()
    with pytest.raises(ValueError, match="post_write_mrr10"):
        verify_migration(tmp_path, "migration")
