"""Unit tests for Phase 4 Experiment A3 (reranking invariants, accounting, PCA-384 isolation)."""
from __future__ import annotations

import torch

from pcl.phase4_migration import add_pca384_control, evaluate_reranking_records, rerank_top5


def test_rerank_top5_invariants_and_tie_break():
    top5 = [10, 20, 30, 40, 50]
    scores = {10: 1.0, 20: 3.0, 30: 3.0, 40: -2.0, 50: 0.5}
    ranked = rerank_top5(top5, scores)
    assert set(ranked) == set(top5)
    assert len(ranked) == 5
    # 20 and 30 tie at 3.0; 20 came earlier in Stage-1 rank so 20 must win
    assert ranked == [20, 30, 10, 50, 40]


def test_evaluate_reranking_counts_rescues_vs_degradations():
    records = []
    # 4 items per seed across 2 seeds; item 0 kept_hit, 1 rescued, 2 degraded, 3 still_miss, 4 unreachable
    specs = [
        (0, 100, [100, 101, 102, 103, 104], [5.0, 1.0, 0.0, 0.0, 0.0]),  # kept_hit
        (1, 202, [200, 201, 202, 203, 204], [1.0, 2.0, 9.0, 0.0, 0.0]),  # rescued (s1=3 -> s2=1)
        (2, 300, [300, 301, 302, 303, 304], [1.0, 8.0, 0.0, 0.0, 0.0]),  # degraded (s1=1 -> s2=2)
        (3, 403, [400, 401, 402, 403, 404], [5.0, 1.0, 2.0, 3.0, 0.0]),  # still_miss (s1=4 -> s2=2)
        (4, 999, [500, 501, 502, 503, 504], [5.0, 4.0, 3.0, 2.0, 1.0]),  # unreachable
    ]
    score_lookup = {}
    for seed in (7, 17):
        for q_idx, gold, top5, scs in specs:
            q_text = f"q{q_idx}"
            c_texts = [f"d{cid}" for cid in top5]
            for d, s in zip(c_texts, scs, strict=True):
                score_lookup[(q_text, d)] = s
            records.append({
                "corpus": "paws",
                "reranker": "mock",
                "source": "a",
                "target": "b",
                "seed": seed,
                "q_idx": q_idx,
                "split": "pre_change",
                "gold_id": gold,
                "top5_ids": top5,
                "query_text": q_text,
                "cand_texts": c_texts,
            })
    summary, out = evaluate_reranking_records(records, score_lookup)
    assert len(out) == 10
    s = summary["a->b/pre_change"]
    assert s["stage1_r1"] == 0.4
    assert s["stage2_r1"] == 0.4
    assert s["stage1_r5"] == 0.8
    assert s["stage2_r5"] == 0.8
    assert s["transitions"] == {
        "kept_hit": 2,
        "rescued": 2,
        "degraded": 2,
        "still_miss_in_top5": 2,
        "unreachable": 2,
    }
    assert s["misses_with_gold_in_top5"] == 4
    assert s["rescue_rate"] == 0.5
    assert s["net_rescued"] == 0


def test_pca384_fits_only_on_calibration_prefix():
    torch.manual_seed(0)
    vecs = torch.randn(1200, 512)
    vecs_mut = vecs.clone()
    # Modifying rows after 1024 must NOT alter projected [:1024] outputs
    vecs_mut[1024:] += 50.0
    p1 = add_pca384_control(vecs, 384)
    p2 = add_pca384_control(vecs_mut, 384)
    assert p1.shape == (1200, 384)
    assert torch.allclose(p1[:1024], p2[:1024], atol=1e-6)
