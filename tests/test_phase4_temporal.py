"""Unit tests for Phase 4 Experiment A1 (decoupled thresholds, provenance search, disjoint partitions)."""
from __future__ import annotations

from pcl.belief_store import Claim
from pcl.entity_linker import EntityLinker
from pcl.phase4_temporal import (
    BeliefStoreV4,
    NaturalTemporalSearchV4,
    build_partitions_v4,
    world_v4,
)
from pcl.stream_v3 import world as world_v3


def _dummy_vec(text: str):
    import numpy as np

    return np.ones(4, dtype=float) / 2.0


def test_belief_store_v4_decouples_tau_admit_and_tau_conflict():
    # High tau_admit (5.0) must reject weak claim (logodds+grounding = 4.595 + (-2.0) = 2.595 <= 5.0),
    # while two genuinely strong same-valid claims with diff > tau_conflict=0.0 resolve without false conflict,
    # and equal-strength competing claims trigger CONFLICT cleanly!
    store = BeliefStoreV4(tau_admit=3.0, tau_conflict=0.5, detect_conflicts=True)
    # Claim 1: score = 4.595 + 1.0 = 5.595 > 3.0 -> admitted
    store.add(Claim("1", "A", "base", "Rome", 1, 1, "A is in Rome.", grounding=1.0))
    # Claim 2: same valid=1, competing value, score = 4.595 + 0.8 = 5.395 (>3.0), diff=0.2 <= 0.5 -> CONFLICT
    store.add(Claim("2", "A", "base", "Paris", 1, 2, "A is in Paris.", grounding=0.8))
    statuses = {c.id: st for c, st, _ in store.versions("A", "base", 1, 2)}
    assert statuses == {"1": "CONFLICT", "2": "CONFLICT"}

    # With tau_admit=4.0 and tau_conflict=0.0, a much stronger same-valid claim wins cleanly (no 4.0 conflict inflation!)
    store2 = BeliefStoreV4(tau_admit=4.0, tau_conflict=0.0, detect_conflicts=True)
    store2.add(Claim("1", "B", "base", "Lyon", 1, 1, "B is in Lyon.", grounding=1.0))   # 5.595
    store2.add(Claim("2", "B", "base", "Nice", 1, 2, "B is in Nice.", grounding=2.0))   # 6.595 (diff=1.0 > 0.0)
    statuses2 = {c.id: st for c, st, _ in store2.versions("B", "base", 1, 2)}
    assert statuses2["2"] == "ACTIVE"
    assert statuses2["1"] == "SUPERSEDED"


def test_natural_temporal_search_v4_no_empty_defaults_and_preserves_zero_competitor():
    store = BeliefStoreV4(cumulative={"visit"}, tau_admit=-5.0, tau_conflict=0.0)
    linker = EntityLinker(_dummy_vec, 0.5)
    search = NaturalTemporalSearchV4(store, linker, None)

    # Case 1: Empty count must abstain (None), NOT emit 0
    res_empty_cnt = search.execute_with_provenance(
        {"operator": "count", "subject": "UnitX", "relation": "visit", "argument": None},
        "How many visits?",
        5,
        5,
    )
    assert res_empty_cnt.answer is None
    assert res_empty_cnt.coverage_ok is False

    # Case 2: Both operands empty in compare must abstain (None), NOT emit "tie"
    res_empty_cmp = search.execute_with_provenance(
        {"operator": "compare", "subject": "UnitX", "relation": "visit", "argument": "UnitY"},
        "Who visited more?",
        5,
        5,
    )
    assert res_empty_cmp.answer is None
    assert res_empty_cmp.coverage_ok is False

    # Case 3: UnitX has 2 visits, UnitY genuinely has 0 visits with NO gaps -> UnitX wins!
    store.add(Claim("7", "UnitX", "visit", "Rome", 7, 7, "UnitX visited Rome.", grounding=1.0))
    store.add(Claim("8", "UnitX", "visit", "Paris", 8, 8, "UnitX visited Paris.", grounding=1.0))
    res_ok_cmp = search.execute_with_provenance(
        {"operator": "compare", "subject": "UnitX", "relation": "visit", "argument": "UnitY"},
        "Who visited more?",
        8,
        8,
    )
    assert res_ok_cmp.answer == "UnitX"
    assert res_ok_cmp.coverage_ok is True

    # Case 4: Gap on UnitX up to valid=8 forces count and compare to abstain (even though t=8 was present!)
    store.mark_gap(6, 6, ["UnitX"], "Missed visit turn")
    res_gapped_cnt = search.execute_with_provenance(
        {"operator": "count", "subject": "UnitX", "relation": "visit", "argument": None},
        "How many visits?",
        8,
        8,
    )
    res_gapped_cmp = search.execute_with_provenance(
        {"operator": "compare", "subject": "UnitX", "relation": "visit", "argument": "UnitY"},
        "Who visited more?",
        8,
        8,
    )
    assert res_gapped_cnt.answer is None and res_gapped_cnt.has_gap is True
    assert res_gapped_cmp.answer is None and res_gapped_cmp.has_gap is True


def test_world_v4_partitions_are_strictly_disjoint():
    parts = build_partitions_v4(7)
    p3_entities = {c["subject"] for i in range(256) for w in (world_v3(i, False), world_v3(i, True)) for c in w["turns"]}
    ingest_entities = {c["subject"] for w in parts["cal_ingest"] for c in w["turns"]}
    emit_entities = {c["subject"] for w in parts["cal_emit"] for c in w["turns"]}
    test_entities = {c["subject"] for w in parts["test_v4"][7] for c in w["turns"]}
    assert ingest_entities.isdisjoint(emit_entities)
    assert ingest_entities.isdisjoint(test_entities)
    assert emit_entities.isdisjoint(test_entities)
    assert p3_entities.isdisjoint(ingest_entities)
    assert p3_entities.isdisjoint(emit_entities)
    assert p3_entities.isdisjoint(test_entities)
