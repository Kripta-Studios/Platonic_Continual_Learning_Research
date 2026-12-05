from collections import Counter, defaultdict

from pcl.binding_swap import N, ORDERS, SEEDS, TEMPLATES, generate, summarize, word_counts
from pcl.e1 import make_data, measure


def test_binding_swap_preserves_words_and_counterbalances_order():
    rows, subjects = generate()
    _, _, original_entities = make_data()
    assert len(rows) == len(SEEDS) * len(TEMPLATES) * N
    assert len(set(subjects)) == 2 * len(rows)
    assert set(subjects).isdisjoint(original_entities)
    orders = defaultdict(Counter)
    for row in rows:
        first = row["reference_first_subject_index"]
        candidate_first = row["candidate_first_subject_index"]
        orders[row["world"], row["family"]][first, candidate_first] += 1
        assert row["true_values"][0] != row["true_values"][1]
        assert row["foil_values"] == row["true_values"][::-1]
        assert row["positive"] != row["foil"]
        assert word_counts(row["positive"]) == word_counts(row["foil"])
        assert row["scores"]["lexical"]["score"] == 0.5
        # The first value in the reference appears first in exactly one candidate.
        reference_value = row["true_values"][first]
        assert (reference_value == row["true_values"][candidate_first]) != (
            reference_value == row["foil_values"][candidate_first]
        )
    for counts in orders.values():
        assert counts == {(0, 0): N // 4, (0, 1): N // 4, (1, 0): N // 4, (1, 1): N // 4}


def test_binding_swap_paired_interval_for_constant_score_difference():
    rows, _ = generate()
    for row in rows:
        row["scores"]["jepa"] = measure(0.9, 0.8)
        row["scores"]["mpnet"] = measure(0.8, 0.8)
    summary = summarize(rows)
    assert summary["difference_jepa_minus_mpnet"] == 0.5
    assert summary["paired_95_percentile_interval"] == [0.5, 0.5]
    assert set(summary["by_order_stratum"]) == set(ORDERS)
    assert summary["aggregate"]["lexical"]["ties"] == len(rows)
