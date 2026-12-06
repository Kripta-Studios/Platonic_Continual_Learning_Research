import unittest

from pcl.belief_store import AdaptiveSupport, BeliefStore, Claim, reciprocal_rank_fusion
from pcl.oaks_phase2 import answer
from pcl.stream_v2 import decode, world


class TemporalTests(unittest.TestCase):
    def test_revision_and_reversal_respect_observation_time(self):
        store = BeliefStore()
        for id, value, t, deps in [
            ("a", "old", 1, ()),
            ("b", "new", 2, ()),
            ("c", "derived", 3, ("b",)),
        ]:
            store.add(
                Claim(
                    id,
                    "unit",
                    "field" if id != "c" else "derived",
                    value,
                    t,
                    t,
                    "source",
                    0.9,
                    deps,
                )
            )
        store.revise("b", 4, -4.0)
        self.assertEqual(store.values("unit", "field", 2, 3), ["new"])
        self.assertEqual(store.values("unit", "field", 2, 4), ["old"])
        self.assertEqual(store.values("unit", "derived", 3, 4), [])
        store.revise("b", 5, 4.0)
        self.assertEqual(store.values("unit", "derived", 3, 5), ["derived"])

    def test_historical_and_delayed(self):
        aliases, sentences, cases = world(0)
        store = BeliefStore(["visit"])
        for t, s in enumerate(sentences, 1):
            store.add(decode(s, aliases, t, 5 if t == 4 else t))
        for _, op, sub, rel, v, t, arg, gold in cases:
            self.assertEqual(store.answer(op, aliases.get(sub, sub), rel, v, t, arg), gold)

    def test_replacement_invalidates_and_reversal_restores_dependency(self):
        store = BeliefStore()
        store.add(Claim("old", "A", "lead", "B", 1, 1, "source"))
        store.add(Claim("result", "A", "place", "town", 2, 2, "derived", depends=("old",)))
        store.add(Claim("new", "A", "lead", "C", 3, 5, "correction"))
        self.assertEqual(store.values("A", "place", 3, 4), ["town"])
        self.assertEqual(store.values("A", "place", 3, 5), [])
        store.revise("new", 6, -10)
        self.assertEqual(store.values("A", "place", 3, 6), ["town"])

    def test_fusion_and_support(self):
        self.assertEqual(reciprocal_rank_fusion(["x", "y"], ["y"], ["y"])[0], "y")
        support = AdaptiveSupport([0.2, 0.3, 0.4])
        self.assertFalse(support.accepts(0.5, -1.0, -0.7))
        self.assertTrue(support.accepts(0.5, -0.7, -1.0))
        support.observe(0.1, True)
        self.assertLess(support.alpha, 0.05)

    def test_bridge_uses_order_within_chunk(self):
        events = [
            (1, "location", "Jane", "A"),
            (2, "location", "John", "B"),
            (2, "location", "Jane", "C"),
        ]
        self.assertEqual(answer("Where was Jane the last time John moved to the B?", events), "A")
