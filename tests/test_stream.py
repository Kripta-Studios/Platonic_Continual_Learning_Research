import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pcl.stream import Event, Store, UNKNOWN, chronological, solve


def event(tick, subject="meter", relation="voltage", value=23, operation="insert", **kwargs):
    if operation == "retract":
        value, unit, polarity, kind = None, None, None, None
    elif isinstance(value, int):
        unit, polarity, kind = "V", kwargs.pop("polarity", True), "integer"
    else:
        unit, polarity, kind = None, kwargs.pop("polarity", True), "entity"
    return Event("world", f"e{tick}", f"s{tick}", subject, relation, operation, tick, tick,
                 value, unit, polarity, kind, **kwargs)


class StreamStoreTests(unittest.TestCase):
    def test_voltage_intervals_restart_and_idempotence(self):
        rows = [
            event(1), event(2, "other"),
            event(3, value=32, operation="replace", predecessor="e1"),
            event(4, "other-2"), event(5, operation="retract", predecessor="e3"),
        ]
        expected = [None, 23, 23, 32, 32, None]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store.jsonl"
            store = Store(path)
            store.commit(rows)
            before = path.read_bytes()
            store.commit([rows[0]])
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                store.commit([replace(rows[0], value=32)])
            for reader in (store, Store(path)):
                for tick, value in enumerate(expected):
                    eligible = reader.eligible(5, tick)
                    self.assertEqual(eligible, {
                        row.event_id: row for row in chronological(rows, 5, tick).values()
                    })
                    selected = [row.value for row in eligible.values() if row.subject == "meter"]
                    self.assertEqual(selected, [] if value is None else [value])
                self.assertEqual(reader.eligible(2, 2)["e1"].value, 23)

    def test_protection_and_transaction_validation(self):
        store = Store()
        store.commit([event(1, protected=True)])
        with self.assertRaisesRegex(ValueError, "eligible active predecessor"):
            store.commit([event(2, "other"), event(3, operation="retract", predecessor="e1")])
        self.assertEqual(store.tick, 1)
        self.assertEqual(set(store.events), {"e1"})
        with self.assertRaisesRegex(ValueError, "synchronous"):
            store.commit([replace(event(2, "other"), observed_at=3)])

    def test_directed_multivalued_edges_alternatives_and_negative_evidence(self):
        rows = [
            event(1, "origin", "links", "a", edge="a"),
            event(2, "origin", "links", "b", edge="b"),
            event(3, "a", value=23, polarity=False),
            event(4, "b", value=23, polarity=False),
            event(5, "origin", "links", operation="retract", edge="a", predecessor="e1"),
            event(6, "b", value=32, operation="replace", predecessor="e4"),
        ]
        store = Store()
        store.commit(rows)
        old = store.eligible(6, 4)
        answer, supports = solve(old.values(), "origin", "voltage", two_hop=True)
        self.assertEqual(answer, rows[2].answer)
        self.assertEqual(supports, (("e1", "e3"), ("e2", "e4")))
        current = store.eligible(6, 6)
        self.assertEqual(solve(current.values(), "origin", "voltage", two_hop=True),
                         (rows[-1].answer, (("e2", "e6"),)))
        self.assertEqual(solve(current.values(), "b", "voltage", two_hop=True), (UNKNOWN, ()))
        self.assertEqual(solve(current.values(), "origin", "voltage"), (UNKNOWN, ()))


if __name__ == "__main__":
    unittest.main()
