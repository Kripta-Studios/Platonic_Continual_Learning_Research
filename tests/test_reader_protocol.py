import random
import unittest

from pcl.reader import facts, derange
from pcl.temporal_reader import transactions, gate


class ReaderProtocolTests(unittest.TestCase):
    def test_interventions_have_unique_ids_and_distinct_donors(self):
        rows = facts("e2")
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        train_subjects = {r["subject"] for r in rows if r["split"] == "bootstrap"}
        test_subjects = {r["subject"] for r in rows if r["split"] == "evaluation"}
        self.assertFalse(train_subjects & test_subjects)
        for family in ("category", "code"):
            group = [r for r in rows if r["split"] == "evaluation" and
                     r["version"] == 0 and r["family"] == family]
            donors = derange(group, random.Random(7731))
            self.assertEqual(sorted(donors), list(range(len(group))))
            for r, idx in zip(group, donors):
                self.assertNotEqual(r["subject"], group[idx]["subject"])
                self.assertNotEqual(r["answer"], group[idx]["answer"])

    def test_temporal_families_and_gate(self):
        inserts, updates = transactions()
        self.assertEqual(len(updates), 32)
        for i, u in enumerate(updates):
            self.assertEqual(u.predecessor, inserts[i].event_id)
            self.assertNotEqual(u.value, inserts[i].value)
        latent = {"intact": {"exact": 231, "n": 256, "both_correct": 110, "pairs": 128},
                  "intact_minus_deranged": {"ci95": [0.2, 0.9]}}
        summary = {"decoder_unchanged": True, "arms": {"mpnet": {"evaluation": {"category": latent}}},
                   "controls": {"category": {"text": {"exact": 256, "n": 256}}}}
        self.assertTrue(gate(summary, "mpnet"))
        latent["intact"]["exact"] = 230
        self.assertFalse(gate(summary, "mpnet"))

