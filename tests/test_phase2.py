import unittest

import torch

from pcl.alignment import fit
from pcl.geometry import Whitening, neighbors
from pcl.oaks_simple_state import event_at, question_key
from pcl.protocol import validate_panel
from pcl.reader import Projector
from pcl.stats import paired_interval


class PhaseTwoTests(unittest.TestCase):
    def test_rectangular_off_span_query_maps_to_target_mean(self):
        x = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        y = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
        mapping = fit(x, y)
        torch.testing.assert_close(mapping(torch.tensor([0.5, 200.0])), y.double().mean(0))

    def test_whitening_inverse_and_translation(self):
        x = torch.randn(24, 4, generator=torch.Generator().manual_seed(7)).double()
        whitening = Whitening.fit(x, 4, 0.1)
        torch.testing.assert_close(whitening.inverse(whitening.transform(x)), x)
        self.assertEqual(neighbors(x, 3), neighbors(x + 100, 3))
        with self.assertRaises(ValueError):
            Whitening.fit(torch.zeros(8, 3), 2, 0.1)

    def test_clustered_pairing(self):
        self.assertEqual(paired_interval([[2, 2], [4, 4]], [[1, 1], [3, 3]])["ci95"], [1.0, 1.0])
        rows = [{"seed": s, "stratum": "color", "item": i} for s in (7, 17, 29) for i in range(256)]
        validate_panel(rows)
        with self.assertRaises(ValueError):
            validate_panel(rows[:-1])

    def test_projector_condition_and_gradient(self):
        x = torch.randn(10, 4)
        projector = Projector(4, 16)
        projector.condition(x, "center-rms")
        out = projector(x)
        self.assertEqual(tuple(out.shape), (10, 8, 16))
        out.square().mean().backward()
        self.assertGreater(float(projector[0].weight.grad.norm()), 0)

    def test_oaks_location_event_and_query_share_key(self):
        key, value = event_at({"id": "test", "text": "Mary moved to the kitchen."})
        self.assertEqual(key, question_key("Where is Mary?"))
        self.assertEqual(value, "kitchen")
