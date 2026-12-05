import unittest

import torch

from pcl.objectives import objective


class ObjectiveTests(unittest.TestCase):
    def test_controlled_losses_have_finite_gradients(self):
        for arm in ("C1", "J1", "Jbad"):
            a = torch.randn(4, 8, requires_grad=True)
            b = torch.randn(4, 8, requires_grad=True)
            objective(a, b, arm).backward()
            self.assertTrue(torch.isfinite(a.grad).all())
            self.assertGreater(a.grad.norm().item(), 0)

