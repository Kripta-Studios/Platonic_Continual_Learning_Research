import unittest

import torch

from pcl.alignment import fit


class AlignmentTests(unittest.TestCase):
    def test_recovers_affine_rotation_off_anchor_set(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(50, 8, generator=gen, dtype=torch.float64)
        rotation = torch.linalg.qr(x[:8]).Q
        y = x @ rotation + 3
        for method in ["procrustes", "ridge"]:
            mapping = fit(x[:32], y[:32], method, 1e-8)
            torch.testing.assert_close(mapping(x[32:]), y[32:])
        self.assertLessEqual(fit(x[:5], y[:5]).rank, 4)

