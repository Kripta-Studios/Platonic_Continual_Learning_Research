import itertools
import unittest

import numpy as np
import torch

from pcl.iterative_inversion import top_codes
from pcl.qcam import QCAM
from pcl.view_search import fit_matrix


class ResearchControls(unittest.TestCase):
    def test_budgeted_archive_search_agrees_with_brute_force(self):
        scores = np.random.default_rng(7051).normal(size=(4, 10))
        brute = sorted(
            itertools.product(range(10), repeat=4),
            key=lambda digits: -sum(scores[i, d] for i, d in enumerate(digits)),
        )
        self.assertEqual(top_codes(scores, 8), ["".join(map(str, digits)) for digits in brute[:8]])

    def test_view_map_does_not_see_evaluation_rows(self):
        rng = torch.Generator().manual_seed(7)
        x, y = torch.randn(10, 4, generator=rng), torch.randn(10, 7, generator=rng)
        a, b, _ = fit_matrix(x, y, 5)
        y[5:] += 300
        c, d, _ = fit_matrix(x, y, 5)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
        self.assertEqual(a.shape, (4, 7))

    def test_qcam_ignores_padded_memory_and_query_states(self):
        torch.manual_seed(7)
        model = QCAM(12, width=16).eval()
        q, m = torch.randn(1, 2, 128), torch.randn(1, 3, 128)
        qpad, mpad = torch.tensor([[False, True]]), torch.tensor([[False, False, True]])
        x = model(q, m, qpad, mpad)
        q[:, 1] += 100
        m[:, 2] -= 50
        torch.testing.assert_close(x, model(q, m, qpad, mpad))
        self.assertEqual(x.shape, (1, 16, 12))
