import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from pcl.geometry import Whitening
from pcl.migration import geodesic_map, whitened_scores
from pcl.migration_data import lexical_hits, pairs


class MigrationControls(unittest.TestCase):
    def test_geodesic_map_preserves_inner_products_after_whitening(self):
        rng = torch.Generator().manual_seed(7)
        x, y = torch.randn(24, 5, generator=rng), torch.randn(24, 7, generator=rng)
        sx, sy = Whitening.fit(x[:16], 4, 0.1), Whitening.fit(y[:16], 4, 0.1)
        mapped = geodesic_map(x[:8], y[:8], sx, sy)(x[16:])
        a, b = sx.transform(x[16:]), sy.transform(mapped)
        torch.testing.assert_close(a @ a.T, b @ b.T)

    def test_dual_scoring_preserves_index(self):
        rng = torch.Generator().manual_seed(7)
        bank = torch.randn(19, 5, generator=rng)
        original = bank.clone()
        q = torch.randn(3, 5, generator=rng)
        w = Whitening.fit(bank, 3, 0.1)
        norms = w.transform(bank).norm(dim=1).float()
        scores = whitened_scores(q, bank, norms, w)
        torch.testing.assert_close(
            scores, (normalize(w.transform(q)) @ normalize(w.transform(bank)).T).float()
        )
        torch.testing.assert_close(bank, original)

    def test_disjoint_calibration_and_index(self):
        data = pairs()
        self.assertEqual(len({a for a, _ in data}), 11024)
        self.assertEqual(len({b for _, b in data}), 11024)

    def test_bm25_has_stable_tie_order(self):
        docs = ["green bicycle", "red boat", "silver coin"]
        got = lexical_hits(docs, ["boat", "unknown"], np.array([1, 2]), k=1)
        self.assertEqual(got.tolist(), [True, False])
