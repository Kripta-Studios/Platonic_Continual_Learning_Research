"""Matched bootstrap over independent items, keeping repeated seed observations together."""

import numpy as np


def paired_interval(treatment, control, seed=7, draws=2000):
    x, y = np.asarray(treatment, dtype=float), np.asarray(control, dtype=float)
    if x.shape != y.shape or x.ndim not in (1, 2) or not x.size or draws < 2:
        raise ValueError("Expected matched item or item-by-seed arrays")
    delta = (x - y).reshape(len(x), -1).mean(axis=1)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite observation")
    rng = np.random.default_rng(seed)
    samples = [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(draws)]
    return {
        "difference": float(delta.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }
