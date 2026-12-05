"""Map a changed encoder into the reference reader's coordinates using bootstrap anchors."""
from dataclasses import dataclass

import torch


@dataclass
class Alignment:
    source_mean: torch.Tensor
    target_mean: torch.Tensor
    weight: torch.Tensor
    rank: int

    def __call__(self, x):
        return (x.to(self.weight) - self.source_mean) @ self.weight + self.target_mean


def fit(source, reference, method="ridge", penalty=0.1):
    """Fit on paired bootstrap anchors only. Ridge preserves identity off their span."""
    if source.shape != reference.shape or source.ndim != 2 or len(source) < 2:
        raise ValueError("Provide two equal matrices with at least two paired anchors")
    x = source.detach().cpu().double()
    y = reference.detach().cpu().double()
    mu, nu = x.mean(0), y.mean(0)
    x, y = x - mu, y - nu
    rank = int(torch.linalg.matrix_rank(x))
    if method == "ridge":
        if penalty <= 0:
            raise ValueError("Ridge penalty must be positive")
        # Thin SVD makes both low- and high-anchor regimes tractable.
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        weight = torch.eye(x.size(1), dtype=x.dtype)
        weight += (vh.T * (s / (s.square() + penalty))) @ (u.T @ (y - x))
    elif method == "procrustes":
        u, _, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
        weight = u @ vh
    else:
        raise ValueError(method)
    return Alignment(mu, nu, weight, rank)

