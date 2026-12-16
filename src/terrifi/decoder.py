"""The shared decoder: code -> embedding.

    embedding = mean + code @ basis + correction(code)

`basis` (c, d) and `mean` start as the training chips' top c principal components, so the
decoder starts as a PCA reconstruction; `correction` is a small network whose last layer
starts at zero, so training starts from the PCA solution. Codes are decoded once per
territory, not per point: a field value is still a blend of fixed vectors, so queries stay
cheap and region integrals stay exact.
"""

from __future__ import annotations

import torch
from torch import nn

PCA_CHUNK = 1 << 20  # chips per step when summing moments


class Decoder(nn.Module):
    """code -> embedding: a linear map plus a learned correction (none when `hidden` is 0)."""

    def __init__(self, basis: torch.Tensor, mean: torch.Tensor, hidden: int):
        super().__init__()
        self.basis = nn.Parameter(basis.clone())  # (c, d)
        self.mean = nn.Parameter(mean.clone())  # (d,)
        self.correction = None
        if hidden:
            self.correction = nn.Sequential(
                nn.Linear(len(basis), hidden), nn.GELU(), nn.Linear(hidden, len(mean))
            )
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """(n, d) embeddings from (n, c) codes."""
        decoded = self.mean + codes @ self.basis
        if self.correction is not None:
            decoded = decoded + self.correction(codes)
        return decoded

    @torch.no_grad()
    def is_identity(self) -> bool:
        """Whether the decoder returns its codes unchanged (a ground layer's: its codes are its
        values), so decoding can be skipped."""
        basis = self.basis
        if self.correction is not None or basis.shape[0] != basis.shape[1] or self.mean.any():
            return False
        return torch.equal(basis, torch.eye(len(basis), dtype=basis.dtype, device=basis.device))


def principal_components(
    embeddings: torch.Tensor, rows: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean (d,) and the top `count` principal directions (count, d) of the given rows.

    Moments are summed chunk by chunk, so the rows are never copied out at once.
    """
    total = torch.zeros(embeddings.shape[1], dtype=torch.float64, device=embeddings.device)
    products = torch.zeros((len(total), len(total)), dtype=torch.float64, device=total.device)
    for chunk in rows.split(PCA_CHUNK):
        x = embeddings[chunk].float()
        total += x.sum(0).double()
        products += (x.T @ x).double()
    mean = total / len(rows)
    covariance = products / len(rows) - torch.outer(mean, mean)
    _, vectors = torch.linalg.eigh(covariance)
    return mean.float(), vectors[:, -count:].flip(1).T.float()
