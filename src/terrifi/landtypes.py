"""Land types: TerriFi's territories merged further into a few broad groups (48: dense cities,
farmland, forest, ...), the groups adaptive integration weighs (`terrifi.integration`).

The land types are the territories merged by the same Ward cost as the territories themselves,
now between any two territories with similar codes rather than only neighbours, at a higher price
(23,000 for TerriFi's 48). Each territory has one type; adaptive integration shares each code
among its nearest types (`soft_memberships`) by the responsibilities of an isotropic Gaussian per
type, with one width chosen without labels: the median over the types' centres of the squared
distance to the nearest other centre (`spacing`), so that a code is shared among the types within
about one spacing of it.
"""

from __future__ import annotations

import torch

SOFT_TYPES = 32  # the nearest types each code is shared among
DISTANCE_ELEMENTS = 1 << 26  # point-centre distances held at once (256 MB)


@torch.no_grad()
def spacing(centres: torch.Tensor) -> float:
    """The scale of squared distance in the memberships' Gaussian (2 sigma^2): the median over
    the centres of the squared distance to the nearest other centre."""
    between = torch.cdist(centres, centres) ** 2
    between.fill_diagonal_(float("inf"))
    return float(between.min(1).values.median())


@torch.no_grad()
def soft_memberships(codes: torch.Tensor, centres: torch.Tensor, m: int = SOFT_TYPES,
                     width: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Each code's `m` nearest types (n, m) and its responsibilities there (n, m, summing to 1):
    the softmax of minus the squared distances over `width` (by default `spacing`)."""
    width = spacing(centres) if width is None else width
    nearest, shares = [], []
    for part in codes.split(max(1, DISTANCE_ELEMENTS // len(centres))):
        squared = (part**2).sum(1, keepdim=True) - 2 * part @ centres.T + (centres**2).sum(1)
        distance, index = squared.topk(min(m, len(centres)), dim=1, largest=False)
        nearest.append(index)
        shares.append(torch.softmax(-distance / width, dim=1))
    return torch.cat(nearest), torch.cat(shares)
