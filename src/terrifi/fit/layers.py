"""Fitting a layer (`terrifi.layers.Layer`) to data located at points: its objective's parts.

A layer is fitted with the satellite field frozen, on the targets' weighted squared error at its
data's points (each point's value the bilinear blend of its cells' territories' values, as any
query), plus, for sparse, uneven data (photos), shrinkage (`prior`): each level's correction is
priced in the data's own weight, so a territory (or region) with little data keeps little of what
it would fit alone (were H linear, about n / (n + price) of its mean residual, n its data weight):

    territory:  price x |H(z, r_region + r_t) - H(z, r_region)|^2
    region:     price x |H(z, r_region) - H(z, 0)|^2

TerriFi's ground layer uses regions (HEALPix order-6 cells) and price 16 photos; its climate
layer, with data everywhere, neither (`GENERAL`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from terrifi.layers import Layer


@dataclass(frozen=True)
class Sparsity:
    """A layer's handling of sparse, uneven data: `regions`, a region level that a territory with
    little data borrows from, and `price`, each level's correction priced in the data's own weight
    (shrinkage). The defaults are the general recipe: neither."""

    regions: bool = False
    price: float = 0.0


GENERAL = Sparsity()  # for data on every territory (climate): H([z_t ; r_t]), no price
SPARSE = Sparsity(regions=True, price=16.0)  # TerriFi's ground layer


def prior(layer: Layer, values: tuple, territory, share, region_share, price: float):  # noqa: PLR0913
    """The shrinkage on the territories `territory` with `values` (`Layer.levels`): `price` times
    each level's correction's squared size, scaled by `share` (the part of each territory's data
    weight these values stand for: 1 when every territory is in, a batch's part of it otherwise)
    and `region_share` (the same over the region's data weight); zero at price 0 (`GENERAL`)."""
    base, regional, full = values
    own = (share * ((full - regional) ** 2).sum(1)).sum()
    region = (region_share * ((regional - base) ** 2).sum(1)).sum()
    return price * (own + region)


def masses(layer: Layer, territory: torch.Tensor, weight: torch.Tensor) -> tuple:
    """(t,) each territory's data weight and (t,) its region's, from data rows touching the
    territories `territory` (any shape) with weights `weight` (the same shape); without the
    region level, its own again."""
    own = torch.zeros(len(layer.regions), device=weight.device)
    own.index_add_(0, territory.reshape(-1), weight.reshape(-1).float())
    if not layer.regional:
        return own, own
    regions = torch.zeros(len(layer.region_codes), device=weight.device)
    regions.index_add_(0, layer.regions, own)
    return own, regions[layer.regions]
