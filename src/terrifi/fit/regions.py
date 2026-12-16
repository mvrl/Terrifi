"""The photo layer's regions: each territory's region is the HEALPix cell of `ORDER` 6 (about
100 km) that holds most of its cells (by count), numbered over the order-6 cells some territory
takes. A territory with few photos borrows its region's residual code (`terrifi.layers`).
"""

from __future__ import annotations

import torch

from terrifi import healpix

ORDER = 6
CELLS_AT_ONCE = 1 << 23


@torch.no_grad()
def regions_of(field, order: int = ORDER) -> torch.Tensor:
    """(territories,) each territory's region: the order-`order` cell holding most of its cells
    (ties: any of the tied cells), renumbered 0, 1, ... in cell order."""
    labels = field.labels.long().cpu()
    cells = torch.arange(len(labels))
    parent = torch.cat([healpix.cell_of(*healpix.centres(chunk, field.order), order)
                        for chunk in cells.split(CELLS_AT_ONCE)])  # fmt: skip
    base = healpix.side(order) ** 2 * 12
    pairs, counts = torch.unique(labels * base + parent, return_counts=True)
    territory, cell = pairs // base, pairs % base
    count = int(labels.max()) + 1
    top = torch.zeros(count, dtype=torch.long).scatter_reduce_(0, territory, counts, "amax")
    best = torch.full((count,), -1, dtype=torch.long)
    winner = counts == top[territory]
    best[territory[winner]] = cell[winner]
    return torch.unique(best, return_inverse=True)[1]
