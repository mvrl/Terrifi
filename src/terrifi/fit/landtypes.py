"""Land types of a field: groups of look-alike territories anywhere, from the merge
(`terrifi.fit.partition.merged_types`: the territories merged further with code-space candidates
only). The codes are free (each territory's own 64 numbers); a type's centre is its territories'
chip-weighted mean code (`type_means`), and the types are what adaptive integration weighs
(`landtypes.npz`). Nothing per type is stored with the field.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@torch.no_grad()
def type_means(codes, masses, types, count: int) -> torch.Tensor:
    """(count, c) each land type's mean of its territories' codes (t, c), weighted by their chips
    `masses` (t,); zero for a type without chips."""
    z, w = codes.float(), masses.float()
    mass = torch.zeros(count, device=z.device).index_add_(0, types, w)
    sums = torch.zeros(count, z.shape[1], device=z.device).index_add_(0, types, z * w[:, None])
    return torch.where((mass > 0)[:, None], sums / mass.clamp_min(1e-12)[:, None], 0.0)


@torch.no_grad()
def patches(labels: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """(v,) the connected groups of neighbours with the same label, numbered 0..p-1."""
    joined = edges[labels[edges[:, 0]] == labels[edges[:, 1]]].cpu().numpy()
    count = len(labels)
    graph = coo_matrix((np.ones(len(joined)), (joined[:, 0], joined[:, 1])), shape=(count, count))
    return torch.as_tensor(connected_components(graph, directed=False)[1], device=labels.device)
