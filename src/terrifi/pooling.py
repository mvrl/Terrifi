"""Distribution pooling: one fixed region embedding from any point representation.

A polygon's region embedding summarizes the point embeddings z at its uniform interior
points (k points, d features each):

- **mean** (d): the average embedding;
- **spread** (d): the per-feature SD;
- **quantiles** (`COMPONENTS` x `len(QUANTILES)`): the 10th, 25th, 50th, 75th, and 90th
  percentiles of the points' top principal components;
- **log10 area** (1).

The principal components are fitted once per representation, from a sample of points
across all polygons, never from labels. Every point representation (a location
encoder, or a field of image embeddings) is pooled the same way at the same points, so
differences between them are differences between representations.

TerriFi pools the same summary exactly, from its cells' areas (`terrifi.field.pooled`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
COMPONENTS = 16
POOL_VALUES = 1 << 28  # point-embedding values pooled at once (polygons are chunked above it)
WIDE = 1024  # wider point embeddings (MIND's 3072) are pooled on the GPU, in float64


@dataclass(frozen=True)
class Components:
    """The top principal directions of a representation's point embeddings."""

    mean: np.ndarray  # (d,)
    directions: np.ndarray  # (COMPONENTS, d), orthonormal rows

    @classmethod
    def fit(cls, points: np.ndarray, count: int = COMPONENTS, device: str = "cpu",
            weights: np.ndarray | None = None) -> Components:  # fmt: skip
        """Fit to (m, d) sample point embeddings, each counted `weights` times (integers; once
        by default), the same fit as on the points repeated. Wide unweighted ones on a GPU
        `device` form their covariance there (in float64); the eigenvectors are always found on
        the CPU."""
        if points.shape[1] > WIDE and device.startswith("cuda") and weights is None:
            values = torch.as_tensor(points, device=device, dtype=torch.float64)
            mean = values.mean(0)
            centered = values - mean
            covariance = (centered.T @ centered / (len(values) - 1)).cpu().numpy()
            mean = mean.cpu().numpy()
        else:
            points = points.astype(np.float64)
            mean = np.average(points, axis=0, weights=weights)
            covariance = np.cov(points - mean, rowvar=False, fweights=weights)
        _, vectors = np.linalg.eigh(covariance)
        return cls(mean, vectors[:, ::-1][:, :count].T.copy())

    def tensors(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean (d,) and directions (COMPONENTS, d) as float64 tensors on `device`."""
        return (
            torch.as_tensor(self.mean, device=device),
            torch.as_tensor(self.directions, device=device),
        )

    def project(self, points: np.ndarray) -> np.ndarray:
        """(..., d) embeddings to (..., COMPONENTS) component scores."""
        return (points - self.mean) @ self.directions.T


def region_embedding(
    points: np.ndarray, area_km2: np.ndarray, components: Components
) -> np.ndarray:
    """(n, 2d + COMPONENTS * len(QUANTILES) + 1) embeddings from (n, k, d) point embeddings."""
    points = points.astype(np.float64)
    scores = components.project(points)  # (n, k, COMPONENTS)
    quantiles = np.quantile(scores, QUANTILES, axis=1)  # (q, n, COMPONENTS)
    blocks = [points.mean(1), points.std(1), quantiles.transpose(1, 2, 0).reshape(len(points), -1)]
    return np.hstack([*blocks, np.log10(area_km2.astype(np.float64))[:, None]])


def region_embedding_on(
    points: np.ndarray, area_km2: np.ndarray, components: Components, device: str
) -> np.ndarray:
    """`region_embedding`, computed on a torch `device` in float64 (for wide embeddings)."""
    values = torch.as_tensor(points, device=device).double()
    center, directions = components.tensors(device)
    scores = (values - center) @ directions.T  # (n, k, COMPONENTS)
    levels = torch.tensor(QUANTILES, dtype=torch.float64, device=device)
    quantiles = torch.quantile(scores, levels, dim=1)  # (q, n, COMPONENTS), numpy's "linear"
    blocks = [
        values.mean(1),
        values.std(1, correction=0),
        quantiles.permute(1, 2, 0).reshape(len(points), -1),
    ]
    area = torch.as_tensor(np.log10(area_km2.astype(np.float64)), device=device)[:, None]
    return torch.cat([*blocks, area], dim=1).cpu().numpy()


def embedding_dimension(point_dimension: int) -> int:
    """The size of a region embedding for points of this dimension."""
    return 2 * point_dimension + COMPONENTS * len(QUANTILES) + 1


class PooledPoints:
    """A representation: a point encoder at each polygon's interior points, pooled.

    `encode(latlon)` maps (m, 2) latitude/longitude to (m, d) point embeddings
    (a location encoder: the benchmarks' baselines).
    """

    def __init__(  # noqa: PLR0913
        self, name: str, encode: Callable, components: Components, model_files: dict,
        device: str = "cpu",
    ):  # fmt: skip
        self.name, self.encode, self.components = name, encode, components
        self.dimension = embedding_dimension(components.directions.shape[1])
        self.model_files, self.device = model_files, device

    def embed(self, block, points: np.ndarray | None = None) -> np.ndarray:
        """(n, dimension) region embeddings of a geometry block's polygons, pooled over
        `points` (n, k, 2), by default the block's cached interior points."""
        points = block.interior_points if points is None else points
        return self.pool(points, block.area_km2)

    def pool(self, points: np.ndarray, area_km2: np.ndarray) -> np.ndarray:
        """(n, dimension) region embeddings of polygons from their (n, k, 2) points and areas."""
        count, per_polygon = points.shape[:2]
        width = self.components.directions.shape[1]
        rows = max(1, POOL_VALUES // (per_polygon * width))
        parts = []
        for start in range(0, count, rows):  # one part unless the points would not fit
            chunk = points[start : start + rows]
            encoded = self.encode(chunk.reshape(-1, 2).astype(np.float64))
            encoded = encoded.reshape(len(chunk), per_polygon, -1)
            area = area_km2[start : start + rows]
            if width > WIDE and self.device.startswith("cuda"):
                parts.append(region_embedding_on(encoded, area, self.components, self.device))
            else:
                parts.append(region_embedding(encoded, area, self.components))
        return np.concatenate(parts)
