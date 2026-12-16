"""Acquisition cleaning: remove each Sentinel-2 image's offset from its chips before a fit.

Each Major TOM cell is cut from one Sentinel-2 image (one date); an image covers about 2.3
neighbouring cells, and about 95% of US cell edges separate different images. Neighbouring
chips from different images differ more than the land does (date, season, haze), so chips are
modelled as

    y_i = land(x_i) + U a_p(i) + noise

with a_p a `rank`-number offset per image p and U fixed orthonormal acquisition directions:

1. **Directions** (`acquisition_directions`): training chip pairs across a cell boundary,
   `PAIR_KM` apart, differ by the land's change plus, between different images, the difference
   of their offsets. Over the same distances the land's part is shared, so half the difference
   between the two pair types' difference covariances is the per-image offset covariance; U is
   its top `rank` eigenvectors, with their variances.
2. **Offsets** (`image_offsets`): an image's mean (its training chips) minus the mean of the
   neighbouring cells (centres within `NEIGHBOR_CELL_KM`) of other images, projected on U, and
   shrunk per direction by offset variance / anomaly variance: the best linear estimate of the
   offset from the anomaly (the rest of an anomaly is land). Images without such neighbours
   keep a zero offset.

Offsets are estimated before any field: a field fitted first absorbs them, being fine enough
(about 1.5 chips per vertex) to follow each cell. Held-out chips are never used, so with the
`"images"` holdout a held-out image's chips stay as they were. The cleaned chips are then fitted
like any others (`terrifi fit` with `$TERRIFI_CHIPS` at them).

Needs `cells.npy` and `images.npy` (each chip's Major TOM cell and image) beside the chips
(`terrifi.fit.chips`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from terrifi.fit.chips import load_chips, region_rows
from terrifi.fit.train import MATMUL_PRECISION
from terrifi.geo import EARTH_RADIUS_KM

RANK = 32
PAIR_KM = (3.0, 4.6)  # across a cell boundary the nearest chips are about 3.3 km apart
PAIR_QUERY_KM = 5.0  # pairs are found within this, then kept within `PAIR_KM` (the sampled
#                      pairs below depend on the order the query returns them in)
PAIR_SAMPLE = 1_000_000  # different-image pairs used for their covariance
NEIGHBOR_CELL_KM = 16.0  # the 8 surrounding cells are 10.7 and 15.1 km away
CHUNK = 262_144


@dataclass(frozen=True)
class Acquisition:
    """The acquisition term's fixed parts: directions, and each chip's image and cell."""

    basis: torch.Tensor  # (k, d) orthonormal rows, standardized units
    variances: torch.Tensor  # (k,) per-image offset variance along each row of `basis`
    image: torch.Tensor  # (n,) each chip's image, 0 .. images - 1
    cell: np.ndarray  # (n,) each chip's cell, 0 .. cells - 1
    cell_image: np.ndarray  # (cells,) each cell's image
    products: np.ndarray  # (images,) each image's index in `images.npy`

    @property
    def images(self) -> int:
        """The number of images."""
        return len(self.products)

    def shift(self, offsets: torch.Tensor, rows) -> torch.Tensor:
        """U a for the chips at `rows` (a slice or row indices)."""
        return offsets[self.image[rows]] @ self.basis


def chip_cells(chips) -> tuple[np.ndarray, np.ndarray]:
    """Each chip's Major TOM cell and image, read beside the chips."""
    if chips.rows is None or chips.directory is None:
        raise RuntimeError("cleaning needs chips loaded by load_chips (rows, directory)")
    found = [
        np.load(chips.directory / name, mmap_mode="r")[chips.rows]
        for name in ("cells.npy", "images.npy")
    ]
    return found[0], found[1]


# --- 1. Directions ---


def boundary_pairs(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """(p, 2) chip pairs in different cells, `PAIR_KM` apart."""
    pairs = cKDTree(points).query_pairs(PAIR_QUERY_KM, output_type="ndarray")
    distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    across = cell[pairs[:, 0]] != cell[pairs[:, 1]]
    return pairs[across & (distance >= PAIR_KM[0]) & (distance < PAIR_KM[1])]


def difference_covariance(x: torch.Tensor, pairs: np.ndarray) -> torch.Tensor:
    """Mean outer product of the pairs' differences, float64."""
    total = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=x.device)
    for start in range(0, len(pairs), CHUNK):
        part = torch.as_tensor(pairs[start : start + CHUNK], device=x.device)
        d = (x[part[:, 0]].float() - x[part[:, 1]].float()).double()
        total += d.T @ d
    return total / len(pairs)


def acquisition_directions(chips, cell: np.ndarray, image: np.ndarray, rank: int) -> dict:
    """U and its variances: top eigenvectors of half (different - same image) covariance."""
    across = boundary_pairs(chips.unit * EARTH_RADIUS_KM, cell)
    across = across[~chips.heldout[across].any(1)]  # training chips only
    same = image[across[:, 0]] == image[across[:, 1]]
    other = across[~same]
    chosen = np.random.default_rng(0).choice(
        len(other), min(PAIR_SAMPLE, len(other)), replace=False
    )
    other = other[chosen]
    covariance = (
        difference_covariance(chips.embeddings, other)
        - difference_covariance(chips.embeddings, across[same])
    ) / 2
    values, vectors = torch.linalg.eigh(covariance)
    values, vectors = values.flip(0), vectors.flip(1)
    positive = values.clamp(min=0)
    return {
        "basis": vectors[:, :rank].T.float().contiguous(),
        "variances": values[:rank].float(),
        "pairs": {"same_image": int(same.sum()), "different_image": int((~same).sum())},
        "acquisition_variance_per_feature": float(values.sum() / len(values)),
        "top_shares": {k: float(positive[:k].sum() / positive.sum()) for k in (1, 3, 8, 16, 32)},
        "negative_share": float(-values.clamp(max=0).sum() / positive.sum()),
    }


def acquisition_term(chips, rank: int = RANK) -> tuple[Acquisition, dict]:
    """The `Acquisition` (cells and images numbered densely) and a summary of the directions."""
    chip_cell, chip_image = chip_cells(chips)
    found = acquisition_directions(chips, chip_cell, chip_image, rank)
    cells, cell = np.unique(chip_cell, return_inverse=True)
    first = np.unique(cell, return_index=True)[1]
    products, cell_image = np.unique(chip_image[first], return_inverse=True)
    image = torch.as_tensor(cell_image[cell], device=chips.device)
    term = Acquisition(found["basis"], found["variances"], image, cell, cell_image, products)
    return term, {key: value for key, value in found.items() if key not in ("basis", "variances")}


# --- 2. Offsets ---


def cell_summaries(chips, train: np.ndarray, term: Acquisition) -> tuple:
    """Training chips' mean and count per cell, and each cell's centre (km), on the CPU."""
    cells = len(term.cell_image)
    sums = torch.zeros((cells, chips.embeddings.shape[1]), device=chips.device)
    counts = torch.zeros(cells, device=chips.device)
    for start in range(0, len(train), CHUNK):  # in chunks: the global chips fill most of a GPU
        part = train[start : start + CHUNK]
        where = torch.as_tensor(part, device=chips.device)
        groups = torch.as_tensor(term.cell[part], device=chips.device)
        part_sums = torch.zeros_like(sums).index_add_(0, groups, chips.embeddings[where].float())
        sums += part_sums
        counts += torch.zeros_like(counts).index_add_(
            0, groups, torch.ones_like(groups, dtype=counts.dtype)
        )
    centres = np.zeros((cells, 3))
    np.add.at(centres, term.cell[train], chips.unit[train])
    centres /= np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-12)
    means = sums / counts.clamp(min=1)[:, None]
    return means.cpu().numpy(), counts.cpu().numpy(), centres * EARTH_RADIUS_KM


def neighbour_baselines(means, counts, centres, cell_image) -> tuple:
    """Per image: the mean of its cells' neighbouring cells of other images, and their count."""
    pairs = cKDTree(centres).query_pairs(NEIGHBOR_CELL_KM, output_type="ndarray")
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    keep = (cell_image[pairs[:, 0]] != cell_image[pairs[:, 1]]) & (counts[pairs[:, 1]] > 0)
    pairs = pairs[keep]
    images = int(cell_image.max()) + 1
    sums = np.zeros((images, means.shape[1]))
    np.add.at(sums, cell_image[pairs[:, 0]], means[pairs[:, 1]])
    number = np.bincount(cell_image[pairs[:, 0]], minlength=images)
    return sums / np.maximum(number, 1)[:, None], number


def image_offsets(chips, term: Acquisition) -> tuple[torch.Tensor, dict]:
    """(images, k) each image's shrunk anomaly along U, from training chips; and a summary."""
    train = np.flatnonzero(~chips.heldout)
    means, counts, centres = cell_summaries(chips, train, term)
    baseline, number = neighbour_baselines(means, counts, centres, term.cell_image)
    sums = np.zeros((term.images, means.shape[1]))
    np.add.at(sums, term.cell_image, means * counts[:, None])
    chip_counts = np.bincount(term.cell_image, weights=counts, minlength=term.images)
    image_mean = sums / np.maximum(chip_counts, 1)[:, None]
    basis = term.basis.cpu().numpy().astype(np.float64)
    anomaly = (image_mean - baseline) @ basis.T
    known = (number > 0) & (chip_counts > 0)
    anomaly[~known] = 0
    shrink = np.clip(term.variances.cpu().numpy() / anomaly[known].var(0), 0, 1)
    offsets = torch.as_tensor(anomaly * shrink, dtype=torch.float32, device=chips.device)
    return offsets, {
        "images_with_neighbours": int(known.sum()),
        "images": term.images,
        "shrink": shrink.round(3).tolist(),
    }


# --- Outputs ---


def raw_scale(source: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Per-feature population SD over `rows`, as `load_chips` standardizes."""
    total, squares = np.zeros(source.shape[1]), np.zeros(source.shape[1])
    for start in range(0, len(rows), CHUNK):
        chunk = np.asarray(source[rows[start : start + CHUNK]], np.float64)
        total += chunk.sum(0)
        squares += (chunk**2).sum(0)
    return np.sqrt(squares / len(rows) - (total / len(rows)) ** 2)


def write_chips(output: Path, source: Path, rows: np.ndarray, term: Acquisition, offsets) -> None:
    """The region's embeddings less U a (raw units; rows outside the region zero), with
    `latlon.npy`, `cells.npy`, and `images.npy` linked from `source`."""
    embeddings = np.load(source / "embeddings.npy", mmap_mode="r")
    scale = torch.as_tensor(raw_scale(embeddings, rows), dtype=torch.float32, device=offsets.device)
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "embeddings.partial.npy"
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=embeddings.shape)
    for start in range(0, len(rows), CHUNK):
        part = slice(start, start + CHUNK)
        shift = (term.shift(offsets, part) * scale).cpu().numpy()
        out[rows[part]] = np.asarray(embeddings[rows[part]], np.float32) - shift
    out.flush()
    del out
    partial.rename(output / "embeddings.npy")
    for name in ("latlon.npy", "cells.npy", "images.npy"):
        (output / name).symlink_to((source / name).resolve())


def clean_and_save(output: Path, region: str, rank: int, holdout: str, device: str,  # noqa: PLR0913
                   seed: int = 0) -> dict:  # fmt: skip
    """Estimate the acquisition term on a region's training chips (the holdout of `seed`) and
    write `OUTPUT/chips/` (the cleaned chips), `OUTPUT/acquisition.npz`, and `OUTPUT/result.json`
    (which `terrifi fit` checks: its holdout must be the one cleaned on)."""
    started = time.time()
    torch.set_float32_matmul_precision(MATMUL_PRECISION)  # as the fits
    chips = load_chips(region, device, seed, holdout=holdout)
    term, directions = acquisition_term(chips, rank)
    offsets, estimate = image_offsets(chips, term)
    print(json.dumps({"directions": directions, "offsets": estimate}), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / "acquisition.npz",
        basis=term.basis.cpu().numpy(),
        variances=term.variances.cpu().numpy(),
        products=term.products,
        offsets=offsets.cpu().numpy(),
    )
    source = chips.directory
    rows = region_rows(np.load(source / "latlon.npy", mmap_mode="r"), region)
    del chips  # the global chips fill most of a GPU
    write_chips(output / "chips", source, rows, term, offsets)
    record = {
        "chips": str(source),
        "region": region,
        "rank": rank,
        "holdout": holdout,
        "seed": seed,
        "acquisition": directions,
        "initial": estimate,
        "seconds": time.time() - started,
    }
    (output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
