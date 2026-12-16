"""Chips: where they are, their standardized embeddings, the holdout, and held-out R^2.

A chip is a Major TOM cell's 224-pixel Sentinel-2 window at 10 m (2.24 km across) with an
embedding of d features (768 for Panopticon's: TerriFi fits the Panopticon chips after
acquisition cleaning, `terrifi clean`). The chip directory (`$TERRIFI_CHIPS`) holds `latlon.npy`
(n, 2) and `embeddings.npy` (n, d). A fit uses the chips of a region ("us": the `US_REGIONS` boxes;
"global": every chip), standardized per feature over that region.
Embeddings go to the device in chunks and stay there in float16, so the whole Earth's 21.6M
chips (22 GB) never pass through host memory at once.

One chip in ten, scattered at random, is held out: fields are used where chips exist, so what
matters is how well they interpolate between them. Every random draw comes from a stream named
by its purpose (`random_stream`); the streams' names are those TerriFi was fit with, so the
holdout, and every other draw, is the same chip for chip.

The `"images"` holdout also holds out one Sentinel-2 image (product) in ten, with every chip
cut from it: Major TOM crops each cell from one image, about 2.3 neighbouring cells per image,
so a held-out image's acquisition (date, season, haze) is entirely unseen. A random held-out
chip's neighbours are mostly from its own image, so a field can score on it by reproducing the
image; on a held-out image's chips it can only score by predicting the land. The random chips
are the same as in the `"chips"` holdout. Each chip's image is read from `images.npy` (n,) in
the chip directory.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from terrifi.geo import in_us, to_unit

CHIPS_VARIABLE = "TERRIFI_CHIPS"
HOLDOUT_SHARE = 0.1
IMAGE_HOLDOUT_SHARE = 0.1  # of a region's Sentinel-2 images, with the `"images"` holdout
HOLDOUTS = ("chips", "images")
EDGE_KM = 4.0  # a held-out image's edge chips: within this of a training chip (across a cell
#                boundary the nearest chips are about 3.3 km apart)
BATCH_CHIPS = 65_536  # chips per step of training and scoring
LOAD_CHUNK = 1 << 20  # chips read and standardized per step
# One random stream per purpose; the names seed the draws, so they stay as TerriFi's fit used them
# (they are historical: renaming any changes the holdout).
RANDOM_PURPOSES = ("holdout", "splat seeds", "torch", "image holdout")
STREAM_PREFIX = "splatfield"  # part of every stream's seed: renaming it changes the holdout


def chips_directory() -> Path:
    """The chip directory: `$TERRIFI_CHIPS`."""
    directory = Path(os.environ.get(CHIPS_VARIABLE, "chips"))
    if not (directory / "embeddings.npy").exists():
        raise RuntimeError(
            f"no chips at {directory}: set ${CHIPS_VARIABLE} to the directory holding "
            "latlon.npy and embeddings.npy"
        )
    return directory


def random_stream(seed: int, purpose: str) -> np.random.Generator:
    """The random stream for one purpose (`RANDOM_PURPOSES`), derived from the seed.

    The purpose enters as a hash of its name, not its position: `SeedSequence` ignores
    trailing zero words, so `[seed, 0]` would be the same stream as a bare `seed`.
    """
    if purpose not in RANDOM_PURPOSES:
        raise ValueError(f"unknown random stream: {purpose}")
    word = int.from_bytes(
        hashlib.sha256(f"{STREAM_PREFIX}:{purpose}".encode()).digest()[:8], "little"
    )
    return np.random.default_rng(np.random.SeedSequence([seed, word]))


@dataclass(frozen=True)
class ChipLocations:
    """Where a region's chips are, and which are held out; row i is the same chip everywhere."""

    latlon: np.ndarray  # (n, 2) degrees
    unit: np.ndarray  # (n, 3) unit vectors
    heldout: np.ndarray  # (n,) bool, every held-out chip
    image_heldout: np.ndarray | None = field(default=None, kw_only=True)  # (n,) bool: held out
    #   with its image (the `"images"` holdout; a subset of `heldout`), or None
    rows: np.ndarray | None = field(default=None, kw_only=True)  # (n,) rows in the directory
    directory: Path | None = field(default=None, kw_only=True)  # where the chips were read


@dataclass(frozen=True)
class Chips(ChipLocations):
    """A region's chips with their standardized embeddings."""

    embeddings: torch.Tensor  # (n, d) standardized, float16, on the fitting device

    @property
    def device(self) -> torch.device:
        """Where the embeddings, and so the fit, are."""
        return self.embeddings.device


def region_rows(latlon_all: np.ndarray, region: str) -> np.ndarray:
    """Rows of the chips in a fitting region: "us" (`US_REGIONS`) or "global" (every chip)."""
    if region == "global":
        return np.arange(len(latlon_all))
    if region == "us":
        return np.flatnonzero(in_us(latlon_all))
    raise ValueError(f"unknown fitting region: {region} (expected us or global)")


def holdout_masks(rows: np.ndarray, seed: int, holdout: str, directory: Path) -> tuple:
    """(heldout, image_heldout) for a region's chips at `rows` (see the module)."""
    if holdout not in HOLDOUTS:
        raise ValueError(f"unknown holdout: {holdout} (expected one of {HOLDOUTS})")
    heldout = random_stream(seed, "holdout").random(len(rows)) < HOLDOUT_SHARE
    if holdout == "chips":
        return heldout, None
    if not (directory / "images.npy").exists():
        raise RuntimeError(f"the images holdout needs images.npy (chips' images) in {directory}")
    images, inverse = np.unique(np.load(directory / "images.npy", mmap_mode="r")[rows],
                                return_inverse=True)
    held = random_stream(seed, "image holdout").random(len(images)) < IMAGE_HOLDOUT_SHARE
    image = held[inverse]
    return heldout | image, image


def load_chips(
    region: str, device: str, seed: int = 0, directory: Path | None = None, holdout: str = "chips"
) -> Chips:
    """A region's chips, standardized on `device`, with the holdout."""
    directory = directory or chips_directory()
    latlon_all = np.load(directory / "latlon.npy", mmap_mode="r")
    rows = region_rows(latlon_all, region)
    latlon = np.asarray(latlon_all[rows], np.float64)
    embeddings = standardized_on_device(
        np.load(directory / "embeddings.npy", mmap_mode="r"), rows, device
    )
    heldout, image = holdout_masks(rows, seed, holdout, directory)
    return Chips(latlon, to_unit(latlon), heldout, embeddings, image_heldout=image, rows=rows,
                 directory=directory)


def standardized_on_device(source: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    """Rows of `source`, standardized per feature (population SD), as float16 on `device`.

    One pass copies the rows over in chunks while summing their moments in float64, and
    a second standardizes them in place.
    """
    embeddings = torch.empty((len(rows), source.shape[1]), dtype=torch.float16, device=device)
    total = torch.zeros(source.shape[1], dtype=torch.float64, device=device)
    squares = torch.zeros_like(total)
    for start in range(0, len(rows), LOAD_CHUNK):
        chunk = torch.as_tensor(np.asarray(source[rows[start : start + LOAD_CHUNK]])).to(device)
        embeddings[start : start + len(chunk)] = chunk
        total += chunk.double().sum(0)
        squares += (chunk.double() ** 2).sum(0)
    mean = total / len(rows)
    scale = torch.sqrt(squares / len(rows) - mean**2)
    for chunk in embeddings.split(LOAD_CHUNK):
        chunk.copy_((chunk.float() - mean.float()) / scale.float())
    return embeddings


@dataclass(frozen=True)
class TrainingChips:
    """Chips a fit learns from, on the fitting device."""

    points: torch.Tensor  # (m, 3) float32 unit vectors
    rows: torch.Tensor  # (m,) rows of `embeddings`
    embeddings: torch.Tensor  # (n, d) float16, every chip of the region

    @classmethod
    def of(cls, chips: Chips, rows: np.ndarray) -> TrainingChips:
        """The chips at `rows`."""
        points = torch.as_tensor(chips.unit[rows], dtype=torch.float32, device=chips.device)
        return cls(points, torch.as_tensor(rows, device=chips.device), chips.embeddings)

    def targets(self, batch: torch.Tensor) -> torch.Tensor:
        """(b, d) float32 embeddings of the training chips at positions `batch`."""
        return self.embeddings[self.rows[batch]].float()


def r_squared(predict, chips: Chips, rows: np.ndarray) -> float:
    """Variance-weighted R^2 of `predict(batch_rows) -> (b, d)` against those chips."""
    batches = np.array_split(rows, max(1, len(rows) // BATCH_CHIPS))
    total = torch.zeros(chips.embeddings.shape[1], dtype=torch.float64, device=chips.device)
    for batch in batches:
        total += _embeddings(chips, batch).double().sum(0)
    mean = total / len(rows)
    errors = spread = 0.0
    for batch in batches:
        target = _embeddings(chips, batch)
        errors += float(((predict(batch) - target).double() ** 2).sum())
        spread += float(((target.double() - mean) ** 2).sum())
    return 1 - errors / spread


def field_values(field, chips: ChipLocations):
    """A `predict` for `r_squared`: the field's value at the chips in a batch of rows."""
    return lambda rows: field.evaluate_at(chips.unit[rows])


def _embeddings(chips: Chips, rows: np.ndarray) -> torch.Tensor:
    """(b, d) float32 embeddings of the chips in `rows`."""
    return chips.embeddings[torch.as_tensor(rows, device=chips.device)].float()
