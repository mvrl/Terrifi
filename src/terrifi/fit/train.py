"""Fitting a territory field to chips (`fit_cells`), and saving it with its report.

1. **Cells**: each training chip blends the 4 cells around it (RING order `order`; bilinear
   weights, `healpix.interpolation`); the cells any chip's blend touches hold the data (about two
   chips a cell at order 11).
2. **Partition** (`terrifi.fit.partition`): every cell with data starts as its own territory,
   with its chips' weighted count and their weighted sum in code space (the decoder's principal
   components; each chip shared by the cells around it by its bilinear weights); neighbouring
   territories merge by Ward's cost while it is below the price, so every territory is one
   connected place, each code its territory's chip mean; land types (code-space) and regions
   (neighbours) are coarser merges of the territories. Every other cell of the sphere (oceans,
   ice, places without chips) then joins its nearest territory (`healpix.fill`), so the field
   covers the sphere.
3. **Training**: Adam on the codes and the decoder, each chip predicted by the field at it.
4. **Report and save** (`fit_and_save`): held-out R^2 (all held-out chips, and those in the US),
   size, times, and peak memory in `result.json`; the field in `field.safetensors`, its land
   types and regions in `landtypes.npz`.

TerriFi's satellite field is the default `CellConfig` on Panopticon's chips after acquisition
cleaning (`terrifi.fit.clean`): order 11, price 1.4, 336,742 territories, about 3 minutes on one
80 GB GPU.
"""

from __future__ import annotations

import json
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from terrifi import healpix
from terrifi.decoder import Decoder, principal_components
from terrifi.field import CellField, state
from terrifi.fit.chips import (
    BATCH_CHIPS,
    Chips,
    TrainingChips,
    load_chips,
    r_squared,
    random_stream,
)
from terrifi.fit.landtypes import type_means
from terrifi.fit.partition import merge_territories, merged_types, territory_means
from terrifi.geo import in_us

CODE_LEARNING_RATE = 0.01  # times the fit's learning-rate scale
DECODER_LEARNING_RATE = 0.001
MATMUL_PRECISION = "high"  # TF32: the blends are batched matrix products


@dataclass(frozen=True)
class CellConfig:
    """Everything a fit depends on besides the chips (the defaults: TerriFi's satellite field)."""

    order: int = 11  # cells of about 3.2 km (2^order cells along a base cell's side)
    price: float = 1.4
    type_price: float = 830.0  # the fit's own land types (TerriFi's 48 are merged at 23,000:
    #                            `terrifi.fit.landtypes`)
    region_price: float = 17.0
    epochs: int = 24
    code_dimension: int = 64
    decoder_hidden: int = 512
    learning_rate_scale: float = 3.0
    seed: int = 0
    holdout: str = "chips"


def radians_of(chips: Chips, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """The chips' latitude and longitude at `rows`, in radians, on the chips' device."""
    latlon = torch.as_tensor(np.radians(chips.latlon[rows]), device=chips.device)
    return latlon[:, 0], latlon[:, 1]


def fit_cells(chips: Chips, rows: np.ndarray, config: CellConfig, log) -> CellField:
    """Steps 1-3 on the training chips at `rows`."""
    if not config.type_price:
        raise ValueError("a field has land types: type_price > 0")
    device = chips.device
    lat, lon = radians_of(chips, rows)
    around, weights = healpix.interpolation(lat, lon, config.order)
    cells = torch.unique(around[weights > 0])
    position = torch.searchsorted(cells, around).clamp_max(len(cells) - 1)  # a weightless
    weights = torch.where(weights > 0, weights, 0.0)  # corner's cell may hold no data
    rows_on_device = torch.as_tensor(rows, device=device)
    mean, basis = principal_components(chips.embeddings, rows_on_device, config.code_dimension)
    decoder = Decoder(basis.cpu(), mean.cpu(), config.decoder_hidden).to(device)
    training = TrainingChips.of(chips, rows)
    masses, sums = cell_statistics(decoder, training, (position, weights), len(cells))
    edges = healpix.neighbours(cells, config.order)
    log(f"order {config.order}: {len(cells):,} cells from {len(rows):,} training chips, "
        f"{len(edges) // 2:,} neighbouring pairs")  # fmt: skip
    features = decoder.basis.shape[1]
    start = torch.arange(len(cells), device=device)
    labels, territory_masses, territory_sums = merge_territories(
        start, masses, sums, edges, config.price, features, lambda message: None)  # fmt: skip
    info = merged_types(config, (labels, territory_masses, territory_sums), masses, edges,
                        features, log)  # fmt: skip
    codes = territory_means(labels, masses, sums)
    log(f"price {config.price}: merged to {len(territory_masses):,} territories")
    field = CellField(config.order, healpix.fill(cells, labels, config.order), codes.float(),
                      decoder).to(device)  # fmt: skip
    object.__setattr__(field, "landtypes", info)
    train_cells(field, training, (around, weights.float()), config, log)
    return field


@torch.no_grad()
def cell_statistics(decoder, training, blends: tuple, count: int) -> tuple[torch.Tensor, ...]:
    """(cells,) each cell's weighted chip count and (cells, c) weighted sum of chip codes
    (targets less the decoder's mean, on its basis), each chip's `blends` (positions in the
    cells and weights, (m, 4) each) sharing it among the cells around it."""
    position, weights = blends
    device = position.device
    masses = torch.zeros(count, dtype=torch.float64, device=device)
    masses.index_add_(0, position.reshape(-1), weights.reshape(-1).double())
    sums = torch.zeros((count, decoder.basis.shape[0]), dtype=torch.float64, device=device)
    for batch in torch.arange(len(position), device=device).split(BATCH_CHIPS):
        z = ((training.targets(batch) - decoder.mean) @ decoder.basis.T).double()
        sums.index_add_(0, position[batch].reshape(-1),
                        (weights[batch, :, None].double() * z[:, None]).reshape(-1, z.shape[1]))
    return masses, sums


def train_cells(field: CellField, training, blends: tuple, config: CellConfig, log) -> None:
    """Adam on the training chips' squared error, on the codes and the decoder, each chip the
    blend of the decoded codes of the cells around it (`blends`: cells and weights)."""
    optimizer = torch.optim.Adam([
        {"params": [field.codes], "lr": CODE_LEARNING_RATE * config.learning_rate_scale},
        {"params": list(field.decoder.parameters()), "lr": DECODER_LEARNING_RATE},
    ])  # fmt: skip
    around, weights = blends
    territory = field.labels[around]
    for epoch in range(1, config.epochs + 1):
        total = torch.zeros((), device=territory.device)
        for batch in torch.randperm(len(territory), device=territory.device).split(BATCH_CHIPS):
            decoded = field.decoder(field.codes[territory[batch]])  # (b, 4, d)
            predicted = (weights[batch, :, None] * decoded).sum(1)
            loss = ((predicted - training.targets(batch)) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        log(f"epoch {epoch}: training MSE {float(total) / len(territory):.4f}")


def check_cleaned_holdout(chips_directory: Path | None, config: CellConfig) -> None:
    """Refuse chips cleaned on another holdout than the fit's (`terrifi clean`'s `result.json`
    beside them): the cleaning would have read chips the fit holds out, inflating its held-out
    R^2. Chips without that record (not cleaned here) pass."""
    if chips_directory is None or not (Path(chips_directory).parent / "result.json").exists():
        return
    record = Path(chips_directory).parent / "result.json"
    cleaned = json.loads(record.read_text())
    if "holdout" not in cleaned:
        return
    mine = {"holdout": config.holdout, "seed": config.seed}
    theirs = {"holdout": cleaned["holdout"], "seed": cleaned.get("seed", 0)}
    if mine != theirs:
        raise ValueError(f"{chips_directory} was cleaned with {theirs}; fit with the same "
                         f"--holdout and --seed (got {mine})")  # fmt: skip


def fit_and_save(output: Path, config: CellConfig, chips_directory: Path,
                 device: str = "cuda") -> dict:  # fmt: skip
    """Load the chips, fit (steps 1-3), and write `result.json`, `field.safetensors`, and
    `landtypes.npz` to `output`."""
    output.mkdir(parents=True, exist_ok=True)
    start, seconds = time.time(), {}

    def log(message: str) -> None:
        print(f"[{time.time() - start:7.0f} s] {message}", flush=True)

    torch.set_float32_matmul_precision(MATMUL_PRECISION)
    check_cleaned_holdout(chips_directory, config)
    torch.manual_seed(int(random_stream(config.seed, "torch").integers(2**62)))
    chips = load_chips("global", device, config.seed, chips_directory, config.holdout)
    rows = np.flatnonzero(~chips.heldout)
    seconds["load"], began = time.time() - start, time.time()
    field = fit_cells(chips, rows, config, log)
    seconds["fit"], began = time.time() - began, time.time()
    result = {"config": asdict(config), **field_report(field.eval(), chips)}
    seconds["evaluation"] = time.time() - began
    result |= {"seconds": seconds, "total_seconds": time.time() - start,
               **resource_use(chips.device)}  # fmt: skip
    result |= landtypes_report(field, output)
    save_field(field, output / "field.safetensors")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    headline = ("codes", "runs", "stored_megabytes", "heldout_r2", "heldout_r2_us")
    log(f"RESULT {json.dumps({key: result[key] for key in headline})}")
    return result


def save_field(field: CellField, path: Path) -> None:
    """A field alone as a safetensors file (`terrifi.field.state`, its order as metadata)."""
    from safetensors.numpy import save_file

    arrays = {k: np.ascontiguousarray(v) for k, v in state(field).items()}
    save_file(arrays, str(path), {"order": str(field.order)})


def load_field(path: Path, device: str = "cpu") -> CellField:
    """A field saved by `save_field`."""
    from safetensors import safe_open

    from terrifi.field import from_state

    with safe_open(str(path), "numpy") as file:
        order = int(file.metadata()["order"])
        arrays = {key: file.get_tensor(key) for key in file.keys()}  # noqa: SIM118
    return from_state(arrays, order, device)


@torch.no_grad()
def field_report(field: CellField, chips: Chips) -> dict:
    """The field's size and held-out R^2 (all held-out chips, and those in the US)."""
    heldout = np.flatnonzero(chips.heldout)

    def predict(batch: np.ndarray) -> torch.Tensor:
        return field.evaluate_latlon(*radians_of(chips, batch))

    return {"codes": field.territories(), "runs": len(field.runs().start),
            "stored_megabytes": field.stored_bytes() / 1e6,
            "heldout_r2": r_squared(predict, chips, heldout),
            "heldout_r2_us": r_squared(predict, chips, heldout[in_us(chips.latlon[heldout])])}


def landtypes_report(field: CellField, output: Path) -> dict:
    """The land types' and regions' counts, and both written to `output`/landtypes.npz: each
    territory's type (`territory_types`), region (`territory_regions`), and training chips'
    weighted count (`territory_masses`), and the types' centres (`centres`: the chip-weighted
    mean of each type's codes)."""
    info = field.landtypes
    centres = type_means(field.codes.detach(), info["territory_masses"], info["territory_types"],
                         info["types"])  # fmt: skip
    types = info["territory_types"].cpu().numpy().astype(np.int16)
    masses = info["territory_masses"].cpu().numpy().astype(np.float32)
    regions = info.get("territory_regions")
    extra = {} if regions is None else {"territory_regions": regions.cpu().numpy().astype(np.int32)}
    np.savez(output / "landtypes.npz", territory_types=types, territory_masses=masses,
             centres=centres.cpu().numpy(), **extra)  # fmt: skip
    report = {"types": info["types"], "type_patches": info["type_patches"]}
    if regions is not None:
        report["regions"] = int(info["regions"])
    return report


def resource_use(device: torch.device) -> dict:
    """Peak host and GPU memory of this process, in GB."""
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux reports KB
    gpu = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return {"peak_host_gigabytes": host, "peak_gpu_gigabytes": gpu, "device": name}
