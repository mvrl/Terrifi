"""Local updates: refresh a region from new satellite chips while leaving everywhere else the same.

`update_cells` updates only the HEALPix cells inside `region` using new satellite chips
(standardized and cleaned in the same space as the original fit):

1. **Statistics:** Distribute each new chip across its 4 surrounding cells (`healpix.interpolation`)
   within `region`, projected onto an orthonormal basis of the decoder (`merge_basis`) so Ward
   merge costs stay in squared chip-error units.
2. **Repartition:** Merge covered cells inside `region` using `merge_territories` at `config.price`,
   and fill any uncovered cells in `region` from their nearest new territory. Every cell outside
   `region` keeps its existing territory and code untouched.
3. **Refit codes:** Run `UPDATE_STEPS` steps of Adam on the new territory codes alone (keeping the
   decoder frozen unless `train_decoder=True`), zeroing gradients on all kept territories so their
   parameters remain unchanged.

Use `updated_model` afterwards for the whole model on the updated territories (the ground-photo and
climate layers' residual codes carried over without retraining them; `updated_layers` gives their
values alone). New chips go in as `standardized` puts them: on the training chips' scale.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import torch

from terrifi import healpix
from terrifi.field import CellField
from terrifi.fit.chips import BATCH_CHIPS
from terrifi.fit.partition import merge_territories
from terrifi.fit.train import (
    CODE_LEARNING_RATE,
    DECODER_LEARNING_RATE,
    CellConfig,
    cell_statistics,
)
from terrifi.layers import Layer, LayerParts

UPDATE_STEPS = 2_000  # optimizer steps for the new codes


def update_cells(  # noqa: PLR0913
    field: CellField,
    lat: torch.Tensor,
    lon: torch.Tensor,
    targets: torch.Tensor,
    region: torch.Tensor,
    config: CellConfig,
    log,
    train_decoder: bool = False,
) -> tuple[CellField, dict]:
    """The field retrained on the region's cells (`region`, cell numbers) from new chips at
    (`lat`, `lon`, radians) with `targets` (n, d); and a summary of the update."""
    device = field.codes.device
    region = torch.unique(torch.as_tensor(region, device=device))
    around, weights = healpix.interpolation(lat.to(device), lon.to(device), field.order)
    position = torch.searchsorted(region, around).clamp_max(len(region) - 1)
    inside = region[position] == around
    training = SimpleNamespace(targets=lambda batch: targets[batch].float().to(device))
    basis, triangle = merge_basis(field.decoder)
    shares = (position, torch.where(inside, weights, 0.0))  # the region's cells' shares alone
    masses, sums = cell_statistics(basis, training, shares, len(region))
    labels, codes, kept = repartitioned(field, region, masses, sums, triangle, config, log)
    updated = CellField(field.order, labels, codes, copy.deepcopy(field.decoder)).to(device)
    fresh = torch.arange(len(codes), device=device) >= kept
    train_region(updated, (around, weights.float()), training, fresh, config, log, train_decoder)
    summary = {"region_cells": len(region), "cells_with_data": int((masses > 0).sum()),
               "new_territories": int(fresh.sum()), "chips": len(targets),
               "decoder": "trained" if train_decoder else "frozen"}  # fmt: skip
    log(f"update: {summary}")
    return updated.eval().requires_grad_(False), summary


def merge_basis(decoder) -> tuple:
    """An orthonormal basis of the span of the decoder's basis (`Q`, from `B^T = Q R`), standing
    in for the decoder in the merge statistics; and R, which turns a mean y in it into the
    decoder's code z (z B = y Q^T: z = y R^-T)."""
    q, r = torch.linalg.qr(decoder.basis.detach().T.double())
    return SimpleNamespace(mean=decoder.mean.detach(), basis=q.T.to(decoder.basis.dtype)), r


def repartitioned(field, region, masses, sums, triangle, config, log) -> tuple:  # noqa: PLR0913
    """Every cell's label, the codes (the kept territories' first, renumbered, then the region's
    new ones: its cells with data merged among themselves, the others filled), and how many are
    kept."""
    device = masses.device
    held = masses > 0
    data_cells = region[held]
    edges = healpix.neighbours(data_cells, field.order)
    features = field.decoder.basis.shape[1]
    start = torch.arange(len(data_cells), device=device)
    local, new_masses, new_sums = merge_territories(start, masses[held], sums[held], edges,
                                                    config.price, features, log)  # fmt: skip
    kept = kept_territories(field.labels, region)
    remap = torch.full((len(field.codes),), -1, dtype=torch.long, device=device)
    remap[kept] = torch.arange(len(kept), device=device)
    labels = remap[field.labels].clone()
    labels[region] = len(kept) + healpix.fill(data_cells, local, field.order)[region]
    means = new_sums / new_masses.clamp_min(1e-12)[:, None]
    new_codes = torch.linalg.solve_triangular(triangle, means.T, upper=True).T
    codes = torch.cat([field.codes.detach()[kept], new_codes.to(field.codes.dtype)])
    return labels, codes, len(kept)


def kept_territories(labels: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The territories any cell outside the region uses, sorted: an update keeps their codes,
    renumbered in this order (`repartitioned`)."""
    outside = torch.ones(len(labels), dtype=torch.bool, device=labels.device)
    outside[region] = False
    return torch.unique(labels[outside])


def carried(table: torch.Tensor, old_labels: torch.Tensor, new_labels: torch.Tensor,
            region: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """A per-territory table (t, k) of the field before an update (a layer's residual codes)
    carried to the territories after it: the kept territories' rows as they were, renumbered as
    `update_cells` renumbers them; each new territory the mean of the old rows over its cells (its
    area's mean: cells are equal-area), so one within one old territory inherits its row."""
    kept = kept_territories(old_labels, region)
    count = int(new_labels.max()) + 1
    out = torch.zeros((count, table.shape[1]), dtype=table.dtype, device=table.device)
    out[: len(kept)] = table[kept]
    new = new_labels[region] - len(kept)
    sums = torch.zeros((count - len(kept), table.shape[1]), dtype=torch.float64,
                       device=table.device)  # fmt: skip
    sums.index_add_(0, new, table[old_labels[region]].double())
    cells = torch.bincount(new, minlength=count - len(kept)).clamp_min(1)
    out[len(kept):] = (sums / cells[:, None]).to(table.dtype)
    return out


def train_region(field, blends, training, fresh, config, log, train_decoder: bool) -> None:  # noqa: PLR0913
    """Adam on the new codes (and the decoder with `train_decoder`) for `UPDATE_STEPS` steps:
    steps, not passes, since a region's chips may fill less than one batch."""
    around, weights = blends
    field.codes.register_hook(lambda gradient: gradient * fresh[:, None])
    field.decoder.requires_grad_(train_decoder)
    groups = [{"params": [field.codes], "lr": CODE_LEARNING_RATE * config.learning_rate_scale}]
    if train_decoder:
        groups.append({"params": list(field.decoder.parameters()), "lr": DECODER_LEARNING_RATE})
    optimizer, step = torch.optim.Adam(groups), 0
    territory = field.labels[around]
    while step < UPDATE_STEPS:
        for batch in torch.randperm(len(around), device=around.device).split(BATCH_CHIPS):
            decoded = field.decoder(field.codes[territory[batch]])
            predicted = (weights[batch, :, None] * decoded).sum(1)
            loss = ((predicted - training.targets(batch)) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step % (UPDATE_STEPS // 4) == 0:
                log(f"update step {step}: training MSE {float(loss.detach()):.4f}")
            if step == UPDATE_STEPS:
                break


@torch.no_grad()
def updated_layers(field: CellField, updated: CellField, region: torch.Tensor,
                   values: torch.Tensor, layers: list) -> tuple[torch.Tensor, list]:  # fmt: skip
    """A layered system's values after its satellite field's update (`field` before, `updated`
    after `update_cells` on `region`): `values` (t, d) are its territories' [satellite; each
    layer's], `layers` one (layer, mean, scale, residuals) per layer: the `terrifi.layers.Layer`,
    its satellite codes' standardization, and each territory's residual code before the update
    (`Layer.residuals`). The kept territories keep their rows; each new territory takes the
    decoding of its new code z and, per layer, H([(z - mean) / scale ; r]) with r the residuals
    carried over. Returns the values after the update and each layer's residuals after it."""
    kept = kept_territories(field.labels, region)
    codes = updated.codes.detach()[len(kept):]
    blocks, residuals = [updated.decoder(codes)], []
    for layer, mean, scale, residual in layers:
        moved = carried(residual, field.labels, updated.labels, region)
        standardized = (codes - mean) / scale
        blocks.append(layer.decoder(torch.cat([standardized, moved[len(kept):]], 1)))
        residuals.append(moved)
    return torch.cat([values[kept], torch.cat(blocks, 1)]), residuals


def standardized(embeddings, path=None) -> torch.Tensor:
    """New chips' Panopticon embeddings (n, 768) on the satellite layer's scale, as `update_cells`
    takes them: less the training chips' per-feature mean, over their SD (the released
    `satellite-standardization-v1.safetensors`, or a local copy at `path`). New chips need no
    acquisition cleaning (the paper's wildfire updates ran without it)."""
    from safetensors.torch import load_file

    from terrifi.hub import STANDARDIZATION, weights

    if path is None:
        path = weights(filename=STANDARDIZATION[0], sha256=STANDARDIZATION[1])
    stats = load_file(str(path))
    embeddings = torch.as_tensor(embeddings, dtype=torch.float64)
    return ((embeddings - stats["mean"]) / stats["sd"]).float()


@torch.no_grad()
def updated_model(model, updated: CellField, region: torch.Tensor):
    """A `TerriFi` model after its satellite field's update (`updated`, from `update_cells` on
    `region`), queried as before: kept territories keep their codes, residuals, land types, and
    values exactly; new territories take their new satellite codes, each layer's residual codes
    carried over (`carried`), the nearest land type, and their cells' share of the old chip
    masses."""
    from terrifi.model import TerriFi

    old = model.satellite.labels
    region = torch.unique(torch.as_tensor(region, device=old.device))
    layers = {name: carried_layer(parts, old, updated.labels, region)
              for name, parts in model.layers.items()}  # fmt: skip
    extras = dict(model.extras)
    if "types" in extras:
        kept = kept_territories(old, region).cpu().numpy()
        centres = torch.as_tensor(extras["centres"], device=updated.codes.device).float()
        nearest = torch.cdist(updated.codes.detach()[len(kept):].float(), centres).argmin(1)
        extras["types"] = np.concatenate([extras["types"][kept],
                                          nearest.cpu().numpy().astype(extras["types"].dtype)])
        extras["masses"] = carried_masses(extras["masses"], old, updated.labels, region)
    out = TerriFi(updated, layers, extras, model.layout.names, model.table is not None)
    out.info = dict(model.info)
    return out


def carried_layer(parts, old_labels, new_labels, region):
    """A layer's parts after an update: its decoder and standardization, each territory's whole
    residual code carried to the new territories (`carried`)."""
    layer = parts.layer
    residuals = carried(layer.residuals(), old_labels, new_labels, region)
    moved = Layer(parts.mean.shape[0], parts.width, torch.zeros(len(residuals)),
                  residuals.shape[1], regional=False).to(residuals.device)  # fmt: skip
    moved.decoder.load_state_dict(layer.decoder.state_dict())
    moved.territory_codes.copy_(residuals)
    out = LayerParts(moved, parts.mean, parts.scale)
    return out.to(residuals.device).eval().requires_grad_(False)


def carried_masses(masses: np.ndarray, old_labels, new_labels, region) -> np.ndarray:
    """Each territory's chip mass after an update: the kept ones' as they were; a new one, the
    old masses of its cells (an old territory's mass spread evenly over its cells)."""
    per_cell = torch.as_tensor(masses, dtype=torch.float64, device=old_labels.device)
    per_cell = per_cell / torch.bincount(old_labels, minlength=len(masses)).clamp_min(1)
    table = carried(per_cell[:, None], old_labels, new_labels, region)[:, 0]
    cells = torch.bincount(new_labels, minlength=len(table)).double()
    kept = kept_territories(old_labels, region)
    table[len(kept):] *= cells[len(kept):]
    out = table.cpu().numpy().astype(masses.dtype)
    out[: len(kept)] = masses[kept.cpu().numpy()]
    return out
