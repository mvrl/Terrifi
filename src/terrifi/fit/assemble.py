"""TerriFi as one file, from a fitted satellite field and its layers (`terrifi assemble`, the
last step of training).

1. **Land types** (`land_types`): the field's territories grouped again by the land-type merge
   (`terrifi.fit.partition.merge_territories` with code-space candidates only, as a fit groups
   its own) at `TYPE_PRICE` (48 types for TerriFi), on the trained codes in an orthonormal basis
   of the decoder's linear part (`terrifi.update.merge_basis`, so the price keeps its units),
   each territory weighing its training chips; each type's centre its territories' chip-weighted
   mean code. Territories are untouched: only their grouping.
2. **Components** the model stores so that its features do not depend on where they are computed:
   the region features' pooling (`terrifi.field.fit_pooling`: on every land cell's values) and
   adaptive integration's content (`TerriFi.content_components`: 128 components of the values of
   200,000 territories drawn by their chips).
3. **The file** (`terrifi.model.save`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from terrifi import layers as layer_parts
from terrifi.fit.landtypes import type_means
from terrifi.fit.partition import TYPE_CANDIDATES, merge_territories
from terrifi.model import TerriFi, save
from terrifi.update import merge_basis

TYPE_PRICE = 23_000.0


@torch.no_grad()
def land_types(field, masses: torch.Tensor, price: float = TYPE_PRICE) -> tuple:
    """(t,) each territory's land type and (K, c) the types' centres, merged at `price`."""
    device = field.codes.device
    masses = masses.to(device).double()
    _, triangle = merge_basis(field.decoder)
    linear = field.codes.detach().double() @ triangle.T  # z B = y Q^T: y = z R^T
    count, features = len(masses), field.decoder.basis.shape[1]
    groups, group_masses, _ = merge_territories(
        torch.arange(count, device=device), masses, masses[:, None] * linear,
        torch.zeros((0, 2), dtype=torch.long, device=device), price, features,
        lambda message: None, TYPE_CANDIDATES,
    )  # fmt: skip
    centres = type_means(field.codes.detach(), masses, groups, len(group_masses))
    return groups, centres


@torch.no_grad()
def assemble(field, layers: dict, masses: np.ndarray, output: Path, info: dict, log,  # noqa: PLR0913
             price: float = TYPE_PRICE) -> TerriFi:  # fmt: skip
    """Write TerriFi: the satellite `field`, `layers` ({name: its stored arrays,
    `terrifi.layers.state`}), its land types, and its stored components; returns the model."""
    types, centres = land_types(field, torch.as_tensor(masses), price)
    log(f"land types at price {price:g}: {len(centres)}")
    extras = {"types": types.cpu().numpy().astype(np.int16),
              "centres": centres.cpu().numpy().astype(np.float32),
              "masses": np.asarray(masses, np.float32)}  # fmt: skip
    device = str(field.codes.device)
    parts = {name: layer_parts.from_state(arrays, field.territories(), device)
             for name, arrays in layers.items()}  # fmt: skip
    model = TerriFi(field, parts, {"names": ("satellite", *layers), **extras}, None)
    pool = model.pooling()
    content = model.content_components()
    extras |= {"pooling_mean": pool.mean.cpu().numpy(), "pooling_directions":
               pool.directions.cpu().numpy(), "pooling_edges": pool.edges.cpu().numpy(),
               "content_mean": content.mean, "content_directions": content.directions}  # fmt: skip
    save(output, field, layers, extras, info)  # the state is copied to the CPU, the field stays
    log(f"wrote {output}: {output.stat().st_size / 1e6:.1f} MB")
    (output.with_suffix(".json")).write_text(json.dumps({"land_types": len(centres), **info},
                                                        indent=1) + "\n")  # fmt: skip
    return model
