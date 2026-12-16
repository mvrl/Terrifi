"""Synthetic chips and a small fitted field, shared by the tests (CPU, seconds, no data)."""

import numpy as np
import pytest
import torch

from terrifi import layers as layer_parts
from terrifi.fit.chips import HOLDOUT_SHARE, Chips, standardized_on_device
from terrifi.fit.landtypes import type_means
from terrifi.fit.train import CellConfig, fit_cells
from terrifi.geo import to_unit
from terrifi.layers import Layer, LayerParts
from terrifi.model import save

SOUTH, NORTH, WEST, EAST = 35.0, 36.0, -100.0, -98.5  # a small box in Kansas and Oklahoma
DIMENSION = 24
CONFIG = CellConfig(  # TerriFi's recipe (land types and regions), small: cells of 13 km
    order=9, price=0.05, type_price=2.0, region_price=2.0, epochs=3, code_dimension=6,
    decoder_hidden=16,
)


def synthetic_chips(count: int = 6000, seed: int = 0) -> Chips:
    """Chips on a jittered grid, embeddings smooth in position plus a step across a border."""
    rng = np.random.default_rng(seed)
    side = int(np.sqrt(count))
    lat, lon = np.meshgrid(np.linspace(SOUTH, NORTH, side), np.linspace(WEST, EAST, side))
    latlon = np.column_stack([lat.ravel(), lon.ravel()]) + rng.normal(0, 0.002, (side * side, 2))
    frequencies = rng.normal(0, 3, (DIMENSION, 2))
    phases = rng.uniform(0, 2 * np.pi, DIMENSION)
    embeddings = np.sin(latlon @ frequencies.T + phases) + 1.5 * (
        latlon[:, 1:] > -99.2
    ) * rng.normal(0, 1, DIMENSION)
    embeddings += rng.normal(0, 0.1, embeddings.shape)
    heldout = rng.random(len(latlon)) < HOLDOUT_SHARE
    standardized = standardized_on_device(
        embeddings.astype(np.float16), np.arange(len(latlon)), "cpu"
    )
    return Chips(latlon, to_unit(latlon), heldout, standardized)


@pytest.fixture(scope="session")
def config() -> CellConfig:
    return CONFIG


@pytest.fixture(scope="session")
def chips() -> Chips:
    return synthetic_chips()


@pytest.fixture(scope="session")
def field(chips):
    """The small field on cells, fitted to the training chips."""
    torch.manual_seed(0)
    fitted = fit_cells(chips, np.flatnonzero(~chips.heldout), CONFIG, lambda message: None)
    return fitted.eval().requires_grad_(False)


def random_layer(field, outputs: int, regional: bool, seed: int) -> LayerParts:
    """A layer with random H and residual codes on the field's territories."""
    torch.manual_seed(seed)
    count = field.territories()
    regions = torch.arange(count) // 3
    layer = Layer(field.codes.shape[1], outputs, regions, 2, regional)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_()
    codes = field.codes.detach()
    return LayerParts(layer, codes.mean(0), codes.std(0))


@pytest.fixture(scope="session")
def path(field, tmp_path_factory):
    """A small model's file: the field with a ground layer (regions) and a climate layer."""
    layers = {"ground": random_layer(field, 5, True, 0), "climate": random_layer(field, 3, False, 1)}
    info = field.landtypes
    centres = type_means(field.codes.detach(), info["territory_masses"], info["territory_types"],
                         info["types"])  # fmt: skip
    extras = {"types": info["territory_types"].numpy().astype(np.int16),
              "centres": centres.numpy(), "masses": info["territory_masses"].numpy()}
    out = tmp_path_factory.mktemp("model") / "model.safetensors"
    save(out, field, {k: layer_parts.state(v) for k, v in layers.items()}, extras, {"test": 1})
    return out
