"""Local updates (`terrifi.update`): new chips refit their region, everywhere else stays the same,
and layers follow."""

import numpy as np
import shapely
import torch
from conftest import CONFIG
from test_healpix import found

from terrifi import healpix
from terrifi.fit.train import radians_of
from terrifi.layers import Layer
from terrifi.model import load_file
from terrifi.update import (
    carried,
    kept_territories,
    standardized,
    update_cells,
    updated_layers,
    updated_model,
)

BOX = shapely.box(-99.6, 35.3, -99.1, 35.7)


def region_and_chips(chips):
    region = found([BOX], CONFIG.order)[0]
    rows = np.flatnonzero(shapely.contains_xy(BOX, chips.latlon[:, 1], chips.latlon[:, 0]))
    return region, rows, *radians_of(chips, rows)


def test_an_update_follows_new_chips_in_its_region_and_leaves_the_rest_exactly(chips, field):
    region, rows, lat, lon = region_and_chips(chips)
    east = torch.as_tensor(chips.latlon[:, 1] > -99.2)  # the land there became the east's
    shift = chips.embeddings[east].float().mean(0) - chips.embeddings[~east].float().mean(0)
    targets = chips.embeddings[rows].float() + shift
    updated, summary = update_cells(field, lat, lon, targets, region, CONFIG, lambda message: None)
    every_lat, every_lon = radians_of(chips, np.arange(len(chips.latlon)))
    around, _ = healpix.interpolation(every_lat, every_lon, CONFIG.order)
    away = ~torch.isin(around, region).any(1)
    assert away.sum() > 1000 and summary["new_territories"] > 0
    assert torch.equal(field.evaluate_latlon(every_lat[away], every_lon[away]),
                       updated.evaluate_latlon(every_lat[away], every_lon[away]))  # fmt: skip

    def error(f):
        return float(((f.evaluate_latlon(lat, lon) - targets) ** 2).mean())

    assert error(updated) < 0.5 * error(field)


def test_carried_tables_keep_the_kept_rows_and_average_the_new_territories_cells(chips, field):
    region, rows, lat, lon = region_and_chips(chips)
    updated, _ = update_cells(field, lat, lon, chips.embeddings[rows].float(), region, CONFIG,
                              lambda message: None)  # fmt: skip
    table = torch.randn(len(field.codes), 5, dtype=torch.float64)
    out = carried(table, field.labels, updated.labels, region)
    kept = kept_territories(field.labels, region)
    assert out.shape == (len(updated.codes), 5) and torch.equal(out[: len(kept)], table[kept])
    first = updated.labels[region][0]
    mine = region[updated.labels[region] == first]
    assert torch.allclose(out[first], table[field.labels[mine]].mean(0))


def test_layers_follow_an_update_keeping_the_kept_territories_exactly(chips, field):
    """A model's kept territories keep their values; a new territory's layer values are the
    layer decoded from its new satellite code and the residual carried to it."""
    region, rows, lat, lon = region_and_chips(chips)
    updated, _ = update_cells(field, lat, lon, chips.embeddings[rows].float() + 1.0, region,
                              CONFIG, lambda message: None)  # fmt: skip
    torch.manual_seed(0)
    layer = Layer(field.codes.shape[1], 3, torch.zeros(len(field.codes)), 2, regional=False)
    for parameter in layer.parameters():
        torch.nn.init.normal_(parameter)
    residuals = torch.randn(len(field.codes), 2)
    mean, scale = torch.zeros(field.codes.shape[1]), torch.ones(field.codes.shape[1])
    values = torch.randn(len(field.codes), field.decoder(field.codes[:1]).shape[1] + 3)
    after, moved = updated_layers(field, updated, region, values, [(layer, mean, scale, residuals)])
    kept = kept_territories(field.labels, region)
    assert after.shape[0] == len(updated.codes) and torch.equal(after[: len(kept)], values[kept])
    assert torch.equal(moved[0], carried(residuals, field.labels, updated.labels, region))
    new = updated.codes.detach()[len(kept):]
    expected = layer.decoder(torch.cat([new, moved[0][len(kept):]], 1))
    assert torch.allclose(after[len(kept):, -3:], expected)
    assert torch.allclose(after[len(kept):, :-3], updated.decoder(new))


def test_an_updated_model_answers_queries_and_keeps_the_rest_exactly(chips, path):
    """`updated_model`: every layer's values away from the region bit-identical, the new
    territories' values those `updated_layers` gives, and land types and masses for all."""
    model = load_file(path)
    region, rows, lat, lon = region_and_chips(chips)
    updated, _ = update_cells(model.satellite, lat, lon, chips.embeddings[rows].float() + 1.0,
                              region, CONFIG, lambda message: None)  # fmt: skip
    after = updated_model(model, updated, region)
    every_lat, every_lon = radians_of(chips, np.arange(len(chips.latlon)))
    around, _ = healpix.interpolation(every_lat, every_lon, CONFIG.order)
    away = ~torch.isin(around, region).any(1)
    degrees = np.rad2deg(every_lat[away].numpy()), np.rad2deg(every_lon[away].numpy())
    assert np.array_equal(model.points(*degrees), after.points(*degrees))
    parts = [(p.layer, p.mean, p.scale, p.layer.residuals()) for p in model.layers.values()]
    expected, _ = updated_layers(model.satellite, updated, region, model.table, parts)
    assert torch.allclose(after.table, expected, rtol=1e-4, atol=1e-4), (after.table - expected).abs().max()
    count = after.territories()
    assert len(after.land_types()) == count and len(after.extras["masses"]) == count
    kept = kept_territories(model.satellite.labels, region).numpy()
    assert np.array_equal(after.land_types()[: len(kept)], model.land_types()[kept])
    assert np.array_equal(after.extras["masses"][: len(kept)], model.extras["masses"][kept])
    per_cell = model.extras["masses"] / np.bincount(model.satellite.labels.numpy())
    new = after.extras["masses"][len(kept):].sum()
    assert np.isclose(new, per_cell[model.satellite.labels[region].numpy()].sum(), rtol=1e-5)
    types, _ = after.memberships()
    assert (types[:, 0] == after.land_types()).mean() > 0.5


def test_new_chips_are_standardized_by_the_stored_mean_and_sd(tmp_path):
    from safetensors.torch import save_file

    stats = {"mean": torch.tensor([1.0, -2.0], dtype=torch.float64),
             "sd": torch.tensor([2.0, 0.5], dtype=torch.float64)}  # fmt: skip
    save_file(stats, tmp_path / "stats.safetensors")
    out = standardized(np.array([[3.0, -1.0]]), tmp_path / "stats.safetensors")
    assert out.dtype == torch.float32 and torch.equal(out, torch.tensor([[1.0, 2.0]]))
