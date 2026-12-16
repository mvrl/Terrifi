"""The field on cells (`terrifi.field`), fitted to synthetic chips (`terrifi.fit`): its fit, its
file, points, regions, disks, and pooled features."""

import numpy as np
import shapely
import torch
from test_healpix import found

from terrifi import field as fields
from terrifi import healpix
from terrifi.fit.chips import r_squared
from terrifi.fit.train import load_field, radians_of, save_field
from terrifi.pooling import Components

BOX = (((35.0, 36.0), (-100.0, -98.5)),)


def test_a_field_fits_on_cells_and_comes_back_from_its_file(chips, field, tmp_path):
    heldout = np.flatnonzero(chips.heldout)

    def predict(model):
        return lambda rows: model.evaluate_latlon(*radians_of(chips, rows))

    assert r_squared(predict(field), chips, heldout) > 0.5
    around, _ = healpix.interpolation(*radians_of(chips, np.flatnonzero(~chips.heldout)),
                                      field.order)  # fmt: skip
    assert field.territories() < len(torch.unique(around))  # territories merge cells
    assert len(field.labels) == 12 * healpix.side(field.order) ** 2  # every cell has one
    save_field(field, tmp_path / "field.safetensors")
    loaded = load_field(tmp_path / "field.safetensors")
    assert torch.equal(loaded.labels, field.labels)
    rows = heldout[:300]
    assert torch.equal(predict(loaded)(rows), predict(field)(rows))
    payload = sum(v.nbytes for v in fields.state(field).values())
    assert abs(payload - field.stored_bytes()) < 64  # what is reported is what is written


def test_values_side_by_side_read_as_a_field(field):
    values = torch.randn(field.territories(), 5, generator=torch.Generator().manual_seed(0))
    system = field.with_values(values)
    system.decode_codes()
    assert torch.equal(system.decoded, values) and torch.equal(system.labels, field.labels)
    lat, lon = torch.tensor([0.61, 0.6]), torch.tensor([-1.72, -1.7])
    around, weights = healpix.interpolation(lat, lon, field.order)
    blended = (weights[..., None].float() * values[field.labels[around]]).sum(1)
    assert torch.allclose(system.evaluate_latlon(lat, lon), blended)


def test_the_pooling_is_fitted_on_every_cells_value(field):
    pool = fields.fit_pooling(field, BOX, margin_degrees=0.5)
    wide = healpix.edge_table([shapely.box(-100.5, 34.5, -98.0, 36.5)], "cpu")
    _, start, stop = healpix.polygon_ranges(wide, field.order)
    which, k = healpix.expand(start, stop - start)
    every = Components.fit(field.values_of(field.labels[start[which] + k]).float().numpy())
    assert np.allclose(pool.mean.numpy(), every.mean)
    top = np.abs(pool.directions.numpy()[:3] @ every.directions[:3].T)  # up to sign
    assert np.allclose(top, np.eye(3), atol=1e-6)


def test_regions_pool_their_cells_areas_by_territory(field):
    field.decode_codes()
    pool = fields.fit_pooling(field, BOX, margin_degrees=2.0)
    outlines = [shapely.box(-99.8, 35.2, -99.2, 35.6), shapely.box(-99.0, 35.5, -98.7, 35.9),
                shapely.box(-99.501, 35.401, -99.5, 35.4015)]  # the last smaller than a cell
    area = np.array([2000.0, 1000.0, 0.01])
    terms = fields.polygon_terms(field, outlines)
    features = fields.pooled(field, pool, terms, area)
    width = field.decoder.basis.shape[1]
    assert features.shape[0] == 3 and np.isfinite(features).all()
    indptr, codes, shares = fields.code_shares(terms, len(outlines))
    sums = np.add.reduceat(shares, indptr[:-1])
    assert np.allclose(sums, 1) and len(indptr) == 4 and (np.diff(indptr) > 0).all()
    region, territory, held = fields.polygon_terms(field, outlines[:1])
    mean = (held[:, None] * field.values_of(territory).double()).sum(0) / held.sum()
    assert np.allclose(features[0, :width], mean.numpy(), atol=1e-5)  # the pooled mean
    means = fields.region_means(field, terms, len(outlines)).numpy()
    assert np.allclose(means[:, :width], features[:, :width], atol=1e-5)


def test_disk_means_are_their_cells_mean(field):
    field.decode_codes()
    lat, lon = np.array([35.5]), np.array([-99.3])
    mean = fields.disk_means(field, lat, lon, 15.0)
    _, start, stop = healpix.disk_ranges(torch.tensor(np.radians(lat)),
                                         torch.tensor(np.radians(lon)), 15.0, field.order)  # fmt: skip
    every = torch.cat([torch.arange(a, b) for a, b in zip(start.tolist(), stop.tolist(), strict=True)])
    expected = field.values_of(field.labels[every]).double().mean(0)
    assert np.allclose(mean[0], expected.numpy(), atol=1e-5)


def test_a_polygon_away_from_the_chips_takes_the_nearest_territories(field):
    field.decode_codes()
    away = shapely.box(-97.0, 35.4, -96.99, 35.41)  # east of the chips, smaller than a cell
    terms = fields.polygon_terms(field, [away])
    features = fields.pooled(field, fields.fit_pooling(field, BOX, 2.0), terms, np.array([1.0]))
    assert np.isfinite(features).all()
    indptr, codes, shares = fields.code_shares(terms, 1)
    assert indptr.tolist() == [0, len(codes)] and np.isclose(shares.sum(), 1)


def test_a_polygons_cells_are_the_scanlines(field):
    box = shapely.box(-99.6, 35.3, -99.1, 35.7)
    cells = found([box], field.order)[0]
    _, territory, area = fields.polygon_terms(field, [box])
    assert np.isclose(float(area.sum()), len(cells) * healpix.cell_area_km2(field.order))
    assert set(territory.tolist()) == set(field.labels[cells].tolist())
