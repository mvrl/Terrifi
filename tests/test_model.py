"""The model (`terrifi.model`): a field and its layers in one file, queried at points, over disks,
and over polygons, with every layer or a choice of them, cached or not."""

import numpy as np
import pytest
import shapely
import torch

from terrifi import field as fields
from terrifi.model import as_geometries, load_file

POLYGONS = [shapely.box(-99.8, 35.2, -99.2, 35.6), shapely.box(-99.0, 35.5, -98.7, 35.9),
            shapely.box(-99.501, 35.401, -99.5, 35.4015)]  # the last holds no cell centre
LAT, LON = np.array([35.3, 35.5, 35.9, 0.0]), np.array([-99.9, -99.3, -98.6, 10.0])


def test_the_model_reads_its_layers_side_by_side(path, field):
    model = load_file(path)
    assert model.layout.names == ("satellite", "ground", "climate") and model.width == 24 + 5 + 3
    every = torch.arange(field.territories())
    satellite = field.decoder(field.codes)
    assert torch.allclose(model.table[:, :24], satellite, atol=1e-6)
    ground = model.layers["ground"].table(field.codes)
    assert torch.allclose(model.table[:, model.layout.columns("ground")], ground, atol=1e-6)
    points = model.points(LAT, LON)
    expected = field.with_values(model.table).evaluate_latlon(*(torch.as_tensor(np.radians(x))
                                                               for x in (LAT, LON)))  # fmt: skip
    assert np.allclose(points, expected.numpy(), atol=1e-6) and len(every) == len(model.table)


def test_uncached_queries_equal_cached_ones(path):
    cached, lazy = load_file(path), load_file(path, cache=False)
    assert lazy.table is None
    assert np.allclose(cached.points(LAT, LON), lazy.points(LAT, LON), atol=1e-5)
    assert np.allclose(cached.disks(LAT, LON, 20), lazy.disks(LAT, LON, 20), atol=1e-5)
    assert np.allclose(cached.regions(POLYGONS), lazy.regions(POLYGONS), atol=1e-5)
    assert np.allclose(cached.region_features(POLYGONS), lazy.region_features(POLYGONS),
                       atol=1e-4)  # fmt: skip


def test_a_choice_of_layers_reads_only_those(path):
    every, some = load_file(path), load_file(path, layers=["climate", "satellite"])
    assert some.layout.names == ("climate", "satellite") and some.width == 3 + 24
    full = every.points(LAT, LON)
    mine = some.points(LAT, LON)
    assert np.allclose(mine[:, :3], full[:, every.layout.columns("climate")], atol=1e-6)
    assert np.allclose(mine[:, 3:], full[:, :24], atol=1e-6)
    with pytest.raises(ValueError, match="unknown layers"):
        load_file(path, layers=["satellite", "people"])


def test_regions_are_their_cells_area_means(path):
    model = load_file(path)
    terms = model.terms(POLYGONS)
    means = model.regions(POLYGONS)
    region, territory, area = terms
    for k in range(len(POLYGONS)):
        mine = region == k
        expected = (area[mine, None] * model.table[territory[mine]].double()).sum(0) / area[mine].sum()
        assert np.allclose(means[k], expected.numpy(), atol=1e-5)
    features = model.region_features(POLYGONS, area_km2=np.array([1.0, 2.0, 3.0]))
    assert features.shape == (3, 2 * model.width + 81) and np.isfinite(features).all()
    assert np.allclose(features[:, -1], np.log10([1.0, 2.0, 3.0]))
    assert np.allclose(features[:, :model.width], means, atol=1e-5)
    indptr, _, shares = model.shares(POLYGONS)
    assert np.allclose(np.add.reduceat(shares, indptr[:-1]), 1)


def test_disks_and_multiscale(path):
    model = load_file(path)
    scales = model.multiscale(LAT, LON, radii_km=(15, 40))
    assert list(scales) == ["point", "15km", "40km"]
    assert np.allclose(scales["15km"], fields.disk_means(model.field, LAT, LON, 15), atol=1e-6)


def test_land_types_and_memberships(path, field):
    model = load_file(path)
    types, shares = model.memberships()
    assert types.shape[0] == field.territories() and np.allclose(shares.sum(1), 1, atol=1e-5)
    assert (types[:, 0] == model.land_types()).mean() > 0.5  # mostly nearest their own centre
    content = model.content(count=4)
    assert content.shape == (field.territories(), 4)


def test_polygons_come_as_shapely_or_geojson():
    box = shapely.box(0, 0, 1, 1)
    geojson = shapely.geometry.mapping(box)
    feature = {"type": "Feature", "geometry": geojson, "properties": {}}
    collection = {"type": "FeatureCollection", "features": [feature, feature]}
    for given, count in ((box, 1), ([box, box], 2), (geojson, 1), (feature, 1), (collection, 2)):
        out = as_geometries(given)
        assert len(out) == count and all(g.equals(box) for g in out)
