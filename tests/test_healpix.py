"""HEALPix cells (`terrifi.healpix`): the grid, regions as cell ranges, labels as runs."""

import math

import numpy as np
import pytest
import shapely
import torch

from terrifi import healpix
from terrifi.geo import EARTH_RADIUS_KM


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_every_cells_centre_is_in_the_cell(order):
    every = torch.arange(12 * healpix.side(order) ** 2)
    assert torch.equal(healpix.cell_of(*healpix.centres(every, order), order), every)


def test_a_point_is_within_a_cell_of_its_cells_centre():
    g = torch.Generator().manual_seed(0)
    lat = torch.asin(torch.rand(20000, generator=g, dtype=torch.float64) * 2 - 1)
    lon = torch.rand(20000, generator=g, dtype=torch.float64) * 2 * math.pi
    clat, clon = healpix.centres(healpix.cell_of(lat, lon, 9), 9)
    cosine = torch.sin(lat) * torch.sin(clat) + torch.cos(lat) * torch.cos(clat) * torch.cos(lon - clon)
    gap = torch.arccos(cosine.clamp(-1, 1)) * EARTH_RADIUS_KM
    assert float(gap.max()) < 1.1 * math.sqrt(healpix.cell_area_km2(9))


def test_regions_take_the_cells_whose_centres_are_inside():
    box = shapely.box(-100, 35, -99, 36)
    hole = shapely.box(-99.7, 35.3, -99.3, 35.7)
    shape = shapely.Polygon(box.exterior.coords, [hole.exterior.coords])
    owner, start, stop = healpix.polygon_ranges(healpix.edge_table([shape], "cpu"), 11)
    found = torch.cat([torch.arange(a, b) for a, b in zip(start.tolist(), stop.tolist(), strict=True)])
    lat, lon = healpix.centres(found, 11)
    lon = torch.where(lon > math.pi, lon - 2 * math.pi, lon)
    assert shapely.contains_xy(shape, np.degrees(lon.numpy()), np.degrees(lat.numpy())).all()
    area = float((stop - start).sum()) * healpix.cell_area_km2(11)
    true = EARTH_RADIUS_KM**2 * math.radians(1) * (math.sin(math.radians(36)) - math.sin(math.radians(35)))
    true -= EARTH_RADIUS_KM**2 * math.radians(0.4) * (
        math.sin(math.radians(35.7)) - math.sin(math.radians(35.3)))  # fmt: skip
    assert area == pytest.approx(true, rel=0.02)
    _, start, stop = healpix.disk_ranges(torch.tensor([math.radians(35.0)]),
                                         torch.tensor([math.radians(-99.0)]), 80.0, 11)  # fmt: skip
    cap = 2 * math.pi * EARTH_RADIUS_KM**2 * (1 - math.cos(80 / EARTH_RADIUS_KM))
    assert float((stop - start).sum()) * healpix.cell_area_km2(11) == pytest.approx(cap, rel=0.01)


def found(shapes, order: int = 9) -> list[torch.Tensor]:
    """Each shape's cells by the scanline (`polygon_ranges`), sorted, repeats kept."""
    owner, start, stop = healpix.polygon_ranges(healpix.edge_table(shapes, "cpu"), order)
    which, k = healpix.expand(start, stop - start)
    cells = start[which] + k
    return [cells[owner[which] == i].sort().values for i in range(len(shapes))]


def inside(shape, order: int = 9) -> torch.Tensor:
    """The shape's cells by brute force: every cell of the rings across it whose centre the
    shape covers (longitude in [-180, 180), so a centre on the antimeridian is counted once)."""
    _, south, _, north = shape.bounds
    z = torch.tensor([math.sin(math.radians(north)), math.sin(math.radians(south))])
    top, bottom = healpix.ring_coordinate(z.double(), order).tolist()
    _, first, count, _ = healpix.ring_table(order, "cpu")
    rings = range(max(1, int(top) - 1), min(4 * healpix.side(order) - 1, int(bottom) + 2) + 1)
    cells = torch.cat([torch.arange(int(first[i]), int(first[i] + count[i])) for i in rings])
    lat, lon = (np.degrees(c.numpy()) for c in healpix.centres(cells, order))
    covered = shapely.intersects_xy(shape, (lon + 180) % 360 - 180, lat)
    return cells[torch.as_tensor(covered)]


@pytest.mark.parametrize("shape", [
    shapely.Point(-90, 41.8).buffer(2.0),  # across the polar cap's edge (z = 2/3)
    shapely.Point(-150, 64).buffer(3.0),  # in the cap
    shapely.box(-20, 40, 170, 41),  # wider than 180 degrees, not across the antimeridian
    shapely.MultiPolygon([shapely.box(178.5, -18, 180, -16), shapely.box(-180, -18, -178.5, -16)]),
    shapely.Polygon([(-180, 70), (180, 70), (180, 90), (-180, 90)]),  # the cap above 70N
])  # fmt: skip
def test_a_polygon_takes_exactly_the_cells_whose_centres_are_inside(shape):
    assert torch.equal(found([shape])[0], inside(shape))


def test_polygons_sharing_an_edge_split_its_cells():
    west, east = shapely.box(-1, 10, 0, 11), shapely.box(0, 10, 1, 11)  # centres on 0 E
    a, b, both = found([west, east, shapely.box(-1, 10, 1, 11)])
    assert torch.equal(torch.cat([a, b]).sort().values, both)


def test_runs_give_labels_and_overlaps():
    base = int(healpix.rings(torch.tensor([2 * healpix.side(11)]), 11)[1])  # a belt ring's first
    cell = base + torch.tensor([3, 4, 5, 9, 10, 11, 12])
    label = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    runs = healpix.Runs.of(cell, label, 11)
    assert (runs.start - base).tolist() == [3, 5, 9, 11] and (runs.stop - base).tolist() == [5, 6, 11, 13]
    assert runs.label_of(base + torch.tensor([4, 7, 12])).tolist() == [0, -1, 2]
    owner, which, held = runs.overlaps(torch.tensor([0, 1]), base + torch.tensor([4, 0]),
                                       base + torch.tensor([11, 20]))  # fmt: skip
    assert sorted(zip(owner.tolist(), which.tolist(), held.tolist(), strict=True)) == [
        (0, 0, 1), (0, 1, 1), (0, 1, 2), (1, 0, 2), (1, 1, 1), (1, 1, 2), (1, 2, 2)]  # fmt: skip


def test_packed_runs_come_back_exactly():
    order, g = 7, torch.Generator().manual_seed(0)
    cells = torch.randperm(12 * healpix.side(order) ** 2, generator=g)[:60000].sort().values
    lat, lon = healpix.centres(cells, order)
    label = (torch.floor((lat + 2) * 9) * 50 + torch.floor(lon * 7)).long()  # blobs, >= 0
    runs = healpix.Runs.of(cells, label, order)
    back = healpix.Runs.unpack(runs.pack(order), order)
    for name in ("start", "stop", "label"):
        assert torch.equal(getattr(back, name), getattr(runs, name)), name


def test_the_fill_gives_every_cell_its_nearest_labelled_cells_label():
    order = 4
    north, south = (healpix.cell_of(torch.tensor([lat]), torch.tensor([1.0]), order)
                    for lat in (1.2, -1.2))  # fmt: skip
    seeds = torch.cat([north, south])
    label = healpix.fill(seeds, torch.tensor([0, 1]), order)
    assert (label >= 0).all() and label[seeds].tolist() == [0, 1]
    lat, _ = healpix.centres(torch.arange(len(label)), order)
    assert (label[lat > 0.05] == 0).all() and (label[lat < -0.05] == 1).all()


def test_neighbours_are_the_ring_and_the_two_bracketing_cells_above_and_below():
    grid = torch.linspace(-0.01, 0.01, 60, dtype=torch.float64)
    lat, lon = torch.meshgrid(0.6 + grid, 1.0 + grid, indexing="ij")
    block = torch.unique(healpix.cell_of(lat.reshape(-1), lon.reshape(-1), 11))
    pairs = healpix.neighbours(block, 11)
    degree = torch.bincount(pairs[:, 0], minlength=len(block))
    assert int(degree.max()) == 6 and (degree == 6).float().mean() > 0.8  # inside the patch: 6
    forward = set(map(tuple, pairs.tolist()))
    assert all((b, a) in forward for a, b in forward)  # both ways
