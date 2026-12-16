"""HEALPix in RING order (Gorski et al. 2005) on torch tensors: the grid of the field's cells.

The sphere is cut into 12 n^2 cells of equal area (n = 2^order); in RING order they are numbered
along iso-latitude rings, north to south, each ring west to east from longitude 0, so a run of
consecutive cells on a ring is a range of cell indices. Rings 1 to n - 1 and 3n + 1 to 4n - 1
(the polar caps) hold 4i cells (i counted from the nearer pole); rings n to 3n hold 4n.

- `cell_of`: the cell holding each point (`ang2pix_ring`), and `centres`, each cell's centre;
  `interpolation`: the 4 cells around a point and its bilinear weights on them (the two rings
  around it, two cells on each), all on the point's own cell at its centre.
- `rings`: each ring's latitude, first cell, cell count, and centres' offset; `ring_coordinate`,
  the continuous ring number of a latitude, ring i's centres at i.
- `adjacent`: the cells touching a cell: beside it on its ring, and on each adjacent ring the
  two cells whose centres bracket its longitude; `neighbours`, the pairs of given cells that
  touch; `fill`, a label for every cell of the sphere, each cell taking the nearest labelled
  cell's by a flood over touching cells.
- `polygon_ranges` and `disk_ranges`: a region as RING cell ranges, the cells whose centres are
  inside it, by scanline: every edge of the outline read once (which rings' centre lines it
  crosses, and where), the crossings on each ring paired in and out along it, the cells between
  a pair one range; a disk's span on each ring in closed form. The work grows with the rings a
  region spans and its outline's crossings of them, not its area or its vertices.
- `Runs`: labels of sorted cells as runs of consecutive cells of one ring with one label;
  `overlaps`, how many cells of each label every range holds (the area by label of a region,
  in cells); `pack` and `unpack`, the runs as saved: each run's gap and length in a byte (larger
  ones apart), and its label as a bit, the same as the run above it on the previous ring, or
  else in full.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import shapely
import torch

from terrifi.geo import EARTH_RADIUS_KM

HALF_PI = math.pi / 2


def side(order: int) -> int:
    """n, the cells along a base cell's side."""
    return 1 << order


def cell_area_km2(order: int) -> float:
    """Every cell's area."""
    return 4 * math.pi * EARTH_RADIUS_KM**2 / (12 * side(order) ** 2)


def cell_of(lat: torch.Tensor, lon: torch.Tensor, order: int) -> torch.Tensor:
    """(m,) the RING cell holding each point (latitude, longitude in radians)."""
    n = side(order)
    z = torch.sin(lat.double())
    za = z.abs()
    tt = torch.remainder(lon.double(), 2 * math.pi) / HALF_PI  # in [0, 4)
    jp = torch.floor(n * (0.5 + tt) - n * z * 0.75).long()  # the belt: edge lines' indices
    jm = torch.floor(n * (0.5 + tt) + n * z * 0.75).long()
    ir = n + 1 + jp - jm  # its ring, counted from z = 2/3
    ip = torch.div(jp + jm - n + 1 - (ir & 1) + 1, 2, rounding_mode="floor") % (4 * n)
    belt = 2 * n * (n - 1) + (ir - 1) * 4 * n + ip
    tp = tt - torch.floor(tt)  # the caps
    root = n * torch.sqrt((3 * (1 - za)).clamp_min(0))
    ir = torch.floor(tp * root).long() + torch.floor((1 - tp) * root).long() + 1
    ip = torch.floor(tt * ir).long() % (4 * ir)
    north, south = 2 * ir * (ir - 1) + ip, 12 * n * n - 2 * ir * (ir + 1) + ip
    return torch.where(za <= 2 / 3, belt, torch.where(z > 0, north, south))


def rings(i: torch.Tensor, order: int) -> tuple[torch.Tensor, ...]:
    """For rings i (1 to 4n - 1): their centres' latitude (radians), first cell, cell count,
    and the offset c of their centres (cell j of a ring, from 0, at longitude (j + c) 2pi/count),
    looked up in the order's table of rings (`ring_table`)."""
    table = ring_table(order, str(i.device))
    i = i.long().clamp(0, 4 * side(order))
    return tuple(column[i] for column in table)


@cache
def ring_table(order: int, device: str) -> tuple[torch.Tensor, ...]:
    """Every ring's latitude, first cell, cell count, and offset (rings 0 to 4n, the poles
    unused; `rings`), on `device`, made once."""
    n = side(order)
    i = torch.arange(4 * n + 1, device=device)
    polar = torch.where(i < 2 * n, i, 4 * n - i)  # rings from the nearer pole
    cap = polar < n
    z_cap = 1 - polar.double() ** 2 / (3 * n * n)
    z = torch.where(cap, torch.where(i < 2 * n, z_cap, -z_cap), 4 / 3 - 2 * i.double() / (3 * n))
    count = torch.where(cap, 4 * polar, torch.full_like(i, 4 * n))
    first = 2 * n * (n - 1) + (i - n) * 4 * n
    first = torch.where(cap & (i < 2 * n), 2 * polar * (polar - 1), first)
    first = torch.where(cap & (i >= 2 * n), 12 * n * n - 2 * polar * (polar + 1), first)
    offset = torch.where(cap, 0.5, 0.5 * (1 - (i - n) % 2).double())  # the belt: every other
    return torch.arcsin(z.clamp(-1, 1)), first, count, offset


def ring_coordinate(z: torch.Tensor, order: int) -> torch.Tensor:
    """The continuous ring number of z = sin(latitude): ring i's centres at i."""
    n = side(order)
    north = n * torch.sqrt((3 * (1 - z)).clamp_min(0))
    south = 4 * n - n * torch.sqrt((3 * (1 + z)).clamp_min(0))
    return torch.where(z > 2 / 3, north, torch.where(z < -2 / 3, south, n * (2 - 1.5 * z)))


def centres(cells: torch.Tensor, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each RING cell's centre: latitude and longitude (radians, longitude in [0, 2pi))."""
    lat, first, count, offset = rings(ring_of(cells, order), order)
    j = cells - first
    return lat, (j.double() + offset) * 2 * math.pi / count.double()


def ring_of(cells: torch.Tensor, order: int) -> torch.Tensor:
    """(m,) each cell's ring (1 to 4n - 1)."""
    _, first, _, _ = ring_table(order, str(cells.device))
    return torch.searchsorted(first[1:-1], cells, right=True)


def interpolation(lat: torch.Tensor, lon: torch.Tensor, order: int) -> tuple[torch.Tensor, ...]:
    """(m, 4) the cells around each point (radians) and (m, 4) its bilinear weights on them: the
    rings above and below it (one ring north of the first or south of the last), and on each the
    two cells whose centres bracket its longitude, weighted by latitude between the rings and by
    longitude along each."""
    n = side(order)
    lat, lon = lat.double(), lon.double()
    coordinate = ring_coordinate(torch.sin(lat), order)
    above = torch.floor(coordinate).long().clamp(1, 4 * n - 1)
    below = torch.where(coordinate < 1, above, (above + 1).clamp(max=4 * n - 1))
    cells, weights = [], []
    north, *_ = rings(above, order)
    south, *_ = rings(below, order)
    span = (north - south).clamp_min(1e-15)
    down = torch.where(below > above, ((north - lat) / span).clamp(0, 1), 0.0)
    for ring, share in ((above, 1 - down), (below, down)):
        west, east, along = bracket(ring, lon, order)
        cells += [west, east]
        weights += [share * (1 - along), share * along]
    return torch.stack(cells, 1), torch.stack(weights, 1)


def bracket(ring: torch.Tensor, lon: torch.Tensor, order: int) -> tuple[torch.Tensor, ...]:
    """On each `ring`, the two cells whose centres bracket `lon` (radians), west and east, and
    how far along from the west one's centre to the east one's `lon` lies (0 to 1)."""
    _, first, count, offset = rings(ring, order)
    x = torch.remainder(lon.double(), 2 * math.pi) / (2 * math.pi / count.double()) - offset
    west = torch.floor(x)
    along = x - west
    west = west.long()
    return first + west % count, first + (west + 1) % count, along


def above_cell(cells: torch.Tensor, order: int) -> torch.Tensor:
    """(m,) the cell of the previous ring nearest each cell's centre in longitude (-1 on ring
    1)."""
    ring = ring_of(cells, order)
    _, lon = centres(cells, order)
    _, first, count, offset = rings((ring - 1).clamp_min(1), order)
    j = torch.round(lon / (2 * math.pi / count.double()) - offset).long() % count
    return torch.where(ring > 1, first + j, -1)


def adjacent(cells: torch.Tensor, order: int) -> torch.Tensor:
    """(m, 6) the cells touching each cell: the cells beside it on its ring (east, west), and
    the two cells of each adjacent ring whose centres bracket its longitude (-1 past the first or
    last ring)."""
    n = side(order)
    ring = ring_of(cells, order)
    _, lon = centres(cells, order)
    _, first, count, _ = rings(ring, order)
    found = [first + (cells - first + 1) % count, first + (cells - first - 1) % count]
    for step in (-1, 1):
        other = ring + step
        inside = (other >= 1) & (other <= 4 * n - 1)
        west, east, _ = bracket(other.clamp(1, 4 * n - 1), lon, order)
        found += [torch.where(inside, west, -1), torch.where(inside, east, -1)]
    return torch.stack(found, 1)


def neighbours(cells: torch.Tensor, order: int) -> torch.Tensor:
    """(e, 2) the pairs of `cells` (sorted, distinct) that touch (`adjacent`), as positions in
    `cells`, once each way."""
    own = torch.arange(len(cells), device=cells.device)
    pairs = []
    for candidate in adjacent(cells, order).T:
        where = torch.searchsorted(cells, candidate.clamp_min(0)).clamp_max(len(cells) - 1)
        hit = (candidate >= 0) & (cells[where] == candidate) & (candidate != cells)
        pairs.append(torch.stack([own[hit], where[hit]], 1))
    pairs = torch.cat(pairs).sort(1).values.unique(dim=0)
    return torch.cat([pairs, pairs.flip(1)])


def fill(cells: torch.Tensor, labels: torch.Tensor, order: int) -> torch.Tensor:
    """(12 side^2,) a label for every cell of the sphere: each of `cells` (distinct) its own of
    `labels` (never negative), and every other cell the label of the nearest of them in steps
    between touching cells (`adjacent`), a tie to the lowest label: a flood out from them, a ring
    of touching cells at a time."""
    label = torch.full((12 * side(order) ** 2,), -1, dtype=labels.dtype, device=labels.device)
    label[cells] = labels
    frontier = cells
    while len(frontier):
        touching = adjacent(frontier, order)
        source = label[frontier][:, None].expand_as(touching).reshape(-1)
        target = touching.reshape(-1)
        new = (target >= 0) & (label[target.clamp_min(0)] < 0)
        label.scatter_reduce_(0, target[new], source[new], "amin", include_self=False)
        frontier = torch.unique(target[new])
    return label


# --- Regions as cell ranges -------------------------------------------------------------------


def spans_to_ranges(owner, ring, west, east, order: int) -> tuple[torch.Tensor, ...]:
    """(owner, start, stop) RING ranges of the cells on `ring` whose centres' longitude (radians)
    lies in [west, east) (none where east <= west), split where a span wraps around its ring: two
    ranges a span, the second its wrap, and the empty ones dropped at the end. Half-open, so a
    centre on the line between two spans (two polygons sharing an edge, or the parts of a polygon
    split at the antimeridian) is in one of them."""
    _, first, count, offset = rings(ring, order)
    width = 2 * math.pi / count.double()
    low = torch.ceil(west / width - offset).long()
    high = torch.ceil(east / width - offset).long() - 1
    empty = high < low
    whole = high - low + 1 >= count
    low = torch.where(whole, 0, low % count)
    high = torch.where(whole, count - 1, high % count)
    wraps = (high < low) & ~empty
    start = first + low
    stop = torch.where(empty, start, first + torch.where(wraps, count - 1, high) + 1)
    wrapped = torch.where(wraps, first + high + 1, first)
    owner, start, stop = (torch.cat(pair) for pair in ((owner, owner), (start, first),
                                                        (stop, wrapped)))  # fmt: skip
    kept = stop > start
    return owner[kept], start[kept], stop[kept]


def edge_table(outlines_lonlat, device) -> dict:
    """The outlines' edges (every ring of every part and hole, closed), as `owner` (the outline's
    position) and lon0, lat0, lon1, lat1 in radians: the coordinates and the rings' and parts'
    offsets in one pass (`shapely.to_ragged_array`), the rest on `device`. Outlines are read as
    GeoJSON's (RFC 7946) and shapely's: longitude and latitude in degrees, each edge straight in
    them, and a polygon across the antimeridian split there into parts on either side (a polar
    cap: its ring along a parallel, then up the antimeridian to the pole and back)."""
    geoms = np.asarray(outlines_lonlat, dtype=object)
    _, xy, offsets = shapely.to_ragged_array(geoms)  # rings' vertices, parts' rings (, outlines')
    ring_owner = np.arange(len(geoms))
    for level in reversed(offsets[1:]):  # outlines -> parts -> rings
        ring_owner = np.repeat(ring_owner, np.diff(level))
    xy = torch.as_tensor(xy, device=device)
    ring_offsets = torch.as_tensor(offsets[0], device=device)
    owner = torch.as_tensor(ring_owner, device=device).repeat_interleave(ring_offsets.diff())
    lon, lat = xy[:, 0], xy[:, 1]
    last = torch.zeros(len(lon), dtype=torch.bool, device=device)
    last[ring_offsets[1:] - 1] = True  # each ring's closing vertex
    begin = torch.nonzero(~last).squeeze(1)  # an edge from each vertex to the next in its ring
    lon, lat = torch.deg2rad(lon), torch.deg2rad(lat)
    return {"owner": owner[begin], "lon0": lon[begin], "lat0": lat[begin], "lon1": lon[begin + 1],
            "lat1": lat[begin + 1]}  # fmt: skip


def polygon_ranges(edges: dict, order: int) -> tuple[torch.Tensor, ...]:
    """(owner, start, stop) RING ranges of the cells whose centres are inside the polygons of an
    `edge_table` (every part and hole at once: inside where a ring's line has crossed an odd
    number of edges)."""
    n = side(order)
    owner, lon0, lat0, lon1, lat1 = (edges[k] for k in ("owner", "lon0", "lat0", "lon1", "lat1"))
    r0 = ring_coordinate(torch.sin(lat0), order)
    r1 = ring_coordinate(torch.sin(lat1), order)
    # the rings in [low, high): half-open, so a vertex on a centre line counts once (and a ring
    # on the line between two polygons is in one of them); the poles (0 and 4n) hold no ring
    low = torch.ceil(torch.minimum(r0, r1)).long().clamp_min(1)
    high = torch.ceil(torch.maximum(r0, r1)).long()
    edge, k = expand(low, (high - low).clamp_min(0))
    ring = low[edge] + k
    lat, *_ = rings(ring, order)
    lon = lon0[edge] + (lat - lat0[edge]) / (lat1[edge] - lat0[edge]) * (lon1[edge] - lon0[edge])
    key = owner[edge] * (4 * n) + ring
    order_ = torch.argsort(lon, stable=True)
    order_ = order_[torch.argsort(key[order_], stable=True)]  # by (owner, ring), then longitude
    key, lon = key[order_], lon[order_]
    _, sizes = torch.unique_consecutive(key, return_counts=True)
    position = torch.arange(len(key), device=key.device) - torch.repeat_interleave(
        torch.cumsum(sizes, 0) - sizes, sizes)  # fmt: skip
    entering = position % 2 == 0  # in, out, in, out along each ring
    east = lon[1:][entering[:-1]] if len(lon) else lon
    return spans_to_ranges(key[entering] // (4 * n), key[entering] % (4 * n), lon[entering], east,
                           order)  # fmt: skip


def disk_ranges(lat, lon, radius_km: float, order: int) -> tuple[torch.Tensor, ...]:
    """(owner, start, stop) RING ranges of the cells whose centres are within `radius_km` of
    each point (radians): on each ring the disk crosses, its span in closed form. Every disk is
    given the same number of candidate rings, the most any can cross (rings lie at most 1.5 n
    to a radian of latitude, at the equator), so the spans are one array, no ring missed."""
    n, rho = side(order), radius_km / EARTH_RADIUS_KM
    lat, lon = lat.double(), lon.double()
    top = ring_coordinate(torch.sin((lat + rho).clamp(max=HALF_PI)), order)
    bottom = ring_coordinate(torch.sin((lat - rho).clamp(min=-HALF_PI)), order)
    low, high = torch.ceil(top).long(), torch.floor(bottom).long()
    ring = low[:, None] + torch.arange(int(3 * n * rho) + 2, device=lat.device)
    inside = (ring <= high[:, None]) & (ring >= 1) & (ring <= 4 * n - 1)
    ring = ring.clamp(1, 4 * n - 1)  # a candidate past a pole: a real ring, its span empty below
    ring_lat, *_ = rings(ring, order)
    centre = lat[:, None]
    cosine = (math.cos(rho) - torch.sin(ring_lat) * torch.sin(centre)) / (
        torch.cos(ring_lat) * torch.cos(centre)).clamp_min(1e-12)  # fmt: skip
    half = torch.where(inside & (cosine <= 1), torch.arccos(cosine.clamp(-1, 1)), -1.0)
    disk = torch.arange(len(lat), device=lat.device)[:, None].expand_as(ring)
    return spans_to_ranges(disk.reshape(-1), ring.reshape(-1), (lon[:, None] - half).reshape(-1),
                           (lon[:, None] + half).reshape(-1), order)  # fmt: skip


def expand(begin: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For ranges [begin, begin + length): each element's range (row) and its position in it."""
    row = torch.repeat_interleave(torch.arange(len(begin), device=begin.device), length)
    first = torch.cumsum(length, 0) - length
    return row, torch.arange(len(row), device=begin.device) - first[row]


# --- Labels as runs ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Runs:
    """Labels of sorted cells as runs: cells start to stop - 1 hold `label` (cells in no run hold
    none)."""

    start: torch.Tensor  # (r,) int64
    stop: torch.Tensor  # (r,) int64
    label: torch.Tensor  # (r,) int64

    @classmethod
    def of(cls, cells: torch.Tensor, labels: torch.Tensor, order: int) -> Runs:
        """The runs of sorted, distinct `cells` with their `labels`, each on one ring."""
        ring = ring_of(cells, order)
        new = torch.ones(len(cells), dtype=torch.bool, device=cells.device)
        new[1:] = ((cells[1:] != cells[:-1] + 1) | (labels[1:] != labels[:-1])
                   | (ring[1:] != ring[:-1]))  # fmt: skip
        begin = torch.nonzero(new).squeeze(1)
        end = torch.cat([begin[1:], begin.new_tensor([len(cells)])]) - 1
        return cls(cells[begin], cells[end] + 1, labels[begin])

    def label_of(self, cells: torch.Tensor) -> torch.Tensor:
        """(m,) each cell's label, -1 where no run holds it."""
        run = self._holding(cells)
        return torch.where(run >= 0, self.label[run.clamp_min(0)], -1)

    def _holding(self, cells: torch.Tensor) -> torch.Tensor:
        """(m,) the run holding each cell, -1 where none does."""
        run = (torch.searchsorted(self.start, cells, right=True) - 1).clamp_min(0)
        inside = (cells >= self.start[run]) & (cells < self.stop[run])
        return torch.where(inside, run, -1)

    def overlaps(self, owner, start, stop) -> tuple[torch.Tensor, ...]:
        """(owner, label, cells): how many cells of each run every range [start, stop) holds."""
        first = torch.searchsorted(self.stop, start, right=True)  # the first run ending after
        last = torch.searchsorted(self.start, stop) - 1  # the last run starting before stop
        which, k = expand(first, (last - first + 1).clamp_min(0))
        run = first[which] + k
        held = (torch.minimum(stop[which], self.stop[run])
                - torch.maximum(start[which], self.start[run]))  # fmt: skip
        keep = held > 0
        return owner[which][keep], self.label[run][keep], held[keep]

    def to(self, device) -> Runs:
        """The runs on `device`."""
        return Runs(self.start.to(device), self.stop.to(device), self.label.to(device))

    def pack(self, order: int) -> dict[str, np.ndarray]:
        """The runs as saved (see the module): `gap` and `length` in bytes (255: the next of
        `gap_big` or `length_big`), `same` as bits, and `labels` of the runs not the same."""
        previous = torch.cat([self.start.new_zeros(1), self.stop[:-1]])
        above = above_cell(self.start, order)
        parent = self._holding(above.clamp_min(0))
        same = (above >= 0) & (parent >= 0) & (self.label[parent.clamp_min(0)] == self.label)
        packed = {"same": np.packbits(same.cpu().numpy()),
                  "labels": self.label[~same].int().cpu().numpy()}  # fmt: skip
        for name, values in (("gap", self.start - previous), ("length", self.stop - self.start)):
            values = values.cpu().numpy()
            packed[name] = np.minimum(values, 255).astype(np.uint8)
            packed[f"{name}_big"] = values[values >= 255].astype(np.int32)
        return packed

    @classmethod
    def unpack(cls, packed: dict, order: int, device="cpu") -> Runs:
        """The runs saved by `pack` (labels never negative): each label the same as the run's
        above it is taken from that run, by following the chain of runs above to one stored in
        full."""
        sizes = {}
        for name in ("gap", "length"):
            values = packed[name].astype(np.int64)
            values[values == 255] = packed[f"{name}_big"]
            sizes[name] = torch.as_tensor(values, device=device)
        stop = torch.cumsum(sizes["gap"] + sizes["length"], 0)
        start = stop - sizes["length"]
        same = torch.as_tensor(np.unpackbits(packed["same"])[: len(start)].astype(bool),
                               device=device)  # fmt: skip
        label = torch.full((len(start),), -1, dtype=torch.long, device=device)
        label[~same] = torch.as_tensor(packed["labels"], dtype=torch.long, device=device)
        parent = (torch.searchsorted(start, above_cell(start, order).clamp_min(0), right=True)
                  - 1).clamp_min(0)  # fmt: skip
        for _ in range(4 * side(order)):  # down each chain of the same label, a ring at a time
            open_ = same & (label < 0)  # labels are never negative
            if not open_.any():
                break
            label[open_] = label[parent[open_]]
        return cls(start, stop, label)
