"""A territory field on HEALPix cells: codes for territories of cells, and the decoder they share.

Every cell of the sphere (RING order `order`, `terrifi.healpix`) belongs to one territory, and
each territory holds one code. A point's value blends the decoded codes of the territories of the
4 cells around it by its bilinear weights (`healpix.interpolation`); at a cell's centre that is
the cell's own. A region's value is exact: its cells (those whose centres are inside it,
`healpix.polygon_ranges`, `disk_ranges`) grouped by territory, each territory decoded once and
counted by its cells' area there (`healpix.Runs.overlaps`).

On disk a field is its codes, its decoder, and its cells' territories as packed runs
(`healpix.Runs.pack`): `state` and `from_state` give it as a flat dict of arrays.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import shapely
import torch
from torch import nn

from terrifi import healpix
from terrifi.decoder import Decoder
from terrifi.pooling import QUANTILES, Components

BATCH = 1 << 16  # codes decoded at once
HISTOGRAM_BINS = 64  # a region's pooled quantiles: bins per pooling component
PACKED = "runs."  # the packed runs' entries in a field's state


class CellField(nn.Module):
    """Codes for territories of HEALPix cells and the decoder they share."""

    def __init__(self, order: int, labels, codes, decoder: Decoder):
        super().__init__()
        self.order = order
        self.register_buffer("labels", torch.as_tensor(labels, dtype=torch.long))  # every cell's
        self.codes = nn.Parameter(torch.as_tensor(codes, dtype=torch.float32))
        self.decoder = decoder
        self.decoded = None  # every code decoded (`decode_codes`), for queries
        self.reader = None  # reads territories' values instead of the decoder (a layered model)
        self._runs = None

    def territories(self) -> int:
        """How many codes the field stores."""
        return len(self.codes)

    def runs(self) -> healpix.Runs:
        """The cells' labels as runs (`healpix.Runs`), made once."""
        if self._runs is None:
            every = torch.arange(len(self.labels), device=self.labels.device)
            self._runs = healpix.Runs.of(every, self.labels, self.order)
        return self._runs

    @torch.no_grad()
    def decode_codes(self) -> None:
        """Decode every code once and keep the table (territories, d) for queries; with an
        identity decoder (`with_values`), the codes themselves."""
        if self.decoder.is_identity():
            self.decoded = self.codes.detach()
            return
        self.decoded = torch.cat([self.decoder(part) for part in self.codes.split(BATCH)])

    def with_values(self, values: torch.Tensor) -> CellField:
        """A field on this one's cells and territories whose territories hold `values` (t, d) as
        codes under an identity decoder: several layers side by side, read as any field."""
        width = values.shape[1]
        identity = Decoder(torch.eye(width), torch.zeros(width), 0)
        field = CellField(self.order, self.labels, values.detach(), identity)
        field._runs = self._runs
        return field.to(self.labels.device).eval().requires_grad_(False)

    def values_of(self, territory: torch.Tensor) -> torch.Tensor:
        """(m, d) the decoded codes of `territory` (the table's rows, once decoded; a `reader`'s
        values when it has one)."""
        if self.reader is not None and self.decoded is None:
            return self.reader(territory)
        if self.decoded is not None:
            return self.decoded[territory]
        return self.decoder(self.codes[territory])

    def blend_terms(self, lat: torch.Tensor, lon: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """(m, 4) the territories of the cells around each point (radians) and (m, 4) their
        weights (`healpix.interpolation`)."""
        cells, weights = healpix.interpolation(lat, lon, self.order)
        return self.labels[cells], weights

    def evaluate_latlon(self, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
        """(m, d) the field at points given by latitude and longitude (radians): each decoded
        code of the cells around it, then blended (`blend_terms`)."""
        territory, weights = self.blend_terms(lat, lon)
        values = self.values_of(territory.reshape(-1)).reshape(*territory.shape, -1)
        return (weights[..., None].to(values.dtype) * values).sum(1)

    def evaluate_at(self, unit) -> torch.Tensor:
        """(m, d) the field at (m, 3) unit-vector points (NumPy, or a tensor on any device)."""
        unit = torch.as_tensor(unit, dtype=torch.float64, device=self.labels.device)
        lat = torch.arcsin(unit[:, 2].clamp(-1, 1))
        return self.evaluate_latlon(lat, torch.atan2(unit[:, 1], unit[:, 0]))

    def stored_bytes(self) -> int:
        """Codes and decoder in float32, and the labels as packed runs (`healpix.Runs.pack`)."""
        packed = self.runs().pack(self.order)
        parameters = sum(p.numel() for p in self.parameters())
        return 4 * parameters + sum(a.nbytes for a in packed.values())


# --- Saving and loading -----------------------------------------------------------------------


def state(field: CellField) -> dict[str, np.ndarray]:
    """The field as stored: its codes and decoder, and its labels as packed runs."""
    out = {name: value.detach().cpu().numpy() for name, value in field.state_dict().items()
           if name != "labels"}  # fmt: skip
    packed = field.runs().pack(field.order)
    return out | {PACKED + name: value for name, value in packed.items()}


def from_state(arrays: dict, order: int, device: str = "cpu") -> CellField:
    """The field of a `state` (arrays or tensors), frozen."""
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    packed = {key.removeprefix(PACKED): value for key, value in arrays.items()
              if key.startswith(PACKED)}  # fmt: skip
    runs = healpix.Runs.unpack(packed, order)
    which, _ = healpix.expand(runs.start, runs.stop - runs.start)
    if len(which) != 12 * healpix.side(order) ** 2:  # a field's runs cover the sphere
        raise ValueError(f"labels for {len(which):,} cells, not every cell of the sphere")
    tensors = {key: torch.as_tensor(value) for key, value in arrays.items()
               if not key.startswith(PACKED)}  # fmt: skip
    basis = tensors["decoder.basis"]
    weight = tensors.get("decoder.correction.0.weight")
    decoder = Decoder(torch.zeros_like(basis), torch.zeros(basis.shape[1]),
                      0 if weight is None else weight.shape[0])  # fmt: skip
    field = CellField(order, runs.label[which], tensors["codes"], decoder)
    field.load_state_dict(tensors | {"labels": field.labels})
    return field.to(device).eval().requires_grad_(False)


# --- Regions ------------------------------------------------------------------------------------


def polygon_terms(field: CellField, outlines_lonlat,
                  blend: bool = True) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """(polygon, territory, area km^2): each polygon's area on each territory, its cells whose
    centres are inside it (`healpix.polygon_ranges`) by their territory (`healpix.Runs`); a
    polygon holding no cell's centre takes a cell's area by the blend at a point inside it (with
    `blend`; else it has no terms, as pieces of a larger region summed afterwards should)."""
    edges = healpix.edge_table(outlines_lonlat, field.labels.device)
    owner, start, stop = healpix.polygon_ranges(edges, field.order)
    region, territory, area = area_terms(field, owner, start, stop)
    if not blend:
        return region, territory, area
    held = torch.zeros(len(outlines_lonlat), dtype=torch.bool, device=region.device)
    held[region] = True
    missed = torch.nonzero(~held).squeeze(1)
    if len(missed):
        inside = shapely.point_on_surface(np.asarray(outlines_lonlat, dtype=object)[missed.cpu()])
        xy = np.radians(shapely.get_coordinates(inside))
        lat, lon = (torch.as_tensor(xy[:, k], device=region.device) for k in (1, 0))
        region, territory, area = blended_terms(field, (region, territory, area), missed,
                                                (lat, lon))  # fmt: skip
    return region, territory, area


def blended_terms(field: CellField, terms: tuple, missed, latlon) -> tuple[torch.Tensor, ...]:
    """`terms` with the regions `missed` (holding no cell centre) given a cell's area by the blend
    at a point inside each (`latlon`, radians)."""
    region, territory, area = terms
    near, weights = field.blend_terms(*latlon)
    cell = healpix.cell_area_km2(field.order)
    region = torch.cat([region, missed.repeat_interleave(4)])
    territory = torch.cat([territory, near.reshape(-1)])
    area = torch.cat([area, (weights.reshape(-1) * cell).double()])
    return summed_terms(field, region, territory, area)


def disk_terms(field: CellField, lat, lon, radius_km: float) -> tuple[torch.Tensor, ...]:
    """(disk, territory, area km^2) of the disks of `radius_km` around points (radians)."""
    owner, start, stop = healpix.disk_ranges(lat, lon, radius_km, field.order)
    return area_terms(field, owner, start, stop)


def area_terms(field: CellField, owner, start, stop) -> tuple[torch.Tensor, ...]:
    """Cell ranges as (owner, territory, area km^2), summed per owner and territory."""
    owner, territory, count = field.runs().overlaps(owner, start, stop)
    return summed_terms(field, owner, territory,
                        count.double() * healpix.cell_area_km2(field.order))  # fmt: skip


def summed_terms(field: CellField, owner, territory, area) -> tuple[torch.Tensor, ...]:
    """(owner, territory, area) terms summed per owner and territory, sorted, without empty
    ones."""
    key, inverse = torch.unique(owner * field.territories() + territory, return_inverse=True)
    total = torch.zeros(len(key), dtype=torch.float64, device=key.device)
    total.index_add_(0, inverse, area.double())
    kept = total > 0
    key, total = key[kept], total[kept]
    return key // field.territories(), key % field.territories(), total


@torch.no_grad()
def region_means(field: CellField, terms: tuple, count: int) -> torch.Tensor:
    """(count, d) each region's area-weighted mean value from its (region, territory, area)
    terms (sorted by region), each territory decoded once."""
    region, territory, area = terms
    codes, own = torch.unique(territory, return_inverse=True)
    decoded = field.values_of(codes).double()
    matrix = sparse_rows(region, own, area, count, len(codes))
    total = torch.zeros(count, dtype=torch.float64, device=area.device).index_add_(0, region, area)
    return (matrix @ decoded) / total[:, None]


@torch.no_grad()
def disk_means(field: CellField, lat, lon, radius_km: float, block: int = 1 << 14) -> np.ndarray:
    """(n, d) the field's mean over the disk of `radius_km` around each point (degrees): each
    block's (disk, territory) areas (one term each, sorted: `disk_terms`) as a sparse matrix,
    times the decoded table's rows of the territories they touch, in parts of at most 2^31
    values (on a CPU the sparse product indexes the dense side with 32-bit integers and crashes
    past that; the same sums, term for term: `_rows_times`)."""
    if field.decoded is None:
        field.decode_codes()
    table = field.decoded
    out = []
    lat, lon = (torch.as_tensor(np.radians(np.asarray(x, np.float64)), device=field.labels.device)
                for x in (lat, lon))  # fmt: skip
    for low in range(0, len(lat), block):
        disk, territory, area = disk_terms(field, lat[low:low + block], lon[low:low + block],
                                           radius_km)  # fmt: skip
        size = min(block, len(lat) - low)
        total = torch.zeros(size, dtype=torch.float64, device=area.device).index_add_(0, disk, area)
        weight = (area / total[disk]).to(table.dtype)
        out.append(_rows_times(disk, territory, weight, size, table).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, table.shape[1]), np.float32)


SPARSE_DENSE_LIMIT = 2**31 - 1  # values a CPU sparse product's dense side may hold (int32)


def _rows_times(row, column, value, rows: int, table: torch.Tensor) -> torch.Tensor:
    """(rows, d) the sparse rows (entries sorted by row) times the table's rows they touch; the
    rows halved until those touched rows hold at most `SPARSE_DENSE_LIMIT` values (each row's
    sum unchanged)."""
    used, own = torch.unique(column, return_inverse=True)  # keeps each row's order
    if len(used) * table.shape[1] <= SPARSE_DENSE_LIMIT or rows == 1:
        return sparse_rows(row, own, value, rows, len(used)) @ table[used]
    half = rows // 2
    cut = int(torch.searchsorted(row, half))
    return torch.cat([_rows_times(row[:cut], column[:cut], value[:cut], half, table),
                      _rows_times(row[cut:] - half, column[cut:], value[cut:], rows - half,
                                  table)])  # fmt: skip


def sparse_rows(row, column, value, rows: int, columns: int) -> torch.Tensor:
    """A sparse CSR matrix from entries sorted by row (then column)."""
    crow = torch.zeros(rows + 1, dtype=torch.long, device=row.device)
    crow[1:] = torch.cumsum(torch.bincount(row, minlength=rows), 0)
    with warnings.catch_warnings():  # "sparse CSR support is in beta": products are all we use
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(crow, column, value, size=(rows, columns))


# --- Pooled region features ---------------------------------------------------------------------


@dataclass(frozen=True)
class Pooling:
    """What a field's pooled region features need besides the field: the pooling components
    (mean and directions, as `terrifi.pooling.Components`) and their scores' histogram bin edges
    (components, bins + 1)."""

    mean: torch.Tensor
    directions: torch.Tensor
    edges: torch.Tensor


LAND = (((-60.0, 78.0), (-180.0, 180.0)),)  # ((south, north), (west, east)): every land cell


@torch.no_grad()
def fit_pooling(field: CellField, boxes=LAND, margin_degrees: float = 0.0) -> Pooling:
    """The pooling of a field's regions, its components and bins fitted on the values of its
    cells within `margin_degrees` of the `boxes` (((south, north), (west, east)), ...; by
    default every cell between 60 S and 78 N): each territory there decoded once and counted once
    per cell."""
    m = margin_degrees
    wide = [shapely.box(west - m, south - m, east + m, north + m)
            for (south, north), (west, east) in boxes]  # fmt: skip
    _, start, stop = healpix.polygon_ranges(healpix.edge_table(wide, field.labels.device),
                                            field.order)  # fmt: skip
    which, k = healpix.expand(start, stop - start)
    near = torch.unique(start[which] + k)  # boxes may overlap
    territories, cells = torch.unique(field.labels[near], return_counts=True)
    values = torch.cat([field.values_of(part).float().cpu()
                        for part in territories.split(BATCH)]).numpy()  # fmt: skip
    components = Components.fit(values, weights=cells.cpu().numpy())
    scores = components.project(values.astype(np.float64))
    edges = np.linspace(scores.min(0), scores.max(0), HISTOGRAM_BINS + 1, axis=1)
    return pooling_of(components.mean, components.directions, edges, field.labels.device)


def pooling_of(mean, directions, edges, device) -> Pooling:
    """A `Pooling` from its arrays, as float64 tensors on `device`."""
    return Pooling(*(torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)
                     for x in (mean, directions, edges)))  # fmt: skip


@torch.no_grad()
def pooled(field: CellField, pool: Pooling, terms: tuple, area_km2) -> np.ndarray:
    """(b, 2d + components x quantiles + 1) the regions' pooled features from their (region,
    territory, area) terms, each territory decoded once: the area-weighted mean and SD of the
    values, the quantiles of their pooling components (`terrifi.pooling.QUANTILES`, from area
    histograms over the components' bins, linear within a bin), and log10 area."""
    region, territory, area = terms
    count = len(area_km2)
    codes, own = torch.unique(territory, return_inverse=True)
    decoded = field.values_of(codes).double()
    matrix = sparse_rows(region, own, area, count, len(codes))  # terms are sorted by region
    total = torch.zeros(count, dtype=torch.float64, device=area.device).index_add_(0, region, area)
    mean = (matrix @ decoded) / total[:, None]
    spread = ((matrix @ decoded**2) / total[:, None] - mean**2).clamp_min(0).sqrt()
    scores = (decoded - pool.mean.double()) @ pool.directions.double().T
    histogram = _histogram(region, _bins(scores[own], pool.edges), area, count)
    quantiles = _quantiles(histogram, pool.edges).reshape(count, -1)
    log_area = torch.log10(torch.as_tensor(area_km2, dtype=torch.float64, device=mean.device))
    return torch.cat([mean, spread, quantiles, log_area[:, None]], 1).float().cpu().numpy()


def _bins(scores: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """(k, components) the bin of each score, clipped into range."""
    width = (edges[:, -1] - edges[:, 0]) / HISTOGRAM_BINS
    index = ((scores - edges[:, 0]) / torch.where(width > 0, width, 1.0)).floor().long()
    return index.clamp(0, HISTOGRAM_BINS - 1)


def _histogram(region, bins, area, count: int) -> torch.Tensor:
    """(count, components, bins) each region's area in each component's score bins."""
    components = bins.shape[1]
    slot = region[:, None] * components + torch.arange(components, device=area.device)
    slot = slot * HISTOGRAM_BINS + bins
    histogram = torch.zeros(count * components * HISTOGRAM_BINS, dtype=torch.float64,
                            device=area.device)  # fmt: skip
    histogram.index_add_(0, slot.reshape(-1), area[:, None].expand(-1, components).reshape(-1))
    return histogram.reshape(count, components, HISTOGRAM_BINS)


def _quantiles(histogram: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """(b, components, quantiles) quantiles of area-weighted histograms, linear within a bin
    (NumPy's `interp` rule)."""
    cumulative = histogram.cumsum(2)
    below = torch.cat(
        [torch.zeros_like(cumulative[:, :, :1]), cumulative / cumulative[:, :, -1:]], 2
    )
    levels = torch.as_tensor(QUANTILES, dtype=below.dtype, device=below.device)
    levels = levels.expand(*below.shape[:2], -1).contiguous()
    bins = below.shape[2] - 1
    j = (torch.searchsorted(below, levels, right=True) - 1).clamp(0, bins - 1)
    low, high = below.gather(2, j), below.gather(2, j + 1)
    edge = edges.expand(below.shape[0], -1, -1)
    start, stop = edge.gather(2, j), edge.gather(2, j + 1)
    return (stop - start) / (high - low) * (levels - low) + start


def code_shares(terms: tuple, count: int) -> tuple[np.ndarray, ...]:
    """Each region's territories and its area's share on each (summing to 1), as CSR arrays
    (indptr, territories, shares), from its (region, territory, area) terms (sorted by region):
    adaptive integration's input (`terrifi.integration`)."""
    region, territory, area = terms
    total = torch.zeros(count, dtype=torch.float64, device=area.device).index_add_(0, region, area)
    indptr = torch.zeros(count + 1, dtype=torch.long, device=area.device)
    indptr[1:] = torch.cumsum(torch.bincount(region, minlength=count), 0)
    share = area / total[region]
    return indptr.cpu().numpy(), territory.cpu().numpy(), share.cpu().numpy()
