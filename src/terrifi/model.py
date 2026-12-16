"""TerriFi model interface: load a checkpoint and query points, disks, or arbitrary polygons.

    import terrifi
    model = terrifi.load()                      # downloads weights once on first use (145 MB)
    x = model.points(lat, lon)                  # (n, 1580): satellite, ground, climate
    x = model.disks(lat, lon, radius_km=80)     # exact area mean over 80 km disks
    x = model.regions(polygons)                 # exact area mean over polygons
    f = model.region_features(polygons)         # mean, std, quantiles, and log area

Queries return float32 NumPy arrays. Point coordinates are `(lat, lon)` in degrees; polygons are
Shapely geometries or GeoJSON dicts in `(lon, lat)` (polygons crossing the antimeridian should be
split at ±180° per RFC 7946).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
import torch

from terrifi import field as fields
from terrifi import healpix
from terrifi import layers as layer_parts
from terrifi.field import CellField, Pooling
from terrifi.landtypes import soft_memberships
from terrifi.pooling import Components

FORMAT = "terrifi/1"
CONTENT_SAMPLE = 200_000  # territories the content's components are fitted on
SATELLITE = "satellite"
POLYGON_BLOCK = 50_000  # outlines read at once
POOL_BLOCK = 1024  # regions pooled at once
POINT_BLOCK = 1 << 20  # points looked up at once


@dataclass(frozen=True)
class Layout:
    """Which layers a model's values hold, in order, and their widths."""

    names: tuple[str, ...]
    widths: tuple[int, ...]

    def columns(self, name: str) -> slice:
        """The columns of the layer `name` in the values."""
        at = self.names.index(name)
        start = sum(self.widths[:at])
        return slice(start, start + self.widths[at])


class TerriFi:
    """The model: `satellite` (a `CellField`), `layers` ({name: `LayerParts`}), the land types,
    and the values of the chosen layers side by side, decoded once per territory (`cache`) or
    as each query needs them."""

    def __init__(self, satellite: CellField, layers: dict, extras: dict, names, cache: bool = True):  # noqa: PLR0913
        self.satellite, self.layers, self.extras = satellite, layers, extras
        self.info = {}  # what the file says about itself (`load_file`)
        widths = [satellite.decoder.basis.shape[1]] + [parts.width for parts in layers.values()]
        every = Layout((SATELLITE, *layers), tuple(widths))
        names = tuple(names or every.names)
        unknown = set(names) - set(every.names)
        if unknown:
            raise ValueError(f"unknown layers {sorted(unknown)}; this model has {every.names}")
        self.layout = Layout(names, tuple(widths[every.names.index(n)] for n in names))
        # the field queries run on: the satellite field's cells and territories, read through
        # `values_of` (the chosen layers side by side)
        self.field = CellField(satellite.order, satellite.labels, satellite.codes.detach(),
                               satellite.decoder).eval().requires_grad_(False)
        self.field._runs = satellite._runs
        self.field.reader = self.values_of
        self.table = None
        self.table = self.decode_all() if cache else None
        self.field.decoded = self.table
        self._pooling, self._memberships = None, None

    # --- values per territory ---

    @torch.no_grad()
    def values_of(self, territory: torch.Tensor) -> torch.Tensor:
        """(k, d) the chosen layers' values at the territories `territory`."""
        if self.table is not None:
            return self.table[territory]
        codes = self.satellite.codes[territory]
        return torch.cat([self._layer_values(name, codes, territory)
                          for name in self.layout.names], 1)  # fmt: skip

    def _layer_values(self, name: str, codes, territory) -> torch.Tensor:
        if name == SATELLITE:
            return self.satellite.decoder(codes)
        return self.layers[name].values(codes, territory)

    @torch.no_grad()
    def decode_all(self) -> torch.Tensor:
        """(t, d) every territory's values for the chosen layers."""
        everything = torch.arange(self.satellite.territories(), device=self.device)
        return torch.cat([self.values_of(part) for part in everything.split(fields.BATCH)])

    @property
    def device(self) -> torch.device:
        """Where the model's tensors are."""
        return self.satellite.codes.device

    @property
    def width(self) -> int:
        """How many values a point or region gets."""
        return sum(self.layout.widths)

    def territories(self) -> int:
        """How many territories the model has."""
        return self.satellite.territories()

    # --- points and disks ---

    @torch.no_grad()
    def points(self, lat, lon) -> np.ndarray:
        """Return `(n, d)` embeddings at `(lat, lon)` coordinates in degrees."""
        lat, lon = _radians(lat, lon, self.device)
        out = [self.field.evaluate_latlon(lat[s:s + POINT_BLOCK], lon[s:s + POINT_BLOCK])
               for s in range(0, len(lat), POINT_BLOCK)]  # fmt: skip
        if not out:
            return np.zeros((0, self.width), np.float32)
        return torch.cat(out).float().cpu().numpy()

    @torch.no_grad()
    def disks(self, lat, lon, radius_km: float) -> np.ndarray:
        """Return `(n, d)` exact area means over disks of `radius_km` around `(lat, lon)`."""
        lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
        if self.table is not None:
            means = fields.disk_means(self.field, lat, lon, radius_km)
            return means.astype(np.float32)
        out = []
        for s in range(0, len(lat), 1 << 14):
            la, lo = _radians(lat[s:s + (1 << 14)], lon[s:s + (1 << 14)], self.device)
            terms = fields.disk_terms(self.field, la, lo, radius_km)
            out.append(fields.region_means(self.field, terms, len(la)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.width), np.float32)

    def multiscale(self, lat, lon, radii_km=(20, 80, 320)) -> dict[str, np.ndarray]:
        """Return `{scale_name: (n, d)}` embeddings at each point and over disks of `radii_km`.

        Keys are `"point"` plus `"{r}km"` for each radius (input to `AdaptiveScaleRidge`).
        """
        out = {"point": self.points(lat, lon)}
        return out | {f"{r:g}km": self.disks(lat, lon, r) for r in radii_km}

    def territory_of(self, lat, lon) -> np.ndarray:
        """(n,) the territory of the cell holding each point (degrees)."""
        lat, lon = _radians(lat, lon, self.device)
        return self.satellite.labels[healpix.cell_of(lat, lon, self.satellite.order)].cpu().numpy()

    # --- polygons ---

    @torch.no_grad()
    def terms(self, polygons, blend: bool = True) -> tuple[torch.Tensor, ...]:
        """(polygon, territory, area km^2), sorted by polygon: each polygon's area on each
        territory, its cells counted by centre; a polygon holding no cell centre takes a cell's
        area by the blend at a point inside it, or (`blend=False`, for pieces of larger regions
        summed afterwards) none."""
        outlines = as_geometries(polygons)
        parts = []
        for s in range(0, len(outlines), POLYGON_BLOCK):
            block = outlines[s:s + POLYGON_BLOCK]
            region, territory, area = fields.polygon_terms(self.field, block, blend)
            parts.append((region + s, territory, area))
        if not parts:
            empty = torch.zeros(0, dtype=torch.long, device=self.device)
            return empty, empty, empty.double()
        return tuple(torch.cat(column) for column in zip(*parts, strict=True))

    def regions(self, polygons) -> np.ndarray:
        """Return `(n, d)` exact area-weighted mean embeddings over each polygon."""
        outlines = as_geometries(polygons)
        terms = self.terms(outlines)
        means = fields.region_means(self.field, terms, len(outlines))
        return means.float().cpu().numpy()

    def region_features(self, polygons, area_km2=None) -> np.ndarray:
        """Return `(n, 2d + 81)` summary features for probing each polygon.

        Features concatenate the area-weighted mean and standard deviation (`2d`), the 10th, 25th,
        50th, 75th, and 90th percentiles of the top 16 principal components (`80`), and `log10`
        area (`1`, computed from the polygon's cells unless `area_km2` is provided).
        """
        outlines = as_geometries(polygons)
        return self.pooled(self.terms(outlines), len(outlines), area_km2)

    def pooled(self, terms: tuple, count: int, area_km2=None) -> np.ndarray:
        """`region_features` from (region, territory, area) terms of `count` regions."""
        region, territory, area = terms
        if area_km2 is None:
            area_km2 = torch.zeros(count, dtype=torch.float64, device=area.device).index_add_(
                0, region, area).cpu().numpy()  # fmt: skip
        out, bounds = [], torch.searchsorted(region, torch.arange(0, count + POOL_BLOCK,
                                                                  POOL_BLOCK, device=region.device))
        for k, s in enumerate(range(0, count, POOL_BLOCK)):
            take = slice(int(bounds[k]), int(bounds[k + 1]))
            block = (region[take] - s, territory[take], area[take])
            out.append(fields.pooled(self.field, self.pooling(), block,
                                     np.asarray(area_km2)[s:s + POOL_BLOCK]))  # fmt: skip
        if not out:
            return np.zeros((0, 2 * self.width + 81), np.float32)
        return np.concatenate(out)

    def shares(self, polygons) -> tuple[np.ndarray, ...]:
        """Each polygon's territories and its area's share on each, as CSR arrays (indptr,
        territories, shares): adaptive integration's input."""
        outlines = as_geometries(polygons)
        return fields.code_shares(self.terms(outlines), len(outlines))

    def pooling(self) -> Pooling:
        """The pooling components and bins of `region_features`: stored for the full model, fitted
        on every land cell's values for another choice of layers."""
        if self._pooling is None:
            stored = self.extras.get("pooling")
            if stored is not None and self.layout.names == self.extras["names"]:
                self._pooling = fields.pooling_of(*stored, self.device)
            else:
                self._pooling = fields.fit_pooling(self.field)
        return self._pooling

    # --- land types ---

    def land_types(self) -> np.ndarray:
        """(t,) each territory's land type."""
        return self._landtype("types")

    def _landtype(self, key: str) -> np.ndarray:
        if key not in self.extras:
            name = self.info.get("name", "this model")
            raise ValueError(f"{name} has no land types (they come with TerriFi's file; "
                             "adaptive integration needs them)")  # fmt: skip
        return self.extras[key]

    def memberships(self) -> tuple[np.ndarray, np.ndarray]:
        """Each territory's 32 nearest land types (t, 32) and its shares in them (t, 32)."""
        if self._memberships is None:
            centres = torch.as_tensor(self._landtype("centres"), device=self.device)
            types, shares = soft_memberships(self.satellite.codes.detach().float(), centres)
            self._memberships = (types.cpu().numpy(), shares.cpu().numpy())
        return self._memberships

    @torch.no_grad()
    def content(self, count: int = 128) -> np.ndarray:
        """(t, count) each territory's scores on the top principal components of the values,
        adaptive integration's stand-in (`content_components`)."""
        components = self.content_components(count)
        everything = torch.arange(self.territories(), device=self.device)
        return np.concatenate([components.project(self.values_of(part).double().cpu().numpy())
                               for part in everything.split(fields.BATCH)]).astype(np.float32)

    @torch.no_grad()
    def content_components(self, count: int = 128) -> Components:
        """The content's top `count` components: stored for the full model (128 of them), else
        fitted on 200,000 territories drawn by their chips (a generator seeded 0 on the model's
        device)."""
        stored = self.extras.get("content")
        if stored is not None and self.layout.names == self.extras["names"]:
            mean, directions = stored
            if count <= len(directions):  # the leading components of the same fit
                return Components(mean, directions[:count])
        weights = torch.as_tensor(self._landtype("masses"), device=self.device).float()
        generator = torch.Generator(device=self.device).manual_seed(0)
        sample = torch.multinomial(weights, CONTENT_SAMPLE, True, generator=generator)
        return Components.fit(self.values_of(sample).double().cpu().numpy(), count=count)


# --- Loading and saving ---------------------------------------------------------------------------


def save(path: Path, satellite: CellField, layers: dict, extras: dict, info: dict) -> None:
    """Write a model as one safetensors file: the satellite field, each layer's parts, the land
    types, and the stored pooling and content components (`extras`), with `info` as metadata."""
    from safetensors.numpy import save_file

    arrays = {f"satellite.{k}": v for k, v in fields.state(satellite).items()}
    for name, parts in layers.items():
        arrays |= {f"layer.{name}.{k}": v for k, v in parts.items()}
    arrays |= {f"extras.{k}": np.ascontiguousarray(v) for k, v in extras.items()}
    metadata = {"format": FORMAT, "order": str(satellite.order), "layers": json.dumps(list(layers)),
                "info": json.dumps(info)}  # fmt: skip
    save_file({k: np.ascontiguousarray(v) for k, v in arrays.items()}, str(path), metadata)


def load_file(path, layers=None, device: str = "cpu", cache: bool = True) -> TerriFi:
    """A model from its file (`save`), with only `layers` (names, in order; all by default)."""
    from safetensors import safe_open

    with safe_open(str(path), "numpy") as file:
        metadata = file.metadata()
        if metadata.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        arrays = {key: file.get_tensor(key) for key in file.keys()}  # noqa: SIM118
    order = int(metadata["order"])
    satellite = fields.from_state(_prefixed(arrays, "satellite."), order, device)
    names = json.loads(metadata["layers"])
    unknown = set(layers or ()) - {SATELLITE, *names}
    if unknown:
        raise ValueError(f"{path}: unknown layers {sorted(unknown)}; it has {[SATELLITE, *names]}")
    wanted = names if layers is None else [n for n in layers if n != SATELLITE]
    parts = {name: layer_parts.from_state(_prefixed(arrays, f"layer.{name}."),
                                          satellite.territories(), device)
             for name in names if name in wanted}  # fmt: skip
    extras = _extras(_prefixed(arrays, "extras."), (SATELLITE, *names))
    model = TerriFi(satellite, parts, extras, layers, cache)
    model.info = json.loads(metadata["info"])
    return model


def _extras(arrays: dict, names: tuple) -> dict:
    """The land types (TerriFi's file has them) and stored components, as the model reads them."""
    out = {"names": names}
    out |= {key: arrays[key] for key in ("types", "centres", "masses") if key in arrays}
    if "pooling_mean" in arrays:
        out["pooling"] = (arrays["pooling_mean"], arrays["pooling_directions"],
                          arrays["pooling_edges"])  # fmt: skip
    if "content_mean" in arrays:
        out["content"] = (arrays["content_mean"], arrays["content_directions"])
    return out


def _prefixed(arrays: dict, prefix: str) -> dict:
    return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}


def _radians(lat, lon, device) -> tuple[torch.Tensor, torch.Tensor]:
    lat, lon = (np.radians(np.atleast_1d(np.asarray(x, np.float64))) for x in (lat, lon))
    if lat.shape != lon.shape:
        raise ValueError(f"latitudes {lat.shape} and longitudes {lon.shape} differ in shape")
    return torch.as_tensor(lat, device=device), torch.as_tensor(lon, device=device)


def as_geometries(polygons) -> np.ndarray:
    """Polygons as an array of shapely geometries: shapely geometries, GeoJSON geometries or
    features (dicts), a GeoJSON FeatureCollection, or a GeoSeries."""
    if isinstance(polygons, dict):
        polygons = polygons["features"] if polygons.get("type") == "FeatureCollection" else [
            polygons]  # fmt: skip
    if hasattr(polygons, "geometry") and hasattr(polygons, "crs"):  # a GeoDataFrame
        polygons = polygons.geometry
    if hasattr(polygons, "values") and not isinstance(polygons, np.ndarray):
        polygons = polygons.values
    if isinstance(polygons, shapely.Geometry):
        polygons = [polygons]
    out = [shapely.geometry.shape(p.get("geometry", p)) if isinstance(p, dict) else p
           for p in polygons]  # fmt: skip
    return np.asarray(out, dtype=object)
