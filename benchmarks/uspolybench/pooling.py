"""US-PolyBench plugins for TerriFi (`TerriFiRidge` and `TerriFiAdaptive`).

Run directly through the `us-polybench` CLI:

    us-polybench probe census uspolybench:TerriFiRidge --seed 0 --scale 10 --fold 0
    us-polybench probe census uspolybench:TerriFiAdaptive --seed 0 --scale 10 --fold 0

Classes:
- `TerriFiRidge` (saved under `terrifi`): plain area-weighted region features (mean, standard
  deviation, top-16 PCA quantiles, and log10 area).
- `TerriFiAdaptive` (saved under `terrifi-adaptive`): adaptive integration (`terrifi.integration`),
  which learns one weight per land type on each training split and pools polygons under those
  weights.

Performance note:
Every US-PolyBench polygon is a disjoint union of base ZIP codes or counties ("atoms"). Rather than
rasterizing 200k+ union polygons from scratch, `atom_territory_areas` computes each base atom's
area overlap with every TerriFi territory once and caches it as a sparse matrix. For any batch of
benchmark polygons, `polygon_territory_areas` sums their member atoms in milliseconds via a single
sparse matrix multiplication.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy import sparse
from us_polybench import data
from us_polybench.pooling import Pooling

ATOM_BLOCK = 4096  # base atom outlines rasterized per batch
SUMS_KEPT = 8  # cached per-land-type sum tables (shared across a task's variables)


class TerriFiRidge(Pooling):
    """Plain area-weighted TerriFi region features for US-PolyBench."""

    name = "terrifi"

    def __init__(self, path=None, device: str = "cpu"):
        import terrifi
        from terrifi.hub import MODELS, file_sha256, weights

        if not path:
            self.path = weights()
        elif str(path) in MODELS:
            filename, sha256 = MODELS[str(path)]
            self.path = weights(filename=filename, sha256=sha256)
        else:
            self.path = path
        # results by checkpoint: "terrifi", "terrifi-plus", or a local file's stem (+ "-adaptive")
        checkpoint = str(path) if str(path) in MODELS else Path(path).stem if path else "terrifi"
        self.name = checkpoint + type(self).name.removeprefix("terrifi")
        self.model = terrifi.load(self.path, device=device)
        self.key = file_sha256(self.path)[:16]

    def prepare(self, bank: str, ids: np.ndarray) -> None:
        self.ids = np.asarray(ids)
        self.row = {p: i for i, p in enumerate(self.ids)}
        self.terms = polygon_territory_areas(self.model, self.key, bank, self.ids)
        self.area = data.outline_areas(bank, self.ids)
        self.x = self.model.pooled(self.terms, len(self.ids), self.area)

    def features(self, ids: np.ndarray) -> np.ndarray:
        return self.x[[self.row[p] for p in ids]]


class TerriFiAdaptive(TerriFiRidge):
    """Adaptive integration plugin: learns land-type weights on each training split."""

    name = "terrifi-adaptive"

    learns = True

    def prepare(self, bank: str, ids: np.ndarray) -> None:
        from terrifi.field import code_shares
        from terrifi.integration import CodeTable

        self.ids = np.asarray(ids)
        self.terms = polygon_territory_areas(self.model, self.key, bank, self.ids)
        model = self.model
        self.table = CodeTable.build(
            code_shares(self.terms, len(self.ids)),
            model.memberships(),
            lambda codes: model.values_of(_tensor(codes, model.device)).cpu().numpy(),
            self._content(),
            self.ids,
        )
        # Use log10 outline area as the final feature (matching TerriFiRidge)
        self.log_area = np.log10(data.outline_areas(bank, self.ids)).astype(np.float32)
        self.sums = OrderedDict()

    def fit(self, ids: np.ndarray, labels: np.ndarray) -> Pooling:
        import torch

        from terrifi.integration import fit_measure

        rows = self._rows(ids)
        area = torch.as_tensor(self.log_area[rows])
        return Measured(self, fit_measure(self.table, rows, area, labels, self._sums))

    def features(self, ids: np.ndarray) -> np.ndarray:
        raise RuntimeError("Call `fit()` before requesting features from TerriFiAdaptive.")

    def _rows(self, ids: np.ndarray) -> np.ndarray:
        return np.array([self.table.row_of[p] for p in ids], np.int64)

    def _sums(self, table, rows: np.ndarray):
        """Cache per-land-type sums for a training split across variables in the same task."""
        from terrifi.integration import type_sums

        key = rows.tobytes()
        if key in self.sums:
            self.sums.move_to_end(key)
        else:
            self.sums[key] = type_sums(table, rows)
            if len(self.sums) > SUMS_KEPT:
                self.sums.popitem(last=False)
        return self.sums[key]

    def _content(self) -> np.ndarray:
        if not hasattr(self, "_content_cache"):
            self._content_cache = self.model.content()
        return self._content_cache


class Measured(Pooling):
    """Fitted adaptive-integration pooling holding one learned weight vector per land type."""

    def __init__(self, parent: TerriFiAdaptive, log_weights):
        self.parent, self.log_weights = parent, log_weights
        # Cache the last two polygon sets (typically train and val/test) across a variable's stats
        self.pooled = OrderedDict()

    def features(self, ids: np.ndarray) -> np.ndarray:
        """Compute (or return cached) reweighted region features for `ids`."""
        from terrifi.integration import measure_features

        rows = self.parent._rows(ids)
        key = rows.tobytes()
        if key not in self.pooled:
            area = self.parent.log_area[rows].astype(np.float64)
            features = measure_features(self.parent.table, rows, self.log_weights, area)
            self.pooled[key] = features
            if len(self.pooled) > 2:
                self.pooled.popitem(last=False)
        return self.pooled[key]


def polygon_territory_areas(model, key: str, bank: str, ids: np.ndarray) -> tuple:
    """Compute `(polygon_idx, territory_idx, area_km2)` tensors for benchmark polygons `ids`.

    Sums each polygon's member ZIP/county atom overlaps via one sparse matrix multiplication.
    """
    atom_areas = atom_territory_areas(model, key, data.inventory_of(bank))
    members = data.members(bank, ids)
    lengths = np.array([len(m) for m in members])
    membership = sparse.csr_matrix(
        (np.ones(lengths.sum()), np.concatenate(members), np.r_[0, np.cumsum(lengths)]),
        shape=(len(ids), atom_areas.shape[0]),
    )
    summed = (membership @ atom_areas).tocsr()
    summed.sort_indices()
    region = np.repeat(np.arange(len(ids)), np.diff(summed.indptr))
    device = model.device
    terms = (
        _tensor(region, device),
        _tensor(summed.indices.astype(np.int64), device),
        _tensor(summed.data, device),
    )
    empty = np.flatnonzero(np.diff(summed.indptr) == 0)
    if len(empty):
        terms = fallback_empty_polygons(model, terms, empty, members, data.inventory_of(bank))
    return terms


def atom_territory_areas(model, key: str, inventory: str) -> sparse.csr_matrix:
    """Build (or load cached) sparse `(num_atoms, num_territories)` overlap matrix in km².

    Each entry `(a, t)` is the area of base ZIP/county `a` whose HEALPix cell centers fall inside
    territory `t`. Computed once per `(model, inventory)` and cached on disk.
    """
    path = data.cache_root() / "terrifi" / key / f"{inventory}.npz"
    if path.exists():
        return sparse.load_npz(path)
    outlines = data.shapes(inventory)
    rows, columns, values = [], [], []
    for start in range(0, len(outlines), ATOM_BLOCK):
        region, territory, area = model.terms(outlines[start:start + ATOM_BLOCK], blend=False)
        rows.append(start + region.cpu().numpy())
        columns.append(territory.cpu().numpy())
        values.append(area.cpu().numpy())
    terms = sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(len(outlines), model.territories()),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.partial.npz")
    sparse.save_npz(partial, terms)
    partial.replace(path)
    return terms


def fallback_empty_polygons(
    model, terms: tuple, empty: np.ndarray, members: list, inventory: str
) -> tuple:
    """Safety fallback if any tiny polygon contains zero HEALPix cell centers.

    Assigns each empty polygon one cell's area split across the 4 cells around an interior point
    of its largest constituent atom, preventing empty/NaN region embeddings.
    """
    import shapely

    from terrifi.field import blended_terms

    outlines = data.shapes(inventory)
    land = data.atoms(inventory).land_area_km2.to_numpy()
    largest = [m[np.argmax(land[m])] for m in (members[k] for k in empty)]
    xy = np.radians(shapely.get_coordinates(shapely.point_on_surface(outlines[largest])))
    latlon = (_tensor(xy[:, 1], model.device), _tensor(xy[:, 0], model.device))
    return blended_terms(model.field, terms, _tensor(empty, model.device), latlon)


def _tensor(x, device="cpu"):
    import torch

    return torch.as_tensor(np.asarray(x), device=device)
