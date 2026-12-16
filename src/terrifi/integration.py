"""Adaptive integration: task-specific polygon pooling weighted by land type.

Plain area pooling weights every territory by its share of a polygon's area. Adaptive integration
instead learns a positive weight `w_j = exp(theta_j)` for each of TerriFi's K land types (48 by
default). Each territory's weight is a soft blend over its 32 nearest land-type centers
(`sum_j r_j exp(theta_j)`), and polygons are summarized under those weights (`measure_features`:
weighted mean, standard deviation, top-16 PCA quantiles, and log10 area). Setting all weights to 1
recovers plain area pooling.

How weights are learned:
1. Summarize each territory on a fast 128-component PCA stand-in and aggregate per `(polygon, land
   type)` pair (`TypeSums`).
2. Optimize log-weights `theta` by guarded L-BFGS (`guarded_lbfgs`) to minimize closed-form
   leave-one-out ridge regression error on up to `WEIGHT_SAMPLE` (5,000) training polygons.
3. Pool the full embeddings once under the learned weights (`measure_features`) and fit the final
   ridge probe (`terrifi.ridge`), selecting regularization via inner cross-validation.

Use `AdaptiveIntegration` for standalone polygon tasks. US-PolyBench's `TerriFiAdaptive` plugin
uses the same building blocks (`CodeTable`, `fit_measure`, `measure_features`).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

from terrifi.pooling import COMPONENTS, QUANTILES
from terrifi.ridge import RIDGE_ALPHAS, RidgeBasis, RidgeProbe
from terrifi.scales import group_folds

LOG_WEIGHT_RANGE = 20.0  # log weights within +-20: weights may differ by up to e^40
WEIGHT_PENALTY = 1e-4  # on the centered log weights, so that unused types stay near 1
WEIGHT_SAMPLE = 5000  # fit polygons the weights are learned on
STANDIN_COMPONENTS = 128  # a weak stand-in (16) picks weights that suit it, not the final ridge
LBFGS_EVALUATIONS = 60  # loss evaluations per fit
LEARNING_THREADS = 4  # fixed, so that the learned weights do not depend on a task's CPUs


def segments(indptr: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The CSR entries of `rows`, in order, and the sub-matrix's indptr."""
    lengths = indptr[rows + 1] - indptr[rows]
    sub = np.concatenate([[0], np.cumsum(lengths)])
    return np.repeat(indptr[rows] - sub[:-1], lengths) + np.arange(sub[-1]), sub


@dataclass(frozen=True)
class CodeTable:
    """Every polygon's codes (CSR over the table's distinct codes) and what pooling needs."""

    indptr: np.ndarray
    columns: np.ndarray  # distinct-code column of each entry
    shares: np.ndarray  # each entry's area share
    types: np.ndarray  # (k, m) land types of each distinct code (m = 1: one type each) ...
    memberships: np.ndarray  # (k, m) ... and its share in each (summing to 1)
    moments_of_codes: torch.Tensor  # (k, 2d) the field at each distinct code, and its square
    sorted_columns: np.ndarray  # (c, entries) per component, each polygon's entries by score
    sorted_shares: np.ndarray  # (c, entries) their area shares
    sorted_scores: np.ndarray  # (c, entries) their scores
    content: np.ndarray  # (k, STANDIN_COMPONENTS) component scores of each distinct code
    row_of: dict  # polygon id -> row

    @classmethod
    def build(cls, shares: tuple, memberships: tuple, values, content: np.ndarray,
              ids) -> CodeTable:  # fmt: skip
        """From each region's territories and area shares (CSR: indptr, territories, shares),
        every territory's soft land types and memberships ((t, m) each), `values(territories)`
        ((k, d) the values at sorted territory ids), every territory's stand-in `content` (t, c),
        and the regions' ids."""
        indptr, codes, area = shares
        codes, area = np.asarray(codes, np.int64), np.asarray(area, np.float64)
        types = np.asarray(memberships[0], np.int64)
        weights = np.asarray(memberships[1], np.float64)
        unique, columns = np.unique(codes, return_inverse=True)
        decoded = torch.as_tensor(np.asarray(values(unique), np.float32))
        moments = torch.cat([decoded, decoded**2], 1)
        scores = content[unique].astype(np.float32)
        order = sorted_within_rows(indptr, columns, scores[:, :COMPONENTS])
        return cls(
            np.asarray(indptr), columns, area, types[unique], weights[unique], moments,
            columns[order].astype(np.int32), area[order].astype(np.float32),
            np.stack([scores[columns[o], j] for j, o in enumerate(order)]),
            scores[:, :STANDIN_COMPONENTS], {p: i for i, p in enumerate(ids)},
        )  # fmt: skip


@dataclass(frozen=True)
class TypeSums:
    """Per (polygon, land type) pair a polygon has: the area share, and the area-weighted sums of
    the stand-in's components and their squares. Kept as pairs (a quarter of the dense size with
    soft memberships, a seventh with hard ones); the weight fit uses them dense, where one
    matrix-vector product per evaluation is faster than gathering pairs."""

    polygon: torch.Tensor  # (pairs,) the pair's polygon (row of the sample), in order
    kind: torch.Tensor  # (pairs,) its land type
    values: torch.Tensor  # (pairs, 1 + 2c)
    polygons: int
    types: int

    def dense(self) -> torch.Tensor:
        """(polygons, 1 + 2c, types), zero for the pairs a polygon lacks."""
        out = torch.zeros(self.polygons, self.types, self.values.shape[1])
        out[self.polygon, self.kind] = self.values
        return out.transpose(1, 2).contiguous()


def type_sums(table: CodeTable, rows: np.ndarray) -> TypeSums:
    """The polygons' per-type sums (`TypeSums`), over the codes with a share in each type."""
    take, sub = segments(table.indptr, rows)
    k, m = int(table.types.max()) + 1, table.types.shape[1]
    polygon = np.repeat(np.repeat(np.arange(len(rows)), np.diff(sub)), m)
    columns = table.columns[take]
    values = np.hstack([np.ones((len(table.content), 1)), table.content, table.content**2])
    share = (table.shares[take, None] * table.memberships[columns]).reshape(-1)
    held = share > 0
    keys = (polygon * k + table.types[columns].reshape(-1))[held]
    pairs, pair = np.unique(keys, return_inverse=True)
    grouping = sparse.csr_matrix(
        (share[held], (pair, np.repeat(columns, m)[held])), shape=(len(pairs), len(table.content))
    )
    sums = grouping.astype(np.float32) @ values.astype(np.float32)
    return TypeSums(torch.as_tensor(pairs // k), torch.as_tensor(pairs % k),
                    torch.as_tensor(sums), len(rows), k)  # fmt: skip


def sorted_within_rows(indptr: np.ndarray, columns: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """(c, entries) for each component, every row's entries ordered by that component's score."""
    polygon = np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr))
    order = []
    for j in range(scores.shape[1]):
        rank = np.empty(len(scores), np.int64)
        rank[np.argsort(scores[:, j], kind="stable")] = np.arange(len(scores))
        order.append(np.argsort(polygon * len(scores) + rank[columns], kind="stable"))
    return np.stack(order)


def bounded(raw: torch.Tensor) -> torch.Tensor:
    """Log weights within +-`LOG_WEIGHT_RANGE`."""
    return LOG_WEIGHT_RANGE * torch.tanh(raw / LOG_WEIGHT_RANGE)


def proxy_features(moments: torch.Tensor, log_weights: torch.Tensor, log_area) -> torch.Tensor:
    """(n, 2c + 1) the stand-in: weighted mean and SD of the components, and log area."""
    n, values, _ = moments.shape
    c = (values - 1) // 2
    sums = (moments.reshape(n * values, -1) @ log_weights.exp()).reshape(n, values)
    normalized = sums[:, 1:] / sums[:, :1].clamp_min(1e-30)
    mean, second = normalized[:, :c], normalized[:, c:]
    spread = (second - mean**2).clamp_min(0).add(1e-6).sqrt()
    return torch.cat([mean, spread, log_area[:, None]], 1).double()


def held_out_error(x: torch.Tensor, y: torch.Tensor, penalty) -> torch.Tensor:
    """Leave-one-out mean squared error of ridge on standardized x, in closed form."""
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    y = y - y.mean(0)
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    inverse = torch.linalg.inv(x.T @ x + penalty * len(x) * eye)
    residual = y - x @ (inverse @ (x.T @ y))
    leverage = ((x @ inverse) * x).sum(1, keepdim=True) + 1 / len(x)
    return ((residual / (1 - leverage)) ** 2).mean()


def fit_measure(table: CodeTable, rows: np.ndarray, log_area, targets,
                sums_of: Callable[[CodeTable, np.ndarray], TypeSums] = None) -> torch.Tensor:
    """(K,) log weights minimizing the stand-in ridge's held-out error on a sample of the fit
    polygons, from all zeros (area pooling). Should L-BFGS end on a non-finite loss (one huge
    step near convergence, to an infinite penalty), the lowest loss it evaluated is kept.
    `sums_of` (default `type_sums`) lets a caller reuse the per-type sums of a polygon set: they
    need no labels, so every target fitted on the same polygons shares them."""
    sample = np.random.default_rng(0).permutation(len(targets))[:WEIGHT_SAMPLE]
    moments = (sums_of or type_sums)(table, rows[sample]).dense()
    log_area = log_area[sample]
    y = torch.as_tensor((targets[sample] - targets.mean(0)) / targets.std(0).clip(1e-8))
    raw = torch.zeros(moments.shape[2], requires_grad=True)
    log_penalty = torch.tensor(np.log(1e-3), dtype=torch.float64, requires_grad=True)

    def objective() -> torch.Tensor:
        log_weights = bounded(raw)
        x = proxy_features(moments, log_weights, log_area)
        centered = log_weights - log_weights.mean()
        return held_out_error(x, y, log_penalty.exp()) + WEIGHT_PENALTY * (centered**2).sum()

    threads = torch.get_num_threads()
    torch.set_num_threads(LEARNING_THREADS)  # sums reorder with threads; L-BFGS amplifies it
    try:
        return bounded(guarded_lbfgs(objective, raw, [log_penalty]))
    finally:
        torch.set_num_threads(threads)


def guarded_lbfgs(objective: Callable[[], torch.Tensor], raw: torch.Tensor,
                  others: list[torch.Tensor]) -> torch.Tensor:  # fmt: skip
    """`raw` after minimizing `objective()` over `raw` and `others` by L-BFGS (strong Wolfe line
    search), from their values. Near convergence L-BFGS can take one huge step, to an infinite
    penalty and NaN from there on; then the `raw` of the lowest loss it evaluated is returned
    instead (any other fit is unchanged)."""
    optimizer = torch.optim.LBFGS([raw, *others], max_iter=LBFGS_EVALUATIONS,
                                  line_search_fn="strong_wolfe")  # fmt: skip
    best = [np.inf, raw.detach().clone()]  # the lowest loss evaluated, and its `raw`

    def loss() -> torch.Tensor:
        optimizer.zero_grad()
        total = objective()
        total.backward()
        if float(total.detach()) < best[0]:  # False for NaN
            best[:] = [float(total.detach()), raw.detach().clone()]
        return total

    optimizer.step(loss)
    with torch.no_grad():
        final = objective()
    return (raw if torch.isfinite(final) else best[1]).detach()


@torch.no_grad()
def measure_features(table: CodeTable, rows: np.ndarray, log_weights, log_area) -> np.ndarray:
    """(n, 2d + c x quantiles + 1) the polygons pooled under the measure: mean and SD of the
    field, quantiles of the components, log10 area (the field's own feature layout)."""
    take, sub = segments(table.indptr, rows)
    type_weight = np.exp(log_weights.numpy().astype(np.float64))
    code_weight = (type_weight[table.types] * table.memberships).sum(1)
    mass = table.shares[take] * code_weight[table.columns[take]]
    total = np.add.reduceat(mass, sub[:-1])
    values = torch.as_tensor((mass / np.repeat(total, np.diff(sub))).astype(np.float32))
    shape = (len(rows), len(table.types))
    columns = torch.as_tensor(table.columns[take])
    with warnings.catch_warnings():  # torch's notice that sparse CSR is in beta
        warnings.filterwarnings("ignore", "Sparse CSR tensor support", UserWarning)
        matrix = torch.sparse_csr_tensor(torch.as_tensor(sub), columns, values, shape,
                                         check_invariants=False)
    mean, second = torch.sparse.mm(matrix, table.moments_of_codes).chunk(2, dim=1)
    spread = (second - mean**2).clamp_min(0).sqrt()
    quantiles = weighted_quantiles(table, take, sub, code_weight).numpy()
    return np.hstack([mean.numpy(), spread.numpy(), quantiles, log_area[:, None]])


def weighted_quantiles(table: CodeTable, take, sub, code_weight) -> np.ndarray:
    """(n, c x quantiles) quantiles of each component's scores within each polygon, under the
    measure, all components at once (component-major, as the field's own layout)."""
    take = torch.as_tensor(take)
    columns = torch.as_tensor(table.sorted_columns)[:, take].long()  # entries sorted by score
    mass = torch.as_tensor(table.sorted_shares)[:, take].double()
    mass = mass * torch.as_tensor(code_weight)[columns]
    cumulative = mass.cumsum(1)
    starts, stops = torch.as_tensor(sub[:-1]), torch.as_tensor(sub[1:] - 1)
    zero = torch.zeros(len(mass), 1, dtype=mass.dtype)
    before = torch.cat([zero, cumulative], 1)[:, starts]
    total = cumulative[:, stops] - before
    wanted = torch.stack([before + q * total for q in QUANTILES], 2).reshape(len(mass), -1)
    index = torch.searchsorted(cumulative, wanted).reshape(len(mass), len(starts), -1)
    index = torch.minimum(index, stops[None, :, None]).reshape(len(mass), -1)
    scores = torch.gather(torch.as_tensor(table.sorted_scores)[:, take], 1, index)
    return scores.reshape(len(mass), len(starts), -1).permute(1, 0, 2).reshape(len(starts), -1)


# --- The estimator --------------------------------------------------------------------------------


class AdaptiveIntegration:
    """Task-adaptive polygon estimator: learns one weight per land type, then fits ridge regression.

        ai = AdaptiveIntegration(model).fit(train_polygons, y_train, groups=blocks)
        y_hat = ai.predict(test_polygons)
        ai.weights_   # (48,) learned weight per land type (all 1.0 = plain area pooling)
        ai.alpha_     # selected ridge penalty per target column

    Multiple target columns in `y` (`(n, t)`) share one set of land-type weights (as a variable's
    mean, std, and quantiles do in US-PolyBench), while each column selects its own ridge penalty
    via cross-validation (`groups`: spatial blocks, dealt whole into `folds` folds; or `folds`
    random splits). Land-type weights are re-fit inside each cross-validation fold so validation
    labels are never leaked.
    """

    def __init__(self, model, alphas=RIDGE_ALPHAS, folds: int = 5, seed: int = 0):
        self.model, self.alphas, self.folds, self.seed = model, tuple(alphas), folds, seed

    def fit(self, polygons, y, area_km2=None, groups=None) -> AdaptiveIntegration:
        """Learn the measure and the ridge from polygons and their labels `y`."""
        y = np.asarray(y, np.float64)
        self._squeeze = y.ndim == 1
        y = y.reshape(len(y), -1)
        table, log_area = self._prepared(polygons, area_km2)
        rows = np.arange(len(y))
        errors = np.zeros((len(self.alphas), y.shape[1]))
        for fit, held in self._inner(len(y), groups):
            weights = fit_measure(table, rows[fit], _tensor(log_area[fit]), y[fit])
            x = self._features(table, rows, weights, log_area)
            predicted = RidgeProbe(RidgeBasis(x[fit]), x[fit], y[fit]).predict(self.alphas, x[held])
            for a, alpha in enumerate(self.alphas):
                errors[a] += ((predicted[alpha] - y[held]) ** 2).sum(0)
        self.alpha_ = [self.alphas[int(i)] for i in errors.argmin(0)]  # ties: the smallest
        self.log_weights_ = fit_measure(table, rows, _tensor(log_area), y)
        x = self._features(table, rows, self.log_weights_, log_area)
        self._probe = RidgeProbe(RidgeBasis(x), x, y)
        return self

    @property
    def weights_(self) -> np.ndarray:
        """(K,) each land type's learned weight."""
        return np.exp(self.log_weights_.numpy().astype(np.float64))

    def transform(self, polygons, area_km2=None) -> np.ndarray:
        """The polygons' features pooled under the learned measure."""
        table, log_area = self._prepared(polygons, area_km2)
        return self._features(table, np.arange(len(log_area)), self.log_weights_, log_area)

    def predict(self, polygons, area_km2=None) -> np.ndarray:
        """(n,) or (n, t) predictions, each column at its chosen penalty."""
        x = self.transform(polygons, area_km2)
        predicted = self._probe.predict(sorted(set(self.alpha_)), x)
        out = np.column_stack([predicted[alpha][:, k] for k, alpha in enumerate(self.alpha_)])
        return out[:, 0] if self._squeeze else out

    def _prepared(self, polygons, area_km2) -> tuple[CodeTable, np.ndarray]:
        """The polygons' code table and log10 area (by default the area of their cells)."""
        from terrifi.field import code_shares
        from terrifi.model import as_geometries

        outlines = as_geometries(polygons)
        region, territory, area = terms = self.model.terms(outlines)
        if area_km2 is None:
            area_km2 = np.bincount(region.cpu().numpy(), area.cpu().double().numpy(),
                                   len(outlines))  # fmt: skip
        table = CodeTable.build(
            code_shares(terms, len(outlines)), self.model.memberships(),
            lambda codes: self.model.values_of(torch.as_tensor(codes, device=self.model.device))
            .cpu().numpy(),
            self._content(), range(len(outlines)),
        )  # fmt: skip
        return table, np.log10(np.asarray(area_km2, np.float64))

    def _features(self, table: CodeTable, rows, log_weights, log_area) -> np.ndarray:
        """`measure_features` of the polygons `rows`."""
        return measure_features(table, rows, log_weights, log_area)

    def _content(self) -> np.ndarray:
        if not hasattr(self, "_content_cache"):
            self._content_cache = self.model.content()
        return self._content_cache

    def _inner(self, count: int, groups):
        """(fit, held) row masks of the inner folds: by `groups`, or random."""
        if groups is not None:
            labels = group_folds(groups, self.folds, self.seed)
        else:
            labels = np.random.default_rng(self.seed).permutation(count) % self.folds
        for fold in np.unique(labels):
            yield labels != fold, labels == fold


def _tensor(log_area: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(log_area, dtype=torch.float32)
