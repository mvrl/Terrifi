"""MIND's nested ridge probe on each target's chosen scale, sharing decompositions across targets.

MIND's probe (`mind.eval.probe.torch_probe_score` with `fast_alpha_path=True`) scores each target
on its own: for every outer fold it picks the ridge penalty by inner folds, one
eigendecomposition of the training Gram matrix per inner fold, then refits on the outer training
pool. Those decompositions depend only on the features and the folds, not on the targets, so this
module runs the same procedure for many targets at once (the tasks of one benchmark, or of
benchmarks at the same points): targets with the same valid rows share every decomposition, and
targets whose penalties agree share the final solve. The Gram matrices come from moments (count,
sums, x'x, x'y) of the fold groups, which add up to every training set, so each row is read once
per outer fold rather than once per inner fold, and every penalty is scored in one product.
Standardization is applied to the moments in float64 (MIND standardizes the rows in float32), so
each target's score is MIND's to about 1e-8 (`tests/test_coordbench.py` checks this).

The steps, as in MIND: rows with a missing label or feature are dropped; outer folds are the fold
assignment's groups (random folds otherwise); penalties are chosen on the other outer groups as
inner folds (random inner folds with fewer than three groups); features are standardized on each
training split with near-constant channels zeroed; the intercept is unpenalized; ties pick the
first penalty; regression is scored by R^2, classification by the accuracy of the one-hot ridge's
top class.

One step is added before the probe, the scale choice (`choice`): for each outer fold, each
target's features are chosen among the scales on a subsample of the training pool
(`SELECTION_SAMPLE` points) by its inner folds (its rows in each other spatial block,
`selection_folds`). Test folds never inform it. With one scale there is nothing to choose and the
score is the plain probe's.

This is the code that scored the paper's rows, with only what TerriFi's row needs kept.
"""

from __future__ import annotations

import functools
import operator
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .choice import chosen_features

SELECTION_SAMPLE = 5000  # training points per outer fold on which the scale is chosen
STD_THRESHOLD = 1e-4  # channels this constant on a training set are zeroed (MIND's default)


@dataclass(frozen=True)
class Folds:
    """How a benchmark's points are split: the outer fold of each point (None: random folds),
    the fold seed, the number of folds, and MIND's protocol (`mind.Protocol`)."""

    assign: np.ndarray | None
    seed: int
    count: int
    protocol: object


def scale_choice_scores(scales: dict, labels: dict, task_type: str, folds: Folds,
                        device: str = "cpu") -> tuple[dict, dict]:  # fmt: skip
    """({key: mean score over outer folds}, {key: each outer fold's chosen scale}) for
    {scale: (n, d) features} and {key: (n,) labels} at the same n points."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    feature_valid = np.logical_and.reduce(
        [np.isfinite(values).all(axis=1) for values in scales.values()]
    )
    groups = defaultdict(list)
    for key, values in labels.items():
        groups[_valid(values, task_type).tobytes()].append(key)
    scores, chosen = {}, {}
    for keys in groups.values():
        valid = _valid(labels[keys[0]], task_type) & feature_valid
        targets = {key: _targets(labels[key][valid], task_type, dev) for key in keys}
        feats = {name: _centered(values[valid], dev) for name, values in scales.items()}
        group_scores, group_chosen = _chosen_group(feats, targets, task_type, valid, folds)
        scores |= group_scores
        chosen |= group_chosen
    return scores, chosen


def _chosen_group(feats: dict, targets: dict, task_type: str, valid, folds: Folds) -> tuple:
    """Per outer fold: each target's scale chosen on a training subsample (`SELECTION_SAMPLE`
    points), then the probe on it; targets choosing the same scale share its decompositions."""
    protocol, dev = folds.protocol, next(iter(feats.values())).device
    outer, everything = _outer_folds(folds, valid, dev)
    spatial = folds.assign is not None and len(outer) >= 3
    per_fold, chosen = defaultdict(list), defaultdict(list)
    rng = np.random.default_rng(folds.seed)
    for f, test in enumerate(outer):
        others = [outer[j] for j in range(len(outer)) if j != f]
        pool = torch.sort(torch.cat(others)).values
        picked = rng.choice(pool.cpu().numpy(), min(SELECTION_SAMPLE, len(pool)), replace=False)
        sample = torch.as_tensor(np.sort(picked), device=dev)
        held = selection_folds(others if spatial else None, sample, everything, folds)
        inner = others if spatial else protocol.random_folds(pool, folds.count, folds.seed, dev)
        for x, keys, choice in chosen_features(feats, targets, held, protocol.alphas):
            subset = _stacked({key: targets[key] for key in keys})
            groups, parts = _parts(x, subset, inner)
            alphas = _best_alphas(protocol.alphas, x, subset, task_type, groups, parts)
            for key, score in _refit_scores(x, subset, task_type, _total(parts), test,
                                            alphas).items():  # fmt: skip
                per_fold[key].append(score)
                chosen[key].append(choice)
    return {key: float(np.mean(values)) for key, values in per_fold.items()}, dict(chosen)


def selection_folds(blocks, sample: torch.Tensor, everything, folds: Folds) -> list:
    """The subsample's inner folds (row positions): its rows in each spatial block of `blocks`,
    or random folds when there are none or fewer than two hold rows."""
    in_sample = torch.zeros(len(everything), dtype=torch.bool, device=sample.device)
    in_sample[sample] = True
    held = [block[in_sample[block]] for block in blocks or []]
    held = [block for block in held if block.numel()]
    if len(held) >= 2:
        return held
    return folds.protocol.random_folds(sample, folds.count, folds.seed, sample.device)


def _outer_folds(folds: Folds, valid: np.ndarray, dev) -> tuple:
    """The nonempty outer folds (row positions among the valid rows), and all those rows."""
    everything = torch.arange(len(valid.nonzero()[0]), device=dev)
    if folds.assign is not None:
        assigned = torch.as_tensor(np.asarray(folds.assign)[valid], device=dev)
        outer = [everything[assigned == f] for f in torch.unique(assigned)]
    else:
        outer = folds.protocol.random_folds(everything, folds.count, folds.seed, dev)
    return [f for f in outer if f.numel() > 0], everything


def _centered(features: np.ndarray, dev) -> torch.Tensor:
    """Features in float64 about their mean (a shift the standardization removes; it keeps
    the moments' sums small)."""
    x = torch.as_tensor(features, device=dev).double()
    return x - x.mean(0)


def _valid(values: np.ndarray, task_type: str) -> np.ndarray:
    """The rows with a label (finite values; classes that are a string or a finite number)."""
    if task_type == "regression":
        return np.isfinite(values)
    return np.array([v is not None and (isinstance(v, str) or np.isfinite(v)) for v in values])


def _targets(values: np.ndarray, task_type: str, dev) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(targets, class indices): (n, 1) values in float32 (as MIND's), or (n, classes) one-hot
    and (n,) classes."""
    if task_type == "regression":
        y = torch.as_tensor(values.astype(np.float64), dtype=torch.float32, device=dev)
        return y[:, None], None
    _, inverse = np.unique(values, return_inverse=True)
    classes = torch.as_tensor(inverse, device=dev)
    return torch.nn.functional.one_hot(classes).float(), classes


@dataclass(frozen=True)
class _Stacked:
    """Every target's columns side by side (one-hot for classes), and where each one's are."""

    values: torch.Tensor  # (n, columns), float64
    columns: dict  # {key: slice of `values`' columns}
    classes: dict  # {key: (n,) class indices, or None for regression}


def _stacked(targets: dict) -> _Stacked:
    columns, start = {}, 0
    for key, (y, _) in targets.items():
        columns[key] = slice(start, start + y.shape[1])
        start += y.shape[1]
    values = torch.cat([y for y, _ in targets.values()], dim=1).double()
    return _Stacked(values, columns, {key: classes for key, (_, classes) in targets.items()})


@dataclass(frozen=True)
class _Moments:
    """A group of rows' count, feature sum, x'x, x'y, and target sum. Groups add up, so every
    training set that is a union of groups gets its standardized Gram matrix without another
    pass over its rows."""

    count: int
    x_sum: torch.Tensor  # (d,)
    xx: torch.Tensor  # (d, d)
    xy: torch.Tensor  # (d, columns)
    y_sum: torch.Tensor  # (columns,)

    @classmethod
    def of(cls, x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor) -> _Moments:
        x, y = x[rows], y[rows]
        return cls(len(rows), x.sum(0), x.T @ x, x.T @ y, y.sum(0))

    def __add__(self, other: _Moments) -> _Moments:
        return _Moments(self.count + other.count, self.x_sum + other.x_sum, self.xx + other.xx,
                        self.xy + other.xy, self.y_sum + other.y_sum)  # fmt: skip


def _parts(x: torch.Tensor, stacked: _Stacked, groups: list) -> tuple[list, list]:
    """The nonempty groups, and their moments."""
    groups = [rows for rows in groups if rows.numel() > 0]
    return groups, [_Moments.of(x, stacked.values, rows) for rows in groups]


def _total(parts: list) -> _Moments:
    return functools.reduce(operator.add, parts)


def _system(moments: _Moments) -> tuple:
    """(mean, scale, Gram, x'(y - y mean), y mean) of a training set, standardized as MIND
    does: centered, divided by the (unbiased) standard deviation, near-constant channels zeroed
    (scale 0)."""
    mean = moments.x_sum / moments.count
    centered = moments.xx - moments.count * torch.outer(mean, mean)
    std = (centered.diagonal().clamp_min(0) / (moments.count - 1)).sqrt()
    scale = torch.where(std > STD_THRESHOLD, 1 / std, torch.zeros_like(std))
    y_mean = moments.y_sum / moments.count
    xy = moments.xy - torch.outer(moments.x_sum, y_mean)
    return mean, scale, centered * torch.outer(scale, scale), scale[:, None] * xy, y_mean


def _best_alphas(penalties: tuple, x, stacked: _Stacked, task_type: str, inner: list,
                 parts: list) -> dict:  # fmt: skip
    """Each target's penalty: the best mean inner-fold score, first on ties; every penalty is
    scored at once."""
    alphas = torch.tensor(penalties, dtype=torch.float64, device=x.device)
    per_fold = defaultdict(list)
    for k, held in enumerate(inner):
        mean, scale, gram, xy, y_mean = _system(_total(parts[:k] + parts[k + 1 :]))
        evals, evecs = torch.linalg.eigh(gram)  # shared by every target and penalty
        coef = (evecs.T @ xy)[None] / (evals[None, :, None] + alphas[:, None, None])
        weights = scale[:, None] * (evecs @ coef)  # (penalties, d, columns), on raw features
        pred = (x[held] - mean) @ weights + y_mean
        for key, scores in _fold_scores(pred, stacked, held, task_type).items():
            per_fold[key].append(scores)
    means = {key: np.mean(np.stack(scores), axis=0) for key, scores in per_fold.items()}
    return {key: penalties[int(np.argmax(values))] for key, values in means.items()}


def _refit_scores(x, stacked: _Stacked, task_type: str, moments: _Moments, test,
                  alphas: dict) -> dict:  # fmt: skip
    """Each target fitted on the pool (`moments`) at its penalty and scored on the test fold."""
    mean, scale, gram, xy, y_mean = _system(moments)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    rows = x[test] - mean
    pred = torch.empty((len(test), xy.shape[1]), dtype=torch.float64, device=x.device)
    for alpha in set(alphas.values()):
        columns = torch.cat([torch.arange(c.start, c.stop) for key, c in stacked.columns.items()
                             if alphas[key] == alpha]).to(x.device)  # fmt: skip
        weights = torch.linalg.solve(gram + alpha * eye, xy[:, columns])  # all its targets
        pred[:, columns] = rows @ (scale[:, None] * weights) + y_mean[columns]
    scores = _fold_scores(pred[None], stacked, test, task_type)
    return {key: float(v[0]) for key, v in scores.items()}


def _fold_scores(pred: torch.Tensor, stacked: _Stacked, rows, task_type: str) -> dict:
    """{key: (penalties,) scores} for predictions (penalties, m, columns) at `rows`: R^2, or
    the accuracy of the top class."""
    y = stacked.values[rows]
    if task_type == "regression":
        ss_res = ((y - pred) ** 2).sum(1)
        ss_tot = ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)
        r2 = (1.0 - ss_res / ss_tot).cpu().numpy()
        return {key: r2[:, c.start] for key, c in stacked.columns.items()}
    return {
        key: (pred[:, :, c].argmax(-1) == stacked.classes[key][rows]).double().mean(1).cpu().numpy()
        for key, c in stacked.columns.items()
    }
