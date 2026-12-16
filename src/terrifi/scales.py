"""Adaptive-scale point probing: select the best spatial scale per target via cross-validation.

Fine point tasks (such as land cover) benefit from local territory detail, while broad tasks (such
as climate or biomes) benefit from wider context. `AdaptiveScaleRidge` evaluates candidate scales
from `TerriFi.multiscale` (`"point"`, `"20km"`, `"80km"`, `"320km"`, plus their `"mean"`) using
inner cross-validation on the training data, picks the best scale and ridge penalty for each
target, and fits a standardized ridge probe.

    probe = AdaptiveScaleRidge().fit(model.multiscale(lat, lon), y, groups=blocks)
    y_hat = probe.predict(model.multiscale(lat_test, lon_test))
    probe.chosen_  # selected scale per target

Pass spatial block IDs as `groups` when test points lie in held-out regions so neighboring points
(which share large disks) do not bias scale selection toward overly wide disks. Blocks are dealt
into `folds` inner folds (each block whole); with at most `folds` blocks, each is its own fold.
"""

from __future__ import annotations

import numpy as np
import torch

MIND_ALPHAS = tuple(float(10.0**e) for e in np.arange(-4.0, 6.5, 0.5))  # MIND's ridge penalties
STD_THRESHOLD = 1e-4  # channels this constant on a training set are dropped (MIND's)
MEAN = "mean"  # the candidate averaging every scale


class AdaptiveScaleRidge:
    """Ridge probe that selects the best spatial scale (or mean of all scales) per target."""

    def __init__(self, task: str = "regression", alphas=MIND_ALPHAS, folds: int = 5,
                 seed: int = 0, sample: int | None = 5000):  # fmt: skip
        if task not in ("regression", "classification"):
            raise ValueError(f"task: regression or classification, not {task!r}")
        self.task, self.alphas, self.folds = task, alphas, folds
        self.seed, self.sample = seed, sample

    def fit(self, scales: dict, y, groups=None) -> AdaptiveScaleRidge:
        """`scales` {name: (n, d)}; `y` (n,) or (n, t) values, or (n,) class labels."""
        candidates = with_mean(scales)
        targets, self._squeeze = self._targets(y)
        rng = np.random.default_rng(self.seed)
        count = len(next(iter(candidates.values())))
        rows = np.sort(rng.choice(count, min(self.sample or count, count), replace=False))
        held = folds_of(rows, groups, self.folds, self.seed)
        self.chosen_ = []
        self._fits = []
        for y_t, classes in targets:
            best = None
            for name, x in candidates.items():
                score = inner_score(_tensor(x[rows]), y_t[rows], None if classes is None
                                    else classes[rows], held, self.alphas)  # fmt: skip
                if best is None or score.max() > best[1]:
                    best = (name, float(score.max()))
            x = _tensor(candidates[best[0]])
            every = folds_of(np.arange(count), groups, self.folds, self.seed)
            alpha = self.alphas[int(inner_score(x, y_t, classes, every, self.alphas).argmax())]
            self.chosen_.append(best[0])
            self._fits.append(ridge(x, y_t, alpha))
        return self

    def predict(self, scales: dict) -> np.ndarray:
        """Predictions in the shape of the training `y` (class labels for classification)."""
        candidates = with_mean(scales)
        out = []
        for name, fitted in zip(self.chosen_, self._fits, strict=True):
            predicted = fitted(_tensor(candidates[name]))
            out.append(predicted.argmax(1) if self.task == "classification" else predicted[:, 0])
        if self.task == "classification":
            return self._classes[torch.stack(out, 1)[:, 0].numpy()]
        stacked = torch.stack(out, 1).numpy()
        return stacked[:, 0] if self._squeeze else stacked

    def _targets(self, y) -> tuple[list, bool]:
        """[(values (n, k), class indices or None)] per target, and whether `y` was 1-d."""
        y = np.asarray(y)
        if self.task == "classification":
            self._classes, index = np.unique(y, return_inverse=True)
            onehot = torch.nn.functional.one_hot(torch.as_tensor(index)).double()
            return [(onehot, torch.as_tensor(index))], True
        squeeze = y.ndim == 1
        y = y.reshape(len(y), -1).astype(np.float64)
        return [(torch.as_tensor(y[:, [k]]), None) for k in range(y.shape[1])], squeeze


def with_mean(scales: dict) -> dict:
    """The candidates: each scale, and the plain average of all."""
    scales = {name: np.asarray(x, np.float64) for name, x in scales.items()}
    return scales | {MEAN: sum(scales.values()) / len(scales)}


def folds_of(rows: np.ndarray, groups, folds: int, seed: int) -> list[torch.Tensor]:
    """Inner folds as positions within `rows`: by `groups`, or random."""
    if groups is not None:
        labels = group_folds(groups, folds, seed)[rows]
    else:
        labels = np.random.default_rng(seed).permutation(len(rows)) % folds
    return [torch.as_tensor(np.flatnonzero(labels == g)) for g in np.unique(labels)]


def group_folds(groups, folds: int, seed: int) -> np.ndarray:
    """Each row's inner fold from its group (n,): a fold per group when there are at most `folds`
    groups, else the groups dealt at random into `folds` folds (a group never split)."""
    names, labels = np.unique(np.asarray(groups), return_inverse=True)
    if len(names) <= folds:
        return labels
    return (np.random.default_rng(seed).permutation(len(names)) % folds)[labels]


def inner_score(x: torch.Tensor, y: torch.Tensor, classes, held: list, alphas) -> torch.Tensor:
    """(alphas,) the ridge's score on the inner folds for each penalty: R^2 pooled over the held
    rows, or the accuracy of the one-hot ridge's top class."""
    alphas = torch.as_tensor(alphas, dtype=x.dtype)
    squared = torch.zeros(len(alphas), dtype=x.dtype)
    correct = torch.zeros(len(alphas), dtype=x.dtype)
    for fold in held:
        predicted = fold_predictions(x, y, fold, alphas)  # (alphas, held, k)
        if classes is None:
            squared += ((predicted - y[fold]) ** 2).sum((1, 2))
        else:
            correct += (predicted.argmax(2) == classes[fold]).double().sum(1)
    if classes is not None:
        return correct / sum(len(f) for f in held)
    rows = torch.cat(held)
    return 1 - squared / ((y[rows] - y[rows].mean(0)) ** 2).sum()


def fold_predictions(x: torch.Tensor, y: torch.Tensor, fold: torch.Tensor, alphas) -> torch.Tensor:
    """(alphas, held, k) the ridge's predictions on the fold's rows for every penalty, fitted on
    the other rows: standardized on them, intercept unpenalized, one SVD for every penalty."""
    fitting = torch.ones(len(x), dtype=torch.bool)
    fitting[fold] = False
    mean, std = x[fitting].mean(0), x[fitting].std(0)
    keep = std > STD_THRESHOLD
    xf = (x[fitting][:, keep] - mean[keep]) / std[keep]
    xh = (x[fold][:, keep] - mean[keep]) / std[keep]
    yf = y[fitting]
    my = yf.mean(0)
    u, s, vt = torch.linalg.svd(xf, full_matrices=False)
    shrink = s[None, :] / (s[None, :] ** 2 + alphas[:, None])
    return torch.einsum("hk,ak,kc->ahc", xh @ vt.T, shrink, u.T @ (yf - my)) + my


def ridge(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """A ridge fitted on all of `x` (standardized, intercept unpenalized), as a function of new
    features."""
    mean, std = x.mean(0), x.std(0)
    keep = std > STD_THRESHOLD
    xs = (x[:, keep] - mean[keep]) / std[keep]
    my = y.mean(0)
    u, s, vt = torch.linalg.svd(xs, full_matrices=False)
    weights = vt.T @ ((s / (s**2 + alpha))[:, None] * (u.T @ (y - my)))
    return lambda new: ((new[:, keep] - mean[keep]) / std[keep]) @ weights + my


def _tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, np.float64))
