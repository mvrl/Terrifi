"""Each target's scale: the point, a disk, or the plain average of all, chosen as the penalty is.

Per outer fold and target, the candidates are each scale alone and the plain average of all of
them (`MEAN`, after the scales, in their order). Each is scored by a ridge on the inner folds of a
subsample of the training pool (`probe.SELECTION_SAMPLE` points; test folds never inform it): the
other spatial blocks, or random folds when the outer folds are not spatial. The score is the
task's own (R^2 pooled over the held rows, or the accuracy of the one-hot ridge's top class) at its
best of MIND's penalties; the first candidate wins a tie. The probe then runs on the chosen
candidate as on any features.

Each candidate's inner folds are decomposed once (standardized on the fitting rows as the probe
does, one SVD) and every target is scored from that decomposition, so a benchmark's many targets
cost about as much as one. The choice is held out by blocks, as every other choice of the
protocol: a point's neighbours share its larger disks, so leaving out single points favours large
disks that do not carry to distant blocks.
"""

from __future__ import annotations

from collections import defaultdict

import torch

MEAN = "mean"  # the candidate averaging every scale
STD_THRESHOLD = 1e-4  # channels this constant on a training set are dropped (MIND's default)


def candidates(feats: dict) -> dict:
    """The scales, then their plain average (`MEAN`)."""
    return dict(feats) | {MEAN: sum(feats.values()) / len(feats)}


def chosen_features(feats: dict, targets: dict, held: list, alphas):
    """(features, keys, the candidate's name) for each group of targets choosing one candidate
    on the inner folds `held` (`best_candidates`)."""
    every = candidates(feats)
    groups = defaultdict(list)
    for key, name in best_candidates(every, targets, held, alphas).items():
        groups[name].append(key)
    for name, keys in groups.items():
        yield every[name], keys, name


def best_candidates(candidates: dict, targets: dict, held: list, alphas) -> dict:
    """{key: name}: each target's best candidate on the inner folds `held` (row positions;
    together, the subsample), the first in `candidates`' order on a tie."""
    sample = torch.sort(torch.cat(held)).values
    folds = [torch.searchsorted(sample, block.contiguous()) for block in held]
    y, columns = stacked_targets(targets, sample)
    best = {}
    for name, values in candidates.items():
        for key, score in inner_scores(values[sample].double(), y, columns, folds, alphas).items():
            if key not in best or score > best[key][1]:
                best[key] = (name, score)
    return {key: name for key, (name, _) in best.items()}


def stacked_targets(targets: dict, rows: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """(rows, columns) every target's values at `rows` side by side (a regression target one
    column, a classification target its one-hot columns), and {key: (its columns, its classes at
    `rows` or None)}."""
    parts, columns, start = [], {}, 0
    for key, (values, classes) in targets.items():
        part = values[rows].double()
        parts.append(part)
        columns[key] = (slice(start, start + part.shape[1]),
                        None if classes is None else classes[rows])  # fmt: skip
        start += part.shape[1]
    return torch.cat(parts, 1), columns


def inner_scores(x: torch.Tensor, y: torch.Tensor, columns: dict, folds: list, alphas) -> dict:
    """{key: score} each target's best score over the penalties `alphas` on the inner folds:
    R^2 pooled over the held rows, or the accuracy of its one-hot columns' top class."""
    alphas = torch.as_tensor(alphas, dtype=x.dtype, device=x.device)
    squared = torch.zeros((len(alphas), y.shape[1]), dtype=x.dtype, device=x.device)
    correct = {key: 0 for key, (_, classes) in columns.items() if classes is not None}
    for fold in folds:
        predicted = fold_predictions(x, y, fold, alphas)  # (alphas, held, columns)
        squared += ((predicted - y[fold]) ** 2).sum(1)
        for key in correct:
            cols, classes = columns[key]
            correct[key] = correct[key] + (predicted[:, :, cols].argmax(2) == classes[fold]).sum(1)
    spread = ((y - y.mean(0)) ** 2).sum(0)
    out = {}
    for key, (cols, classes) in columns.items():
        if classes is None:
            out[key] = float((1 - squared[:, cols].sum(1) / spread[cols].sum()).max())
        else:
            out[key] = float(correct[key].max()) / len(y)
    return out


def fold_predictions(x: torch.Tensor, y: torch.Tensor, fold: torch.Tensor, alphas) -> torch.Tensor:
    """(alphas, held, columns) the ridge's predictions on the fold's rows for every penalty,
    fitted on the other rows: standardized on them (near-constant channels dropped), intercept
    unpenalized, one SVD for every penalty and target."""
    fitting = torch.ones(len(x), dtype=torch.bool, device=x.device)
    fitting[fold] = False
    mean, std = x[fitting].mean(0), x[fitting].std(0)
    keep = std > STD_THRESHOLD
    xf = (x[fitting][:, keep] - mean[keep]) / std[keep]
    xh = (x[fold][:, keep] - mean[keep]) / std[keep]
    yf = y[fitting]
    my = yf.mean(0)
    u, s, vt = torch.linalg.svd(xf, full_matrices=False)
    shrink = s[None, :] / (s[None, :] ** 2 + alphas[:, None])  # (alphas, components)
    return torch.einsum("hk,ak,kc->ahc", xh @ vt.T, shrink, u.T @ (yf - my)) + my
