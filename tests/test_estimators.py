"""The estimators: adaptive-scale point queries (`terrifi.scales`) and adaptive integration
(`terrifi.integration`), on synthetic data."""

import numpy as np
import shapely
import torch

from terrifi.integration import AdaptiveIntegration
from terrifi.model import load_file
from terrifi.scales import MEAN, AdaptiveScaleRidge, fold_predictions, group_folds


def test_each_target_chooses_the_scale_that_carries_it():
    rng = np.random.default_rng(0)
    n = 600
    point, wide = rng.normal(size=(n, 8)), rng.normal(size=(n, 8))
    y = np.column_stack([point @ rng.normal(size=8), wide @ rng.normal(size=8)])
    y += rng.normal(0, 0.05, y.shape)
    probe = AdaptiveScaleRidge(sample=None).fit({"point": point, "80km": wide}, y)
    assert probe.chosen_ == ["point", "80km"]
    predicted = probe.predict({"point": point, "80km": wide})
    assert predicted.shape == y.shape
    r2 = 1 - ((predicted - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    assert (r2 > 0.95).all()


def test_classification_predicts_labels_and_can_choose_the_mean():
    rng = np.random.default_rng(1)
    n = 500
    a, b = rng.normal(size=(n, 4)), rng.normal(size=(n, 4))
    labels = np.where((a + b)[:, 0] > 0, "wet", "dry")  # read best from the average
    probe = AdaptiveScaleRidge("classification", sample=None).fit({"point": a, "20km": b}, labels)
    assert probe.chosen_ == [MEAN]
    predicted = probe.predict({"point": a, "20km": b})
    assert set(predicted) <= {"wet", "dry"} and (predicted == labels).mean() > 0.9


def test_fold_predictions_are_ridge_on_standardized_features():
    rng = np.random.default_rng(2)
    x, y = torch.as_tensor(rng.normal(size=(50, 3))), torch.as_tensor(rng.normal(size=(50, 1)))
    fold = torch.arange(10)
    predicted = fold_predictions(x, y, fold, torch.tensor([0.0], dtype=torch.float64))[0]
    xf, yf = x[10:], y[10:]
    design = torch.cat([torch.ones(40, 1, dtype=x.dtype), xf], 1)
    coefficients = torch.linalg.lstsq(design, yf).solution  # no penalty: least squares
    expected = torch.cat([torch.ones(10, 1, dtype=x.dtype), x[:10]], 1) @ coefficients
    assert torch.allclose(predicted, expected, atol=1e-8)


def polygons_and_labels(model, count: int, seed: int):
    """Boxes over the synthetic field, labelled by the mean of one value over one land type's
    part of each box (as income is averaged over the people, not the land)."""
    rng = np.random.default_rng(seed)
    west = rng.uniform(-99.95, -98.75, count)
    south = rng.uniform(35.02, 35.75, count)
    size = rng.uniform(0.1, 0.25, count)
    boxes = [shapely.box(w, s, w + d, s + d) for w, s, d in zip(west, south, size, strict=True)]
    region, territory, area = model.terms(boxes)
    target_type = int(np.bincount(model.land_types()).argmax())
    weight = area.numpy() * (model.land_types()[territory.numpy()] == target_type) + 1e-3 * area.numpy()
    value = model.table[territory, 0].double().numpy()
    labels = (np.bincount(region.numpy(), weight * value, count)
              / np.bincount(region.numpy(), weight, count))  # fmt: skip
    return boxes, labels


def test_adaptive_integration_fits_predicts_and_weighs_land_types(path):
    model = load_file(path)
    train, y_train = polygons_and_labels(model, 160, 0)
    test, y_test = polygons_and_labels(model, 60, 1)
    ai = AdaptiveIntegration(model, folds=4).fit(train, y_train)
    types = int(model.land_types().max()) + 1
    assert ai.weights_.shape == (types,) and (ai.weights_ > 0).all()
    assert len(ai.alpha_) == 1 and ai.alpha_[0] in ai.alphas
    predicted = ai.predict(test)
    assert predicted.shape == (60,) and np.isfinite(predicted).all()
    features = ai.transform(test)
    assert features.shape == (60, 2 * model.width + 81)
    two = AdaptiveIntegration(model, folds=4).fit(train, np.column_stack([y_train, y_train]))
    assert two.predict(test).shape == (60, 2)


def test_many_groups_are_dealt_whole_into_the_inner_folds_and_few_keep_their_own():
    groups = np.repeat(np.arange(500), 3)  # 500 spatial blocks of three rows
    labels = group_folds(groups, 5, seed=0)
    assert set(labels) == set(range(5))
    assert all(len(set(labels[groups == g])) == 1 for g in range(500))  # no block split
    assert np.bincount(labels).min() == np.bincount(labels).max() == 300
    few = np.array(["b", "a", "b", "c"])
    assert np.array_equal(group_folds(few, 5, seed=0), [1, 0, 1, 2])
