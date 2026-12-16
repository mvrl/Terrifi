"""The CoordBench runner (benchmarks/coordbench): its probe is MIND's nested ridge, its scale
choice finds the scale that carries a target and is held out by blocks, its rows are MIND's sweep
rows, its features are the model's multiscale values cached in float32, and the tables are checked
against their hashes. Synthetic data only; the comparisons with MIND's own code run when
`$MIND_ROOT` names its checkout."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pd = pytest.importorskip("pandas")

from benchmarks.coordbench import cli, features, mind  # noqa: E402
from benchmarks.coordbench.choice import (  # noqa: E402
    MEAN,
    best_candidates,
    inner_scores,
    stacked_targets,
)
from benchmarks.coordbench.evaluate import (  # noqa: E402
    median_nn_train_km,
    same_points,
    score_group,
)
from benchmarks.coordbench.probe import Folds, scale_choice_scores  # noqa: E402
from benchmarks.coordbench.summary import markdown  # noqa: E402

ALPHAS = tuple(float(10.0**e) for e in np.arange(-4.0, 6.5, 0.5))  # MIND's penalties


def random_folds(pool, folds, seed, dev):
    """MIND's `_random_folds`: a seeded permutation of the rows, dealt into folds."""
    g = torch.Generator().manual_seed(seed)
    perm = pool[torch.randperm(pool.shape[0], generator=g).to(dev)]
    return [perm[i::folds] for i in range(folds)]


def spatial_folds(lat, lon, folds=5, cell_deg=10.0, seed=0):
    """MIND's `spatial_fold_ids`: whole latitude-longitude cells dealt into folds."""
    cell = np.floor(np.asarray(lat) / cell_deg).astype(np.int64) * 100003 + np.floor(
        np.asarray(lon) / cell_deg
    ).astype(np.int64)
    uniq = np.unique(cell)
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {int(c): int(order[i] % folds) for i, c in enumerate(uniq)}
    return np.array([fold_of[int(c)] for c in cell], dtype=np.int64)


PROTOCOL = mind.Protocol(ALPHAS, random_folds, spatial_folds, ladder=(0.0, 5.0, 20.0, 40.0),
                         reported=(0.0, 20.0), family_of=lambda name: "env")  # fmt: skip


def _data(seed=0, n=600, d=12):
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(-60, 70, n), rng.uniform(-180, 180, n)
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[:, -1] = 1.0  # a constant channel, zeroed by the standardization
    signal = x[:, 0] + 0.5 * np.sin(np.radians(lat))
    labels = {"a": signal + rng.normal(scale=0.5, size=n),
              "c": -2 * signal + rng.normal(scale=2.0, size=n)}  # fmt: skip
    classes = {"k": np.digitize(signal, [-0.5, 0.5]).astype(np.float64),
               "m": (lat > 0).astype(np.float64)}  # fmt: skip
    return lat, lon, x, labels, classes


def _ridge(x, y, rows, alpha):
    """MIND's ridge, written out: standardized on `rows` (near-constant channels dropped),
    intercept unpenalized; a function predicting at other rows."""
    m, s = x[rows].mean(0), x[rows].std(0, ddof=1)
    keep = s > 1e-4
    z = (x[rows][:, keep] - m[keep]) / s[keep]
    w = np.linalg.solve(z.T @ z + alpha * np.eye(keep.sum()), z.T @ (y[rows] - y[rows].mean(0)))
    return lambda at: (x[at][:, keep] - m[keep]) / s[keep] @ w + y[rows].mean(0)


def _score(pred, y, task_type):
    if task_type == "regression":
        return 1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
    return float((pred.argmax(1) == y.argmax(1)).mean())


def _nested(x, y, outer, task_type, seed):
    """The nested probe, one target and one fold at a time: the penalty chosen on the other
    outer folds (spatial, three or more) or random folds of the pool, then refit on the pool."""
    x, scores = x.astype(np.float64), []
    for f, test in enumerate(outer):
        others = [outer[j] for j in range(len(outer)) if j != f]
        pool = np.sort(np.concatenate(others))
        inner = others if seed is None else [i.numpy() for i in
                                             random_folds(torch.as_tensor(pool), 5, seed, "cpu")]  # fmt: skip
        mean = [np.mean([_score(_ridge(x, y, np.setdiff1d(pool, held), a)(held), y[held],
                                task_type) for held in inner]) for a in ALPHAS]  # fmt: skip
        alpha = ALPHAS[int(np.argmax(mean))]
        scores.append(_score(_ridge(x, y, pool, alpha)(test), y[test], task_type))
    return float(np.mean(scores))


@pytest.mark.parametrize("cell", [0.0, 20.0])
def test_with_one_scale_the_probe_is_minds_nested_ridge(cell):
    lat, lon, x, labels, classes = _data()
    seed = 1
    assign = None if cell == 0 else spatial_folds(lat, lon, 5, cell, seed)
    if assign is None:
        outer = [f.numpy() for f in random_folds(torch.arange(len(x)), 5, seed, "cpu")]
    else:
        outer = [np.flatnonzero(assign == f) for f in np.unique(assign)]
    for task_type, targets in (("regression", labels), ("classification", classes)):
        ours, chosen = scale_choice_scores({"point": x}, targets, task_type,
                                           Folds(assign, seed, 5, PROTOCOL))  # fmt: skip
        for key, values in targets.items():
            y = (values[:, None] if task_type == "regression"
                 else np.eye(int(values.max()) + 1)[values.astype(int)])  # fmt: skip
            expected = _nested(x, y, outer, task_type, None if cell else seed)
            assert ours[key] == pytest.approx(expected, abs=1e-8), (task_type, key)
            assert chosen[key] == ["point"] * len(outer)  # the mean of one scale is itself


def test_labels_missing_are_dropped_and_targets_scored_alone():
    """A target with missing labels scores as it does alone, on its own rows."""
    lat, lon, x, labels, _ = _data(seed=2)
    labels["b"] = np.where(np.random.default_rng(0).random(len(x)) < 0.1, np.nan, labels["a"])
    folds = Folds(spatial_folds(lat, lon, 5, 20.0, 0), 0, 5, PROTOCOL)
    scales = {"point": x, "20km": x + np.random.default_rng(1).normal(size=x.shape)}
    together, _ = scale_choice_scores(scales, labels, "regression", folds)
    alone, _ = scale_choice_scores(scales, {"b": labels["b"]}, "regression", folds)
    assert together["b"] == pytest.approx(alone["b"], abs=1e-10)


def _random_blocks(n: int, count: int, seed: int = 0) -> list[torch.Tensor]:
    return list(torch.as_tensor(np.random.default_rng(seed).permutation(n)).chunk(count))


def test_targets_scored_together_get_each_its_own_ridge():
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(120, 6)))
    ys = [x[:, :2] @ torch.as_tensor(rng.normal(size=(2, 1))) + torch.as_tensor(rng.normal(size=(120, 1)))
          for _ in range(2)]  # fmt: skip
    folds = _random_blocks(120, 4)
    y, columns = stacked_targets({k: (v, None) for k, v in enumerate(ys)}, torch.arange(120))
    together = inner_scores(x, y, columns, folds, ALPHAS)
    for k, yk in enumerate(ys):
        best = -np.inf
        for alpha in ALPHAS:
            squared = 0.0
            for fold in folds:
                fit = np.setdiff1d(np.arange(120), fold.numpy())
                squared += float(((_ridge(x.numpy(), yk.numpy(), fit, alpha)(fold.numpy())
                                   - yk[fold].numpy()) ** 2).sum())  # fmt: skip
            best = max(best, 1 - squared / float(((yk - yk.mean()) ** 2).sum()))
        assert together[k] == pytest.approx(best, abs=1e-10)


def test_the_choice_finds_the_scale_that_carries_the_target():
    rng = np.random.default_rng(1)
    n, d = 2000, 20
    feats = {name: torch.as_tensor(rng.normal(size=(n, d))) for name in ("point", "20km", "80km")}
    y = feats["80km"][:, :3] @ torch.tensor([[1.0], [-1.0], [0.5]], dtype=torch.float64)
    targets = {"t": ((y + 0.1 * torch.randn(n, 1, dtype=torch.float64)).float(), None)}
    assert best_candidates(feats, targets, _random_blocks(n, 5), ALPHAS)["t"] == "80km"


def test_held_out_by_blocks_a_scale_that_only_identifies_places_loses():
    """Points in 30 places, each with its own offset of the target: a scale whose values identify
    the place predicts held-out points of known places, not points of unseen places."""
    rng = np.random.default_rng(3)
    place = np.repeat(np.arange(30), 40)
    point = rng.normal(size=(len(place), 40))
    identity = rng.normal(size=(30, 40))[place] + 0.05 * rng.normal(size=(len(place), 40))
    y = point[:, :3] @ np.array([1.0, -1.0, 0.5]) + 3.0 * rng.normal(size=30)[place]
    feats = {"point": torch.as_tensor(point), "320km": torch.as_tensor(identity)}
    targets = {"t": (torch.as_tensor(y[:, None] + 0.1 * rng.normal(size=(len(place), 1))), None)}
    blocks = [torch.as_tensor(np.flatnonzero(place % 5 == b)) for b in range(5)]
    assert best_candidates(feats, targets, blocks, ALPHAS)["t"] == "point"
    assert best_candidates(feats, targets, _random_blocks(len(place), 5), ALPHAS)["t"] == "320km"


def test_classes_are_chosen_by_accuracy_and_ties_go_to_the_first():
    rng = np.random.default_rng(4)
    n = 1500
    feats = {name: torch.as_tensor(rng.normal(size=(n, 10))) for name in ("point", "80km")}
    classes = torch.as_tensor((feats["80km"][:, 0] > 0).long() + (feats["80km"][:, 1] > 0).long())
    targets = {"c": (torch.nn.functional.one_hot(classes).float(), classes)}
    assert best_candidates(feats, targets, _random_blocks(n, 5), ALPHAS)["c"] == "80km"
    same = {"point": feats["80km"], "80km": feats["80km"], MEAN: feats["80km"]}
    assert best_candidates(same, targets, _random_blocks(n, 5), ALPHAS)["c"] == "point"


def _bench(name, lat, lon, tasks, task_type="regression"):
    return SimpleNamespace(name=name, lat=lat, lon=lon, tasks=tasks, task_type=task_type)


def test_rows_are_minds_sweep_rows_with_the_seed_and_the_choice():
    lat, lon, x, labels, _ = _data(seed=5)
    benches = [
        _bench("one", lat, lon, {"a": labels["a"]}),
        _bench("two", lat, lon, {"c": labels["c"]}),
    ]
    groups = same_points([benches[0], _bench("far", lat + 1, lon, {}), benches[1]])
    assert [[b.name for b in g] for g in groups] == [["one", "two"], ["far"]]
    scales = {s: x + 0.1 * i for i, s in enumerate(features.SCALES)}
    rows = score_group(benches, scales, "terrifi@disk", 3, PROTOCOL)
    table = pd.DataFrame(rows["one"])
    assert list(table.columns) == ["benchmark", "family", "task", "task_type", "n", "encoder",
                                   "width", "cell_deg", "median_nn_train_km", "n_folds_nonempty",
                                   "fold_seed", "score", "scale_km"]  # fmt: skip
    assert list(table.cell_deg) == list(PROTOCOL.ladder) and set(table.fold_seed) == {3}
    reported = table.cell_deg.isin(PROTOCOL.reported)
    assert (table.score[~reported] == "").all() and (table.scale_km[~reported] == "").all()
    choices = [c.split(";") for c in table.scale_km[reported]]
    assert all(len(c) == 5 and set(c) <= {*features.SCALES, MEAN} for c in choices)
    assert table.width.iloc[0] == x.shape[1] and table.n_folds_nonempty.iloc[0] == 0


def test_the_median_distance_is_the_mean_over_folds_of_each_fold_median():
    lat, lon = np.zeros(10), np.arange(10.0)  # on the equator, one degree apart
    fold = np.arange(10) % 2  # every test point's nearest training point is one degree away
    assert median_nn_train_km(lat, lon, fold, 5) == pytest.approx(6371.0 * np.radians(1.0))


class _Model:
    """A stand-in for TerriFi: multiscale values that depend on the point and the radius."""

    calls = 0

    def multiscale(self, lat, lon, radii_km=(20, 80, 320)):
        _Model.calls += 1
        base = np.stack([lat, lon], 1)
        return {"point": base} | {f"{r:g}km": base * r for r in radii_km}


def test_features_are_the_multiscale_values_cached_as_float32(tmp_path):
    bench = _bench("b", np.array([1.0, 2.0]), np.array([3.0, 4.0]), {})
    features.embed(_Model(), bench, tmp_path)
    features.embed(_Model(), bench, tmp_path)  # cached: not embedded again
    loaded = features.load(bench, tmp_path)
    assert _Model.calls == 1 and tuple(loaded) == ("point", "20km", "80km", "320km")
    assert all(v.dtype == np.float32 for v in loaded.values())
    np.testing.assert_array_equal(loaded["80km"], np.array([[80, 240], [160, 320]], np.float32))
    with pytest.raises(FileNotFoundError):
        features.load(_bench("other", bench.lat, bench.lon, {}), tmp_path)


def test_one_output_folder_holds_one_model(tmp_path):
    features.record_model(tmp_path, Path("a.safetensors"), "1" * 64)
    features.record_model(tmp_path, Path("a-copy.safetensors"), "1" * 64)
    with pytest.raises(ValueError):
        features.record_model(tmp_path, Path("b.safetensors"), "2" * 64)
    assert json.loads((tmp_path / features.MODEL_RECORD).read_text())["file"] == "a.safetensors"


def test_tables_are_checked_against_their_hashes(tmp_path):
    table = tmp_path / "data" / "x" / "data.parquet"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"rows")
    hashes = tmp_path / "tables.sha256"
    hashes.write_text(f"{hashlib.sha256(b'rows').hexdigest()}  data/x/data.parquet\n"
                      f"{'0' * 64}  data/missing/data.parquet\n")  # fmt: skip
    assert mind.check_tables(tmp_path, hashes) == 1
    table.write_bytes(b"other rows")
    with pytest.raises(RuntimeError):
        mind.check_tables(tmp_path, hashes)
    assert len(mind.HASHES.read_text().splitlines()) == 40  # every table of the pinned revision


def test_the_summary_table_has_the_papers_layout():
    rows = [{"method": "m", "task_type": t, "family": f, "cell_deg": c, "mean": 0.5,
             "n_benchmarks": 3} for t in ("regression", "classification")
            for f in ("all", "env") for c in (0.0, 2.0)]  # fmt: skip
    text = markdown(pd.DataFrame(rows), ("m",))
    assert "## Regression, R^2, mean over fold seeds (datasets: [3, 3])" in text
    assert "| m | 50.000 | 50.000 |" in text and "| method | random | 2 deg |" in text
    assert "## Regression R^2, env" in text and "Classification R^2" not in text


def test_selections_parse_as_ranges():
    assert cli.numbers("0-4") == [0, 1, 2, 3, 4] and cli.numbers("11,26,31-32") == [11, 26, 31, 32]


# --- against MIND's own code, when its checkout is at hand ---

MIND_ROOT = Path(os.environ.get("MIND_ROOT", "/nonexistent"))
needs_mind = pytest.mark.skipif(not (MIND_ROOT / "src" / "mind").is_dir(),
                                reason="needs $MIND_ROOT, MIND's checkout")  # fmt: skip


def _mind_modules():
    for path in (str(MIND_ROOT), str(MIND_ROOT / "src")):
        if path not in sys.path:
            sys.path.insert(0, path)
    from mind.eval import probe
    from scripts.paper import blocksize_sweep

    return probe, blocksize_sweep


@needs_mind
@pytest.mark.parametrize("cell", [0.0, 20.0])
def test_with_one_scale_the_scores_are_minds_own(cell):
    probe, _ = _mind_modules()
    protocol = mind.Protocol(tuple(probe.RIDGE_ALPHAS), probe._random_folds, probe.spatial_fold_ids,
                             PROTOCOL.ladder, PROTOCOL.reported, PROTOCOL.family_of)  # fmt: skip
    lat, lon, x, labels, classes = _data(seed=6)
    labels["b"] = np.where(np.random.default_rng(0).random(len(x)) < 0.1, np.nan, labels["a"] ** 2)
    assign = None if cell == 0 else probe.spatial_fold_ids(lat, lon, 5, cell, 1)
    for task_type, targets in (("regression", labels), ("classification", classes)):
        ours, _ = scale_choice_scores({"point": x}, targets, task_type,
                                      Folds(assign, 1, 5, protocol))  # fmt: skip
        for key, values in targets.items():
            theirs = probe.torch_probe_score(x, values, task_type, 5, 1, device="cpu",
                                             fold_assign=assign, fast_alpha_path=True)  # fmt: skip
            # MIND standardizes in float32, this probe in float64 from moments: about 1e-8 apart
            assert ours[key] == pytest.approx(theirs, abs=1e-6), (task_type, key)


@needs_mind
@pytest.mark.parametrize("cell", [0.0, 0.25, 20.0])
def test_the_median_distance_is_minds(cell):
    probe, sweep = _mind_modules()
    rng = np.random.default_rng(5)
    lat, lon = rng.uniform(25, 49, 9000), rng.uniform(-124, -67, 9000)  # over 4,000 per fold
    fold = None if cell == 0 else probe.spatial_fold_ids(lat, lon, 5, cell, 0)
    ours = median_nn_train_km(lat, lon, fold, 5)
    assert ours == pytest.approx(sweep.median_nn_train_km(lat, lon, fold, 5), rel=1e-12)
