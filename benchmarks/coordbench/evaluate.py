"""One fold seed's scores for benchmarks at the same points, as MIND's block-size sweep writes them.

For every block size of MIND's ladder, the fold assignment (`spatial_folds`: whole
latitude-longitude cells to five folds; random folds at 0) and its median nearest-training
distance; at the reported sizes, each target's score by the probe on its chosen scale (`probe`).
The other sizes carry only the distance: MIND's summary drops a benchmark at a size whose distance
equals the previous size's (a saturated assignment), so it needs the whole ladder. Rows are MIND's
sweep CSV rows (`scripts.paper.blocksize_sweep`) plus the fold seed and each outer fold's chosen
scale (`scale_km`: "point", "20km", ..., or "mean", folds joined by ";").
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .probe import Folds, scale_choice_scores

FOLDS = 5
EARTH_RADIUS_KM = 6371.0  # MIND's


def same_points(benches: list) -> list[list]:
    """Benchmarks grouped by task type and identical coordinates, in their given order."""
    groups = defaultdict(list)
    for bench in benches:
        coordinates = np.stack([bench.lat, bench.lon]).astype(np.float64).tobytes()
        groups[bench.task_type, hashlib.sha1(coordinates).hexdigest()].append(bench)
    return list(groups.values())


def median_nn_train_km(lat, lon, fold, folds: int, max_pairs: int = 4000) -> float:
    """MIND's `blocksize_sweep.median_nn_train_km` (the mean over folds of the median distance
    from a test point to its nearest training point, on the same samples of at most `max_pairs`
    of each), with a k-d tree in place of its all-pairs search."""
    rng = np.random.default_rng(0)
    rlat, rlon = np.radians(lat), np.radians(lon)
    xyz = EARTH_RADIUS_KM * np.stack(
        [np.cos(rlat) * np.cos(rlon), np.cos(rlat) * np.sin(rlon), np.sin(rlat)], axis=1
    )
    medians = []
    for f in range(folds):
        test = np.arange(len(xyz)) % folds == f if fold is None else fold == f
        train_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
        if len(train_rows) == 0 or len(test_rows) == 0:
            continue
        if len(train_rows) > max_pairs:
            train_rows = rng.choice(train_rows, max_pairs, replace=False)
        if len(test_rows) > max_pairs:
            test_rows = rng.choice(test_rows, max_pairs, replace=False)
        chord = cKDTree(xyz[train_rows]).query(xyz[test_rows])[0]
        arc = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / (2.0 * EARTH_RADIUS_KM), 0, 1))
        medians.append(np.median(arc))
    return float(np.mean(medians)) if medians else float("nan")


def score_group(benches: list, scales: dict, name: str, seed: int, protocol,
                device: str = "cpu") -> dict:  # fmt: skip
    """{benchmark name: rows} for benchmarks at the same points (`same_points`), their features
    {scale: (n, d)} at those points, under fold seed `seed`; `name` is the method's."""
    first = benches[0]
    labels = {(b.name, task): values for b in benches for task, values in b.tasks.items()}
    width = next(iter(scales.values())).shape[1]
    rows = {bench.name: [] for bench in benches}
    for cell in protocol.ladder:
        fold = None
        if cell != 0.0:
            fold = protocol.spatial_folds(first.lat, first.lon, FOLDS, cell, seed)
        distance = median_nn_train_km(first.lat, first.lon, fold, FOLDS)
        scores, chosen = dict.fromkeys(labels, ""), {}
        if cell in protocol.reported:
            folds = Folds(fold, seed, FOLDS, protocol)
            scores, chosen = scale_choice_scores(scales, labels, first.task_type, folds, device)
        sweep = {"cell_deg": cell, "median_nn_train_km": round(distance, 2),
                 "n_folds_nonempty": 0 if fold is None else len(np.unique(fold)),
                 "fold_seed": seed}  # fmt: skip
        for bench in benches:
            for task in bench.tasks:
                score = scores[bench.name, task]
                row = _row(protocol, bench, task, name, width) | sweep
                row["score"] = score if score == "" else round(float(score), 5)  # "": not scored
                row["scale_km"] = ";".join(chosen.get((bench.name, task), []))
                rows[bench.name].append(row)
    return rows


def _row(protocol, bench, task: str, name: str, width: int) -> dict:
    """A sweep CSV row's first columns, in MIND's order."""
    return {"benchmark": bench.name, "family": protocol.family_of(bench.name), "task": task,
            "task_type": bench.task_type, "n": len(bench.lat), "encoder": name,
            "width": width}  # fmt: skip
