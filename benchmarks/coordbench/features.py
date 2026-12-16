"""TerriFi's features at a benchmark's points: the point and the exact disk means, cached.

`TerriFi.multiscale` gives, at each point, the bilinear value of the 4 cells around it ("point")
and the exact means over the disks of 20, 80, and 320 km around it ("20km", "80km", "320km"):
the candidates of the paper's `@disk` rows, in that order (the order matters only for ties, which
go to the first; their plain average is the last candidate, `choice.MEAN`). Each is stored as
float32, as the paper's features were, under `<out>/embeddings/<scale>/<benchmark>__<digest>.npy`
(the digest of the coordinates), so scoring reads them without the model.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

RADII_KM = (20, 80, 320)  # the paper's disks
SCALES = ("point", *(f"{r}km" for r in RADII_KM))
MODEL_RECORD = "model.json"


def path(out: Path, scale: str, bench) -> Path:
    """Where a benchmark's features at one scale are cached."""
    coordinates = np.ascontiguousarray(np.stack([bench.lat, bench.lon]).astype(np.float64))
    digest = hashlib.sha1(coordinates.tobytes()).hexdigest()[:16]
    return out / "embeddings" / scale / f"{bench.name}__{digest}.npy"


def embed(model, bench, out: Path) -> None:
    """Cache the features of a benchmark's points at every scale (`SCALES`), unless cached."""
    if all(path(out, scale, bench).exists() for scale in SCALES):
        return
    values = model.multiscale(bench.lat, bench.lon, radii_km=RADII_KM)
    if tuple(values) != SCALES:
        raise ValueError(f"multiscale gave {tuple(values)}, expected {SCALES}")
    for scale, array in values.items():
        target = path(out, scale, bench)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.stem}.{os.getpid()}.partial.npy")
        np.save(partial, np.ascontiguousarray(array, dtype=np.float32))
        partial.replace(target)


def load(bench, out: Path) -> dict:
    """{scale: (n, d) float32} a benchmark's cached features, in `SCALES` order."""
    missing = [s for s in SCALES if not path(out, s, bench).exists()]
    if missing:
        raise FileNotFoundError(f"{bench.name}: no features at {missing} in {out} (embed first)")
    return {scale: np.load(path(out, scale, bench)) for scale in SCALES}


def record_model(out: Path, model_path: Path, sha256: str) -> None:
    """Note which model file the cached features come from, and refuse to mix two."""
    record = out / MODEL_RECORD
    if record.exists():
        known = json.loads(record.read_text())
        if known["sha256"] != sha256:
            raise ValueError(f"{out} holds features of {known['file']} (sha256 {known['sha256']}),"
                             f" not of {model_path}; use another --out")  # fmt: skip
        return
    out.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"file": str(model_path), "sha256": sha256}, indent=1) + "\n")
