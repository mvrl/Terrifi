"""MIND's pinned checkout and the CoordBench tables: where the protocol itself comes from.

Everything that defines the benchmark is MIND's own code, imported from its repository
(github.com/taylor-geospatial/mind at `MIND_COMMIT`, at `$MIND_ROOT`): the benchmarks and their
labels (`scripts.paper.run_eval.gather_benchmarks`, reading the CoordBench tables), the fold
assignments (`mind.eval.probe.spatial_fold_ids` and `_random_folds`), the ridge penalties, the
ladder of block sizes and the five the paper reports, the benchmark families, and the summary
(`scripts.paper.summarize`). Only the probe's arithmetic is ours (`probe`, `choice`), as fast
as it is because it shares decompositions across targets.

The tables are the Hugging Face dataset `taylor-geospatial/CoordBench` at `COORDBENCH_REVISION`,
in a local folder (`$COORDBENCH_ROOT`, holding `data/<config>/data.parquet`); each is checked
against its SHA-256 (`tables.sha256`, the Hub's own hashes at that revision), since MIND's
loaders would otherwise read whatever is there, or download the latest revision.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace

MIND_COMMIT = "509ad0b5b63d4d6736874f3df505494c3620998a"
COORDBENCH_REVISION = "20a8eb6a3d625c97a749c2384fb04332456df061"  # taylor-geospatial/CoordBench
HASHES = Path(__file__).with_name("tables.sha256")  # `sha256sum` lines, paths under the root


def _folder(variable: str) -> Path:
    """The folder an environment variable names, which must exist."""
    value = os.environ.get(variable)
    if not value or not Path(value).is_dir():
        raise RuntimeError(f"set ${variable} to a folder (see benchmarks/coordbench/README.md)")
    return Path(value).expanduser().resolve()


def check_commit(root: Path) -> None:
    """Refuse a MIND checkout at another commit than the pinned one."""
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()  # fmt: skip
    if head != MIND_COMMIT:
        raise RuntimeError(f"{root} is at {head or 'no commit'}, not MIND's {MIND_COMMIT}")


def check_tables(root: Path, hashes: Path = HASHES) -> int:
    """Check every CoordBench table present under `root` against its pinned SHA-256; the
    number checked. A table that is missing is left to MIND's loader, which fails on it."""
    checked = 0
    for line in hashes.read_text().splitlines():
        digest, name = line.split()
        path = root / name
        if not path.exists():
            continue
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != digest:
            raise RuntimeError(f"{path}: not the table of CoordBench {COORDBENCH_REVISION}")
        checked += 1
    return checked


@cache
def modules() -> SimpleNamespace:
    """MIND's evaluation modules, from the pinned checkout, reading the checked tables."""
    root, tables = _folder("MIND_ROOT"), _folder("COORDBENCH_ROOT")
    check_commit(root)
    check_tables(tables)
    for path in (root, root / "src"):  # MIND's `scripts` before any other on the path
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ["COORDBENCH_ROOT"] = str(tables)
    from mind.eval import probe
    from scripts.paper import blocksize_sweep, run_eval, summarize, white_compare

    return SimpleNamespace(probe=probe, sweep=blocksize_sweep, run_eval=run_eval,
                           summarize=summarize, white_compare=white_compare)  # fmt: skip


@dataclass(frozen=True)
class Protocol:
    """MIND's choices the probe and the sweep follow (`protocol()`; tests make their own)."""

    alphas: tuple  # the ridge penalties, in MIND's order (ties pick the first)
    random_folds: Callable  # (rows, folds, seed, device) -> [rows of each fold]
    spatial_folds: Callable  # (lat, lon, folds, cell_deg, seed) -> (n,) fold of each point
    ladder: tuple  # the block sizes of the sweep (degrees; 0 is random folds)
    reported: tuple  # the block sizes scored and reported
    family_of: Callable  # benchmark name -> family ("env", "socio", ...)


@cache
def protocol() -> Protocol:
    """MIND's protocol, from the pinned checkout."""
    mind = modules()
    return Protocol(
        alphas=tuple(mind.probe.RIDGE_ALPHAS),
        random_folds=mind.probe._random_folds,
        spatial_folds=mind.probe.spatial_fold_ids,
        ladder=tuple(mind.sweep.CELL_LADDER),
        reported=tuple(mind.summarize.CELLS),
        family_of=mind.white_compare.family_of,
    )


@cache
def benchmarks() -> dict:
    """The paper's 52 benchmarks by name (`mind.eval.benchmarks.Benchmark`: name, lat, lon,
    tasks, task_type); PDFM's US counties and ZIP codes on its extrapolation split, as the
    paper's suite."""
    loaded = modules().run_eval.gather_benchmarks(pdfm_split="extrapolation")
    return {bench.name: bench for bench in loaded}
