"""The summary table, by MIND's own aggregation (`scripts.paper.summarize`).

Regression R^2 is floored at -1 per target, averaged within each benchmark, then across
benchmarks with equal weight; classification accuracy is averaged the same way. Every fold seed
shares one cohort of benchmarks per block size, and saturated assignments are dropped. The cohort
is MIND's published one (`PAPER_EXCLUDED`): MIND's tables use 36, 36, 36, 35, 35 regression and
16, 16, 15, 15, 15 classification benchmarks at the five block sizes, so California housing is
left out at 20 and 40 degrees and Ethiopia's crops at 10, 20 and 40. Writes `summary.csv` (MIND's
rows: mean, SD over seeds, per-seed scores, and the cohort, overall and per family) and
`summary.md` (the paper's table layout), beside the results folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .mind import modules

BENCHMARKS = 52  # the paper's suite: one CSV per benchmark and fold seed
PAPER_EXCLUDED = frozenset({("california-housing", 20.0), ("california-housing", 40.0),
                            ("dm-ethiopia_crops", 10.0), ("dm-ethiopia_crops", 20.0),
                            ("dm-ethiopia_crops", 40.0)})  # fmt: skip


def write_summary(results: Path, methods: tuple, seeds: tuple, excluded=PAPER_EXCLUDED) -> Path:
    """Summarize `results/<method>/seed<k>/<benchmark>.csv` (all `BENCHMARKS` of each) into
    `summary.csv` and `summary.md` beside `results`; the path of the CSV."""
    summarize = modules().summarize
    manifest = results / "inputs.json"
    manifest.write_text(json.dumps(
        [{"path": f"{method}/seed{s}/*.csv", "seed": s, "expected_files": BENCHMARKS}
         for s in seeds for method in methods],
        indent=2,
    ))  # fmt: skip
    inputs = summarize.load_inputs(manifest, seeds)
    rows = summarize.summarize(
        inputs, seeds=seeds, methods=methods, categories=True, cohort=cohort(inputs, excluded)
    )
    table = pd.DataFrame(rows)
    output = results.parent / "summary.csv"
    table.to_csv(output, index=False)
    (results.parent / "summary.md").write_text(markdown(table, methods))
    return output


def cohort(inputs: list[dict], excluded: frozenset) -> dict | None:
    """MIND's `cohort`: per (task type, block size), the benchmarks present less `excluded`."""
    if not excluded:
        return None
    found: dict = {}
    for row in inputs:
        if (row["benchmark"], float(row["value"])) not in excluded:
            found.setdefault((row["task_type"], row["value"]), set()).add(row["benchmark"])
    return found


def markdown(table: pd.DataFrame, methods: tuple) -> str:
    """Overall R^2 and accuracy (%) per method and block size, and each family's R^2."""
    overall = table[table.family == "all"]
    lines = ["# CoordBench (MIND protocol)", ""]
    for task_type, label, scale in (("regression", "R^2", 1),
                                    ("classification", "accuracy (%)", 100)):  # fmt: skip
        part = overall[overall.task_type == task_type]
        cells = sorted(part.cell_deg.unique())
        counts = [int(part[part.cell_deg == cell].n_benchmarks.iloc[0]) for cell in cells]
        title = f"## {task_type.capitalize()}, {label}, mean over fold seeds (datasets: {counts})"
        lines += [title, "", *_table(part, methods, cells, scale)]
    families = table[(table.task_type == "regression") & (table.family != "all")]
    for family, part in families.groupby("family"):
        cells = sorted(part.cell_deg.unique())
        lines += [f"## Regression R^2, {family}", "", *_table(part, methods, cells, 1)]
    return "\n".join(lines)


def _table(part: pd.DataFrame, methods: tuple, cells: list, scale: float) -> list[str]:
    """A markdown table: one row per method, one column per block size, then a blank line."""
    lines = ["| method | " + " | ".join(_cell_name(cell) for cell in cells) + " |",
             "|---" * (len(cells) + 1) + "|"]  # fmt: skip
    for method in methods:
        values = part[part.method == method].set_index("cell_deg")["mean"]
        lines.append(
            f"| {method} | " + " | ".join(f"{scale * values[c]:.3f}" for c in cells) + " |"
        )
    return [*lines, ""]


def _cell_name(cell: float) -> str:
    return "random" if cell == 0 else f"{cell:g} deg"
