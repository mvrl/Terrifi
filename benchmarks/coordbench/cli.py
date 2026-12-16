"""The runner's commands: list the groups, embed, score, summarize (README.md shows a full run).

    python -m coordbench groups                                  # the 39 groups of benchmarks
    python -m coordbench embed --out runs/terrifi                # --model FILE: a local file
    python -m coordbench score --out runs/terrifi                # every group and fold seed
    python -m coordbench score --out runs/terrifi --task 7       # one (group, seed): an array task
    python -m coordbench summary --out runs/terrifi              # summary.csv, summary.md

Benchmarks at the same points (the PLACES rates, SoilGrids, ...) form a group, embedded once and
scored together; groups are numbered in order of their first benchmark's name.
A scoring task is one group under one fold seed; finished benchmarks are skipped, so a run that
stopped resumes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from . import features, mind
from .evaluate import same_points, score_group

SEEDS = "0-4"  # the paper's five fold seeds
NAME = "terrifi@disk"  # the method's name in the results and the table


def groups() -> list[list]:
    """The benchmarks grouped by identical points, in a fixed order."""
    found = mind.benchmarks()
    return same_points([found[name] for name in sorted(found)])


def numbers(text: str) -> list[int]:
    """`0-4,7` -> [0, 1, 2, 3, 4, 7]."""
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out += [n for n in range(int(first), int(last or first) + 1) if n not in out]
    return out


def chosen_groups(args, count: int) -> list[int]:
    """The group numbers `--groups` selects (all `count` by default), checked."""
    chosen = numbers(args.groups) if args.groups else list(range(count))
    outside = [g for g in chosen if not 0 <= g < count]
    if outside:
        raise SystemExit(f"--groups: {outside} outside 0-{count - 1} (see `coordbench groups`)")
    return chosen


def tasks(args) -> list[tuple[int, int]]:
    """The (group, seed) pairs the arguments select, group by group."""
    return [(g, s) for g in chosen_groups(args, len(groups())) for s in numbers(args.seeds)]


def show_groups(args) -> None:
    for g, benches in enumerate(groups()):
        targets = sum(len(b.tasks) for b in benches)
        print(g, len(benches[0].lat), benches[0].task_type, targets, [b.name for b in benches])


def embed(args) -> None:
    """Cache the features of the selected groups' points (`features.embed`)."""
    import terrifi
    from terrifi.hub import MODELS, file_sha256, weights

    if not args.model:
        model_path = weights()
    elif args.model in MODELS:
        filename, sha256 = MODELS[args.model]
        model_path = weights(filename=filename, sha256=sha256)
    else:
        model_path = Path(args.model).resolve()
    features.record_model(args.out, model_path, file_sha256(model_path))
    model = terrifi.load(model_path, device=args.device)
    found = groups()
    for g in chosen_groups(args, len(found)):
        features.embed(model, found[g][0], args.out)
        print("embedded", g, [b.name for b in found[g]], flush=True)


def score(args) -> None:
    """Score the selected (group, seed) pairs, or the one `--task` names."""
    selected = tasks(args)
    if args.task is not None and not 0 <= args.task < len(selected):
        raise SystemExit(f"--task {args.task}: outside 0-{len(selected) - 1} (`coordbench tasks`)")
    found = groups()
    for g, seed in [selected[args.task]] if args.task is not None else selected:
        benches = found[g]
        out = args.out / "results" / args.name / f"seed{seed}"
        if all((out / f"{b.name}.csv").exists() for b in benches):
            continue
        scales = features.load(benches[0], args.out)
        rows = score_group(benches, scales, args.name, seed, mind.protocol(), args.device)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in rows.items():  # written whole, then renamed: a killed task leaves none
            partial = out / f"{name}.{os.getpid()}.partial"
            pd.DataFrame(table).to_csv(partial, index=False)
            partial.replace(out / f"{name}.csv")
        print("scored", g, seed, [b.name for b in benches], flush=True)


def summary(args) -> None:
    from .summary import write_summary

    print(write_summary(args.out / "results", (args.name,), tuple(numbers(args.seeds))))


def count(args) -> None:
    print(len(tasks(args)))


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="coordbench", description=__doc__.split("\n")[0])
    commands = top.add_subparsers(dest="command", required=True)
    for name, run, help_text in (
        ("groups", show_groups, "list the groups of benchmarks at the same points"),
        ("embed", embed, "cache the model's features at the benchmarks' points"),
        ("score", score, "score (group, fold seed) pairs under MIND's protocol"),
        ("summary", summary, "MIND's summary of every benchmark and seed"),
        ("tasks", count, "how many (group, seed) scoring tasks the selection has"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(run=run)
        command.add_argument("--out", type=Path, default=Path("coordbench-runs"))
        command.add_argument("--groups", help="group numbers, e.g. 0-38 or 11,26 (default all)")
        command.add_argument("--seeds", default=SEEDS, help=f"fold seeds (default {SEEDS})")
        command.add_argument("--name", default=NAME, help=f"the method's name (default {NAME})")
        command.add_argument("--device", default="cpu")
        command.add_argument("--model", help="released model name (terrifi, terrifi-plus) or a "
                             "local .safetensors path (default: terrifi)")
        command.add_argument("--task", type=int, help="score only this (group, seed), by index")
    return top


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    args.run(args)
