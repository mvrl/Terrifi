"""Command-line interface for training TerriFi from scratch.

Five-step pipeline (each step uses a GPU; the global satellite fit requires ~80 GB):

1. `terrifi clean OUTPUT`: remove per-image lighting/season offsets from raw Sentinel-2 chips in
   `$TERRIFI_CHIPS` and write cleaned chips to `OUTPUT/chips/`.
2. `terrifi fit WORK`: partition cells into territories and fit the satellite layer
   (`WORK/field.safetensors`).
3. `terrifi ground WORK --manifest ... --metadata ... --usable ... --embeddings ...`: fit the
   ground-photo residual layer on frozen territories (`WORK/ground.safetensors`).
4. `terrifi climate WORK --chelsa DIR`: fit the CHELSA climate residual layer
   (`WORK/climate.safetensors`; caches pixel sums in `WORK/climate-sums.pt`).
5. `terrifi assemble WORK OUTPUT.safetensors`: group 48 land types, compute pooling components,
   and pack all layers into one `.safetensors` model file.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

from terrifi.fit.train import CellConfig


def build_parser() -> argparse.ArgumentParser:
    """The command line: one subcommand per procedure."""
    parser = argparse.ArgumentParser(prog="terrifi", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("clean", help="remove per-image offsets from raw satellite chips")
    clean.add_argument("output", type=Path)
    clean.add_argument("--rank", type=int, default=32, help="acquisition subspace rank")
    clean.add_argument("--holdout", choices=("chips", "images"), default="chips",
                       help="the held-out chips (as `fit --holdout`, which must match)")
    clean.add_argument("--seed", type=int, default=0, help="the holdout's seed (as `fit --seed`)")
    fit = commands.add_parser("fit", help="partition territories and fit the satellite layer")
    fit.add_argument("output", type=Path)
    for setting in fields(CellConfig):  # one option per setting, defaulting to TerriFi's
        flag = "--" + setting.name.replace("_", "-")
        fit.add_argument(flag, type=type(setting.default), default=setting.default)
    ground = commands.add_parser("ground", help="fit the ground-photo layer on a satellite field")
    ground.add_argument("work", type=Path, help="working directory written by `terrifi fit`")
    ground.add_argument("--manifest", type=Path, required=True, help="MP-16 manifest parquet")
    ground.add_argument("--metadata", type=Path, required=True, help="MP16-Pro metadata CSV")
    ground.add_argument("--usable", type=Path, required=True,
                        help="(n,) bool .npy mask of photos with valid embeddings")  # fmt: skip
    ground.add_argument("--embeddings", type=Path, required=True,
                        help="(n, 768) .npy CLIP ViT-L/14 embeddings aligned with the manifest")
    climate = commands.add_parser("climate", help="fit the climate layer on a satellite field")
    climate.add_argument("work", type=Path)
    climate.add_argument("--chelsa", type=Path, required=True,
                         help="directory of preprocessed CHELSA 1981-2010 .npy files")
    climate.add_argument("--skip-inits", type=int, default=1,
                         help="RNG initializations skipped before fitting (1 matches release)")
    assemble = commands.add_parser("assemble", help="pack all layers into one .safetensors file")
    assemble.add_argument("work", type=Path)
    assemble.add_argument("output", type=Path)
    for command in (clean, fit, ground, climate, assemble):
        command.add_argument("--device", default="cuda")
    return parser


def main(argv=None) -> None:
    """Run one subcommand."""
    args = build_parser().parse_args(argv)
    if args.command == "clean":
        from terrifi.fit.clean import clean_and_save

        clean_and_save(args.output, "global", args.rank, args.holdout, args.device, args.seed)
        return
    if args.command in ("ground", "climate", "assemble"):
        from terrifi.fit import steps

        getattr(steps, args.command)(args)
        return
    from terrifi.fit.chips import chips_directory
    from terrifi.fit.train import fit_and_save

    config = CellConfig(**{setting.name: getattr(args, setting.name)
                           for setting in fields(CellConfig)})  # fmt: skip
    fit_and_save(args.output, config, chips_directory(), args.device)


if __name__ == "__main__":
    main()
