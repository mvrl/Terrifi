"""The `terrifi ground`, `climate`, and `assemble` steps: reading and writing a fit's folder.

A fit's folder (`terrifi fit WORK`) holds `field.safetensors` and `landtypes.npz` (each
territory's training chips, `territory_masses`); the steps add `regions.npy` and
`ground.safetensors`, `climate-sums.pt` and `climate.safetensors` (each layer as stored,
`terrifi.layers.state`, with a JSON report), and `assemble` writes the model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from terrifi.layers import state


def logger():
    start = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - start:7.0f} s] {message}", flush=True)

    return log


def ground(args) -> None:
    """The ground layer on the folder's field."""
    from terrifi.fit.chips import random_stream
    from terrifi.fit.ground import fit_ground, load_photos, mp16_photos
    from terrifi.fit.regions import regions_of
    from terrifi.fit.train import load_field

    log = logger()
    torch.manual_seed(int(random_stream(0, "torch").integers(2**62)))
    field = load_field(args.work / "field.safetensors", "cpu")  # photos located on the CPU
    regions = regions_of(field)
    np.save(args.work / "regions.npy", regions.numpy().astype(np.int32))
    log(f"{field.territories():,} territories, {int(regions.max()) + 1:,} regions")
    table = mp16_photos(args.manifest, args.metadata, np.load(args.usable))
    photos = load_photos(field, table, np.load(args.embeddings, mmap_mode="r"), args.device)
    parts, own, report = fit_ground(field, regions, photos, log)
    write_layer(args.work, "ground", state(parts, own), report)


def climate(args) -> None:
    """The climate layer on the folder's field (its pass kept in `climate-sums.pt`)."""
    from terrifi.fit.climate import climate_sums, fit_climate
    from terrifi.fit.train import load_field

    log = logger()
    field = load_field(args.work / "field.safetensors", args.device)
    sums_path = args.work / "climate-sums.pt"
    if not sums_path.exists():
        partial = sums_path.with_suffix(".partial")
        torch.save(climate_sums(field, args.chelsa, args.device, log), partial)
        partial.replace(sums_path)
    sums = torch.load(sums_path, weights_only=False)
    parts, own, report = fit_climate(field, sums, args.device, log, skip_inits=args.skip_inits)
    extra = {key: report.pop(key) for key in ("targets_mean", "targets_scale")}
    write_layer(args.work, "climate", state(parts, own) | extra, report)


def assemble(args) -> None:
    """The folder's field and layers as one model file."""
    from safetensors.numpy import load_file

    from terrifi.fit.assemble import assemble as write_model
    from terrifi.fit.train import load_field

    log = logger()
    field = load_field(args.work / "field.safetensors", args.device)
    layers = {name: load_file(str(args.work / f"{name}.safetensors"))
              for name in ("ground", "climate")}  # fmt: skip
    with np.load(args.work / "landtypes.npz") as found:
        masses = found["territory_masses"]
    reports = {name: json.loads((args.work / f"{name}.json").read_text())
               for name in ("ground", "climate")}  # fmt: skip
    info = {"name": "TerriFi", "version": "1",
            "satellite": "Panopticon embeddings of Major TOM's Sentinel-2 chips (768 numbers)",
            "ground": "CLIP ViT-L/14 embeddings of MP-16's outdoor photos (768 numbers)",
            "climate": "CHELSA 1981-2010 monthly statistics (44 numbers, standardized)",
            "climate_targets": reports["climate"]["targets"], "fit": reports}  # fmt: skip
    write_model(field, layers, masses, args.output, info, log)


def write_layer(work: Path, name: str, arrays: dict, report: dict) -> None:
    """A layer's stored arrays and its report."""
    from safetensors.numpy import save_file

    save_file({k: np.ascontiguousarray(v) for k, v in arrays.items()},
              str(work / f"{name}.safetensors"))  # fmt: skip
    (work / f"{name}.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
