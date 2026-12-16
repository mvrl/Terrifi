"""TerriFi's climate layer: CHELSA's 1981-2010 climatology (11 variables, monthly, 30 arc-seconds,
land only) by the general recipe (`terrifi.layers`, no regions, no shrinkage: climate covers
every territory):

    climate(t) = H([z_t ; r_t])

The targets are 44 statistics per pixel: each variable's mean, SD, minimum, and maximum over the
12 months (precipitation as log1p of its amount), standardized over land by area.

1. **The pass** (`climate_sums`): every pixel is a target located on the field (its 4 cells'
   territories and bilinear weights), weighted by its area. With 224 million pixels the fit runs
   on their sums: per pair of territories the weighted products of the pixels' corner weights
   (A^T W A), and per territory the weighted target sums (A^T W y), exactly. `HELD_OUT` of the
   pixels (drawn with `HELD_OUT_SEED`) are held out for validation, and a sample of them is kept
   to compute held-out R^2.
2. **The fit** (`fit_climate`): the layer's squared error is quadratic in its territories' values,
   so H and the residual codes (`WIDTH` numbers) train on the sums, every territory at once,
   `STEPS` full-batch Adam steps; its R^2 on the held-out pixels is the check.

The data (`CHELSA`'s layout): `point_to_coord.npy` (pixels' latitude, longitude) and
`<month>_monthly_float16_land_only.npy` (11 variables x pixels, normalized; precipitation's
normalization `PR_MEAN`, `PR_SD`). About 25 minutes for the pass and 3 for the fit, on one GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from terrifi.fit.ground import locate
from terrifi.fit.layers import GENERAL, masses, prior
from terrifi.geo import EARTH_RADIUS_KM
from terrifi.layers import Layer, LayerParts

VARIABLES = ("cmi", "clt", "hurs", "pet", "pr", "rsds", "sfcWind", "tas", "tasmax", "tasmin",
             "vpd")  # fmt: skip
PR, PR_MEAN, PR_SD = 4, 697.03653109, 883.56243405  # precipitation's normalization in the data
STATISTICS = ("mean", "sd", "min", "max")  # over the 12 months, per pixel
CELL_KM2 = (EARTH_RADIUS_KM * np.radians(1 / 120)) ** 2  # a 30 arc-second cell at the equator
PIXELS = 1 << 20  # pixels per step of the pass
HELD_OUT = 0.1  # share of pixels held out
HELD_OUT_SEED = 20261018
SAMPLE = 3_000_000  # held-out pixels kept for the check, about
SEED = 20261016  # torch's seed for the pass's sample and the fit
STEPS = 3000
LEARNING_RATE, CODE_LEARNING_RATE = 1e-3, 1e-2  # H's and the residual codes'
WIDTH = 8


def names() -> list[str]:
    """The 44 targets' names, variable by variable."""
    return [f"{variable}_{statistic}" for variable in VARIABLES for statistic in STATISTICS]


def statistics(months: torch.Tensor) -> torch.Tensor:
    """(n, 44) float32: each pixel's mean, SD, minimum, and maximum over its (12, 11, n) monthly
    values (precipitation as log1p of its amount)."""
    months = months.float()
    months[:, PR] = torch.log1p((months[:, PR] * PR_SD + PR_MEAN).clamp_min(0))
    stats = torch.stack([months.mean(0), months.std(0, unbiased=False), months.amin(0),
                         months.amax(0)], 1)  # (11, 4, n)  # fmt: skip
    return stats.reshape(len(VARIABLES) * len(STATISTICS), -1).T.contiguous()


class Sums:
    """One part's least-squares sums on the field: M (territories x territories, sparse: the
    weighted products of the pixels' corner weights), the weighted target sums per territory, and
    the targets' weighted moments."""

    def __init__(self, territories: int, width: int, device: str):
        self.territories = territories
        self.pairs = torch.zeros(0, dtype=torch.long, device=device)  # t x territories + u
        self.products = torch.zeros(0, dtype=torch.float64, device=device)
        self.targets = torch.zeros((territories, width), dtype=torch.float64, device=device)
        self.weight = torch.zeros((), dtype=torch.float64, device=device)
        self.first = torch.zeros(width, dtype=torch.float64, device=device)
        self.second = torch.zeros(width, dtype=torch.float64, device=device)

    def add(self, territory, corner_weights, weight, y) -> None:
        """Pixels with their corners' `territory` (n, k), weights (n, k), areas (n,), and
        targets (n, d)."""
        w, a, y = weight.double(), corner_weights.double(), y.double()
        pairs = territory[:, :, None] * self.territories + territory[:, None, :]
        products = w[:, None, None] * a[:, :, None] * a[:, None, :]
        self.pairs, inverse = torch.unique(torch.cat([self.pairs, pairs.reshape(-1)]),
                                           return_inverse=True)  # fmt: skip
        products = torch.cat([self.products, products.reshape(-1)])
        summed = torch.zeros(len(self.pairs), dtype=torch.float64, device=w.device)
        self.products = summed.index_add_(0, inverse, products)
        values = (w[:, None, None] * a[:, :, None] * y[:, None, :]).reshape(-1, y.shape[1])
        self.targets.index_add_(0, territory.reshape(-1), values)
        self.weight += w.sum()
        self.first += (w[:, None] * y).sum(0)
        self.second += (w[:, None] * y**2).sum(0)

    def saved(self) -> dict:
        """The sums as kept: M as its nonzero entries' (2, e) index and values."""
        keep = self.products != 0
        pairs = self.pairs[keep]
        index = torch.stack([pairs // self.territories, pairs % self.territories])
        return {"index": index.cpu(), "values": self.products[keep].cpu(),
                "targets": self.targets.cpu(), "weight": self.weight.cpu(),
                "first": self.first.cpu(), "second": self.second.cpu()}  # fmt: skip


def held_out_pixels(count: int) -> np.ndarray:
    """(count,) the held-out pixels: `HELD_OUT` of them, drawn with `HELD_OUT_SEED`."""
    return np.random.default_rng(HELD_OUT_SEED).random(count) < HELD_OUT


@torch.no_grad()
def climate_sums(field, chelsa: Path, device: str, log) -> dict:
    """The pass: every land pixel's statistics located on the field and summed per part
    (training, held out), with a sample of the held-out pixels for the check."""
    torch.manual_seed(SEED)
    chelsa = Path(chelsa)
    coordinates = np.load(chelsa / "point_to_coord.npy", mmap_mode="r")
    months = [np.load(chelsa / f"{m:02d}_monthly_float16_land_only.npy", mmap_mode="r")
              for m in range(1, 13)]  # fmt: skip
    held = torch.as_tensor(held_out_pixels(len(coordinates)))
    width = len(VARIABLES) * len(STATISTICS)
    parts = {name: Sums(field.territories(), width, device) for name in ("train", "held")}
    sample, keep = [], SAMPLE / (HELD_OUT * len(coordinates))
    for start in range(0, len(coordinates), PIXELS):
        stop = min(start + PIXELS, len(coordinates))
        y = statistics(torch.as_tensor(np.stack([m[:, start:stop] for m in months])).to(device))
        latlon = np.array(coordinates[start:stop])
        sample.append(add_pixels(field, latlon, y, parts, keep, held[start:stop].to(device)))
        if (start // PIXELS) % 20 == 0:
            log(f"climate: {stop:,} of {len(coordinates):,} pixels")
    out = {name: part.saved() for name, part in parts.items()}
    out["sample"] = {key: torch.cat([s[key] for s in sample]) for key in sample[0]}
    return out


def add_pixels(field, latlon: np.ndarray, y, parts: dict, keep: float, held) -> dict:  # noqa: PLR0913
    """Locate pixels (degrees) with statistics `y` on the field and add them to their part; a
    `keep` share of the held-out ones kept for the check (their territories, weights, areas,
    targets)."""
    territory, weights = locate(field, latlon)
    territory, weights = territory.to(y.device), weights.to(y.device)
    lat = torch.as_tensor(latlon, device=y.device)
    area = CELL_KM2 * torch.cos(torch.deg2rad(lat[:, 0]))
    for name, chosen in (("train", ~held), ("held", held)):
        parts[name].add(territory[chosen], weights[chosen], area[chosen], y[chosen])
    pick = held & (torch.rand(len(held), device=y.device) < keep)
    return {"territories": territory[pick].int().cpu(),
            "corner_weights": weights[pick].float().cpu(), "weight": area[pick].float().cpu(),
            "targets": y[pick].cpu()}  # fmt: skip


class Quadratic:
    """The weighted squared error of territory values V (t, d) from sums: tr(V^T M V) -
    2 tr(B^T V) + c, on standardized targets, over the total weight."""

    def __init__(self, sums: dict, mean, scale, device: str):
        matrix = torch.sparse_coo_tensor(sums["index"], sums["values"],
                                         (len(sums["targets"]),) * 2).coalesce()  # fmt: skip
        self.matrix = matrix.to(device)
        self.mass = torch.zeros(len(sums["targets"]), dtype=torch.float64).index_add_(
            0, matrix.indices()[0], matrix.values()).to(device)  # each territory's weight
        targets = sums["targets"].to(device)
        self.right = (targets - self.mass[:, None] * mean) / scale
        weight, first, second = sums["weight"], sums["first"], sums["second"]
        self.constant = float(((second - 2 * mean.cpu() * first + mean.cpu() ** 2 * weight)
                               / scale.cpu() ** 2).sum())  # fmt: skip
        self.weight = float(weight)

    def loss(self, values: torch.Tensor) -> torch.Tensor:
        """The mean squared error per target and unit of area at territory values (t, d)."""
        v = values.double()
        error = (v * (self.matrix @ v)).sum() - 2 * (self.right * v).sum() + self.constant
        return error / (self.weight * values.shape[1])


def fit_climate(field, sums: dict, device: str, log, width: int = WIDTH,  # noqa: PLR0913
                skip_inits: int = 0) -> tuple[LayerParts, torch.Tensor, dict]:  # fmt: skip
    """The layer fitted on the training pixels' sums, and checked on the held-out sample:
    (the layer with its codes' standardization, each territory's data weight, a report with the
    held-out R^2 and the targets' mean and SD). `skip_inits` layer initializations are drawn and
    dropped first: TerriFi's published layer was its seed's second (`terrifi climate
    --skip-inits 1`)."""
    torch.manual_seed(SEED)
    raw = field.codes.detach().float().cpu()
    code_mean, code_scale = raw.mean(0), raw.std(0)
    codes = ((raw - code_mean) / code_scale).to(device)
    train = sums["train"]
    mean = train["first"] / train["weight"]
    scale = (train["second"] / train["weight"] - mean**2).sqrt()
    quadratic = Quadratic(train, mean.to(device), scale.to(device), device)
    regions = torch.zeros(field.territories(), dtype=torch.long)
    for _ in range(skip_inits):
        Layer(codes.shape[1], len(names()), regions, width, GENERAL.regions)
    layer = Layer(codes.shape[1], len(names()), regions, width, GENERAL.regions).to(device)
    optimize(layer, quadratic, codes, log)
    r2 = check(sums["sample"], layer.table(codes), mean, scale, device)
    log(f"climate: held-out R^2 {r2:.4f}")
    own = quadratic.mass.float()
    report = {"held_out_r2": r2, "targets": names(), "targets_mean": mean.float().numpy(),
              "targets_scale": scale.float().numpy()}  # fmt: skip
    parts = LayerParts(layer.requires_grad_(False), code_mean.to(device), code_scale.to(device))
    return parts, own, report


def optimize(layer: Layer, quadratic: Quadratic, codes: torch.Tensor, log) -> None:
    """`STEPS` full-batch Adam steps on the quadratic error (no shrinkage: `GENERAL`)."""
    optimizer = torch.optim.Adam([
        {"params": layer.decoder.parameters(), "lr": LEARNING_RATE},
        {"params": [layer.region_codes, layer.territory_codes], "lr": CODE_LEARNING_RATE},
    ])  # fmt: skip
    everything = torch.arange(len(quadratic.mass), device=codes.device)
    own, region = masses(layer, everything, quadratic.mass.float())
    share, region_share = (own > 0).float(), own / region.clamp_min(1e-12)
    targets = quadratic.right.shape[1]
    for step in range(STEPS):
        values = layer.levels(codes, everything)
        penalty = prior(layer, values, everything, share, region_share, GENERAL.price)
        loss = quadratic.loss(values[2]) * targets + penalty / quadratic.weight
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 1000 == 0 or step == STEPS - 1:
            log(f"climate, step {step}: mean squared error "
                f"{quadratic.loss(values[2]).item():.4f}")  # fmt: skip


@torch.no_grad()
def check(sample: dict, table: torch.Tensor, mean, scale, device: str) -> float:
    """The layer's mean R^2 over the 44 targets on the held-out sample (area-weighted)."""
    territory = sample["territories"].long().to(device)
    a, w = sample["corner_weights"].to(device), sample["weight"].to(device).double()
    y = (sample["targets"].to(device).double() - mean.to(device)) / scale.to(device)
    total = (w[:, None] * (y - (w[:, None] * y).sum(0) / w.sum()) ** 2).sum(0)
    predicted = (a[:, :, None].double() * table.double()[territory]).sum(1)
    return float((1 - (w[:, None] * (y - predicted) ** 2).sum(0) / total).mean())
