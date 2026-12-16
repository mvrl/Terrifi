"""TerriFi's ground layer: outdoor photos predicted from the frozen satellite codes and residual
codes (`terrifi.layers`), with regions and shrinkage for sparse, uneven data:

    ground(t) = H([z_t ; r_region(t) + r_t])

each level's correction shrunk by its photos (price 16), the regions the HEALPix order-6 cells
(`terrifi.fit.regions`). A photo with corners i on the field (the 4 cells around it, their
territories t_i, bilinear weights w_i) is predicted as the field is read: sum_i w_i ground(t_i).

1. **Photos** (`Photos`): their locations, uploaders, scenes, and whether they are usable (an
   embedding and an uploader); the layer is fitted on the usable outdoor ones (natural or urban
   scenes), their CLIP ViT-L/14 embeddings at unit length, standardized over the training photos.
   `HELD_OUT_UPLOADERS` of the uploaders are held out for validation, and every photo carries
   equal weight.
2. **The layer** (`fit_ground`): H (512 wide) and residual codes of `WIDTH` numbers per region
   and per territory, trained together by Adam for `EPOCHS` epochs of `BATCH` photos on the
   weighted squared error plus the shrinkage (`terrifi.fit.layers.prior`).

`mp16_photos` reads MP-16 (the manifest's locations, MP16-Pro's uploaders and scenes) as TerriFi
did. About 3 minutes on one GPU for MP-16's 2.6 million training photos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from terrifi import healpix
from terrifi.fit.layers import SPARSE, Sparsity, masses, prior
from terrifi.layers import Layer, LayerParts

EPOCHS = 32
BATCH = 16384
LEARNING_RATE = 1e-3  # H's
CODE_LEARNING_RATE = 1e-2  # the residual codes'
WIDTH = 64  # residual numbers per region and per territory
INDOOR = 0  # MP16-Pro's S3_Label: 0 indoor, 1 natural, 2 urban; -1 unknown
HELD_OUT_UPLOADERS = 0.05  # fraction of uploaders held out for validation
HELD_OUT_SEED = 20261018
CHUNK = 1 << 16  # photos per step when standardizing and scoring


@dataclass(frozen=True)
class Photos:
    """Photos located on a field; row i is the same photo in every array."""

    author: np.ndarray  # (n,) uploader id
    corners: torch.Tensor  # (n, 4) the territories of the 4 cells around each photo
    weights: torch.Tensor  # (n, 4) their bilinear weights
    targets: torch.Tensor  # (n, d) embeddings at unit length, float16


def mp16_photos(manifest, metadata, usable_rows) -> dict:
    """MP-16 as TerriFi read it: `latlon` (n, 2), `author` (n,; -1 where missing), `scene` (n,),
    and `usable` (n,): an embedding (`usable_rows`, (n,) bool), finite location, an uploader.
    `manifest`: its parquet (id, latitude, longitude); `metadata`: MP16-Pro's CSV (IMG_ID, AUTHOR,
    S3_Label), in the manifest's order."""
    import pandas as pd
    import pyarrow.parquet as pq

    table = pq.read_table(manifest, columns=["id", "latitude", "longitude"]).to_pandas()
    meta = pd.read_csv(metadata, usecols=["IMG_ID", "AUTHOR", "S3_Label"])
    if not (meta.IMG_ID.to_numpy() == table.id.to_numpy()).all():
        raise ValueError(f"{metadata}: rows are not in the order of {manifest}")
    latlon = table[["latitude", "longitude"]].to_numpy(np.float64)
    author = pd.factorize(meta.AUTHOR)[0].astype(np.int32)
    usable = np.asarray(usable_rows) & np.isfinite(latlon).all(1) & (author >= 0)
    scene = meta.S3_Label.fillna(-1).to_numpy().astype(np.int8)
    return {"latlon": latlon, "author": author, "scene": scene, "usable": usable}


def training_rows(table: dict) -> np.ndarray:
    """The photos the layer reads: usable, with a natural or urban scene."""
    return np.flatnonzero(table["usable"] & (table["scene"] > INDOOR))


def locate(field, latlon: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, 4) the territories of the 4 cells around each point (degrees), and (n, 4) their
    bilinear weights, as the field blends there."""
    radians = torch.as_tensor(np.radians(latlon), device=field.labels.device)
    cells, weights = healpix.interpolation(radians[:, 0], radians[:, 1], field.order)
    return field.labels[cells].long(), weights


def load_photos(field, table: dict, embeddings, device: str) -> Photos:
    """The training photos (`training_rows`) located on the field, with their embeddings (row i of
    `embeddings` is the table's row i) at unit length."""
    rows = training_rows(table)
    corners, weights = locate(field, table["latlon"][rows])
    return Photos(author=table["author"][rows], corners=corners.to(device),
                  weights=weights.float().to(device),
                  targets=unit_length(embeddings, rows, device))  # fmt: skip


def unit_length(embeddings, rows: np.ndarray, device: str) -> torch.Tensor:
    """(n, d) float16 rows of `embeddings` scaled to unit length, on the device."""
    out = torch.empty((len(rows), embeddings.shape[1]), dtype=torch.float16, device=device)
    for start in range(0, len(rows), CHUNK * 4):
        part = torch.as_tensor(embeddings[rows[start:start + CHUNK * 4]]).to(device).float()
        out[start:start + len(part)] = (part / part.norm(dim=1, keepdim=True)).half()
    return out


def held_out(author: np.ndarray) -> np.ndarray:
    """(n,) whether each photo's uploader is held out: `HELD_OUT_UPLOADERS` of the uploaders,
    drawn over their sorted ids."""
    uploaders = np.unique(author)
    drawn = np.random.default_rng(HELD_OUT_SEED).random(len(uploaders)) < HELD_OUT_UPLOADERS
    return np.isin(author, uploaders[drawn])


def standardized(targets: torch.Tensor, training: np.ndarray) -> torch.Tensor:
    """The targets standardized per dimension over the training photos (float16)."""
    picked = torch.as_tensor(training, device=targets.device)
    total = torch.zeros(targets.shape[1], dtype=torch.float64, device=targets.device)
    squares = torch.zeros_like(total)
    for chunk in picked.split(CHUNK):
        part = targets[chunk].double()
        total, squares = total + part.sum(0), squares + (part**2).sum(0)
    mean = total / len(training)
    scale = (squares / len(training) - mean**2).sqrt()
    out = torch.empty_like(targets)
    for start in range(0, len(targets), CHUNK):
        out[start:start + CHUNK] = ((targets[start:start + CHUNK] - mean) / scale).half()
    return out


def subset(photos: Photos, rows: np.ndarray, targets: torch.Tensor) -> Photos:
    """The photos `rows`, with `targets` (all photos') at those rows."""
    picked = torch.as_tensor(rows, device=photos.corners.device)
    return Photos(author=photos.author[rows], corners=photos.corners[picked],
                  weights=photos.weights[picked], targets=targets[picked])  # fmt: skip


def train(photos: Photos, codes: torch.Tensor, regions: torch.Tensor, weights: torch.Tensor,  # noqa: PLR0913
          sparsity: Sparsity, log) -> tuple[Layer, torch.Tensor]:  # fmt: skip
    """The layer fitted on the photos (each weighing `weights`), and each territory's photo
    weight."""
    device = codes.device
    layer = Layer(codes.shape[1], photos.targets.shape[1], regions, WIDTH,
                  sparsity.regions).to(device)  # fmt: skip
    optimizer = torch.optim.Adam([
        {"params": layer.decoder.parameters(), "lr": LEARNING_RATE},
        {"params": [layer.region_codes, layer.territory_codes], "lr": CODE_LEARNING_RATE},
    ])  # fmt: skip
    own, region = masses(layer, photos.corners, photos.weights * weights[:, None])
    for epoch in range(EPOCHS):
        total = 0.0
        for batch in torch.randperm(len(weights), device=device).split(BATCH):
            w = weights[batch]
            unique, inverse = torch.unique(photos.corners[batch], return_inverse=True)
            values = layer.levels(codes[unique], unique)
            predicted = torch.einsum("mk,mkd->md", photos.weights[batch], values[2][inverse])
            data = (((predicted - photos.targets[batch].float()) ** 2).sum(1) * w).sum()
            here = torch.zeros(len(unique), device=device).index_add_(
                0, inverse.reshape(-1), (photos.weights[batch] * w[:, None]).reshape(-1))
            share = here / own[unique].clamp_min(1e-12)
            region_share = here / region[unique].clamp_min(1e-12)
            shrinkage = prior(layer, values, unique, share, region_share, sparsity.price)
            loss = (data + shrinkage) / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * float(w.sum())
        log(f"ground, epoch {epoch}: loss {total / float(weights.sum()):.3f}")
    return layer.requires_grad_(False), own


@torch.no_grad()
def held_out_r2(photos: Photos, table: torch.Tensor) -> float:
    """Variance-weighted R^2 of the layer's values (`table`, each territory's) blended at the
    photos against their (standardized) targets."""
    errors = spread = 0.0
    mean = photos.targets.double().mean(0)
    for part in torch.arange(len(photos.targets), device=table.device).split(CHUNK):
        values = table[photos.corners[part]].double()
        predicted = torch.einsum("mk,mkd->md", photos.weights[part].double(), values)
        errors += float(((predicted - photos.targets[part].double()) ** 2).sum())
        spread += float(((photos.targets[part].double() - mean) ** 2).sum())
    return 1 - errors / spread


def fit_ground(field, regions: torch.Tensor, photos: Photos, log,  # noqa: PLR0913
               sparsity: Sparsity = SPARSE) -> tuple[LayerParts, torch.Tensor, dict]:  # fmt: skip
    """The ground layer on the field (its regions), fitted on the photos of all but the held-out
    uploaders, every photo weighing one: (the layer with its satellite codes' standardization,
    each territory's photo weight, a report with the held-out R^2)."""
    device = photos.corners.device
    raw = field.codes.detach().float()
    mean, scale = raw.mean(0), raw.std(0)
    codes = ((raw - mean) / scale).to(device)
    held = held_out(photos.author)
    rows, out = np.flatnonzero(~held), np.flatnonzero(held)
    targets = standardized(photos.targets, rows)
    log(f"ground: {len(rows):,} photos, {len(out):,} held out")
    layer, own = train(subset(photos, rows, targets), codes, regions.to(device),
                       torch.ones(len(rows), device=device), sparsity, log)  # fmt: skip
    report = {"photos": len(rows), "held_out_photos": len(out)}
    if len(out):
        report["held_out_r2"] = held_out_r2(subset(photos, out, targets), layer.table(codes))
        log(f"ground: held-out R^2 {report['held_out_r2']:.4f}")
    return LayerParts(layer, mean.to(device), scale.to(device)), own, report
