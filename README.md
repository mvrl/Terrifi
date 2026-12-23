<h1 align="center">TerriFi: Territory Fields of the Earth</h1>

<p align="center">
  <a href="https://mvrl.github.io/Terrifi/"><img src="https://img.shields.io/badge/Website-Interactive%20Demo-2b6cb0?style=flat-square" alt="Website"></a>
  <a href="https://arxiv.org/abs/2612.27792"><img src="https://img.shields.io/badge/arXiv-2612.27792-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://huggingface.co/MVRL/Terrifi"><img src="https://img.shields.io/badge/Hugging%20Face-Models-ffd21e?style=flat-square" alt="Hugging Face"></a>
  <a href="https://github.com/mvrl/US-PolyBench"><img src="https://img.shields.io/badge/GitHub-US--PolyBench-24292f?style=flat-square&logo=github" alt="US-PolyBench"></a>
</p>

**TerriFi** is a compact, modular location encoder for the Earth. It groups neighboring ~3 km cells with similar satellite appearance into semantically coherent **territories**, each storing a short code decoded by a small shared network.

<p align="center">
  <img src="assets/teaser.webp" alt="TerriFi partitions the Earth into 336,742 semantically coherent territories combining satellite imagery, climate, and ground photos." width="78%">
</p>

Key capabilities:
- **Point, disk, and polygon queries:** Compute embeddings at points or exact area averages over disks and arbitrary polygons, fast on CPU without point sampling.
- **Task-adaptive pooling:** Choose the right spatial scale for point tasks, or learn land-type weights to focus polygon averages on relevant areas (such as cities or farmland).
- **Modular layers:** Combine satellite imagery, ground photos, and climate in separate layers without changing earlier ones.
- **Local updates:** Refresh a region when new imagery arrives (for example, after a wildfire) while leaving the rest of the Earth the same.

---

## Install

Requires Python 3.10+:

```bash
pip install git+https://github.com/mvrl/Terrifi.git
```

## Released Models

Both models use the same API and download automatically from Hugging Face on first load:

| | **TerriFi** (`"terrifi"`) | **TerriFi-Plus** (`"terrifi-plus"`) |
|---|---|---|
| **Best for** | Compact general-purpose default | Stronger urban and socioeconomic tasks |
| **Size** | 145 MB | 407 MB |
| **Territories** | 336,742 (uniform) | 985,730 (~3× finer, urban-weighted) |
| **Layers (1,580-d)** | Sentinel-2 (768) + MP-16 photos (768) + CHELSA climate (44) | Same + OpenStreetView-5M street-level photos |
| **Results** | Ahead of MIND+CP, GeoCLIP, and SatCLIP on CoordBench and US-PolyBench | +0.05 R² over TerriFi on socioeconomic CoordBench (`0.387` vs `0.336`) |

---

## Quickstart

```python
import numpy as np
import shapely
import terrifi

model = terrifi.load()                 # TerriFi (145 MB, default)
# model = terrifi.load("terrifi-plus") # TerriFi-Plus (407 MB)
# Optional: terrifi.load(layers=["satellite"], device="cuda", cache=False)

# 1. Points (lat, lon in degrees)
lat, lon = np.array([40.0, -33.9]), np.array([-105.3, 18.4])
values = model.points(lat, lon)                 # (2, 1580)

# 2. Disks and multi-scale queries (pass any custom radii_km)
disk = model.disks(lat, lon, radius_km=80)      # (2, 1580) exact area mean over 80 km disks
scales = model.multiscale(lat, lon)             # dict mapping "point", "20km", "80km", "320km" -> (2, 1580)

# 3. Polygons (Shapely or GeoJSON, lon/lat)
polygons = [shapely.box(-105.5, 39.5, -104.5, 40.5)]
means = model.regions(polygons)                 # (1, 1580) exact area mean
features = model.region_features(polygons)      # (1, 3241) mean, std, quantiles, log area (for tabular/linear models)

# Select a single modality
climate_cols = model.layout.columns("climate")
```

> **Memory:** `cache=True` (default) decodes all territories once on load (~2.1 GB RAM for TerriFi, ~6.2 GB for TerriFi-Plus) for faster queries. Pass `cache=False` to decode on demand with lower memory use.

---

## Capabilities

### Scale-adaptive point probes

Point tasks span local targets (land cover) to broad ones (climate, biomes). `AdaptiveScaleRidge` chooses the best spatial scale for each target (`point`, `20km`, `80km`, `320km`, or their average) using cross-validation on your training data:

```python
from terrifi.scales import AdaptiveScaleRidge

probe = AdaptiveScaleRidge("regression").fit(
    model.multiscale(lat_train, lon_train), y_train   # optional: groups=spatial_blocks for spatial CV
)
y_hat = probe.predict(model.multiscale(lat_test, lon_test))
probe.chosen_  # selected scale per target
```

Pass `"classification"` for classification targets.

### Adaptive integration for polygons

Plain area averaging treats every square kilometer equally, even when a task depends on only part of a region (such as cities for income, or farmland for crop yields). `AdaptiveIntegration` learns a weight for each of TerriFi's 48 land types from your training labels and reweights each polygon accordingly:

<p align="center">
  <img src="assets/adaptive_integration.webp" alt="Adaptive integration reweights territories by land type so a population task around Denver focuses on the city (95%) rather than surrounding mountains and farmland." width="68%">
</p>

```python
from terrifi.integration import AdaptiveIntegration

ai = AdaptiveIntegration(model).fit(train_polygons, y_train)  # optional: groups=spatial_blocks
y_hat = ai.predict(test_polygons)
X_reweighted = ai.transform(test_polygons)                    # reweighted features for any downstream model
ai.weights_                                                   # (48,) learned weight per land type
```

### Local updates

When new satellite imagery arrives (for example, after a wildfire or new construction), `update_cells` updates only the covered cells while keeping the decoder fixed, and `updated_model` carries the ground and climate layers onto the new territories. Everywhere outside the updated region stays the same. New chips are Panopticon embeddings of Sentinel-2 chips, put on the training chips' scale by `standardized` (no acquisition cleaning needed):

```python
import torch
from terrifi import healpix
from terrifi.fit.train import CellConfig
from terrifi.update import standardized, update_cells, updated_model

lat, lon = torch.deg2rad(torch.as_tensor(lat_deg)), torch.deg2rad(torch.as_tensor(lon_deg))
targets = standardized(new_embeddings)  # (n, 768) Panopticon embeddings of the new chips
region = torch.unique(healpix.cell_of(lat, lon, model.satellite.order))
satellite, summary = update_cells(
    model.satellite, lat, lon, targets, region,
    CellConfig(price=0.05), log=print,  # lower price = finer local territories
)
model = updated_model(model, satellite, region)  # queried as before
```

---

## Retraining

Fitting all three layers takes under 10 minutes on one 80 GB GPU (~3 min each for satellite, ground, and climate), plus a one-time ~25 min preprocessing pass over 224M CHELSA climate pixels (cached and reused across runs). Install `pip install -e ".[fit]"`; the 5 steps write each layer into a shared `work/` directory before packing everything into one `.safetensors` file:

```text
raw chips/ ──▶ terrifi clean ──▶ cleaned/chips/ ──▶ terrifi fit ──▶ work/field.safetensors
                                                                          │
                                  MP-16 + CLIP  ──▶ terrifi ground  ──────┤
                                  CHELSA        ──▶ terrifi climate ──────┤
                                                                          ▼
                                                    terrifi assemble ──▶ terrifi.safetensors
```

### 1. Prepare the source data

TerriFi fits pre-extracted embeddings and climate arrays from three public datasets:

| Modality | Source | Expected files |
|---|---|---|
| **Satellite chips** | Major TOM Sentinel-2 chips embedded with Panopticon | `chips/` containing `latlon.npy` `(n, 2)` in deg, `embeddings.npy` `(n, 768)`, `images.npy` `(n,)` Sentinel-2 image IDs, and `cells.npy` `(n,)` Major TOM cell IDs |
| **Ground photos** | MP-16 / MP16-Pro embedded with CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) | Manifest parquet (`id`, `latitude`, `longitude`), MP16-Pro metadata CSV (`IMG_ID`, `AUTHOR`, `S3_Label`), `usable.npy` `(n,)` bool mask, and `embeddings.npy` `(n, 768)` |
| **Climate** | CHELSA 1981–2010 monthly climatologies (11 variables, 30″ land pixels) | `chelsa/` containing `point_to_coord.npy` `(n, 2)` and `01`–`12_monthly_float16_land_only.npy` `(11, n)` |

*(In `chips/`, `images.npy` and `cells.npy` are used by `terrifi clean` to compare nearby same-image vs. different-image chips across cell boundaries and remove seasonal/lighting seams before fitting.)*

### 2. Run the 5 training steps

```bash
pip install -e ".[fit]"

# 1. Clean raw Sentinel-2 chips: reads $TERRIFI_CHIPS -> writes cleaned/chips/
TERRIFI_CHIPS=chips/ terrifi clean cleaned/

# 2. Partition cells into territories and fit the satellite layer (~3 min)
#    Reads cleaned/chips/ -> writes work/field.safetensors
TERRIFI_CHIPS=cleaned/chips terrifi fit work/

# 3. Fit the ground-photo residual layer on frozen territories (~3 min)
#    Writes work/ground.safetensors
terrifi ground work/ \
    --manifest mp16/manifest.parquet \
    --metadata mp16/mp16pro_metadata.csv \
    --usable mp16/usable.npy \
    --embeddings mp16/clip_embeddings.npy

# 4. Fit the climate residual layer (~3 min fit after a one-time ~25 min pixel pass, cached in work/)
#    Writes work/climate.safetensors
terrifi climate work/ --chelsa chelsa/

# 5. Group 48 land types and pack all layers into one model file
terrifi assemble work/ terrifi.safetensors
```

<details>
<summary>Default training hyperparameters</summary>

- **Clean (`terrifi clean`):** Top 32 acquisition directions estimated from nearby cross-cell chip pairs on training chips only; per-image offsets projected and shrunk toward zero.
- **Satellite (`terrifi fit`):** HEALPix order 11 (~3.2 km cells), Ward merge penalty `1.4` (336,742 territories), 64-d codes, 512-wide MLP decoder correction, 24 epochs of Adam.
- **Ground (`terrifi ground`):** 64-d residual codes at each territory and its parent HEALPix order-6 cell with ridge regularization (`16`), 32 epochs of Adam on outdoor photos.
- **Climate (`terrifi climate`):** 44 monthly summary statistics (mean, std, min, max of 11 variables), 8-d residual codes, 3,000 full-batch Adam steps.
- **Assemble (`terrifi assemble`):** Merges territories into 48 land types (penalty `23,000`) and stores the territory map, codes, decoders, land types, and PCA pooling components in one `.safetensors` file.

</details>

---

## Benchmarks

- **CoordBench (52 point tasks):** setup and commands in [`benchmarks/coordbench`](benchmarks/coordbench).
- **US-PolyBench (7 polygon tasks):** setup and commands in [`benchmarks/uspolybench`](benchmarks/uspolybench).

## Citation

```bibtex
@article{qraitem2026terrifi,
  title   = {TerriFi: Territory Fields of the Earth},
  author  = {Qraitem, Maan and Wei, Brian and Cher, Daniel and Xing, Eric and Corley, Isaac and Jacobs, Nathan},
  journal = {arXiv preprint arXiv:2612.27792},
  year    = {2026}
}
```

## License

Code is released under the **MIT License** (`LICENSE`). Pretrained weights inherit their source datasets' terms:
- **TerriFi:** Major TOM Sentinel-2 imagery (Panopticon), MP-16 photos (CLIP), and CHELSA climatologies.
- **TerriFi-Plus:** additionally uses OpenStreetView-5M (**CC BY-SA 4.0**).
