# CoordBench Evaluation

Reproduces TerriFi's point-benchmark results on the 52 datasets of [CoordBench](https://huggingface.co/datasets/taylor-geospatial/CoordBench/tree/20a8eb6a3d625c97a749c2384fb04332456df061) using [MIND's](https://github.com/taylor-geospatial/mind/tree/509ad0b5b63d4d6736874f3df505494c3620998a) protocol.

## How it works

Everything that defines the benchmark is imported directly from MIND's pinned repository (`mind.py`): datasets, labels, spatial and random fold assignments, ridge penalties, block-size ladder, and summary aggregation. Only two pieces live here:

- **Adaptive-scale selection (`choice.py`):** MIND's evaluator expects one fixed feature matrix per benchmark. Here, each target chooses among TerriFi's 5 candidate scales (`point`, `20km`, `80km`, `320km`, and their `mean`) using cross-validation on inner training splits of each outer fold (never touching test folds).
- **Batched ridge probe (`probe.py`):** Runs the exact same nested ridge probe as MIND's `torch_probe_score` (verified to `~1e-8` in `tests/test_coordbench.py`), but shares Gram-matrix eigendecompositions across targets at the same coordinates to run much faster across 52 benchmarks × 5 seeds × 5 splits × 5 scales.

*(If you just want adaptive-scale probing on your own point dataset without CoordBench, use `terrifi.scales.AdaptiveScaleRidge` directly.)*

## Setup

```bash
pip install -e ".[benchmarks]" scikit-learn

# Clone MIND's evaluation code (pinned commit)
git clone https://github.com/taylor-geospatial/mind
git -C mind checkout 509ad0b5b63d4d6736874f3df505494c3620998a
export MIND_ROOT=$PWD/mind

# Download CoordBench (pinned revision)
hf download taylor-geospatial/CoordBench --repo-type dataset \
    --revision 20a8eb6a3d625c97a749c2384fb04332456df061 --include "data/*" --local-dir coordbench
export COORDBENCH_ROOT=$PWD/coordbench
```

## Run

```bash
cd benchmarks
python -m coordbench embed   --out runs/terrifi    # pass --model terrifi-plus (or a local .safetensors file)
python -m coordbench score   --out runs/terrifi    # pass --device cuda, or --task K for a job array
python -m coordbench summary --out runs/terrifi    # writes runs/terrifi/summary.md
```

Run `python -m coordbench groups` to list the 39 coordinate groups, or `python -m coordbench tasks` to see the total number of `(group, seed)` scoring jobs for a cluster array.
