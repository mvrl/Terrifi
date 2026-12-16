# US-PolyBench Evaluation

Evaluates TerriFi on [US-PolyBench](https://github.com/mvrl/US-PolyBench) via two `Pooling` plugins:

- `uspolybench:TerriFiRidge` — exact area-pooled region features (saved under method name `terrifi`).
- `uspolybench:TerriFiAdaptive` — adaptive integration over land types (saved under `terrifi-adaptive`).

## Setup

```bash
pip install -e .
pip install git+https://github.com/mvrl/US-PolyBench.git
hf download MVRL/US-PolyBench --repo-type dataset --local-dir us-polybench-data
export US_POLYBENCH_DATA=$PWD/us-polybench-data
```

## Run

Run a single evaluation directly (add `--weights terrifi-plus` or a local `.safetensors` path to evaluate another checkpoint; its results are saved under its own name, such as `terrifi-plus-adaptive`):

```bash
cd benchmarks
us-polybench probe census uspolybench:TerriFiAdaptive --seed 0 --scale 10 --fold 0
```

Or generate all evaluation chunks and run them sequentially (or as a Slurm/cluster job array):

```bash
cd benchmarks
us-polybench plan uspolybench:TerriFiRidge > jobs.txt
us-polybench plan uspolybench:TerriFiAdaptive >> jobs.txt
xargs -L1 us-polybench probe < jobs.txt
us-polybench report terrifi-adaptive terrifi
```
