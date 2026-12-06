# Certified Adaptation of Time-Series Foundation Models

Code and data for the paper "Certified Adaptation of Time-Series Foundation Models: Exact Excess-Loss Budgets for Overlapping Forecasts" by Junzhe Jiang and Mingzhe Li.

## Contents

| Path | |
|---|---|
| `src/certificate.py` | Reference NumPy implementation of the exact certificate and the relaxed reserves |
| `src/fast.py` | Numba implementation used in the experiments |
| `src/data.py`, `src/download_usgs.py` | Public benchmarks, pair selection, river discharge records |
| `src/build_panels.py`, `src/build_reference.py` | Forecast issues and reference forecasts (Chronos-2, Chronos-Bolt, Moirai-2) |
| `src/proposals.py`, `src/finetune.py`, `src/merge_finetune.py`, `src/elf.py` | Adaptation proposals, fine-tuned Chronos-2 and ELF online adaptation |
| `src/certify_eval.py`, `src/score_variants.py`, `src/violation_profile.py`, `src/reserve_gap.py`, `src/timing.py` | Controllers and evaluation, including the interval score, the ensemble CRPS and the tolerance sweep |
| `src/analyze_eval.py`, `src/robustness.py`, `src/sweep_summary.py`, `src/bootstrap.py`, `src/supp_tables.py`, `src/figures.py`, `src/motivation.py` | Tables, numbers and figures of the paper |
| `tests/` | Unit tests |
| `data/` | Pair selection, river gauge pairs and the river discharge snapshot |

## Setup

Python 3.13. Install PyTorch 2.11 for your platform (the experiments used CUDA 12.8), then

```
pip install -r requirements.txt
pip install --no-deps "chronos-forecasting @ git+https://github.com/amazon-science/chronos-forecasting@1224fafa91e1ecd6674f5204066b159e40b5e4a1"
pip install --no-deps "uni2ts @ git+https://github.com/SalesforceAIResearch/uni2ts@cfd46d4510ed8896f263116f32928eede05b0a75"
```

Model weights are downloaded from the Hugging Face Hub at fixed revisions:

| Model | Revision |
|---|---|
| `amazon/chronos-2` | `e19c427c73837c00b5e932da5fbfede2929677ce` |
| `amazon/chronos-bolt-small` | `2680039ae7e6bede10e530821b4bb4c7f1e4f517` |
| `Salesforce/moirai-2.0-R-small` | `30f43ff08c8494f4943ae1521e9d4e94a0fbb389` |

## Data

**Public benchmarks.** Place the following files in `data/public/`:

| File | Source |
|---|---|
| `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv` | https://github.com/zhouhaoyi/ETDataset |
| `weather.csv`, `electricity.csv` | https://github.com/thuml/Autoformer |
| `solar_AL.txt` | https://github.com/laiguokun/multivariate-time-series-data (`solar-energy/solar_AL.txt.gz`, decompressed) |

`data/public/pairs.json` holds the selected target and auxiliary channels and the SHA-256 of each file used in the paper. `python src/data.py --out <file>` recomputes the selection.

**River gauges.** `data/river/grids.npz` is the snapshot used in the paper: hourly discharge (USGS parameter 00060) of 148 gauges, the 74 target gauges and their upstream gauges, from 2025-01-01 00:00 to 2026-11-30 23:00 UTC. `data/river/pairs.json` lists the gauge pairs. `python src/download_usgs.py` downloads the same series from the USGS Water Data API into `data/river/grids_usgs.npz`; provisional USGS records can be revised after the snapshot was taken. USGS data are in the public domain.

## Reproduction

```
bash reproduce.sh
```

runs the full pipeline: forecast issues and reference forecasts, proposals, fine-tuning, the evaluation of all controllers, and the analysis. Building the forecast issues, the reference forecasts and fine-tuning use a GPU when available; everything else runs on the CPU. The forecasting, fine-tuning and evaluation steps skip outputs that already exist, so the script can be restarted after an interruption.

Results are written to `results/`, and the tables, macros and figures of the paper to `results/paper/`. The locations can be changed with the environment variables `CERTADAPT_DATA`, `CERTADAPT_RESULTS` and `CERTADAPT_PAPER`.

## Tests

```
python -m pytest tests
```

## License

The code is released under the MIT License (see `LICENSE`). The river discharge records are public-domain data of the U.S. Geological Survey. The public benchmarks and the foundation models are subject to the terms of their original providers.
