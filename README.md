# BM-DQN

Open-source implementation for [*RL with Balanced Reward and Masking Mechanism for Multi-NUMA Virtual Machine Scheduling*](https://doi.org/10.1109/IMCOM64595.2025.10857499) (IMCOM 2025).

## Overview

The scheduler places each incoming VM onto a cluster of dual-NUMA servers (40 CPU cores and 90 GB memory per NUMA node). Requests below 16 GB are placed on a single NUMA node; requests of 16 GB or larger are split evenly across both NUMA nodes of the same server.

BM-DQN combines Double DQN, a dueling value/advantage architecture with shared per-candidate features, NoisyNet exploration, balanced fragmentation-aware rewards, and feasible-action masking.

## Benchmark Results

Mean successful VM creations before the first infeasible request across 818 test windows on Huawei-East-1 (gains relative to `BalanceFit`; 3-seed mean for `BM-DQN`, ablations, and `RandomFit`). Full precision, seed standard deviations, and CPU/MEM utilization are in [`reference/summary.csv`](reference/summary.csv).

| Method | Huawei-East-1 (10 servers) | Huawei-East-1 (5 servers) | Burst 352/4 (10 servers) |
|:---|---:|---:|---:|
| **BM-DQN** | **1,220.33 (+0.89%)** | **627.04 (+0.62%)** | **816.06 (+3.03%)** |
| w/o Mask | 1,217.63 (+0.67%) | 626.75 (+0.57%) | 816.60 (+3.09%) |
| w/o BR | 1,160.20 (-4.08%) | 603.82 (-3.11%) | 745.42 (-5.89%) |
| BalanceFit | 1,209.52 (0.00%) | 623.19 (0.00%) | 792.09 (0.00%) |
| FirstFit | 1,184.86 (-2.04%) | 603.51 (-3.16%) | 778.94 (-1.66%) |
| BestFit | 1,174.77 (-2.87%) | 597.46 (-4.13%) | 768.55 (-2.97%) |
| RandomFit | 1,100.21 (-9.04%) | 592.26 (-4.96%) | 540.76 (-31.73%) |

- **Burst 352/4**: keeps the first 352 creations unchanged, then assigns 64 cores / 128 GB to the first 4 creations in every subsequent block of 352.
- **w/o Mask**: removes action masking from the learning target and checks placements in descending Q-value order at inference.
- **w/o BR**: replaces the balance and fragmentation reward with a constant `+1` per successful placement.

## Quick Start

Requires Python 3.12 and a C++17 compiler (macOS or Linux).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B run.py --smoke --out runs/smoke
```

Download the Huawei-East-1 trace (see [DATA.md](DATA.md)) and run training and evaluation:

```bash
python -B prepare_data.py --download
python -B run.py --out runs/full --jobs 3
```

To use a local CSV, pass `--data path/to/Huawei-East-1.csv`. To re-evaluate saved checkpoints:

```bash
python -B run.py --replay runs/full --out runs/replay
```

## Inference

Pass the remaining `(cores, GB)` for each NUMA node in server order:

```bash
PYTHONPATH=src python -B - <<'PYTHON'
from deploy import choose, load_model

model = load_model("runs/full", seed=11)
free = [[40, 90] for _ in range(20)]
action = choose(model, free, cpu=64, memory=128)
print(action)
PYTHON
```

`choose` returns a zero-based NUMA index, or `-1` if no placement fits. Requests with `memory >= 16` allocate half on `action` and half on `action + 1`.

## Citation & License

See [CITATION.bib](CITATION.bib) for paper and dataset citations. Code is released under the [MIT License](LICENSE); dataset terms are described in [DATA.md](DATA.md).
