# PI-CTAR Source Code

This directory contains the Python implementation of **PI-CTAR** (*Physics-Informed Carbon- and Thermal-Aware Routing*), the calibrated edge–cloud thermal/carbon simulation environment, the ten comparison baselines, the offline MILP/LP Oracles, and the analysis/plotting pipeline.

---

## Code Architecture

```text
code/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies (numpy, scipy, pandas, torch, matplotlib, pyyaml, pynvml)
├── PREREGISTRATION.md                 # Pre-registered confirmatory protocol and SHA-256 hashes
├── configs/
│   ├── calibration.json               # Calibrated RTX 3090 grey-box thermal parameters and CBF margin delta
│   ├── accuracy_profiles.json         # Measured multi-exit ResNet-50 and BERT-base profiles
│   ├── experiments.yaml               # Main evaluation configuration (marginal network energy: 1e-4 kWh/GB)
│   ├── sens_network_attributional.yaml# Sensitivity configuration (attributional network energy: 0.003 kWh/GB)
│   └── smoke.yaml                     # Fast synthetic smoke-test configuration
├── data/
│   └── prepare_data.py                # Data preparation utilities for IEA carbon series and Azure arrival traces
├── env/
│   ├── calibrate_gpu.py               # 1 Hz NVML telemetry logger and two-stage DE / least-squares grey-box fitter
│   ├── profile_accuracy.py            # Multi-exit DNN accuracy, latency, and NVML energy profiler
│   ├── thermal_rc.py                  # Two-node grey-box RC + junction-offset plant, throttling, PUE, network & control energy
│   ├── workload_carbon.py             # Scenario builder, AR(1) carbon forecast noise, and diurnal/OOD ambient profiles
│   └── factory.py                     # Environment instantiation with common random numbers across methods
├── routers/
│   ├── base.py                        # Abstract router interface
│   ├── cbf_safety_filter.py           # Robust discrete-time CBF filter, Proposition 1 (V1-V4) verifier, two-step spill guard
│   ├── pi_ctar.py                     # PI-CTAR online router (sink observer + robust CBF + Lyapunov drift-plus-penalty)
│   └── outer_de_optimizer.py          # Optional 15-min receding-horizon Differential Evolution re-tuning loop (ablation)
├── baselines/
│   ├── simple_routers.py              # Local-Only, Cloud-Only, FLOP-Static, Latency-Greedy, Carbon-Only
│   ├── mlp_mpc_ppo.py                 # Plain-MLP thermal surrogate, Standard receding-horizon MPC, and PPO reinforcement learning
│   ├── sota_carbon_aware.py           # Clover-like and GreenScale-like carbon-aware re-implementations
│   └── offline_oracle_milp.py         # HiGHS LP/MILP offline Oracle and robustness-matched Oracle (T_crit - delta)
├── orchestrator.py                    # Multi-GPU worker pool with two-tier atomic checkpointing (crash/power-loss safe)
├── simulate.py                        # Single-job simulation runner with atomic step/day checkpointing
├── tuning.py                          # Equal-budget random-search hyperparameter tuner on tuning day 4
├── analyze_and_export.py              # Wilcoxon + Holm, Cliff's delta, Friedman/Nemenyi, PDF figures, and LaTeX table generator
└── tools/
    ├── build_paper.sh                 # End-to-end regeneration of paper assets, number macros, and LaTeX PDFs
    ├── organize_paper_assets.py       # Splits exported assets into main text and supplementary material S1-S5
    ├── paper_numbers.py               # Generates every numerical macro in numbers.tex from result files
    ├── delta_sensitivity.py           # Price-of-robustness sweep across CBF margins delta on tuning day 4
    └── prereg_hash.py                 # Computes SHA-256 digests of frozen code, data, and tuned parameter files
```

---

## Installation

Python 3.10+ is recommended. Install dependencies via:

```bash
pip install -r requirements.txt
```

To use the processed traces and telemetry from `../dataset/` directly inside `code/`:

```bash
cp ../dataset/traces/*.csv data/
cp ../dataset/telemetry/*.csv data/
```

---

## Reproducing the Workflow

### 1. Hardware Thermal Calibration & Multi-Exit Profiling (Optional — Pre-calibrated JSONs Included)
If re-calibrating from the collected 1 Hz NVML telemetry CSVs:

```bash
python env/calibrate_gpu.py --fit-only --telemetry-csv data/telemetry_calib_gpu3.csv \
    --ood-telemetry-csv data/telemetry_ood_gpu3.csv --out configs/calibration.json
```

### 2. Running the Confirmatory Hold-Out Evaluation
The orchestrator supports multi-process execution and two-tier atomic checkpointing (interrupting and re-running the exact same command resumes seamlessly with bitwise-identical outputs):

```bash
# Main hold-out evaluation (days 5-7, 10 seeds, marginal network energy)
python orchestrator.py --mode full --proposed PICTAR --gpus 0 --procs-per-gpu 4 --ckpt-every 5

# Sensitivity evaluation (attributional network energy: 0.003 kWh/GB)
python orchestrator.py --mode full --proposed PICTAR --gpus 0 --procs-per-gpu 4 \
    --config configs/sens_network_attributional.yaml
```

### 3. Exporting Statistical Tests, Figures, and LaTeX Tables
```bash
python analyze_and_export.py --runs-dir runs/full --out-dir paper_assets --proposed PICTAR
python tools/organize_paper_assets.py
python tools/paper_numbers.py
```
