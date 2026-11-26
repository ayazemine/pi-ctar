# PI-CTAR Empirical Dataset and Experimental Results

This directory contains all primary data collected and experimental results generated for the **PI-CTAR** study. Third-party raw datasets (such as the 28 GB ImageNet-1k validation archive and the 2.1 GB raw Azure Functions 2019 archive) are excluded; only the empirical GPU measurements, calibrated hardware/DNN profiles, processed simulation traces, and experimental outputs obtained in this work are distributed here.

---

## Directory Layout

```text
dataset/
├── README.md                                  # This documentation file
├── telemetry/
│   ├── telemetry_calib_gpu3.csv               # 1 Hz NVML calibration telemetry from NVIDIA RTX 3090 (1,501 s)
│   └── telemetry_ood_gpu3.csv                 # Separate 1 Hz NVML out-of-distribution validation telemetry (1,500 s)
├── profiles/
│   ├── calibration.json                       # Fitted 2-node grey-box RC + junction-offset parameters and margin delta
│   ├── accuracy_profiles.json                 # Measured accuracy, FLOPs, latency (ms), and energy (J) per exit on RTX 3090
│   ├── cbf_check.json                         # Numerical verification of CBF conditions (V1-V3) and admissible gamma bounds
│   └── cbf_margin_coverage.json               # Empirical coverage of delta = 5.25 K across 1,247 ID and 1,427 OOD windows
├── traces/
│   ├── carbon_fr.csv                          # 2024 hourly direct CO2 intensity for France (8,784 hours, gCO2/kWh)
│   ├── carbon_tr.csv                          # 2024 hourly direct CO2 intensity for Türkiye (8,784 hours, gCO2/kWh)
│   ├── carbon_de.csv                          # 2024 hourly direct CO2 intensity for Germany (8,783 hours, gCO2/kWh)
│   └── workload_trace.csv                     # Scaled request arrival rate series derived from Azure Functions trace
└── results/
    ├── summary_main_holdout.csv               # Complete per-run metrics for all 2,120 pre-registered hold-out runs (marginal net.)
    ├── summary_attributional_network.csv      # Complete per-run metrics for all 2,120 sensitivity runs (attributional net.)
    ├── delta_sensitivity_tuneday.csv          # Price-of-robustness sweep across CBF margins delta on tuning day 4
    ├── safety_thresholds.json                 # Relative carbon reductions across 0%, 0.1%, 1%, and 5% safety thresholds
    ├── friedman_nemenyi.json                  # Omnibus Friedman test and Nemenyi post-hoc critical difference results
    ├── flop_energy_deviation.json             # Spearman correlation and energy deviation of FLOPs vs. net carbon (388,357 reqs)
    ├── paper_numbers.json                     # Traceability map of every number/macro reported in the manuscript
    └── tuned_parameters/                      # Frozen random-search hyperparameter JSONs tuned on day 4 (equal budget = 12)
```

---

## File Descriptions and Schemas

### 1. Real GPU Telemetry (`telemetry/`)
Collected at 1 Hz via NVIDIA Management Library (`pynvml`) on an NVIDIA GeForce RTX 3090 GPU:
- **`telemetry_calib_gpu3.csv`** (97 KB, 1,501 rows): Driven by randomized piecewise-constant utilisation set-points (held for 30–150 s). The first 70% ($N = 1{,}050$ s) is used for fitting and the remaining 30% ($N = 451$ s) for validation.
- **`telemetry_ood_gpu3.csv`** (98 KB, 1,500 rows): Recorded in a separate hardware run featuring distinct set-points and sustained full-load phases to test out-of-distribution (OOD) one-step temperature prediction errors.
- **Columns:**
  - `t_s`: Elapsed timestamp (seconds)
  - `temp_c`: Die temperature ($^\circ\text{C}$)
  - `power_w`: Measured total board power (W)
  - `util`: GPU compute utilisation fraction $\in [0, 1]$
  - `clock_mhz`: Graphics clock frequency (MHz)
  - `rel_freq`: Relative clock frequency $f \in [0, 1]$
  - `t_amb_c`: Assumed room ambient baseline ($25.0\,^\circ\text{C}$)

### 2. Calibrated Hardware and Multi-Exit DNN Profiles (`profiles/`)
- **`calibration.json`**: Identified two-node grey-box parameters for the RTX 3090:
  - $R_{th} = 0.0720\text{ K/W}$, $R_{jc} = 0.0668\text{ K/W}$, $C_{th} = 291.6\text{ J/K}$, $\Delta T_a = 10.1\text{ K}$, $P_{idle} = 28.7\text{ W}$, $p_1 = 521\text{ W}$, $\beta = 1.44$, $\alpha = 1.00\text{ W/K}$, policy limit $T_{crit} = 80.0\,^\circ\text{C}$, hardware slowdown $T_{slowdown} = 95.0\,^\circ\text{C}$, and one-step robustness margin $\delta = 5.25\text{ K}$ (validation one-step RMSE $= 1.41\text{ K}$, open-loop rollout RMSE $= 2.86\text{ K}$).
- **`accuracy_profiles.json`**: Measured on the RTX 3090 GPU (batch size = 32 inputs per request) using the NVML hardware energy counter:
  - **ResNet-50 (ImageNet-1k, 4 exits):** Accuracies `[18.9%, 35.5%, 59.4%, 80.3%]`, latencies `[7.3, 13.0, 19.2, 23.2]` ms, dynamic energies `[2.4, 4.5, 6.5, 7.3]` J, FLOPs `[50, 116, 210, 262]` GFLOPs per batch.
  - **BERT-base (SST-2, exits at layers 3/6/9/12):** Accuracies `[72.9%, 80.5%, 90.1%, 92.4%]`, latencies `[13.2, 26.5, 39.7, 52.6]` ms, dynamic energies `[4.7, 8.6, 12.6, 16.9]` J, FLOPs `[179, 358, 536, 715]` GFLOPs per batch.

### 3. Carbon-Intensity and Workload Traces (`traces/`)
- **`carbon_fr.csv`, `carbon_tr.csv`, `carbon_de.csv`**: Hourly direct operational carbon intensity (`carbon_intensity_gco2_kwh`) for the full year 2024 from the IEA Real-Time Electricity Tracker (France mean: $15\text{ gCO}_2/\text{kWh}$, Türkiye mean: $445\text{ gCO}_2/\text{kWh}$, Germany mean: $277\text{ gCO}_2/\text{kWh}$).
- **`workload_trace.csv`**: Aggregated request arrival rate profile extracted from the public Azure Functions 2019 trace.

### 4. Confirmatory Hold-Out Results (`results/`)
- **`summary_main_holdout.csv`** (2,120 rows) and **`summary_attributional_network.csv`** (2,120 rows): Each row corresponds to one complete 3-day hold-out simulation (days 5–7, $\approx 14.4\times 10^6$ requests per run) for a specific `(method, scenario, workload, regime, sigma, seed)` combination across 10 random seeds (`100`–`109`).
- **Key Columns:** `method`, `scenario` (`edgeFR_cloudTR`, `edgeTR_cloudFR`, `edgeTR_cloudDE`), `workload` (`resnet`, `bert`), `regime` (`ID`, `OOD`), `sigma`, `seed`, `gco2_per_req`, `thermal_violation_rate`, `sla_violation_rate`, `acc_loss`, `latency_p99_ms`, `edge_share`, `decision_us_mean`, `ctrl_time_frac`, `max_temp_c`.
