# PI-CTAR Compressed Raw Simulation Outputs

This directory contains the compressed raw per-run JSON payloads (including 1-minute resolution thermal/carbon/accuracy time series, latency histograms, exit share distributions, and per-request sample reservoirs) generated across all pre-registered hold-out and pilot simulations (~1.88 GB uncompressed, compressed to ~101.8 MB via LZMA2 / `.tar.xz` so every archive stays well below GitHub's 100 MB per-file limit).

---

## Archive Contents

| Archive file | Size | Uncompressed runs | Description |
| :--- | :---: | :---: | :--- |
| `runs_main_holdout_part01.tar.xz` | 41.8 MB | 2,120 JSON files (~998 MB) | Main confirmatory hold-out evaluation (days 5–7, 10 seeds `100`–`109`, marginal network energy $10^{-4}\text{ kWh/GB}$). |
| `runs_attributional_network_part01.tar.xz` | 47.8 MB | 1,961 JSON files (~767 MB) | Sensitivity hold-out evaluation (days 5–7, 10 seeds, attributional network energy $0.003\text{ kWh/GB}$), Part 1. |
| `runs_attributional_network_part02.tar.xz` | 7.1 MB | 159 JSON files (~111 MB) | Sensitivity hold-out evaluation (attributional network energy $0.003\text{ kWh/GB}$), Part 2. |

---

## Extraction Instructions

To regenerate all figures, statistical tests, and LaTeX tables directly from these raw simulation outputs without re-running the simulations, extract the archives into the `code/` directory as follows:

```bash
cd ../code
mkdir -p runs/full/results runs_sens_netattr/full/results

tar -xJf ../simulation/runs_main_holdout_part01.tar.xz -C runs/full/results
tar -xJf ../simulation/runs_attributional_network_part01.tar.xz -C runs_sens_netattr/full/results
tar -xJf ../simulation/runs_attributional_network_part02.tar.xz -C runs_sens_netattr/full/results
```

Once extracted, run the export pipeline from `code/`:

```bash
python analyze_and_export.py --runs-dir runs/full --out-dir paper_assets --proposed PICTAR
python analyze_and_export.py --runs-dir runs_sens_netattr/full --out-dir paper_assets/sens_network_attributional \
    --proposed PICTAR --config configs/sens_network_attributional.yaml
python tools/organize_paper_assets.py
python tools/paper_numbers.py
```

---

## Per-Run JSON Payload Schema

Each `<job_id>.json` file contains:
- **`job`**: Configuration metadata (`method`, `scenario`, `workload`, `regime`, `sigma`, `seed`, `split`).
- **`summary`**: Aggregated metrics matching the columns of `../dataset/results/summary_main_holdout.csv` (`gco2_per_req`, `thermal_violation_rate`, `sla_violation_rate`, `acc_loss`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `edge_share`, `exit_share`, `decision_us_mean`, `ctrl_time_frac`, `max_temp_c`, energy/carbon breakdown across edge dynamic/idle/leakage, cloud PUE, network transmission, and controller overhead).
- **`timeseries`**: 1-minute resolution arrays (`t_h`, `ci_edge`, `ci_cloud`, `T` per node, `f` per node, `edge_share`, `acc`, `gco2`, `n_req`).
- **`extra`**: Router-specific diagnostics (final virtual queue states `Q_acc_final`, `Q_sla_final`, CBF rejection counts, admissible $\gamma$ bounds, and tuned hyperparameters).
