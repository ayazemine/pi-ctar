"""Load job result JSONs into a flat pandas DataFrame (one row per job)."""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

SCALAR_METRICS = [
    "gco2_per_req", "gco2_total", "gco2_edge", "gco2_cloud", "gco2_tx", "gco2_ctrl", "acc_mean", "acc_loss",
    "sla_violation_rate", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "thermal_violation_rate",
    "thermal_violation_any_rate", "throttle_time_frac", "decision_us_mean", "decision_us_max",
    "ctrl_time_frac", "outer_s_mean", "edge_share", "energy_ctrl_j", "energy_edge_j", "energy_cloud_j",
    "energy_tx_j", "energy_edge_leak_j", "n_requests", "g_ref", "mean_service_ms", "A_min", "acc_full",
]


def load_results(results_dir: str, with_payload: bool = False) -> tuple[pd.DataFrame, dict]:
    rows, payload = [], {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        job, m = r["job"], r.get("metrics", {})
        row = {k: job.get(k) for k in ("id", "kind", "method", "scenario", "workload", "regime", "sigma", "seed")}
        row["status"] = r.get("status")
        for k in SCALAR_METRICS:
            row[k] = m.get(k)
        row["max_temp_c"] = max(m["max_temp_c"]) if m.get("max_temp_c") else None
        rr = r.get("router", {}) or {}
        row["cbf_infeasible_node_steps"] = rr.get("cbf_infeasible_node_steps")
        rows.append(row)
        if with_payload and ("timeseries" in r or "samples" in r):
            payload[job["id"]] = {"timeseries": r.get("timeseries"), "samples": r.get("samples"), "job": job}
    df = pd.DataFrame(rows)
    for c in SCALAR_METRICS + ["sigma", "seed"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, payload


def paired(df: pd.DataFrame, a: str, b: str, metric: str, keys=("scenario", "workload", "regime", "sigma", "seed")):
    """Inner-join method a vs b on the pairing keys; returns DataFrame with columns metric_a, metric_b."""
    keys = list(keys)
    da = df[df.method == a][keys + [metric]].rename(columns={metric: "a"})
    db = df[df.method == b][keys + [metric]].rename(columns={metric: "b"})
    return da.merge(db, on=keys, how="inner")
