"""Carbon-intensity trace, carbon forecast noise (+-5/15/25 %), workload trace and ambient/OOD generator.

Standardized input files (produced by data/prepare_data.py):
  carbon CSV  : datetime_utc, carbon_intensity_gco2_kwh [, synthetic]
  workload CSV: datetime_utc (or minute), invocations     [, synthetic]   (per-minute counts)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from utils.config import rel
from utils.seeding import derive_seed


# ---------------------------------------------------------------- loaders
@lru_cache(maxsize=16)
def _load_carbon_cached(path: str) -> tuple[pd.Series, bool]:
    df = pd.read_csv(path)
    if "datetime_utc" not in df or "carbon_intensity_gco2_kwh" not in df:
        raise ValueError(f"{path}: expected columns datetime_utc, carbon_intensity_gco2_kwh "
                         f"(run data/prepare_data.py carbon ...)")
    s = pd.Series(df["carbon_intensity_gco2_kwh"].astype(float).values,
                  index=pd.to_datetime(df["datetime_utc"], utc=True)).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    s = s.resample("1h").mean().interpolate(limit=6, limit_direction="both")
    synthetic = bool("synthetic" in df and df["synthetic"].astype(int).any())
    return s, synthetic


def load_carbon_csv(path: str) -> tuple[pd.Series, bool]:
    return _load_carbon_cached(rel(path))


@lru_cache(maxsize=4)
def _load_workload_cached(path: str) -> tuple[np.ndarray, bool]:
    df = pd.read_csv(path)
    if "invocations" not in df:
        raise ValueError(f"{path}: expected column 'invocations' (per-minute counts)")
    counts = df["invocations"].astype(float).values
    synthetic = bool("synthetic" in df and df["synthetic"].astype(int).any())
    return counts, synthetic


def load_workload_csv(path: str) -> tuple[np.ndarray, bool]:
    return _load_workload_cached(rel(path))


def _first_full_day(s: pd.Series) -> pd.Timestamp:
    t0 = s.index[0]
    day0 = t0.normalize()
    return day0 if t0 == day0 else day0 + pd.Timedelta(days=1)


def assert_disjoint_splits(cfg: dict) -> None:
    sp = cfg["splits"]
    names = [k for k in ("pilot_days", "test_days", "tune_days", "holdout_days") if k in sp]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(sp[a]) & set(sp[b])
            if inter:
                raise ValueError(f"data-leakage rule violated: {a} and {b} overlap on {sorted(inter)}")


# ---------------------------------------------------------------- scenario container
@dataclass
class ScenarioData:
    dt: float
    ci_edge_true: np.ndarray
    ci_cloud_true: np.ndarray
    ci_edge_obs: np.ndarray
    ci_cloud_obs: np.ndarray
    rate: np.ndarray            # expected arrivals per second (requests/s)
    t_amb: np.ndarray           # ambient temperature [degC]
    hour0: float                # UTC hour of day at step 0
    sigma: float                # carbon forecast / estimation noise level
    seed: int
    synthetic: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.rate)

    def hour_of_day(self, t: int) -> float:
        return (self.hour0 + t * self.dt / 3600.0) % 24.0

    def forecast(self, t: int, horizon_steps: int) -> "ScenarioData":
        """Noisy carbon forecast + persistence workload forecast issued at step t.

        Multiplicative Gaussian error with std sigma per forecast hour (deterministic per
        issue-hour and seed). Workload: persistence of the last 15 min average (causal).
        """
        sph = max(1, int(round(3600.0 / self.dt)))
        idx = np.arange(t, t + horizon_steps)
        idx = np.minimum(idx, self.n_steps - 1)
        h0 = t // sph
        lead = idx // sph - h0
        rng = np.random.default_rng(derive_seed(self.seed, "forecast", int(h0)))
        n_lead = int(lead.max()) + 1
        ze, zc = rng.standard_normal(n_lead), rng.standard_normal(n_lead)
        fe = np.maximum(0.05, 1.0 + self.sigma * ze[lead])
        fc = np.maximum(0.05, 1.0 + self.sigma * zc[lead])
        ci_e = self.ci_edge_true[idx] * fe
        ci_c = self.ci_cloud_true[idx] * fc
        lo = max(0, t - int(900 / self.dt))
        r_now = float(self.rate[lo:t].mean()) if t > lo else float(self.rate[t])
        rate = np.full(horizon_steps, r_now)
        return ScenarioData(dt=self.dt, ci_edge_true=ci_e, ci_cloud_true=ci_c, ci_edge_obs=ci_e,
                            ci_cloud_obs=ci_c, rate=rate, t_amb=self.t_amb[idx].copy(),
                            hour0=self.hour_of_day(t), sigma=0.0, seed=self.seed,
                            synthetic=self.synthetic, meta={"forecast_of_step": t})


# ---------------------------------------------------------------- builders
def _ar1_hourly(n_hours: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = np.zeros(n_hours)
    if sigma <= 0 or n_hours == 0:
        return e
    e[0] = sigma * rng.standard_normal()
    s = math.sqrt(max(0.0, 1.0 - rho * rho)) * sigma
    for h in range(1, n_hours):
        e[h] = rho * e[h - 1] + s * rng.standard_normal()
    return e


def _hourly_days(s: pd.Series, start: pd.Timestamp, days: list[int], path: str) -> np.ndarray:
    out = []
    for d in days:
        a = start + pd.Timedelta(days=d)
        seg = s[a: a + pd.Timedelta(hours=23)]
        if len(seg) != 24 or seg.isna().any():
            raise ValueError(f"{path}: day index {d} ({a.date()}) is incomplete in the carbon trace")
        out.append(seg.values)
    return np.concatenate(out)


def compute_rate_scale(cfg: dict, s_edge: list[list[float]], k_static: int) -> float:
    """Scale factor (requests/s per trace invocation/s) s.t. the peak rate needs
    `target_peak_edge_util` x the aggregate edge capacity at the static exit."""
    counts, _ = load_workload_csv(cfg["paths"]["workload_trace"])
    ws = cfg["workload_scaling"]
    peak = float(np.quantile(counts / 60.0, ws["peak_quantile"]))
    capacity = sum(1.0 / row[k_static] for row in s_edge)          # requests/s at 100 % utilisation
    return ws["target_peak_edge_util"] * capacity / max(peak, 1e-9)


def build_scenario(cfg: dict, scenario_name: str, split: str, seed: int, regime: str, sigma: float,
                   rate_scale: float, max_hours: float | None = None) -> ScenarioData:
    sc = cfg["scenarios"][scenario_name]
    p_e = cfg["paths"]["carbon"][sc["edge_region"]]
    p_c = cfg["paths"]["carbon"][sc["cloud_region"]]
    ce, syn_e = load_carbon_csv(p_e)
    cc, syn_c = load_carbon_csv(p_c)
    counts, syn_w = load_workload_csv(cfg["paths"]["workload_trace"])
    synthetic = syn_e or syn_c or syn_w
    if synthetic and not cfg["sim"].get("allow_synthetic_data", False):
        raise RuntimeError("synthetic data detected but sim.allow_synthetic_data is false "
                           "(synthetic traces are for smoke tests only)")
    assert_disjoint_splits(cfg)
    days = list(cfg["splits"][f"{split}_days"])
    start = max(_first_full_day(ce), _first_full_day(cc))
    hourly_e = _hourly_days(ce, start, days, p_e)
    hourly_c = _hourly_days(cc, start, days, p_c)

    dt = float(cfg["sim"]["dt_s"])
    sph = int(round(3600.0 / dt))
    spm = int(round(60.0 / dt))
    n_steps = sph * 24 * len(days)

    # workload: per-minute counts of the same day indices (trace days are indexed independently)
    mins = []
    for d in days:
        seg = counts[d * 1440:(d + 1) * 1440]
        if len(seg) != 1440:
            raise ValueError(f"workload trace has no complete day index {d}")
        mins.append(seg)
    per_min = np.concatenate(mins) / 60.0 * rate_scale
    rate = np.repeat(per_min, spm)[:n_steps]

    rng = np.random.default_rng(derive_seed(seed, "carbon_noise", scenario_name, split))
    nh = 24 * len(days)
    cn = cfg["carbon_noise"]
    if cn.get("apply_to_realtime", True):
        ee = _ar1_hourly(nh, sigma, cn["ar_rho"], rng)
        ec = _ar1_hourly(nh, sigma, cn["ar_rho"], rng)
    else:
        ee = ec = np.zeros(nh)
    ci_e_true = np.repeat(hourly_e, sph)
    ci_c_true = np.repeat(hourly_c, sph)
    ci_e_obs = np.repeat(hourly_e * np.maximum(0.05, 1 + ee), sph)
    ci_c_obs = np.repeat(hourly_c * np.maximum(0.05, 1 + ec), sph)

    amb = cfg["ambient"]
    hours = (np.arange(n_steps) * dt / 3600.0) % 24.0
    t_amb = amb["base_c"] + amb["diurnal_amp_c"] * np.cos(2 * np.pi * (hours - amb["peak_hour_utc"]) / 24.0)
    if regime.upper() == "OOD":
        t_amb = t_amb + amb["ood_offset_c"]

    # optional window [start_hour, start_hour + max_hours) of the split (smoke tests: cover the peak)
    start_hour = float(cfg["sim"].get("start_hour", 0) or 0)
    if max_hours is not None or start_hour > 0:
        s0 = int(start_hour * sph)
        s1 = n_steps if max_hours is None else min(n_steps, s0 + int(max_hours * sph))
        if s0 >= s1:
            raise ValueError(f"sim.start_hour={start_hour} leaves no steps in the {split} split")
        ci_e_true, ci_c_true, ci_e_obs, ci_c_obs, rate, t_amb = (
            a[s0:s1] for a in (ci_e_true, ci_c_true, ci_e_obs, ci_c_obs, rate, t_amb))

    return ScenarioData(dt=dt, ci_edge_true=ci_e_true, ci_cloud_true=ci_c_true, ci_edge_obs=ci_e_obs,
                        ci_cloud_obs=ci_c_obs, rate=rate, t_amb=t_amb, hour0=start_hour % 24.0, sigma=sigma, seed=seed,
                        synthetic=synthetic,
                        meta={"scenario": scenario_name, "split": split, "days": days, "regime": regime,
                              "start_utc": str(start), "rate_scale": rate_scale})


def static_mean_ci(cfg: dict, region: str) -> float:
    """Long-run average CI of a region (used by the FLOP-Static baseline as its static factor)."""
    s, _ = load_carbon_csv(cfg["paths"]["carbon"][region])
    return float(s.mean())
