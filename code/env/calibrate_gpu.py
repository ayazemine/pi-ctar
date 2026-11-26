"""Real-hardware calibration: pynvml/psutil telemetry under a step-load profile + DE fit of the
leakage-aware RC model.  Also collects separate real OOD telemetry (--collect-only).

    python env/calibrate_gpu.py --gpu 0 --duration-min 25 --out configs/calibration.json
    python env/calibrate_gpu.py --gpu 0 --collect-only --regime ood --duration-min 25 --out data/telemetry_ood_gpu0.csv
    python env/calibrate_gpu.py --fit-only --telemetry-csv data/jetson.csv --device-name jetson_orin --out configs/calibration.json

Model fitted (all parameters jointly by Differential Evolution):
    measured total power   P = p0 + p1 u f^beta + alpha (T - T_amb)
    thermal (total power)  C_th dT/dt = P - (T - T_amb)/R_th     (open-loop rollout driven by measured P)
The first (1 - val_frac) of the trace is used for fitting, the rest for validation; the robust CBF
margin delta = max one-step temperature error of the full model on the validation part (V3).

Telemetry CSV columns: t_s, temp_c, power_w, util, sm_clock_mhz, sm_clock_max_mhz, t_amb_c, level, fan_pct, cpu_pct
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.atomic_io import atomic_write_json, read_json  # noqa: E402
from utils.config import rel  # noqa: E402

COLS = ["t_s", "temp_c", "power_w", "util", "sm_clock_mhz", "sm_clock_max_mhz", "t_amb_c", "level", "fan_pct", "cpu_pct",
        "nbr_power_w", "nbr_temp_max_c"]   # other GPUs in the chassis (diagnostic: they heat this GPU's inlet air)


# ================================================================ model utilities (also used by analysis)
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).dropna(subset=["t_s", "temp_c", "power_w"]).sort_values("t_s").reset_index(drop=True)
    if df["util"].max() > 1.5:
        df["util"] = df["util"] / 100.0
    df["f"] = (df["sm_clock_mhz"] / df["sm_clock_max_mhz"]).clip(0.05, 1.0)
    return df


def simulate_rc(p: dict, df: pd.DataFrame, T0: float | None = None) -> np.ndarray:
    """Open-loop rollout of the junction-offset RC model driven by the measured total power P
    (exact discretisation per sample): sink C dT_s/dt = P - (T_s - T_a')/R_th, die T = T_s + R_jc P.
    With leakage P = P_dyn + alpha (T_s - T_a') this is identical to the simulator's form with
    g_eff = 1/R_th - alpha driven by P_dyn. R_jc = T_amb_offset = 0 is the plan's first-order model."""
    R, C = p["R_th"], p["C_th"]
    rjc = p.get("R_jc", 0.0)
    t = df["t_s"].values
    P = df["power_w"].values
    Ta = df["t_amb_c"].values + p.get("T_amb_offset", 0.0)
    S = np.empty(len(df))
    T0 = df["temp_c"].values[0] if T0 is None else T0
    S[0] = T0 - rjc * P[0]
    for i in range(1, len(df)):
        dt = t[i] - t[i - 1]
        e = math.exp(-dt / (R * C))
        S[i] = Ta[i - 1] + (S[i - 1] - Ta[i - 1]) * e + P[i - 1] * R * (1 - e)
    return S + rjc * P


def power_model(p: dict, df: pd.DataFrame, T: np.ndarray | None = None) -> np.ndarray:
    T = df["temp_c"].values if T is None else T
    Ta = df["t_amb_c"].values + p.get("T_amb_offset", 0.0)
    S = T - p.get("R_jc", 0.0) * df["power_w"].values          # sink temperature drives leakage
    return p["P_idle"] + p["p1"] * df["util"].values * df["f"].values ** p["beta"] + p["alpha"] * np.maximum(0, S - Ta)


def one_step_errors(p: dict, df: pd.DataFrame, step_s: float | None = None) -> np.ndarray:
    """Prediction error of the *controller's* model over one controller step: the sink state is
    reconstructed from the measured die temperature and the previous step's mean power, the step's
    power is piecewise constant (window mean, as in the router). The step's power is the *measured*
    one, i.e. delta covers the thermal-model error; the energy-profile error is reported separately."""
    R, C = p["R_th"], p["C_th"]
    rjc = p.get("R_jc", 0.0)
    T, t = df["temp_c"].values, df["t_s"].values
    Ta = df["t_amb_c"].values + p.get("T_amb_offset", 0.0)
    P = df["power_w"].values
    k = 1
    if step_s:
        k = max(1, int(round(step_s / float(np.median(np.diff(t))))))
    # A controller changes the load only at step boundaries, the load generator at random instants.
    # Windows whose set-point changes *inside* the previous or the coming step are therefore not
    # representative and are skipped (a change exactly at the boundary is kept).
    lvl = df["level"].values if "level" in df else None
    err = []
    for i in range(k, len(df) - k):
        if lvl is not None and (np.ptp(lvl[i - k + 1:i + 1]) > 0 or np.ptp(lvl[i + 1:i + k + 1]) > 0):
            continue
        ta = Ta[i:i + k].mean()
        S0 = T[i] - rjc * P[i - k + 1:i + 1].mean()
        Pm = P[i + 1:i + k + 1].mean()
        rho = math.exp(-(t[i + k] - t[i]) / (R * C))
        Tn = ta + rho * (S0 - ta) + ((1 - rho) * R + rjc) * Pm
        err.append(T[i + k] - Tn)
    return np.asarray(err)


def fit(df: pd.DataFrame, val_frac: float, seed: int, maxiter: int = 200,
        step_s: float | None = None, junction: bool = True, alpha_max: float = 1.0) -> tuple[dict, dict]:
    """Two-stage fit. (1) thermal: R_th, C_th (+ R_jc, T_amb_offset) by DE on the open-loop rollout plus
    the controller-step prediction error, driven by the measured power (leakage is part of it, so the
    thermal stage does not depend on the power model). (2) power: P_idle, p1, beta, alpha by bounded
    least squares on the measured power given the fitted sink temperature. A joint fit lets alpha absorb
    the load generator's non-linear power-vs-utilisation curve (alpha ran into its bound on an RTX 3090)."""
    from scipy.optimize import differential_evolution, least_squares

    n_tr = int(len(df) * (1 - val_frac))
    tr, va = df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)
    sT = float(tr["temp_c"].std() + 1e-3)
    th_names = ["R_th", "C_th", "R_jc", "T_amb_offset"]
    th_bounds = [(0.005, 2.0), (5.0, 50000.0), (0.0, 0.3 if junction else 1e-9),
                 (-5.0, 30.0) if junction else (0.0, 1e-9)]

    def th_loss(x):
        p = dict(zip(th_names, x))
        eT = np.sqrt(np.mean((simulate_rc(p, tr) - tr["temp_c"].values) ** 2)) / sT
        e1 = one_step_errors(p, tr, step_s)
        return eT + (np.sqrt(np.mean(e1 ** 2)) / sT if len(e1) else 0.0)

    res = differential_evolution(th_loss, th_bounds, seed=seed, maxiter=maxiter, popsize=20, tol=1e-7, polish=True)
    p = dict(zip(th_names, res.x))

    pmax = float(tr["power_w"].max())
    pw_names = ["P_idle", "p1", "beta", "alpha"]
    amax = min(alpha_max, 0.98 / p["R_th"])

    def pw_res(x):
        return power_model({**p, **dict(zip(pw_names, x))}, tr) - tr["power_w"].values

    r2 = least_squares(pw_res, [float(tr["power_w"].min()), pmax, 1.5, 0.1 * amax],
                       bounds=([0.0, 0.0, 0.5, 0.0], [max(1.0, pmax), 2.0 * pmax, 4.0, amax]))
    p.update(dict(zip(pw_names, r2.x)))

    T_va = simulate_rc(p, va)
    err1 = one_step_errors(p, va, step_s)
    a1 = np.abs(err1)
    stats_ = {"fit_loss": float(res.fun), "fit_rmse_T_train": float(np.sqrt(np.mean((simulate_rc(p, tr) - tr["temp_c"]) ** 2))),
              "fit_rmse_T_val": float(np.sqrt(np.mean((T_va - va["temp_c"].values) ** 2))),
              "fit_rmse_P_val": float(np.sqrt(np.mean((power_model(p, va) - va["power_w"].values) ** 2))),
              "delta_c": float(a1.max()) if len(a1) else float("nan"),
              "delta_p99": float(np.percentile(a1, 99)) if len(a1) else float("nan"),
              "one_step_rmse_val": float(np.sqrt(np.mean(err1 ** 2))) if len(err1) else float("nan"),
              "alpha_R": float(p["alpha"] * p["R_th"]), "delta_step_s": float(step_s or 0.0), "n_train": int(len(tr)),
              "n_val": int(len(va)), "val_frac": val_frac, "thermal_model": "rc_junction" if junction else "rc1"}
    return {k: float(v) for k, v in p.items()}, stats_


def fit_throttle(df: pd.DataFrame, T_thr: float) -> dict:
    """Fit f = f_min + (1-f_min) exp(-k (T - T_thr)) on high-load samples above T_thr, if observed."""
    hot = df[(df["temp_c"] > T_thr) & (df["util"] > 0.8)]
    if len(hot) < 30 or hot["f"].min() > 0.97:
        return {"throttle_observed": False}
    from scipy.optimize import curve_fit

    def fn(T, fmin, k):
        return fmin + (1 - fmin) * np.exp(-k * (T - T_thr))

    try:
        (fmin, k), _ = curve_fit(fn, hot["temp_c"].values, hot["f"].values, p0=(0.6, 0.15),
                                 bounds=([0.1, 1e-3], [1.0, 5.0]))
        return {"throttle_observed": True, "f_min": float(fmin), "k_throttle": float(k)}
    except Exception:
        return {"throttle_observed": False}


# ================================================================ data collection
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_schedule(duration_s: float, regime: str, seed: int) -> list[tuple[float, float]]:
    """Piecewise-constant utilisation set-points (PRBS-like). OOD uses a different seed, levels
    and long sustained full-load holds so that it leaves the calibration operating range."""
    rng = np.random.default_rng(seed + (1000 if regime == "ood" else 0))
    if regime == "ood":
        levels, dur = [0.0, 0.5, 0.9, 1.0, 1.0], (60, 300)
    else:
        levels, dur = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], (30, 150)
    sched, t = [], 0.0
    while t < duration_s:
        d = float(rng.uniform(*dur))
        sched.append((t, float(rng.choice(levels))))
        t += d
    return sched


def collect(gpu: int, duration_s: float, regime: str, t_amb: float, out_csv: str, seed: int,
            sample_hz: float, power_limit_w: float | None) -> dict:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import psutil
    import pynvml
    import torch

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    name = pynvml.nvmlDeviceGetName(h)
    name = name.decode() if isinstance(name, bytes) else name
    info = {"gpu_index": gpu, "name": name, "key": _slug(name)}
    try:
        info["T_slowdown"] = float(pynvml.nvmlDeviceGetTemperatureThreshold(h, pynvml.NVML_TEMPERATURE_THRESHOLD_SLOWDOWN))
    except pynvml.NVMLError:
        info["T_slowdown"] = None
    clk_max = float(pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM))
    nbrs = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount()) if i != gpu]
    limit0 = None
    if power_limit_w is not None:
        try:
            limit0 = pynvml.nvmlDeviceGetPowerManagementLimit(h)
            pynvml.nvmlDeviceSetPowerManagementLimit(h, int(power_limit_w * 1000))
            info["power_limit_w"] = power_limit_w
        except pynvml.NVMLError as e:
            print(f"[WARN] could not set power limit ({e}); needs admin/root", flush=True)

    sched = load_schedule(duration_s, regime, seed)
    state = {"level": 0.0, "stop": False}
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(COLS)
    t_start = time.time()

    def logger():
        period = 1.0 / sample_hz
        nxt = time.time()
        while not state["stop"]:
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                ut = pynvml.nvmlDeviceGetUtilizationRates(h).gpu / 100.0
                clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                try:
                    fan = pynvml.nvmlDeviceGetFanSpeed(h)
                except pynvml.NVMLError:
                    fan = ""
                nb_p = sum(pynvml.nvmlDeviceGetPowerUsage(x) for x in nbrs) / 1000.0 if nbrs else ""
                nb_t = max(pynvml.nvmlDeviceGetTemperature(x, pynvml.NVML_TEMPERATURE_GPU) for x in nbrs) if nbrs else ""
                w.writerow([round(time.time() - t_start, 3), temp, pw, ut, clk, clk_max, t_amb, state["level"],
                            fan, psutil.cpu_percent(interval=None), nb_p, nb_t])
                f.flush()                      # crash-safe: every row is on disk
            except pynvml.NVMLError as e:
                print(f"[WARN] NVML read failed: {e}", flush=True)
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))

    th = threading.Thread(target=logger, daemon=True)
    th.start()
    dev = torch.device("cuda:0")
    a = torch.randn(4096, 4096, device=dev)
    b = torch.randn(4096, 4096, device=dev)
    window = 0.1
    try:
        si = 0
        while True:
            el = time.time() - t_start
            if el >= duration_s:
                break
            while si + 1 < len(sched) and sched[si + 1][0] <= el:
                si += 1
            lvl = sched[si][1]
            state["level"] = lvl
            t0 = time.time()
            while time.time() - t0 < lvl * window:          # busy part of the duty cycle
                torch.mm(a, b)
                torch.cuda.synchronize()
            rest = window - (time.time() - t0)
            if rest > 0:
                time.sleep(rest)
            if int(el) % 60 == 0 and el - int(el) < window:
                print(f"[collect] {el / 60:5.1f}/{duration_s / 60:.0f} min level={lvl:.1f}", flush=True)
    except KeyboardInterrupt:
        print("[collect] interrupted -- partial telemetry kept (use --fit-only on it)", flush=True)
    finally:
        state["stop"] = True
        th.join(timeout=5)
        f.close()
        if limit0 is not None:                         # shared machine: never leave a changed power limit behind
            try:
                pynvml.nvmlDeviceSetPowerManagementLimit(h, limit0)
            except pynvml.NVMLError as e:
                print(f"[WARN] could not restore power limit {limit0 / 1000:.0f} W ({e})", flush=True)
        pynvml.nvmlShutdown()
    return info


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--duration-min", type=float, default=25)
    ap.add_argument("--out", required=True, help="calibration JSON (fit) or telemetry CSV (--collect-only)")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--regime", choices=["calib", "ood"], default="calib")
    ap.add_argument("--t-amb", type=float, default=25.0, help="measured room / inlet temperature [degC]")
    ap.add_argument("--sample-hz", type=float, default=1.0)
    ap.add_argument("--power-limit", type=float, default=None, help="W (OOD regime, needs admin)")
    ap.add_argument("--t-crit", type=float, default=None, help="policy T_crit [degC]")
    ap.add_argument("--t-crit-margin", type=float, default=8.0, help="T_crit = slowdown - margin")
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--telemetry-csv", default=None)
    ap.add_argument("--device-name", default=None)
    ap.add_argument("--t-slowdown", type=float, default=None, help="for --fit-only devices without NVML")
    ap.add_argument("--ctrl-step-s", type=float, default=None,
                    help="CBF/controller step for the robust margin delta (default: sim.dt_s of --config)")
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--first-order", action="store_true",
                    help="plan's original single-node RC (no junction offset, no ambient offset)")
    ap.add_argument("--ood-telemetry-csv", default=None,
                    help="--fit-only: separately collected real OOD telemetry (gate A) for devices without gpu_index")
    args = ap.parse_args()

    if args.collect_only:
        info = collect(args.gpu, args.duration_min * 60, args.regime, args.t_amb, rel(args.out), args.seed,
                       args.sample_hz, args.power_limit)
        print(f"[OK] {args.regime} telemetry of {info['name']} written to {args.out}")
        return

    if args.fit_only:
        if not args.telemetry_csv or not args.device_name:
            raise SystemExit("--fit-only needs --telemetry-csv and --device-name")
        csv_path = args.telemetry_csv
        info = {"gpu_index": None, "name": args.device_name, "key": _slug(args.device_name),
                "T_slowdown": args.t_slowdown}
    else:
        csv_path = f"data/telemetry_calib_gpu{args.gpu}.csv"
        info = collect(args.gpu, args.duration_min * 60, "calib", args.t_amb, rel(csv_path), args.seed,
                       args.sample_hz, None)

    df = load_csv(rel(csv_path))
    step_s = args.ctrl_step_s
    if step_s is None:
        from utils.config import load_config
        step_s = float(load_config(args.config)["sim"]["dt_s"])
    params, st = fit(df, args.val_frac, args.seed, step_s=step_s, junction=not args.first_order)
    T_slow = info.get("T_slowdown") or args.t_slowdown
    if T_slow is None:
        T_slow = float(df["temp_c"].max()) + 10.0
        print(f"[WARN] slowdown temperature unknown; using {T_slow:.1f} degC (pass --t-slowdown)")
    T_crit = T_slow - args.t_crit_margin
    if args.t_crit is not None:
        T_crit = min(T_crit, args.t_crit)
    thr = fit_throttle(df, T_slow)
    entry = {**params, **st, **thr, "T_slowdown": T_slow, "T_throttle": T_slow, "T_crit": T_crit,
             "T_amb_calib": float(df["t_amb_c"].mean()), "gpu_index": info["gpu_index"], "name": info["name"],
             "telemetry_csv": csv_path, "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.ood_telemetry_csv:
        entry["ood_telemetry_csv"] = args.ood_telemetry_csv
    if not st["alpha_R"] < 1:
        print("[WARN] alpha*R_th >= 1: assumption V1 violated")
    out = read_json(rel(args.out), {}) or {}
    if out.get("placeholder"):
        out = {}
    out.setdefault("devices", {})
    if info["key"] in out["devices"] and out["devices"][info["key"]].get("gpu_index") not in (None, info["gpu_index"]):
        print(f"[WARN] device type '{info['key']}' already calibrated on another GPU: same type -> homogeneous")
    out["devices"][info["key"]] = entry
    out["placeholder"] = False
    atomic_write_json(rel(args.out), out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T_sim = simulate_rc(params, df)
    tm = (df["t_s"] - df["t_s"].iloc[0]) / 60
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(tm, df["temp_c"], label="measured")
    ax[0].plot(tm, T_sim, "--", label="RC + leakage fit")
    ax[0].axvline(tm.iloc[int(len(df) * (1 - args.val_frac))], color="gray", ls=":")
    ax[0].set_ylabel("T (degC)")
    ax[0].legend()
    ax[1].plot(tm, df["power_w"], label="measured")
    ax[1].plot(tm, power_model(params, df), "--", label="power model")
    ax[1].set_ylabel("P (W)")
    ax[1].set_xlabel("min")
    ax[1].legend()
    fig.suptitle(f"{info['key']}: val RMSE T={st['fit_rmse_T_val']:.2f} K, delta={st['delta_c']:.2f} K, aR={st['alpha_R']:.3f}")
    fig.tight_layout()
    fig.savefig(rel(f"configs/calib_validation_{info['key']}.pdf"))
    print(f"[OK] {info['key']}: {params} | {st}")


if __name__ == "__main__":
    main()
