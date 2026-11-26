"""Builds an EdgeCloudEnv for a (scenario, workload, split, seed, regime, sigma) job from the configs."""
from __future__ import annotations

import warnings

import numpy as np

from env.thermal_rc import DeviceParams, EdgeCloudEnv, WorkloadInfo
from env.workload_carbon import build_scenario, compute_rate_scale
from utils.config import load_calibration, load_profiles, node_device_keys
from utils.seeding import derive_seed


def nominal_devices(cfg: dict, calib: dict | None = None) -> list[DeviceParams]:
    calib = calib or load_calibration(cfg)
    env_cfg = cfg["edge"]
    return [DeviceParams.from_calibration(k, calib["devices"][k], env_cfg.get("thermal_envelope"),
                                          env_cfg.get("default_throttle"))
            for k in node_device_keys(cfg, calib)]


def workload_info(cfg: dict, profiles: dict, workload: str) -> tuple[WorkloadInfo, dict]:
    wcfg = cfg["workloads"][workload]
    prof = profiles[wcfg["profile"]]
    acc = [float(e["acc"]) for e in prof["exits"]]
    flops = [float(e["flops"]) for e in prof["exits"]]
    if any(a2 < a1 - 1e-9 for a1, a2 in zip(acc, acc[1:])):
        warnings.warn(f"{wcfg['profile']}: exit accuracies are not monotone in exit order")
    acc_full = acc[-1]
    A_min = acc_full - float(cfg["qos"]["a_min_drop"])
    k_static = next(k for k, a in enumerate(acc) if a >= A_min - 1e-12)
    return WorkloadInfo(name=workload, acc=acc, flops=flops, request_bytes=float(wcfg["request_bytes"]),
                        acc_full=acc_full, A_min=A_min, k_static=k_static), prof


def node_profiles(cfg: dict, prof: dict, device_keys: list[str]):
    """Per-node service times [s] / dynamic energies [J] per exit, plus the cloud profile."""
    devs = prof["devices"]
    s_edge, e_edge = [], []
    for key in device_keys:
        if key not in devs:
            raise KeyError(f"accuracy profile has no measurements for device '{key}' "
                           f"(run env/profile_accuracy.py on that device)")
        d = devs[key]
        s_edge.append([x / 1000.0 for x in d["latency_ms"]])
        e = d.get("energy_dyn_j") or d["energy_j"]
        e_edge.append([float(x) for x in e])
    if "cloud" in prof:
        c = prof["cloud"]
        s_cloud = [x / 1000.0 for x in c["latency_ms"]]
        e_cloud = [float(x) for x in c["energy_j"]]
    else:
        dfe = cfg["cloud"]["derive_from_fastest_edge"]
        fastest = min(devs, key=lambda k: devs[k]["latency_ms"][-1])
        d = devs[fastest]
        s_cloud = [x / 1000.0 / dfe["speedup"] for x in d["latency_ms"]]
        e_cloud = [float(x) * dfe["energy_factor"] for x in d["energy_j"]]
    return s_edge, e_edge, s_cloud, e_cloud


def build_env(cfg: dict, scenario: str, workload: str, split: str, seed: int, regime: str,
              sigma: float, max_hours: float | None = None, store_samples: bool | None = None,
              record: bool = True) -> EdgeCloudEnv:
    calib = load_calibration(cfg)
    profiles = load_profiles(cfg)
    nominal = nominal_devices(cfg, calib)
    wl, prof = workload_info(cfg, profiles, workload)
    s_edge, e_edge, s_cloud, e_cloud = node_profiles(cfg, prof, [d.key for d in nominal])
    rate_scale = compute_rate_scale(cfg, s_edge, wl.k_static)
    sc = build_scenario(cfg, scenario, split, seed, regime, sigma, rate_scale, max_hours=max_hours)
    prng = np.random.default_rng(derive_seed(seed, "plant_mismatch"))
    plant = [d.perturbed(prng, float(cfg["sim"]["plant_mismatch"])) for d in nominal]
    if store_samples is None:
        store_samples = seed in cfg["sim"].get("timeseries_seeds", [])
    env = EdgeCloudEnv(nominal=nominal, plant=plant, s_edge=s_edge, e_edge=e_edge, s_cloud=s_cloud,
                       e_cloud=e_cloud, wl=wl, scenario=sc, cfg=cfg, seed=seed, record=record,
                       store_samples=store_samples)
    return env


def rebuild_scenario(cfg: dict, env: EdgeCloudEnv, job: dict):
    """Deterministically rebuild the scenario arrays of a resumed env (not stored in checkpoints)."""
    rate_scale = compute_rate_scale(cfg, env.s_edge, env.wl.k_static)
    return build_scenario(cfg, job["scenario"], job["split"], job["seed"], job["regime"], job["sigma"],
                          rate_scale, max_hours=job.get("hours"))
