"""Fair tuning protocol (plan Sec. 5.1): every tunable method -- proposed and baselines -- gets the
same number of evaluated configurations (`tuning.budget`), evaluated ONLY on the tuning trace
(split 'tune' = splits.tune_days, disjoint from the pilot and test days; falls back to 'pilot' if the config
has no tune_days), tuning seed, ID regime. Configurations are the defaults + random samples from the
method's declared search space. The proposed controllers are tuned with the outer DE disabled
(their tuned values are the fixed parameters of ablation (iii) and the DE warm start).
PPO: each configuration is a full PPO training of `ppo.timesteps_per_config` steps.

Layer-2 checkpointing: progress (finished candidates) is stored atomically after each candidate;
PPO training itself checkpoints every `ckpt_every` x 10k steps.
"""
from __future__ import annotations

import math
import os
import shutil

import numpy as np

from env.factory import build_env
from registry import make_router, parse_method, tunable_space, tuned_params_path
from routers.base import penalized_score, run_loop
from utils.atomic_io import atomic_write_json, read_json
from utils.seeding import derive_seed, seed_everything


def _sample_space(space: dict, rng: np.random.Generator, gamma_bounds=None) -> dict:
    out = {}
    for k, (lo, hi, sc) in space.items():
        if lo == "cbf_lo":
            if gamma_bounds is None:
                continue
            lo, hi = gamma_bounds
        if sc == "log":
            out[k] = float(10 ** rng.uniform(math.log10(lo), math.log10(hi)))
        else:
            out[k] = float(rng.uniform(lo, hi))
    if "horizon_steps" in out:
        out["horizon_steps"] = int(round(out["horizon_steps"]))
    return out


def _evaluate(cfg, method, job, artifacts, params, hours, stop_flag) -> dict | None:
    env = build_env(cfg, job["scenario"], job["workload"], "pilot", job["seed"], "ID",
                    cfg["carbon_noise"]["default_sigma"], max_hours=hours, store_samples=False, record=False)
    router = make_router(method, cfg, job, artifacts, params_override=params, use_tuned=False)
    seed_everything(job["seed"])
    router.reset(env)
    stopped = {"v": False}

    def on_step(e):
        if e.t % 600 == 0 and stop_flag():
            stopped["v"] = True
            return True
        return False

    outer = int(cfg["sim"]["outer_period_s"] / env.dt)
    run_loop(env, router, outer_period_steps=outer, on_step=on_step)
    if stopped["v"]:
        return None
    s = env.summary()
    s["score"] = penalized_score(s, env.g_ref, env.A_min, cfg, cfg["tuning"]["penalty"])
    return s


def run_tune_job(job: dict, cfg: dict, paths: dict, ckpt_every: int, stop_flag) -> str:
    base, _ = parse_method(job["method"])
    tc = cfg["tuning"]
    split = "tune" if "tune_days" in cfg["splits"] else "pilot"
    art = paths["artifacts"]
    out_path = tuned_params_path(art, base, job["scenario"], job["workload"])
    prog_path = out_path.replace(".json", ".progress.json")
    prog = read_json(prog_path, {"evaluated": {}})
    rng = np.random.default_rng(derive_seed(tc["seed"], base, job["scenario"], job["workload"]))
    space = tunable_space(base)

    gamma_bounds = None
    if any(v[0] == "cbf_lo" for v in space.values()):
        from routers.cbf_safety_filter import gamma_bounds_for
        probe = build_env(cfg, job["scenario"], job["workload"], split, tc["seed"], "ID",
                          cfg["carbon_noise"]["default_sigma"], max_hours=1, store_samples=False, record=False)
        gamma_bounds = gamma_bounds_for(probe)

    budget = int(tc["budget"])
    cands = [{}] + [_sample_space(space, rng, gamma_bounds) for _ in range(budget - 1)]
    tjob = {**job, "seed": int(tc["seed"]), "split": split, "regime": "ID"}
    flags_override = {}
    if base in ("PICTAR", "PlainMLP"):
        tjob["method"] = f"{base}-noDE"          # tune fixed parameters; DE is disabled during tuning
    else:
        tjob["method"] = base

    for i, cand in enumerate(cands):
        key = str(i)
        if key in prog["evaluated"]:
            continue
        if base == "PPO":
            from baselines.mlp_mpc_ppo import PPO_DEFAULTS, ppo_model_path, train_ppo

            hyper = {**PPO_DEFAULTS, **cand}
            mpath = ppo_model_path(art, job["scenario"], job["workload"], f"cand{i}")
            cpath = mpath.replace(".zip", "_ckpt.zip")
            st = "done" if os.path.exists(mpath) else train_ppo(
                cfg, job["scenario"], job["workload"], hyper, mpath, cpath, seed=int(tc["seed"]) + i,
                ckpt_every_steps=max(1, ckpt_every) * 10_000, stop_flag=stop_flag, hours=tc.get("hours"))
            if st != "done":
                return "interrupted"
            tjob["ppo_model"] = mpath
            res = _evaluate(cfg, "PPO", tjob, art, hyper, tc.get("hours"), stop_flag)
            cand = hyper
        else:
            res = _evaluate(cfg, tjob["method"], tjob, art, {**cand, **flags_override}, tc.get("hours"), stop_flag)
        if res is None:
            return "interrupted"
        prog["evaluated"][key] = {"params": cand, "score": res["score"],
                                  "summary": {k: res[k] for k in ("gco2_per_req", "sla_violation_rate",
                                                                  "acc_mean", "thermal_violation_rate")}}
        atomic_write_json(prog_path, prog)
        if stop_flag():
            return "interrupted"

    best_i = min(prog["evaluated"], key=lambda k: prog["evaluated"][k]["score"])
    best = prog["evaluated"][best_i]
    if base == "PPO":
        from baselines.mlp_mpc_ppo import ppo_model_path
        shutil.copyfile(ppo_model_path(art, job["scenario"], job["workload"], f"cand{best_i}"),
                        ppo_model_path(art, job["scenario"], job["workload"]))
    atomic_write_json(out_path, {"method": base, "scenario": job["scenario"], "workload": job["workload"],
                                 "budget": budget, "best_index": int(best_i), "best_params": best["params"],
                                 "best_score": best["score"], "all": prog["evaluated"],
                                 "protocol": f"random search, {split} split only, ID regime, tuning seed",
                                 "split": split, "days": cfg["splits"][f"{split}_days"],
                                 "hours": tc.get("hours")})
    return "done"
