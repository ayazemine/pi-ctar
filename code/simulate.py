"""Job executor (runs inside an isolated GPU worker process).

Job kinds: 'surrogate' (train PI / MLP surrogate + real-OOD evaluation), 'tune' (fair tuning),
'sim' (closed-loop simulation of one method), 'oracle' (offline MILP lower bound).

Checkpoint layer 1 (job ledger): result JSON written atomically to job['done_path'].
Checkpoint layer 2 (in-process): env + router + RNG states saved atomically every `ckpt_every`
simulated hours and on SIGINT/SIGTERM; re-running the same command resumes with [RESUME].
"""
from __future__ import annotations

import os
import platform
import time
import traceback

from utils.atomic_io import atomic_torch_save, atomic_write_json, torch_load
from utils.seeding import capture_rng_state, restore_rng_state, seed_everything


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "torch", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            pass
    return out


def run_sim_job(job: dict, cfg: dict, paths: dict, ckpt_every: float, stop_flag) -> str:
    from env.factory import build_env, rebuild_scenario
    from registry import make_router
    from routers.base import run_loop

    ckpt_path = os.path.join(paths["checkpoints"], f"{job['id']}.pt")
    t_wall = time.time()
    if os.path.exists(ckpt_path):
        st = torch_load(ckpt_path)
        env, router = st["env"], st["router"]
        env.attach_scenario(rebuild_scenario(cfg, env, job))
        restore_rng_state(st["rng"])
        wall_prev = st.get("wall_s", 0.0)
        print(f"[RESUME] {job['id']} at sim-hour {env.t * env.dt / 3600:.2f}", flush=True)
    else:
        env = build_env(cfg, job["scenario"], job["workload"], job["split"], job["seed"], job["regime"],
                        job["sigma"], max_hours=job.get("hours"))
        router = make_router(job["method"], cfg, job, paths["artifacts"])
        seed_everything(job["seed"])
        router.reset(env)
        wall_prev = 0.0

    ckpt_steps = max(1, int(ckpt_every * 3600 / env.dt))
    outer = max(1, int(cfg["sim"]["outer_period_s"] / env.dt))
    state = {"interrupted": False}

    def save():
        atomic_torch_save(ckpt_path, {"env": env, "router": router, "rng": capture_rng_state(),
                                      "job": job, "wall_s": wall_prev + time.time() - t_wall})

    def on_step(e):
        if stop_flag():
            save()
            state["interrupted"] = True
            return True
        if e.t % ckpt_steps == 0 and e.t < e.n_steps:
            save()
        return False

    run_loop(env, router, outer_period_steps=outer, on_step=on_step)
    if state["interrupted"] or env.t < env.n_steps:
        return "interrupted"

    result = {"job": job, "status": "done", "metrics": env.summary(), "router": router.extra_metrics(),
              "scenario_meta": env.scenario.meta, "wall_time_s": wall_prev + time.time() - t_wall,
              "versions": _versions()}
    if job["seed"] in cfg["sim"].get("timeseries_seeds", []):
        result["timeseries"] = env.ts
        result["samples"] = env.samples
    atomic_write_json(job["done_path"], result)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return "done"


def run_oracle_job(job: dict, cfg: dict, paths: dict, ckpt_every: float, stop_flag) -> str:
    from baselines.offline_oracle_milp import solve_oracle
    from env.factory import build_env

    env = build_env(cfg, job["scenario"], job["workload"], job["split"], job["seed"], job["regime"],
                    job["sigma"], max_hours=job.get("hours"), store_samples=False, record=False)
    t0 = time.time()
    metrics = solve_oracle(env, cfg, robust=job["method"] == "OracleRobust")
    atomic_write_json(job["done_path"], {"job": job, "status": "done" if metrics.get("feasible") else "infeasible",
                                         "metrics": metrics, "scenario_meta": env.scenario.meta,
                                         "wall_time_s": time.time() - t0, "versions": _versions()})
    return "done"


def execute_job(job: dict, cfg: dict, paths: dict, ckpt_every: float, stop_flag) -> tuple[str, str]:
    if os.path.exists(job["done_path"]):
        return "skip", ""
    try:
        kind = job["kind"]
        if kind == "sim":
            st = run_sim_job(job, cfg, paths, ckpt_every, stop_flag)
        elif kind == "oracle":
            st = run_oracle_job(job, cfg, paths, ckpt_every, stop_flag)
        elif kind == "mlp_model":
            from baselines.mlp_mpc_ppo import run_mlp_job
            st = run_mlp_job(job, cfg, paths, max(1, int(ckpt_every)), stop_flag)
        elif kind == "tune":
            from tuning import run_tune_job
            st = run_tune_job(job, cfg, paths, max(1, int(ckpt_every)), stop_flag)
        else:
            raise ValueError(f"unknown job kind {kind}")
        return st, ""
    except Exception:
        tb = traceback.format_exc()
        os.makedirs(paths["failed"], exist_ok=True)
        with open(os.path.join(paths["failed"], f"{job['id']}.txt"), "w", encoding="utf-8") as f:
            f.write(tb)
        return "failed", tb.splitlines()[-1] if tb else "error"
