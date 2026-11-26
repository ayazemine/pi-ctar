"""PI-CTAR orchestrator: isolated GPU worker pool + two-layer atomic checkpointing.

    python orchestrator.py --mode full --gpus 0,1 --ckpt-every 5

* `--gpus 0,1` starts one spawn-context worker per GPU (x --procs-per-gpu). Each worker sets
  CUDA_VISIBLE_DEVICES *before* importing torch, so no VRAM is ever allocated on other GPUs.
  `--gpus cpu` runs CPU-only workers.
* Jobs are pulled dynamically from a shared queue by whichever worker is idle.
* Layer 1: finished jobs are atomic JSON files -> [SKIP] on restart.
  Layer 2: in-process checkpoints every --ckpt-every simulated hours (sims) / epochs (training) and on
  SIGINT/SIGTERM -> [RESUME] when the *same command* is run again.
"""
from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import queue
import re
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from registry import parse_method, tuned_params_path  # noqa: E402
from utils.atomic_io import atomic_write_json, cleanup_tmp_files, read_json  # noqa: E402
from utils.config import load_calibration, load_config, load_profiles, node_device_keys, paths as cfg_paths  # noqa: E402


# ============================================================ worker
def worker_main(name: str, gpu: str, task_q, result_q, cfg_path: str, mode: str, ckpt_every: float) -> None:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else str(gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    stop = {"flag": False}

    def _handler(signum, frame):
        stop["flag"] = True

    for sig in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            try:
                signal.signal(getattr(signal, sig), _handler)
            except (ValueError, OSError):
                pass

    import torch  # noqa: E402  (imported only after CUDA_VISIBLE_DEVICES is set)

    torch.set_num_threads(1)
    if gpu != "cpu":
        n = torch.cuda.device_count()
        if n != 1:
            print(f"[{name}] WARNING: expected exactly 1 visible GPU, got {n}", flush=True)
        elif torch.cuda.is_available():
            print(f"[{name}] bound to physical GPU {gpu}: {torch.cuda.get_device_name(0)}", flush=True)
    from simulate import execute_job  # noqa: E402

    cfg = load_config(cfg_path)
    p = cfg_paths(cfg, mode)
    while not stop["flag"]:
        try:
            job = task_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if job is None:
            break
        t0 = time.time()
        status, msg = execute_job(job, cfg, p, ckpt_every, lambda: stop["flag"])
        result_q.put((job["id"], status, name, msg, time.time() - t0))
        if status == "interrupted":
            break


# ============================================================ job construction
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", s)


ORACLES = ("Oracle", "OracleRobust")    # solved offline (kind 'oracle'), not routed


def sim_job(kind, method, scenario, workload, regime, sigma, seed, split, p, hours=None) -> dict:
    jid = _safe(f"{kind}__{method}__{scenario}__{workload}__{regime}__s{sigma:g}__seed{seed}")
    return {"id": jid, "kind": kind, "method": method, "scenario": scenario, "workload": workload,
            "regime": regime, "sigma": float(sigma), "seed": int(seed), "split": split,
            "hours": hours, "done_path": os.path.join(p["results"], f"{jid}.json")}


def mlp_jobs(cfg: dict, methods: list[str], p: dict) -> list[dict]:
    def mlp_eval_path(art, key):
        return os.path.join(art, "surrogates", f"surrogate_{key}_mlp_eval.json")

    bases = {parse_method(m)[0] for m in methods}
    if "PlainMLP" not in bases:
        return []
    calib = load_calibration(cfg)
    keys = sorted(set(node_device_keys(cfg, calib)))
    jobs = []
    for key in keys:
        jid = _safe(f"mlp_model__{key}")
        jobs.append({"id": jid, "kind": "mlp_model", "device_key": key, "seed": 0,
                     "done_path": mlp_eval_path(p["artifacts"], key)})
    return jobs


def tuning_jobs(cfg: dict, methods: list[str], p: dict, scenarios, workloads) -> list[dict]:
    bases = {parse_method(m)[0] for m in methods}
    jobs = []
    for base in cfg["tuning"]["methods"]:
        if base not in bases:
            continue
        for sc, wl in itertools.product(scenarios, workloads):
            jid = _safe(f"tune__{base}__{sc}__{wl}")
            jobs.append({"id": jid, "kind": "tune", "method": base, "scenario": sc, "workload": wl,
                         "seed": int(cfg["tuning"]["seed"]), "done_path": tuned_params_path(p["artifacts"], base, sc, wl)})
    return jobs


def full_jobs(cfg: dict, proposed: str, p: dict) -> tuple[list[str], list[dict]]:
    fc = cfg["full"]
    sigma0 = cfg["carbon_noise"]["default_sigma"]
    abl = [f"{proposed}-{a}" for a in fc.get("ablations", [])]
    main_methods = [proposed] + list(fc["baselines"]) + abl
    jobs, seen = [], set()

    def add(j):
        if j["id"] not in seen:
            seen.add(j["id"])
            jobs.append(j)

    for sc, wl, rg, seed, m in itertools.product(fc["scenarios"], fc["workloads"], fc["regimes"], fc["seeds"], main_methods):
        add(sim_job("oracle" if m in ORACLES else "sim", m, sc, wl, rg, sigma0, seed, fc.get("split", "holdout"), p,
                    fc.get("hours")))
    nt = fc["noise_test"]
    nmethods = [proposed if m in ("WINNER", "PICTAR") else m for m in nt["methods"]]
    for sc, wl, rg, seed, m, s in itertools.product(nt.get("scenarios", fc["scenarios"]), nt["workloads"], nt["regimes"], fc["seeds"],
                                                    nmethods, cfg["carbon_noise"]["levels"]):
        add(sim_job("sim", m, sc, wl, rg, s, seed, fc.get("split", "holdout"), p, fc.get("hours")))
    return sorted(set(main_methods + nmethods)), jobs


# ============================================================ preflight
def preflight(cfg: dict, p: dict, allow_placeholder: bool) -> None:
    from env.workload_carbon import assert_disjoint_splits

    calib = load_calibration(cfg)
    prof = load_profiles(cfg)
    ph = [n for n, d in (("calibration.json", calib), ("accuracy_profiles.json", prof)) if d.get("placeholder")]
    if ph and not allow_placeholder:
        raise SystemExit(f"[PREFLIGHT] placeholder data in {ph}: run env/calibrate_gpu.py and "
                         f"env/profile_accuracy.py first (or pass --allow-placeholder for a smoke test)")
    assert_disjoint_splits(cfg)
    keys = node_device_keys(cfg, calib)
    for k in sorted(set(keys)):
        ds = calib["devices"][k].get("delta_step_s")
        if ds and abs(float(ds) - float(cfg["sim"]["dt_s"])) > 1e-9:
            raise SystemExit(f"[PREFLIGHT] {k}: delta_c was estimated over {ds} s but sim.dt_s = {cfg['sim']['dt_s']} s "
                             f"-> re-run calibrate_gpu.py --fit-only --ctrl-step-s {cfg['sim']['dt_s']}")
    if len(set(keys)) < 2:
        print("[PREFLIGHT] WARNING: fewer than 2 distinct edge device types -> use the term 'edge server' "
              "and state this in Limitations (plan Sec. 1.5)")
    from env.factory import nominal_devices
    from routers.cbf_safety_filter import verify_assumptions

    amb = cfg["ambient"]
    devs = nominal_devices(cfg, calib)
    rep = {"ID": verify_assumptions(devs, cfg["sim"]["dt_s"], amb["base_c"] + amb["diurnal_amp_c"]),
           "OOD": verify_assumptions(devs, cfg["sim"]["dt_s"], amb["base_c"] + amb["diurnal_amp_c"] + amb["ood_offset_c"])}
    atomic_write_json(os.path.join(p["artifacts"], "cbf_check.json"), rep)
    for rg, r in rep.items():
        state = "OK" if r["all_feasible"] else "NOT SATISFIED"
        print(f"[PREFLIGHT] CBF assumptions V1-V3 ({rg}): {state}; gamma interval {r['gamma_interval']}")
        for key, dv in r["devices"].items():
            if not dv.get("feasible", False):
                print(f"[PREFLIGHT]   {key}: delta={dv.get('delta_c', float('nan')):.3f} K > delta_max="
                      f"{dv.get('delta_max_V2a', float('nan')):.3f} K (V2a) -> {r.get('note', '')}")


# ============================================================ pool
def run_pool(jobs: list[dict], gpus: list[str], ppg: int, cfg_path: str, mode: str, ckpt_every: float) -> bool:
    if not jobs:
        return True
    ctx = mp.get_context("spawn")
    task_q, result_q = ctx.Queue(), ctx.Queue()
    for j in jobs:
        task_q.put(j)
    workers = []
    for g in gpus:
        for r in range(ppg):
            w = ctx.Process(target=worker_main, name=f"gpu{g}-{r}",
                            args=(f"gpu{g}-{r}", g, task_q, result_q, cfg_path, mode, ckpt_every))
            w.start()
            workers.append(w)
    for _ in workers:
        task_q.put(None)
    remaining, failed = len(jobs), 0
    try:
        while remaining > 0:
            try:
                jid, status, wname, msg, dt = result_q.get(timeout=5.0)
            except queue.Empty:
                if not any(w.is_alive() for w in workers):
                    print("[POOL] all workers exited")
                    break
                continue
            remaining -= 1
            tag = {"done": "DONE", "skip": "SKIP", "failed": "FAIL", "interrupted": "INTERRUPTED"}.get(status, status)
            print(f"[{tag}] {jid} ({wname}, {dt:.0f}s) {msg}", flush=True)
            failed += status == "failed"
            if status == "interrupted":
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("[INTERRUPT] waiting for workers to write checkpoints ...", flush=True)
        if os.name == "posix":
            for w in workers:
                if w.is_alive():
                    w.terminate()      # SIGTERM -> graceful checkpoint in the worker
        for w in workers:
            w.join(timeout=180)
        for w in workers:
            if w.is_alive():
                w.kill()
        return False
    for w in workers:
        w.join()
    if failed:
        print(f"[POOL] {failed} job(s) failed -> see runs/<mode>/failed/*.txt")
    return remaining == 0


# ============================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["full", "tune"], default="full")
    ap.add_argument("--proposed", default="PICTAR", help="proposed router identifier")
    ap.add_argument("--gpus", default="0,1", help="comma-separated physical GPU ids, or 'cpu'")
    ap.add_argument("--procs-per-gpu", type=int, default=1, help="CPU-bound simulations: >1 uses more cores")
    ap.add_argument("--ckpt-every", type=float, default=5, help="sim-hours (sims) / epochs (training)")
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--allow-placeholder", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list pending jobs, run nothing")
    args = ap.parse_args()

    def _term(signum, frame):
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _term)

    cfg = load_config(args.config)
    mode_dir_name = "full"
    p = cfg_paths(cfg, mode_dir_name)
    for d in (p["results"], p["checkpoints"], p["artifacts"]):
        os.makedirs(d, exist_ok=True)
    n_tmp = cleanup_tmp_files(p["runs"])
    if n_tmp:
        print(f"[CLEANUP] removed {n_tmp} orphaned temp files")
    gpus = ["cpu"] if args.gpus.strip().lower() == "cpu" else [g.strip() for g in args.gpus.split(",") if g.strip()]
    preflight(cfg, p, args.allow_placeholder)

    proposed = args.proposed
    methods, sims = full_jobs(cfg, proposed, p)
    fc = cfg["full"]
    phases = [("mlp_model", mlp_jobs(cfg, methods, p)),
              ("tuning", tuning_jobs(cfg, methods, p, fc["scenarios"], fc["workloads"]))]
    if args.mode == "full":
        phases.append(("sims", sims))

    manifest = {"mode": args.mode, "proposed": proposed, "gpus": gpus, "methods": methods,
                "phases": {n: len(j) for n, j in phases}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    atomic_write_json(os.path.join(p["mode_dir"], f"manifest_{args.mode}.json"), manifest)

    for name, jobs in phases:
        for j in jobs:      # job ids carry no split: a result from other days must never be [SKIP]ped as done
            if "split" in j and os.path.exists(j["done_path"]):
                old = (read_json(j["done_path"], {}) or {}).get("job", {}).get("split")
                if old is not None and old != j["split"]:
                    raise SystemExit(f"{j['done_path']} was computed on split '{old}', job wants '{j['split']}': "
                                     "archive the old runs directory first")
        pending = [j for j in jobs if not os.path.exists(j["done_path"])]
        print(f"[PHASE] {name}: {len(jobs)} jobs, {len(jobs) - len(pending)} [SKIP], {len(pending)} pending")
        if args.dry_run:
            for j in pending[:50]:
                print("   ", j["id"])
            if len(pending) > 50:
                print(f"    ... (+{len(pending) - 50})")
            continue
        ok = run_pool(pending, gpus, args.procs_per_gpu, cfg["_config_path"], mode_dir_name, args.ckpt_every)
        if not ok:
            print("[STOP] interrupted -- re-run the same command to resume")
            sys.exit(130)
        still = [j["id"] for j in jobs if not os.path.exists(j["done_path"])]
        if still:
            print(f"[STOP] phase '{name}' incomplete ({len(still)} jobs missing/failed); later phases depend on it")
            sys.exit(1)
    print("[OK] all phases complete")


if __name__ == "__main__":
    main()
