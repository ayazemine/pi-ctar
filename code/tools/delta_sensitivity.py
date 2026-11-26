"""Price of robustness on the TUNE day (day 4): carbon of the proposed controller vs the CBF margin delta, plus
the Oracle and the robust Oracle (T_crit - delta). Usage: python tools/delta_sensitivity.py [variants]  (e.g. "base,d=2.5,d=1")
Workers are isolated (max_tasks_per_child=1) because the variants monkeypatch the router."""
import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from concurrent.futures import ProcessPoolExecutor

SCR = os.path.join(ROOT, "runs", "delta_sensitivity")


def run(args):
    variant, method, sc, wl, rg, seed = args
    from utils.config import load_config, paths as cfg_paths
    from orchestrator import sim_job
    from simulate import execute_job
    import routers.pi_ctar as pictar
    if variant.startswith("d="):
        dval = float(variant[2:])
        orig = pictar.GreyBoxThermalModel.__init__

        def patched(self, devices, dt):
            orig(self, [dataclasses.replace(d, delta_c=dval) for d in devices], dt)
        pictar.GreyBoxThermalModel.__init__ = patched
    if variant.startswith("p:"):
        over = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in variant[2:].split(";")}
        orig_reset = pictar.PICTARRouter.reset

        def reset(self, env):
            self.params.update(over)
            orig_reset(self, env)
        pictar.PICTARRouter.reset = reset
    cfg = load_config("configs/experiments.yaml")
    p = cfg_paths(cfg, "full")
    out = os.path.join(SCR, variant.replace(":", "_").replace(";", "_").replace("=", "-"))
    p = {**p, "results": os.path.join(out, "results"), "checkpoints": os.path.join(out, "ckpt")}
    os.makedirs(p["results"], exist_ok=True)
    os.makedirs(p["checkpoints"], exist_ok=True)
    kind = "oracle" if method.startswith("Oracle") else "sim"
    job = sim_job(kind, method, sc, wl, rg, cfg["carbon_noise"]["default_sigma"], seed, "tune", p, None)
    if not os.path.exists(job["done_path"]):
        execute_job(job, cfg, p, 5, lambda: False)
    m = json.load(open(job["done_path"]))["metrics"]
    return (variant, method, sc, wl, rg, seed, m["gco2_per_req"] * 1e6, m.get("edge_share", float("nan")),
            m["thermal_violation_rate"], m.get("sla_violation_rate") or 0.0, (lambda v: max(v) if isinstance(v, list) else v)(m.get("max_temp_c", float("nan"))))


if __name__ == "__main__":
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["base", "d=2.5", "d=0.5"]
    jobs = []
    for sc in ("edgeFR_cloudTR",):
        for wl in ("resnet", "bert"):
            for rg in (os.environ.get("RG", "ID,OOD").split(",")):
                for s in (42, 43):
                    for v in (variants if variants != ["none"] else []):
                        jobs.append((v, "PICTAR", sc, wl, rg, s))
                    if os.environ.get("ORACLE", "1") == "1":
                        jobs.append(("oracle", "Oracle", sc, wl, rg, s))
                        jobs.append(("oracleR", "OracleRobust", sc, wl, rg, s))
    with ProcessPoolExecutor(14, max_tasks_per_child=1) as ex:
        for r in ex.map(run, jobs):
            print("%-7s %-7s %s %-6s %-3s %d g=%.1f edge=%.3f therm=%.4f sla=%.3f Tmax=%.1f" % r, flush=True)
