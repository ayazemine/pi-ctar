"""Method registry: method name -> router factory, ablation flags, tunable spaces, tuned parameters.

Method names: PICTAR, LocalOnly, CloudOnly, FlopStatic, LatencyGreedy, CarbonOnly, PlainMLP, MPC, PPO,
Oracle, OracleRobust, Clover, GreenScale, and ablations "PICTAR-noCBF", "PICTAR-DE", "PICTAR-noEE".
"""
from __future__ import annotations

import os

from utils.atomic_io import read_json

ABLATIONS = ("noCBF", "noDE", "DE", "noEE")


def parse_method(method: str) -> tuple[str, dict]:
    base, _, abl = method.partition("-")
    flags = {"use_cbf": True, "use_outer_de": False, "use_early_exit": True}
    if abl:
        if abl not in ABLATIONS:
            raise ValueError(f"unknown ablation '{abl}' in method '{method}'")
        if abl == "DE":
            flags["use_outer_de"] = True
        else:
            flags[{"noCBF": "use_cbf", "noDE": "use_outer_de", "noEE": "use_early_exit"}[abl]] = False
    return base, flags


def tuned_params_path(artifacts: str, base: str, scenario: str, workload: str) -> str:
    return os.path.join(artifacts, "tuned", f"{base}__{scenario}__{workload}.json")


def load_tuned(artifacts: str, base: str, scenario: str, workload: str) -> dict | None:
    d = read_json(tuned_params_path(artifacts, base, scenario, workload))
    return d["best_params"] if d else None


def tunable_space(base: str) -> dict:
    return _router_class(base).tunable


def _router_class(base: str):
    if base == "PICTAR":
        from routers.pi_ctar import PICTARRouter
        return PICTARRouter
    if base == "PlainMLP":
        from baselines.mlp_mpc_ppo import PlainMLPRouter
        return PlainMLPRouter
    if base == "MPC":
        from baselines.mlp_mpc_ppo import StandardMPCRouter
        return StandardMPCRouter
    if base == "PPO":
        from baselines.mlp_mpc_ppo import PPORouter
        return PPORouter
    if base == "Clover":
        from baselines.sota_carbon_aware import CloverLikeRouter
        return CloverLikeRouter
    if base == "GreenScale":
        from baselines.sota_carbon_aware import GreenScaleLikeRouter
        return GreenScaleLikeRouter
    from baselines import simple_routers as sr
    table = {"LocalOnly": sr.LocalOnlyRouter, "CloudOnly": sr.CloudOnlyRouter, "FlopStatic": sr.FlopStaticRouter,
             "LatencyGreedy": sr.LatencyGreedyRouter, "CarbonOnly": sr.CarbonOnlyRouter}
    if base not in table:
        raise ValueError(f"unknown method '{base}'")
    return table[base]


def make_router(method: str, cfg: dict, job: dict, artifacts: str, params_override: dict | None = None,
                use_tuned: bool = True):
    base, flags = parse_method(method)
    if base in ("Oracle", "OracleRobust"):
        raise ValueError("Oracle is solved offline (kind='oracle'), not routed")
    params = None
    if use_tuned:
        params = load_tuned(artifacts, base, job["scenario"], job["workload"])
    if params_override:
        params = {**(params or {}), **params_override}
    seed = int(job.get("seed", 0))
    if base == "PICTAR":
        from routers.pi_ctar import PICTARRouter
        return PICTARRouter(cfg, params, seed=seed, **flags)
    if base == "PlainMLP":
        from baselines.mlp_mpc_ppo import PlainMLPRouter
        return PlainMLPRouter(cfg, params, artifacts=artifacts, seed=seed, **flags)
    if base == "PPO":
        from baselines.mlp_mpc_ppo import PPORouter, ppo_model_path
        return PPORouter(cfg, params, model_path=job.get("ppo_model") or
                         ppo_model_path(artifacts, job["scenario"], job["workload"]))
    return _router_class(base)(cfg, params)
