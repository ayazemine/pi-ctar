"""Router interface, shared cost estimators and the simulation loop."""
from __future__ import annotations

import time

from env.thermal_rc import J_PER_KWH


class Router:
    """Base class. Lifecycle: reset(env) once; per outer period outer_update(env);
    per step begin_step(env) -> route(env) per request -> on_commit(...) -> end_step(env)."""

    name = "Router"
    tunable: dict = {}          # param -> (lo, hi, 'lin'|'log')

    def __init__(self, cfg: dict, params: dict | None = None):
        self.cfg = cfg
        self.params = dict(self.default_params())
        if params:
            self.params.update({k: v for k, v in params.items() if v is not None})

    def default_params(self) -> dict:
        return {}

    def reset(self, env) -> None:
        pass

    def outer_update(self, env) -> None:
        pass

    def begin_step(self, env) -> None:
        pass

    def route(self, env) -> tuple[int, int]:
        raise NotImplementedError

    def on_commit(self, env, n: int, k: int, lat: float) -> None:
        pass

    def end_step(self, env) -> None:
        pass

    def extra_metrics(self) -> dict:
        return {}


# ---------------------------------------------------------------- cost estimators (per request)
def edge_latency(env, n: int, k: int, thermal_aware: bool = True) -> float:
    f = env.f[n] if thermal_aware else 1.0
    return (env.backlog_now(n) + env.s_edge[n][k] * env.weight) / f + env.rtt_edge


def edge_energy(env, n: int, k: int, thermal_aware: bool = True) -> float:
    """Marginal energy [J] of one request. Thermal-aware: throttling scaling f^(beta-1) and the
    steady-state leakage feedback 1/(1 - alpha R_th). Thermal-agnostic: nominal profile energy."""
    if not thermal_aware:
        return env.e_edge[n][k]
    d = env.nominal[n]
    return env.e_edge[n][k] * (env.f[n] ** (d.beta - 1.0)) * env.leak_mult[n]


def edge_carbon(env, n: int, k: int, thermal_aware: bool = True) -> float:
    return edge_energy(env, n, k, thermal_aware) * env.ci_e_obs / J_PER_KWH


def cloud_carbon(env, k: int) -> float:
    return (env.e_cloud[k] * env.pue * env.ci_c_obs + env.e_tx * env.ci_net_obs) / J_PER_KWH


def jsq_edge(env, k: int, thermal_aware: bool = True) -> int:
    """Join-shortest-(expected)-queue edge node."""
    best, best_l = 0, float("inf")
    for n in range(env.M):
        lat = edge_latency(env, n, k, thermal_aware)
        if lat < best_l:
            best, best_l = n, lat
    return best


class ShareDispatcher:
    """Deterministic weighted round-robin: realises target shares without sampling noise."""

    def __init__(self, n: int):
        self.credit = [0.0] * n
        self.shares = [1.0 / n] * n

    def set(self, shares) -> None:
        s = [max(0.0, float(x)) for x in shares]
        tot = sum(s)
        self.shares = [x / tot for x in s] if tot > 0 else [1.0 / len(s)] * len(s)

    def pick(self) -> int:
        c = self.credit
        best, bv = 0, -1e18
        for i, sh in enumerate(self.shares):
            c[i] += sh
            if c[i] > bv:
                best, bv = i, c[i]
        c[best] -= 1.0
        return best


def penalized_score(summary: dict, g_ref: float, A_min: float, cfg: dict, penalty: float) -> float:
    """Scalar objective used by the outer DE and by the fair tuning protocol."""
    sla_t = cfg["qos"]["sla_violation_target"]
    pen = (max(0.0, summary["sla_violation_rate"] - sla_t)
           + 10.0 * max(0.0, A_min - summary["acc_mean"])
           + summary["thermal_violation_rate"])
    return summary["gco2_per_req"] / g_ref + penalty * pen


# ---------------------------------------------------------------- simulation loop
def run_loop(env, router, n_steps: int | None = None, outer_period_steps: int | None = None,
             timed: bool = True, on_step=None):
    """Advance env with router. Decision wall time is measured per request (E_ctrl, decision time)."""
    perf = time.perf_counter_ns
    end = env.n_steps if n_steps is None else min(env.n_steps, env.t + n_steps)
    route, commit, on_commit = router.route, env.commit, router.on_commit
    while env.t < end:
        if outer_period_steps and env.t % outer_period_steps == 0:
            if timed:
                t0 = perf()
                router.outer_update(env)
                env.add_overhead_ns(perf() - t0, "outer")
            else:
                router.outer_update(env)
        n = env.begin_step()
        if timed:
            t0 = perf()
            router.begin_step(env)
            env.add_overhead_ns(perf() - t0, "step")
            for _ in range(n):
                t0 = perf()
                node, k = route(env)
                dns = perf() - t0
                lat = commit(node, k, dns)
                on_commit(env, node, k, lat)
        else:
            router.begin_step(env)
            for _ in range(n):
                node, k = route(env)
                lat = commit(node, k, 0.0)
                on_commit(env, node, k, lat)
        router.end_step(env)
        env.end_step()
        if on_step is not None and on_step(env):
            break
    return env
