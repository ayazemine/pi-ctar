"""Simple baselines: Local-Only, Cloud-Only, FLOP-Static, Latency-Greedy, Carbon-Only (thermal-agnostic).

All non-adaptive baselines use the static exit k_static (cheapest exit with Acc >= A_min), so they
satisfy the accuracy constraint by construction and differ only in placement.
"""
from __future__ import annotations

from env.thermal_rc import J_PER_KWH
from env.workload_carbon import static_mean_ci
from routers.base import Router, cloud_carbon, edge_carbon, edge_latency, jsq_edge


class LocalOnlyRouter(Router):
    """Everything on the edge (join-shortest-queue across edge nodes). Thermal-throttling reference."""
    name = "LocalOnly"

    def route(self, env):
        k = env.wl.k_static
        return jsq_edge(env, k, thermal_aware=True), k


class CloudOnlyRouter(Router):
    """Everything in the cloud. PUE + network transfer carbon reference."""
    name = "CloudOnly"

    def route(self, env):
        return env.CLOUD, env.wl.k_static


class FlopStaticRouter(Router):
    """Classic FLOP-based green-AI router: carbon = FLOPs x static J/FLOP x static average CI.
    Decides edge vs. cloud once from static factors; overflows to the cloud when the edge queue
    would break the SLA (nominal estimate)."""
    name = "FlopStatic"

    def reset(self, env) -> None:
        cfg = self.cfg
        k = env.wl.k_static
        sc = env.scenario.meta.get("scenario")
        regions = cfg["scenarios"][sc]
        ci_e = static_mean_ci(cfg, regions["edge_region"])
        ci_c = static_mean_ci(cfg, regions["cloud_region"])
        ci_n = 0.5 * (ci_e + ci_c)
        flops = env.wl.flops[k]
        jpf_edge = sum((env.e_edge[n][-1] + env.nominal[n].P_idle * env.s_edge[n][-1]) / env.wl.flops[-1]
                       for n in range(env.M)) / max(env.M, 1)
        jpf_cloud = env.e_cloud[-1] / env.wl.flops[-1]
        g_edge = flops * jpf_edge * ci_e / J_PER_KWH
        g_cloud = (flops * jpf_cloud * env.pue * ci_c + env.e_tx * ci_n) / J_PER_KWH
        self.prefer_edge = g_edge <= g_cloud
        self.k = k

    def route(self, env):
        k = self.k
        if self.prefer_edge:
            n = jsq_edge(env, k, thermal_aware=False)
            if edge_latency(env, n, k, thermal_aware=False) <= env.sla_s:
                return n, k
        return env.CLOUD, k

    def extra_metrics(self) -> dict:
        return {"prefer_edge": bool(getattr(self, "prefer_edge", False))}


class LatencyGreedyRouter(Router):
    """Minimises the instantaneous expected latency (observes queues and current clock)."""
    name = "LatencyGreedy"

    def route(self, env):
        k = env.wl.k_static
        best, best_l = (env.CLOUD, k), env.cloud_lat[k]
        for n in range(env.M):
            lat = edge_latency(env, n, k, True)
            if lat < best_l:
                best, best_l = (n, k), lat
        return best


class CarbonOnlyRouter(Router):
    """Follows real-time grid carbon, ignores thermals (nominal energy, f = 1, no leakage) and
    respects the SLA only through a nominal queue estimate."""
    name = "CarbonOnly"

    def route(self, env):
        k = env.wl.k_static
        best, best_g = None, float("inf")
        if env.cloud_lat[k] <= env.sla_s:
            best, best_g = (env.CLOUD, k), cloud_carbon(env, k)
        for n in range(env.M):
            if edge_latency(env, n, k, thermal_aware=False) > env.sla_s:
                continue
            g = edge_carbon(env, n, k, thermal_aware=False)
            if g < best_g:
                best, best_g = (n, k), g
        if best is None:          # nothing meets the (nominal) SLA -> lowest nominal latency
            best = (jsq_edge(env, k, thermal_aware=False), k)
            if env.cloud_lat[k] < edge_latency(env, best[0], k, thermal_aware=False):
                best = (env.CLOUD, k)
        return best
