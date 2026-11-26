"""Re-implementations of the *core ideas* of published carbon-aware inference systems in our environment.

IMPORTANT (paper honesty): these are simplified core-idea re-implementations, not the original
systems. Before reporting, verify every design element against the original papers and cite them
with DOI; describe all simplifications in the paper (Sec. 5, fair-comparison protocol).

* CloverLike  -- after Clover (SC'23, carbon-aware ML inference): mixed-quality model variants are
  re-configured periodically as grid carbon intensity changes, minimising carbon subject to an
  accuracy target and a latency SLO; configuration searched by a heuristic (simulated annealing
  here). Thermal-agnostic.
* GreenScaleLike -- after GreenScale (carbon-aware edge-cloud execution): runtime selection of the
  execution target minimising operational + amortised embodied carbon under a latency constraint.
  Thermal-agnostic.
"""
from __future__ import annotations

import math

import numpy as np

from env.thermal_rc import J_PER_KWH
from routers.base import Router, ShareDispatcher, cloud_carbon, edge_carbon, edge_latency
from utils.seeding import derive_seed


class CloverLikeRouter(Router):
    name = "Clover"
    tunable = {"rho_max": (0.5, 0.95, "lin"), "sa_temp": (0.01, 1.0, "log")}

    def default_params(self) -> dict:
        return {**self.cfg["clover"], "sa_temp": 0.1}

    def reset(self, env) -> None:
        self.period = max(1, int(self.params["period_s"] / env.dt))
        self.rng = np.random.default_rng(derive_seed(env.seed, "clover"))
        K, M = env.K, env.M
        self.p_exit = np.zeros(K)
        self.p_exit[env.wl.k_static] = 1.0
        self.share = np.zeros(M + 1)
        self.share[M] = 1.0
        self.d_exit = ShareDispatcher(K)
        self.d_node = ShareDispatcher(M + 1)
        self.d_exit.set(self.p_exit)
        self.d_node.set(self.share)
        self.n_reconfig = 0

    def _objective(self, env, p_exit, share, lam) -> float:
        acc = float(np.dot(p_exit, env.acc))
        pen = 1e3 * max(0.0, env.A_min - acc)
        g = share[env.M] * float(np.dot(p_exit, [cloud_carbon(env, k) for k in range(env.K)]))
        lat_c = float(np.dot(p_exit, env.cloud_lat))
        if lat_c > env.sla_s:
            pen += 10.0 * share[env.M]
        for n in range(env.M):
            if share[n] <= 0:
                continue
            g += share[n] * float(np.dot(p_exit, [edge_carbon(env, n, k, False) for k in range(env.K)]))
            util = share[n] * lam * float(np.dot(p_exit, env.s_edge[n]))
            pen += 10.0 * max(0.0, util - self.params["rho_max"])
        return g / env.g_ref + pen

    def _neighbour(self, x: np.ndarray, step: float) -> np.ndarray:
        y = x.copy()
        i, j = self.rng.choice(len(y), size=2, replace=False)
        d = min(step, y[i])
        y[i] -= d
        y[j] += d
        return y

    def _reconfigure(self, env) -> None:
        lam = max(env.rate_now, 1e-6)
        cur = (self.p_exit.copy(), self.share.copy())
        cur_v = self._objective(env, *cur, lam)
        best, best_v = cur, cur_v
        T0 = self.params["sa_temp"]
        iters = int(self.params["sa_iters"])
        for it in range(iters):
            temp = T0 * (1.0 - it / iters) + 1e-6
            if self.rng.random() < 0.5:
                cand = (self._neighbour(cur[0], 0.1), cur[1])
            else:
                cand = (cur[0], self._neighbour(cur[1], 0.05))
            v = self._objective(env, *cand, lam)
            if v < cur_v or self.rng.random() < math.exp(-(v - cur_v) / temp):
                cur, cur_v = cand, v
                if v < best_v:
                    best, best_v = cand, v
        self.p_exit, self.share = best
        self.d_exit.set(self.p_exit)
        self.d_node.set(self.share)
        self.n_reconfig += 1

    def begin_step(self, env) -> None:
        if env.t % self.period == 0:
            self._reconfigure(env)

    def route(self, env):
        return self.d_node.pick(), self.d_exit.pick()

    def extra_metrics(self) -> dict:
        return {"n_reconfig": getattr(self, "n_reconfig", 0)}


class GreenScaleLikeRouter(Router):
    name = "GreenScale"
    tunable = {"embodied_scale": (0.0, 3.0, "lin")}

    def default_params(self) -> dict:
        return {"embodied_scale": 1.0}

    def reset(self, env) -> None:
        emb = self.cfg["greenscale"]["embodied_gco2_per_busy_s"]
        self.emb_edge = float(emb["edge"]) * self.params["embodied_scale"]
        self.emb_cloud = float(emb["cloud"]) * self.params["embodied_scale"]

    def route(self, env):
        k = env.wl.k_static
        best, best_g = None, math.inf
        if env.cloud_lat[k] <= env.sla_s:
            best = (env.CLOUD, k)
            best_g = cloud_carbon(env, k) + self.emb_cloud * env.s_cloud[k]
        for n in range(env.M):
            if edge_latency(env, n, k, thermal_aware=False) > env.sla_s:
                continue
            g = edge_carbon(env, n, k, thermal_aware=False) + self.emb_edge * env.s_edge[n][k]
            if g < best_g:
                best, best_g = (n, k), g
        if best is None:
            lat_e = [edge_latency(env, n, k, False) for n in range(env.M)]
            n = int(np.argmin(lat_e)) if lat_e else 0
            best = (n, k) if lat_e and lat_e[n] < env.cloud_lat[k] else (env.CLOUD, k)
        return best
