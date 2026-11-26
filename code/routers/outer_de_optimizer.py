"""Slow outer loop: Differential Evolution over (V, w_lat, tau, gamma) on a forecast window.

Every outer period the optimizer simulates the *actual inner-loop router* with candidate
parameters on a shadow environment (controller's nominal model, noisy carbon forecast,
persistence workload forecast, request aggregation for speed) and minimises
    J = gCO2/req / g_ref + penalty * (SLA excess + 10 * accuracy deficit + thermal violation rate).
Common random numbers: every candidate sees the same shadow arrival sequence.

Long-term constraints (average accuracy >= A_min, Pr[L > L_SLA] <= 5 %) are time averages over the whole run,
so the shadow window is scored on the *cumulative* rates (realised so far + shadow window), not on the
window alone. (Window-only scoring penalised every early exit inside 15 min as an accuracy deficit and
drove the DE to V ~ 0.2, i.e. to ignoring carbon: pilot 2026-11-24.) A new parameter vector replaces the
incumbent only if it improves the shadow objective by more than `accept_rel_gain` (hysteresis against
noise-driven churn on a flat objective).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import differential_evolution

from routers.base import penalized_score, run_loop
from utils.seeding import derive_seed


class OuterDEOptimizer:
    def __init__(self, cfg: dict, gamma_bounds: tuple[float, float], seed: int):
        oc = cfg["controller"]["outer_de"]
        self.cfg = cfg
        self.spec = [(k, float(v[0]), float(v[1]), v[2]) for k, v in oc["bounds"].items()]
        self.spec.append(("gamma", float(gamma_bounds[0]), float(gamma_bounds[1]), "log"))
        self.popsize = int(oc["popsize"])
        self.maxiter = int(oc["maxiter"])
        self.horizon_s = float(oc["horizon_s"])
        self.target_rps = float(oc["target_requests_per_step"])
        self.penalty = float(oc["penalty"])
        self.cumulative = bool(oc.get("cumulative_constraints", True))
        self.accept_rel_gain = float(oc.get("accept_rel_gain", 0.0))
        self.seed = int(seed)
        self.history: list = []

    def _bounds(self):
        out = []
        for _, lo, hi, sc in self.spec:
            out.append((math.log10(lo), math.log10(hi)) if sc == "log" else (lo, hi))
        return out

    def encode(self, params: dict) -> np.ndarray:
        x = []
        for (k, lo, hi, sc), (blo, bhi) in zip(self.spec, self._bounds()):
            v = float(np.clip(params.get(k, lo), lo, hi))
            x.append(math.log10(v) if sc == "log" else v)
            x[-1] = float(np.clip(x[-1], blo, bhi))
        return np.array(x)

    def decode(self, x) -> dict:
        return {k: (10 ** xi if sc == "log" else float(xi)) for (k, _, _, sc), xi in zip(self.spec, x)}

    def optimize(self, env, router) -> dict:
        H = max(1, int(self.horizon_s / env.dt))
        fc = env.scenario.forecast(env.t, H)
        mean_rate = float(fc.rate.mean())
        weight = max(1.0, mean_rate * env.dt / self.target_rps)
        eval_seed = derive_seed(self.seed, "outer", env.t)

        m0 = env.m                                  # realised totals of the real run so far
        n0, acc0, sla0 = m0["n_req"], m0["acc_sum"], m0["sla_viol"]
        if self.cumulative and n0 <= 0:
            # no realised history yet: the long-term constraints could only be scored on the shadow window,
            # which reintroduces the window bias (DE picked tau ~ 0.1 at t = 0 in the pilot) -> keep the
            # tuned incumbent for the first outer period
            self.history.append({"t": env.t, "J": float("nan"), "J_incumbent": float("nan"), "accepted": False,
                                 "nfev": 0, "skipped": "warm-up", **dict(router.params)})
            return dict(router.params)

        def objective(x):
            params = self.decode(x)
            shadow = env.clone_for_planning(fc, weight, eval_seed)
            r = router.clone_for_planning(params, shadow)
            run_loop(shadow, r, timed=False)
            q = shadow.quick_summary()
            if self.cumulative and n0 > 0:
                ms = shadow.m
                n = n0 + ms["n_req"]
                q = {**q, "acc_mean": (acc0 + ms["acc_sum"]) / n, "sla_violation_rate": (sla0 + ms["sla_viol"]) / n}
            return penalized_score(q, env.g_ref, env.A_min, self.cfg, self.penalty)

        x0 = self.encode(router.params)
        J0 = objective(x0)
        res = differential_evolution(objective, self._bounds(), popsize=self.popsize, maxiter=self.maxiter,
                                     seed=derive_seed(self.seed, env.t), polish=False, tol=0.0,
                                     init="latinhypercube", x0=x0, updating="immediate")
        accept = res.fun < J0 * (1.0 - self.accept_rel_gain)
        best = self.decode(res.x) if accept else dict(self.decode(x0))
        self.history.append({"t": env.t, "J": float(min(res.fun, J0)), "J_incumbent": float(J0),
                             "accepted": bool(accept), "nfev": int(res.nfev) + 1, **best})
        return best
