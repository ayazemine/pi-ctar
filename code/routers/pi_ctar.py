"""PI-CTAR router: calibrated grey-box RC thermal model + Lyapunov drift-plus-penalty + robust discrete-time CBF.

Inner loop (per request), candidates = (edge node n, exit k) for allowed exits, plus cloud:
    cost(n,k) = V * gCO2(n,k)/g_ref + Q_acc (A_min - Acc_k) + Q_sla 1[L_hat > L_SLA] + w_lat L_hat / L_SLA
The cheapest candidate that passes the CBF filter is chosen (the cloud is always admissible, Proposition 1).
Virtual queues (long-term constraints, drift-plus-penalty):
    Q_acc <- max(Q_acc + A_min - Acc_k, 0)          (average accuracy >= A_min)
    Q_sla <- max(Q_sla + 1[L > L_SLA] - eps, 0)     (Pr[L > L_SLA] <= 5 %)
Complexity per request: O((M+1) K) cost evaluations with O(1) CBF checks (closed-form P_safe
precomputed once per step in O(M)).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

from env.thermal_rc import J_PER_KWH
from routers.base import Router
from routers.cbf_safety_filter import CBFSafetyFilter, cbf_upper, gamma_bounds_for, p_safe
from routers.outer_de_optimizer import OuterDEOptimizer


class GreyBoxThermalModel:
    """Calibrated two-node RC model with junction offset in the power domain (exact discretisation)."""

    def __init__(self, devices, dt: float):
        self.dev = devices
        self.coef = [d.die_coeffs(dt) for d in devices]        # (rho_d, b_d): die temperature one step ahead
        M = len(devices)
        self.E_now = [0.0] * M
        self.T_hi = [0.0] * M
        self.base = [0.0] * M
        self.gamma = 0.5
        self.n_infeasible_now = 0

    def clone(self):
        c = GreyBoxThermalModel.__new__(GreyBoxThermalModel)
        c.dev, c.coef = self.dev, self.coef
        M = len(self.dev)
        c.E_now, c.T_hi, c.base = [0.0] * M, [0.0] * M, [0.0] * M
        c.gamma, c.n_infeasible_now = self.gamma, 0
        return c

    def prepare(self, env, gamma: float) -> None:
        Ta, dt = env.t_amb, env.dt
        self.gamma = gamma
        n_inf = 0
        for n, d in enumerate(self.dev):
            rho, b = self.coef[n]
            T = env.T[n]
            Tan = d.ta(Ta)
            Ts = T - d.R_jc * env.P_last_meas[n]                  # sink state from measurements
            ps = p_safe(T, Ts, Tan, rho, b, d.T_crit, gamma, d.delta_c)
            self.E_now[n] = (ps - d.P_idle) * dt
            if ps < d.P_idle:
                n_inf += 1
            self.T_hi[n] = cbf_upper(T, d.T_crit, gamma)           # bound on the TRUE T(t+1)
            self.base[n] = Tan + rho * (Ts - Tan)
        self.n_infeasible_now = n_inf

    def admissible(self, env, n: int, k: int) -> bool:
        d = self.dev[n]
        f, w, dt = env.f[n], env.weight, env.dt
        add_w = env.s_edge[n][k] * w
        add_e = env.e_edge[n][k] * w * (f ** (d.beta - 1.0))
        _, e_this, w_sp, e_sp = env.pending_split(n, add_w, add_e)
        if e_this > self.E_now[n]:
            return False
        if w_sp <= 0.0:
            return True
        if w_sp > f * dt:
            return False
        rho, b = self.coef[n]
        Ta, Tc, gamma, dl = d.ta(env.t_amb), d.T_crit, self.gamma, d.delta_c
        P_this = d.P_idle + e_this / dt
        T_lo = self.base[n] + b * P_this - dl                     # true T(t+1) >= prediction - delta
        T_hi = max(self.T_hi[n], T_lo)                            # CBF-guaranteed upper bound
        ps_next = min(p_safe(Tx, d.sink_from_die(Tx, P_this, Ta), Ta, rho, b, Tc, gamma, dl) for Tx in (T_lo, T_hi))
        return e_sp <= (ps_next - d.P_idle) * dt


class PICTARRouter(Router):
    name = "PICTAR"
    tunable = {"V": (0.1, 100.0, "log"), "w_lat": (0.0, 2.0, "lin"), "tau": (0.0, 1.0, "lin"),
               "gamma": ("cbf_lo", "cbf_hi", "log")}

    def __init__(self, cfg: dict, params: dict | None = None, *, use_cbf: bool = True,
                 use_outer_de: bool = False, use_early_exit: bool = True, seed: int = 0):
        super().__init__(cfg, params)
        self.use_cbf = use_cbf
        self.use_outer_de = use_outer_de
        self.use_early_exit = use_early_exit
        self.seed = seed
        self.eps = float(cfg["controller"]["sla_queue_eps"])
        self.de = None
        self.model = None
        self.cbf = None

    def default_params(self) -> dict:
        return dict(self.cfg["controller"]["defaults"])

    def make_thermal_model(self, env):
        return GreyBoxThermalModel(env.nominal, env.dt)

    def reset(self, env) -> None:
        self.gamma_bounds = gamma_bounds_for(env)
        if self.params.get("gamma") is None:
            lo, hi = self.gamma_bounds
            self.params["gamma"] = math.sqrt(lo * hi)
        self.params["gamma"] = min(max(self.params["gamma"], self.gamma_bounds[0]), self.gamma_bounds[1])
        self.model = self.make_thermal_model(env)
        self.cbf = CBFSafetyFilter(self.model, self.use_cbf)
        self.Q_acc = 0.0
        self.Q_sla = 0.0
        self._exits = self._allowed_exits(env)
        self.de = OuterDEOptimizer(self.cfg, self.gamma_bounds, self.seed) if self.use_outer_de else None

    def _allowed_exits(self, env) -> list[int]:
        if not self.use_early_exit:
            return [env.wl.k_static]
        acc = env.acc
        full, lo = env.wl.acc_full, min(acc)
        thr = full - float(self.params["tau"]) * (full - lo)
        ex = [k for k in range(env.K) if acc[k] >= thr - 1e-12]
        return ex or [env.K - 1]

    def outer_update(self, env) -> None:
        if self.de is None:
            return
        self.params.update(self.de.optimize(env, self))
        self._exits = self._allowed_exits(env)

    def begin_step(self, env) -> None:
        self.cbf.prepare(env, self.params["gamma"])

    def marginal_energy(self, env, n: int, k: int) -> float:
        d = env.nominal[n]
        return env.e_edge[n][k] * (env.f[n] ** (d.beta - 1.0)) * env.leak_mult[n]

    def route(self, env) -> tuple[int, int]:
        p = self.params
        V = p["V"] / env.g_ref
        wl = p["w_lat"] / env.sla_s
        sla, Qa, Qs, A, acc = env.sla_s, self.Q_acc, self.Q_sla, env.A_min, env.acc
        exits = self._exits
        best, best_c = (env.CLOUD, exits[-1]), math.inf
        cc = env.pue * env.ci_c_obs / J_PER_KWH
        ctx = env.e_tx * env.ci_net_obs / J_PER_KWH
        for k in exits:
            lat = env.cloud_lat[k]
            c = V * (env.e_cloud[k] * cc + ctx) + Qa * (A - acc[k]) + (Qs if lat > sla else 0.0) + wl * lat
            if c < best_c:
                best_c, best = c, (env.CLOUD, k)
        ce = env.ci_e_obs / J_PER_KWH
        w = env.weight
        cbf = self.cbf
        for n in range(env.M):
            f = env.f[n]
            B = env.backlog_now(n)
            s_row = env.s_edge[n]
            for k in exits:
                lat = (B + s_row[k] * w) / f + env.rtt_edge
                c = (V * self.marginal_energy(env, n, k) * ce + Qa * (A - acc[k])
                     + (Qs if lat > sla else 0.0) + wl * lat)
                if c < best_c and cbf.admissible(env, n, k):
                    best_c, best = c, (n, k)
        return best

    def on_commit(self, env, n: int, k: int, lat: float) -> None:
        w = env.weight
        self.Q_acc = max(self.Q_acc + (env.A_min - env.acc[k]) * w, 0.0)
        self.Q_sla = max(self.Q_sla + ((1.0 if lat > env.sla_s else 0.0) - self.eps) * w, 0.0)

    def clone_for_planning(self, params: dict, shadow_env):
        c = self.__class__.__new__(self.__class__)
        c.__dict__.update(self.__dict__)
        c.params = {**self.params, **params}
        c.use_outer_de = False
        c.de = None
        c.model = self.model.clone()
        c.cbf = CBFSafetyFilter(c.model, self.use_cbf)
        c._exits = c._allowed_exits(shadow_env)
        return c

    def extra_metrics(self) -> dict:
        out = {"final_params": dict(self.params), "gamma_bounds": list(self.gamma_bounds),
               "Q_acc_final": self.Q_acc, "Q_sla_final": self.Q_sla}
        if self.cbf is not None:
            out.update(self.cbf.stats())
        if self.de is not None:
            out["outer_history"] = self.de.history
        return out


def flop_energy_deviation(samples: list, throttled_only: bool = True) -> dict:
    """Compute Spearman rank correlation and relative energy deviation between FLOPs and emissions.
    samples rows: (node, exit, flops, e_actual_J, e_flop_pred_J, gco2, f, T, latency)."""
    rows = [[np.nan if v is None else v for v in r] for r in (samples or [])]
    a = np.array(rows, dtype=float) if rows else np.zeros((0, 9))
    out = {"n_total": int(len(a))}
    if len(a) == 0:
        return out
    edge = a[np.isfinite(a[:, 7])]
    sub = edge[edge[:, 6] < 1.0] if throttled_only else edge
    out["n_edge"] = int(len(edge))
    out["n_throttled"] = int((edge[:, 6] < 1.0).sum()) if len(edge) else 0
    for name, s in (("throttled" if throttled_only else "edge", sub), ("all_edge", edge)):
        if len(s) < 10:
            out[name] = {"n": int(len(s)), "spearman": float("nan"), "energy_deviation": float("nan")}
            continue
        dev = float(np.mean(np.abs(s[:, 3] - s[:, 4]) / np.maximum(s[:, 4], 1e-12)))
        rho = spearmanr(s[:, 2], s[:, 5]).statistic if len(np.unique(s[:, 2])) >= 2 else float("nan")
        out[name] = {"n": int(len(s)), "n_exits": int(len(np.unique(s[:, 2]))),
                     "spearman": float(rho), "energy_deviation": dev}
    return out
