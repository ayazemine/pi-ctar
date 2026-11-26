"""Offline Oracle: future-knowing lower bound via scipy.optimize.milp (HiGHS).

The formal problem (plan Sec. 1.4) is aggregated to `slot_s` (default 60 s) slots:
  variables  y[s,n,k] >= 0   requests of slot s routed to target n (edge 0..M-1, cloud M) with exit k
             T[s,n]          edge sink temperature at the start of slot s (die = sink + R_jc P_dyn)
  min   sum_s  CI_e[s] * sum_n slot*(P_idle + sum_k y e_dyn/slot + alpha((T[s]+T[s+1])/2 - Ta[s]))
             + sum_k y[s,M,k] (e_cloud PUE CI_c[s] + e_tx CI_net[s])
  s.t.  sum_{n,k} y[s,n,k] = lambda[s]                         (all requests served)
        sum_k y[s,n,k] s_edge[n,k] <= rho_max * slot           (capacity / SLA proxy)
        T[s+1,n] = Ta'[s] + rho_n (T[s,n]-Ta'[s]) + b_n P_dyn[s,n] (exact RC, leakage in g_eff,
                                                                 Ta' = effective ambient of node n)
        kappa T[s+1,n] + R_jc P_dyn[s,n] <= T_crit + alpha R_jc Ta'[s]  (die temperature T_s + R_jc P_total;
                                                                 thermal safety; throttling
                                                                 region T > T_crit never entered -> exact)
        sum y Acc_k >= A_min sum lambda                        (average accuracy)
        y[s,M,k] = 0 if cloud latency of exit k > L_SLA
Default: continuous y (LP relaxation) -> valid lower bound of the aggregated problem
("relaxed-problem lower bound" in the paper). `oracle.integer: true` makes y integer (true MILP).
It uses the *plant* parameters of the seed and the true future carbon / workload, E_ctrl = 0.

`margin` > 0 ("OracleRobust"): the die limit becomes T_crit - delta_i, i.e. the same robustness margin the
proposed controller must keep because its one-step model error is only known to be <= delta_i. The gap
Oracle -> OracleRobust is the price of robustness to the measured model error; OracleRobust -> controller is the
remaining (online, myopic) suboptimality.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from env.thermal_rc import J_PER_KWH


def solve_oracle(env, cfg: dict, robust: bool = False) -> dict:
    oc = cfg["oracle"]
    slot = float(oc["slot_s"])
    sps = max(1, int(round(slot / env.dt)))
    sc = env.scenario
    S = env.n_steps // sps
    M, K, N = env.M, env.K, env.M + 1
    trim = S * sps

    def slot_mean(a):
        return np.asarray(a[:trim]).reshape(S, sps).mean(1)

    lam = np.asarray(sc.rate[:trim]).reshape(S, sps).sum(1) * env.dt
    ci_e = slot_mean(sc.ci_edge_true)
    ci_c = slot_mean(sc.ci_cloud_true)
    mode = cfg["network"].get("ci", "mean")
    ci_n = ci_e if mode == "edge" else ci_c if mode == "cloud" else 0.5 * (ci_e + ci_c)
    Ta = slot_mean(sc.t_amb)

    nY = S * N * K
    nvar = nY + (S + 1) * M

    def yi(s, n, k):
        return s * N * K + n * K + k

    def ti(s, n):
        return nY + s * M + n

    def t_lim(n):                                          # die temperature limit of node n
        return env.plant[n].T_crit - (env.nominal[n].delta_c if robust else 0.0)

    c = np.zeros(nvar)
    const = 0.0
    coef = [p.step_coeffs(slot) for p in env.plant]
    for s in range(S):
        for n in range(M):
            p = env.plant[n]
            for k in range(K):
                c[yi(s, n, k)] += env.e_edge[n][k] * ci_e[s] / J_PER_KWH
            const += p.P_idle * slot * ci_e[s] / J_PER_KWH
            a = 0.5 * p.alpha * slot * ci_e[s] / J_PER_KWH
            c[ti(s, n)] += a
            c[ti(s + 1, n)] += a
            const -= p.alpha * p.ta(Ta[s]) * slot * ci_e[s] / J_PER_KWH
        for k in range(K):
            c[yi(s, M, k)] += (env.e_cloud[k] * env.pue * ci_c[s] + env.e_tx * ci_n[s]) / J_PER_KWH

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for s in range(S):                                     # demand
        for n in range(N):
            for k in range(K):
                rows.append(r); cols.append(yi(s, n, k)); vals.append(1.0)
        lo.append(lam[s]); hi.append(lam[s]); r += 1
    rho_max = float(oc["rho_max"])
    for s in range(S):                                     # capacity
        for n in range(M):
            for k in range(K):
                rows.append(r); cols.append(yi(s, n, k)); vals.append(env.s_edge[n][k])
            lo.append(-np.inf); hi.append(rho_max * slot); r += 1
    for s in range(S):                                     # thermal dynamics (equality)
        for n in range(M):
            p = env.plant[n]
            rho, b = coef[n]
            rows += [r, r]; cols += [ti(s + 1, n), ti(s, n)]; vals += [1.0, -rho]
            for k in range(K):
                rows.append(r); cols.append(yi(s, n, k)); vals.append(-b * env.e_edge[n][k] / slot)
            rhs = p.ta(Ta[s]) * (1.0 - rho) + b * p.P_idle
            lo.append(rhs); hi.append(rhs); r += 1
    for s in range(S):                                     # die temperature limit
        for n in range(M):
            p = env.plant[n]
            if p.R_jc <= 0.0:
                continue                                   # die = sink: covered by the variable bound
            rows.append(r); cols.append(ti(s + 1, n)); vals.append(1.0 + p.alpha * p.R_jc)
            for k in range(K):
                rows.append(r); cols.append(yi(s, n, k)); vals.append(p.R_jc * env.e_edge[n][k] / slot)
            lo.append(-np.inf); hi.append(t_lim(n) - p.R_jc * p.P_idle + p.alpha * p.R_jc * p.ta(Ta[s])); r += 1
    for s in range(S):                                     # average accuracy
        for n in range(N):
            for k in range(K):
                rows.append(r); cols.append(yi(s, n, k)); vals.append(env.acc[k])
    lo.append(env.A_min * float(lam.sum())); hi.append(np.inf); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()

    lb = np.zeros(nvar)
    ub = np.full(nvar, np.inf)
    sla_ban = []
    for s in range(S):
        for k in range(K):
            if env.cloud_lat[k] > env.sla_s:
                sla_ban.append(yi(s, M, k))
            for n in range(M):
                if env.s_edge[n][k] + env.rtt_edge > env.sla_s:
                    sla_ban.append(yi(s, n, k))
    ub[sla_ban] = 0.0
    for n in range(M):
        T0 = env.Ts[n]                                     # oracle knows the plant state
        lb[ti(0, n)] = ub[ti(0, n)] = T0
        for s in range(1, S + 1):
            lb[ti(s, n)] = -np.inf
            ub[ti(s, n)] = t_lim(n)
    integrality = np.zeros(nvar)
    if oc.get("integer", False):
        integrality[:nY] = 1

    t0 = time.time()
    res = milp(c, constraints=[LinearConstraint(A, lo, hi)], bounds=Bounds(lb, ub), integrality=integrality,
               options={"time_limit": float(oc["time_limit_s"]), "disp": False})
    sla_relaxed = False
    if res.x is None and sla_ban:
        # Hard SLA bans make the problem infeasible (e.g. demand above edge capacity while every cloud
        # exit misses the SLA). Dropping them enlarges the feasible set, so the optimum is still a
        # valid carbon lower bound; it is flagged so that the paper can state it.
        ub[sla_ban] = np.inf
        res = milp(c, constraints=[LinearConstraint(A, lo, hi)], bounds=Bounds(lb, ub), integrality=integrality,
                   options={"time_limit": float(oc["time_limit_s"]), "disp": False})
        sla_relaxed = True
    solve_s = time.time() - t0
    if res.x is None:
        return {"oracle_status": int(res.status), "oracle_message": str(res.message), "solve_time_s": solve_s,
                "feasible": False}
    x = res.x
    y = x[:nY].reshape(S, N, K)
    T = x[nY:].reshape(S + 1, M)
    for n in range(M):                                     # report die temperatures
        p = env.plant[n]
        P_dyn = p.P_idle + (y[:, n, :] * np.asarray(env.e_edge[n])).sum(axis=1) / slot
        T[1:, n] += p.R_jc * (P_dyn + p.alpha * np.maximum(0.0, T[1:, n] - p.ta(Ta)))
    n_req = float(lam.sum())
    g_cloud = float(sum(y[s, M, k] * env.e_cloud[k] * env.pue * ci_c[s] for s in range(S) for k in range(K))) / J_PER_KWH
    g_tx = float(sum(y[s, M, :].sum() * env.e_tx * ci_n[s] for s in range(S))) / J_PER_KWH
    g_total = float(res.fun + const)
    acc_mean = float((y.sum(axis=(0, 1)) * np.asarray(env.acc)).sum() / max(n_req, 1e-9))
    return {
        "feasible": True, "oracle_status": int(res.status), "oracle_message": str(res.message),
        "solve_time_s": solve_s, "relaxation": not oc.get("integer", False), "sla_relaxed": sla_relaxed,
        "robust_margin": [float(env.nominal[n].delta_c) if robust else 0.0 for n in range(M)],
        "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
        "n_requests": n_req, "gco2_total": g_total, "gco2_per_req": g_total / max(n_req, 1e-9),
        "gco2_cloud": g_cloud, "gco2_tx": g_tx, "gco2_edge": g_total - g_cloud - g_tx, "gco2_ctrl": 0.0,
        "acc_mean": acc_mean, "acc_full": env.wl.acc_full, "acc_loss": env.wl.acc_full - acc_mean,
        "A_min": env.A_min, "edge_share": float(y[:, :M, :].sum() / max(n_req, 1e-9)),
        "exit_share": (y.sum(axis=(0, 1)) / max(n_req, 1e-9)).tolist(),
        "max_temp_c": T.max(axis=0).tolist(), "thermal_violation_rate": 0.0,
        "sla_violation_rate": None, "latency_p99_ms": None, "decision_us_mean": None,
        "sim_hours": S * slot / 3600.0, "g_ref": env.g_ref,
    }
