"""Discrete-time Control Barrier Function (CBF) thermal safety filter.

Robust discrete CBF (plan Sec. 1.3, assumption V3), h(T) = T_crit - T >= 0:
    T_hat(t+1) + delta_i <= T_crit,i + (1 - gamma) (T_i(t) - T_crit,i),     gamma in (0, 1)
where T_hat is the controller's one-step prediction and delta_i bounds its one-step error
|T(t+1) - T_hat(t+1)| <= delta_i. The true state then satisfies h(t+1) >= (1 - gamma) h(t), so
{T <= T_crit} is forward invariant.
(The plan's original form "nominal CBF on T'_c = T_crit - delta" is NOT robust: a persistent one-step
error e gives the fixed point h* = -e/gamma, i.e. the error is amplified by 1/gamma ~ C/(g dt); with
5 % plant mismatch it produced T > T_crit in 23-29 % of the steps.)

With the junction-offset RC model (env/thermal_rc.py; T_s = T - R_jc P_meas is reconstructed from
the measured die temperature T and the measured total power, T_a' = effective ambient)
    T(t+1) = T_a' + rho_d (T_s - T_a') + b_d P_dyn,   rho_d = kappa rho, b_d = kappa b + R_jc, kappa = 1 + alpha R_jc
this is a linear upper bound on the step's (non-leakage) power:
    P_dyn <= P_safe(T, T_s) = [T_crit + (1 - gamma)(T - T_crit) - delta - T_a' - rho_d (T_s - T_a')] / b_d
(R_jc = 0 gives the plan's first-order form with T_s = T, rho_d = rho, b_d = b.)

Assumptions checked numerically by `verify_assumptions` (Proposition V1-V4); x = T_s - T_a', D = T_crit - T_a',
y = R_jc P_meas >= R_jc P_idle the die offset of the current state, safe set x + y <= D, D' = D - R_jc P_idle:
  V1  alpha R_th < 1 and kappa rho < 1        (no thermal runaway)
  V2  the "all-to-cloud" action (P_dyn = P_idle) satisfies the robust CBF on the whole safe set.
      The condition is affine in (x, y) with negative slope in y, so its worst case is y = R_jc P_idle
      and an end point of x:
        (a) x = D':  (1 - rho_d) D' >= (b_d - R_jc) P_idle + delta   (gamma-independent: one step of
                    idle cooling at T_crit must exceed the model error, delta <= delta_max)
        (b) x = 0:   gamma >= ((b_d - R_jc) P_idle + delta) / D'
      Any gamma in [gamma_lo, 1) is admissible; the plan's Euler bound dt/C (1/R - alpha) is only reported.
  V3  delta_i bounds the one-step prediction error of the controller's model (held-out telemetry).
  V4  the filter projects the discrete (node, exit) action set onto the admissible subset;
      the cloud action is never filtered, so the subset is non-empty by V2.

Spill-over handling (implementation detail needed for V2 in a queueing system): work admitted in
step t that cannot finish in t spills into t+1. Admission therefore also checks that the spilled
energy is admissible at t+1 for every reachable *true* T(t+1) in
[T_hat_lo - delta, T_crit + (1 - gamma)(T - T_crit)] (two-step guard; T_s(t+1) = T(t+1) - R_jc P_dyn(t)) and that the spill fits into one
step, so that "all-to-cloud" remains feasible at t+1 and the edge queue is empty at t+2.
"""
from __future__ import annotations

import math


def cbf_upper(T: float, Tcrit: float, gamma: float, delta: float = 0.0) -> float:
    """Largest admissible *predicted* T(t+1); with delta = 0 it is the bound on the true T(t+1)."""
    return Tcrit + (1.0 - gamma) * (T - Tcrit) - delta


def p_safe(T: float, Ts: float, Ta: float, rho_d: float, b_d: float, Tcrit: float, gamma: float,
           delta: float) -> float:
    """Largest admissible P_dyn of the coming step (T: measured die temp., Ts: sink state, Ta: effective
    ambient, (rho_d, b_d) = DeviceParams.die_coeffs(dt))."""
    return (cbf_upper(T, Tcrit, gamma, delta) - Ta - rho_d * (Ts - Ta)) / b_d


def verify_assumptions(devices, dt: float, t_amb_max: float, t_amb_ref: float | None = None) -> dict:
    """Numerical verification of V1-V3 for calibrated devices; returns the admissible gamma interval."""
    out = {"dt": dt, "t_amb_max": t_amb_max, "devices": {}}
    lo_all, ok_all = 0.0, True
    for d in devices:
        aR = d.alpha * d.R_th
        v1 = aR < 1.0
        rec = {"alpha_R": aR, "V1_alpha_R_lt_1": v1, "delta_c": d.delta_c,
               "T_crit": d.T_crit, "T_throttle": d.T_throttle}
        if not v1:
            rec["feasible"] = False
            out["devices"][d.key] = rec
            ok_all = False
            continue
        g = d.g_eff
        rho, b = d.step_coeffs(dt)
        rho_d, b_d = d.die_coeffs(dt)
        Ta = d.ta(t_amb_max)
        D = d.T_crit - Ta - d.R_jc * d.P_idle            # headroom of the sink state at idle (D')
        delta_max = (1.0 - rho_d) * D - (b_d - d.R_jc) * d.P_idle
        v2a = d.delta_c <= delta_max and rho_d < 1.0
        gamma_lo = ((b_d - d.R_jc) * d.P_idle + d.delta_c) / D if D > 0 else math.inf
        rec.update({"g_eff": g, "rho": rho, "b": b, "rho_d": rho_d, "b_d": b_d, "R_jc": d.R_jc, "T_amb_eff_max": Ta,
                    "T_eq_idle_at_tamb_max": Ta + d.P_idle / g + d.R_jc * d.P_idle,
                    "delta_max_V2a": delta_max, "V2a_idle_cooling_exceeds_delta": v2a,
                    "gamma_lo": gamma_lo, "gamma_hi_plan_euler": dt / d.C_th * (1.0 / d.R_th - d.alpha),
                    "V3_Tcrit_below_throttle": d.T_crit <= d.T_throttle})
        feas = v2a and gamma_lo < 1.0
        rec["feasible"] = feas
        ok_all &= feas
        lo_all = max(lo_all, gamma_lo)
        out["devices"][d.key] = rec
    lo = min(lo_all * 1.05 if lo_all > 0 else 1e-4, 0.5)
    out["gamma_interval"] = [lo, 0.999]
    out["all_feasible"] = bool(ok_all)
    if not ok_all:
        out["note"] = ("V2a violated (delta exceeds one step of idle cooling at T_crit): invariance of T <= T_crit "
                       "is not certified; nodes then close below T_crit. Reduce delta (better model / sensor "
                       "filtering) or increase the CBF step dt.")
    return out


def gamma_bounds_for(env) -> tuple[float, float]:
    cfg = env.cfg
    amb = cfg["ambient"]
    t_amb_max = amb["base_c"] + amb["diurnal_amp_c"] + amb["ood_offset_c"]
    rep = verify_assumptions(env.nominal, env.dt, t_amb_max)
    lo, hi = rep["gamma_interval"]
    return float(lo), float(hi)


class CBFSafetyFilter:
    """Wraps a thermal model (grey-box RC or black-box MLP) that implements
    prepare(env, gamma) and admissible(env, n, k)."""

    def __init__(self, model, enabled: bool = True):
        self.model = model
        self.enabled = enabled
        self.infeasible_node_steps = 0
        self.rejections = 0

    def prepare(self, env, gamma: float) -> None:
        if not self.enabled:
            return
        self.model.prepare(env, gamma)
        self.infeasible_node_steps += self.model.n_infeasible_now

    def admissible(self, env, n: int, k: int) -> bool:
        if not self.enabled:
            return True
        ok = self.model.admissible(env, n, k)
        if not ok:
            self.rejections += 1
        return ok

    def stats(self) -> dict:
        return {"cbf_enabled": self.enabled, "cbf_infeasible_node_steps": self.infeasible_node_steps,
                "cbf_rejections": self.rejections}
