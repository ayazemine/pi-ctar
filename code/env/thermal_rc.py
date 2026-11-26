"""Leakage-aware RC thermal plant with junction offset + throttling + cloud PUE + network energy environment.

Thermal model (Section 1.2 of the plan, extended after the RTX 3090 calibration), per edge device i:

    sink / package (slow state):  C_th dT_s/dt = P_dyn + alpha (T_s - T_a') - (T_s - T_a') / R_th
                                             = P_dyn - g_eff (T_s - T_a'),   g_eff = 1/R_th - alpha (V1: alpha R_th < 1)
    die (measured, quasi-static): T = T_s + R_jc P,   P = P_dyn + alpha (T_s - T_a')  (total power)
    effective ambient:            T_a' = T_amb + T_amb_offset   (inlet air pre-heated inside the chassis)

The die-to-sink time constant (< 1 s on a GPU) is far below the controller step, so the die offset is
algebraic. Real telemetry showed a 16 K die jump within 1 s of a load step, which a single RC node
cannot represent (5 s prediction error 18.6 K -> 5.4 K with the offset). R_jc = 0 and offset 0 give
the plan's original first-order model. Exact discretisation for piecewise-constant P_dyn over dt:

    T_s(t+1) = T_a' + rho (T_s(t) - T_a') + b P_dyn,   rho = exp(-g_eff dt / C_th),  b = (1 - rho) / g_eff
    T(t+1)   = T_a' + rho_d (T_s(t) - T_a') + b_d P_dyn, rho_d = kappa rho, b_d = kappa b + R_jc,
                                                         kappa = 1 + alpha R_jc          (die_coeffs)

The controller reconstructs the slow state from measurements: T_s = T - R_jc P_meas (measured total
power at the end of the previous step).
Total edge electrical power = P_dyn + P_leak, P_leak = alpha (T_s - T_a').
Throttling: f = 1 below T_throttle, else f = f_min + (1 - f_min) exp(-k (T - T_throttle)).
Latency of edge work scales with 1/f; dynamic energy per unit work scales with f^(beta-1).

Carbon (gCO2eq), energies in J, CI in gCO2/kWh:
    E_edge CI_edge + E_cloud PUE CI_cloud + E_tx CI_net + E_ctrl CI_edge
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

J_PER_KWH = 3.6e6

# latency histogram: bin 0 = [0, 1e-4 s], then 400 log bins per decade up to 1e3 s
_LOG_LO = -4.0
_BPD = 400
N_LAT_BINS = 7 * _BPD + 2


def _lat_bin(x: float) -> int:
    if x <= 1e-4:
        return 0
    i = int((math.log10(x) - _LOG_LO) * _BPD) + 1
    return i if i < N_LAT_BINS else N_LAT_BINS - 1


def _bin_value(i: int) -> float:
    if i == 0:
        return 1e-4
    return 10 ** (_LOG_LO + (i - 0.5) / _BPD)


# ---------------------------------------------------------------- device parameters
@dataclass
class DeviceParams:
    key: str
    R_th: float          # K/W
    C_th: float          # J/K
    alpha: float         # W/K   leakage slope
    P_idle: float        # W
    p1: float            # W     dynamic power at u=1, f=1 above idle (load-generator fit)
    beta: float          # power-frequency exponent
    T_crit: float        # degC  safety limit enforced by the CBF (below hardware slowdown)
    T_throttle: float    # degC  hardware throttling onset
    f_min: float
    k_throttle: float    # 1/K
    delta_c: float       # robust CBF margin = max one-step model error on held-out telemetry [K]
    R_jc: float = 0.0    # K/W   die-to-sink offset per W of non-leakage power
    T_amb_offset: float = 0.0   # K  effective inlet temperature above the room ambient

    @classmethod
    def from_calibration(cls, key: str, d: dict, envelope: dict | None = None,
                         default_throttle: dict | None = None) -> "DeviceParams":
        env = envelope or {}
        dfl = default_throttle or {}
        T_thr = env.get("t_throttle_c") or d.get("T_throttle") or d.get("T_slowdown")
        T_crit = env.get("t_crit_c") or d["T_crit"]
        if T_thr is None:
            raise KeyError(f"{key}: no T_throttle / T_slowdown in calibration")
        return cls(key=key, R_th=float(d["R_th"]), C_th=float(d["C_th"]), alpha=float(d["alpha"]),
                   P_idle=float(d["P_idle"]), p1=float(d.get("p1", 0.0)), beta=float(d.get("beta", 2.5)),
                   T_crit=float(T_crit), T_throttle=float(T_thr),
                   f_min=float(d.get("f_min") or dfl.get("f_min", 0.6)),
                   k_throttle=float(d.get("k_throttle") or dfl.get("k_throttle", 0.15)),
                   delta_c=float(d.get("delta_c", 0.5)), R_jc=float(d.get("R_jc", 0.0)),
                   T_amb_offset=float(d.get("T_amb_offset", 0.0)))

    @property
    def g_eff(self) -> float:
        return 1.0 / self.R_th - self.alpha

    def step_coeffs(self, dt: float) -> tuple[float, float]:
        g = self.g_eff
        if g <= 0:
            raise ValueError(f"{self.key}: alpha*R_th = {self.alpha * self.R_th:.3f} >= 1 "
                             f"(assumption V1 violated: thermal runaway)")
        rho = math.exp(-g * dt / self.C_th)
        return rho, (1.0 - rho) / g

    def die_coeffs(self, dt: float) -> tuple[float, float]:
        """(rho_d, b_d): T(t+1) = T_a' + rho_d (T_s(t) - T_a') + b_d P_dyn  (die temperature, one step)."""
        rho, b = self.step_coeffs(dt)
        kappa = 1.0 + self.alpha * self.R_jc
        return kappa * rho, kappa * b + self.R_jc

    def sink_from_die(self, T: float, P_dyn: float, Ta_eff: float) -> float:
        """Invert T = T_s + R_jc (P_dyn + alpha (T_s - T_a')) for T_s."""
        return Ta_eff + (T - Ta_eff - self.R_jc * P_dyn) / (1.0 + self.alpha * self.R_jc)

    def ta(self, t_amb_room: float) -> float:
        """Effective ambient of this device."""
        return t_amb_room + self.T_amb_offset

    def leak_multiplier(self) -> float:
        """Steady-state total-power increase per W of dynamic power: 1 / (1 - alpha R_th)."""
        return 1.0 / (1.0 - self.alpha * self.R_th)

    def throttle_factor(self, T: float) -> float:
        if T <= self.T_throttle:
            return 1.0
        return self.f_min + (1.0 - self.f_min) * math.exp(-self.k_throttle * (T - self.T_throttle))

    def perturbed(self, rng: np.random.Generator, frac: float) -> "DeviceParams":
        if frac <= 0:
            return replace(self)
        u = rng.uniform(-frac, frac, size=4)
        return replace(self, R_th=self.R_th * (1 + u[0]), C_th=self.C_th * (1 + u[1]),
                       alpha=self.alpha * (1 + u[2]), R_jc=self.R_jc * (1 + u[3]))


@dataclass
class WorkloadInfo:
    name: str
    acc: list            # accuracy per exit (ascending cost order)
    flops: list          # FLOPs per request per exit
    request_bytes: float
    acc_full: float
    A_min: float
    k_static: int        # cheapest exit with acc >= A_min (exit used by non-adaptive baselines)


# ---------------------------------------------------------------- environment
class EdgeCloudEnv:
    """Discrete-time (dt) edge-cloud plant with per-request routing inside each step.

    Usage per step:  n = env.begin_step(); for each request: (node, exit) = router(env);
                     env.commit(node, exit, decision_ns); ...; env.end_step()
    Node indices 0..M-1 are edge devices, index M (= env.CLOUD) is the cloud.
    Arrival instants inside a step are uniformly random; edge queues are drained continuously.
    """

    def __init__(self, *, nominal: list[DeviceParams], plant: list[DeviceParams],
                 s_edge: list[list[float]], e_edge: list[list[float]],
                 s_cloud: list[float], e_cloud: list[float], wl: WorkloadInfo,
                 scenario, cfg: dict, seed: int, weight: float = 1.0, record: bool = True,
                 process_noise: float | None = None, store_samples: bool = False):
        sim = cfg["sim"]
        self.cfg = cfg
        self.seed = int(seed)
        self.dt = float(scenario.dt)
        self.M = len(nominal)
        self.K = len(wl.acc)
        self.CLOUD = self.M
        self.nominal, self.plant = nominal, plant
        self.s_edge, self.e_edge = s_edge, e_edge
        self.s_cloud, self.e_cloud = s_cloud, e_cloud
        self.wl, self.acc, self.A_min = wl, list(wl.acc), wl.A_min
        self.weight = float(weight)
        self.record = record
        self.store_samples = store_samples
        self.sla_s = cfg["qos"]["sla_ms"] / 1000.0
        self.rtt_edge = cfg["edge"]["rtt_ms"] / 1000.0
        cl = cfg["cloud"]
        self.pue = float(cl["pue"])
        tx_time = wl.request_bytes * 8.0 / (cl["bandwidth_mbps"] * 1e6)
        self.cloud_lat = [cl["rtt_ms"] / 1000.0 + tx_time + s for s in s_cloud]
        self.e_tx = wl.request_bytes / 1e9 * cfg["network"]["energy_kwh_per_gb"] * J_PER_KWH
        self.net_ci_mode = cfg["network"].get("ci", "mean")
        self.ctrl_power = float(sim["ctrl_power_w"])
        self.ctrl_mode = sim.get("ctrl_energy_mode", "measured")
        self.ctrl_fixed_ns = float(sim.get("ctrl_fixed_us", 20.0)) * 1000.0
        self.process_noise = sim["process_noise_c"] if process_noise is None else process_noise
        self.leak_mult = [d.leak_multiplier() for d in nominal]
        self._plant_coef = [p.step_coeffs(self.dt) for p in plant]
        # normaliser: carbon of one full-model cloud request at 400 g/kWh
        self.g_ref = (e_cloud[-1] * self.pue + self.e_tx) * 400.0 / J_PER_KWH

        # independent random streams -> common random numbers across methods
        self.rng_arr = np.random.default_rng([self.seed, 1])
        self.rng_noise = np.random.default_rng([self.seed, 2])
        self.rng_aux = np.random.default_rng([self.seed, 3])

        self.scenario = scenario
        self.n_steps = scenario.n_steps
        Ta0 = float(scenario.t_amb[0])
        M = self.M
        self.Ts = [p.ta(Ta0) for p in plant]                     # plant sink state (not observed)
        self.P_last = [p.P_idle for p in plant]                  # measured non-leakage power of the last step
        self.P_last_meas = [p.P_idle for p in plant]             # measured total power of the last step
        self.T = [self.Ts[n] + plant[n].R_jc * plant[n].P_idle for n in range(M)]   # measured die temperature
        self.f = [1.0] * M
        self.backlog = [0.0] * M      # remaining work in nominal (f=1) seconds
        self.backlog_e = [0.0] * M    # pending dynamic energy [J] (f-scaled at admission)
        self.last_tau = [0.0] * M
        self.done_w = [0.0] * M
        self.done_e = [0.0] * M
        self.t = 0
        self.tau = 0.0
        self._taus: list = []
        self._i = 0
        self._n = 0
        self.t_amb = Ta0
        self.rate_now = 0.0
        self.ci_e_obs = self.ci_c_obs = self.ci_net_obs = 0.0
        self._ci_e = self._ci_c = self._ci_net = 0.0

        self.m = dict(n_req=0.0, acc_sum=0.0, sla_viol=0.0, n_edge=0.0,
                      g_edge=0.0, g_cloud=0.0, g_tx=0.0, g_ctrl=0.0,
                      e_edge=0.0, e_edge_dyn=0.0, e_edge_idle=0.0, e_edge_leak=0.0,
                      e_cloud=0.0, e_tx=0.0, e_ctrl=0.0,
                      decision_ns=0.0, n_decisions=0, decision_ns_max=0.0,
                      step_ctrl_ns=0.0, outer_ns=0.0, n_outer=0, service_s_sum=0.0,
                      thermal_viol_node_steps=0, thermal_viol_any_steps=0, throttle_node_steps=0, steps=0)
        self.exit_counts = [0.0] * self.K
        self.lat_hist = [0.0] * N_LAT_BINS
        self.max_T = list(self.T)
        self.samples: list = []
        self._seen = 0
        self.res_size = int(sim.get("reservoir_size", 20000))
        self.ts_every = max(1, int(round(sim.get("timeseries_resolution_s", 60) / self.dt)))
        self.ts: dict = {k: [] for k in ("t_h", "ci_edge", "ci_cloud", "T", "f", "edge_share",
                                          "acc", "gco2", "n_req")}
        self._iv = dict(n=0.0, edge=0.0, acc=0.0, g0=0.0)
        # FLOP-proportional energy reference per node: J/FLOP of the full exit at nominal state
        self._j_per_flop = [(e_edge[n][-1] + nominal[n].P_idle * s_edge[n][-1]) / max(wl.flops[-1], 1.0)
                            for n in range(M)]

    # ------------------------------------------------------------ pickling (checkpoints)
    def __getstate__(self):
        st = self.__dict__.copy()
        st["scenario"] = None            # large arrays are rebuilt deterministically on resume
        return st

    def attach_scenario(self, scenario) -> None:
        self.scenario = scenario

    # ------------------------------------------------------------ step interface
    @property
    def done(self) -> bool:
        return self.t >= self.n_steps

    def begin_step(self) -> int:
        t = self.t
        sc = self.scenario
        self._ci_e = float(sc.ci_edge_true[t])
        self._ci_c = float(sc.ci_cloud_true[t])
        self.ci_e_obs = float(sc.ci_edge_obs[t])
        self.ci_c_obs = float(sc.ci_cloud_obs[t])
        self._ci_net = self._net(self._ci_e, self._ci_c)
        self.ci_net_obs = self._net(self.ci_e_obs, self.ci_c_obs)
        self.t_amb = float(sc.t_amb[t])
        self.rate_now = float(sc.rate[t])
        lam = self.rate_now * self.dt / self.weight
        n = int(self.rng_arr.poisson(lam)) if lam > 0 else 0
        self._taus = (np.sort(self.rng_arr.random(n)) * self.dt).tolist() if n else []
        self._n, self._i = n, 0
        self.tau = self._taus[0] if n else self.dt
        return n

    def _net(self, ce: float, cc: float) -> float:
        if self.net_ci_mode == "edge":
            return ce
        if self.net_ci_mode == "cloud":
            return cc
        return 0.5 * (ce + cc)

    def backlog_now(self, n: int) -> float:
        """Remaining nominal work on edge node n at the current arrival instant (no mutation)."""
        b = self.backlog[n]
        if b <= 0.0:
            return 0.0
        done = self.f[n] * (self.tau - self.last_tau[n])
        return b - done if b > done else 0.0

    def busy_fraction_now(self, n: int) -> float:
        """Estimated utilisation of node n in the current step (done + still executable work)."""
        w_this, _, _, _ = self.pending_split(n, 0.0, 0.0)
        return min(1.0, w_this / (self.dt * self.f[n]))

    def _advance(self, n: int, tau: float) -> None:
        el = tau - self.last_tau[n]
        if el <= 0:
            return
        b = self.backlog[n]
        if b > 0:
            done = min(b, self.f[n] * el)
            de = self.backlog_e[n] * (done / b)
            self.backlog[n] = b - done
            self.backlog_e[n] -= de
            self.done_w[n] += done
            self.done_e[n] += de
        self.last_tau[n] = tau

    def pending_split(self, n: int, add_w: float, add_e: float) -> tuple[float, float, float, float]:
        """If (add_w work, add_e energy) is admitted to node n now, return
        (work executed in this step, dyn. energy in this step, work spilled to next step, energy spilled)."""
        b, be = self.backlog[n], self.backlog_e[n]
        dw, de = self.done_w[n], self.done_e[n]
        el = self.tau - self.last_tau[n]
        if el > 0 and b > 0:
            done = min(b, self.f[n] * el)
            fr = done / b
            dw += done
            de += be * fr
            b -= done
            be -= be * fr
        B, E = b + add_w, be + add_e
        cap = self.f[n] * (self.dt - self.tau)
        if B <= cap:
            return dw + B, de + E, 0.0, 0.0
        fr = cap / B
        return dw + cap, de + E * fr, B - cap, E * (1.0 - fr)

    def commit(self, n: int, k: int, decision_ns: float = 0.0) -> float:
        w = self.weight
        m = self.m
        if n < self.M:
            self._advance(n, self.tau)
            f = self.f[n]
            p = self.plant[n]
            s = self.s_edge[n][k] * w
            e = self.e_edge[n][k] * w * (f ** (p.beta - 1.0))
            self.backlog[n] += s
            self.backlog_e[n] += e
            lat = self.backlog[n] / f + self.rtt_edge
            m["n_edge"] += w
            self._iv["edge"] += w
            service = s / f
            if self.store_samples:
                leak = p.alpha * max(0.0, self.Ts[n] - p.ta(self.t_amb))
                e_attr = (e + (p.P_idle + leak) * s / f) / w
                g_attr = e_attr * self._ci_e / J_PER_KWH
                e_nom = self.wl.flops[k] * self._j_per_flop[n]
                self._sample((n, k, self.wl.flops[k], e_attr, e_nom, g_attr, f, self.T[n], lat))
        else:
            lat = self.cloud_lat[k]
            ec = self.e_cloud[k] * w * self.pue
            etx = self.e_tx * w
            m["e_cloud"] += ec
            m["e_tx"] += etx
            m["g_cloud"] += ec * self._ci_c / J_PER_KWH
            m["g_tx"] += etx * self._ci_net / J_PER_KWH
            service = self.s_cloud[k] * w
            if self.store_samples:
                e_attr = ec / w + self.e_tx
                g_attr = (ec / w * self._ci_c + self.e_tx * self._ci_net) / J_PER_KWH
                self._sample((n, k, self.wl.flops[k], e_attr, e_attr, g_attr, 1.0, float("nan"), lat))
        dns = decision_ns if self.ctrl_mode == "measured" else self.ctrl_fixed_ns
        if dns:
            ectl = self.ctrl_power * dns * 1e-9
            m["e_ctrl"] += ectl
            m["g_ctrl"] += ectl * self._ci_e / J_PER_KWH
            m["decision_ns"] += dns
            if dns > m["decision_ns_max"]:
                m["decision_ns_max"] = dns
        m["n_decisions"] += 1
        m["n_req"] += w
        m["acc_sum"] += self.acc[k] * w
        if lat > self.sla_s:
            m["sla_viol"] += w
        m["service_s_sum"] += service
        self.lat_hist[_lat_bin(lat)] += w
        self.exit_counts[k] += w
        self._iv["n"] += w
        self._iv["acc"] += self.acc[k] * w
        self._i += 1
        self.tau = self._taus[self._i] if self._i < self._n else self.dt
        return lat

    def add_overhead_ns(self, ns: float, kind: str = "step") -> None:
        """Control computation outside per-request decisions (per-step preparation, outer loop)."""
        if self.ctrl_mode != "measured":
            return
        key = "outer_ns" if kind == "outer" else "step_ctrl_ns"
        self.m[key] += ns
        if kind == "outer":
            self.m["n_outer"] += 1
        e = self.ctrl_power * ns * 1e-9
        self.m["e_ctrl"] += e
        self.m["g_ctrl"] += e * (self._ci_e or float(self.scenario.ci_edge_true[min(self.t, self.n_steps - 1)])) / J_PER_KWH

    def end_step(self) -> None:
        dt, Ta, m = self.dt, self.t_amb, self.m
        any_viol = False
        for n in range(self.M):
            self._advance(n, dt)
            p = self.plant[n]
            rho, b = self._plant_coef[n]
            e_dyn = self.done_e[n]
            P_dyn = p.P_idle + e_dyn / dt
            Tan = p.ta(Ta)
            S0 = self.Ts[n]
            S1 = Tan + rho * (S0 - Tan) + b * P_dyn
            if self.process_noise > 0:
                S1 += self.process_noise * float(self.rng_noise.standard_normal())
            leak_end = p.alpha * max(0.0, S1 - Tan)
            T1 = S1 + p.R_jc * (P_dyn + leak_end)
            leak = p.alpha * max(0.0, 0.5 * (S0 + S1) - Tan)
            self.Ts[n] = S1
            self.P_last[n] = P_dyn
            self.P_last_meas[n] = P_dyn + leak_end
            e_idle, e_leak = p.P_idle * dt, leak * dt
            e = e_idle + e_dyn + e_leak
            m["e_edge"] += e
            m["e_edge_dyn"] += e_dyn
            m["e_edge_idle"] += e_idle
            m["e_edge_leak"] += e_leak
            m["g_edge"] += e * self._ci_e / J_PER_KWH
            self.T[n] = T1
            self.f[n] = p.throttle_factor(T1)
            if T1 > p.T_crit:
                m["thermal_viol_node_steps"] += 1
                any_viol = True
            if self.f[n] < 1.0:
                m["throttle_node_steps"] += 1
            if T1 > self.max_T[n]:
                self.max_T[n] = T1
            self.done_w[n] = 0.0
            self.done_e[n] = 0.0
            self.last_tau[n] = 0.0
        if any_viol:
            m["thermal_viol_any_steps"] += 1
        m["steps"] += 1
        self.t += 1
        if self.record and self.t % self.ts_every == 0:
            self._record_ts()

    # ------------------------------------------------------------ bookkeeping
    def _sample(self, row: tuple) -> None:
        self._seen += 1
        if len(self.samples) < self.res_size:
            self.samples.append(row)
        else:
            j = int(self.rng_aux.integers(0, self._seen))
            if j < self.res_size:
                self.samples[j] = row

    def g_total(self) -> float:
        m = self.m
        return m["g_edge"] + m["g_cloud"] + m["g_tx"] + m["g_ctrl"]

    def _record_ts(self) -> None:
        iv = self._iv
        g = self.g_total()
        n = iv["n"]
        self.ts["t_h"].append(self.t * self.dt / 3600.0)
        self.ts["ci_edge"].append(self._ci_e)
        self.ts["ci_cloud"].append(self._ci_c)
        self.ts["T"].append([round(x, 3) for x in self.T])
        self.ts["f"].append([round(x, 4) for x in self.f])
        self.ts["edge_share"].append(iv["edge"] / n if n else float("nan"))
        self.ts["acc"].append(iv["acc"] / n if n else float("nan"))
        self.ts["gco2"].append(g - iv["g0"])
        self.ts["n_req"].append(n)
        self._iv = dict(n=0.0, edge=0.0, acc=0.0, g0=g)

    def latency_percentile(self, q: float) -> float:
        tot = sum(self.lat_hist)
        if tot <= 0:
            return float("nan")
        target, c = q * tot, 0.0
        for i, v in enumerate(self.lat_hist):
            c += v
            if c >= target:
                return _bin_value(i)
        return _bin_value(N_LAT_BINS - 1)

    def quick_summary(self) -> dict:
        m = self.m
        nreq = max(m["n_req"], 1e-9)
        return dict(gco2_per_req=self.g_total() / nreq,
                    sla_violation_rate=m["sla_viol"] / nreq,
                    acc_mean=m["acc_sum"] / nreq,
                    thermal_violation_rate=m["thermal_viol_node_steps"] / max(1, m["steps"] * self.M))

    def summary(self) -> dict:
        m = self.m
        nreq = max(m["n_req"], 1e-9)
        ndec = max(m["n_decisions"], 1)
        steps = max(m["steps"], 1)
        g_tot = self.g_total()
        acc_mean = m["acc_sum"] / nreq
        mean_service = m["service_s_sum"] / nreq
        ctrl_ns_per_req = (m["decision_ns"] + m["step_ctrl_ns"] + m["outer_ns"]) / nreq
        out = dict(
            n_requests=m["n_req"], sim_hours=m["steps"] * self.dt / 3600.0,
            gco2_total=g_tot, gco2_per_req=g_tot / nreq,
            gco2_edge=m["g_edge"], gco2_cloud=m["g_cloud"], gco2_tx=m["g_tx"], gco2_ctrl=m["g_ctrl"],
            energy_edge_j=m["e_edge"], energy_edge_dyn_j=m["e_edge_dyn"], energy_edge_idle_j=m["e_edge_idle"],
            energy_edge_leak_j=m["e_edge_leak"], energy_cloud_j=m["e_cloud"], energy_tx_j=m["e_tx"],
            energy_ctrl_j=m["e_ctrl"],
            acc_mean=acc_mean, acc_full=self.wl.acc_full, acc_loss=self.wl.acc_full - acc_mean,
            A_min=self.A_min, acc_constraint_met=bool(acc_mean >= self.A_min - 1e-9),
            sla_violation_rate=m["sla_viol"] / nreq,
            latency_p50_ms=1000 * self.latency_percentile(0.50),
            latency_p95_ms=1000 * self.latency_percentile(0.95),
            latency_p99_ms=1000 * self.latency_percentile(0.99),
            thermal_violation_rate=m["thermal_viol_node_steps"] / (steps * self.M),
            thermal_violation_any_rate=m["thermal_viol_any_steps"] / steps,
            throttle_time_frac=m["throttle_node_steps"] / (steps * self.M),
            max_temp_c=list(self.max_T),
            decision_us_mean=m["decision_ns"] / ndec / 1000.0,
            decision_us_max=m["decision_ns_max"] / 1000.0,
            step_ctrl_s_total=m["step_ctrl_ns"] * 1e-9,
            outer_s_total=m["outer_ns"] * 1e-9, n_outer=m["n_outer"],
            outer_s_mean=(m["outer_ns"] * 1e-9 / m["n_outer"]) if m["n_outer"] else 0.0,
            mean_service_ms=1000 * mean_service,
            ctrl_time_frac=(ctrl_ns_per_req * 1e-9) / max(mean_service, 1e-12),
            edge_share=m["n_edge"] / nreq,
            exit_share=[c / nreq for c in self.exit_counts],
            n_edge_nodes=self.M, device_keys=[d.key for d in self.nominal],
            g_ref=self.g_ref,
        )
        return out

    # ------------------------------------------------------------ planning clone (outer loop)
    def clone_for_planning(self, scenario, weight: float, seed: int) -> "EdgeCloudEnv":
        """Shadow environment for the outer DE loop: controller's nominal model, forecast inputs,
        no process noise, no recording; starts from the current thermal/queue state."""
        c = EdgeCloudEnv(nominal=self.nominal, plant=self.nominal, s_edge=self.s_edge, e_edge=self.e_edge,
                         s_cloud=self.s_cloud, e_cloud=self.e_cloud, wl=self.wl, scenario=scenario,
                         cfg=self.cfg, seed=seed, weight=weight, record=False, process_noise=0.0)
        c.T, c.f = list(self.T), list(self.f)
        c.P_last, c.P_last_meas = list(self.P_last), list(self.P_last_meas)
        c.Ts = [self.T[n] - d.R_jc * self.P_last_meas[n] for n, d in enumerate(self.nominal)]   # observer
        c.backlog, c.backlog_e = list(self.backlog), list(self.backlog_e)
        c.ctrl_mode, c.ctrl_fixed_ns = "fixed", 0.0
        return c
