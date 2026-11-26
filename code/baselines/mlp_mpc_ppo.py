"""Plain-MLP surrogate router, Standard MPC router and PPO router (+ training on the tuning trace).

* Plain-MLP: black-box MLP thermal predictor trained on the calibration telemetry, coupled with the same
  CBF and drift-plus-penalty routing rule as PI-CTAR.
* Standard MPC: receding horizon over the forecast window with the nominal grey-box RC model and
  soft thermal / utilisation penalties.
* PPO: stable-baselines3 PPO acting every `decision_period_s` on traffic shares + exit level.
"""
from __future__ import annotations

import io
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn

from env.thermal_rc import J_PER_KWH
from routers.base import Router, ShareDispatcher
from routers.cbf_safety_filter import cbf_upper
from routers.pi_ctar import PICTARRouter
from utils.atomic_io import atomic_torch_save, atomic_write_bytes, atomic_write_json, torch_load
from utils.config import load_calibration, rel
from utils.seeding import capture_rng_state, restore_rng_state, seed_everything


# ================================================================ Plain-MLP thermal model
REQUIRED_COLS = ["t_s", "temp_c", "power_w", "util", "sm_clock_mhz", "sm_clock_max_mhz", "t_amb_c"]


def load_telemetry(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    miss = [c for c in REQUIRED_COLS if c not in df]
    if miss:
        raise ValueError(f"{path}: missing telemetry columns {miss}")
    df = df.dropna(subset=REQUIRED_COLS).sort_values("t_s").reset_index(drop=True)
    if df["util"].max() > 1.5:
        df["util"] = df["util"] / 100.0
    df["f"] = (df["sm_clock_mhz"] / df["sm_clock_max_mhz"]).clip(0.05, 1.0)
    return df


def make_pairs(df: pd.DataFrame, dt: float) -> tuple[np.ndarray, np.ndarray]:
    b = np.floor((df["t_s"].values - df["t_s"].values[0]) / dt).astype(int)
    g = df.assign(_b=b).groupby("_b")
    agg = pd.DataFrame({"T": g["temp_c"].first(), "u": g["util"].mean(), "f": g["f"].mean(),
                        "Ta": g["t_amb_c"].mean(), "P": g["power_w"].mean()})
    agg = agg.reindex(range(agg.index.min(), agg.index.max() + 1))
    agg["P_prev"] = agg["P"].shift(1)
    X = agg[["T", "u", "f", "Ta", "P_prev"]].values[:-1]
    Y = np.stack([agg["T"].values[1:], agg["P"].values[:-1]], axis=1)
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    return X[ok].astype(np.float32), Y[ok].astype(np.float32)


def make_aligned_windows(df: pd.DataFrame, dt: float) -> tuple[np.ndarray, np.ndarray]:
    t = df["t_s"].values
    k = max(1, int(round(dt / float(np.median(np.diff(t))))))
    T, u, f = df["temp_c"].values, df["util"].values, df["f"].values
    Ta, P = df["t_amb_c"].values, df["power_w"].values
    lvl = df["level"].values if "level" in df else None
    X, Y = [], []
    for i in range(k, len(df) - k):
        if lvl is not None and (np.ptp(lvl[i - k:i]) > 0 or np.ptp(lvl[i:i + k]) > 0):
            continue
        X.append([T[i], u[i:i + k].mean(), f[i:i + k].mean(), Ta[i:i + k].mean(), P[i - k:i].mean()])
        Y.append([T[i + k], P[i:i + k].mean()])
    X, Y = np.asarray(X, dtype=np.float32).reshape(-1, 5), np.asarray(Y, dtype=np.float32).reshape(-1, 2)
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    return X[ok], Y[ok]


class MLPThermalNet(nn.Module):
    def __init__(self, hidden: int, layers: int, norm: dict, dt: float):
        super().__init__()
        mods, d = [], 5
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        mods.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*mods)
        self.dt = dt
        for k in ("x_mu", "x_sd"):
            self.register_buffer(k, torch.tensor(norm[k], dtype=torch.float32))
        for k in ("dT_sd", "P_mu", "P_sd"):
            self.register_buffer(k, torch.tensor(float(norm[k])))

    def forward(self, x: torch.Tensor):
        z = (x - self.x_mu) / self.x_sd
        o = self.net(z)
        T_next = x[:, 0] + o[:, 0] * self.dT_sd
        P = self.P_mu + o[:, 1] * self.P_sd
        return T_next, P


def _norm_stats(X: np.ndarray, Y: np.ndarray) -> dict:
    sd = X.std(0)
    t_scale = max(float(sd[0]), 1.0)
    x_sd = [t_scale, max(float(sd[1]), 0.1), max(float(sd[2]), 0.1), max(float(sd[3]), t_scale),
            max(float(sd[4]), 1.0)]
    return {"x_mu": X.mean(0).tolist(), "x_sd": x_sd,
            "dT_sd": float(np.std(Y[:, 0] - X[:, 0]) + 1e-3),
            "P_mu": float(Y[:, 1].mean()), "P_sd": float(Y[:, 1].std() + 1e-3)}


def mlp_paths(artifacts: str, key: str) -> tuple[str, str]:
    base = os.path.join(artifacts, "surrogates", f"surrogate_{key}_mlp")
    return base + ".pt", base + "_eval.json"


def run_mlp_job(job: dict, cfg: dict, paths: dict, ckpt_every: int, stop_flag) -> str:
    key = job["device_key"]
    sc = cfg["mlp_model"]
    calib = load_calibration(cfg)["devices"][key]
    dt = float(cfg["sim"]["dt_s"])
    model_path, eval_path = mlp_paths(paths["artifacts"], key)
    ckpt_path = os.path.join(paths["artifacts"], "checkpoints", f"surrogate_{key}_mlp.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(job.get("seed", 0))

    calib_csv = rel(calib.get("telemetry_csv") or f"data/telemetry_calib_gpu{calib['gpu_index']}.csv")
    df = load_telemetry(calib_csv)
    X, Y = make_pairs(df, dt)
    n_val = int(len(X) * sc["val_frac"])
    Xtr, Ytr, Xva, Yva = X[:-n_val], Y[:-n_val], X[-n_val:], Y[-n_val:]
    norm = _norm_stats(Xtr, Ytr)
    net = MLPThermalNet(sc["hidden"], sc["layers"], norm, dt).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=sc["lr"])

    start_epoch, best_val, best_state = 0, math.inf, None
    if os.path.exists(ckpt_path):
        st = torch_load(ckpt_path)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_epoch, best_val, best_state = st["epoch"], st["best_val"], st["best_state"]
        restore_rng_state(st["rng"])
    else:
        seed_everything(seed)

    Xt, Yt = torch.as_tensor(Xtr, device=device), torch.as_tensor(Ytr, device=device)
    Xv, Yv = torch.as_tensor(Xva, device=device), torch.as_tensor(Yva, device=device)
    n, bs = len(Xt), int(sc["batch_size"])
    P_sd, dT_sd = float(norm["P_sd"]), float(norm["dT_sd"])

    def save_ckpt(epoch):
        atomic_torch_save(ckpt_path, {"model": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                                      "best_val": best_val, "best_state": best_state,
                                      "rng": capture_rng_state()})

    t0 = time.time()
    for epoch in range(start_epoch, int(sc["epochs"])):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            tn, p = net(Xt[idx])
            loss = (((tn - Yt[idx, 0]) / dT_sd) ** 2).mean() + (((p - Yt[idx, 1]) / P_sd) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tv, pv = net(Xv)
            val = float((((tv - Yv[:, 0]) / dT_sd) ** 2).mean() + (((pv - Yv[:, 1]) / P_sd) ** 2).mean())
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if (epoch + 1) % max(1, ckpt_every) == 0:
            save_ckpt(epoch + 1)
        if stop_flag():
            save_ckpt(epoch + 1)
            return "interrupted"

    net.load_state_dict(best_state)
    net.eval()
    va_df = df.iloc[int(len(df) * (1 - sc["val_frac"])):].reset_index(drop=True)
    Xw, Yw = make_aligned_windows(va_df, dt)
    with torch.no_grad():
        tw, _ = net(torch.as_tensor(Xw, dtype=torch.float32, device=device))
    tw = tw.cpu().numpy()
    delta_c = float(np.max(np.abs(tw - Yw[:, 0]))) if len(Yw) else 5.5
    net_cpu = net.to("cpu")
    atomic_torch_save(model_path, {"state_dict": net_cpu.state_dict(), "hidden": sc["hidden"],
                                   "layers": sc["layers"], "norm": norm, "dt": dt,
                                   "meta": {"device_key": key, "delta_c": delta_c, "best_val": best_val}})
    atomic_write_json(eval_path, {"device_key": key, "delta_c": delta_c, "train_time_s": time.time() - t0})
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return "done"


def load_mlp(path: str) -> tuple[MLPThermalNet, dict]:
    st = torch_load(path)
    net = MLPThermalNet(st["hidden"], st["layers"], st["norm"], st["dt"])
    net.load_state_dict(st["state_dict"])
    net.eval()
    return net, st["meta"]


class MLPThermalModel:
    """Black-box MLP thermal predictor evaluated on a utilisation grid for CBF filtering."""

    def __init__(self, nets: list, deltas: list[float], devices, cfg: dict):
        self.nets = nets
        self.deltas = deltas
        self.dev = devices
        sc = cfg["mlp_model"]
        self.U = np.linspace(0.0, 1.0, int(sc["u_grid"]))
        self.nT = int(sc["t_grid"])
        M = len(devices)
        self.u_now = [1.0] * M
        self.u_next = [1.0] * M
        self.n_infeasible_now = 0

    def clone(self):
        c = MLPThermalModel.__new__(MLPThermalModel)
        c.__dict__.update(self.__dict__)
        c.u_now, c.u_next = list(self.u_now), list(self.u_next)
        return c

    def _u_safe(self, Tn_row: np.ndarray, bound: float) -> float:
        Tn = np.maximum.accumulate(Tn_row)
        if Tn[0] > bound:
            return 0.0
        if Tn[-1] <= bound:
            return 1.0
        j = int(np.searchsorted(Tn, bound, side="right"))
        u0, u1, t0, t1 = self.U[j - 1], self.U[j], Tn[j - 1], Tn[j]
        return float(u0 + (u1 - u0) * (bound - t0) / max(t1 - t0, 1e-9))

    def prepare(self, env, gamma: float) -> None:
        Ta = env.t_amb
        n_inf = 0
        nu = len(self.U)
        for n, d in enumerate(self.dev):
            Tc, dl = d.T_crit, self.deltas[n]
            T, f = env.T[n], env.f[n]
            x = np.stack([np.full(nu, T), self.U, np.full(nu, f), np.full(nu, Ta),
                          np.full(nu, env.P_last_meas[n])], 1).astype(np.float32)
            with torch.no_grad():
                Tn, Pn = self.nets[n](torch.from_numpy(x))
            Tn, Pn = Tn.numpy(), Pn.numpy()
            self.u_now[n] = self._u_safe(Tn, cbf_upper(T, Tc, gamma, dl))
            if self.u_now[n] <= 0.0:
                n_inf += 1
            u0 = min(1.0, env.backlog[n] / (env.dt * f))
            T_lo = float(np.interp(u0, self.U, np.maximum.accumulate(Tn))) - dl
            T_hi = max(cbf_upper(T, Tc, gamma), T_lo)
            Tg = np.linspace(T_lo, T_hi, self.nT)
            P0 = float(np.interp(u0, self.U, Pn))
            xg = np.stack([np.repeat(Tg, nu), np.tile(self.U, self.nT), np.full(nu * self.nT, f),
                           np.full(nu * self.nT, Ta), np.full(nu * self.nT, P0)], 1).astype(np.float32)
            with torch.no_grad():
                Tg_n, _ = self.nets[n](torch.from_numpy(xg))
            Tg_n = Tg_n.numpy().reshape(self.nT, nu)
            self.u_next[n] = min(self._u_safe(Tg_n[j], cbf_upper(Tg[j], Tc, gamma, dl)) for j in range(self.nT))
        self.n_infeasible_now = n_inf

    def admissible(self, env, n: int, k: int) -> bool:
        d = self.dev[n]
        f, w = env.f[n], env.weight
        add_w = env.s_edge[n][k] * w
        add_e = env.e_edge[n][k] * w * (f ** (d.beta - 1.0))
        w_this, _, w_sp, _ = env.pending_split(n, add_w, add_e)
        cap = env.dt * f
        if w_this / cap > self.u_now[n]:
            return False
        if w_sp <= 0.0:
            return True
        if w_sp > cap:
            return False
        return w_sp / cap <= self.u_next[n]


class PlainMLPRouter(PICTARRouter):
    name = "PlainMLP"

    def __init__(self, cfg: dict, params: dict | None = None, *, artifacts: str, **kw):
        super().__init__(cfg, params, **kw)
        self.artifacts = artifacts
        self._nets = None
        self._deltas = None

    def _load(self, env):
        if self._nets is None:
            torch.set_num_threads(1)
            nets, deltas, cache = [], [], {}
            for d in env.nominal:
                if d.key not in cache:
                    path, _ = mlp_paths(self.artifacts, d.key)
                    if not os.path.exists(path):
                        raise FileNotFoundError(f"MLP model not trained: {path}")
                    cache[d.key] = load_mlp(path)
                net, meta = cache[d.key]
                nets.append(net)
                deltas.append(float(meta["delta_c"]))
            self._nets, self._deltas = nets, deltas
        return self._nets, self._deltas

    def make_thermal_model(self, env):
        nets, deltas = self._load(env)
        return MLPThermalModel(nets, deltas, env.nominal, self.cfg)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


# ================================================================ Standard MPC
class StandardMPCRouter(Router):
    name = "MPC"
    tunable = {"horizon_steps": (3, 20, "lin"), "w_thermal": (0.1, 100.0, "log"), "w_lat": (0.1, 100.0, "log")}

    def default_params(self) -> dict:
        return dict(self.cfg["mpc"])

    def reset(self, env) -> None:
        p = self.params
        self.period = max(1, int(p["period_s"] / env.dt))
        self.step_s = float(p["step_s"])
        self.coef = [d.step_coeffs(self.step_s) for d in env.nominal]
        self.disp = ShareDispatcher(env.M + 1)
        self.k = env.wl.k_static
        self.x = np.zeros(env.M + 1)
        self.n_solves = 0

    def _cost(self, x, k, env, ci_e, ci_c, ci_n, Ta, lam) -> float:
        p = self.params
        sh = _softmax(x)
        H = len(ci_e)
        step = self.step_s
        carbon, pen_th, pen_u = 0.0, 0.0, 0.0
        for n in range(env.M):
            d = env.nominal[n]
            rho, b = self.coef[n]
            Tc = d.T_crit - d.delta_c
            T = env.T[n]
            S = T - d.R_jc * env.P_last_meas[n]
            rate_n = sh[n] * lam
            for j in range(H):
                Taj = d.ta(Ta[j])
                f = d.throttle_factor(T)
                u = rate_n * env.s_edge[n][k] / f
                served = min(1.0, 1.0 / u) if u > 0 else 0.0
                P = d.P_idle + rate_n * served * env.e_edge[n][k] * f ** (d.beta - 1.0)
                S1 = Taj + rho * (S - Taj) + b * P
                T1 = S1 + d.R_jc * (P + d.alpha * max(0.0, S1 - Taj))
                leak = d.alpha * max(0.0, 0.5 * (S + S1) - Taj)
                carbon += (P + leak) * step * ci_e[j]
                pen_th += max(0.0, T1 - Tc) ** 2
                pen_u += max(0.0, u - p["rho_max"]) ** 2
                S, T = S1, T1
        c_req = env.e_cloud[k] * env.pue
        carbon += float(np.sum(sh[env.M] * lam * step * (c_req * ci_c + env.e_tx * ci_n)))
        if env.cloud_lat[k] > env.sla_s:
            pen_u += 10.0 * sh[env.M]
        norm = max(lam * step * H, 1e-9) * env.g_ref * J_PER_KWH
        return carbon / norm + p["w_thermal"] * pen_th / H + p["w_lat"] * pen_u / H

    def _solve(self, env) -> None:
        p = self.params
        H = int(round(p["horizon_steps"]))
        stride = max(1, int(self.step_s / env.dt))
        fc = env.scenario.forecast(env.t, H * stride)
        sel = np.arange(0, H * stride, stride)
        ci_e, ci_c, Ta = fc.ci_edge_obs[sel], fc.ci_cloud_obs[sel], fc.t_amb[sel]
        ci_n = 0.5 * (ci_e + ci_c)
        lam = max(float(fc.rate[0]), 1e-6)
        best = (math.inf, self.k, self.x)
        for k in range(env.wl.k_static, env.K):
            res = minimize(self._cost, self.x, args=(k, env, ci_e, ci_c, ci_n, Ta, lam), method="L-BFGS-B",
                           options={"maxiter": 50})
            if res.fun < best[0]:
                best = (float(res.fun), k, res.x)
        _, self.k, self.x = best
        self.disp.set(_softmax(self.x))
        self.n_solves += 1

    def begin_step(self, env) -> None:
        if env.t % self.period == 0:
            self._solve(env)

    def route(self, env):
        return self.disp.pick(), self.k

    def extra_metrics(self) -> dict:
        return {"n_solves": getattr(self, "n_solves", 0)}


# ================================================================ PPO
class ShareRouter(Router):
    name = "Share"

    def reset(self, env) -> None:
        self.disp = ShareDispatcher(env.M + 1)
        self.k = env.wl.k_static

    def set_action(self, env, a: np.ndarray) -> None:
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        self.disp.set(_softmax(2.0 * a[:env.M + 1]))
        lo, hi = env.wl.k_static, env.K - 1
        self.k = int(round(lo + (a[-1] + 1.0) / 2.0 * (hi - lo)))

    def route(self, env):
        return self.disp.pick(), self.k


def ppo_obs(env) -> np.ndarray:
    o = [env.ci_e_obs / 400.0, env.ci_c_obs / 400.0]
    for n, d in enumerate(env.nominal):
        o += [(env.T[n] - d.ta(env.t_amb)) / max(d.T_crit - d.ta(env.t_amb), 1.0), env.f[n],
              min(env.backlog[n] / env.dt, 5.0) / 5.0]
    cap = sum(1.0 / row[env.wl.k_static] for row in env.s_edge)
    h = env.scenario.hour_of_day(env.t)
    nreq = max(env.m["n_req"], 1e-9)
    deficit = (env.A_min - env.m["acc_sum"] / nreq) * 10.0 if env.m["n_req"] > 0 else 0.0
    o += [env.rate_now / cap, math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24),
          float(np.clip(deficit, -1, 1))]
    return np.asarray(o, dtype=np.float32)


def make_gym_env(cfg: dict, scenario: str, workload: str, hours: float | None = None):
    import gymnasium as gym
    from gymnasium import spaces

    from env.factory import build_env
    from routers.base import run_loop

    class RoutingGymEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.env = self._new_env(0)
            M = self.env.M
            self.observation_space = spaces.Box(-10.0, 10.0, shape=(2 + 3 * M + 4,), dtype=np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(M + 2,), dtype=np.float32)
            self.period = max(1, int(cfg["ppo"]["decision_period_s"] / self.env.dt))

        def _new_env(self, seed: int):
            regimes = ["ID", "OOD"]
            regime = regimes[seed % len(regimes)]
            return build_env(cfg, scenario, workload, "tune", seed, regime,
                             cfg["carbon_noise"]["default_sigma"], max_hours=hours,
                             store_samples=False, record=False)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            s = int(self.np_random.integers(0, 2**31 - 1))
            self.env = self._new_env(s)
            self.router = ShareRouter(cfg)
            self.router.reset(self.env)
            self.env.ci_e_obs = float(self.env.scenario.ci_edge_obs[0])
            self.env.ci_c_obs = float(self.env.scenario.ci_cloud_obs[0])
            return ppo_obs(self.env), {}

        def step(self, action):
            e = self.env
            m0 = dict(e.m)
            g0 = e.g_total()
            self.router.set_action(e, action)
            run_loop(e, self.router, n_steps=self.period, timed=False)
            m = e.m
            dn = max(m["n_req"] - m0["n_req"], 1e-9)
            dg = e.g_total() - g0
            sla = (m["sla_viol"] - m0["sla_viol"]) / dn
            th = (m["thermal_viol_node_steps"] - m0["thermal_viol_node_steps"]) / (self.period * e.M)
            acc = (m["acc_sum"] - m0["acc_sum"]) / dn
            reward = -(dg / dn / e.g_ref) - 5.0 * max(0.0, sla - 0.05) - 20.0 * th \
                - 10.0 * max(0.0, e.A_min - acc)
            truncated = e.done
            return ppo_obs(e), float(reward), False, truncated, {}

    return RoutingGymEnv()


def ppo_model_path(artifacts: str, scenario: str, workload: str, tag: str = "best") -> str:
    return os.path.join(artifacts, "ppo", f"ppo_{scenario}_{workload}_{tag}.zip")


def train_ppo(cfg: dict, scenario: str, workload: str, hyper: dict, out_path: str, ckpt_path: str,
              seed: int, ckpt_every_steps: int, stop_flag, hours: float | None = None) -> str:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    total = int(cfg["ppo"]["timesteps_per_config"])
    venv = make_gym_env(cfg, scenario, workload, hours)
    device = cfg["ppo"].get("device", "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def save_atomic(model, path):
        buf = io.BytesIO()
        model.save(buf)
        atomic_write_bytes(path, buf.getvalue())

    if os.path.exists(ckpt_path):
        model = PPO.load(ckpt_path, env=venv, device=device)
    else:
        model = PPO("MlpPolicy", venv, learning_rate=hyper["lr"], ent_coef=hyper["ent_coef"],
                    gamma=hyper["gamma_rl"], n_steps=int(cfg["ppo"]["n_steps"]),
                    batch_size=int(cfg["ppo"]["batch_size"]), seed=seed, device=device, verbose=0)

    class Ckpt(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % ckpt_every_steps == 0:
                save_atomic(self.model, ckpt_path)
            if stop_flag():
                save_atomic(self.model, ckpt_path)
                return False
            return True

    remaining = total - model.num_timesteps
    if remaining > 0:
        model.learn(total_timesteps=remaining, reset_num_timesteps=False, callback=Ckpt())
    if model.num_timesteps < total:
        return "interrupted"
    save_atomic(model, out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return "done"


PPO_DEFAULTS = {"lr": 3e-4, "ent_coef": 0.0, "gamma_rl": 0.99}


class PPORouter(Router):
    name = "PPO"
    tunable = {"lr": (1e-5, 1e-3, "log"), "ent_coef": (0.0, 0.02, "lin"), "gamma_rl": (0.95, 0.999, "lin")}

    def __init__(self, cfg, params=None, *, model_path: str):
        super().__init__(cfg, params)
        self.model_path = model_path
        self.model = None

    def default_params(self) -> dict:
        return dict(PPO_DEFAULTS)

    def __getstate__(self):
        st = self.__dict__.copy()
        st["model"] = None
        return st

    def _ensure_model(self):
        if self.model is None:
            from stable_baselines3 import PPO

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"PPO model missing: {self.model_path} (run the tuning phase)")
            self.model = PPO.load(self.model_path, device="cpu")

    def reset(self, env) -> None:
        self._ensure_model()
        self.inner = ShareRouter(self.cfg)
        self.inner.reset(env)
        self.period = max(1, int(self.cfg["ppo"]["decision_period_s"] / env.dt))

    def begin_step(self, env) -> None:
        self._ensure_model()
        if env.t % self.period == 0:
            a, _ = self.model.predict(ppo_obs(env), deterministic=True)
            self.inner.set_action(env, a)

    def route(self, env):
        return self.inner.route(env)
