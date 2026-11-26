"""Statistics, 5 PDF figures and LaTeX tables for the paper.

    python analyze_and_export.py --runs-dir runs/full --out-dir paper_assets

Statistics: mean +- std, 95 % bootstrap CI, Wilcoxon signed-rank (proposed vs each baseline, paired
by scenario/workload/regime/seed) with Holm-Bonferroni correction and Cliff's delta, Friedman test +
Nemenyi post-hoc (critical difference) across methods.
Figures: fig_calibration.pdf, fig_cbf_margin.pdf, fig_timeseries_pareto.pdf,
         fig_noise_robustness.pdf, fig_flop_carbon.pdf
Tables : table_main_<scenario>_<workload>_<regime>.tex, table_ablation_ctrl.tex,
         table_calibration.tex, table_symbols.tex, friedman_nemenyi.json, summary.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.atomic_io import read_json  # noqa: E402
from utils.config import load_calibration, load_config, paths as cfg_paths, rel  # noqa: E402
from utils.results import load_results, paired  # noqa: E402

# Map internal method identifiers to display names used in tables and figures.
PRETTY = {"PICTAR": "PI-CTAR",
          "LocalOnly": "Local-Only", "CloudOnly": "Cloud-Only", "FlopStatic": "FLOP-Static",
          "LatencyGreedy": "Latency-Greedy", "CarbonOnly": "Carbon-Only", "PlainMLP": "Plain-MLP",
          "MPC": "Standard MPC", "PPO": "PPO", "Oracle": "Offline Oracle", "OracleRobust": "Offline Oracle ($T_{crit}-\\delta$)", "Clover": "Clover-like",
          "GreenScale": "GreenScale-like"}


def fit_width(tabular: str) -> str:
    """Scale a tabular down to the text width if it is wider (needs graphicx + adjustbox in the paper)."""
    return "\\begin{adjustbox}{max width=\\textwidth}\n" + tabular.rstrip() + "\n\\end{adjustbox}\n"


def policy_t_crit(cfg: dict, dev: dict) -> float:
    """T_crit actually enforced: the configured thermal envelope (policy limit) overrides the hardware value."""
    v = (cfg.get("edge", {}).get("thermal_envelope", {}) or {}).get("t_crit_c")
    return float(v) if v is not None else float(dev["T_crit"])


def pretty(m: str) -> str:
    base, _, abl = m.partition("-")
    if not abl:
        return PRETTY.get(base, base)
    return PRETTY.get(base, base) + (f" w/o {abl[2:]}" if abl.startswith("no") else f" + outer {abl}")


# ================================================================ statistics
def bootstrap_ci(x, n=10000, seed=0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def holm(pvals: dict) -> dict:
    items = sorted(((p, k) for k, p in pvals.items() if np.isfinite(p)))
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, p in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def friedman_nemenyi(df: pd.DataFrame, methods: list[str], metric: str = "gco2_per_req") -> dict:
    keys = ["scenario", "workload", "regime", "sigma", "seed"]
    piv = df[df.method.isin(methods)].pivot_table(index=keys, columns="method", values=metric).dropna()
    methods = [m for m in methods if m in piv.columns]
    piv = piv[methods]
    if len(methods) < 3 or len(piv) < 2:
        return {"note": "not enough methods/blocks"}
    stat, p = stats.friedmanchisquare(*[piv[m].values for m in methods])
    ranks = piv.rank(axis=1).mean(axis=0)
    k, N = len(methods), len(piv)
    se = np.sqrt(k * (k + 1) / (6.0 * N))
    q_crit = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    pair = {}
    for i in range(k):
        for j in range(i + 1, k):
            q = abs(ranks.iloc[i] - ranks.iloc[j]) / se
            pair[f"{methods[i]}|{methods[j]}"] = float(stats.studentized_range.sf(q * np.sqrt(2), k, np.inf))
    return {"friedman_chi2": float(stat), "friedman_p": float(p), "n_blocks": N, "mean_ranks": ranks.to_dict(),
            "nemenyi_CD": float(q_crit * se), "nemenyi_p": pair}


# ================================================================ tables
def fmt(m, s=None, d=3) -> str:
    if m is None or not np.isfinite(m):
        return "--"
    return f"{m:.{d}f}" if s is None or not np.isfinite(s) else f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def table_main(df, proposed, baselines, sc, wl, rg, out_dir) -> pd.DataFrame:
    d = df[(df.scenario == sc) & (df.workload == wl) & (df.regime == rg) & (df.sigma == df.sigma.min())]
    if d.empty:
        return pd.DataFrame()
    oracle = d[d.method == "Oracle"]["gco2_per_req"].mean()
    oracle_r = d[d.method == "OracleRobust"]["gco2_per_req"].mean()
    flop = d[d.method == "FlopStatic"]["gco2_per_req"].mean()
    pv, cd = {}, {}
    for b in baselines:
        if b in ("Oracle", "OracleRobust", proposed):
            continue
        pr = paired(d, proposed, b, "gco2_per_req")
        if len(pr) >= 2 and not np.allclose(pr["a"], pr["b"]):
            pv[b] = float(stats.wilcoxon(pr["a"], pr["b"], alternative="two-sided").pvalue)
        else:
            pv[b] = float("nan")
        cd[b] = cliffs_delta(pr["a"].values, pr["b"].values) if len(pr) else float("nan")
    padj = holm(pv)
    rows = []
    for m in [proposed] + [b for b in baselines if b != proposed]:
        x = d[d.method == m]
        if x.empty:
            continue
        g = x["gco2_per_req"]
        lo, hi = bootstrap_ci(g)
        rows.append({
            "Method": pretty(m), "method": m,
            "gCO$_2$/Mreq": fmt(1e6 * g.mean(), 1e6 * g.std(), 0),
            "CI95": f"[{1e6 * lo:.0f}, {1e6 * hi:.0f}]" if np.isfinite(lo) else "--",
            "$\\Delta_{FLOP}$ (\\%)": fmt(100 * (1 - g.mean() / flop), d=1) if np.isfinite(flop) else "--",
            "Oracle gap (\\%)": fmt(100 * (g.mean() / oracle - 1), d=1) if np.isfinite(oracle) and m != "Oracle" else "--",
            "Rob. Oracle gap (\\%)": (fmt(100 * (g.mean() / oracle_r - 1), d=1)
                                 if np.isfinite(oracle_r) and m not in ("Oracle", "OracleRobust") else "--"),
            "Acc. loss (pp)": fmt(100 * x["acc_loss"].mean(), d=2),
            "SLA viol. (\\%)": fmt(100 * x["sla_violation_rate"].mean(), d=2) if x["sla_violation_rate"].notna().any() else "--",
            "$T>T_{crit}$ (\\%)": fmt(100 * x["thermal_violation_rate"].mean(), d=2),
            "P99 (ms)": fmt(x["latency_p99_ms"].mean(), d=1) if x["latency_p99_ms"].notna().any() else "--",
            "$p$ (Holm)": fmt(padj.get(m, float("nan")), d=4) if m != proposed else "--",
            "Cliff's $\\delta$": fmt(cd.get(m, float("nan")), d=2) if m != proposed else "--",
        })
    t = pd.DataFrame(rows)
    cols = [c for c in t.columns if c != "method"]
    tex = fit_width(t[cols].to_latex(index=False, escape=False, column_format="l" + "r" * (len(cols) - 1)))
    esc = lambda v: str(v).replace("_", r"\_")
    scn = {"edgeFR_cloudTR": "FR/TR (edge France, cloud T\\\"urkiye)",
           "edgeTR_cloudFR": "TR/FR (edge T\\\"urkiye, cloud France)",
           "edgeTR_cloudDE": "TR/DE (edge T\\\"urkiye, cloud Germany)"}.get(sc, esc(sc))
    wln = {"resnet": "ResNet-50", "bert": "BERT-base"}.get(wl, esc(wl))
    cap = (f"Comparison for {scn}, {wln}, {rg} regime. Net emissions in g\\,CO$_2$ per $10^6$ requests, mean $\\pm$ "
           f"standard deviation and 95\\,\\% bootstrap interval over seeds. $p$-values: two-sided Wilcoxon signed-rank "
           f"test against {pretty(proposed)}, Holm-corrected.")
    with open(os.path.join(out_dir, f"table_main_{sc}_{wl}_{rg}.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\\centering\\scriptsize\n\\caption{" + cap + "}\n"
                f"\\label{{tab:main_{sc}_{wl}_{rg}}}\n" + tex + "\\end{table*}\n")
    return t


SAFETY_THRESHOLDS = (0.0, 0.001, 0.01, 0.05)   # pre-registered (PREREGISTRATION.md): T > T_crit time fraction


def table_safety_thresholds(df, proposed, baselines, cfg, out_dir) -> dict:
    """Carbon saving of the proposed method vs the lowest-carbon *safe* baseline for every safety threshold
    (T > T_crit time <= thr and SLA violation <= target), so that no conclusion depends on one threshold choice."""
    sla_max = float(cfg["qos"]["sla_violation_target"])
    cand = [b for b in baselines if b not in ("Oracle", "OracleRobust", proposed)]
    out, rows = {}, []
    for (sc, wl, rg), x in df.groupby(["scenario", "workload", "regime"]):
        m = x.groupby("method").agg(g=("gco2_per_req", "mean"), th=("thermal_violation_rate", "mean"),
                                    sla=("sla_violation_rate", "mean"))
        if proposed not in m.index:
            continue
        gp = m.loc[proposed, "g"]
        row = {"Scenario": sc, "Workload": wl, "Regime": rg}
        for thr in SAFETY_THRESHOLDS:
            safe = m.loc[[b for b in cand if b in m.index]]
            safe = safe[(safe.th <= thr) & (safe.sla.fillna(0.0) <= sla_max)]
            key = f"{100 * thr:g} %"
            if safe.empty:
                row[key] = "--"
                out[f"{sc}|{wl}|{rg}|{thr}"] = None
                continue
            best = safe.g.idxmin()
            red = 1.0 - gp / safe.g.min()
            row[key] = f"{100 * red:+.1f} ({pretty(best)})"
            out[f"{sc}|{wl}|{rg}|{thr}"] = {"best_safe": best, "reduction": float(red)}
        row["proposed T>T_crit %"] = f"{100 * m.loc[proposed, 'th']:.2f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    if not t.empty:
        with open(os.path.join(out_dir, "table_safety_thresholds.tex"), "w", encoding="utf-8") as f:
            f.write("\\begin{table*}[t]\\centering\\scriptsize\n\\caption{Net carbon reduction (\\%) of "
                    + pretty(proposed) + " vs. the lowest-carbon safe baseline, for each safety threshold on the "
                    "time fraction with $T > T_{crit}$ (SLA violation $\\le$ " + f"{100 * sla_max:g}" + "\\%). "
                    "Best safe baseline in parentheses.}\\label{tab:safety_thresholds}\n"
                    + fit_width(t.to_latex(index=False, escape=False).replace("_", "\\_").replace("%", "\\%"))
                    + "\\end{table*}\n")
    with open(os.path.join(out_dir, "safety_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def table_ablation(df, proposed, out_dir) -> None:
    d = df[(df.sigma == df.sigma.min())]
    ms = [proposed] + sorted(m for m in d.method.unique() if m.startswith(proposed + "-"))
    base = d[d.method == proposed]["gco2_per_req"].mean()
    rows = []
    for m in ms:
        x = d[d.method == m]
        if x.empty:
            continue
        g = x["gco2_per_req"].mean()
        e_share = (x["energy_ctrl_j"] / (x["energy_edge_j"] + x["energy_cloud_j"] + x["energy_tx_j"] + x["energy_ctrl_j"])).mean()
        rows.append({"Variant": pretty(m),
                     "gCO$_2$/Mreq": fmt(1e6 * g, 1e6 * x["gco2_per_req"].std(), 0),
                     "$\\Delta$ vs full (\\%)": fmt(100 * (g / base - 1), d=1),
                     "Acc loss (pp)": fmt(100 * x["acc_loss"].mean(), d=2),
                     "SLA viol (\\%)": fmt(100 * x["sla_violation_rate"].mean(), d=2),
                     "Thermal viol (\\%)": fmt(100 * x["thermal_violation_rate"].mean(), d=3),
                     "Decision ($\\mu$s)": fmt(x["decision_us_mean"].mean(), d=1),
                     "Outer DE (s)": fmt(x["outer_s_mean"].mean(), d=2),
                     "Ctrl/inference (\\%)": fmt(100 * x["ctrl_time_frac"].mean(), d=3),
                     "$E_{ctrl}$ share (\\%)": fmt(100 * e_share, d=4)})
    t = pd.DataFrame(rows)
    with open(os.path.join(out_dir, "table_ablation_ctrl.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\\centering\\scriptsize\n\\caption{Ablations and control overhead "
                "($E_{ctrl}$), all scenarios/regimes pooled.}\\label{tab:ablation}\n"
                + fit_width(t.to_latex(index=False, escape=False)) + "\\end{table*}\n")


def table_calibration(cfg, artifacts, out_dir) -> None:
    calib = load_calibration(cfg)["devices"]
    chk = read_json(os.path.join(artifacts, "cbf_check.json"), {})
    rows = []
    for k, d in calib.items():
        c = chk.get("OOD", {}).get("devices", {}).get(k, {})
        t_crit = c.get("T_crit", d["T_crit"])          # policy envelope (configs) overrides the hardware value
        rows.append({"Device": d.get("name", k).replace("_", "\\_"), "$R_{th}$ (K/W)": f"{d['R_th']:.4f}",
                     "$R_{jc}$ (K/W)": f"{d.get('R_jc', 0.0):.4f}",
                     "$C_{th}$ (J/K)": f"{d['C_th']:.1f}", "$\\alpha$ (W/K)": f"{d['alpha']:.4f}",
                     "$\\alpha R_{th}$": f"{d['alpha'] * d['R_th']:.3f}", "$P_{idle}$ (W)": f"{d['P_idle']:.1f}",
                     "$T_{crit}$ (\\textdegree C)": f"{t_crit:.1f}", "$\\delta$ (K)": f"{d.get('delta_c', float('nan')):.2f}",
                     "$\\delta_{max}$ (K)": f"{c.get('delta_max_V2a', float('nan')):.2f}" if c else "--",
                     "$\\gamma$ range": (f"[{c.get('gamma_lo', float('nan')):.2e}, 1)"
                                         if c else "--"),
                     "Fit RMSE (K)": f"{d.get('fit_rmse_T_val') or float('nan'):.2f}"})
    t = pd.DataFrame(rows)
    with open(os.path.join(out_dir, "table_calibration.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\\centering\\scriptsize\n\\caption{Calibrated thermal parameters and CBF "
                "assumption check (worst-case OOD ambient).}\\label{tab:calib}\n"
                + fit_width(t.to_latex(index=False, escape=False)) + "\\end{table}\n")


SYMBOLS = [
    ("$R_{th,i}$", "\\texttt{DeviceParams.R\\_th}", "K/W", "thermal resistance"),
    ("$C_{th,i}$", "\\texttt{DeviceParams.C\\_th}", "J/K", "thermal capacitance"),
    ("$\\alpha_i$", "\\texttt{DeviceParams.alpha}", "W/K", "leakage slope, $P_{leak}=\\alpha(T_s-T_a')$"),
    ("$T_{crit,i}$", "\\texttt{DeviceParams.T\\_crit}", "\\textdegree C", "CBF safety limit"),
    ("$\\delta_i$", "\\texttt{DeviceParams.delta\\_c}", "K", "robust CBF margin (V3)"),
    ("$\\gamma$", "\\texttt{params['gamma']}", "--", "discrete CBF decay"),
    ("$V$", "\\texttt{params['V']}", "--", "Lyapunov carbon weight"),
    ("$\\tau$", "\\texttt{params['tau']}", "--", "early-exit threshold"),
    ("$Q_{acc}$", "\\texttt{Router.Q\\_acc}", "--", "accuracy virtual queue"),
    ("$R_{jc,i}$", "\\texttt{DeviceParams.R\\_jc}", "K/W", "junction-to-sink offset resistance"),
    ("$\\mathrm{PUE}_{cloud}$", "\\texttt{cloud.pue}", "--", "cloud power usage effectiveness"),
    ("$E_{tx}$", "\\texttt{env.e\\_tx}", "J/request", "network transmission energy"),
    ("$E_{ctrl}$", "\\texttt{env.m['e\\_ctrl']}", "J", "router control energy ($P_{ctrl}\\times$ wall time)"),
    ("$CI_r(t)$", "\\texttt{scenario.ci\\_*\\_true}", "gCO$_2$/kWh", "grid carbon intensity"),
    ("$A_{min}$", "\\texttt{env.A\\_min}", "--", "average accuracy constraint"),
    ("$L_{SLA}$", "\\texttt{qos.sla\\_ms}", "ms", "latency SLA"),
]


def table_symbols(out_dir) -> None:
    t = pd.DataFrame(SYMBOLS, columns=["Symbol", "Code", "Unit", "Meaning"])
    with open(os.path.join(out_dir, "table_symbols.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\\centering\\scriptsize\n\\caption{Symbols and their code counterparts.}"
                "\\label{tab:symbols}\n" + t.to_latex(index=False, escape=False) + "\\end{table}\n")


# ================================================================ figures
def fig_calibration(cfg, out_dir) -> None:
    from env.calibrate_gpu import load_csv, simulate_rc

    calib = load_calibration(cfg)["devices"]
    keys = [k for k, d in calib.items() if d.get("telemetry_csv") and os.path.exists(rel(d["telemetry_csv"]))]
    if not keys:
        print("[fig] calibration telemetry missing -> fig_calibration skipped")
        return
    fig, axes = plt.subplots(len(keys), 1, figsize=(7, 2.6 * len(keys)), squeeze=False)
    for ax, k in zip(axes[:, 0], keys):
        d = calib[k]
        df = load_csv(rel(d["telemetry_csv"]))
        T_sim = simulate_rc(d, df)
        split = int(len(df) * (1 - d.get("val_frac", 0.3)))
        t = (df["t_s"] - df["t_s"].iloc[0]) / 60.0
        ax.plot(t, df["temp_c"], lw=1.0, label="measured")
        ax.plot(t, T_sim, lw=1.0, ls="--", label="RC + leakage (DE fit)")
        ax.axvline(t.iloc[split], color="gray", lw=0.8, ls=":")
        ax.axhline(policy_t_crit(cfg, d), color="red", lw=0.8, ls="-.", label="$T_{crit}$")
        ax.set_title(f"{d.get('name', k)}  (val. RMSE {d.get('fit_rmse_T_val') or float('nan'):.2f} K)", fontsize=9)
        ax.set_ylabel("T (°C)")
        ax.legend(fontsize=7, loc="lower right")
    axes[-1, 0].set_xlabel("time (min)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_calibration.pdf"))
    plt.close(fig)


def fig_cbf_margin(cfg, out_dir) -> dict:
    """Coverage of the robust CBF margin delta on REAL telemetry: step-aligned one-step die-temperature errors of
    the calibrated grey-box model on the calibration run (ID) and on the separate OOD run, with delta marked."""
    from env.calibrate_gpu import one_step_errors
    calib = load_calibration(cfg)["devices"]
    dt = float(cfg["sim"]["dt_s"])
    cov = {}
    keys = [k for k, d in calib.items() if d.get("telemetry_csv")]
    if not keys:
        print("[fig] no real telemetry -> fig_cbf_margin skipped")
        return cov
    fig, axes = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 3.2), squeeze=False)
    for ax, k in zip(axes[0], keys):
        d = calib[k]
        cov[k] = {"delta_c": d["delta_c"]}
        for lab, key in (("ID (calibration run)", "telemetry_csv"), ("OOD (separate run)", "ood_telemetry_csv")):
            fp = d.get(key)
            if not fp or not os.path.exists(rel(fp)):
                continue
            e = one_step_errors(d, pd.read_csv(rel(fp)), dt)
            a = np.abs(e)
            cov[k][lab] = {"n": int(len(e)), "max_abs": float(a.max()), "p99": float(np.percentile(a, 99)),
                           "coverage": float((a <= d["delta_c"]).mean())}
            ax.hist(e, bins=60, alpha=0.5, density=True,
                    label=f"{lab}: {100 * cov[k][lab]['coverage']:.2f} % within $\\delta$")
        for sgn in (-1, 1):
            ax.axvline(sgn * d["delta_c"], color="red", ls="-.", lw=0.9)
        ax.set_xlabel(f"one-step die temperature error over $\\Delta t$ = {dt:g} s (K)")
        ax.set_ylabel("density")
        ax.set_title(f"{d.get('name', k)}: $\\delta$ = {d['delta_c']:.2f} K", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_cbf_margin.pdf"))
    plt.close(fig)
    with open(os.path.join(out_dir, "cbf_margin_coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, indent=2)
    return cov


def fig_timeseries_pareto(df, payload, proposed, cfg, out_dir) -> None:
    """(a) edge die temperature over one ID day with the edge carbon intensity; (b) carbon vs P99 latency per
    method (ablations excluded). Filled markers: safe methods (T > T_crit time <= safe_baseline_thermal_max);
    hollow markers: methods that exceed it. The step line is the Pareto front of the safe methods."""
    calib = load_calibration(cfg)["devices"]
    colors = {proposed: "#1f4e9c", "CarbonOnly": "#e07b00", "FlopStatic": "#2a9d55"}
    fig = plt.figure(figsize=(11, 3.8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1b = ax1.twinx()
    drawn_ci = False
    for m in (proposed, "CarbonOnly", "FlopStatic"):
        cand = [pl for pl in payload.values() if pl["job"]["method"] == m and pl["job"]["regime"] == "ID"
                and pl.get("timeseries")]
        if not cand:
            continue
        ts = cand[0]["timeseries"]
        n = min(len(ts["t_h"]), int(24 * 60))
        th = np.array(ts["t_h"][:n])
        if not drawn_ci:
            ax1b.plot(th, ts["ci_edge"][:n], color="0.55", lw=1.0, ls="--", label="edge carbon intensity")
            ax1b.set_ylabel("edge carbon intensity (gCO$_2$/kWh)", color="0.4")
            drawn_ci = True
        T0 = np.array([row[0] for row in ts["T"][:n]])
        ax1.plot(th, T0, lw=0.9, color=colors[m], label=pretty(m))
    key0 = next(iter(calib)) if calib else None
    if key0:
        ax1.axhline(policy_t_crit(cfg, calib[key0]), color="red", ls="-.", lw=0.9, label="$T_{crit}$")
    ax1.set_xlabel("time (h)")
    ax1.set_ylabel("edge GPU die temperature (°C)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False)
    ax1.set_title("(a)", fontsize=9, y=1.09)

    ax2 = fig.add_subplot(1, 2, 2)
    thr = float(cfg.get("gates", {}).get("B1", {}).get("safe_baseline_thermal_max", 0.001))
    d = df[(df.sigma == df.sigma.min()) & ~df.method.isin(["Oracle", "OracleRobust"]) & ~df.method.str.contains("-")]
    agg = d.groupby("method")[["gco2_per_req", "latency_p99_ms", "thermal_violation_rate"]].mean().dropna()
    markers = "o^sDvP*Xph<>"
    for i, (m, r) in enumerate(agg.sort_values("gco2_per_req").iterrows()):
        safe = r["thermal_violation_rate"] <= thr
        c = "#1f4e9c" if m == proposed else f"C{i % 10}"
        ax2.scatter(r["latency_p99_ms"], 1e6 * r["gco2_per_req"], marker=markers[i % len(markers)],
                    s=70 if m == proposed else 40, facecolors=c if safe else "none", edgecolors=c, linewidths=1.2,
                    label=pretty(m) + ("" if safe else " (unsafe)"), zorder=3)
    pts = agg[agg.thermal_violation_rate <= thr].sort_values("latency_p99_ms")
    front, best = [], np.inf
    for m, r in pts.iterrows():
        if r["gco2_per_req"] < best:
            front.append((r["latency_p99_ms"], 1e6 * r["gco2_per_req"]))
            best = r["gco2_per_req"]
    if len(front) > 1:
        fx, fy = zip(*front)
        ax2.step(fx, fy, where="post", color="gray", lw=0.8, ls="--", zorder=1)
    if "Oracle" in set(df.method):
        ax2.axhline(1e6 * df[df.method == "Oracle"]["gco2_per_req"].mean(), color="k", lw=0.8, ls=":")
    ax2.axvline(cfg["qos"]["sla_ms"], color="red", lw=0.8, ls="-.")
    ax2.set_xscale("log")
    ax2.set_xlabel("P99 latency (ms)")
    ax2.set_ylabel("net carbon (gCO$_2$eq per $10^6$ requests)")
    ax2.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax2.set_title("(b)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_timeseries_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_noise(df, cfg, out_dir) -> None:
    """Net carbon vs carbon-signal error sigma, one panel per noise-test scenario (scenarios are not pooled)."""
    levels = cfg["carbon_noise"]["levels"]
    nt = cfg["full"]["noise_test"]
    d = df[df.sigma.isin(levels) & df.workload.isin(nt["workloads"]) & df.regime.isin(nt["regimes"])]
    scen = [sc for sc in nt.get("scenarios", cfg["full"]["scenarios"]) if sc in set(d.scenario)]
    if not scen:
        print("[fig] no noise-test runs -> fig_noise_robustness skipped")
        return
    fig, axes = plt.subplots(1, len(scen), figsize=(4.6 * len(scen), 3.3), squeeze=False)
    for ax, sc in zip(axes[0], scen):
        for m, x in d[d.scenario == sc].groupby("method"):
            g = x.groupby("sigma")["gco2_per_req"].agg(["mean", "std"])
            if len(g) < 2:
                continue
            ax.errorbar(100 * np.array(g.index), 1e6 * g["mean"], yerr=1e6 * g["std"], marker="o", ms=4, capsize=2,
                        lw=1.6 if m.startswith("PICTAR") else 1.0, label=pretty(m))
        ax.set_xlabel("carbon-signal error $\\sigma$ (%)")
        ax.set_ylabel("net carbon (gCO$_2$eq per $10^6$ requests)")
        ax.set_title(sc.replace("_", " / "), fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_noise_robustness.pdf"))
    plt.close(fig)


def fig_flop_carbon(payload, out_dir) -> dict:
    from routers.pi_ctar import flop_energy_deviation

    samples = []
    for pl in payload.values():
        if pl["job"]["method"] in ("LocalOnly", "CarbonOnly") and pl.get("samples"):
            samples += pl["samples"]
    if not samples:
        print("[fig] no per-request samples -> fig_flop_carbon skipped")
        return {}
    a = np.array([[np.nan if v is None else v for v in r] for r in samples], dtype=float)
    a = a[np.isfinite(a[:, 7])]
    dev = flop_energy_deviation(samples, throttled_only=True)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    thr = a[:, 6] < 1.0
    jit = 1 + 0.02 * np.random.default_rng(0).standard_normal(len(a))
    ax.scatter(a[~thr, 2] * jit[~thr], a[~thr, 5], s=3, alpha=0.3, label="not throttled")
    if thr.any():
        ax.scatter(a[thr, 2] * jit[thr], a[thr, 5], s=3, alpha=0.3, label="throttled")
    ax.set_xscale("log")
    ax.set_xlabel("FLOPs / request")
    ax.set_ylabel("gCO$_2$eq / request")
    lab, t = "throttled", dev.get("throttled", {})
    if not t.get("n"):                                 # no throttled request (T_crit policy limit < slowdown temperature)
        lab, t = "all edge requests", dev.get("all_edge", {})
    ax.set_title(f"{lab}: Spearman={t.get('spearman', float('nan')):.2f}, "
                 f"energy dev.={100 * t.get('energy_deviation', float('nan')):.1f}%", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_flop_carbon.pdf"))
    plt.close(fig)
    return dev


def _pretty_keys(o):
    """Method keys -> printed names (also inside 'A|B' pair keys) for exported JSON."""
    if isinstance(o, dict):
        return {"|".join(pretty(x) for x in k.split("|")) if isinstance(k, str) else k: _pretty_keys(v)
                for k, v in o.items()}
    return o


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs/full")
    ap.add_argument("--out-dir", default="paper_assets")
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--proposed", default="PICTAR", help="proposed method identifier")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = cfg_paths(cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    proposed = args.proposed or "PICTAR"
    df, payload = load_results(os.path.join(args.runs_dir, "results"), with_payload=True)
    if df.empty:
        raise SystemExit("no results found")
    df = df[df.status == "done"]
    df.assign(method=df.method.map(pretty)).to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    baselines = [m for m in cfg["full"]["baselines"] if m in set(df.method)]

    n_seeds = df[df.method == proposed]["seed"].nunique()
    if n_seeds < 10:
        print(f"[WARN] only {n_seeds} seeds for {proposed}: Wilcoxon cannot reach p<0.05 reliably (plan: >=10)")

    main_d = df[df.sigma == cfg["carbon_noise"]["default_sigma"]]
    for sc in sorted(main_d.scenario.dropna().unique()):
        for wl in sorted(main_d.workload.dropna().unique()):
            for rg in sorted(main_d.regime.dropna().unique()):
                table_main(main_d, proposed, baselines, sc, wl, rg, args.out_dir)
    table_ablation(main_d, proposed, args.out_dir)
    table_safety_thresholds(main_d, proposed, baselines, cfg, args.out_dir)
    table_calibration(cfg, p["artifacts"], args.out_dir)
    table_symbols(args.out_dir)
    fried = {}
    for sc in sorted(main_d.scenario.dropna().unique()):
        ms = [proposed] + [b for b in baselines if b not in ("Oracle", "OracleRobust")]
        fried[sc] = friedman_nemenyi(main_d[main_d.scenario == sc], ms)
    with open(os.path.join(args.out_dir, "friedman_nemenyi.json"), "w", encoding="utf-8") as f:
        json.dump(_pretty_keys(fried), f, indent=2)

    fig_calibration(cfg, args.out_dir)
    fig_cbf_margin(cfg, args.out_dir)
    fig_timeseries_pareto(main_d, payload, proposed, cfg, args.out_dir)
    fig_noise(df, cfg, args.out_dir)
    dev = fig_flop_carbon(payload, args.out_dir)
    with open(os.path.join(args.out_dir, "flop_energy_deviation.json"), "w", encoding="utf-8") as f:
        json.dump(dev, f, indent=2, default=float)
    print(f"[OK] assets written to {args.out_dir}")


if __name__ == "__main__":
    main()
