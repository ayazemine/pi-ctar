"""Generate every number quoted in the paper text as LaTeX macros (paper_text/numbers.tex) from the result files.

    python tools/paper_numbers.py

No number in the manuscript is typed by hand: the text uses these macros only. paper_text/numbers.json keeps the
raw value and the source file of every macro (traceability). Macro names contain letters only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import analyze_and_export as aex  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.results import load_results, paired  # noqa: E402

OUT_TEX = os.path.join("paper_text", "numbers.tex")
OUT_JSON = os.path.join("paper_text", "numbers.json")
SC = {"edgeFR_cloudTR": "FRTR", "edgeTR_cloudFR": "TRFR", "edgeTR_cloudDE": "TRDE"}
WL = {"resnet": "Resnet", "bert": "Bert"}
RG = {"ID": "ID", "OOD": "OOD"}
THR = {0.0: "Zero", 0.001: "Tenth", 0.01: "One", 0.05: "Five"}
MS = {"PICTAR": "Prop", "PICTAR-noCBF": "PropNoCBF", "PICTAR-noEE": "PropNoEE", "PICTAR-DE": "PropDE",
      "Oracle": "Oracle", "OracleRobust": "OracleRob", "LocalOnly": "LocalOnly", "CloudOnly": "CloudOnly",
      "FlopStatic": "FlopStatic", "LatencyGreedy": "LatencyGreedy", "CarbonOnly": "CarbonOnly",
      "PlainMLP": "PlainMLP", "MPC": "MPC", "PPO": "PPO", "Clover": "Clover", "GreenScale": "GreenScale"}
PROP = "PICTAR"
M: dict[str, tuple[str, object, str]] = {}


def put(name: str, text: str, raw, src: str) -> None:
    assert name.isalpha(), name
    assert name not in M, f"duplicate macro {name}"
    M[name] = (text, raw, src)


def f(x, d=1) -> str:
    return f"{x:.{d}f}"


def baselines_of(cfg, df):
    return [m for m in cfg["full"]["baselines"] if m in set(df.method) and m not in ("Oracle", "OracleRobust")]


def cell_numbers(df, cfg, src, prefix=""):
    """Per (scenario, workload, regime): carbon (mg/request) and T > T_crit time (%) for every method; best safe
    baseline and reduction for every threshold; Oracle gaps; Wilcoxon (Holm) vs the best safe baseline."""
    sla_max = float(cfg["qos"]["sla_violation_target"])
    base = baselines_of(cfg, df)
    for (sc, wl, rg), x in df.groupby(["scenario", "workload", "regime"]):
        cell = prefix + SC[sc] + WL[wl] + RG[rg]
        m = x.groupby("method").agg(g=("gco2_per_req", "mean"), th=("thermal_violation_rate", "mean"),
                                    sla=("sla_violation_rate", "mean"), edge=("edge_share", "mean"))
        for meth, r in m.iterrows():
            if meth not in MS:
                continue
            put(f"carb{cell}{MS[meth]}", f(1e6 * r.g, 0), float(1e6 * r.g), src)
            put(f"therm{cell}{MS[meth]}", f(100 * r.th, 2), float(100 * r.th), src)
            if meth == PROP:
                put(f"sla{cell}{MS[meth]}", f(100 * (r.sla or 0.0), 2), float(100 * (r.sla or 0.0)), src)
                put(f"edge{cell}{MS[meth]}", f(100 * r.edge, 0), float(100 * r.edge), src)
        gp = m.loc[PROP, "g"]
        for thr, tn in THR.items():
            s = m.loc[[b for b in base if b in m.index]]
            s = s[(s.th <= thr) & (s.sla.fillna(0.0) <= sla_max)]
            if s.empty:
                continue
            b = s.g.idxmin()
            red = 100 * (1 - gp / s.g.min())
            put(f"red{cell}{tn}", f(red, 1), float(red), src)
            put(f"best{cell}{tn}", aex.pretty(b), b, src)
            if tn == "Tenth":
                pv = {}
                for bb in base:
                    pr = paired(x, PROP, bb, "gco2_per_req")
                    pv[bb] = (float(stats.wilcoxon(pr["a"], pr["b"]).pvalue)
                              if len(pr) >= 2 and not np.allclose(pr["a"], pr["b"]) else float("nan"))
                padj = aex.holm(pv)
                pr = paired(x, PROP, b, "gco2_per_req")
                put(f"pval{cell}", f(padj.get(b, float("nan")), 4), padj.get(b), src)
                put(f"wins{cell}", str(int((pr["a"] < pr["b"]).sum())), int((pr["a"] < pr["b"]).sum()), src)
                put(f"nseeds{cell}", str(len(pr)), len(pr), src)
        for o, on in (("Oracle", "Oracle"), ("OracleRobust", "OracleRob")):
            if o in m.index:
                gap = 100 * (gp / m.loc[o, "g"] - 1)
                put(f"gap{cell}{on}", f(gap, 1), float(gap), src)


def main() -> None:
    cfg = load_config("configs/experiments.yaml")
    sigma0 = cfg["carbon_noise"]["default_sigma"]
    df, _ = load_results("runs/full/results")
    df = df[df.status == "done"]
    main_d = df[df.sigma == sigma0]
    src = "runs/full/results (hold-out days 5-7)"
    cell_numbers(main_d, cfg, src)

    # global safety / QoS / overhead of the proposed method (all scenarios, sigma0)
    p = main_d[main_d.method == PROP]
    put("propThermMax", f(100 * p.thermal_violation_rate.max(), 2), float(p.thermal_violation_rate.max()), src)
    put("propSlaMean", f(100 * p.sla_violation_rate.mean(), 2), float(p.sla_violation_rate.mean()), src)
    put("propSlaMax", f(100 * p.sla_violation_rate.max(), 1), float(p.sla_violation_rate.max()), src)
    put("propAccLossMax", f(100 * p.acc_loss.max(), 1), float(p.acc_loss.max()), src)
    put("propDecisionUs", f(p.decision_us_mean.mean(), 1), float(p.decision_us_mean.mean()), src)
    put("propCtrlFrac", f(100 * p.ctrl_time_frac.mean(), 3), float(p.ctrl_time_frac.mean()), src)
    put("propTmax", f(p.max_temp_c.max(), 1), float(p.max_temp_c.max()), src)
    put("nRuns", f"{len(df):,}".replace(",", "{,}"), int(len(df)), src)
    put("nSeeds", str(main_d.seed.nunique()), int(main_d.seed.nunique()), src)
    put("nReqPerRun", f"{main_d.n_requests.median() / 1e6:.1f}", float(main_d.n_requests.median()), src)
    for meth in ("CarbonOnly", "FlopStatic", "Clover", "LatencyGreedy", "PICTAR-noCBF"):
        y = main_d[(main_d.method == meth) & (main_d.regime == "OOD")]
        put(f"thermOODMax{MS[meth]}", f(100 * y.groupby("scenario").thermal_violation_rate.mean().max(), 0),
            float(y.groupby("scenario").thermal_violation_rate.mean().max()), src)

    # ablations, pooled over all scenarios (as in table_ablation_ctrl.tex)
    g0 = p.gco2_per_req.mean()
    for meth in ("PICTAR-noCBF", "PICTAR-noEE", "PICTAR-DE"):
        y = main_d[main_d.method == meth]
        put(f"abl{MS[meth]}", f(100 * (y.gco2_per_req.mean() / g0 - 1), 1), float(y.gco2_per_req.mean() / g0 - 1), src)
        put(f"ablTherm{MS[meth]}", f(100 * y.thermal_violation_rate.mean(), 1), float(y.thermal_violation_rate.mean()), src)
    for meth in ("PICTAR-noEE",):
        for (sc, wl), y in main_d[main_d.method.isin([PROP, meth])].groupby(["scenario", "workload"]):
            gg = y.groupby("method").gco2_per_req.mean()
            put(f"abl{MS[meth]}{SC[sc]}{WL[wl]}", f(100 * (gg[meth] / gg[PROP] - 1), 0), float(gg[meth] / gg[PROP] - 1), src)

    # carbon-noise test
    nt = df[(df.workload == "resnet") & (df.regime == "ID") & df.scenario.isin(cfg["full"]["noise_test"]["scenarios"])]
    for (sc, meth, s), y in nt.groupby(["scenario", "method", "sigma"]):
        if meth in MS and s in (0.05, 0.15, 0.25):
            put(f"noise{SC[sc]}{MS[meth]}{ {0.05: 'Low', 0.15: 'Mid', 0.25: 'High'}[s] }",
                f(1e6 * y.gco2_per_req.mean(), 0), float(1e6 * y.gco2_per_req.mean()), src)

    # sensitivity: attributional network energy (same days, same tuned parameters)
    sdf, _ = load_results("runs_sens_netattr/full/results")
    sdf = sdf[(sdf.status == "done") & (sdf.sigma == sigma0)]
    cell_numbers(sdf, cfg, "runs_sens_netattr/full/results (hold-out days 5-7, 0.003 kWh/GB)", prefix="att")
    put("attPropThermMax", f(100 * sdf[sdf.method == PROP].thermal_violation_rate.max(), 2),
        float(sdf[sdf.method == PROP].thermal_violation_rate.max()), "runs_sens_netattr/full/results")

    # price of robustness (tuning day): carbon vs delta
    ds = pd.read_csv("runs/delta_sensitivity_tuneday.csv")
    dsrc = "runs/delta_sensitivity_tuneday.csv (tuning day 4)"
    vmap = {"delta=5.25 (calibrated)": "Cal", "delta=4": "Four", "delta=2.5": "TwoHalf", "delta=1": "One",
            "Oracle": "Oracle", "Oracle (T_crit-delta)": "OracleRob"}
    for (v, wl, rg), y in ds.groupby(["variant", "workload", "regime"]):
        if v in vmap:
            put(f"dsens{WL[wl]}{rg}{vmap[v]}", f(y.mgco2_per_req.mean(), 0), float(y.mgco2_per_req.mean()), dsrc)

    # calibration, CBF check, margin coverage
    cal = json.load(open("configs/calibration.json"))["devices"]["nvidia_geforce_rtx_3090"]
    csrc = "configs/calibration.json"
    for k, nm, d in (("R_th", "calRth", 4), ("C_th", "calCth", 1), ("R_jc", "calRjc", 4),
                     ("T_amb_offset", "calTambOff", 1), ("P_idle", "calPidle", 1), ("p1", "calPone", 0),
                     ("beta", "calBeta", 2), ("alpha", "calAlpha", 2), ("delta_c", "calDelta", 2),
                     ("delta_p99", "calDeltaPnn", 2), ("fit_rmse_T_val", "calRmseVal", 2),
                     ("fit_rmse_T_train", "calRmseTrain", 2), ("one_step_rmse_val", "calOneStepRmse", 2),
                     ("n_train", "calNtrain", 0), ("n_val", "calNval", 0), ("T_slowdown", "calTslow", 0)):
        put(nm, f(float(cal[k]), d), float(cal[k]), csrc)
    put("calTauSec", f(cal["R_th"] * cal["C_th"], 0), cal["R_th"] * cal["C_th"], csrc + " (R_th C_th)")
    chk = json.load(open("runs/artifacts/cbf_check.json"))
    for rg in ("ID", "OOD"):
        lo, hi = chk[rg]["gamma_interval"]
        put(f"gammaLo{rg}", f(lo, 3), lo, "runs/artifacts/cbf_check.json")
        put(f"gammaHi{rg}", f(hi, 3), hi, "runs/artifacts/cbf_check.json")
        dv = chk[rg]["devices"]["nvidia_geforce_rtx_3090"]
        put(f"deltaMax{rg}", f(dv["delta_max_V2a"], 2), dv["delta_max_V2a"], "runs/artifacts/cbf_check.json")
        put(f"tambEffMax{rg}", f(dv["T_amb_eff_max"], 1), dv["T_amb_eff_max"], "runs/artifacts/cbf_check.json")
    cov = json.load(open("paper_assets/main/cbf_margin_coverage.json"))["nvidia_geforce_rtx_3090"]
    for lab, nm in (("ID (calibration run)", "ID"), ("OOD (separate run)", "OOD")):
        put(f"cov{nm}", f(100 * cov[lab]["coverage"], 2), cov[lab]["coverage"], "paper_assets/main/cbf_margin_coverage.json")
        put(f"covMaxErr{nm}", f(cov[lab]["max_abs"], 2), cov[lab]["max_abs"], "paper_assets/main/cbf_margin_coverage.json")
        put(f"covN{nm}", str(cov[lab]["n"]), cov[lab]["n"], "paper_assets/main/cbf_margin_coverage.json")
    fl = json.load(open("paper_assets/main/flop_energy_deviation.json"))["all_edge"]
    put("flopSpearman", f(fl["spearman"], 2), fl["spearman"], "paper_assets/main/flop_energy_deviation.json")
    put("flopEnergyDev", f(100 * fl["energy_deviation"], 1), fl["energy_deviation"], "paper_assets/main/flop_energy_deviation.json")
    put("flopNedge", f"{fl['n']:,}".replace(",", "{,}"), fl["n"], "paper_assets/main/flop_energy_deviation.json")

    # DNN exit profiles (measured on the RTX 3090)
    prof = json.load(open("configs/accuracy_profiles.json"))
    for key, wn in (("resnet50_imagenet", "Resnet"), ("bert_base_sst2", "Bert")):
        ex = prof[key]["exits"]
        dv = prof[key]["devices"]["nvidia_geforce_rtx_3090"]
        for i, nm in enumerate(("One", "Two", "Three", "Four")):
            put(f"acc{wn}{nm}", f(100 * ex[i]["acc"], 1), ex[i]["acc"], "configs/accuracy_profiles.json")
            put(f"lat{wn}{nm}", f(dv["latency_ms"][i], 1), dv["latency_ms"][i], "configs/accuracy_profiles.json")
            put(f"en{wn}{nm}", f(dv["energy_j"][i], 1), dv["energy_j"][i], "configs/accuracy_profiles.json")
            put(f"gflop{wn}{nm}", f(ex[i]["flops"] / 1e9, 0), ex[i]["flops"], "configs/accuracy_profiles.json")
        put(f"batch{wn}", str(dv["batch_size"]), dv["batch_size"], "configs/accuracy_profiles.json")

    # carbon-intensity data (full year 2024 and hold-out days)
    for reg, nm in (("TR", "TR"), ("FR", "FR"), ("DE", "DE")):
        c = pd.read_csv(cfg["paths"]["carbon"][reg])
        v = c["carbon_intensity_gco2_kwh"]
        put(f"ciMean{nm}", f(v.mean(), 0), float(v.mean()), cfg["paths"]["carbon"][reg])
        put(f"ciMin{nm}", f(v.min(), 0), float(v.min()), cfg["paths"]["carbon"][reg])
        put(f"ciMax{nm}", f(v.max(), 0), float(v.max()), cfg["paths"]["carbon"][reg])
        put(f"ciHours{nm}", f"{len(v):,}".replace(",", "{,}"), int(len(v)), cfg["paths"]["carbon"][reg])
    tr = pd.read_csv(cfg["paths"]["carbon"]["TR"])["carbon_intensity_gco2_kwh"]
    de = pd.read_csv(cfg["paths"]["carbon"]["DE"])["carbon_intensity_gco2_kwh"]
    n = min(len(tr), len(de))
    put("ciFracDElowerTR", f(100 * (de[:n].values < tr[:n].values).mean(), 0),
        float((de[:n].values < tr[:n].values).mean()), "data/carbon_de.csv, data/carbon_tr.csv")

    # configuration constants
    put("tCrit", f(cfg["edge"]["thermal_envelope"]["t_crit_c"], 0), cfg["edge"]["thermal_envelope"]["t_crit_c"], "configs/experiments.yaml")
    put("dtCtrl", f(cfg["sim"]["dt_s"], 0), cfg["sim"]["dt_s"], "configs/experiments.yaml")
    put("slaMs", f(cfg["qos"]["sla_ms"], 0), cfg["qos"]["sla_ms"], "configs/experiments.yaml")
    put("slaTarget", f(100 * cfg["qos"]["sla_violation_target"], 0), cfg["qos"]["sla_violation_target"], "configs/experiments.yaml")
    put("accDrop", f(100 * cfg["qos"]["a_min_drop"], 0), cfg["qos"]["a_min_drop"], "configs/experiments.yaml")
    put("pue", f(cfg["cloud"]["pue"], 2), cfg["cloud"]["pue"], "configs/experiments.yaml")
    put("netMarg", f"{cfg['network']['energy_kwh_per_gb']:g}", cfg["network"]["energy_kwh_per_gb"], "configs/experiments.yaml")
    put("netAttr", "0.003", 0.003, "configs/sens_network_attributional.yaml")
    put("oodOffset", f(cfg["ambient"]["ood_offset_c"], 0), cfg["ambient"]["ood_offset_c"], "configs/experiments.yaml")
    put("tAmbBase", f(cfg["ambient"]["base_c"], 0), cfg["ambient"]["base_c"], "configs/experiments.yaml")
    put("rttEdge", f(cfg["edge"]["rtt_ms"], 0), cfg["edge"]["rtt_ms"], "configs/experiments.yaml")
    put("rttCloud", f(cfg["cloud"]["rtt_ms"], 0), cfg["cloud"]["rtt_ms"], "configs/experiments.yaml")
    put("bwCloud", f(cfg["cloud"]["bandwidth_mbps"], 0), cfg["cloud"]["bandwidth_mbps"], "configs/experiments.yaml")
    put("ctrlPowerW", f(cfg["sim"]["ctrl_power_w"], 0), cfg["sim"]["ctrl_power_w"], "configs/experiments.yaml")
    put("plantMismatch", f(100 * cfg["sim"]["plant_mismatch"], 0), cfg["sim"]["plant_mismatch"], "configs/experiments.yaml")
    put("tuneBudget", str(cfg["tuning"]["budget"]), cfg["tuning"]["budget"], "configs/experiments.yaml")
    put("replicas", str(cfg["edge"]["replicas_per_device"]), cfg["edge"]["replicas_per_device"], "configs/experiments.yaml")
    put("oracleSlot", f(cfg["oracle"]["slot_s"], 0), cfg["oracle"]["slot_s"], "configs/experiments.yaml")
    put("rhoMax", f(cfg["oracle"]["rho_max"], 2), cfg["oracle"]["rho_max"], "configs/experiments.yaml")
    put("arRho", f(cfg["carbon_noise"]["ar_rho"], 1), cfg["carbon_noise"]["ar_rho"], "configs/experiments.yaml")
    put("reqMBResnet", f(cfg["workloads"]["resnet"]["request_bytes"] / 1e6, 2), cfg["workloads"]["resnet"]["request_bytes"], "configs/experiments.yaml")
    put("reqKBBert", f(cfg["workloads"]["bert"]["request_bytes"] / 1e3, 0), cfg["workloads"]["bert"]["request_bytes"], "configs/experiments.yaml")
    put("processNoise", f(cfg["sim"]["process_noise_c"], 2), cfg["sim"]["process_noise_c"], "configs/experiments.yaml")
    put("diurnalAmp", f(cfg["ambient"]["diurnal_amp_c"], 0), cfg["ambient"]["diurnal_amp_c"], "configs/experiments.yaml")
    put("sigmaDefault", f(cfg["carbon_noise"]["default_sigma"], 2), cfg["carbon_noise"]["default_sigma"], "configs/experiments.yaml")
    put("outerPeriodMin", f(cfg["sim"]["outer_period_s"] / 60, 0), cfg["sim"]["outer_period_s"], "configs/experiments.yaml")
    put("tSlowdown", f(json.load(open("configs/calibration.json"))["devices"]["nvidia_geforce_rtx_3090"]["T_slowdown"], 0), 95, "configs/calibration.json")
    put("peakUtil", f(100 * cfg["workload_scaling"]["target_peak_edge_util"], 0), cfg["workload_scaling"]["target_peak_edge_util"], "configs/experiments.yaml")

    os.makedirs("paper_text", exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as fh:
        fh.write("% AUTO-GENERATED by tools/paper_numbers.py -- do not edit. Sources: paper_text/numbers.json\n")
        for k, (t, _, _) in sorted(M.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{t}\\xspace}}\n")
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump({k: {"text": t, "value": v, "source": s} for k, (t, v, s) in sorted(M.items())}, fh, indent=1,
                  default=float)
    print(f"[OK] {len(M)} macros -> {OUT_TEX}")


if __name__ == "__main__":
    main()
