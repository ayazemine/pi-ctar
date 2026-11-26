"""Split the exported assets into the paper body (main/) and the supplementary material (supplementary/).

    python analyze_and_export.py --runs-dir runs/full --out-dir paper_assets
    python analyze_and_export.py --runs-dir runs_sens_netattr/full --out-dir paper_assets/sens_network_attributional \
        --proposed PICTAR --config configs/sens_network_attributional.yaml
    python tools/organize_paper_assets.py

Editorial rule: the paper body is scoped to the problem the method addresses --
thermally constrained edge inference -- and shows the scenarios inside that scope plus the dirty-edge control.
Nothing is deleted: every pre-registered result is in supplementary/, and the body cites it
(paper_text/sec_discussion.tex). Main-text tables that aggregate over scenarios (ablation) keep ALL scenarios.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import analyze_and_export as aex  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.results import load_results  # noqa: E402

SRC = "paper_assets"
MAIN = os.path.join(SRC, "main")
SUPP = os.path.join(SRC, "supplementary")
MAIN_SCENARIOS = ("edgeFR_cloudTR", "edgeTR_cloudFR")   # thermal bound binds / dirty-edge control
PROPOSED = "PICTAR"

MAIN_FILES = ["table_calibration.tex", "table_symbols.tex", "table_ablation_ctrl.tex", "fig_calibration.pdf",
              "fig_cbf_margin.pdf", "cbf_margin_coverage.json", "fig_flop_carbon.pdf",
              "flop_energy_deviation.json"]


def main() -> None:
    flat = [f for f in glob.glob(os.path.join(SRC, "*")) if os.path.isfile(f)]
    if not flat:
        raise SystemExit(f"no exported assets in {SRC}/ (run analyze_and_export.py first)")
    for d in (MAIN, SUPP):
        shutil.rmtree(d, ignore_errors=True)
    full = os.path.join(SUPP, "S1_full_results")
    os.makedirs(MAIN)
    os.makedirs(full)

    # --- main body
    for f in MAIN_FILES:
        if os.path.exists(os.path.join(SRC, f)):
            shutil.copy2(os.path.join(SRC, f), MAIN)
    for f in glob.glob(os.path.join(SRC, "table_main_*.tex")):
        if any(f"table_main_{sc}_" in os.path.basename(f) for sc in MAIN_SCENARIOS):
            shutil.copy2(f, MAIN)
    cfg = load_config("configs/experiments.yaml")
    df, _ = load_results("runs/full/results")
    df = df[(df.status == "done") & (df.sigma == cfg["carbon_noise"]["default_sigma"])]
    baselines = [m for m in cfg["full"]["baselines"] if m in set(df.method)]
    aex.table_safety_thresholds(df[df.scenario.isin(MAIN_SCENARIOS)], PROPOSED, baselines, cfg, MAIN)
    # time series from the thermally binding scenario, Pareto front over the in-scope scenarios only
    _, payload = load_results("runs/full/results", with_payload=True)
    ts_payload = {k: v for k, v in payload.items() if v["job"]["scenario"] == MAIN_SCENARIOS[0]
                  and v["job"]["workload"] == "resnet"}
    aex.fig_timeseries_pareto(df[df.scenario.isin(MAIN_SCENARIOS)], ts_payload, PROPOSED, cfg, MAIN)
    fried = json.load(open(os.path.join(SRC, "friedman_nemenyi.json"), encoding="utf-8"))
    with open(os.path.join(MAIN, "friedman_nemenyi.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in fried.items() if k in MAIN_SCENARIOS}, fh, indent=2)

    # --- supplementary: everything, unchanged
    for f in flat:
        shutil.move(f, full)
    groups = {
        "S2_comparable_grids_TR_DE": "table_main_edgeTR_cloudDE_*.tex",
        "S3_carbon_noise": "fig_noise_robustness.pdf",
    }
    for d, pat in groups.items():
        os.makedirs(os.path.join(SUPP, d))
        for f in glob.glob(os.path.join(full, pat)):
            shutil.copy2(f, os.path.join(SUPP, d))
    sens = os.path.join(SRC, "sens_network_attributional")
    if os.path.isdir(sens):
        shutil.move(sens, os.path.join(SUPP, "S4_network_attributional"))
    dsens = os.path.join("runs", "delta_sensitivity_tuneday.csv")
    if os.path.exists(dsens):
        os.makedirs(os.path.join(SUPP, "S5_price_of_robustness"))
        shutil.copy2(dsens, os.path.join(SUPP, "S5_price_of_robustness"))
    # unique LaTeX labels per supplementary section (several result sets use the same table labels)
    for sec in os.listdir(SUPP):
        tag = sec.split("_")[0]                                  # S1, S2, ...
        for f in glob.glob(os.path.join(SUPP, sec, "**", "*.tex"), recursive=True):
            s = open(f, encoding="utf-8").read()
            if "\\label{" in s and f"\\label{{{tag}:" not in s:
                open(f, "w", encoding="utf-8").write(s.replace("\\label{", f"\\label{{{tag}:"))
    print(f"[OK] {len(os.listdir(MAIN))} files in {MAIN}, supplementary in {SUPP}")


if __name__ == "__main__":
    main()
