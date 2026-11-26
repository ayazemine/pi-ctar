"""Convert raw public data into the standardized CSVs used by the simulator.

    # Electricity Maps (hourly export) or ENTSO-E derived CSV -> standardized carbon CSV
    python data/prepare_data.py carbon --input raw/FR_2024_hourly.csv --out data/carbon_fr.csv
    python data/prepare_data.py carbon --input raw/TR_2024_hourly.csv --out data/carbon_tr.csv
    # Token-free route (used for the paper data): IEA Real-Time Electricity Tracker, direct CO2 intensity,
    # FR timing verified against Energy-Charts; then standardize, filling only gaps <= 3 h
    python data/prepare_data.py iea-fetch --country TUR --start 2024-01-01 --end 2025-01-01 --out raw/carbon/iea_rte_TUR_2024_hourly.csv
    python data/prepare_data.py iea-fetch --country FRA --start 2024-01-01 --end 2025-01-01 --check-ec fr --out raw/carbon/iea_rte_FRA_2024_hourly.csv
    python data/prepare_data.py carbon --input raw/carbon/iea_rte_TUR_2024_hourly.csv --out data/carbon_tr.csv --value-col carbon_intensity_gco2_kwh --start 2024-01-01 --end 2024-12-31 --max-gap-h 3
    # Turkey alternative: EPIAS Seffaflik "Gercek Zamanli Uretim" export (hourly MWh per source, local time)
    python data/prepare_data.py epias --input raw/epias_gercek_zamanli_uretim_2024.csv --out data/carbon_tr.csv
    # Azure Functions 2019 trace (invocations_per_function_md.anon.dXX.csv, one file per day)
    python data/prepare_data.py workload --input raw/azure/invocations_per_function_md.anon.d*.csv --out data/workload_trace.csv
    # SMOKE TEST ONLY (marked synthetic; refused unless sim.allow_synthetic_data: true)
    python data/prepare_data.py synthetic --out-dir data/synthetic --days 8

Outputs
  carbon  : datetime_utc, carbon_intensity_gco2_kwh
  workload: minute, invocations
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

DT_CANDIDATES = ["datetime_utc", "Datetime (UTC)", "datetime", "Datetime", "timestamp", "DateTime (UTC)"]


def _pick(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit(f"cannot find {what} column; available: {list(df.columns)} (use --datetime-col/--value-col)")


def cmd_carbon(a) -> None:
    df = pd.read_csv(a.input)
    tcol = a.datetime_col or _pick(df, DT_CANDIDATES, "datetime")
    if a.value_col:
        vcol = a.value_col
    else:
        cands = [c for c in df.columns if "carbon" in c.lower() and "intensity" in c.lower()]
        pref = [c for c in cands if a.basis in c.lower()] or cands
        if not pref:
            raise SystemExit(f"no carbon intensity column found in {list(df.columns)}")
        vcol = pref[0]
    out = pd.DataFrame({"datetime_utc": pd.to_datetime(df[tcol], utc=True),
                        "carbon_intensity_gco2_kwh": pd.to_numeric(df[vcol], errors="coerce")}).dropna()
    out = out.sort_values("datetime_utc").drop_duplicates("datetime_utc")
    if a.start:
        out = out[out["datetime_utc"] >= pd.Timestamp(a.start, tz="UTC")]
    if a.end:
        out = out[out["datetime_utc"] < pd.Timestamp(a.end, tz="UTC") + pd.Timedelta(days=1)]
    if a.max_gap_h > 0:   # fill only short gaps (<= max_gap_h missing hours) by linear interpolation
        s = out.set_index("datetime_utc")["carbon_intensity_gco2_kwh"]
        full = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="1h"))
        miss = full.isna()
        run_id = (~miss).cumsum()
        run_len = miss.groupby(run_id).transform("sum")
        fill = miss & (run_len <= a.max_gap_h)
        full = full.where(~fill, full.interpolate(method="time", limit_area="inside"))
        long_gaps = miss & ~fill
        print(f"  {int(miss.sum())} missing hours: {int(fill.sum())} filled (gaps <= {a.max_gap_h} h), "
              f"{int(long_gaps.sum())} left missing (longer gaps)")
        out = full.dropna().rename_axis("datetime_utc").reset_index()
    out["datetime_utc"] = out["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[OK] {len(out)} hourly rows ({vcol}) -> {a.out}")


# Life-cycle emission factors [gCO2eq/kWh]: IPCC AR5 WGIII Annex III (2014), Table A.III.2 medians
# (the defaults Electricity Maps uses); oil 650 and other 700 follow Electricity Maps. Lignite is mapped to the
# coal value (no separate AR5 median) and Turkish geothermal fields emit far more non-condensable CO2 than the
# global median -> CHECK both and override with --factors '{"lignite": ..., "geothermal": ...}' if needed.
EPIAS_FACTORS = {"coal": 820.0, "lignite": 820.0, "gas": 490.0, "oil": 650.0, "hydro": 24.0, "wind": 11.0,
                 "solar": 45.0, "geothermal": 38.0, "biomass": 230.0, "nuclear": 12.0, "other": 700.0}
# normalized column-name fragment -> source (first match wins, so "ithal komur" precedes the import rule)
EPIAS_SOURCES = [("ithal komur", "coal"), ("tas komur", "coal"), ("taskomur", "coal"), ("asfaltit", "coal"),
                 ("hard coal", "coal"), ("imported coal", "coal"), ("linyit", "lignite"), ("lignite", "lignite"),
                 ("dogal gaz", "gas"), ("dogalgaz", "gas"), ("lng", "gas"), ("natural gas", "gas"),
                 ("fuel oil", "oil"), ("fuel-oil", "oil"), ("fueloil", "oil"), ("nafta", "oil"), ("naphtha", "oil"),
                 ("barajli", "hydro"), ("akarsu", "hydro"), ("hydro", "hydro"), ("dam", "hydro"), ("river", "hydro"),
                 ("ruzgar", "wind"), ("wind", "wind"), ("gunes", "solar"), ("solar", "solar"),
                 ("jeotermal", "geothermal"), ("geothermal", "geothermal"),
                 ("biyokutle", "biomass"), ("biyogaz", "biomass"), ("biomass", "biomass"),
                 ("nukleer", "nuclear"), ("nuclear", "nuclear"), ("atik isi", "other"), ("waste heat", "other"),
                 ("uluslararasi", None), ("ithalat", None), ("import", None), ("international", None),
                 ("toplam", None), ("total", None)]   # None = not counted (production-based CI excludes imports)


def _norm(col: str) -> str:
    s = str(col).translate(str.maketrans("ıİğĞüÜşŞöÖçÇ", "iIgGuUsSoOcC")).lower()
    return s.split("(")[0].replace("_", " ").strip()


def _num(s: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(s):    # Turkish number format "1.234,56"
        s = s.astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def cmd_epias(a) -> None:
    import json

    if a.input.lower().endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(a.input)
        except ImportError:
            raise SystemExit("reading .xlsx needs openpyxl (pip install openpyxl) -- or export CSV from EPIAS")
    else:
        df = pd.read_csv(a.input, sep=None, engine="python", encoding="utf-8-sig")
    cols = {_norm(c): c for c in df.columns}
    tcol = next((cols[k] for k in ("tarih", "date", "datetime") if k in cols), None)
    if tcol is None:
        raise SystemExit(f"no date column (Tarih/Date) in {list(df.columns)}")
    ts = df[tcol].astype(str)
    hcol = next((cols[k] for k in ("saat", "hour", "time") if k in cols), None)
    if hcol is not None:
        ts = ts.str.split(" ").str[0] + " " + df[hcol].astype(str)
    local = pd.to_datetime(ts, dayfirst=True, format="mixed")
    if local.dt.tz is None:
        local = local.dt.tz_localize(a.tz, ambiguous="NaT", nonexistent="NaT")
    factors = {**EPIAS_FACTORS, **(json.loads(a.factors) if a.factors else {})}

    emis = np.zeros(len(df))
    gen = np.zeros(len(df))
    used, unmapped = {}, []
    for c in df.columns:
        if c in (tcol, hcol):
            continue
        n = _norm(c)
        src = next((s for frag, s in EPIAS_SOURCES if frag in n), "unmapped")
        v = _num(df[c])
        if v.notna().sum() == 0:
            continue
        if src == "unmapped":
            unmapped.append(_norm(c))
            continue
        if src is None:
            continue
        v = v.fillna(0.0).clip(lower=0.0).values
        emis += v * factors[src]
        gen += v
        used[c] = src
    if unmapped:
        raise SystemExit(f"unmapped generation columns {unmapped}; extend EPIAS_SOURCES")
    ci = np.where(gen > 0, emis / np.maximum(gen, 1e-9), np.nan)
    out = pd.DataFrame({"datetime_utc": local.dt.tz_convert("UTC"), "carbon_intensity_gco2_kwh": ci}).dropna()
    out = out.sort_values("datetime_utc").drop_duplicates("datetime_utc")
    out["datetime_utc"] = out["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print("  mapping: " + ", ".join(f"{_norm(c)}->{s}" for c, s in used.items()))   # ASCII (Windows console)
    print(f"[OK] {len(out)} hourly rows, CI mean {out['carbon_intensity_gco2_kwh'].mean():.0f} "
          f"(min {out['carbon_intensity_gco2_kwh'].min():.0f}, max {out['carbon_intensity_gco2_kwh'].max():.0f}) "
          f"gCO2/kWh -> {a.out}")


# IEA Real-Time Electricity Tracker (public JSON API behind the web tool, no key). Hourly "co2" = IEA real-time
# average CO2 intensity of generation, DIRECT (point-of-generation) basis: renewables & nuclear = 0, no imports.
# The hourly endpoint returns an hour-of-day profile averaged over [from, to] (both inclusive) and grouped by
# DayType (Weekday/Saturday/Sunday): [D, D] -> label 00h of day D only; [D, D+1] -> labels 01h..23h of D only
# (its 00h mixes D and D+1). co2 labels are local wall-clock hours: verified for TUR (Europe/Istanbul, UTC+3)
# against EPIAS demand, and for FRA (Europe/Paris, incl. DST) with --check-ec fr, which reproduces the IEA values
# exactly from Energy-Charts (Fraunhofer ISE, unix-UTC timestamps) fuel shares. NB: the IEA *demand* labels for
# FRA are shifted by +1 h in some periods (e.g. Jan and early Apr 2024), so demand must not be used for timing.
IEA_RTE = "https://api.iea.org/rte"
IEA_TZ = {"TUR": "Europe/Istanbul", "FRA": "Europe/Paris", "DEU": "Europe/Berlin"}


def _get_json(url: str, cache: str | None = None, pause: float = 0.2):
    import json
    import time
    import urllib.error
    import urllib.request

    if cache and os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as f:
            return json.load(f)
    for i in range(7):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pi-ctar-research/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.load(r)
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if i == 6 or (isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(5 * 2 ** i)
    time.sleep(pause)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def _iea_day(cc: str, prop: str, day: pd.Timestamp, cache_dir: str) -> dict:
    """{hour_label: value} for local day `day` (missing hours simply absent)."""
    d0, d1 = day.strftime("%Y-%m-%d"), (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    q = lambda f, t: _get_json(f"{IEA_RTE}/{prop}/hourly/{cc}/timeseries?from={f}&to={t}",
                               os.path.join(cache_dir, cc, f"{prop}_{f}_{t}.json"))
    first, prof = q(d0, d0), q(d0, d1)
    if not first:
        return {}
    daytype = first[0]["DayType"]
    out = {0: first[0]["Value"]}
    for r in prof:
        h = int(str(r["Date"])[:2])
        if h > 0 and r["DayType"] == daytype and r["Value"] is not None:
            out[h] = r["Value"]
    return out


def _ec_shares_utc(country: str, start: pd.Timestamp, end: pd.Timestamp, cache_dir: str) -> pd.DataFrame:
    """Energy-Charts public_power generation shares of combustible sources, hourly, UTC index (interval start)."""
    parts = []
    for m in pd.date_range(start.to_period("M").start_time, end, freq="MS"):
        m1 = m + pd.offsets.MonthBegin(1)
        f, t = (m - pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%MZ"), (m1 + pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%MZ")
        d = _get_json(f"https://api.energy-charts.info/public_power?country={country}&start={f}&end={t}",
                      os.path.join(cache_dir, "energy_charts", f"public_power_{country}_{m:%Y-%m}.json"), pause=3.0)
        parts.append(pd.DataFrame({p["name"]: p["data"] for p in d["production_types"]},
                                  index=pd.to_datetime(d["unix_seconds"], unit="s", utc=True)))
    g = pd.concat(parts)
    g = g[~g.index.duplicated()].sort_index().apply(pd.to_numeric, errors="coerce").resample("1h").mean()
    skip = ("load", "residual", "share", "cross border", "consumption")
    gen = g[[c for c in g.columns if not any(k in c.lower() for k in skip)]].clip(lower=0)
    comb = [c for c in gen.columns if any(k in c.lower() for k in ("fossil", "waste", "biomass", "lignite", "coal", "gas", "oil"))]
    return gen[comb].fillna(0.0).div(gen.sum(axis=1), axis=0)


def _check_ec(df: pd.DataFrame, country: str, cache_dir: str) -> None:
    """Fit co2 = shares @ factors at UTC timing shifted by k hours; exact fit only at the true timing."""
    t = pd.to_datetime(df["datetime_utc"])
    x = _ec_shares_utc(country, t.min().tz_localize(None) - pd.Timedelta(days=1), t.max().tz_localize(None), cache_dir)
    y = df.set_index(t)["carbon_intensity_gco2_kwh"]
    for k in (-1, 0, 1):
        A = x.reindex(y.index + pd.Timedelta(hours=k))
        m = A.notna().all(axis=1).values
        coef, *_ = np.linalg.lstsq(A.values[m], y.values[m], rcond=None)
        res = np.abs(A.values[m] @ coef - y.values[m])
        print(f"  check vs Energy-Charts ({country}) shift {k:+d} h: {np.mean(res < 0.01):.1%} of {m.sum()} hours "
              f"reproduced within 0.01 g/kWh; factors " + ", ".join(f"{c}={v:.0f}" for c, v in zip(A.columns, coef)))


def cmd_iea_fetch(a) -> None:
    cc = a.country.upper()
    tz = a.tz or IEA_TZ.get(cc)
    if tz is None:
        raise SystemExit(f"no default timezone for {cc}; pass --tz")
    days = pd.date_range(a.start, a.end, freq="D")
    rows = []
    for i, day in enumerate(days):
        co2 = _iea_day(cc, "co2", day, a.cache_dir)
        dem = _iea_day(cc, "demand", day, a.cache_dir)
        for h in sorted(co2):
            rows.append({"local_date": day.strftime("%Y-%m-%d"), "hour_label": h,
                         "carbon_intensity_gco2_kwh": co2[h], "demand_gw": dem.get(h, np.nan)})
        if (i + 1) % 30 == 0:
            print(f"  {cc}: {i + 1}/{len(days)} days")
    df = pd.DataFrame(rows)
    local = pd.to_datetime(df["local_date"]) + pd.to_timedelta(df["hour_label"], unit="h")
    df["nominal_utc"] = local.dt.tz_localize(tz, ambiguous=np.ones(len(df), dtype=bool),
                                             nonexistent="NaT").dt.tz_convert("UTC")
    df["datetime_utc"] = df["nominal_utc"]
    df["label_minus_utc_h"] = ((local.dt.tz_localize("UTC") - df["datetime_utc"]).dt.total_seconds() / 3600).round()
    df = df.dropna(subset=["datetime_utc"]).sort_values(["datetime_utc", "hour_label"])
    dup = int(df["datetime_utc"].duplicated().sum())
    df = df.drop_duplicates("datetime_utc")
    if a.check_ec:
        _check_ec(df, a.check_ec, a.cache_dir)
    df["datetime_utc"] = df["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.drop(columns=["nominal_utc"]).to_csv(a.out, index=False)
    print("  label-minus-UTC offsets [h]: " + ", ".join(f"{int(k)}:{n}" for k, n in df["label_minus_utc_h"].value_counts().sort_index().items()))
    print(f"[OK] {cc}: {len(df)} hourly rows ({dup} duplicate UTC hours dropped) -> {a.out}")


def cmd_workload(a) -> None:
    files = sorted(f for pat in a.input for f in glob.glob(pat))
    if not files:
        raise SystemExit("no input files")
    per_day = []
    for f in files:
        df = pd.read_csv(f)
        minute_cols = [c for c in df.columns if str(c).isdigit()]
        if len(minute_cols) != 1440:
            raise SystemExit(f"{f}: expected 1440 minute columns, found {len(minute_cols)}")
        counts = df[sorted(minute_cols, key=int)].sum(axis=0).values.astype(float)
        per_day.append(counts)
        print(f"  {os.path.basename(f)}: {counts.sum():.0f} invocations")
    counts = np.concatenate(per_day)
    out = pd.DataFrame({"minute": np.arange(len(counts)), "invocations": counts})
    out.to_csv(a.out, index=False)
    print(f"[OK] {len(files)} days -> {a.out}")


def cmd_synthetic(a) -> None:
    rng = np.random.default_rng(a.seed)
    hours = pd.date_range("2024-03-01", periods=24 * a.days, freq="1h", tz="UTC")
    h = np.arange(len(hours)) % 24
    fr = 55 + 15 * np.cos(2 * np.pi * (h - 19) / 24) + rng.normal(0, 5, len(h))
    de = 380 - 160 * np.exp(-((h - 13) ** 2) / 8.0) + 60 * np.sin(2 * np.pi * np.arange(len(h)) / 97) + rng.normal(0, 25, len(h))
    for name, v in (("carbon_fr.csv", fr), ("carbon_tr.csv", de)):
        pd.DataFrame({"datetime_utc": hours.strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "carbon_intensity_gco2_kwh": np.maximum(5, v), "synthetic": 1}).to_csv(os.path.join(a.out_dir, name), index=False)
    m = np.arange(1440 * a.days)
    lam = 1000 * (1 + 0.6 * np.sin(2 * np.pi * (m / 1440.0 - 0.3))) * (1 + 0.1 * rng.standard_normal(len(m)))
    pd.DataFrame({"minute": m, "invocations": np.maximum(0, lam), "synthetic": 1}).to_csv(
        os.path.join(a.out_dir, "workload_trace.csv"), index=False)
    _synthetic_telemetry(a.out_dir, rng)
    print(f"[OK] SYNTHETIC smoke-test data ({a.days} days) written to {a.out_dir} -- never report results on it")


def _synthetic_telemetry(out_dir: str, rng) -> None:
    """Placeholder-device telemetry (calib + OOD) so that the surrogate phase can be smoke-tested.
    Generated by a two-node (die + heatsink) thermal model, i.e. NOT the simulator's 1st-order RC."""
    import json

    cal_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "calibration_placeholder.json")
    with open(cal_path, "r", encoding="utf-8") as f:
        devs = json.load(f)["devices"]
    for d in devs.values():
        if d.get("gpu_index") is None:
            continue
        for regime, ta, seed_off in (("calib", 25.0, 0), ("ood", 35.0, 1)):
            n = 1500
            r2 = np.random.default_rng(int(rng.integers(1 << 30)) + seed_off)
            lv = np.repeat(r2.choice([0, .2, .4, .6, .8, 1.0] if regime == "calib" else [0, .5, .9, 1, 1], n // 60 + 1), 60)[:n]
            Td, Ts = ta, ta
            rows = []
            for t in range(n):
                f_ = 1.0
                P = d["P_idle"] + d["p1"] * lv[t] * f_ ** d["beta"] + d["alpha"] * max(0.0, Td - ta)
                Td += (P - (Td - Ts) / (0.3 * d["R_th"])) / (0.1 * d["C_th"])
                Ts += ((Td - Ts) / (0.3 * d["R_th"]) - (Ts - ta) / (0.7 * d["R_th"])) / (0.9 * d["C_th"])
                rows.append([t, round(Td + r2.normal(0, 0.3), 2), round(P + r2.normal(0, 2), 2), lv[t],
                             1800, 1800, ta, lv[t], "", ""])
            name = f"telemetry_{'calib' if regime == 'calib' else 'ood'}_gpu{d['gpu_index']}.csv"
            pd.DataFrame(rows, columns=["t_s", "temp_c", "power_w", "util", "sm_clock_mhz", "sm_clock_max_mhz",
                                        "t_amb_c", "level", "fan_pct", "cpu_pct"]).to_csv(os.path.join(out_dir, name), index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("carbon")
    c.add_argument("--input", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--basis", choices=["lca", "direct"], default="lca", help="Electricity Maps LCA or direct CI")
    c.add_argument("--datetime-col")
    c.add_argument("--value-col")
    c.add_argument("--start", help="first UTC day to keep, YYYY-MM-DD")
    c.add_argument("--end", help="last UTC day to keep (inclusive), YYYY-MM-DD")
    c.add_argument("--max-gap-h", type=int, default=0, help="linearly fill gaps of at most this many hours (0 = off)")
    i = sub.add_parser("iea-fetch", help="IEA Real-Time Electricity Tracker hourly CO2 intensity (direct) -> raw CSV")
    i.add_argument("--country", required=True, help="ISO3 code, e.g. TUR, FRA")
    i.add_argument("--start", required=True, help="first local day, YYYY-MM-DD")
    i.add_argument("--end", required=True, help="last local day, YYYY-MM-DD (inclusive)")
    i.add_argument("--out", required=True)
    i.add_argument("--tz", help="timezone of the hour labels (default per country)")
    i.add_argument("--cache-dir", default=os.path.join("raw", "carbon", "iea_rte"), help="raw JSON responses")
    i.add_argument("--check-ec", help="Energy-Charts country code (e.g. fr): verify hour timing by reproducing the IEA values")
    e = sub.add_parser("epias", help="EPIAS hourly generation by source -> production-based CI")
    e.add_argument("--input", required=True, help=".csv or .xlsx export")
    e.add_argument("--out", required=True)
    e.add_argument("--tz", default="Europe/Istanbul", help="timezone of the export's timestamps")
    e.add_argument("--factors", help='JSON overrides, e.g. \'{"geothermal": 400}\'')
    w = sub.add_parser("workload")
    w.add_argument("--input", nargs="+", required=True)
    w.add_argument("--out", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--out-dir", default="data/synthetic")
    s.add_argument("--days", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"carbon": cmd_carbon, "iea-fetch": cmd_iea_fetch, "epias": cmd_epias, "workload": cmd_workload, "synthetic": cmd_synthetic}[a.cmd](a)


if __name__ == "__main__":
    main()
