"""Append SHA-256 digests of the frozen artefacts to PREREGISTRATION.md (run once, before the hold-out run)."""
import glob
import hashlib
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = (["configs/experiments.yaml", "configs/sens_network_attributional.yaml", "configs/calibration.json",
          "configs/accuracy_profiles.json", "data/carbon_tr.csv", "data/carbon_fr.csv", "data/carbon_de.csv",
          "data/workload_trace.csv", "routers/plan_b1_greybox_lyapunov.py", "routers/cbf_safety_filter.py",
          "routers/base.py", "env/thermal_rc.py", "env/workload_carbon.py", "env/factory.py", "simulate.py",
          "baselines/offline_oracle_milp.py", "analyze_and_export.py"]
         + sorted(os.path.relpath(p, ROOT).replace("\\", "/")
                  for p in glob.glob(os.path.join(ROOT, "runs", "artifacts", "tuned", "*.json"))
                  if not p.endswith(".progress.json")))


def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    path = os.path.join(ROOT, "PREREGISTRATION.md")
    s = open(path, encoding="utf-8").read()
    if "Frozen at " in s:
        raise SystemExit("digests already present: PREREGISTRATION.md is frozen")
    lines = [f"Frozen at {time.strftime('%Y-%m-%d %H:%M:%S')} (local time).", "", "| file | sha256 |", "|---|---|"]
    lines += [f"| `{p}` | `{sha(p)}` |" for p in FILES if os.path.exists(os.path.join(ROOT, p))]
    open(path, "w", encoding="utf-8").write(s.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"[OK] {len(lines) - 4} digests appended")
