"""Configuration loading. Never imports torch (safe to import in the orchestrator main process)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from utils.atomic_io import read_json

ROOT = Path(__file__).resolve().parents[1]


def rel(path: str | os.PathLike) -> str:
    """Resolve a project-relative path."""
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | None = None) -> dict:
    """Load a YAML config; `extends: <file>` (relative to the same folder) deep-merges over a parent."""
    path = rel(path or "configs/experiments.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(os.path.join(os.path.dirname(path), parent))
        base.pop("_config_path", None)
        cfg = _deep_merge(base, cfg)
    cfg["_config_path"] = path
    return cfg


def load_calibration(cfg: dict) -> dict:
    d = read_json(rel(cfg["paths"]["calibration"]))
    if d is None:
        raise FileNotFoundError(f"calibration file not found: {cfg['paths']['calibration']}")
    return d


def load_profiles(cfg: dict) -> dict:
    d = read_json(rel(cfg["paths"]["accuracy_profiles"]))
    if d is None:
        raise FileNotFoundError(f"accuracy profile file not found: {cfg['paths']['accuracy_profiles']}")
    return d


def node_device_keys(cfg: dict, calib: dict) -> list[str]:
    """Edge node list (one entry per node, value = device-type key in calibration.json)."""
    nodes = cfg["edge"]["nodes"]
    devs = calib["devices"]
    if nodes == "auto":
        keys = sorted(devs.keys())
    else:
        keys = list(nodes)
        missing = [k for k in keys if k not in devs]
        if missing:
            raise KeyError(f"edge.nodes refers to uncalibrated device types: {missing}")
    rep = int(cfg["edge"].get("replicas_per_device", 1))
    return [k for k in keys for _ in range(rep)]


def paths(cfg: dict, mode: str | None = None) -> dict[str, str]:
    runs = rel(cfg["paths"]["runs"])
    out = {"runs": runs, "artifacts": rel(cfg["paths"]["artifacts"])}
    if mode:
        out["mode_dir"] = os.path.join(runs, mode)
        out["results"] = os.path.join(runs, mode, "results")
        out["checkpoints"] = os.path.join(runs, mode, "checkpoints")
        out["failed"] = os.path.join(runs, mode, "failed")
    return out


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
