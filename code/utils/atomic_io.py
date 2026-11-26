"""Atomic file writes: tempfile -> flush -> os.fsync -> os.replace.

Used by both checkpoint layers (job ledger JSON and in-process .pt checkpoints) so that a
power cut can never leave a half-written result or checkpoint behind: either the old file or
the complete new file exists.
"""
from __future__ import annotations

import glob
import io
import json
import math
import os
import pickle
import tempfile
import time
from typing import Any


def _fsync_dir(d: str) -> None:
    if os.name != "posix":
        return
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str, data: bytes, retries: int = 6) -> None:
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix="_" + os.path.basename(path))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for i in range(retries):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows: target may be briefly locked by an antivirus scanner / indexer / reader.
                if i == retries - 1:
                    raise
                time.sleep(0.25 * (i + 1))
        _fsync_dir(d)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _json_default(o: Any):
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _sanitize(o: Any):
    """Replace NaN/inf by None so that the JSON stays standard-compliant."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    return o


def atomic_write_json(path: str, obj: Any) -> None:
    txt = json.dumps(_sanitize(obj), indent=2, default=_json_default)
    atomic_write_bytes(path, txt.encode("utf-8"))


def read_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_pickle(path: str, obj: Any) -> None:
    atomic_write_bytes(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def atomic_torch_save(path: str, obj: Any) -> None:
    import torch

    buf = io.BytesIO()
    torch.save(obj, buf)
    atomic_write_bytes(path, buf.getvalue())


def torch_load(path: str) -> Any:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def cleanup_tmp_files(root: str) -> int:
    """Remove orphaned '.tmp_*' files left behind by a crash during a write."""
    n = 0
    for p in glob.glob(os.path.join(root, "**", ".tmp_*"), recursive=True):
        try:
            os.remove(p)
            n += 1
        except OSError:
            pass
    return n
