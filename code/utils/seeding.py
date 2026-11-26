"""Seeding and full RNG-state capture/restore (random, numpy, torch, cuda)."""
from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np


def derive_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed from arbitrary parts (stable across processes, unlike hash())."""
    h = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def capture_rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch

        st["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            st["cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return st


def restore_rng_state(st: dict) -> None:
    if not st:
        return
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    try:
        import torch

        if "torch" in st:
            torch.set_rng_state(st["torch"])
        if "cuda" in st and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(st["cuda"])
            except RuntimeError:
                pass  # different number of visible devices after restart
    except ImportError:
        pass
