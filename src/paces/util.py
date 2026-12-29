from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import numpy as np


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sync_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def resolve_safe_output_dir(path: str | Path, *, allow_existing: bool = True) -> Path:
    """Resolve and create a cross-platform output directory, refusing read-only Kaggle input."""
    p = Path(path)
    norm = str(p).replace("\\", "/")
    if norm.startswith("/kaggle/input"):
        raise ValueError(f"Refusing to write to read-only Kaggle input path: {p}")
    if p.exists() and not p.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {p}")
    if p.exists() and not allow_existing:
        raise FileExistsError(f"Output directory already exists: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def hardware() -> dict:
    d: dict = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "kaggle_kernel": bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE")),
        "git_commit": "unavailable",
    }
    try:
        d["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    for package in (
        "torch",
        "transformers",
        "gymnasium",
        "stable_baselines3",
        "sb3_contrib",
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
    ):
        try:
            mod = __import__(package)
            d[package] = getattr(mod, "__version__", "installed/version missing")
            if package == "torch":
                d["cuda_available"] = mod.cuda.is_available()
                d["cuda_build"] = mod.version.cuda
                d["cuda_devices"] = [
                    dict(
                        name=mod.cuda.get_device_name(i),
                        total_memory_bytes=mod.cuda.get_device_properties(i).total_memory,
                    )
                    for i in range(mod.cuda.device_count())
                ]
        except Exception as e:
            d[package] = f"unavailable: {e}"
    try:
        import psutil
        d["system_ram_bytes"] = psutil.virtual_memory().total
    except Exception:
        pass
    return d


def write_json(path: str | Path, obj: object) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
