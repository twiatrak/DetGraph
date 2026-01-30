from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def artifact_path(filename: str, root: str | Path = "artifacts") -> Path:
    ensure_dir(root)
    return Path(root) / filename
