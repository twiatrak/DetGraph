from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional

import numpy as np
import scipy.sparse as sp

Adjacency = sp.spmatrix

Calibration = Literal["paired-swap", "er", "chung-lu"]


@dataclass(frozen=True)
class GraphStat:
    name: str
    compute: Callable[[Adjacency, Adjacency], float]
    higher_more_different: bool = True


@dataclass(frozen=True)
class SyntheticResult:
    auc: float
    null_stats: np.ndarray
    alt_stats: np.ndarray
    meta: dict
