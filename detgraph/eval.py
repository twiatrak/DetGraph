from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from .typing import SyntheticResult


def auc_from_scores(null_scores: np.ndarray, alt_scores: np.ndarray) -> float:
    y = np.concatenate([np.zeros_like(null_scores), np.ones_like(alt_scores)])
    s = np.concatenate([null_scores, alt_scores])
    return float(roc_auc_score(y, s))


def summarize_result(null_scores: np.ndarray, alt_scores: np.ndarray, meta: dict) -> SyntheticResult:
    auc = auc_from_scores(null_scores, alt_scores)
    return SyntheticResult(auc=auc, null_stats=null_scores, alt_stats=alt_scores, meta=meta)
