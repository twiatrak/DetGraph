from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp

from .typing import Calibration
from .util import rng_from_seed
from .graphs import er_graph, degrees


def paired_edge_swap_null(
    a0: sp.csr_matrix,
    a1: sp.csr_matrix,
    reps: int,
    seed: Optional[int] = None,
) -> list[tuple[sp.csr_matrix, sp.csr_matrix]]:
    """Generate null pairs by independently swapping each edge indicator across graphs.

    This is a paired permutation at the edge level for undirected graphs.
    """
    if a0.shape != a1.shape:
        raise ValueError("a0 and a1 must have same shape")
    n = a0.shape[0]

    a0 = a0.tocsr()
    a1 = a1.tocsr()

    # Work in dense upper-triangle for now (keeps v1 simple). Suitable for n ~ up to a few thousand.
    u0 = sp.triu(a0, k=1).toarray().astype(np.int8)
    u1 = sp.triu(a1, k=1).toarray().astype(np.int8)

    rng = rng_from_seed(seed)

    out: list[tuple[sp.csr_matrix, sp.csr_matrix]] = []
    for _ in range(reps):
        swap = rng.random(u0.shape) < 0.5
        v0 = u0.copy()
        v1 = u1.copy()
        tmp = v0[swap].copy()
        v0[swap] = v1[swap]
        v1[swap] = tmp

        b0 = sp.csr_matrix(v0 + v0.T)
        b1 = sp.csr_matrix(v1 + v1.T)
        b0.setdiag(0)
        b1.setdiag(0)
        b0.eliminate_zeros()
        b1.eliminate_zeros()
        out.append((b0, b1))

    return out


def er_null_pairs(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    reps: int,
    seed: Optional[int] = None,
) -> list[tuple[sp.csr_matrix, sp.csr_matrix]]:
    n = a0.shape[0]
    m0 = float(a0.sum() / 2.0)
    m1 = float(a1.sum() / 2.0)
    p_hat = (m0 + m1) / (n * (n - 1))
    rng = rng_from_seed(seed)
    out = []
    for _ in range(reps):
        s = int(rng.integers(0, 2**31 - 1))
        out.append((er_graph(n, p_hat, seed=s), er_graph(n, p_hat, seed=s + 1)))
    return out


def chung_lu_sample(expected_deg: np.ndarray, seed: Optional[int] = None) -> sp.csr_matrix:
    """Undirected Chung–Lu from expected degrees (simple graph approximation)."""
    rng = rng_from_seed(seed)
    n = len(expected_deg)
    w = expected_deg.astype(float)
    s = float(np.sum(w))
    if s <= 0:
        return sp.csr_matrix((n, n), dtype=np.int8)

    # p_ij = min( w_i w_j / s, 1 )
    p = np.minimum(np.outer(w, w) / s, 1.0)
    r = rng.random((n, n))
    upper = np.triu((r < p).astype(np.int8), k=1)
    a = sp.csr_matrix(upper + upper.T)
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def chung_lu_null_pairs(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    reps: int,
    seed: Optional[int] = None,
) -> list[tuple[sp.csr_matrix, sp.csr_matrix]]:
    d_hat = (degrees(a0) + degrees(a1)) / 2.0
    rng = rng_from_seed(seed)
    out = []
    for _ in range(reps):
        s = int(rng.integers(0, 2**31 - 1))
        out.append((chung_lu_sample(d_hat, seed=s), chung_lu_sample(d_hat, seed=s + 1)))
    return out


def p_value_from_null(null_stats: np.ndarray, observed: float) -> float:
    """Right-tail p-value with +1 smoothing."""
    null_stats = np.asarray(null_stats)
    ge = np.sum(null_stats >= observed)
    return float((ge + 1.0) / (len(null_stats) + 1.0))


def build_null(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    calibration: Calibration,
    reps: int,
    seed: Optional[int] = None,
) -> list[tuple[sp.csr_matrix, sp.csr_matrix]]:
    if calibration == "paired-swap":
        return paired_edge_swap_null(a0.tocsr(), a1.tocsr(), reps=reps, seed=seed)
    if calibration == "er":
        return er_null_pairs(a0, a1, reps=reps, seed=seed)
    if calibration == "chung-lu":
        return chung_lu_null_pairs(a0, a1, reps=reps, seed=seed)
    raise ValueError(f"Unknown calibration={calibration}")
