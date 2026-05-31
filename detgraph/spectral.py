from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .graphs import normalized_laplacian
from .util import rng_from_seed


WhichMatrix = Literal["adjacency", "normlap"]


def topk_eigs(
    a: sp.spmatrix,
    k: int,
    which_matrix: WhichMatrix = "adjacency",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (evals, evecs) for top-k (by magnitude/appropriate side).

    For adjacency: largest algebraic eigenvalues (LA).
    For normlap: smallest magnitude eigenvalues (SM).
    """
    n = a.shape[0]
    if k <= 0 or k >= n:
        raise ValueError("k must satisfy 1 <= k < n")

    # For small graphs, dense symmetric eigendecomposition is often faster and
    # more stable than iterative sparse eigensolvers.
    dense_cutoff = 400
    use_dense = n <= dense_cutoff

    if which_matrix == "adjacency":
        if use_dense:
            m = a.toarray().astype(float)
            evals_all, evecs_all = np.linalg.eigh(m)
            idx = np.argsort(evals_all)[::-1][:k]
            evals = evals_all[idx]
            evecs = evecs_all[:, idx]
            order = np.argsort(evals)[::-1]
            return evals[order], evecs[:, order]
        else:
            m = a.tocsr().astype(float)
            evals, evecs = spla.eigsh(m, k=k, which="LA")
            order = np.argsort(evals)[::-1]
            return evals[order], evecs[:, order]

    if which_matrix == "normlap":
        l = normalized_laplacian(a).astype(float)
        if use_dense:
            m = l.toarray().astype(float)
            evals_all, evecs_all = np.linalg.eigh(m)
            idx = np.argsort(evals_all)[:k]
            evals = evals_all[idx]
            evecs = evecs_all[:, idx]
            order = np.argsort(evals)
            return evals[order], evecs[:, order]
        else:
            # For sparse normlap, smallest eigenvalues can be tricky; keep k small.
            evals, evecs = spla.eigsh(l, k=k, which="SM")
            order = np.argsort(evals)
            return evals[order], evecs[:, order]

    raise ValueError(f"Unknown which_matrix={which_matrix}")


def projector_distance(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    k: int,
    which_matrix: WhichMatrix = "adjacency",
) -> float:
    """Frobenius distance between rank-k spectral projectors.

    Uses identity: ||P0-P1||_F^2 = 2k - 2||U0^T U1||_F^2.
    """
    # Fast path: if the caller passes the same matrix object twice, the distance
    # is mathematically zero. This also avoids tiny numerical noise that can show
    # up from iterative eigensolvers.
    if a0 is a1:
        return 0.0

    _, u0 = topk_eigs(a0, k=k, which_matrix=which_matrix)
    _, u1 = topk_eigs(a1, k=k, which_matrix=which_matrix)
    m = u0.T @ u1
    fro2 = np.sum(m * m)
    val2 = 2.0 * k - 2.0 * fro2
    # Clamp tiny negative/positive jitter from floating point arithmetic.
    if val2 <= 1e-12:
        return 0.0
    return float(np.sqrt(val2))


def eigval_distance(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    k: int,
    which_matrix: WhichMatrix = "adjacency",
    norm: Literal["l1", "l2", "linf"] = "l2",
) -> float:
    e0, _ = topk_eigs(a0, k=k, which_matrix=which_matrix)
    e1, _ = topk_eigs(a1, k=k, which_matrix=which_matrix)
    d = np.abs(e0 - e1)
    if norm == "l1":
        return float(np.sum(d))
    if norm == "l2":
        return float(np.linalg.norm(d))
    if norm == "linf":
        return float(np.max(d))
    raise ValueError("unknown norm")


def heat_trace(
    a: sp.spmatrix,
    t: float,
    hutch: int = 30,
    seed: Optional[int] = None,
) -> float:
    """Estimate tr(exp(-t L)) for normalized Laplacian via Hutchinson.

    Uses expm_multiply on sparse matrix.
    """
    if t <= 0:
        raise ValueError("t must be > 0")
    l = normalized_laplacian(a).astype(float)
    n = l.shape[0]

    rng = rng_from_seed(seed)
    # Rademacher vectors
    z = rng.choice([-1.0, 1.0], size=(n, hutch))
    y = spla.expm_multiply((-t) * l, z)
    est = float(np.mean(np.sum(z * y, axis=0)))
    return est


def heat_lss_distance(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    t: float,
    hutch: int = 30,
    seed: Optional[int] = None,
) -> float:
    tr0 = heat_trace(a0, t=t, hutch=hutch, seed=seed)
    tr1 = heat_trace(a1, t=t, hutch=hutch, seed=None if seed is None else seed + 1)
    return float(abs(tr0 - tr1))
