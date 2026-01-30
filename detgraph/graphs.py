from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import scipy.sparse as sp

from .util import rng_from_seed


def _symmetrize_upper(upper: sp.spmatrix, n: int) -> sp.csr_matrix:
    upper = upper.tocsr()
    a = upper + upper.T
    a.setdiag(0)
    a.eliminate_zeros()
    return a.tocsr()


def er_graph(n: int, p: float, seed: Optional[int] = None) -> sp.csr_matrix:
    """Undirected simple ER graph adjacency (0/1) as CSR."""
    if not (0 <= p <= 1):
        raise ValueError("p must be in [0,1]")
    rng = rng_from_seed(seed)
    iu, ju = np.triu_indices(n, k=1)
    m = iu.size
    keep = rng.random(m) < p
    rows = iu[keep]
    cols = ju[keep]
    data = np.ones(rows.shape[0], dtype=np.int8)
    upper = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    a = (upper + upper.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def planted_subgraph(
    n: int,
    p: float,
    s: int,
    p_plant: float,
    seed: Optional[int] = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Start with ER(n,p), then re-sample edges within planted set with prob p_plant.

    Returns (A, mask) where mask indicates planted nodes.
    """
    if s <= 0 or s > n:
        raise ValueError("s must be in 1..n")
    if not (0 <= p_plant <= 1):
        raise ValueError("p_plant must be in [0,1]")

    rng = rng_from_seed(seed)
    base = er_graph(n, p, seed=seed)

    planted_nodes = rng.choice(n, size=s, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[planted_nodes] = True

    # Re-sample within planted block
    block_r = rng.random((s, s))
    block_upper = np.triu((block_r < p_plant).astype(np.int8), k=1)
    block = sp.csr_matrix(block_upper + block_upper.T)

    base = base.tolil()
    idx = planted_nodes
    base[np.ix_(idx, idx)] = block
    base = base.tocsr()
    base.setdiag(0)
    base.eliminate_zeros()

    return base, mask


def planted_subgraph_on(
    a0: sp.spmatrix,
    s: int,
    p_plant: float,
    seed: Optional[int] = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Modify an existing graph by resampling edges within a planted node set.

    This creates a *coupled* pair (A0, A1) that are identical outside the planted
    set, which is a better proxy for node-aligned change detection/localization.

    Returns (A1, mask) where mask indicates planted nodes.
    """
    a0 = a0.tocsr()
    n = a0.shape[0]
    if a0.shape[0] != a0.shape[1]:
        raise ValueError("a0 must be square")
    if s <= 0 or s > n:
        raise ValueError("s must be in 1..n")
    if not (0 <= p_plant <= 1):
        raise ValueError("p_plant must be in [0,1]")

    rng = rng_from_seed(seed)
    planted_nodes = rng.choice(n, size=s, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[planted_nodes] = True

    # Resample within planted block
    block_r = rng.random((s, s))
    block_upper = np.triu((block_r < p_plant).astype(np.int8), k=1)
    block = sp.csr_matrix(block_upper + block_upper.T)

    a1 = a0.tolil(copy=True)
    idx = planted_nodes
    a1[np.ix_(idx, idx)] = block
    a1 = a1.tocsr()
    a1.setdiag(0)
    a1.eliminate_zeros()
    return a1, mask


def sbm_graph(
    n: int,
    sizes: Iterable[int],
    p_in: float,
    p_out: float,
    seed: Optional[int] = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Two+ block SBM with constant within/between probabilities."""
    sizes = list(sizes)
    if sum(sizes) != n:
        raise ValueError("sizes must sum to n")
    if not (0 <= p_in <= 1 and 0 <= p_out <= 1):
        raise ValueError("probabilities must be in [0,1]")

    rng = rng_from_seed(seed)
    labels = np.empty(n, dtype=int)
    start = 0
    for b, sz in enumerate(sizes):
        labels[start : start + sz] = b
        start += sz

    # Sample only upper triangle for speed.
    iu, ju = np.triu_indices(n, k=1)
    same = labels[iu] == labels[ju]
    p = np.where(same, p_in, p_out)
    keep = rng.random(iu.size) < p
    rows = iu[keep]
    cols = ju[keep]
    data = np.ones(rows.shape[0], dtype=np.int8)
    upper = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    a = (upper + upper.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a, labels


def sbm_graph_from_labels(
    labels: np.ndarray,
    p_in: float,
    p_out: float,
    seed: Optional[int] = None,
) -> sp.csr_matrix:
    """Generate an SBM adjacency given fixed node labels.

    Currently supports 2+ labels, using p_in for same-label edges and p_out otherwise.
    """
    labels = np.asarray(labels, dtype=int)
    n = labels.shape[0]
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array")
    if not (0 <= p_in <= 1 and 0 <= p_out <= 1):
        raise ValueError("probabilities must be in [0,1]")

    rng = rng_from_seed(seed)
    iu, ju = np.triu_indices(n, k=1)
    same = labels[iu] == labels[ju]
    p = np.where(same, p_in, p_out)
    keep = rng.random(iu.size) < p
    rows = iu[keep]
    cols = ju[keep]
    data = np.ones(rows.shape[0], dtype=np.int8)
    upper = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    a = (upper + upper.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def flip_binary_labels(
    labels: np.ndarray,
    s: int,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip the community membership of s randomly chosen nodes (binary labels 0/1).

    Returns (new_labels, flipped_mask).
    """
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1:
        raise ValueError("labels must be 1D")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("flip_binary_labels requires labels in {0,1}")
    n = labels.shape[0]
    if s <= 0 or s > n:
        raise ValueError("s must be in 1..n")

    rng = rng_from_seed(seed)
    idx = rng.choice(n, size=s, replace=False)
    new_labels = labels.copy()
    new_labels[idx] = 1 - new_labels[idx]

    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return new_labels, mask


def degrees(a: sp.spmatrix) -> np.ndarray:
    return np.asarray(a.sum(axis=1)).reshape(-1)


def normalized_laplacian(a: sp.spmatrix) -> sp.csr_matrix:
    """L = I - D^{-1/2} A D^{-1/2}."""
    a = a.tocsr()
    n = a.shape[0]
    d = degrees(a)
    with np.errstate(divide="ignore"):
        inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    d_inv = sp.diags(inv_sqrt, offsets=0, shape=(n, n), format="csr")
    eye = sp.identity(n, format="csr")
    return eye - (d_inv @ a @ d_inv)
