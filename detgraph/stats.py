from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp
import networkx as nx

from .typing import GraphStat
from .graphs import degrees
from .spectral import eigval_distance, projector_distance, heat_lss_distance


def density_diff(a0: sp.spmatrix, a1: sp.spmatrix) -> float:
    m0 = float(a0.sum() / 2.0)
    m1 = float(a1.sum() / 2.0)
    return abs(m0 - m1)


def degree_ks(a0: sp.spmatrix, a1: sp.spmatrix) -> float:
    d0 = np.sort(degrees(a0))
    d1 = np.sort(degrees(a1))
    # Simple empirical CDF sup distance
    x = np.sort(np.unique(np.concatenate([d0, d1])))
    c0 = np.searchsorted(d0, x, side="right") / len(d0)
    c1 = np.searchsorted(d1, x, side="right") / len(d1)
    return float(np.max(np.abs(c0 - c1)))


def triangle_diff(a0: sp.spmatrix, a1: sp.spmatrix) -> float:
    g0 = nx.from_scipy_sparse_array(a0)
    g1 = nx.from_scipy_sparse_array(a1)
    t0 = sum(nx.triangles(g0).values()) / 3.0
    t1 = sum(nx.triangles(g1).values()) / 3.0
    return float(abs(t0 - t1))


def compute_statistic(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    name: str,
    *,
    k: int = 10,
    which_matrix: Literal["adjacency", "normlap"] = "adjacency",
    t: float = 1.0,
    hutch: int = 30,
) -> float:
    if name == "density":
        return density_diff(a0, a1)
    if name == "degree-ks":
        return degree_ks(a0, a1)
    if name == "triangles":
        return triangle_diff(a0, a1)
    if name == "eigvals":
        return eigval_distance(a0, a1, k=k, which_matrix=which_matrix)
    if name == "projector":
        return projector_distance(a0, a1, k=k, which_matrix=which_matrix)
    if name == "heat":
        return heat_lss_distance(a0, a1, t=t, hutch=hutch)

    raise ValueError(
        f"Unknown statistic '{name}'. "
        "Choose from: density, degree-ks, triangles, eigvals, projector, heat"
    )


ALL_STATS = [
    "density",
    "degree-ks",
    "triangles",
    "eigvals",
    "projector",
    "heat",
]
