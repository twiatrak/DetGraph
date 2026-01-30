from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp

from .spectral import topk_eigs


def embedding_drift_scores(
    a0: sp.spmatrix,
    a1: sp.spmatrix,
    k: int = 10,
    which_matrix: Literal["adjacency", "normlap"] = "adjacency",
) -> np.ndarray:
    """Per-node score: row-wise drift between spectral embeddings.

    Align embeddings via orthogonal Procrustes on the k-dim subspace.
    """
    _, u0 = topk_eigs(a0, k=k, which_matrix=which_matrix)
    _, u1 = topk_eigs(a1, k=k, which_matrix=which_matrix)

    # Procrustes: R = argmin ||U0 - U1 R||_F, with R orthogonal
    m = u1.T @ u0
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    r = u @ vt
    u1a = u1 @ r

    return np.linalg.norm(u0 - u1a, axis=1)
