import numpy as np
import scipy.sparse as sp

from detgraph.graphs import er_graph, planted_subgraph, normalized_laplacian


def test_er_graph_is_symmetric_hollow():
    a = er_graph(50, 0.2, seed=0)
    assert a.shape == (50, 50)
    assert (a.diagonal() == 0).all()
    diff = (a - a.T).tocoo()
    assert diff.nnz == 0


def test_planted_subgraph_mask_size():
    a, mask = planted_subgraph(n=100, p=0.05, s=20, p_plant=0.5, seed=1)
    assert a.shape == (100, 100)
    assert mask.sum() == 20


def test_normalized_laplacian_basic_properties():
    a = er_graph(40, 0.1, seed=2)
    l = normalized_laplacian(a)
    assert l.shape == (40, 40)
    # Symmetry
    diff = (l - l.T).tocoo()
    assert diff.nnz == 0
