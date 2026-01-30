import numpy as np

from detgraph.graphs import er_graph
from detgraph.calibration import paired_edge_swap_null


def test_paired_edge_swap_null_shapes():
    a0 = er_graph(40, 0.15, seed=0)
    a1 = er_graph(40, 0.15, seed=1)
    pairs = paired_edge_swap_null(a0, a1, reps=5, seed=0)
    assert len(pairs) == 5
    for b0, b1 in pairs:
        assert b0.shape == a0.shape
        assert b1.shape == a1.shape
        assert (b0.diagonal() == 0).all()
        assert (b1.diagonal() == 0).all()
