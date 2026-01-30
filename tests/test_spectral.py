import numpy as np

from detgraph.graphs import er_graph
from detgraph.spectral import eigval_distance, projector_distance, heat_lss_distance
from detgraph.localization import embedding_drift_scores


def test_projector_distance_nonnegative_and_zero_on_identical():
    a = er_graph(80, 0.08, seed=0)
    d0 = projector_distance(a, a, k=5)
    assert abs(d0) < 1e-8
    b = er_graph(80, 0.08, seed=1)
    d1 = projector_distance(a, b, k=5)
    assert d1 >= 0


def test_eigval_distance_zero_on_identical():
    a = er_graph(60, 0.12, seed=0)
    assert abs(eigval_distance(a, a, k=4)) < 1e-8


def test_heat_lss_distance_runs():
    a0 = er_graph(60, 0.10, seed=0)
    a1 = er_graph(60, 0.10, seed=1)
    d = heat_lss_distance(a0, a1, t=0.5, hutch=10, seed=0)
    assert d >= 0


def test_embedding_drift_scores_zero_on_identical():
    a = er_graph(80, 0.08, seed=0)
    s = embedding_drift_scores(a, a, k=5)
    assert s.shape == (80,)
    assert float(np.max(np.abs(s))) < 1e-8
