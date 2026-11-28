import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from graphclust import graphs
from graphclust.datasets import make_s_curve, make_variety
from graphclust.vq import (
    LBG,
    DynamicTopologyRepresentingNetwork,
    GrowingNeuralGas,
    GrowWhenRequired,
    NeuralGas,
    TopologyRepresentingNetwork,
    WeightedIncrementalNetwork,
)


@pytest.fixture(scope="module")
def variety():
    return make_variety()


def test_neighborhood_chain(variety):
    X, _ = variety
    out = graphs.neighborhood_chain(X)
    assert all(out["nested"].values())
    e = out["edges"]
    assert e["MST"] == len(X) - 1
    assert e["NNG"] <= e["MST"] <= e["RNG"] <= e["GG"] <= e["DT"]


def test_knn_graph_symmetric_and_mutual(variety):
    X, _ = variety
    A = graphs.knn_graph(X, 5)
    M = graphs.mutual_knn_graph(X, 5)
    assert (A != A.T).nnz == 0
    assert (M != M.T).nnz == 0
    assert M.nnz <= A.nnz
    assert A.diagonal().sum() == 0


def test_geodesic_connect():
    X = np.r_[np.random.default_rng(0).normal(0, 0.1, (20, 2)), np.random.default_rng(1).normal(5, 0.1, (20, 2))]
    G = graphs.knn_graph(X, 3)
    assert connected_components(G)[0] >= 2
    D = graphs.geodesic_distances(G, points=X, connect=True)
    assert np.isfinite(D).all()
    assert np.allclose(D, D.T)


def test_competitive_hebbian(variety):
    X, _ = variety
    W = X[::5]
    A = graphs.competitive_hebbian_graph(X, W)
    assert A.shape == (len(W), len(W))
    assert A.nnz > 0


def test_shared_neighbors(variety):
    X, _ = variety
    M, idx = graphs.shared_neighbor_counts(X, 5)
    assert np.all(np.diag(M) == 6)
    assert (M == M.T).all()


@pytest.mark.parametrize(
    "est",
    [
        NeuralGas(20, random_state=0),
        TopologyRepresentingNetwork(20, random_state=0),
        GrowingNeuralGas(max_nodes=20, random_state=0),
        GrowWhenRequired(random_state=0),
        DynamicTopologyRepresentingNetwork(random_state=0),
        WeightedIncrementalNetwork(20, max_age=5, random_state=0),
        LBG(8, random_state=0),
    ],
    ids=lambda e: type(e).__name__,
)
def test_topology_learners(est, variety):
    X, _ = variety
    est.fit(X)
    assert est.nodes_.shape[1] == 2
    assert est.adjacency_.shape == (est.n_nodes_, est.n_nodes_)
    assert (est.adjacency_ != est.adjacency_.T).nnz == 0
    assert est.labels_.shape == (len(X),)
    assert est.quantization_error(X) < 0.05
    assert est.transform(X[:3]).shape == (3, est.n_nodes_)


def test_trn_reproducible_and_topology():
    X, _ = make_s_curve(600, random_state=0)
    a = TopologyRepresentingNetwork(60, random_state=1).fit(X)
    b = TopologyRepresentingNetwork(60, random_state=1).fit(X)
    assert np.allclose(a.nodes_, b.nodes_)
    # the TRN of a connected manifold has few components
    assert connected_components(a.adjacency_)[0] <= 3
    D = a.graph_distances()
    assert np.isfinite(D).all()


def test_ng_beats_random_init():
    X, _ = make_s_curve(800, random_state=0)
    ng = NeuralGas(40, random_state=0).fit(X)
    rnd = X[np.random.default_rng(0).choice(len(X), 40, replace=False)]
    q_rnd = ((X[:, None] - rnd[None]) ** 2).sum(-1).min(1).mean()
    assert ng.quantization_error(X) < q_rnd
