import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from graphclust import (
    DensityPeaks,
    FuzzyNeighborhoodClustering,
    GathGeva,
    GraphCommunityClustering,
    HDBSCANStar,
    HybridMSTGG,
    JarvisPatrick,
    MSTClustering,
    SharedNearestNeighborClustering,
    SpectralGraphClustering,
    fuzzy_neighborhood_similarity,
)
from graphclust.datasets import make_chainlink, make_curves, make_variety
from graphclust.validity import clustering_rate, dbcv, dunn_mst_index, eigengap, fukuyama_sugeno, fuzzy_hypervolume


def test_mst_single_linkage_equivalence():
    from scipy.cluster.hierarchy import fcluster, linkage

    X, _ = make_blobs(120, centers=3, random_state=0)
    a = MSTClustering(n_clusters=3, criterion=None).fit(X).labels_
    b = fcluster(linkage(X, "single"), 3, "maxclust")
    assert adjusted_rand_score(a, b) == 1.0


def test_mst_zahn_separates():
    X, y = make_blobs(150, centers=[[0, 0], [10, 0], [0, 10]], cluster_std=0.5, random_state=0)
    lab = MSTClustering(lambda_=3, criterion="global").fit(X).labels_
    assert adjusted_rand_score(y, lab) == 1.0


def test_hybrid_mst_gg_chainlink():
    X, y = make_chainlink()
    m = HybridMSTGG(4, lambda_=2.5).fit(X)
    assert m.n_clusters_ == 4
    assert {h["criterion"] for h in m.split_history_} & {"volume"}
    assert clustering_rate(y, m.labels_) > 0.95
    assert m.membership_.shape == (len(X), 4)
    assert np.allclose(m.membership_.sum(1), 1)


def test_gath_geva_from_partition():
    X, y = make_blobs(200, centers=[[0, 0], [6, 0], [0, 6]], random_state=2)
    from graphclust.fuzzy import labels_to_membership

    gg = GathGeva(3, init=labels_to_membership(y)).fit(X)
    assert adjusted_rand_score(y, gg.labels_) > 0.95
    assert np.allclose(gg.predict_proba(X[:5]).sum(1), 1)


@pytest.mark.parametrize("mcs,ms", [(5, None), (10, 5)])
def test_hdbscan_matches_sklearn(mcs, ms):
    from sklearn.cluster import HDBSCAN

    X, _ = make_blobs(300, centers=4, cluster_std=[0.5, 1, 1.5, 0.7], random_state=1)
    a = HDBSCANStar(mcs, min_samples=ms).fit(X).labels_
    b = HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True).fit(X).labels_
    assert adjusted_rand_score(a, b) > 0.97


def test_fuzzy_similarity_properties():
    X, _ = make_variety()
    S = fuzzy_neighborhood_similarity(X, k=6, r_max=3, alpha=0.2)
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1)
    off = S[~np.eye(len(S), dtype=bool)]
    assert off.min() >= 0 and off.max() <= 1 - 0.8**3 + 1e-9
    # first order, alpha = 1: Jaccard index of the (k+1)-element neighbor sets
    S1 = fuzzy_neighborhood_similarity(X, k=5, r_max=1, alpha=1.0)
    from graphclust.graphs import shared_neighbor_counts

    M, _ = shared_neighbor_counts(X, 5)
    J = M / (12 - M)
    np.fill_diagonal(J, 1)
    assert np.allclose(S1, J)


def test_fuzzy_neighborhood_clustering_variety():
    X, y = make_variety()
    m = FuzzyNeighborhoodClustering(k=6, r_max=3, alpha=0.2, distance_threshold=0.75).fit(X)
    assert clustering_rate(y, m.labels_) >= 0.97


def test_jarvis_patrick_runs():
    X, y = make_variety()
    m = JarvisPatrick(10, 5).fit(X)
    assert m.labels_.shape == (len(X),)


def test_snn_and_density_peaks():
    X, y = make_moons(300, noise=0.05, random_state=0)
    snn = SharedNearestNeighborClustering(k=15, eps=5, min_pts=8).fit(X)
    assert snn.n_clusters_ >= 2
    dp = DensityPeaks(2, density="knn").fit(X)
    assert dp.labels_.max() == 1
    assert (dp.nearest_denser_ == -1).sum() == 1


def test_spectral_and_community():
    X, y = make_moons(300, noise=0.05, random_state=0)
    sp = SpectralGraphClustering(2, random_state=0).fit(X)
    assert adjusted_rand_score(y, sp.labels_) > 0.9
    k, vals = eigengap(sp.affinity_matrix_, 6)
    assert k >= 2
    gc = GraphCommunityClustering(k=15, random_state=0).fit(X)
    assert gc.modularity_ > 0.5


def test_validity_indices():
    X, y = make_moons(300, noise=0.06, random_state=0)
    wrong = (X[:, 0] > 0.5).astype(int)
    assert dbcv(X, y) > dbcv(X, wrong)
    assert dunn_mst_index(X, y) > dunn_mst_index(X, wrong)
    from graphclust.fuzzy import labels_to_membership

    U = labels_to_membership(y)
    assert np.isfinite(fukuyama_sugeno(X, U))
    assert fuzzy_hypervolume(X, U) > 0


def test_curves_hybrid_volume_splits():
    X, y = make_curves()
    m = HybridMSTGG(10, lambda_=2.5, gath_geva=False).fit(X)
    # every tree cluster must be pure (subset of one curve)
    for c in np.unique(m.tree_labels_):
        assert len(np.unique(y[m.tree_labels_ == c])) == 1
