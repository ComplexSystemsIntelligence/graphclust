import numpy as np
import pytest

from graphclust import (
    CurvilinearComponentAnalysis,
    DiffusionMap,
    GeodesicNLPNG,
    IncrementalGridGrowing,
    Isomap,
    Isotop,
    LaplacianEigenmap,
    LocalityPreservingProjection,
    MetricMDS,
    NonMetricMDS,
    OnlineVisualizationNG,
    SammonMapping,
    SelfOrganizingMap,
    TRNMap,
    UMAPEmbedding,
    classical_mds,
    metrics,
    vat,
)
from graphclust.datasets import load_boxlinecircle, load_wine, make_s_curve


@pytest.fixture(scope="module")
def scurve():
    return make_s_curve(500, random_state=0)


def test_classical_mds_equals_pca():
    X = np.random.default_rng(0).normal(size=(60, 4)) @ np.diag([5, 2, 1, 0.1])
    from sklearn.decomposition import PCA

    from graphclust._utils import pairwise_distances

    Y = classical_mds(pairwise_distances(X), 2)
    P = PCA(2).fit_transform(X)
    assert np.allclose(np.abs(Y), np.abs(P), atol=1e-6)


@pytest.mark.parametrize(
    "est",
    [
        SammonMapping(),
        MetricMDS(),
        NonMetricMDS(max_iter=50),
        LocalityPreservingProjection(),
        SelfOrganizingMap((6, 6)),
        IncrementalGridGrowing(max_nodes=20, random_state=0),
        Isomap(k=10),
        LaplacianEigenmap(),
        DiffusionMap(),
        UMAPEmbedding(n_epochs=100, random_state=0),
    ],
    ids=lambda e: type(e).__name__,
)
def test_sample_mappings(est, scurve):
    X, _ = scurve
    Y = est.fit_transform(X)
    assert Y.shape == (len(X), 2)
    assert np.isfinite(Y).all()
    T, C = metrics.trustworthiness_continuity(X, Y, 10)
    assert T > 0.85 and C > 0.85


@pytest.mark.parametrize(
    "est",
    [
        Isotop(n_nodes=60, random_state=0),
        CurvilinearComponentAnalysis(geodesic=True, n_nodes=80, n_epochs=10, random_state=0),
        OnlineVisualizationNG(40, random_state=0),
        GeodesicNLPNG(40, random_state=0),
        TRNMap(60, random_state=0),
        TRNMap(60, mapping="nonmetric", random_state=0),
        TRNMap(50, fine_tune=True, random_state=0),
    ],
    ids=lambda e: f"{type(e).__name__}",
)
def test_node_mappings(est, scurve):
    X, _ = scurve
    est.fit(X)
    assert est.embedding_.shape == (len(est.nodes_), 2)
    assert est.transform(X[:7]).shape == (7, 2)


def test_isomap_unfolds(scurve):
    X, t = scurve
    Y = Isomap(k=10).fit_transform(X)
    r = max(abs(np.corrcoef(Y[:, 0], t)[0, 1]), abs(np.corrcoef(Y[:, 1], t)[0, 1]))
    assert r > 0.95


def test_trnmap_unfolds(scurve):
    X, t = scurve
    m = TRNMap(80, random_state=0).fit(X)
    Y = m.transform(X)
    r = max(abs(np.corrcoef(Y[:, 0], t)[0, 1]), abs(np.corrcoef(Y[:, 1], t)[0, 1]))
    assert r > 0.9


def test_metrics_identity_and_bounds():
    X = load_wine()[0][:80]
    X = (X - X.mean(0)) / X.std(0)
    T, C = metrics.trustworthiness_continuity(X, X, [1, 5, 10])
    assert np.allclose(T, 1) and np.allclose(C, 1)
    assert metrics.sammon_stress(X, X) == pytest.approx(0)
    assert metrics.residual_variance(X, X) == pytest.approx(0)
    assert metrics.auc_rnx(X, X) == pytest.approx(1)
    Y = np.random.default_rng(0).normal(size=(80, 2))
    assert metrics.auc_rnx(X, Y) < 0.2
    q = metrics.mapping_quality(X, X[:, :2])
    assert "auc_rnx" in q


def test_trustworthiness_matches_sklearn():
    from sklearn.manifold import trustworthiness

    X = load_wine()[0][:100]
    Y = classical_mds(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)), 2)
    T, _ = metrics.trustworthiness_continuity(X, Y, 7)
    assert T == pytest.approx(trustworthiness(X, Y, n_neighbors=7), abs=1e-9)


def test_topographic_measures():
    som = SelfOrganizingMap((5, 5)).fit(make_s_curve(300, random_state=1)[0])
    te = metrics.topographic_error(make_s_curve(300, random_state=1)[0], som.nodes_, som.adjacency_)
    assert 0 <= te <= 1
    assert np.isfinite(metrics.topographic_product(som.nodes_, som.grid_positions_))


def test_vat_ivat():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 0.1, (15, 2)), rng.normal(3, 0.1, (15, 2))]
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    I, p = vat.vat(D)
    assert sorted(p) == list(range(30))
    J, _ = vat.ivat(D)
    assert np.allclose(J, J.T)
    # two clean blocks: the first 15 in VAT order belong to one cluster
    assert len(set((p[:15] >= 15).tolist())) == 1


def test_boxlinecircle_shipped():
    X = load_boxlinecircle()
    assert X.shape == (7100, 3)
