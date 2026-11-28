# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Dimensionality reduction and visualization of high-dimensional data.

Distance-based mappings
    :func:`classical_mds`, :class:`MetricMDS`, :class:`NonMetricMDS`,
    :class:`SammonMapping`.
Neighborhood-based mappings
    :class:`LocalityPreservingProjection`, :class:`SelfOrganizingMap`,
    :class:`IncrementalGridGrowing`.
Topology-based (graph distance) mappings
    :class:`Isomap`, :class:`Isotop`, :class:`CurvilinearComponentAnalysis`
    (CCA, and CDA with ``geodesic=True``), :class:`OnlineVisualizationNG`
    (OVI-NG), :class:`GeodesicNLPNG` (GNLP-NG) and :class:`TRNMap`.
Neighbor-graph embeddings (post-2013 state of the art)
    :class:`LaplacianEigenmap`, :class:`DiffusionMap`,
    :class:`UMAPEmbedding` (a NumPy implementation of the UMAP algorithm) and
    :func:`tsne` (a thin wrapper of scikit-learn's Barnes--Hut t-SNE).

Every class has ``fit(X)`` and ``fit_transform(X)`` and stores the map in
``embedding_``. The methods that first quantize the data (OVI-NG, GNLP-NG,
TRNMap, Isotop with ``n_nodes``) map the *nodes*: their ``embedding_`` has one
row per node and ``transform(X)`` places samples at the position of their
nearest node.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.manifold import smacof
from sklearn.utils.validation import check_is_fitted

from ._utils import EPS, as_data, check_random_state, decay, pairwise_distances, sq_distances
from .graphs import connect_components, geodesic_distances, knn_graph, knn_indices
from .vq import NeuralGas, TopologyRepresentingNetwork

__all__ = [
    "CurvilinearComponentAnalysis",
    "DiffusionMap",
    "GeodesicNLPNG",
    "IncrementalGridGrowing",
    "Isomap",
    "Isotop",
    "LaplacianEigenmap",
    "LocalityPreservingProjection",
    "MetricMDS",
    "NonMetricMDS",
    "OnlineVisualizationNG",
    "SammonMapping",
    "SelfOrganizingMap",
    "TRNMap",
    "UMAPEmbedding",
    "classical_mds",
    "tsne",
]


# =========================================================================== MDS family
def classical_mds(D, n_components: int = 2) -> np.ndarray:
    r"""Classical (Torgerson) MDS of a distance matrix.

    Double-centers the squared distances, :math:`\mathbf{B}=-\tfrac12\mathbf{J}\mathbf{D}^{(2)}\mathbf{J}`,
    and returns the coordinates :math:`\mathbf{E}_q\boldsymbol{\Lambda}_q^{1/2}` of the
    :math:`q` largest eigenpairs. For Euclidean distances this equals PCA.
    """
    D = np.asarray(D, dtype=float)
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D**2) @ J
    vals, vecs = eigh(B, subset_by_index=[n - n_components, n - 1])
    vals, vecs = vals[::-1], vecs[:, ::-1]
    Y = vecs * np.sqrt(np.maximum(vals, 0.0))
    # deterministic sign
    s = np.sign(Y[np.argmax(np.abs(Y), axis=0), np.arange(n_components)])
    return Y * np.where(s == 0, 1, s)


class _Mapper(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_


def _input_distances(X, dissimilarity):
    if dissimilarity == "precomputed":
        D = np.asarray(X, dtype=float)
        if D.shape[0] != D.shape[1]:
            raise ValueError("precomputed dissimilarities must be square")
        return D
    return pairwise_distances(as_data(X, min_samples=2))


class MetricMDS(_Mapper):
    r"""Metric multidimensional scaling.

    ``method="classical"`` solves the eigenproblem of :func:`classical_mds`;
    ``method="smacof"`` minimizes the raw stress
    :math:`\sum_{i<j}(d^*_{ij}-d_{ij})^2` by majorization (de Leeuw), started
    from the classical solution. ``dissimilarity="precomputed"`` accepts any
    distance matrix, e.g. geodesic distances.
    """

    def __init__(self, n_components=2, *, method="smacof", dissimilarity="euclidean", max_iter=300, random_state=None):
        self.n_components = n_components
        self.method = method
        self.dissimilarity = dissimilarity
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        D = _input_distances(X, self.dissimilarity)
        Y = classical_mds(D, self.n_components)
        if self.method == "smacof":
            Y, stress = smacof(
                D,
                metric=True,
                n_components=self.n_components,
                init=Y,
                n_init=1,
                max_iter=self.max_iter,
                random_state=self.random_state,
                normalized_stress=False,
            )
            self.stress_ = float(stress)
        elif self.method != "classical":
            raise ValueError("method must be 'classical' or 'smacof'")
        self.embedding_ = Y
        return self


class NonMetricMDS(_Mapper):
    r"""Non-metric (ordinal) MDS (Kruskal 1964): preserves the rank order of the dissimilarities.

    The map distances are fitted to monotone transformations (disparities) of
    the dissimilarities by isotonic regression inside SMACOF; started from
    classical MDS. Kruskal's stress-1 is reported in ``stress_``. The solution
    is rescaled to fit the dissimilarities in least squares, so that distance
    measures remain comparable with metric maps.
    """

    def __init__(self, n_components=2, *, dissimilarity="euclidean", max_iter=300, random_state=None):
        self.n_components = n_components
        self.dissimilarity = dissimilarity
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        D = _input_distances(X, self.dissimilarity)
        init = classical_mds(D, self.n_components)
        Y, stress = smacof(
            D,
            metric=False,
            n_components=self.n_components,
            init=init,
            n_init=1,
            max_iter=self.max_iter,
            random_state=self.random_state,
            normalized_stress=True,
        )
        # the ordinal solution has no natural scale: match the input distances in least squares
        d = pairwise_distances(Y)
        Y = Y * (D * d).sum() / max((d * d).sum(), EPS)
        self.embedding_ = Y
        self.stress_ = float(stress)
        return self


class SammonMapping(_Mapper):
    r"""Sammon's nonlinear mapping (1969).

    Minimizes :math:`E=\frac{1}{\sum_{i<j}d^*_{ij}}\sum_{i<j}\frac{(d^*_{ij}-d_{ij})^2}{d^*_{ij}}`
    with Sammon's pseudo-Newton steps (gradient divided by the absolute
    diagonal of the Hessian) and step halving when the stress increases.
    Small distances get large weights, so local structure is preserved better
    than by metric MDS.
    """

    def __init__(
        self, n_components=2, *, dissimilarity="euclidean", max_iter=500, tol=1e-9, init="pca", random_state=None
    ):
        self.n_components = n_components
        self.dissimilarity = dissimilarity
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state

    def fit(self, X, y=None):
        Ds = _input_distances(X, self.dissimilarity)
        n = len(Ds)
        Ds = Ds + np.eye(n)
        Ds = np.where(Ds > 0, Ds, EPS)
        Dinv = 1.0 / Ds
        np.fill_diagonal(Dinv, 0.0)
        scale = 0.5 / Ds[np.triu_indices(n, 1)].sum()
        if isinstance(self.init, np.ndarray):
            Y = np.array(self.init, dtype=float)
        elif self.init == "pca":
            Y = classical_mds(Ds - np.eye(n), self.n_components)
        else:
            Y = check_random_state(self.random_state).normal(size=(n, self.n_components))
        one = np.ones((n, self.n_components))

        def stress_of(Y):
            d = pairwise_distances(Y) + np.eye(n)
            return scale * ((Ds - d) ** 2 * Dinv).sum(), d

        E, d = stress_of(Y)
        for _ in range(self.max_iter):
            dinv = 1.0 / d
            np.fill_diagonal(dinv, 0.0)
            delta = dinv - Dinv
            deltaone = delta @ one
            g = delta @ Y - Y * deltaone
            dinv3 = dinv**3
            y2 = Y**2
            H = dinv3 @ y2 - deltaone - 2 * Y * (dinv3 @ Y) + y2 * (dinv3 @ one)
            s = -g.ravel() / np.maximum(np.abs(H.ravel()), EPS)
            Y_old = Y
            for _ in range(20):
                Y = Y_old + s.reshape(Y.shape)
                E_new, d_new = stress_of(Y)
                if E_new < E:
                    break
                s *= 0.5
            else:
                Y = Y_old
                break
            if abs((E - E_new) / max(E, EPS)) < self.tol:
                E, d = E_new, d_new
                break
            E, d = E_new, d_new
        self.embedding_ = Y
        self.stress_ = float(E)
        return self


# =========================================================================== neighborhood-based
class LocalityPreservingProjection(_Mapper):
    r"""Locality preserving projections (He and Niyogi 2003): a *linear* map that keeps neighbors close.

    With heat-kernel weights :math:`w_{ij}=e^{-\|\mathbf{x}_i-\mathbf{x}_j\|^2/t}` on the
    symmetric ``k``-NN graph, :math:`\mathbf{L}=\mathbf{D}-\mathbf{W}`, the projection
    directions solve :math:`\mathbf{X}^T\mathbf{L}\mathbf{X}\mathbf{a}=\lambda\mathbf{X}^T\mathbf{D}\mathbf{X}\mathbf{a}`
    for the smallest eigenvalues. Being linear, it projects new samples with
    ``transform``. ``t=None`` uses the mean squared edge length.
    """

    def __init__(self, n_components=2, *, k=10, t=None, reg=1e-8):
        self.n_components = n_components
        self.k = k
        self.t = t
        self.reg = reg

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        A = knn_graph(Xc, self.k).tocoo()
        t = self.t or float((A.data**2).mean())
        W = coo_matrix((np.exp(-(A.data**2) / t), (A.row, A.col)), shape=A.shape).toarray()
        Dg = np.diag(W.sum(1))
        L = Dg - W
        M1 = Xc.T @ L @ Xc
        M2 = Xc.T @ Dg @ Xc
        M2 += self.reg * np.trace(M2) / len(M2) * np.eye(len(M2))
        vals, vecs = eigh(M1, M2)
        self.components_ = vecs[:, : self.n_components].T
        self.eigenvalues_ = vals[: self.n_components]
        self.embedding_ = Xc @ self.components_.T
        return self

    def transform(self, X):
        check_is_fitted(self, "components_")
        return (as_data(X) - self.mean_) @ self.components_.T


def _grid(rows, cols, topology):
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    P = np.column_stack([c.ravel().astype(float), r.ravel().astype(float)])
    if topology == "hexagonal":
        P[:, 0] += 0.5 * (P[:, 1] % 2)
        P[:, 1] *= np.sqrt(3) / 2
    return P


class SelfOrganizingMap(_Mapper):
    r"""Kohonen's self-organizing map (batch training).

    The nodes sit on a fixed 2-D lattice (``grid`` rows x columns, rectangular
    or hexagonal). In each epoch every node becomes the neighborhood-weighted
    mean of the samples, with Gaussian neighborhood
    :math:`h_{ij}=\exp(-\|\mathbf{r}_i-\mathbf{r}_j\|^2/2\sigma(t)^2)` on the lattice
    and :math:`\sigma` shrinking from ``sigma[0]`` (default: half the larger
    grid side) to ``sigma[1]``. The nodes are initialized on the plane of the
    first two principal components. Batch training is deterministic and much
    faster than the original online rule, with the same fixed points.

    Attributes
    ----------
    nodes_ (prototype vectors), grid_positions_ (lattice coordinates, the map),
    adjacency_ (lattice neighbors), embedding_ (lattice position of the BMU of every training sample).
    """

    def __init__(self, grid=(10, 10), *, topology="hexagonal", n_epochs=50, sigma=(None, 0.5)):
        self.grid = grid
        self.topology = topology
        self.n_epochs = n_epochs
        self.sigma = sigma

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        rows, cols = self.grid
        P = _grid(rows, cols, self.topology)
        # PCA initialization
        mu = X.mean(0)
        U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
        k = min(2, Vt.shape[0])
        span = (s[:k] / np.sqrt(len(X))) * 2
        Pc = (P - P.mean(0)) / np.maximum(np.ptp(P, 0), EPS)
        W = mu + (Pc[:, :k] * span) @ Vt[:k]
        s0 = self.sigma[0] if self.sigma[0] is not None else max(rows, cols) / 2.0
        G2 = sq_distances(P, P)
        for e in range(1, int(self.n_epochs) + 1):
            sig = decay(s0, self.sigma[1], e, self.n_epochs)
            bmu = np.argmin(sq_distances(X, W), axis=1)
            H = np.exp(-G2[:, bmu] / (2 * sig**2))  # (nodes, samples)
            W = (H @ X) / np.maximum(H.sum(1, keepdims=True), EPS)
        self.nodes_ = W
        self.grid_positions_ = P
        thr = 1.01 if self.topology == "rectangular" else 1.01
        A = (np.sqrt(G2) <= thr) & (G2 > 0)
        self.adjacency_ = csr_matrix(A.astype(float))
        self.labels_ = np.argmin(sq_distances(X, W), axis=1)
        self.embedding_ = P[self.labels_]
        return self

    def transform(self, X):
        check_is_fitted(self, "nodes_")
        return self.grid_positions_[np.argmin(sq_distances(as_data(X), self.nodes_), axis=1)]

    def umatrix(self) -> np.ndarray:
        """Mean distance of every node to its lattice neighbors (the U-matrix), one value per node."""
        check_is_fitted(self, "nodes_")
        A = self.adjacency_.toarray() > 0
        Dn = pairwise_distances(self.nodes_)
        return np.array([Dn[i, A[i]].mean() if A[i].any() else 0.0 for i in range(len(A))])


class IncrementalGridGrowing(_Mapper):
    r"""Incremental grid growing (Blackmore and Miikkulainen 1993).

    A self-organizing map whose lattice grows: training starts on a 2 x 2
    grid; after every ``epochs_per_growth`` epochs the boundary node with the
    largest accumulated quantization error receives new nodes in all free
    lattice positions next to it (initialized by extrapolation from their
    neighbors). Lattice links between adjacent nodes are cut when their
    vectors drift farther apart than ``disconnect`` times the median link
    length and restored below ``connect`` times it, so the map can tear
    along cluster borders. Growth stops at ``max_nodes``.
    """

    def __init__(
        self, *, max_nodes=60, epochs_per_growth=3, sigma=1.0, lr=0.3, connect=0.8, disconnect=2.5, random_state=None
    ):
        self.max_nodes = max_nodes
        self.epochs_per_growth = epochs_per_growth
        self.sigma = sigma
        self.lr = lr
        self.connect = connect
        self.disconnect = disconnect
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=4)
        rng = check_random_state(self.random_state)
        pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
        W = [X[i].copy() for i in rng.choice(len(X), 4, replace=False)]
        links = {(0, 1), (0, 2), (1, 3), (2, 3)}

        def lattice_nb(i):
            px, py = pos[i]
            return [j for j, q in enumerate(pos) if abs(q[0] - px) + abs(q[1] - py) == 1]

        while True:
            Wa = np.array(W)
            P = np.array(pos, dtype=float)
            err = np.zeros(len(W))
            for e in range(int(self.epochs_per_growth)):
                lr = self.lr * (1 - e / max(self.epochs_per_growth, 1)) + 0.02
                for k in rng.permutation(len(X)):
                    x = X[k]
                    b = int(np.argmin(((Wa - x) ** 2).sum(1)))
                    err[b] += ((Wa[b] - x) ** 2).sum()
                    linked = np.array([b] + [j for j in lattice_nb(b) if (min(b, j), max(b, j)) in links])
                    h = np.exp(-((P[linked] - P[b]) ** 2).sum(1) / (2 * self.sigma**2))
                    Wa[linked] += (lr * h)[:, None] * (x - Wa[linked])
            W = list(Wa)
            # link maintenance
            L = [np.linalg.norm(Wa[a] - Wa[b]) for a, b in links] or [1.0]
            med = float(np.median(L))
            for i in range(len(W)):
                for j in lattice_nb(i):
                    if j <= i:
                        continue
                    d = np.linalg.norm(Wa[i] - Wa[j])
                    if (i, j) in links and d > self.disconnect * med:
                        links.discard((i, j))
                    elif (i, j) not in links and d < self.connect * med:
                        links.add((i, j))
            if len(W) >= self.max_nodes:
                break
            occupied = set(pos)
            boundary = [i for i in range(len(W)) if len(lattice_nb(i)) < 4]
            q = max(boundary, key=lambda i: err[i])
            px, py = pos[q]
            free = [
                (px + dx, py + dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (px + dx, py + dy) not in occupied
            ]
            for fx, fy in free:
                if len(W) >= self.max_nodes:
                    break
                # extrapolate: w_new = 2 w_q - w_opposite (if the opposite neighbor exists)
                opp = (2 * px - fx, 2 * py - fy)
                wq = Wa[q]
                wn = 2 * wq - W[pos.index(opp)] if opp in pos else wq + 0.01 * rng.normal(size=wq.shape)
                pos.append((fx, fy))
                W.append(wn)
                links.add((q, len(W) - 1))
        self.nodes_ = np.array(W)
        self.grid_positions_ = np.array(pos, dtype=float)
        n = len(W)
        A = np.zeros((n, n))
        for a, b in links:
            A[a, b] = A[b, a] = 1.0
        self.adjacency_ = csr_matrix(A)
        self.labels_ = np.argmin(sq_distances(X, self.nodes_), axis=1)
        self.embedding_ = self.grid_positions_[self.labels_]
        return self

    def transform(self, X):
        check_is_fitted(self, "nodes_")
        return self.grid_positions_[np.argmin(sq_distances(as_data(X), self.nodes_), axis=1)]


# =========================================================================== topology-based
class _NodeMapper(_Mapper):
    """Mapping of quantized nodes; samples are placed at their nearest node."""

    def transform(self, X):
        check_is_fitted(self, "embedding_")
        return self.embedding_[np.argmin(sq_distances(as_data(X), self.nodes_), axis=1)]

    def sample_embedding(self, X):
        """Alias of :meth:`transform`: map coordinates of samples (position of their nearest node)."""
        return self.transform(X)


class Isomap(_Mapper):
    r"""Isomap (Tenenbaum, de Silva and Langford 2000).

    Builds the ``k``-NN graph (or the :math:`\varepsilon`-graph), computes the
    geodesic distances with Dijkstra's algorithm, and embeds them by classical
    MDS. Disconnected graphs are joined by their shortest inter-component
    edges, so that multi-cluster data can still be mapped (a known weakness of
    the original method). ``graph`` may also be a precomputed sparse graph.
    """

    def __init__(self, n_components=2, *, k=10, eps=None, graph=None):
        self.n_components = n_components
        self.k = k
        self.eps = eps
        self.graph = graph

    def fit(self, X, y=None):
        from .graphs import epsilon_graph

        X = as_data(X, min_samples=3)
        if self.graph is not None:
            G = csr_matrix(self.graph)
        elif self.eps is not None:
            G = epsilon_graph(X, self.eps)
        else:
            G = knn_graph(X, self.k)
        self.graph_ = connect_components(X, G)
        self.dist_matrix_ = geodesic_distances(self.graph_)
        self.embedding_ = classical_mds(self.dist_matrix_, self.n_components)
        return self


class Isotop(_NodeMapper):
    r"""Isotop (Lee and Verleysen 2002, 2004).

    1. Optionally quantize the data with neural gas (``n_nodes``).
    2. Link the nodes by a ``k``-NN graph and compute geodesic distances
       :math:`\delta_{ij}`.
    3. Self-organize the map positions :math:`\mathbf{y}_i` like a SOM whose
       lattice is replaced by the graph: draw a point :math:`\mathbf{g}` from
       a Gaussian kernel centered on a random map node, find the node
       :math:`c` closest to it *in the map*, and move every node towards
       :math:`\mathbf{g}` with step
       :math:`\alpha(t)\exp\{-\tfrac12[\delta_{ci}/(\lambda(t)\mu_\delta)]^2\}`,
       where :math:`\mu_\delta` is the mean edge length.

    Isotop unfolds manifolds without solving an eigenproblem; it can fall
    into local minima and needs the schedules to be set with some care.
    """

    def __init__(
        self, n_components=2, *, n_nodes=None, k=6, n_iter=None, alpha=(1.0, 0.01), lam=(None, 0.5), random_state=None
    ):
        self.n_components = n_components
        self.n_nodes = n_nodes
        self.k = k
        self.n_iter = n_iter
        self.alpha = alpha
        self.lam = lam
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=4)
        rng = check_random_state(self.random_state)
        if self.n_nodes:
            W = NeuralGas(self.n_nodes, random_state=rng.randint(2**31 - 1)).fit(X).nodes_
        else:
            W = X.copy()
        n = len(W)
        G = connect_components(W, knn_graph(W, self.k))
        delta = geodesic_distances(G)
        mu = float(G.data.mean())
        Y = classical_mds(pairwise_distances(W), self.n_components)
        Y = (Y - Y.mean(0)) / max(Y.std(), EPS)
        # width of the Gaussian kernels: initial mean edge length in the map (kept fixed,
        # otherwise the map contracts together with the kernels)
        gi, gj = G.nonzero()
        width = float(np.linalg.norm(Y[gi] - Y[gj], axis=1).mean())
        T = int(self.n_iter or 100 * n)
        lam0 = self.lam[0] if self.lam[0] is not None else float(delta.max() / mu / 4)
        for t in range(1, T + 1):
            r = rng.randint(n)
            g = Y[r] + rng.normal(scale=width, size=self.n_components)
            c = int(np.argmin(((Y - g) ** 2).sum(1)))
            a = decay(self.alpha[0], self.alpha[1], t, T)
            la = decay(lam0, self.lam[1], t, T)
            h = np.exp(-0.5 * (delta[c] / (la * mu)) ** 2)
            Y += (a * h)[:, None] * (g - Y)
        self.nodes_ = W
        self.adjacency_ = G
        self.dist_matrix_ = delta
        self.embedding_ = Y
        return self


class CurvilinearComponentAnalysis(_NodeMapper):
    r"""Curvilinear component analysis (CCA; Demartines and Hérault 1997) and curvilinear distance analysis (CDA).

    Minimizes :math:`E=\tfrac12\sum_{i\ne j}(\delta_{ij}-d_{ij})^2F(d_{ij},\lambda)` with the
    stochastic rule: pick a sample :math:`i` and move every other point,

    .. math:: \mathbf{y}_j \leftarrow \mathbf{y}_j + \alpha(t)\,F(d_{ij},\lambda(t))\,
              \frac{\delta_{ij}-d_{ij}}{d_{ij}}(\mathbf{y}_j-\mathbf{y}_i),

    with the step weighting :math:`F(d,\lambda)=\mathbb{1}[d<\lambda]` (or
    :math:`e^{-d/\lambda}`). Because only short map distances are enforced,
    long distances can stretch and manifolds unfold. With ``geodesic=True``
    the input distances :math:`\delta_{ij}` are graph distances on the ``k``-NN
    graph, which turns CCA into CDA (Lee, Lendasse and Verleysen 2004).
    ``n_nodes`` quantizes the data with neural gas first.
    """

    def __init__(
        self,
        n_components=2,
        *,
        geodesic=False,
        k=8,
        n_nodes=None,
        n_epochs=50,
        alpha=(0.5, 0.01),
        lam=(None, 0.01),
        weighting="step",
        random_state=None,
    ):
        self.n_components = n_components
        self.geodesic = geodesic
        self.k = k
        self.n_nodes = n_nodes
        self.n_epochs = n_epochs
        self.alpha = alpha
        self.lam = lam
        self.weighting = weighting
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        rng = check_random_state(self.random_state)
        W = NeuralGas(self.n_nodes, random_state=rng.randint(2**31 - 1)).fit(X).nodes_ if self.n_nodes else X.copy()
        n = len(W)
        if self.geodesic:
            G = connect_components(W, knn_graph(W, self.k))
            Dh = geodesic_distances(G)
            self.adjacency_ = G
        else:
            Dh = pairwise_distances(W)
        Y = classical_mds(Dh, self.n_components)
        lam0 = self.lam[0] if self.lam[0] is not None else 3.0 * float(Y.std(0).max())
        lam1 = self.lam[1] * lam0 if self.lam[1] < 1 else self.lam[1]
        T = int(self.n_epochs) * n
        t = 0
        for _ in range(int(self.n_epochs)):
            for i in rng.permutation(n):
                t += 1
                a = decay(self.alpha[0], self.alpha[1], t, T)
                la = decay(lam0, lam1, t, T)
                diff = Y - Y[i]
                d = np.sqrt((diff**2).sum(1))
                d[i] = 1.0
                F = (d < la).astype(float) if self.weighting == "step" else np.exp(-d / la)
                F[i] = 0.0
                Y += (a * F * (Dh[i] - d) / np.maximum(d, EPS))[:, None] * diff
        self.nodes_ = W
        self.dist_matrix_ = Dh
        self.embedding_ = Y
        return self


class OnlineVisualizationNG(_NodeMapper):
    r"""Online visualization neural gas (OVI-NG; Estévez and Figueroa 2006).

    Learns a topology representing network (neural gas + competitive Hebbian
    rule) and, *simultaneously*, 2-D positions :math:`\mathbf{z}_j` for the
    nodes. After each adaptation step with winner :math:`s`, every other node
    moves in the map so that its map distance to :math:`s` approaches the
    distance of the codebook vectors,

    .. math:: \mathbf{z}_j \leftarrow \mathbf{z}_j + \alpha(t)\,e^{-r_j/\sigma(t)}\,
              \frac{D_{js}-d_{js}}{D_{js}}(\mathbf{z}_s-\mathbf{z}_j),

    where :math:`D_{js}=\|\mathbf{z}_j-\mathbf{z}_s\|`, :math:`d_{js}=\|\mathbf{w}_j-\mathbf{w}_s\|`
    and :math:`r_j` is the rank of node :math:`j` by map distance from
    :math:`s`. Only the rank ordering enters the neighborhood function, so
    nearby relations dominate. The input distances are Euclidean, so curved
    manifolds are not unfolded.
    """

    def __init__(
        self,
        n_nodes=100,
        *,
        n_components=2,
        max_iter=None,
        eps=(0.3, 0.05),
        lam=None,
        lifetime=None,
        alpha=(0.3, 0.01),
        sigma=None,
        random_state=None,
    ):
        self.n_nodes = n_nodes
        self.n_components = n_components
        self.max_iter = max_iter
        self.eps = eps
        self.lam = lam
        self.lifetime = lifetime
        self.alpha = alpha
        self.sigma = sigma
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        rng = check_random_state(self.random_state)
        n = int(self.n_nodes)
        t_max = int(self.max_iter or 200 * n)
        lam = self.lam or (0.2 * n, 0.01)
        Ti, Tf = self.lifetime or (0.1 * n, 0.5 * n)
        sig = self.sigma or (0.7 * n, 0.1)
        lo, hi = X.min(0), X.max(0)
        W = lo + (hi - lo) * rng.random_sample((n, X.shape[1]))
        Z = rng.random_sample((n, self.n_components))
        C = np.zeros((n, n), bool)
        age = np.zeros((n, n))
        draws = rng.randint(len(X), size=t_max)
        for t in range(1, t_max + 1):
            x = X[draws[t - 1]]
            d2 = ((W - x) ** 2).sum(1)
            order = np.argsort(d2)
            rank = np.empty(n)
            rank[order] = np.arange(n)
            W += (decay(*self.eps, t, t_max) * np.exp(-rank / decay(*lam, t, t_max)))[:, None] * (x - W)
            s, s2 = order[0], order[1]
            C[s, s2] = C[s2, s] = True
            age[s, s2] = age[s2, s] = 0
            nb = C[s]
            age[s, nb] += 1
            age[nb, s] = age[s, nb]
            old = nb & (age[s] > decay(Ti, Tf, t, t_max))
            C[s, old] = C[old, s] = False
            Dz = np.sqrt(((Z - Z[s]) ** 2).sum(1))
            dw = np.sqrt(((W - W[s]) ** 2).sum(1))
            rz = np.empty(n)
            rz[np.argsort(Dz)] = np.arange(n)
            coef = decay(*self.alpha, t, t_max) * np.exp(-rz / decay(*sig, t, t_max)) * (Dz - dw) / np.maximum(Dz, EPS)
            coef[s] = 0.0
            Z += coef[:, None] * (Z[s] - Z)
        self.nodes_ = W
        i, j = np.nonzero(np.triu(C, 1))
        w = np.linalg.norm(W[i] - W[j], axis=1)
        self.adjacency_ = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.embedding_ = Z
        return self


def _geodesic_refine(X, W, Z, Dg, t_max, alpha, delta, rng):
    """GNLP-NG style fine tuning of node positions Z towards geodesic distances Dg."""
    n = len(W)
    draws = rng.randint(len(X), size=t_max)
    rank_geo = np.empty((n, n))
    for s in range(n):
        rank_geo[s, np.argsort(Dg[:, s])] = np.arange(n)
    for t in range(1, t_max + 1):
        x = X[draws[t - 1]]
        s = int(np.argmin(((W - x) ** 2).sum(1)))
        Dz = np.sqrt(((Z - Z[s]) ** 2).sum(1))
        h = np.exp(-((rank_geo[s] / decay(*delta, t, t_max)) ** 2))
        coef = decay(*alpha, t, t_max) * h * (Dz - Dg[:, s]) / np.maximum(Dz, EPS)
        coef[s] = 0.0
        Z += coef[:, None] * (Z[s] - Z)
    return Z


class GeodesicNLPNG(_NodeMapper):
    r"""Geodesic nonlinear projection neural gas (GNLP-NG; Estévez, Chong, Held and Pérez 2006).

    First learns the codebook with neural gas and links every sample's
    ``n_links + 1`` nearest nodes (competitive Hebbian learning), connects the
    graph and computes geodesic distances :math:`\delta_{js}` between nodes.
    Then the map positions are adapted online: for the winner :math:`s` of
    each drawn sample,

    .. math:: \mathbf{z}_j \leftarrow \mathbf{z}_j + \alpha(t)\,e^{-(r_j/\sigma(t))^2}\,
              \frac{D_{js}-\delta_{js}}{D_{js}}(\mathbf{z}_s-\mathbf{z}_j),

    with :math:`r_j` the rank of node :math:`j` by *geodesic* distance from
    :math:`s`. Geodesic distances let the map unfold curved manifolds.
    """

    def __init__(
        self,
        n_nodes=100,
        *,
        n_components=2,
        max_iter=None,
        eps=(0.3, 0.05),
        lam=None,
        n_links=1,
        alpha=(0.3, 0.01),
        sigma=None,
        random_state=None,
    ):
        self.n_nodes = n_nodes
        self.n_components = n_components
        self.max_iter = max_iter
        self.eps = eps
        self.lam = lam
        self.n_links = n_links
        self.alpha = alpha
        self.sigma = sigma
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        rng = check_random_state(self.random_state)
        n = int(self.n_nodes)
        t_max = int(self.max_iter or 200 * n)
        ng = NeuralGas(n, max_iter=t_max, eps=self.eps, lam=self.lam, random_state=rng.randint(2**31 - 1)).fit(X)
        W = ng.nodes_
        idx = np.argsort(sq_distances(X, W), axis=1)[:, : self.n_links + 1]
        C = np.zeros((n, n), bool)
        for col in range(1, idx.shape[1]):
            C[idx[:, 0], idx[:, col]] = True
        C |= C.T
        i, j = np.nonzero(np.triu(C, 1))
        w = np.maximum(np.linalg.norm(W[i] - W[j], axis=1), 1e-12)
        G = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        G = connect_components(W, G)
        Dg = geodesic_distances(G)
        Z = rng.random_sample((n, self.n_components))
        sig = self.sigma or (0.7 * n, 0.1)
        Z = _geodesic_refine(X, W, Z, Dg, t_max, self.alpha, sig, rng)
        self.nodes_ = W
        self.adjacency_ = G
        self.dist_matrix_ = Dg
        self.embedding_ = Z
        return self


class TRNMap(_NodeMapper):
    r"""Topology representing network map (Vathy-Fogarassy, Kiss and Abonyi 2008).

    0. The data are scaled to the unit hypercube (``normalize=True``).
    1. A :class:`~graphclust.vq.TopologyRepresentingNetwork` with ``n_nodes``
       nodes (initialized on random samples) quantizes the data and learns
       their topology; ``prune`` removes links that no sample supports at the
       end of training.
    2. Disconnected parts of the graph are joined by their shortest
       inter-component edges.
    3. Geodesic distances between the nodes are computed along the graph.
    4. The graph is mapped to ``n_components`` dimensions by metric MDS
       (``mapping="metric"``, the distance-preserving DP-TRNMap), non-metric
       MDS (``"nonmetric"``, the neighborhood-preserving NP-TRNMap) or
       classical MDS (``"classical"``).
    5. Optionally (``fine_tune=True``) the positions are refined online
       towards the geodesic distances as in GNLP-NG.

    The node vectors provide component planes
    (:func:`graphclust.plotting.plot_component_planes`); the nodes are
    natural prototypes for clustering the map.

    Attributes
    ----------
    nodes_ (in the scale of the input data), adjacency_ (original TRN graph),
    connected_adjacency_, dist_matrix_ (geodesic), embedding_, trn_ (fitted network).
    """

    def __init__(
        self,
        n_nodes=100,
        *,
        n_components=2,
        mapping="metric",
        fine_tune=False,
        normalize=True,
        max_iter=None,
        eps=(0.3, 0.05),
        lam=None,
        lifetime=None,
        prune=True,
        alpha=(0.3, 0.01),
        sigma=None,
        random_state=None,
    ):
        self.n_nodes = n_nodes
        self.n_components = n_components
        self.prune = prune
        self.mapping = mapping
        self.fine_tune = fine_tune
        self.normalize = normalize
        self.max_iter = max_iter
        self.eps = eps
        self.lam = lam
        self.lifetime = lifetime
        self.alpha = alpha
        self.sigma = sigma
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        rng = check_random_state(self.random_state)
        if self.normalize:
            self._lo, hi = X.min(0), X.max(0)
            self._rng = np.where(hi - self._lo > 0, hi - self._lo, 1.0)
        else:
            self._lo, self._rng = np.zeros(X.shape[1]), np.ones(X.shape[1])
        Xs = (X - self._lo) / self._rng
        n = int(self.n_nodes)
        lifetime = self.lifetime or (0.1 * n, 0.5 * n)
        trn = TopologyRepresentingNetwork(
            n,
            max_iter=self.max_iter,
            eps=self.eps,
            lam=self.lam,
            lifetime=lifetime,
            random_state=rng.randint(2**31 - 1),
        ).fit(Xs)
        W = trn.nodes_
        Gc = connect_components(W, trn.adjacency_)
        Dg = geodesic_distances(Gc)
        if self.mapping == "metric":
            Z = (
                MetricMDS(self.n_components, dissimilarity="precomputed", random_state=rng.randint(2**31 - 1))
                .fit(Dg)
                .embedding_
            )
        elif self.mapping == "nonmetric":
            Z = (
                NonMetricMDS(self.n_components, dissimilarity="precomputed", random_state=rng.randint(2**31 - 1))
                .fit(Dg)
                .embedding_
            )
            Z *= np.sqrt((Dg**2).sum() / max((pairwise_distances(Z) ** 2).sum(), EPS))
        elif self.mapping == "classical":
            Z = classical_mds(Dg, self.n_components)
        else:
            raise ValueError("mapping must be 'metric', 'nonmetric' or 'classical'")
        if self.fine_tune:
            t_max = int(self.max_iter or 200 * n)
            Z = _geodesic_refine(Xs, W, Z.copy(), Dg, t_max, self.alpha, self.sigma or (0.7 * n, 0.1), rng)
        self.trn_ = trn
        self.nodes_ = W * self._rng + self._lo
        self.adjacency_ = trn.adjacency_
        self.connected_adjacency_ = Gc
        self.dist_matrix_ = Dg
        self.embedding_ = Z
        return self


# =========================================================================== neighbor-graph embeddings
class LaplacianEigenmap(_Mapper):
    r"""Laplacian eigenmaps (Belkin and Niyogi 2003).

    Heat-kernel weights on the symmetric ``k``-NN graph; the embedding consists
    of the eigenvectors of :math:`\mathbf{L}\mathbf{f}=\lambda\mathbf{D}\mathbf{f}` belonging to
    the smallest non-zero eigenvalues: the smoothest functions on the graph.
    """

    def __init__(self, n_components=2, *, k=10, t=None):
        self.n_components = n_components
        self.k = k
        self.t = t

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        A = connect_components(X, knn_graph(X, self.k)).tocoo()
        t = self.t or float((A.data**2).mean())
        W = coo_matrix((np.exp(-(A.data**2) / t), (A.row, A.col)), shape=A.shape).toarray()
        d = W.sum(1)
        vals, vecs = eigh(np.diag(d) - W, np.diag(d), subset_by_index=[0, self.n_components])
        self.eigenvalues_ = vals[1:]
        self.embedding_ = vecs[:, 1 : self.n_components + 1]
        return self


class DiffusionMap(_Mapper):
    r"""Diffusion maps (Coifman and Lafon 2006).

    Gaussian kernel with bandwidth :math:`\varepsilon` (default: median squared
    distance to the ``k``-th neighbor), density normalization with exponent
    ``alpha`` (1 gives the Laplace--Beltrami operator, independent of the
    sampling density), row-stochastic Markov matrix :math:`\mathbf{P}` and the
    embedding :math:`\lambda_l^t\boldsymbol{\psi}_l` of its non-trivial eigenvectors
    after ``t`` diffusion steps. Distances in the map approximate diffusion
    distances on the data graph.
    """

    def __init__(self, n_components=2, *, k=10, epsilon=None, alpha=1.0, t=1):
        self.n_components = n_components
        self.k = k
        self.epsilon = epsilon
        self.alpha = alpha
        self.t = t

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        D2 = sq_distances(X, X)
        if self.epsilon is None:
            kth = np.sort(D2, axis=1)[:, min(self.k, len(X) - 1)]
            eps = float(np.median(kth))
        else:
            eps = float(self.epsilon)
        K = np.exp(-D2 / max(eps, EPS))
        q = K.sum(1)
        K = K / np.outer(q, q) ** self.alpha
        d = K.sum(1)
        S = K / np.sqrt(np.outer(d, d))
        vals, vecs = eigh(S, subset_by_index=[len(S) - self.n_components - 1, len(S) - 1])
        vals, vecs = vals[::-1], vecs[:, ::-1]
        psi = vecs / vecs[:, [0]]
        self.eigenvalues_ = vals[1:]
        self.embedding_ = psi[:, 1:] * vals[1:] ** self.t
        return self


def _fit_ab(spread, min_dist):
    x = np.linspace(0, spread * 3, 300)
    yv = np.where(x < min_dist, 1.0, np.exp(-(x - min_dist) / spread))
    (a, b), _ = curve_fit(lambda x, a, b: 1.0 / (1.0 + a * x ** (2 * b)), x, yv, p0=(1.6, 0.9), maxfev=10000)
    return float(a), float(b)


class UMAPEmbedding(_Mapper):
    r"""Uniform manifold approximation and projection (UMAP; McInnes, Healy and Melville 2018), NumPy implementation.

    1. *Fuzzy neighborhood graph.* For every sample the distances to its
       ``k`` nearest neighbors are converted to memberships
       :math:`w_{ij}=\exp(-(d_{ij}-\rho_i)/\sigma_i)`, with :math:`\rho_i` the
       distance to the nearest neighbor and :math:`\sigma_i` chosen so that
       :math:`\sum_j w_{ij}=\log_2 k`; the directed graph is symmetrized by
       the probabilistic t-conorm :math:`w_{ij}+w_{ji}-w_{ij}w_{ji}`.
    2. *Layout.* Starting from a spectral embedding of this graph, the map is
       optimized by stochastic gradient descent on the fuzzy cross-entropy:
       edges attract their end points with the low-dimensional similarity
       :math:`(1+a\,d^{2b})^{-1}` and ``negative_sample_rate`` random pairs per
       edge repel each other. :math:`a,b` follow from ``min_dist`` and
       ``spread``.

    This implementation updates all edges of an epoch at once (vectorized),
    which is adequate up to a few ten thousand samples; for large data use
    the ``umap-learn`` package, which implements the same algorithm with
    approximate nearest neighbors and Numba. The graph is exposed as
    ``graph_`` for clustering (e.g. with Leiden).
    """

    def __init__(
        self,
        n_components=2,
        *,
        k=15,
        min_dist=0.1,
        spread=1.0,
        n_epochs=None,
        learning_rate=1.0,
        negative_sample_rate=5,
        init="spectral",
        random_state=None,
    ):
        self.n_components = n_components
        self.k = k
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.negative_sample_rate = negative_sample_rate
        self.init = init
        self.random_state = random_state

    @staticmethod
    def _smooth_knn(dist, k):
        target = np.log2(k)
        rho = dist[:, 0]
        sig = np.ones(len(dist))
        for i in range(len(dist)):
            lo, hi, mid = 0.0, np.inf, 1.0
            di = dist[i] - rho[i]
            for _ in range(64):
                s = np.exp(-np.maximum(di, 0) / mid).sum()
                if abs(s - target) < 1e-5:
                    break
                if s > target:
                    hi = mid
                    mid = (lo + hi) / 2
                else:
                    lo = mid
                    mid = mid * 2 if hi == np.inf else (lo + hi) / 2
            sig[i] = max(mid, 1e-3 * dist[i].mean() if dist[i].mean() > 0 else 1e-3)
        return rho, sig

    def fit(self, X, y=None):
        X = as_data(X, min_samples=4)
        rng = check_random_state(self.random_state)
        N = len(X)
        k = min(self.k, N - 1)
        idx, dist = knn_indices(X, k)
        rho, sig = self._smooth_knn(dist, k)
        w = np.exp(-np.maximum(dist - rho[:, None], 0) / sig[:, None])
        rows = np.repeat(np.arange(N), k)
        P = coo_matrix((w.ravel(), (rows, idx.ravel())), shape=(N, N)).tocsr()
        G = P + P.T - P.multiply(P.T)
        G = G.tocoo()
        G.eliminate_zeros()
        self.graph_ = G.tocsr()
        a, b = _fit_ab(self.spread, self.min_dist)
        self.a_, self.b_ = a, b
        # initialization
        if isinstance(self.init, np.ndarray):
            Y = np.array(self.init, dtype=float)
        elif self.init == "spectral":
            try:
                A = self.graph_.toarray()
                d = A.sum(1)
                dinv = 1 / np.sqrt(np.maximum(d, EPS))
                L = np.eye(N) - dinv[:, None] * A * dinv[None, :]
                _, vecs = eigh(L, subset_by_index=[1, self.n_components])
                Y = vecs
                Y = 10 * (Y - Y.min(0)) / np.maximum(np.ptp(Y, 0), EPS) - 5
                Y += rng.normal(scale=1e-4, size=Y.shape)
            except Exception:  # pragma: no cover - fallback
                Y = rng.uniform(-10, 10, size=(N, self.n_components))
        else:
            Y = rng.uniform(-10, 10, size=(N, self.n_components))
        n_epochs = int(self.n_epochs or (500 if N <= 10000 else 200))
        head, tail, wt = G.row, G.col, G.data
        keep = wt >= wt.max() / n_epochs
        head, tail, wt = head[keep], tail[keep], wt[keep]
        eps_per = wt.max() / wt
        next_due = eps_per.copy()
        for ep in range(1, n_epochs + 1):
            alpha = self.learning_rate * (1.0 - (ep - 1) / n_epochs)
            due = next_due <= ep
            if not due.any():
                continue
            h, t_ = head[due], tail[due]
            diff = Y[h] - Y[t_]
            d2 = (diff**2).sum(1)
            coef = (-2 * a * b * np.power(np.maximum(d2, EPS), b - 1)) / (1 + a * np.power(d2, b))
            grad = np.clip(coef[:, None] * diff, -4, 4)
            upd = np.zeros_like(Y)
            np.add.at(upd, h, grad)
            np.add.at(upd, t_, -grad)
            # negative sampling
            nn = int(self.negative_sample_rate)
            hn = np.repeat(h, nn)
            tn = rng.randint(N, size=hn.size)
            diff = Y[hn] - Y[tn]
            d2 = (diff**2).sum(1)
            coef = (2 * b) / ((0.001 + d2) * (1 + a * np.power(d2, b)))
            grad = np.clip(coef[:, None] * diff, -4, 4)
            grad[hn == tn] = 0
            np.add.at(upd, hn, grad)
            cnt = np.bincount(np.r_[h, t_, hn], minlength=N)[:, None]
            Y += alpha * upd / np.maximum(cnt, 1) ** 0.5
            next_due[due] += eps_per[due]
        self.embedding_ = Y
        return self


def tsne(X, n_components=2, *, perplexity=30.0, metric="euclidean", random_state=None, **kwargs):
    r"""t-distributed stochastic neighbor embedding (van der Maaten and Hinton 2008) via scikit-learn.

    t-SNE converts distances into a sparse affinity *graph* (Gaussian
    neighborhoods of fixed perplexity, i.e. effectively a weighted kNN graph)
    and lays it out with heavy-tailed Student-t similarities; it is the
    neighbor-embedding method against which UMAP is usually compared. Pass
    ``metric="precomputed"`` to embed geodesic or fuzzy neighborhood distances.
    """
    from sklearn.manifold import TSNE

    init = "random" if metric == "precomputed" else kwargs.pop("init", "pca")
    return TSNE(
        n_components, perplexity=perplexity, metric=metric, init=init, random_state=random_state, **kwargs
    ).fit_transform(np.asarray(X, dtype=float))
