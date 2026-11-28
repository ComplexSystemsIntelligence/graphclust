# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Cluster validity for graph-based clustering.

* :func:`dunn_mst_index` -- Dunn-like index with MST-based diameters (Pal and Biswas 1997);
* :func:`fukuyama_sugeno` -- compactness minus separation (Fukuyama and Sugeno 1989);
* :func:`fuzzy_hypervolume` -- total volume of the Gaussian clusters (Gath and Geva 1989);
* :func:`dbcv` -- density-based clustering validation on mutual reachability MSTs (Moulavi et al. 2014);
* :func:`clustering_rate` -- share of correctly grouped samples after optimal label matching;
* :func:`eigengap` -- number of clusters suggested by the spectrum of a graph.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree as _mst

from ._utils import EPS, as_data, pairwise_distances
from .fuzzy import fuzzy_covariances, fuzzy_hypervolume

__all__ = ["clustering_rate", "dbcv", "dunn_mst_index", "eigengap", "fukuyama_sugeno", "fuzzy_hypervolume"]


def clustering_rate(y_true, y_pred) -> float:
    """Fraction of samples in correctly matched clusters (Hungarian matching of the labels).

    Noise labels (``-1``) in ``y_pred`` count as errors.

    Examples
    --------
    >>> clustering_rate([0, 0, 1, 1], [1, 1, 0, 0])
    1.0
    """
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    ut, up = np.unique(t), np.unique(p[p >= 0])
    if len(up) == 0:
        return 0.0
    C = np.array([[np.sum((t == a) & (p == b)) for b in up] for a in ut])
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / len(t))


def _mst_diameter(D):
    """Longest path (sum of weights) in the MST of a complete graph given by distance matrix D."""
    n = len(D)
    if n < 2:
        return 0.0
    T = _mst(np.where(D > 0, D, 1e-12) * (1 - np.eye(n))).toarray()
    T = T + T.T
    adj = [np.flatnonzero(T[i]) for i in range(n)]

    def far(s):
        dist = -np.ones(n)
        dist[s] = 0
        st = [s]
        while st:
            u = st.pop()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + T[u, v]
                    st.append(v)
        return int(np.argmax(dist)), float(dist.max())

    a, _ = far(0)
    _, d = far(a)
    return d


def dunn_mst_index(X, labels) -> float:
    r"""Dunn-like index with MST diameters: :math:`\min_{i\ne j}\delta(C_i,C_j)/\max_k\mathrm{diam}(C_k)`.

    :math:`\delta` is the single-linkage distance of two clusters and the
    diameter of a cluster is the length of the longest path in its minimal
    spanning tree, which is insensitive to the shape of the cluster. Larger is
    better; noise (``-1``) is ignored.
    """
    X = as_data(X)
    labels = np.asarray(labels)
    D = pairwise_distances(X)
    cl = [np.flatnonzero(labels == c) for c in np.unique(labels) if c >= 0]
    if len(cl) < 2:
        return np.nan
    diam = max(_mst_diameter(D[np.ix_(c, c)]) for c in cl)
    sep = min(D[np.ix_(a, b)].min() for i, a in enumerate(cl) for b in cl[i + 1 :])
    return float(sep / max(diam, EPS))


def fukuyama_sugeno(X, U, m: float = 2.0) -> float:
    r"""Fukuyama--Sugeno index :math:`\sum_k\sum_i\mu_{ik}^m(\|\mathbf{x}_k-\mathbf{v}_i\|^2-\|\mathbf{v}_i-\bar{\mathbf{v}}\|^2)`; smaller is better."""
    X = as_data(X)
    U = np.asarray(U, dtype=float)
    V, _ = fuzzy_covariances(X, U, m)
    vbar = X.mean(0)
    d2 = ((X[:, None, :] - V[None]) ** 2).sum(-1)
    sep = ((V - vbar) ** 2).sum(1)
    return float((U**m * (d2 - sep[None, :])).sum())


def _eigengap_from_values(vals, max_clusters):
    """Number of clusters from descending eigenvalues of the normalized affinity matrix."""
    vals = np.sort(np.asarray(vals))[::-1][: max_clusters + 1]
    mu = np.maximum(1.0 - vals, 0.0)
    tiny = 1e-10 * max(mu.max(), EPS)
    ratio = mu[2:] / np.maximum(mu[1:-1], tiny)  # candidate c = 2, 3, ...
    return int(np.argmax(ratio) + 2) if len(ratio) else 2


def eigengap(affinity, max_clusters: int = 10) -> tuple[int, np.ndarray]:
    r"""Number of clusters suggested by the spectrum of a graph, and the eigenvalues.

    With :math:`\lambda_l` the eigenvalues of :math:`\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}`
    in decreasing order and :math:`\mu_l=1-\lambda_l` those of the normalized
    Laplacian, :math:`c` clusters with few links between them give :math:`c`
    eigenvalues :math:`\mu` near zero followed by a jump. The function returns
    the :math:`c\ge2` with the largest ratio :math:`\mu_{c+1}/\mu_c` (a relative
    gap, robust to the slow decay of the remaining spectrum).
    """
    A = np.asarray(affinity, dtype=float).copy()
    np.fill_diagonal(A, 0.0)
    d = 1.0 / np.sqrt(np.maximum(A.sum(1), EPS))
    vals = np.sort(np.linalg.eigvalsh(d[:, None] * A * d[None, :]))[::-1][: max_clusters + 1]
    return _eigengap_from_values(vals, max_clusters), vals


def dbcv(X, labels) -> float:
    r"""Density-based clustering validation (DBCV; Moulavi, Jaskowiak, Campello, Zimek and Sander 2014).

    Within each cluster the *all-points core distance*
    :math:`a(\mathbf{x})=\big(\frac{1}{n_i-1}\sum_{\mathbf{y}\ne\mathbf{x}}
    d(\mathbf{x},\mathbf{y})^{-D}\big)^{-1/D}` defines mutual reachability
    distances and an MST. The *density sparseness* of a cluster is the
    largest internal MST edge, the *density separation* of two clusters the
    smallest mutual reachability distance between their internal nodes. The
    validity of a cluster is :math:`(\mathrm{sep}-\mathrm{sparse})/\max(\mathrm{sep},\mathrm{sparse})`
    and DBCV is their size-weighted mean (noise counted in the total).
    Range :math:`[-1,1]`, larger is better; unlike centroid-based indices it
    rewards arbitrarily shaped, density-separated clusters.
    """
    X = as_data(X)
    labels = np.asarray(labels)
    N, Dm = X.shape
    D = pairwise_distances(X)
    D[D == 0] = 1e-12
    np.fill_diagonal(D, 0.0)
    clusters = [c for c in np.unique(labels) if c >= 0]
    if len(clusters) < 2:
        return np.nan
    core = np.zeros(N)
    internal = {}
    sparse = {}
    for c in clusters:
        idx = np.flatnonzero(labels == c)
        if len(idx) < 2:
            core[idx] = 0.0
            internal[c] = idx
            sparse[c] = 0.0
            continue
        Dc = D[np.ix_(idx, idx)]
        with np.errstate(divide="ignore"):
            inv = np.where(Dc > 0, Dc ** (-Dm), 0.0)
        core[idx] = (inv.sum(1) / (len(idx) - 1)) ** (-1.0 / Dm)
        M = np.maximum(Dc, np.maximum(core[idx][:, None], core[idx][None, :]))
        np.fill_diagonal(M, 0.0)
        T = _mst(M).toarray()
        T = np.maximum(T, T.T)
        deg = (T > 0).sum(1)
        inner = deg > 1
        internal[c] = idx[inner] if inner.any() else idx
        Ti = T[np.ix_(inner, inner)] if inner.sum() > 1 else T
        sparse[c] = float(Ti.max()) if Ti.size and Ti.max() > 0 else float(T.max())
    score = 0.0
    for c in clusters:
        sep = np.inf
        for o in clusters:
            if o == c:
                continue
            a, b = internal[c], internal[o]
            M = np.maximum(D[np.ix_(a, b)], np.maximum(core[a][:, None], core[b][None, :]))
            sep = min(sep, float(M.min()))
        v = (sep - sparse[c]) / max(sep, sparse[c], EPS)
        score += (labels == c).sum() / N * v
    return float(score)
