# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Quality of low-dimensional maps.

Distance preservation
    :func:`sammon_stress`, :func:`mds_stress`, :func:`residual_variance`.
Neighborhood preservation
    :func:`trustworthiness_continuity` (Venna and Kaski 2001),
    :func:`coranking_matrix` and the rank-based curves :func:`qnx_curve`,
    :func:`rnx_curve`, :func:`lcmc_curve` with the scalar summary
    :func:`auc_rnx` (Lee and Verleysen 2009; Lee, Peluffo-Ordóñez and Verleysen 2015).
Map topology
    :func:`topographic_error`, :func:`topographic_product`.

All functions accept data matrices or, with ``precomputed=True``, distance
matrices, so that graph (geodesic) distances can serve as the reference in
the input space.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import squareform

from ._utils import EPS, as_data, pairwise_distances, ranks_from_distances

__all__ = [
    "auc_rnx",
    "coranking_matrix",
    "lcmc_curve",
    "mapping_quality",
    "mds_stress",
    "qnx_curve",
    "residual_variance",
    "rnx_curve",
    "sammon_stress",
    "topographic_error",
    "topographic_product",
    "trustworthiness_continuity",
]


def _dist(A, precomputed):
    if precomputed:
        D = np.asarray(A, dtype=float)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError("a precomputed distance matrix must be square")
        return D
    return pairwise_distances(as_data(A))


def _pairs(Dh, Dl):
    return squareform(Dh, checks=False), squareform(Dl, checks=False)


def sammon_stress(X_high, Y, *, precomputed: bool = False) -> float:
    r"""Sammon stress :math:`E_S=\frac{1}{\sum_{i<j}d^*_{ij}}\sum_{i<j}\frac{(d^*_{ij}-d_{ij})^2}{d^*_{ij}}`."""
    a, b = _pairs(_dist(X_high, precomputed), pairwise_distances(as_data(Y)))
    a = np.maximum(a, EPS)
    return float(((a - b) ** 2 / a).sum() / a.sum())


def mds_stress(X_high, Y, *, precomputed: bool = False) -> float:
    r"""Normalized metric MDS stress :math:`\sum_{i<j}(d^*_{ij}-d_{ij})^2/\sum_{i<j}d^{*2}_{ij}`."""
    a, b = _pairs(_dist(X_high, precomputed), pairwise_distances(as_data(Y)))
    return float(((a - b) ** 2).sum() / max((a**2).sum(), EPS))


def residual_variance(X_high, Y, *, precomputed: bool = False) -> float:
    r"""Residual variance :math:`1-R^2(\mathbf{D}^*_X,\mathbf{D}_Y)` (Tenenbaum et al. 2000)."""
    a, b = _pairs(_dist(X_high, precomputed), pairwise_distances(as_data(Y)))
    r = np.corrcoef(a, b)[0, 1]
    return float(1.0 - r**2)


def coranking_matrix(X_high, Y, *, precomputed: bool = False) -> np.ndarray:
    r"""Co-ranking matrix :math:`\mathbf{Q}` (Lee and Verleysen 2009).

    :math:`Q_{hl}` is the number of ordered pairs :math:`(i,j)` for which
    :math:`j` is the :math:`h`-th neighbor of :math:`i` in the input space and
    the :math:`l`-th in the map (:math:`h,l=1,\dots,N-1`; returned 0-based).
    Entries below the diagonal are "intrusions" (too close in the map), entries
    above it "extrusions".
    """
    Dh = _dist(X_high, precomputed)
    Dl = pairwise_distances(as_data(Y))
    N = len(Dh)
    Rh = ranks_from_distances(Dh)
    Rl = ranks_from_distances(Dl)
    off = ~np.eye(N, dtype=bool)
    h = Rh[off] - 1
    l_ = Rl[off] - 1
    Q = np.zeros((N - 1, N - 1), dtype=np.int64)
    np.add.at(Q, (h, l_), 1)
    return Q


def trustworthiness_continuity(X_high, Y, k=10, *, precomputed: bool = False, Q=None):
    r"""Trustworthiness :math:`M_1(k)` and continuity :math:`M_2(k)` (Venna and Kaski 2001).

    .. math:: M_1(k)=1-\frac{2}{Nk(2N-3k-1)}\sum_i\sum_{j\in U_k(i)}(r(i,j)-k),\qquad
              M_2(k)=1-\frac{2}{Nk(2N-3k-1)}\sum_i\sum_{j\in V_k(i)}(\hat r(i,j)-k),

    where :math:`U_k(i)` are the map neighbors of :math:`i` that are not its
    input-space neighbors (ranked :math:`r` in the input space) and
    :math:`V_k(i)` the input-space neighbors missing from the map (ranked
    :math:`\hat r` in the map). Low trustworthiness means false neighbors in
    the display, low continuity means torn neighborhoods.

    ``k`` may be an int or a sequence; arrays are returned for sequences.
    """
    if Q is None:
        Q = coranking_matrix(X_high, Y, precomputed=precomputed)
    N = Q.shape[0] + 1
    ks = np.atleast_1d(k).astype(int)
    ranks = np.arange(1, N)
    T, C = [], []
    for kk in ks:
        norm = 2.0 / (N * kk * (2 * N - 3 * kk - 1))
        # trust: high rank h > k, low rank l <= k  -> penalty (h - k)
        t = ((ranks[kk:, None] - kk) * Q[kk:, :kk]).sum()
        c = ((ranks[None, kk:] - kk) * Q[:kk, kk:]).sum()
        T.append(1 - norm * t)
        C.append(1 - norm * c)
    T, C = np.array(T), np.array(C)
    if np.ndim(k) == 0:
        return float(T[0]), float(C[0])
    return T, C


def qnx_curve(X_high=None, Y=None, *, precomputed: bool = False, Q=None) -> np.ndarray:
    r""":math:`Q_{NX}(K)=\frac{1}{KN}\sum_{h,l\le K}Q_{hl}`, the average overlap of the K-ary neighborhoods, :math:`K=1..N-2`."""
    if Q is None:
        Q = coranking_matrix(X_high, Y, precomputed=precomputed)
    N = Q.shape[0] + 1
    cs = np.cumsum(np.cumsum(Q, 0), 1)
    K = np.arange(1, N - 1)
    return np.diag(cs)[: N - 2] / (K * N)


def rnx_curve(X_high=None, Y=None, *, precomputed: bool = False, Q=None) -> np.ndarray:
    r""":math:`R_{NX}(K)=\frac{(N-1)Q_{NX}(K)-K}{N-1-K}`: neighborhood preservation rescaled so that a random map scores 0."""
    q = qnx_curve(X_high, Y, precomputed=precomputed, Q=Q)
    N = len(q) + 2
    K = np.arange(1, N - 1)
    return ((N - 1) * q - K) / (N - 1 - K)


def lcmc_curve(X_high=None, Y=None, *, precomputed: bool = False, Q=None) -> np.ndarray:
    r"""Local continuity meta-criterion :math:`\mathrm{LCMC}(K)=Q_{NX}(K)-K/(N-1)` (Chen and Buja 2009)."""
    q = qnx_curve(X_high, Y, precomputed=precomputed, Q=Q)
    N = len(q) + 2
    return q - np.arange(1, N - 1) / (N - 1)


def auc_rnx(X_high=None, Y=None, *, precomputed: bool = False, Q=None) -> float:
    r"""Area under the :math:`R_{NX}(K)` curve with logarithmic K axis, :math:`\sum_K R_{NX}(K)/K\,/\sum_K 1/K`.

    A single number in :math:`[0,1]` that weighs small neighborhoods more and
    is the most common summary in recent comparisons of embeddings.
    """
    r = rnx_curve(X_high, Y, precomputed=precomputed, Q=Q)
    K = np.arange(1, len(r) + 1)
    return float((r / K).sum() / (1.0 / K).sum())


def mapping_quality(X_high, Y, *, k=(5, 10, 20), precomputed: bool = False) -> dict:
    """All distance- and neighborhood-preservation measures of a map in one dictionary."""
    Dh = _dist(X_high, precomputed)
    Q = coranking_matrix(Dh, Y, precomputed=True)
    T, C = trustworthiness_continuity(None, None, list(k), Q=Q)
    out = {
        "sammon_stress": sammon_stress(Dh, Y, precomputed=True),
        "mds_stress": mds_stress(Dh, Y, precomputed=True),
        "residual_variance": residual_variance(Dh, Y, precomputed=True),
        "auc_rnx": auc_rnx(Q=Q),
    }
    for kk, t, c in zip(k, T, C):
        out[f"trustworthiness@{kk}"] = float(t)
        out[f"continuity@{kk}"] = float(c)
    return out


def topographic_error(X, nodes, map_adjacency) -> float:
    r"""Share of samples whose two nearest nodes are not adjacent in the map graph (Kiviluoto 1996). 0 is perfect."""
    X = as_data(X)
    W = as_data(nodes)
    A = np.asarray(map_adjacency.toarray() if hasattr(map_adjacency, "toarray") else map_adjacency) > 0
    d2 = ((X[:, None, :] - W[None]) ** 2).sum(-1)
    two = np.argsort(d2, axis=1)[:, :2]
    return float(np.mean(~A[two[:, 0], two[:, 1]]))


def topographic_product(nodes, positions) -> float:
    r"""Topographic product of Bauer and Pawelzik (1992) between node vectors and their map positions.

    :math:`P=\frac{1}{n(n-1)}\sum_j\sum_{k=1}^{n-1}\log P_3(j,k)`. Values near
    0 indicate a map dimension that matches the data; negative values a map
    that is too small (folded), positive values one that is too large.
    """
    W = as_data(nodes)
    Z = as_data(positions)
    n = len(W)
    DV = pairwise_distances(W) + np.eye(n)
    DA = pairwise_distances(Z) + np.eye(n)
    nV = np.argsort(DV + np.diag(np.full(n, -np.inf)), axis=1)[:, 1:]
    nA = np.argsort(DA + np.diag(np.full(n, -np.inf)), axis=1)[:, 1:]
    rows = np.arange(n)[:, None]
    q1 = np.log(np.maximum(DV[rows, nA], EPS) / np.maximum(DV[rows, nV], EPS))
    q2 = np.log(np.maximum(DA[rows, nA], EPS) / np.maximum(DA[rows, nV], EPS))
    cum = np.cumsum(q1 + q2, axis=1)
    k = np.arange(1, n)
    return float((cum / (2 * k)).sum() / (n * (n - 1)))
