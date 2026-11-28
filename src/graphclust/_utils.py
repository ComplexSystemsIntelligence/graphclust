# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
"""Small numerical helpers shared by all modules (not part of the public API)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.utils import check_array, check_random_state

EPS = np.finfo(float).eps

__all__ = [
    "EPS",
    "as_data",
    "check_random_state",
    "decay",
    "minmax_scale",
    "pairwise_distances",
    "sq_distances",
    "ranks_from_distances",
]


def as_data(X, *, min_samples: int = 1, name: str = "X") -> np.ndarray:
    """Validate a data matrix and return it as a C-contiguous float array."""
    X = check_array(X, dtype=float, ensure_min_samples=min_samples, input_name=name)
    return np.ascontiguousarray(X)


def decay(initial: float, final: float, t: float, t_max: float) -> float:
    r"""Exponential schedule :math:`g(t) = g_i\,(g_f/g_i)^{t/t_{\max}}`.

    All the competitive learning algorithms of the package (neural gas,
    topology representing networks, OVI-NG, GNLP-NG, TRNMap fine tuning, the
    self-organizing map) use this schedule for their step sizes, neighborhood
    ranges and edge lifetimes.

    Examples
    --------
    >>> round(decay(1.0, 0.01, 50, 100), 3)
    0.1
    """
    if initial == 0.0:
        return final
    return float(initial * (final / initial) ** (t / max(t_max, 1)))


def minmax_scale(X) -> np.ndarray:
    """Scale every feature to [0, 1] (constant features become 0)."""
    X = as_data(X)
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return (X - lo) / rng


def pairwise_distances(X, Y=None, metric: str = "euclidean") -> np.ndarray:
    """Dense matrix of pairwise distances (SciPy backend)."""
    X = np.asarray(X, dtype=float)
    if Y is None:
        return squareform(pdist(X, metric=metric))
    return cdist(X, np.asarray(Y, dtype=float), metric=metric)


def sq_distances(X, Y) -> np.ndarray:
    """Squared Euclidean distances between the rows of ``X`` and ``Y``."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    d2 = (X * X).sum(1)[:, None] - 2.0 * X @ Y.T + (Y * Y).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def ranks_from_distances(D: np.ndarray) -> np.ndarray:
    r"""Neighborhood ranks :math:`\rho_{ij}` from a distance matrix.

    ``R[i, j]`` is the rank of sample ``j`` among the neighbors of sample ``i``
    (the sample itself has rank 0, its nearest neighbor rank 1). Ties are
    broken by index, as in the co-ranking framework of Lee and Verleysen.
    """
    D = np.asarray(D, dtype=float)
    N = D.shape[0]
    order = np.argsort(D + np.diag(np.full(N, -np.inf)), axis=1, kind="stable")
    R = np.empty_like(order)
    rows = np.arange(N)[:, None]
    R[rows, order] = np.arange(N)[None, :]
    return R
