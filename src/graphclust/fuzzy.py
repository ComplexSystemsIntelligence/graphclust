# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Gath--Geva fuzzy maximum likelihood clustering, used to give MST clusters a Gaussian description.

The implementation follows the conventions of the companion package
``fuzzyclust`` (same symbols, memberships stored as an
``(n_samples, n_clusters)`` matrix) but is self-contained, so that
graphclust has no dependency on it.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_is_fitted

from ._utils import EPS, as_data, check_random_state

__all__ = ["GathGeva", "fuzzy_covariances", "fuzzy_hypervolume", "labels_to_membership"]


def labels_to_membership(labels, n_clusters=None) -> np.ndarray:
    """Crisp labels to a 0/1 membership matrix of shape (n_samples, n_clusters)."""
    labels = np.asarray(labels, dtype=int)
    c = int(n_clusters or labels.max() + 1)
    U = np.zeros((len(labels), c))
    U[np.arange(len(labels)), labels] = 1.0
    return U


def fuzzy_covariances(X, U, m: float = 1.0):
    r"""Centers :math:`\mathbf{v}_i` and fuzzy covariance matrices

    .. math:: \mathbf{F}_i=\frac{\sum_k\mu_{ik}^m(\mathbf{x}_k-\mathbf{v}_i)(\mathbf{x}_k-\mathbf{v}_i)^T}{\sum_k\mu_{ik}^m}.

    With a crisp partition (``U`` from :func:`labels_to_membership`) and
    ``m = 1`` these are the cluster means and (biased) covariance matrices.
    """
    X = as_data(X)
    Um = np.asarray(U, dtype=float) ** m
    s = Um.sum(0) + EPS
    V = (Um.T @ X) / s[:, None]
    F = np.empty((U.shape[1], X.shape[1], X.shape[1]))
    for i in range(U.shape[1]):
        R = X - V[i]
        F[i] = (Um[:, i, None] * R).T @ R / s[i]
    return V, F


def fuzzy_hypervolume(X, U, m: float = 1.0, *, per_cluster: bool = False):
    r"""Fuzzy hypervolume :math:`\mathrm{FHV}=\sum_i\sqrt{\det\mathbf{F}_i}` (Gath and Geva 1989); smaller is better."""
    _, F = fuzzy_covariances(X, U, m)
    vol = np.sqrt(np.maximum([np.linalg.det(Fi) for Fi in F], 0.0))
    return vol if per_cluster else float(vol.sum())


class GathGeva(ClusterMixin, BaseEstimator):
    r"""Gath--Geva (fuzzy maximum likelihood estimates) clustering.

    The distance of sample :math:`k` from cluster :math:`i` is inversely
    proportional to the Gaussian likelihood,

    .. math:: D^2_{ik}=\frac{\sqrt{\det\mathbf{F}_i}}{\alpha_i}\exp\!\Big(\tfrac12
              (\mathbf{x}_k-\mathbf{v}_i)^T\mathbf{F}_i^{-1}(\mathbf{x}_k-\mathbf{v}_i)\Big),

    with prior :math:`\alpha_i=\frac1N\sum_k\mu_{ik}`, and the memberships are
    :math:`\mu_{ik}=1/\sum_j(D_{ik}/D_{jk})^{2/(m-1)}` (all evaluated in the log
    domain). GG is very sensitive to its initial partition, which is why the
    hybrid MST algorithm supplies one.

    Parameters
    ----------
    n_clusters : int, default=3
    m : float, default=2.0
    tol : float, default=1e-4
        Stop when the largest membership change is below ``tol``.
    max_iter : int, default=100
    init : ndarray (n_samples, n_clusters) or "random", default="random"
        Initial membership matrix (rows are normalized).
    reg : float, default=1e-6
        Ridge added to the covariance matrices (relative to their trace).
    random_state : int, RandomState or None
    """

    def __init__(self, n_clusters=3, *, m=2.0, tol=1e-4, max_iter=100, init="random", reg=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.tol = tol
        self.max_iter = max_iter
        self.init = init
        self.reg = reg
        self.random_state = random_state

    def _log_d2(self, X):
        N, D = X.shape
        out = np.empty((N, self.n_clusters_))
        for i in range(self.n_clusters_):
            Fi = self.covariances_[i]
            sign, logdet = np.linalg.slogdet(Fi)
            R = X - self.cluster_centers_[i]
            maha = np.einsum("kd,de,ke->k", R, np.linalg.inv(Fi), R)
            out[:, i] = 0.5 * logdet - np.log(self.priors_[i]) + 0.5 * maha
        return out

    def _memberships(self, logd2):
        expo = 1.0 / (self.m - 1.0) if self.m > 1 else 1.0
        z = -expo * logd2
        return np.exp(z - logsumexp(z, axis=1, keepdims=True))

    def _m_step(self, X, U):
        V, F = fuzzy_covariances(X, U, self.m)
        D = X.shape[1]
        for i in range(len(F)):
            F[i] += (self.reg * max(np.trace(F[i]) / D, EPS) + EPS) * np.eye(D)
        self.cluster_centers_ = V
        self.covariances_ = F
        self.priors_ = np.maximum(U.mean(0), EPS)

    def fit(self, X, y=None):
        X = as_data(X)
        N = len(X)
        if isinstance(self.init, np.ndarray):
            U = np.array(self.init, dtype=float)
            if U.shape != (N, self.n_clusters):
                raise ValueError("init must be a membership matrix of shape (n_samples, n_clusters)")
        else:
            rng = check_random_state(self.random_state)
            U = rng.random_sample((N, self.n_clusters))
        U = U / U.sum(1, keepdims=True)
        self.n_clusters_ = self.n_clusters
        it = 0
        for it in range(1, self.max_iter + 1):  # noqa: B007
            self._m_step(X, U)
            U_new = self._memberships(self._log_d2(X))
            delta = np.abs(U_new - U).max()
            U = U_new
            if delta < self.tol:
                break
        self._m_step(X, U)
        self.membership_ = U
        self.labels_ = U.argmax(1)
        self.n_iter_ = it
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "membership_")
        return self._memberships(self._log_d2(as_data(X)))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
