# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Vector quantization and topology learning.

The estimators of this module replace the :math:`N` samples by
:math:`n\ll N` representatives (codebook vectors, nodes, neurons)
:math:`\mathbf{w}_1,\dots,\mathbf{w}_n` and, except for :class:`LBG`, also
learn a graph over them that reflects the topology of the data. They share
one interface (:class:`BaseTopologyLearner`):

``fit(X)`` sets
    ``nodes_`` (n, D) representatives, ``adjacency_`` symmetric sparse graph
    weighted by the Euclidean edge lengths, ``labels_`` index of the nearest
    node of every training sample, ``n_nodes_``, ``n_edges_``.

Fitted learners provide ``predict(X)``, ``transform(X)``,
``quantization_error(X)`` and ``graph_distances()``.

All the incremental algorithms draw one sample per iteration, so their
results depend on ``random_state``; the parameter schedules use
:func:`graphclust._utils.decay`.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._utils import as_data, check_random_state, decay, sq_distances
from .graphs import competitive_hebbian_graph, geodesic_distances

__all__ = [
    "BaseTopologyLearner",
    "DynamicTopologyRepresentingNetwork",
    "GrowWhenRequired",
    "GrowingNeuralGas",
    "LBG",
    "NeuralGas",
    "TopologyRepresentingNetwork",
    "WeightedIncrementalNetwork",
]


class BaseTopologyLearner(ClusterMixin, TransformerMixin, BaseEstimator):
    """Common interface of the vector quantizers and topology learners."""

    # ----------------------------------------------------------------- finishing
    def _finish(self, X, W, C=None):
        W = np.asarray(W, dtype=float)
        n = len(W)
        if C is None:
            C = np.zeros((n, n), bool)
        C = np.asarray(C, bool)
        C = C | C.T
        np.fill_diagonal(C, False)
        i, j = np.nonzero(np.triu(C, 1))
        w = np.maximum(np.linalg.norm(W[i] - W[j], axis=1), 1e-12)
        self.nodes_ = W
        self.adjacency_ = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.n_nodes_ = n
        self.n_edges_ = int(len(i))
        self.labels_ = self.predict(X)
        self.n_features_in_ = X.shape[1]
        return self

    # ----------------------------------------------------------------- queries
    def transform(self, X):
        """Euclidean distances of the samples to every node, shape (n_samples, n_nodes)."""
        check_is_fitted(self, "nodes_")
        return np.sqrt(sq_distances(as_data(X), self.nodes_))

    def predict(self, X):
        """Index of the nearest node (best matching unit) of every sample."""
        check_is_fitted(self, "nodes_")
        return np.argmin(sq_distances(as_data(X), self.nodes_), axis=1)

    def quantization_error(self, X) -> float:
        r"""Mean squared distance of the samples to their nearest node, :math:`\frac1N\sum_k\min_i\|\mathbf{x}_k-\mathbf{w}_i\|^2`."""
        check_is_fitted(self, "nodes_")
        return float(sq_distances(as_data(X), self.nodes_).min(axis=1).mean())

    def graph_distances(self, connect: bool = True):
        """Geodesic distances between the nodes along ``adjacency_`` (components joined if ``connect``)."""
        check_is_fitted(self, "adjacency_")
        return geodesic_distances(self.adjacency_, points=self.nodes_, connect=connect)

    def _init_nodes(self, X, n, rng):
        if isinstance(self.init, np.ndarray):
            W = np.array(self.init, dtype=float)
            if W.shape != (n, X.shape[1]):
                raise ValueError(f"init must have shape {(n, X.shape[1])}, got {W.shape}")
            return W
        if self.init == "sample":
            return X[rng.choice(len(X), n, replace=len(X) < n)].copy()
        if self.init == "range":  # uniform in the bounding box (MATLAB toolbox)
            lo, hi = X.min(0), X.max(0)
            return lo + (hi - lo) * rng.random_sample((n, X.shape[1]))
        raise ValueError(f"unknown init {self.init!r}")


# =========================================================================== k-means family
class LBG(BaseTopologyLearner):
    r"""Linde--Buzo--Gray vector quantizer: k-means with codebook splitting.

    Starts from the centroid of the data, doubles the codebook by splitting
    every codevector :math:`\mathbf{w}\to\mathbf{w}(1\pm\delta)` and refines
    the doubled codebook with k-means (Lloyd) iterations, until ``n_nodes``
    codevectors exist (the last split adds only as many as needed). With
    ``graph=True`` the nodes are linked afterwards by competitive Hebbian
    learning (:func:`graphclust.graphs.competitive_hebbian_graph`).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(0).normal(size=(200, 2))
    >>> LBG(n_nodes=8, random_state=0).fit(X).nodes_.shape
    (8, 2)
    """

    def __init__(self, n_nodes=16, *, delta=1e-3, max_iter=100, tol=1e-6, graph=True, random_state=None):
        self.n_nodes = n_nodes
        self.delta = delta
        self.max_iter = max_iter
        self.tol = tol
        self.graph = graph
        self.random_state = random_state

    def _lloyd(self, X, W):
        prev = np.inf
        for _ in range(self.max_iter):
            lab = np.argmin(sq_distances(X, W), axis=1)
            for i in range(len(W)):
                m = lab == i
                if m.any():
                    W[i] = X[m].mean(0)
            J = sq_distances(X, W).min(1).sum()
            if prev - J <= self.tol * max(prev, 1e-300):
                break
            prev = J
        return W

    def fit(self, X, y=None):
        X = as_data(X)
        rng = check_random_state(self.random_state)
        W = X.mean(0, keepdims=True)
        while len(W) < self.n_nodes:
            k = min(len(W), self.n_nodes - len(W))
            # split the codevectors with the largest distortion first
            lab = np.argmin(sq_distances(X, W), axis=1)
            dist = np.bincount(lab, sq_distances(X, W).min(1), minlength=len(W))
            pick = np.argsort(-dist)[:k]
            jitter = self.delta * (np.abs(W[pick]) + 1e-3) * rng.choice([-1, 1], size=W[pick].shape)
            W = np.vstack([W, W[pick] + jitter])
            W[pick] -= jitter
            W = self._lloyd(X, W)
        C = competitive_hebbian_graph(X, W).toarray() > 0 if self.graph else None
        return self._finish(X, W, C)


# =========================================================================== neural gas family
class NeuralGas(BaseTopologyLearner):
    r"""Neural gas vector quantization (Martinetz and Schulten 1991).

    In each iteration a random sample :math:`\mathbf{x}` is drawn, the nodes
    are ranked by their distance to it (:math:`r_j=0` for the nearest) and all
    of them move towards the sample,

    .. math:: \mathbf{w}_j \leftarrow \mathbf{w}_j + \varepsilon(t)\,e^{-r_j/\lambda(t)}(\mathbf{x}-\mathbf{w}_j),

    with exponentially decreasing step size :math:`\varepsilon` and
    neighborhood range :math:`\lambda`. The rank-based soft competition makes
    neural gas far less sensitive to its initialization than k-means. Neural
    gas itself learns no graph; :class:`TopologyRepresentingNetwork` adds one.

    Parameters
    ----------
    n_nodes : int, default=50
    max_iter : int, optional
        Number of adaptation steps :math:`t_{\max}` (default ``200 * n_nodes``).
    eps : (float, float), default=(0.3, 0.05)
        Initial and final step size.
    lam : (float, float), optional
        Initial and final neighborhood range (default ``(0.2 * n_nodes, 0.01)``).
    init : {"range", "sample"} or ndarray, default="range"
    random_state : int, RandomState or None
    """

    def __init__(self, n_nodes=50, *, max_iter=None, eps=(0.3, 0.05), lam=None, init="range", random_state=None):
        self.n_nodes = n_nodes
        self.max_iter = max_iter
        self.eps = eps
        self.lam = lam
        self.init = init
        self.random_state = random_state

    def _schedule(self, n):
        t_max = int(self.max_iter or 200 * n)
        lam = self.lam if self.lam is not None else (0.2 * n, 0.01)
        return t_max, lam

    def _ng_step(self, W, x, t, t_max, lam):
        d2 = ((W - x) ** 2).sum(1)
        order = np.argsort(d2)
        rank = np.empty(len(W))
        rank[order] = np.arange(len(W))
        e = decay(self.eps[0], self.eps[1], t, t_max)
        la = decay(lam[0], lam[1], t, t_max)
        W += (e * np.exp(-rank / la))[:, None] * (x - W)
        return order

    def fit(self, X, y=None):
        X = as_data(X)
        rng = check_random_state(self.random_state)
        n = int(self.n_nodes)
        W = self._init_nodes(X, n, rng)
        t_max, lam = self._schedule(n)
        draws = rng.randint(len(X), size=t_max)
        for t in range(t_max):
            self._ng_step(W, X[draws[t]], t + 1, t_max, lam)
        return self._finish(X, W, None)


class TopologyRepresentingNetwork(NeuralGas):
    r"""Topology representing network (TRN; Martinetz and Schulten 1994).

    Neural gas adaptation combined with competitive Hebbian learning: after
    each step the nearest and second nearest node of the drawn sample are
    linked (or their link is refreshed, age 0), the ages of all other links of
    the winner grow by one, and links older than the lifetime
    :math:`T(t)` are removed. The resulting graph approximates the induced
    Delaunay triangulation of the nodes, i.e. it connects nodes whose Voronoi
    cells are adjacent *where data exist*.

    Parameters
    ----------
    prune : bool, default=True
        After training, delete the links that no sample supports any more
        (no sample has their two end points as nearest and second nearest
        node). This removes stale links created while the nodes were moving.
    lifetime : (float, float), optional
        Initial and final edge lifetime :math:`(T_i, T_f)`; default
        ``(0.1 * n_nodes, 0.5 * n_nodes)``: the lifetime grows, as recommended
        by Martinetz and Schulten, so that early links of the still moving nodes
        are forgotten quickly and the final links persist.
    The other parameters are those of :class:`NeuralGas`.

    Attributes
    ----------
    edge_strength_ : ndarray (n_nodes, n_nodes)
        Time-weighted count of refreshes of every edge (:math:`\sum t/t_{\max}`),
        useful to tell persistent from transient links.
    """

    def __init__(
        self,
        n_nodes=50,
        *,
        max_iter=None,
        eps=(0.3, 0.05),
        lam=None,
        lifetime=None,
        prune=True,
        init="range",
        random_state=None,
    ):
        super().__init__(n_nodes, max_iter=max_iter, eps=eps, lam=lam, init=init, random_state=random_state)
        self.lifetime = lifetime
        self.prune = prune

    def fit(self, X, y=None):
        X = as_data(X)
        rng = check_random_state(self.random_state)
        n = int(self.n_nodes)
        W = self._init_nodes(X, n, rng)
        t_max, lam = self._schedule(n)
        Ti, Tf = self.lifetime if self.lifetime is not None else (0.1 * n, 0.5 * n)
        C = np.zeros((n, n), bool)
        age = np.zeros((n, n))
        strength = np.zeros((n, n))
        draws = rng.randint(len(X), size=t_max)
        for t in range(1, t_max + 1):
            order = self._ng_step(W, X[draws[t - 1]], t, t_max, lam)
            a, b = order[0], order[1]
            C[a, b] = C[b, a] = True
            age[a, b] = age[b, a] = 0.0
            strength[a, b] += t / t_max
            strength[b, a] = strength[a, b]
            nb = C[a]
            age[a, nb] += 1.0
            age[nb, a] = age[a, nb]
            T = decay(Ti, Tf, t, t_max)
            old = nb & (age[a] > T)
            C[a, old] = C[old, a] = False
            age[a, old] = age[old, a] = 0.0
        if self.prune:
            # keep only links that are still the first-second winner pair of some sample
            C &= competitive_hebbian_graph(X, W).toarray() > 0
        self.edge_strength_ = strength * C
        return self._finish(X, W, C)


# =========================================================================== growing networks
class _DynamicGraph:
    """Resizable node/edge store used by the growing networks."""

    def __init__(self, dim, cap=64):
        self.W = np.zeros((cap, dim))
        self.active = np.zeros(cap, bool)
        self.C = np.zeros((cap, cap), bool)
        self.age = np.zeros((cap, cap))
        self.err = np.zeros(cap)
        self.weight = np.zeros(cap)
        self.eweight = np.zeros((cap, cap))
        self.habit = np.ones(cap)

    def _grow(self):
        cap = len(self.active)
        new = 2 * cap
        for name in ("W",):
            A = getattr(self, name)
            B = np.zeros((new, A.shape[1]))
            B[:cap] = A
            setattr(self, name, B)
        for name, fill in (("active", False), ("err", 0.0), ("weight", 0.0), ("habit", 1.0)):
            A = getattr(self, name)
            B = np.full(new, fill, dtype=A.dtype)
            B[:cap] = A
            setattr(self, name, B)
        for name in ("C", "age", "eweight"):
            A = getattr(self, name)
            B = np.zeros((new, new), dtype=A.dtype)
            B[:cap, :cap] = A
            setattr(self, name, B)

    def add(self, w):
        free = np.flatnonzero(~self.active)
        if len(free) == 0:
            self._grow()
            free = np.flatnonzero(~self.active)
        i = free[0]
        self.W[i] = w
        self.active[i] = True
        self.C[i, :] = self.C[:, i] = False
        self.age[i, :] = self.age[:, i] = 0.0
        self.eweight[i, :] = self.eweight[:, i] = 0.0
        self.err[i] = 0.0
        self.weight[i] = 0.0
        self.habit[i] = 1.0
        return i

    def connect(self, a, b):
        self.C[a, b] = self.C[b, a] = True
        self.age[a, b] = self.age[b, a] = 0.0

    def disconnect(self, a, b):
        self.C[a, b] = self.C[b, a] = False
        self.age[a, b] = self.age[b, a] = 0.0
        self.eweight[a, b] = self.eweight[b, a] = 0.0

    def nearest(self, x, k=2):
        idx = np.flatnonzero(self.active)
        d2 = ((self.W[idx] - x) ** 2).sum(1)
        o = np.argsort(d2)[:k]
        return idx[o], d2[o]

    def remove_old_edges(self, a, T):
        old = self.C[a] & (self.age[a] > T)
        for b in np.flatnonzero(old):
            self.disconnect(a, b)

    def remove_all_old_edges(self, T):
        old = self.C & (self.age > T)
        self.C[old] = False
        self.age[old] = 0.0
        self.eweight[old] = 0.0

    def remove_isolated(self, keep_min=2):
        iso = self.active & ~self.C.any(1)
        if self.active.sum() - iso.sum() >= keep_min:
            self.active[iso] = False

    def export(self):
        idx = np.flatnonzero(self.active)
        return idx, self.W[idx].copy(), self.C[np.ix_(idx, idx)].copy()


class GrowingNeuralGas(BaseTopologyLearner):
    r"""Growing neural gas (GNG; Fritzke 1995).

    Starts with two nodes and grows: the winner :math:`s_1` of each drawn
    sample accumulates the squared error, moves towards the sample with step
    :math:`\varepsilon_b`, its graph neighbors with :math:`\varepsilon_n`;
    :math:`s_1` and the second nearest node :math:`s_2` are linked
    (age 0), edges older than ``max_age`` are deleted together with the nodes
    left isolated, and every ``lambda_`` steps a new node is inserted halfway
    between the node :math:`q` with the largest error and its neighbor
    :math:`f` with the largest error. Errors decay by ``alpha`` at insertion and
    by ``d`` in every step. Training stops after ``max_iter`` steps or when
    ``max_nodes`` is reached.
    """

    def __init__(
        self,
        max_nodes=100,
        *,
        max_iter=None,
        eps_b=0.05,
        eps_n=0.006,
        max_age=50,
        lambda_=100,
        alpha=0.5,
        d=0.995,
        init="sample",
        random_state=None,
    ):
        self.max_nodes = max_nodes
        self.max_iter = max_iter
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.max_age = max_age
        self.lambda_ = lambda_
        self.alpha = alpha
        self.d = d
        self.init = init
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        rng = check_random_state(self.random_state)
        G = _DynamicGraph(X.shape[1])
        for w in self._init_nodes(X, 2, rng):
            G.add(w)
        t_max = int(self.max_iter or self.lambda_ * self.max_nodes * 2)
        draws = rng.randint(len(X), size=t_max)
        for t in range(1, t_max + 1):
            x = X[draws[t - 1]]
            (s1, s2), d2 = G.nearest(x, 2)
            nb = G.C[s1]
            G.age[s1, nb] += 1
            G.age[nb, s1] = G.age[s1, nb]
            G.err[s1] += d2[0]
            G.W[s1] += self.eps_b * (x - G.W[s1])
            G.W[nb] += self.eps_n * (x - G.W[nb])
            G.connect(s1, s2)
            G.remove_old_edges(s1, self.max_age)
            G.remove_isolated()
            if t % self.lambda_ == 0 and G.active.sum() < self.max_nodes:
                act = np.flatnonzero(G.active)
                q = act[np.argmax(G.err[act])]
                nbq = np.flatnonzero(G.C[q])
                if len(nbq):
                    f = nbq[np.argmax(G.err[nbq])]
                    r = G.add(0.5 * (G.W[q] + G.W[f]))
                    G.disconnect(q, f)
                    G.connect(q, r)
                    G.connect(f, r)
                    G.err[q] *= self.alpha
                    G.err[f] *= self.alpha
                    G.err[r] = G.err[q]
            G.err[G.active] *= self.d
        _, W, C = G.export()
        return self._finish(X, W, C)


class GrowWhenRequired(BaseTopologyLearner):
    r"""Grow when required network (GWR; Marsland, Shapiro and Nehmzow 2002).

    A node is inserted as soon as the winner represents the current sample
    poorly, not at fixed intervals: when the activity
    :math:`a=\exp(-\|\mathbf{x}-\mathbf{w}_{s_1}\|)` is below
    ``activity_threshold`` and the winner has already been trained (its
    habituation :math:`h_{s_1}` has dropped below ``habituation_threshold``),
    a new node is placed at :math:`(\mathbf{w}_{s_1}+\mathbf{x})/2` and linked
    to :math:`s_1` and :math:`s_2`. Otherwise the winner and its neighbors move
    towards the sample with steps proportional to their habituation, which
    decays towards zero with use. Edges age as in GNG. GWR reacts quickly to
    new regions of the input space, which makes it popular for streaming data
    and robotics.

    ``activity_threshold`` refers to data scaled to roughly unit range.
    """

    def __init__(
        self,
        *,
        activity_threshold=0.9,
        habituation_threshold=0.1,
        eps_b=0.1,
        eps_n=0.01,
        tau_b=0.3,
        tau_n=0.1,
        max_age=50,
        max_nodes=500,
        n_epochs=5,
        init="sample",
        random_state=None,
    ):
        self.activity_threshold = activity_threshold
        self.habituation_threshold = habituation_threshold
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.tau_b = tau_b
        self.tau_n = tau_n
        self.max_age = max_age
        self.max_nodes = max_nodes
        self.n_epochs = n_epochs
        self.init = init
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        rng = check_random_state(self.random_state)
        G = _DynamicGraph(X.shape[1])
        for w in self._init_nodes(X, 2, rng):
            G.add(w)
        kappa = 1.05
        for _ in range(int(self.n_epochs)):
            for k in rng.permutation(len(X)):
                x = X[k]
                (s1, s2), d2 = G.nearest(x, 2)
                G.connect(s1, s2)
                act = np.exp(-np.sqrt(d2[0]))
                if (
                    act < self.activity_threshold
                    and G.habit[s1] < self.habituation_threshold
                    and G.active.sum() < self.max_nodes
                ):
                    r = G.add(0.5 * (G.W[s1] + x))
                    G.disconnect(s1, s2)
                    G.connect(r, s1)
                    G.connect(r, s2)
                else:
                    nb = np.flatnonzero(G.C[s1])
                    G.W[s1] += self.eps_b * G.habit[s1] * (x - G.W[s1])
                    G.W[nb] += self.eps_n * G.habit[nb][:, None] * (x - G.W[nb])
                    # habituation dynamics (closed-form step of the ODE of the original paper)
                    G.habit[s1] += self.tau_b * kappa * (1.0 - G.habit[s1]) - self.tau_b
                    G.habit[nb] += self.tau_n * kappa * (1.0 - G.habit[nb]) - self.tau_n
                    G.habit[[s1, *nb]] = np.clip(G.habit[[s1, *nb]], 0.0, 1.0)
                nb = G.C[s1]
                G.age[s1, nb] += 1
                G.age[nb, s1] = G.age[s1, nb]
                G.remove_old_edges(s1, self.max_age)
                G.remove_isolated()
        _, W, C = G.export()
        return self._finish(X, W, C)


class DynamicTopologyRepresentingNetwork(BaseTopologyLearner):
    r"""Dynamic topology representing network (DTRN; Si, Lin and Vuong 2000).

    Grows from a single node by a vigilance test: if the winner
    :math:`\mathbf{w}_c` of the drawn sample is farther than the vigilance
    threshold :math:`\rho(t)`, the sample itself becomes a new node linked to
    the winner. Otherwise the winner and its graph neighbors move towards the
    sample with Gaussian-normalized steps

    .. math:: \Delta\mathbf{w}_i = \alpha(t)\,\frac{s_{ci}\,e^{-\beta\|\mathbf{x}-\mathbf{w}_i\|^2}}
              {\sum_j s_{cj}\,e^{-\beta\|\mathbf{x}-\mathbf{w}_j\|^2}}\,(\mathbf{x}-\mathbf{w}_i),

    (:math:`s_{ci}=1` for the winner and its neighbors) and the winner is linked
    to the second nearest node. Links of the winner older than ``max_age``
    are deleted and isolated nodes are removed. :math:`\rho` decays from
    ``rho[0]`` (default: mean standard deviation of the features) to
    ``rho[1]``; the annealing parameter :math:`\beta` grows by a factor 100.
    """

    def __init__(self, *, max_iter=1000, alpha=(0.05, 0.0005), rho=(None, 0.1), max_age=5, random_state=None):
        self.max_iter = max_iter
        self.alpha = alpha
        self.rho = rho
        self.max_age = max_age
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        rng = check_random_state(self.random_state)
        t_max = int(self.max_iter)
        rho_i = self.rho[0] if self.rho[0] is not None else float(X.std(0).mean())
        rho_f = self.rho[1]
        beta_i = 2.0 / decay(rho_i, rho_f, 1, t_max) ** 2
        G = _DynamicGraph(X.shape[1])
        G.add(X[rng.randint(len(X))])
        draws = rng.randint(len(X), size=t_max)
        for t in range(1, t_max + 1):
            x = X[draws[t - 1]]
            near, d2 = G.nearest(x, 2)
            c = near[0]
            rho = decay(rho_i, rho_f, t, t_max)
            a = decay(self.alpha[0], self.alpha[1], t, t_max)
            beta = decay(beta_i, 100 * beta_i, t, t_max)
            if np.sqrt(d2[0]) < rho:
                grp = np.r_[c, np.flatnonzero(G.C[c])]
                g = np.exp(-beta * ((x - G.W[grp]) ** 2).sum(1))
                s = g.sum()
                if s > 0:
                    G.W[grp] += (a * g / s)[:, None] * (x - G.W[grp])
                if len(near) > 1:
                    G.connect(c, near[1])
            else:
                r = G.add(x.copy())
                G.connect(r, c)
            nb = G.C[c]
            G.age[c, nb] += 1
            G.age[nb, c] = G.age[c, nb]
            G.remove_old_edges(c, self.max_age)
            if G.active.sum() > 1:
                G.remove_isolated(keep_min=1)
        _, W, C = G.export()
        return self._finish(X, W, C)


class WeightedIncrementalNetwork(BaseTopologyLearner):
    r"""Weighted incremental neural network (WINN; Muhammed 2004).

    A growing network in the spirit of GNG that also estimates local
    densities: every drawn sample increments the weight of its ``n_winners``
    nearest nodes and the weight of the edges between the winner and the other
    winners, so that node and edge weights become proportional to the local
    data density. Nodes are inserted every ``lambda_`` signals between the
    node of largest error and its neighbor of largest error (the new node
    inherits the averaged node weight and the old edge weight). The original
    paper proposes ``max_age = N / 10``; much smaller values (3--10) remove
    spurious links on curved manifolds.

    Attributes
    ----------
    node_weights_ : ndarray (n_nodes,)
    edge_weights_ : ndarray (n_nodes, n_nodes)
    """

    def __init__(
        self,
        n_nodes=100,
        *,
        n_signals=None,
        n_winners=2,
        eps_b=0.05,
        eps_n=0.0006,
        alpha=0.5,
        d=0.9995,
        max_age=None,
        init="sample",
        random_state=None,
    ):
        self.n_nodes = n_nodes
        self.n_signals = n_signals
        self.n_winners = n_winners
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.alpha = alpha
        self.d = d
        self.max_age = max_age
        self.init = init
        self.random_state = random_state

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        rng = check_random_state(self.random_state)
        N = len(X)
        n_sig = int(self.n_signals or 50 * N)
        lam = max(1, n_sig // int(self.n_nodes))
        max_age = self.max_age if self.max_age is not None else N / 10
        G = _DynamicGraph(X.shape[1])
        a0, b0 = (G.add(w) for w in self._init_nodes(X, 2, rng))
        G.connect(a0, b0)
        draws = rng.randint(N, size=n_sig)
        for t in range(1, n_sig + 1):
            x = X[draws[t - 1]]
            win, d2 = G.nearest(x, int(self.n_winners))
            s1 = win[0]
            G.weight[win] += 1
            nb = G.C[s1]
            G.age[s1, nb] += 1
            G.age[nb, s1] = G.age[s1, nb]
            G.err[s1] += d2[0]
            G.W[s1] += self.eps_b * (x - G.W[s1])
            G.W[nb] += self.eps_n * (x - G.W[nb])
            for o in win[1:]:
                G.connect(s1, o)
                G.eweight[s1, o] += 1
                G.eweight[o, s1] = G.eweight[s1, o]
            G.remove_all_old_edges(max_age)
            G.remove_isolated()
            if t % lam == 0 and G.active.sum() < self.n_nodes:
                act = np.flatnonzero(G.active)
                q = act[np.argmax(G.err[act])]
                nbq = np.flatnonzero(G.C[q])
                if len(nbq):
                    f = nbq[np.argmax(G.err[nbq])]
                    ew = G.eweight[q, f]
                    r = G.add(0.5 * (G.W[q] + G.W[f]))
                    G.weight[r] = 0.5 * (G.weight[q] + G.weight[f])
                    G.disconnect(q, f)
                    for o in (q, f):
                        G.connect(r, o)
                        G.eweight[r, o] = G.eweight[o, r] = ew
                    G.err[q] *= self.alpha
                    G.err[f] *= self.alpha
                    G.err[r] = G.err[q]
            G.err[G.active] *= self.d
        idx, W, C = G.export()
        self.node_weights_ = G.weight[idx].copy()
        self.edge_weights_ = G.eweight[np.ix_(idx, idx)] * C
        return self._finish(X, W, C)
