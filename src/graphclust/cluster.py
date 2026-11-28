# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Graph-based clustering.

Tree-based methods
    :class:`MSTClustering` (Zahn's inconsistent edges), :class:`HybridMSTGG`
    (Vathy-Fogarassy, Feil and Abonyi: hypervolume splitting plus Gath--Geva)
    and :class:`HDBSCANStar` (Campello, Moulavi and Sander: hierarchy of the
    mutual reachability MST with cluster stability).
Neighborhood-based methods
    :class:`JarvisPatrick`, :func:`fuzzy_neighborhood_similarity` and
    :class:`FuzzyNeighborhoodClustering` (Vathy-Fogarassy, Kiss and Abonyi),
    :class:`SharedNearestNeighborClustering` (Ertöz, Steinbach and Kumar) and
    :class:`DensityPeaks` (Rodriguez and Laio).
Global graph methods
    :class:`SpectralGraphClustering` (normalized cuts with self-tuning
    affinities) and :class:`GraphCommunityClustering` (modularity communities
    of a neighborhood graph: Louvain, Leiden, label propagation).

Every estimator follows scikit-learn: ``fit(X)`` sets ``labels_`` (``-1`` marks
noise where the method has such a notion) and ``fit_predict`` is available.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans

from ._utils import EPS, as_data, check_random_state, minmax_scale, pairwise_distances
from .fuzzy import GathGeva, labels_to_membership
from .graphs import edges_of, knn_indices, minimum_spanning_tree, shared_neighbor_counts, to_networkx

__all__ = [
    "DensityPeaks",
    "FuzzyNeighborhoodClustering",
    "GraphCommunityClustering",
    "HDBSCANStar",
    "HybridMSTGG",
    "JarvisPatrick",
    "MSTClustering",
    "SharedNearestNeighborClustering",
    "SpectralGraphClustering",
    "fuzzy_neighborhood_similarity",
    "jaccard_knn_graph",
]


# =========================================================================== tree helpers
def _components(n, edges):
    if len(edges) == 0:
        return np.arange(n)
    e = np.asarray(edges)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def _adjacency_lists(n, edges):
    adj = [[] for _ in range(n)]
    for idx, (a, b) in enumerate(edges):
        adj[a].append((b, idx))
        adj[b].append((a, idx))
    return adj


def _nearby_mean(adj, weights, a, b, eid, depth):
    """Mean length of the tree edges within ``depth`` steps of edge (a, b), the edge itself excluded."""
    seen = {eid}
    vals = []
    for start, block in ((a, b), (b, a)):
        frontier = [start]
        visited = {start, block}
        for _ in range(depth):
            nxt = []
            for u in frontier:
                for v, e in adj[u]:
                    if e in seen or v in visited:
                        continue
                    seen.add(e)
                    vals.append(weights[e])
                    visited.add(v)
                    nxt.append(v)
            frontier = nxt
    return float(np.mean(vals)) if vals else np.inf


# =========================================================================== Zahn
class MSTClustering(ClusterMixin, BaseEstimator):
    r"""Minimal spanning tree clustering with Zahn's inconsistent-edge criteria.

    The Euclidean MST of the data is built and edges are removed in order of
    decreasing length while they are *inconsistent*:

    * ``criterion="global"`` (Zahn's first criterion): the edge is longer than
      ``lambda_`` times the mean length of all tree edges;
    * ``criterion="local"`` (second criterion): the edge is longer than
      ``lambda_`` times the mean length of the tree edges within ``depth``
      steps of its end points, which also separates clusters of different
      density;
    * ``criterion="both"``: either of the two.

    If ``n_clusters`` is given, removal stops when that many components exist;
    with ``criterion=None`` the ``n_clusters - 1`` longest edges are removed,
    which reproduces single-linkage clustering.

    Attributes
    ----------
    mst_ : sparse matrix, the tree; ``removed_edges_`` : list of removed (i, j);
    labels_ : connected components after the removal.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.r_[np.random.default_rng(0).normal(0, .1, (30, 2)), np.random.default_rng(1).normal(3, .1, (30, 2))]
    >>> int(MSTClustering(lambda_=3, criterion="global").fit(X).labels_.max())
    1
    """

    def __init__(self, n_clusters=None, *, lambda_=2.0, criterion="both", depth=2, min_cluster_size=1):
        self.n_clusters = n_clusters
        self.lambda_ = lambda_
        self.criterion = criterion
        self.depth = depth
        self.min_cluster_size = min_cluster_size

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        N = len(X)
        T = minimum_spanning_tree(X)
        edges, w = edges_of(T)
        adj = _adjacency_lists(N, edges)
        mean_all = w.mean()
        order = np.argsort(-w)
        keep = np.ones(len(edges), bool)
        removed = []
        target = self.n_clusters or N
        for e in order:
            if len(removed) + 1 >= target:
                break
            a, b = edges[e]
            if self.criterion is None:
                incons = True
            else:
                g = w[e] > self.lambda_ * mean_all
                loc = w[e] > self.lambda_ * _nearby_mean(adj, w, a, b, e, self.depth)
                incons = {"global": g, "local": loc, "both": g or loc}[self.criterion]
            if not incons:
                continue
            keep[e] = False
            lab = _components(N, edges[keep])
            sizes = np.bincount(lab)
            if sizes.min() < self.min_cluster_size:
                keep[e] = True
                continue
            removed.append((int(a), int(b)))
        self.mst_ = T
        self.removed_edges_ = removed
        self.labels_ = _components(N, edges[keep])
        self.n_clusters_ = int(self.labels_.max() + 1)
        return self


# =========================================================================== hybrid MST-GG
def _split_volumes(X, nodes, edges_local, D):
    """For every edge of a tree (local indices), the hypervolumes of the two parts after cutting it.

    Uses subtree sums of x and x x^T so that all cuts cost O(n D^2) together.
    """
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for idx, (a, b) in enumerate(edges_local):
        adj[a].append((b, idx))
        adj[b].append((a, idx))
    parent = -np.ones(n, int)
    pedge = -np.ones(n, int)
    order = [0]
    seen = np.zeros(n, bool)
    seen[0] = True
    q = deque([0])
    while q:
        u = q.popleft()
        for v, e in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                pedge[v] = e
                order.append(v)
                q.append(v)
    Xs = X[nodes]
    cnt = np.ones(n)
    s1 = Xs.copy()
    s2 = np.einsum("ki,kj->kij", Xs, Xs)
    for v in reversed(order[1:]):
        p = parent[v]
        cnt[p] += cnt[v]
        s1[p] += s1[v]
        s2[p] += s2[v]
    tot_n, tot_1, tot_2 = cnt[0], s1[0], s2[0]

    def vol(nn, a1, a2):
        mu = a1 / nn[:, None]
        cov = a2 / nn[:, None, None] - np.einsum("ki,kj->kij", mu, mu)
        return np.sqrt(np.maximum(np.linalg.det(cov), 0.0))

    vs = np.array(order[1:])
    nA = cnt[vs]
    nB = tot_n - nA
    vA = vol(nA, s1[vs], s2[vs])
    vB = vol(nB, tot_1 - s1[vs], tot_2 - s2[vs])
    res = np.full((len(edges_local), 4), np.nan)
    res[pedge[vs]] = np.column_stack([vA, vB, nA, nB])
    return res


class HybridMSTGG(ClusterMixin, BaseEstimator):
    r"""Hybrid minimal spanning tree -- Gath--Geva clustering (Vathy-Fogarassy, Feil and Abonyi 2005).

    1. The data are scaled to the unit hypercube and their MST is built.
    2. The cluster (subtree) with the largest hypervolume
       :math:`V_i=\sqrt{\det\mathbf{F}_i}` is selected and split in two by

       * Zahn's global criterion (edge longer than ``lambda_`` times the mean
         edge of the subtree), else
       * Zahn's local criterion (edge longer than ``lambda_`` times the mean of
         the edges within ``depth`` steps), else
       * the hypervolume criterion: the edge whose removal minimizes the total
         fuzzy hypervolume :math:`\mathrm{FHV}=\sum_i V_i` of the partition.

       The volume criterion cuts chains and bends that no length criterion
       detects. Cuts that would leave fewer than ``min_cluster_size`` samples
       on either side are not considered.
    3. Step 2 is repeated until ``max_clusters`` clusters exist.
    4. With ``gath_geva=True`` the crisp partition initializes
       :class:`graphclust.fuzzy.GathGeva`, which returns memberships, centers
       and covariance matrices (a mixture of Gaussians).

    Attributes
    ----------
    tree_labels_ : crisp labels after the MST cutting
    labels_ : final labels (Gath--Geva argmax if used)
    membership_, cluster_centers_, covariances_ : from Gath--Geva
    split_history_ : list of dicts (cluster, edge, criterion, volumes)
    """

    def __init__(
        self,
        max_clusters=4,
        *,
        lambda_=2.0,
        depth=2,
        min_cluster_size=None,
        gath_geva=True,
        m=2.0,
        tol=1e-4,
        normalize=True,
    ):
        self.max_clusters = max_clusters
        self.lambda_ = lambda_
        self.depth = depth
        self.min_cluster_size = min_cluster_size
        self.gath_geva = gath_geva
        self.m = m
        self.tol = tol
        self.normalize = normalize

    def fit(self, X, y=None):
        X0 = as_data(X, min_samples=3)
        X = minmax_scale(X0) if self.normalize else X0
        N, D = X.shape
        mcs = int(self.min_cluster_size or D + 1)
        T = minimum_spanning_tree(X)
        edges, w = edges_of(T)
        keep = np.ones(len(edges), bool)
        labels = np.zeros(N, int)
        frozen = set()
        history = []
        while labels.max() + 1 < self.max_clusters:
            c = labels.max() + 1
            vols = np.array(
                [
                    np.sqrt(max(np.linalg.det(np.atleast_2d(np.cov(X[labels == i].T, bias=True))), 0.0))
                    if (labels == i).sum() > D
                    else 0.0
                    for i in range(c)
                ]
            )
            cand = [i for i in np.argsort(-vols) if i not in frozen and (labels == i).sum() >= 2 * mcs]
            if not cand:
                break
            done = False
            for ci in cand:
                nodes = np.flatnonzero(labels == ci)
                loc = -np.ones(N, int)
                loc[nodes] = np.arange(len(nodes))
                eidx = np.flatnonzero(keep & (labels[edges[:, 0]] == ci))
                el = loc[edges[eidx]]
                parts = _split_volumes(X, nodes, el, D)
                feasible = (parts[:, 2] >= mcs) & (parts[:, 3] >= mcs)
                if not feasible.any():
                    frozen.add(ci)
                    continue
                we = w[eidx]
                adj = _adjacency_lists(len(nodes), el)
                choice, crit = None, None
                g = feasible & (we > self.lambda_ * we.mean())
                if g.any():
                    choice, crit = np.flatnonzero(g)[np.argmax(we[g])], "global"
                else:
                    locm = np.array([_nearby_mean(adj, we, a, b, k, self.depth) for k, (a, b) in enumerate(el)])
                    lmask = feasible & (we > self.lambda_ * locm)
                    if lmask.any():
                        choice, crit = np.flatnonzero(lmask)[np.argmax(we[lmask])], "local"
                    else:
                        tot = np.where(feasible, parts[:, 0] + parts[:, 1], np.inf)
                        choice, crit = int(np.argmin(tot)), "volume"
                e = eidx[choice]
                keep[e] = False
                new = _components(N, edges[keep])
                # keep existing label numbers; the split-off part gets a new label
                part = new[edges[e, 1]]
                moved = (labels == ci) & (new == part)
                labels[moved] = c
                history.append(
                    {
                        "cluster": int(ci),
                        "new_cluster": int(c),
                        "edge": tuple(int(v) for v in edges[e]),
                        "length": float(w[e]),
                        "criterion": crit,
                        "volumes": (float(parts[choice, 0]), float(parts[choice, 1])),
                    }
                )
                done = True
                break
            if not done:
                break
        self.mst_ = T
        self.tree_labels_ = labels.copy()
        self.split_history_ = history
        self.n_clusters_ = int(labels.max() + 1)
        if self.gath_geva and self.n_clusters_ > 1:
            gg = GathGeva(self.n_clusters_, m=self.m, tol=self.tol, init=labels_to_membership(labels)).fit(X)
            self.membership_ = gg.membership_
            self.cluster_centers_ = gg.cluster_centers_
            self.covariances_ = gg.covariances_
            self.priors_ = gg.priors_
            self.gath_geva_ = gg
            self.labels_ = gg.labels_
        else:
            self.membership_ = labels_to_membership(labels)
            self.labels_ = labels
        self.n_features_in_ = D
        return self


# =========================================================================== HDBSCAN*
def _mst_linkage(n, edges, w):
    """Single-linkage merge matrix (SciPy format) from the edges of a spanning tree."""
    order = np.argsort(w, kind="stable")
    parent = np.arange(2 * n - 1)
    size = np.ones(2 * n - 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    Z = np.zeros((n - 1, 4))
    nxt = n
    for r, e in enumerate(order):
        a, b = find(edges[e, 0]), find(edges[e, 1])
        Z[r] = [a, b, w[e], size[a] + size[b]]
        parent[a] = parent[b] = nxt
        size[nxt] = size[a] + size[b]
        nxt += 1
    return Z


def _condense(Z, n, mcs):
    root = 2 * n - 2
    relabel = {root: n}
    next_label = n + 1
    rows = []
    ignore = set()

    def size(node):
        return 1 if node < n else int(Z[node - n, 3])

    def leaves(node):
        out, st = [], [node]
        while st:
            u = st.pop()
            if u < n:
                out.append(u)
            else:
                ignore.add(u)
                st.extend([int(Z[u - n, 0]), int(Z[u - n, 1])])
        return out

    q = deque([root])
    while q:
        node = q.popleft()
        if node < n or node in ignore:
            continue
        a, b, dist = int(Z[node - n, 0]), int(Z[node - n, 1]), Z[node - n, 2]
        lam = 1.0 / dist if dist > 0 else np.inf
        sa, sb = size(a), size(b)
        p = relabel[node]
        if sa >= mcs and sb >= mcs:
            for ch, s in ((a, sa), (b, sb)):
                relabel[ch] = next_label
                rows.append((p, next_label, lam, s))
                next_label += 1
                q.append(ch)
        elif sa < mcs and sb < mcs:
            for ch in (a, b):
                for leaf in leaves(ch):
                    rows.append((p, leaf, lam, 1))
        else:
            big, small = (a, b) if sa >= mcs else (b, a)
            relabel[big] = p
            q.append(big)
            for leaf in leaves(small):
                rows.append((p, leaf, lam, 1))
    return np.array(rows, dtype=[("parent", int), ("child", int), ("lam", float), ("size", int)])


class HDBSCANStar(ClusterMixin, BaseEstimator):
    r"""HDBSCAN* (Campello, Moulavi and Sander 2013; 2015): density clustering from a spanning tree.

    The core distance of a sample is the distance of its ``min_samples``-th
    nearest neighbor (the sample itself counted), the mutual reachability
    distance is :math:`d_{mr}(a,b)=\max\{c(a),c(b),d(a,b)\}`, and the MST of
    the complete mutual reachability graph encodes the whole single-linkage
    hierarchy of density levels. The hierarchy is condensed (splits that cut
    off fewer than ``min_cluster_size`` samples are treated as samples leaving
    a cluster) and the clusters with the largest total *stability*
    :math:`\sum_{x}(\lambda_x-\lambda_{\mathrm{birth}})` are selected (excess of
    mass). Samples outside the selected clusters are noise (label ``-1``).

    HDBSCAN* is the density-based heir of the MST clustering of Zahn: the
    tree is the same object, but the edge weights are density-corrected and
    the cut is chosen by stability instead of a length threshold.

    Attributes
    ----------
    labels_, probabilities_ (membership strength in [0, 1]), core_distances_,
    mst_ (mutual reachability tree), condensed_tree_ (structured array),
    cluster_persistence_ (stability of the selected clusters).
    """

    def __init__(self, min_cluster_size=5, *, min_samples=None, allow_single_cluster=False):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.allow_single_cluster = allow_single_cluster

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        N = len(X)
        ms = int(self.min_samples or self.min_cluster_size)
        D = pairwise_distances(X)
        core = np.sort(D, axis=1)[:, min(ms, N) - 1]
        M = np.maximum(D, np.maximum(core[:, None], core[None, :]))
        np.fill_diagonal(M, 0.0)
        M[M == 0] = 1e-12
        np.fill_diagonal(M, 0.0)
        T = minimum_spanning_tree(graph=csr_matrix(np.triu(M)))
        edges, w = edges_of(T)
        Z = _mst_linkage(N, edges, w)
        ct = _condense(Z, N, int(self.min_cluster_size))
        clusters = np.unique(ct["parent"])
        root = N
        birth = {root: 0.0}
        for r in ct[ct["size"] > 1]:
            birth[int(r["child"])] = float(r["lam"])
        stab = {int(c): 0.0 for c in clusters}
        for c in ct[ct["size"] > 1]["child"]:
            stab.setdefault(int(c), 0.0)
        for r in ct:
            lam = r["lam"] if np.isfinite(r["lam"]) else 0.0
            stab[int(r["parent"])] += (lam - birth[int(r["parent"])]) * r["size"]
        children = {}
        for r in ct[ct["size"] > 1]:
            children.setdefault(int(r["parent"]), []).append(int(r["child"]))
        nodes = sorted(stab, reverse=True)
        if not self.allow_single_cluster:
            nodes = [c for c in nodes if c != root]
        selected = {c: True for c in nodes}

        def descendants(c):
            out, st = [], list(children.get(c, []))
            while st:
                u = st.pop()
                out.append(u)
                st.extend(children.get(u, []))
            return out

        for c in nodes:
            sub = sum(stab[ch] for ch in children.get(c, []))
            if children.get(c) and sub > stab[c]:
                selected[c] = False
                stab[c] = sub
            else:
                for d in descendants(c):
                    selected[d] = False
        chosen = sorted(c for c, s in selected.items() if s)
        if self.allow_single_cluster and len(chosen) > 1 and root in chosen:
            chosen.remove(root)
        up = {int(r["child"]): int(r["parent"]) for r in ct[ct["size"] > 1]}
        label_of = {c: i for i, c in enumerate(chosen)}

        def owner(c):
            while c not in label_of and c in up:
                c = up[c]
            return label_of.get(c, -1)

        labels = -np.ones(N, int)
        prob = np.zeros(N)
        maxlam = {}
        leaf_rows = ct[ct["size"] == 1]
        for r in leaf_rows:
            lab = owner(int(r["parent"]))
            labels[r["child"]] = lab
        for r in leaf_rows:
            lab = labels[r["child"]]
            if lab >= 0:
                lam = r["lam"] if np.isfinite(r["lam"]) else 0.0
                maxlam[lab] = max(maxlam.get(lab, 0.0), lam)
        for r in leaf_rows:
            lab = labels[r["child"]]
            if lab >= 0:
                lam = r["lam"] if np.isfinite(r["lam"]) else maxlam[lab]
                prob[r["child"]] = min(lam, maxlam[lab]) / maxlam[lab] if maxlam[lab] > 0 else 1.0
        self.labels_ = labels
        self.probabilities_ = prob
        self.core_distances_ = core
        self.mst_ = T
        self.single_linkage_tree_ = Z
        self.condensed_tree_ = ct
        self.cluster_persistence_ = np.array([stab[c] for c in chosen])
        self.n_clusters_ = len(chosen)
        return self


# =========================================================================== neighborhood similarity
def fuzzy_neighborhood_similarity(X, k=6, r_max=3, alpha=0.2) -> np.ndarray:
    r"""Transitive fuzzy neighborhood similarity (Vathy-Fogarassy, Kiss and Abonyi 2007).

    With :math:`A_i^{(r)}` the :math:`r`-order neighborhood of sample
    :math:`i` (its :math:`k` nearest neighbors and itself for :math:`r=1`; the
    union of the neighborhoods of all members of :math:`A_i^{(r-1)}`
    otherwise), the similarity is the first-order filtered sequence of Jaccard
    indices

    .. math:: s_{ij}^{(r)} = (1-\alpha)\,s_{ij}^{(r-1)} + \alpha\,
              \frac{|A_i^{(r)}\cap A_j^{(r)}|}{|A_i^{(r)}\cup A_j^{(r)}|},
              \qquad s_{ij}^{(0)}=0,\; r=1,\dots,r_{\max}.

    For :math:`r_{\max}=1,\ \alpha=1` it is the Jaccard index of the
    neighbor sets, :math:`m_{ij}/(2(k+1)-m_{ij})`, a fuzzification of the
    Jarvis--Patrick threshold; the same quantity later became the edge weight
    of PhenoGraph-type community detection. The result is a dense symmetric
    matrix with ones on the diagonal; :math:`1-\mathbf{S}` is a dissimilarity
    usable by hierarchical clustering, MDS or VAT.

    Examples
    --------
    >>> import numpy as np
    >>> S = fuzzy_neighborhood_similarity(np.random.default_rng(0).normal(size=(40, 2)), k=5)
    >>> S.shape, bool(np.allclose(S, S.T))
    ((40, 40), True)
    """
    idx, _ = knn_indices(X, k)
    N = idx.shape[0]
    K = np.zeros((N, N), bool)
    K[np.repeat(np.arange(N), idx.shape[1]), idx.ravel()] = True
    np.fill_diagonal(K, True)
    Kf = K.astype(float)
    A = K.copy()
    S = np.zeros((N, N))
    for r in range(1, int(r_max) + 1):
        if r > 1:
            A = (A.astype(float) @ Kf) > 0
        Af = A.astype(float)
        inter = Af @ Af.T
        sizes = Af.sum(1)
        union = sizes[:, None] + sizes[None, :] - inter
        S = (1 - alpha) * S + alpha * inter / np.maximum(union, 1)
    S = np.maximum(S, S.T)
    np.fill_diagonal(S, 1.0)
    return S


def jaccard_knn_graph(X, k=15) -> csr_matrix:
    r"""kNN graph re-weighted by the Jaccard index of the neighbor sets (PhenoGraph-style, Levine et al. 2015).

    Only pairs that are linked in the symmetric :math:`k`-NN graph keep an
    edge; its weight is :math:`|A_i\cap A_j|/|A_i\cup A_j|` (similarities, not
    lengths), the first-order fuzzy neighborhood similarity.
    """
    M, idx = shared_neighbor_counts(X, k, include_self=True)
    N = len(M)
    kk = idx.shape[1]
    rows = np.repeat(np.arange(N), kk - 1)
    cols = idx[:, 1:].ravel()
    inter = M[rows, cols].astype(float)
    wgt = inter / (2 * kk - inter)
    A = coo_matrix((wgt, (rows, cols)), shape=(N, N)).tocsr()
    A = A.maximum(A.T)
    A.eliminate_zeros()
    return A


class JarvisPatrick(ClusterMixin, BaseEstimator):
    r"""Jarvis--Patrick shared nearest neighbor clustering (1973).

    Two samples are linked when each is among the other's ``k`` nearest
    neighbors and they share at least ``min_shared`` neighbors; the clusters
    are the connected components of this graph. Singletons can be read as
    outliers. The result reacts strongly to both integer parameters, which
    motivated the fuzzy neighborhood similarity.
    """

    def __init__(self, k=8, min_shared=4, *, include_self=True):
        self.k = k
        self.min_shared = min_shared
        self.include_self = include_self

    def fit(self, X, y=None):
        X = as_data(X, min_samples=2)
        M, idx = shared_neighbor_counts(X, self.k, include_self=self.include_self)
        N = len(X)
        nbr = np.zeros((N, N), bool)
        base = idx[:, 1:] if self.include_self else idx
        nbr[np.repeat(np.arange(N), base.shape[1]), base.ravel()] = True
        link = nbr & nbr.T & (M >= self.min_shared)
        np.fill_diagonal(link, False)
        self.n_clusters_, self.labels_ = connected_components(csr_matrix(link), directed=False)
        self.shared_counts_ = M
        return self


class FuzzyNeighborhoodClustering(ClusterMixin, BaseEstimator):
    r"""Hierarchical clustering on the fuzzy neighborhood distance :math:`d_{ij}=1-s_{ij}`.

    Computes :func:`fuzzy_neighborhood_similarity` and runs agglomerative
    clustering (``linkage`` = single, average or complete) on the resulting
    distances; the dendrogram is cut either at ``n_clusters`` or at
    ``distance_threshold``. Clusters smaller than ``min_cluster_size`` are
    reported as outliers (label ``-1``).

    Attributes
    ----------
    similarity_, linkage_matrix_ (SciPy format, for dendrograms), labels_
    """

    def __init__(
        self,
        n_clusters=None,
        *,
        k=6,
        r_max=3,
        alpha=0.2,
        linkage="single",
        distance_threshold=None,
        min_cluster_size=1,
    ):
        self.n_clusters = n_clusters
        self.k = k
        self.r_max = r_max
        self.alpha = alpha
        self.linkage = linkage
        self.distance_threshold = distance_threshold
        self.min_cluster_size = min_cluster_size

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        S = fuzzy_neighborhood_similarity(X, self.k, self.r_max, self.alpha)
        Dm = 1.0 - S
        np.fill_diagonal(Dm, 0.0)
        Z = linkage(squareform(Dm, checks=False), method=self.linkage)
        if self.distance_threshold is not None:
            lab = fcluster(Z, self.distance_threshold, criterion="distance") - 1
        else:
            lab = fcluster(Z, self.n_clusters or 2, criterion="maxclust") - 1
        sizes = np.bincount(lab)
        small = sizes[lab] < self.min_cluster_size
        lab = lab.copy()
        lab[small] = -1
        uniq = np.unique(lab[lab >= 0])
        remap = {u: i for i, u in enumerate(uniq)}
        self.labels_ = np.array([remap.get(v, -1) for v in lab])
        self.similarity_ = S
        self.linkage_matrix_ = Z
        self.n_clusters_ = len(uniq)
        return self


class SharedNearestNeighborClustering(ClusterMixin, BaseEstimator):
    r"""Shared nearest neighbor density clustering (SNN; Ertöz, Steinbach and Kumar 2003).

    The SNN similarity of two samples is the number of neighbors they share
    when each is in the other's ``k``-NN list (zero otherwise). The SNN
    density of a sample is the number of samples with similarity at least
    ``eps``; samples with density at least ``min_pts`` are core samples. Core
    samples linked by similarity :math:`\ge` ``eps`` form the clusters,
    non-core samples join the most similar core sample if that similarity is at
    least ``eps``, and the rest is noise. Working on shared neighbors instead
    of distances makes the method robust to clusters of different density.
    """

    def __init__(self, k=20, *, eps=7, min_pts=10):
        self.k = k
        self.eps = eps
        self.min_pts = min_pts

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        M, idx = shared_neighbor_counts(X, self.k, include_self=False)
        N = len(X)
        nbr = np.zeros((N, N), bool)
        nbr[np.repeat(np.arange(N), idx.shape[1]), idx.ravel()] = True
        S = np.where(nbr & nbr.T, M, 0)
        np.fill_diagonal(S, 0)
        dens = (S >= self.eps).sum(1)
        core = dens >= self.min_pts
        labels = -np.ones(N, int)
        if core.any():
            ci = np.flatnonzero(core)
            sub = csr_matrix(S[np.ix_(ci, ci)] >= self.eps)
            _, lab = connected_components(sub, directed=False)
            labels[ci] = lab
            for i in np.flatnonzero(~core):
                j = ci[np.argmax(S[i, ci])]
                if S[i, j] >= self.eps:
                    labels[i] = labels[j]
        self.labels_ = labels
        self.snn_density_ = dens
        self.core_sample_mask_ = core
        self.n_clusters_ = int(labels.max() + 1)
        return self


class DensityPeaks(ClusterMixin, BaseEstimator):
    r"""Clustering by fast search and find of density peaks (Rodriguez and Laio 2014).

    For each sample the local density :math:`\rho_i` (Gaussian kernel with
    cut-off :math:`d_c` set to the ``percent`` percentile of the pairwise
    distances, or the inverse mean distance to the ``k`` nearest neighbors when
    ``density="knn"``) and the distance :math:`\delta_i` to the nearest sample
    of higher density are computed. Cluster centers are the samples with the
    largest :math:`\gamma_i=\rho_i\delta_i` (they stand out in the
    :math:`(\rho,\delta)` *decision graph*); every other sample inherits the
    label of its nearest denser neighbor. The "nearest denser neighbor" links
    form a spanning tree directed towards the peaks.

    Attributes
    ----------
    rho_, delta_, gamma_, nearest_denser_ (parent in the density tree), centers_
    """

    def __init__(self, n_clusters=3, *, density="gaussian", percent=2.0, k=10):
        self.n_clusters = n_clusters
        self.density = density
        self.percent = percent
        self.k = k

    def fit(self, X, y=None):
        X = as_data(X, min_samples=3)
        N = len(X)
        D = pairwise_distances(X)
        if self.density == "gaussian":
            dc = np.percentile(squareform(D, checks=False), self.percent)
            rho = np.exp(-((D / max(dc, EPS)) ** 2)).sum(1) - 1.0
        elif self.density == "knn":
            _, dist = knn_indices(X, self.k)
            rho = np.exp(-(dist**2).mean(1))
        else:
            raise ValueError("density must be 'gaussian' or 'knn'")
        rho = rho + 1e-12 * np.arange(N)[::-1] / N  # deterministic tie breaking
        order = np.argsort(-rho)
        delta = np.zeros(N)
        parent = -np.ones(N, int)
        for r, i in enumerate(order):
            if r == 0:
                continue
            denser = order[:r]
            j = denser[np.argmin(D[i, denser])]
            delta[i] = D[i, j]
            parent[i] = j
        delta[order[0]] = D[order[0]].max()
        gamma = rho * delta
        centers = np.argsort(-gamma)[: self.n_clusters]
        labels = -np.ones(N, int)
        labels[centers] = np.arange(len(centers))
        for i in order:
            if labels[i] < 0:
                labels[i] = labels[parent[i]] if parent[i] >= 0 else 0
        self.rho_, self.delta_, self.gamma_ = rho, delta, gamma
        self.nearest_denser_ = parent
        self.centers_ = centers
        self.labels_ = labels
        self.n_clusters_ = len(centers)
        return self


# =========================================================================== global graph methods
class SpectralGraphClustering(ClusterMixin, BaseEstimator):
    r"""Normalized spectral clustering (Ng, Jordan and Weiss 2002) on a neighborhood graph.

    Affinities:

    * ``"self_tuning"``: :math:`a_{ij}=\exp(-d_{ij}^2/(\sigma_i\sigma_j))` on the
      symmetric ``k``-NN graph with local scales :math:`\sigma_i` = distance to
      the ``k``-th neighbor (Zelnik-Manor and Perona 2004);
    * ``"fuzzy"``: the fuzzy neighborhood similarity matrix;
    * ``"precomputed"``: ``X`` is an affinity matrix.

    The ``n_clusters`` leading eigenvectors of
    :math:`\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}` are row-normalized and
    clustered with k-means. With ``n_clusters="auto"`` the number of clusters
    is taken at the largest relative gap of the Laplacian eigenvalues
    :math:`\mu_l=1-\lambda_l` among the first ``max_clusters``
    (:func:`graphclust.validity.eigengap`).
    """

    def __init__(self, n_clusters=2, *, affinity="self_tuning", k=10, max_clusters=10, random_state=None):
        self.n_clusters = n_clusters
        self.affinity = affinity
        self.k = k
        self.max_clusters = max_clusters
        self.random_state = random_state

    def _affinity(self, X):
        if self.affinity == "precomputed":
            return np.asarray(X, dtype=float)
        X = as_data(X, min_samples=3)
        if self.affinity == "fuzzy":
            return fuzzy_neighborhood_similarity(X, self.k)
        idx, dist = knn_indices(X, self.k)
        sigma = dist[:, -1] + EPS
        N = len(X)
        rows = np.repeat(np.arange(N), idx.shape[1])
        cols = idx.ravel()
        a = np.exp(-(dist.ravel() ** 2) / (sigma[rows] * sigma[cols]))
        A = coo_matrix((a, (rows, cols)), shape=(N, N)).toarray()
        return np.maximum(A, A.T)

    def fit(self, X, y=None):
        A = self._affinity(X)
        np.fill_diagonal(A, 0.0)
        d = A.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(d, EPS))
        L = dinv[:, None] * A * dinv[None, :]
        vals, vecs = np.linalg.eigh(L)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        if self.n_clusters == "auto":
            from .validity import _eigengap_from_values

            c = _eigengap_from_values(vals, self.max_clusters)
        else:
            c = int(self.n_clusters)
        E = vecs[:, :c]
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), EPS)
        km = KMeans(c, n_init=10, random_state=self.random_state).fit(E)
        self.affinity_matrix_ = A
        self.eigenvalues_ = vals[: max(c, min(self.max_clusters + 1, len(vals)))]
        self.embedding_ = E
        self.labels_ = km.labels_
        self.n_clusters_ = c
        return self


class GraphCommunityClustering(ClusterMixin, BaseEstimator):
    r"""Community detection on a neighborhood graph (PhenoGraph-style pipeline).

    1. Build a graph: ``"jaccard"`` (kNN graph with Jaccard weights, i.e. the
       first-order fuzzy neighborhood similarity), ``"knn"`` (binary symmetric
       kNN graph) or ``"fuzzy"`` (transitive fuzzy neighborhood similarity,
       sparsified to the kNN pairs).
    2. Maximize modularity with ``method``:

       * ``"louvain"`` (Blondel et al. 2008, via :mod:`networkx`);
       * ``"leiden"`` (Traag, Waltman and van Eck 2019; uses the optional
         packages ``leidenalg`` and ``python-igraph`` and falls back to Louvain
         with a warning if they are missing);
       * ``"label_propagation"`` (Raghavan et al. 2007);
       * ``"greedy"`` (Clauset--Newman--Moore).

    ``resolution`` > 1 favors smaller communities. The number of clusters is
    not an input: it follows from the graph and the resolution.
    """

    def __init__(self, k=15, *, graph="jaccard", method="louvain", resolution=1.0, random_state=None):
        self.k = k
        self.graph = graph
        self.method = method
        self.resolution = resolution
        self.random_state = random_state

    def _graph(self, X):
        if self.graph == "jaccard":
            return jaccard_knn_graph(X, self.k)
        idx, _ = knn_indices(X, self.k)
        N = idx.shape[0]
        rows = np.repeat(np.arange(N), idx.shape[1])
        A = coo_matrix((np.ones(rows.size), (rows, idx.ravel())), shape=(N, N)).tocsr()
        A = A.maximum(A.T)
        if self.graph == "knn":
            return A
        if self.graph == "fuzzy":
            S = fuzzy_neighborhood_similarity(X, self.k)
            return csr_matrix(A.multiply(S))
        raise ValueError(f"unknown graph {self.graph!r}")

    def fit(self, X, y=None):
        import warnings

        import networkx as nx

        X = as_data(X, min_samples=3)
        A = self._graph(X)
        G = to_networkx(A)
        seed = check_random_state(self.random_state).randint(2**31 - 1)
        method = self.method
        comms = None
        if method == "leiden":
            try:
                import igraph as ig
                import leidenalg

                e, wgt = edges_of(A)
                g = ig.Graph(n=A.shape[0], edges=e.tolist())
                part = leidenalg.find_partition(
                    g,
                    leidenalg.RBConfigurationVertexPartition,
                    weights=list(wgt),
                    resolution_parameter=self.resolution,
                    seed=seed,
                )
                comms = [set(c) for c in part]
            except ImportError:
                warnings.warn("leidenalg/igraph not installed: using Louvain", stacklevel=2)
                method = "louvain"
        if comms is None:
            if method == "louvain":
                comms = nx.community.louvain_communities(G, weight="weight", resolution=self.resolution, seed=seed)
            elif method == "label_propagation":
                comms = nx.community.asyn_lpa_communities(G, weight="weight", seed=seed)
            elif method == "greedy":
                comms = nx.community.greedy_modularity_communities(G, weight="weight", resolution=self.resolution)
            else:
                raise ValueError(f"unknown method {self.method!r}")
        comms = sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c[0]))
        labels = np.empty(A.shape[0], int)
        for i, c in enumerate(comms):
            labels[c] = i
        self.graph_ = A
        self.labels_ = labels
        self.n_clusters_ = len(comms)
        self.modularity_ = float(
            nx.community.modularity(G, [set(c) for c in comms], weight="weight", resolution=self.resolution)
        )
        return self
