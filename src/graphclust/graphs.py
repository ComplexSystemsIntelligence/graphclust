# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Graphs built from data: neighborhood graphs, spanning trees and graph distances.

Every function returns a symmetric :class:`scipy.sparse.csr_matrix` whose
entry :math:`(i,j)` is the Euclidean length of the edge between samples
:math:`\mathbf{x}_i` and :math:`\mathbf{x}_j` (zero means "no edge"). This is
the format of :mod:`scipy.sparse.csgraph`, so shortest paths, connected
components and spanning trees can be computed directly; :func:`to_networkx`
converts the result for community detection or drawing.

The proximity graphs form the classical chain

.. math:: \mathrm{NNG}\subseteq\mathrm{MST}\subseteq\mathrm{RNG}\subseteq
          \mathrm{GG}\subseteq\mathrm{DT},

which :func:`neighborhood_chain` verifies on a data set.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.csgraph import minimum_spanning_tree as _csgraph_mst
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors

from ._utils import as_data, pairwise_distances

__all__ = [
    "competitive_hebbian_graph",
    "connect_components",
    "delaunay_graph",
    "edges_of",
    "epsilon_graph",
    "gabriel_graph",
    "geodesic_distances",
    "knn_graph",
    "knn_indices",
    "minimum_spanning_tree",
    "mutual_knn_graph",
    "nearest_neighbor_graph",
    "neighborhood_chain",
    "relative_neighborhood_graph",
    "shared_neighbor_counts",
    "to_networkx",
]


# --------------------------------------------------------------------------- helpers
def _symmetric_from_edges(i, j, w, n) -> csr_matrix:
    i = np.asarray(i, dtype=int)
    j = np.asarray(j, dtype=int)
    w = np.asarray(w, dtype=float)
    keep = i != j
    i, j, w = i[keep], j[keep], w[keep]
    # tiny positive weight for coincident points so that the edge is not lost
    w = np.where(w > 0, w, 1e-12)
    a, b = np.minimum(i, j), np.maximum(i, j)
    if len(a) == 0:
        return csr_matrix((n, n))
    key = a * n + b
    order = np.lexsort((-w, key))
    key, w = key[order], w[order]
    first = np.r_[True, key[1:] != key[:-1]]  # one entry per pair (largest weight)
    key, w = key[first], w[first]
    a, b = key // n, key % n
    return coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()


def edges_of(A) -> tuple[np.ndarray, np.ndarray]:
    """Undirected edge list ``(edges, weights)`` of a symmetric sparse graph (each edge once, i < j)."""
    A = coo_matrix(A)
    keep = A.row < A.col
    edges = np.column_stack([A.row[keep], A.col[keep]])
    order = np.lexsort((edges[:, 1], edges[:, 0])) if len(edges) else np.arange(0)
    return edges[order], np.asarray(A.data[keep], dtype=float)[order]


def to_networkx(A, positions=None):
    """Convert a sparse adjacency matrix to a :class:`networkx.Graph` (edge attribute ``weight``)."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(A.shape[0]))
    edges, w = edges_of(A)
    G.add_weighted_edges_from((int(a), int(b), float(c)) for (a, b), c in zip(edges, w))
    if positions is not None:
        nx.set_node_attributes(G, {i: tuple(p) for i, p in enumerate(np.asarray(positions))}, "pos")
    return G


# --------------------------------------------------------------------------- neighbor queries
def knn_indices(X, k: int, metric: str = "euclidean"):
    """Indices and distances of the ``k`` nearest neighbors of every sample (the sample itself excluded)."""
    X = as_data(X, min_samples=2)
    k = int(min(k, X.shape[0] - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    dist, idx = nn.kneighbors(X)
    # remove the sample itself (robust to duplicates: drop the own index wherever it is)
    N = X.shape[0]
    mask = idx != np.arange(N)[:, None]
    lost = mask.all(axis=1)  # own index pushed out by duplicates: drop the farthest instead
    mask[lost, -1] = False
    return idx[mask].reshape(N, k), dist[mask].reshape(N, k)


def knn_graph(X, k: int = 5, metric: str = "euclidean") -> csr_matrix:
    r"""Symmetric :math:`k`-nearest-neighbor graph.

    Samples :math:`\mathbf{x}_i` and :math:`\mathbf{x}_j` are linked when one
    of them is among the :math:`k` nearest neighbors of the other (union rule).

    Examples
    --------
    >>> import numpy as np
    >>> A = knn_graph(np.arange(10.0).reshape(-1, 1), k=1)
    >>> int(A.nnz // 2)
    9
    """
    idx, dist = knn_indices(X, k, metric)
    N = idx.shape[0]
    rows = np.repeat(np.arange(N), idx.shape[1])
    return _symmetric_from_edges(rows, idx.ravel(), dist.ravel(), N)


def mutual_knn_graph(X, k: int = 5, metric: str = "euclidean") -> csr_matrix:
    """Mutual :math:`k`-nearest-neighbor graph: an edge only if each sample is among the other's neighbors."""
    idx, dist = knn_indices(X, k, metric)
    N = idx.shape[0]
    rows = np.repeat(np.arange(N), idx.shape[1])
    D = coo_matrix((dist.ravel(), (rows, idx.ravel())), shape=(N, N)).tocsr()
    M = D.minimum(D.T)  # nonzero only where both directions exist
    M.eliminate_zeros()
    return M.tocsr()


def nearest_neighbor_graph(X) -> csr_matrix:
    """Nearest neighbor graph (NNG): every sample is linked to its single nearest neighbor."""
    return knn_graph(X, k=1)


def epsilon_graph(X, eps: float) -> csr_matrix:
    r""":math:`\varepsilon`-neighborhood graph: samples closer than ``eps`` are linked."""
    X = as_data(X)
    nn = NearestNeighbors(radius=eps).fit(X)
    A = nn.radius_neighbors_graph(X, mode="distance")
    A.setdiag(0)
    A.eliminate_zeros()
    return A.maximum(A.T).tocsr()


def minimum_spanning_tree(X=None, *, graph=None) -> csr_matrix:
    r"""Euclidean minimal spanning tree (symmetric) of the samples or of a given weighted graph.

    The tree has :math:`N-1` edges and minimal total length; SciPy computes it
    with Kruskal's algorithm. Pass ``graph`` to obtain the minimal spanning
    forest of an arbitrary weighted graph (e.g. a mutual reachability graph).
    """
    if graph is None:
        D = pairwise_distances(as_data(X, min_samples=2))
        D[D == 0] = 1e-12
        np.fill_diagonal(D, 0.0)
        T = _csgraph_mst(D)
    else:
        T = _csgraph_mst(csr_matrix(graph))
    return T.maximum(T.T).tocsr()


def _empty_region_graph(X, rule: str) -> csr_matrix:
    X = as_data(X, min_samples=2)
    D = pairwise_distances(X)
    N = len(X)
    ii, jj, ww = [], [], []
    big = np.inf
    for i in range(N - 1):
        Di = D[i]
        js = np.arange(i + 1, N)
        if rule == "rng":
            M = np.maximum(Di[None, :], D[js])  # lune: max(d(i,r), d(j,r))
            thr = D[i, js]
        else:  # gabriel: d(i,r)^2 + d(j,r)^2
            M = Di[None, :] ** 2 + D[js] ** 2
            thr = D[i, js] ** 2
        M[:, i] = big
        M[np.arange(len(js)), js] = big
        ok = M.min(axis=1) >= thr - 1e-12
        ii.append(np.full(ok.sum(), i))
        jj.append(js[ok])
        ww.append(D[i, js][ok])
    return _symmetric_from_edges(np.concatenate(ii), np.concatenate(jj), np.concatenate(ww), N)


def relative_neighborhood_graph(X) -> csr_matrix:
    r"""Relative neighborhood graph (Toussaint): :math:`\mathbf{x}_i,\mathbf{x}_j` are linked when no
    third sample is closer to both of them than they are to each other. :math:`O(N^3)` time."""
    return _empty_region_graph(X, "rng")


def gabriel_graph(X) -> csr_matrix:
    r"""Gabriel graph: :math:`\mathbf{x}_i,\mathbf{x}_j` are linked when the ball with diameter
    :math:`\overline{\mathbf{x}_i\mathbf{x}_j}` contains no other sample. :math:`O(N^3)` time."""
    return _empty_region_graph(X, "gabriel")


def delaunay_graph(X) -> csr_matrix:
    """Delaunay triangulation as a graph (practical up to about six dimensions)."""
    X = as_data(X, min_samples=3)
    tri = Delaunay(X)
    s = tri.simplices
    pairs = np.vstack([s[:, [a, b]] for a in range(s.shape[1]) for b in range(a + 1, s.shape[1])])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    w = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=1)
    return _symmetric_from_edges(pairs[:, 0], pairs[:, 1], w, len(X))


def neighborhood_chain(X) -> dict:
    """Edge counts of NNG, MST, RNG, Gabriel graph and Delaunay triangulation, and whether each is
    contained in the next (for 2-D or 3-D data)."""
    graphs = {
        "NNG": nearest_neighbor_graph(X),
        "MST": minimum_spanning_tree(X),
        "RNG": relative_neighborhood_graph(X),
        "GG": gabriel_graph(X),
        "DT": delaunay_graph(X),
    }
    names = list(graphs)
    out = {"edges": {n: int(graphs[n].nnz // 2) for n in names}, "nested": {}}
    for a, b in zip(names[:-1], names[1:]):
        A = graphs[a] > 0
        B = graphs[b] > 0
        out["nested"][f"{a}<={b}"] = bool((A.multiply(B)).nnz == A.nnz)
    return out


def competitive_hebbian_graph(X, nodes) -> csr_matrix:
    r"""Induced Delaunay triangulation by competitive Hebbian learning (Martinetz 1993).

    For every sample, its nearest and second nearest node are linked. The
    resulting graph is the Delaunay triangulation of the nodes masked by the
    data distribution: edges through empty regions do not appear.
    """
    X = as_data(X)
    W = as_data(nodes, min_samples=2, name="nodes")
    nn = NearestNeighbors(n_neighbors=2).fit(W)
    _, idx = nn.kneighbors(X)
    pairs = np.unique(np.sort(idx, axis=1), axis=0)
    w = np.linalg.norm(W[pairs[:, 0]] - W[pairs[:, 1]], axis=1)
    return _symmetric_from_edges(pairs[:, 0], pairs[:, 1], w, len(W))


def shared_neighbor_counts(X, k: int = 10, *, include_self: bool = True):
    r"""Number of shared :math:`k`-nearest neighbors :math:`m_{ij}=|A_i\cap A_j|` for every pair.

    Returns a dense integer matrix and the neighbor index array. With
    ``include_self=True`` every sample is counted as its own neighbor, the
    convention of the original Jarvis--Patrick implementation.
    """
    idx, _ = knn_indices(X, k)
    N = idx.shape[0]
    if include_self:
        idx = np.column_stack([np.arange(N), idx])
    M = np.zeros((N, N), dtype=np.int32)
    M[np.repeat(np.arange(N), idx.shape[1]), idx.ravel()] = 1
    return M @ M.T, idx


# --------------------------------------------------------------------------- graph distances
def connect_components(points, adjacency) -> csr_matrix:
    r"""Join the connected components of a graph by its shortest inter-component edges.

    Repeatedly takes the component of node 0 and links it to the closest node
    outside it, until the graph is connected (step 2 of TRNMap). The added
    edges are weighted by their Euclidean length.
    """
    P = as_data(points)
    A = csr_matrix(adjacency, dtype=float).tolil()
    n_comp, lab = connected_components(A.tocsr(), directed=False)
    while n_comp > 1:
        inside = np.flatnonzero(lab == lab[0])
        outside = np.flatnonzero(lab != lab[0])
        Dm = pairwise_distances(P[inside], P[outside])
        a, b = np.unravel_index(np.argmin(Dm), Dm.shape)
        w = max(Dm[a, b], 1e-12)
        A[inside[a], outside[b]] = w
        A[outside[b], inside[a]] = w
        n_comp, lab = connected_components(A.tocsr(), directed=False)
    return A.tocsr()


def geodesic_distances(graph, *, points=None, connect: bool = False) -> np.ndarray:
    r"""All-pairs shortest-path (graph, geodesic) distances with Dijkstra's algorithm.

    Parameters
    ----------
    graph : sparse matrix of shape (n, n)
        Weighted symmetric graph, e.g. from :func:`knn_graph` or the
        ``adjacency_`` of a topology learner.
    points : array of shape (n, n_features), optional
        Coordinates of the nodes; needed when ``connect=True``.
    connect : bool, default=False
        Join the components first with :func:`connect_components` so that all
        distances are finite.
    """
    G = csr_matrix(graph)
    if connect:
        if points is None:
            raise ValueError("points are required to connect the components")
        G = connect_components(points, G)
    return shortest_path(G, method="D", directed=False)
