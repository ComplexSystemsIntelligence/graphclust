# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
"""Plotting helpers (matplotlib) with the color scheme used in the book."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

__all__ = [
    "PALETTE",
    "plot_component_planes",
    "plot_decision_graph",
    "plot_dendrogram",
    "plot_embedding",
    "plot_graph",
    "plot_partition",
    "plot_quality_curves",
    "plot_vat",
]

#: Okabe--Ito colors (color-blind safe), the categorical palette of all figures.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
NOISE = "#9AA5B1"
EDGE = "#6B7785"


def _ax(ax, projection=None):
    import matplotlib.pyplot as plt

    if ax is None:
        fig = plt.figure(figsize=(5, 4.2))
        ax = fig.add_subplot(111, projection=projection)
    return ax


def _colors(labels):
    labels = np.asarray(labels)
    cols = np.array([PALETTE[int(v) % len(PALETTE)] if v >= 0 else NOISE for v in labels])
    return cols


def plot_partition(X, labels, *, ax=None, s=18, title=None, markers=True):
    """Scatter plot of 2-D (or 3-D) data colored by cluster label (noise ``-1`` in gray)."""
    X = np.asarray(X)
    labels = np.asarray(labels)
    proj = "3d" if X.shape[1] == 3 else None
    ax = _ax(ax, proj)
    mk = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for v in np.unique(labels):
        m = labels == v
        col = PALETTE[int(v) % len(PALETTE)] if v >= 0 else NOISE
        kw = {"marker": mk[int(v) % len(mk)] if (markers and v >= 0) else "x" if v < 0 else "o"}
        ax.scatter(*X[m].T, s=s, c=col, edgecolors="none" if kw["marker"] not in "x" else None, **kw)
    if title:
        ax.set_title(title)
    if proj is None:
        ax.set_aspect("equal", adjustable="datalim")
    return ax


def plot_graph(
    positions, adjacency, *, X=None, labels=None, ax=None, node_size=14, title=None, edge_color=EDGE, lw=0.8
):
    """Draw a graph whose nodes have 2-D or 3-D ``positions``; optional data cloud ``X`` in the background."""
    P = np.asarray(positions)
    proj = "3d" if P.shape[1] == 3 else None
    ax = _ax(ax, proj)
    if X is not None:
        ax.scatter(*np.asarray(X)[:, : P.shape[1]].T, s=3, c="#C9D3DD", edgecolors="none")
    A = coo_matrix(adjacency)
    keep = A.row < A.col
    if proj is None:
        from matplotlib.collections import LineCollection

        segs = np.stack([P[A.row[keep]], P[A.col[keep]]], axis=1)
        ax.add_collection(LineCollection(segs, colors=edge_color, linewidths=lw, zorder=1))
    else:
        for a, b in zip(A.row[keep], A.col[keep]):
            ax.plot(*np.c_[P[a], P[b]], color=edge_color, lw=lw)
    cols = _colors(labels) if labels is not None else PALETTE[0]
    ax.scatter(*P.T, s=node_size, c=cols, zorder=2, edgecolors="white", linewidths=0.3)
    if title:
        ax.set_title(title)
    if proj is None:
        ax.set_aspect("equal", adjustable="datalim")
        ax.autoscale_view()
    return ax


def plot_embedding(Y, labels=None, *, ax=None, s=12, title=None):
    """Scatter plot of a 2-D embedding colored by labels (or by a continuous value)."""
    Y = np.asarray(Y)
    ax = _ax(ax)
    if labels is None:
        ax.scatter(Y[:, 0], Y[:, 1], s=s, c=PALETTE[0], edgecolors="none")
    elif np.issubdtype(np.asarray(labels).dtype, np.floating) and len(np.unique(labels)) > 12:
        ax.scatter(Y[:, 0], Y[:, 1], s=s, c=labels, cmap="viridis", edgecolors="none")
    else:
        ax.scatter(Y[:, 0], Y[:, 1], s=s, c=_colors(labels), edgecolors="none")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    return ax


def plot_dendrogram(Z, *, ax=None, threshold=None, title=None, **kw):
    """SciPy dendrogram of a linkage matrix with an optional cut line."""
    from scipy.cluster.hierarchy import dendrogram

    ax = _ax(ax)
    dendrogram(
        Z, ax=ax, no_labels=True, color_threshold=threshold if threshold else 0, above_threshold_color=EDGE, **kw
    )
    if threshold is not None:
        ax.axhline(threshold, color=PALETTE[1], ls="--", lw=1)
    if title:
        ax.set_title(title)
    return ax


def plot_vat(image, *, ax=None, title=None, cmap="gray"):
    """Show a (i)VAT image: dark diagonal blocks are clusters."""
    ax = _ax(ax)
    ax.imshow(image, cmap=cmap, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    return ax


def plot_component_planes(positions, nodes, adjacency=None, *, feature_names=None, ncols=3, cmap="Greys", size=3.0):
    """Component planes: the map once per feature, nodes shaded by that feature of their codebook vector."""
    import matplotlib.pyplot as plt

    P = np.asarray(positions)
    W = np.asarray(nodes)
    D = W.shape[1]
    nrows = int(np.ceil(D / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, D), figsize=(size * min(ncols, D), size * nrows * 0.9), squeeze=False)
    for f in range(nrows * min(ncols, D)):
        ax = axes.flat[f]
        if f >= D:
            ax.axis("off")
            continue
        if adjacency is not None:
            plot_graph(P, adjacency, ax=ax, node_size=0, lw=0.5)
        sc = ax.scatter(P[:, 0], P[:, 1], c=W[:, f], cmap=cmap, s=30, edgecolors=EDGE, linewidths=0.3, zorder=3)
        ax.set_title(feature_names[f] if feature_names is not None else f"feature {f + 1}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        fig.colorbar(sc, ax=ax, shrink=0.7)
    fig.tight_layout()
    return fig


def plot_quality_curves(curves: dict, *, k=None, ax=None, ylabel="", title=None, logx=False):
    """Plot several quality curves (e.g. trustworthiness against k) given as ``{name: values}``."""
    ax = _ax(ax)
    for i, (name, vals) in enumerate(curves.items()):
        x = np.arange(1, len(vals) + 1) if k is None else k
        ax.plot(x, vals, label=name, color=PALETTE[i % len(PALETTE)], lw=1.6)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_decision_graph(rho, delta, centers=None, *, ax=None, title="decision graph"):
    """Density peaks decision graph (local density against distance to a denser sample)."""
    ax = _ax(ax)
    ax.scatter(rho, delta, s=10, c=EDGE, edgecolors="none")
    if centers is not None:
        ax.scatter(np.asarray(rho)[centers], np.asarray(delta)[centers], s=50, c=PALETTE[1], marker="*")
    ax.set_xlabel(r"local density $\rho$")
    ax.set_ylabel(r"distance to denser sample $\delta$")
    ax.set_title(title)
    return ax
