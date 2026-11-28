# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
r"""Benchmark data for graph-based clustering and visualization.

Synthetic generators (all return ``X, y`` and take ``random_state``):

* :func:`make_variety` -- three clusters of different size, shape and density plus one outlier;
* :func:`make_chainlink` -- three compact clusters, two of them joined by a thin chain;
* :func:`make_curves` -- four curved, nearly touching clusters;
* :func:`make_s_curve`, :func:`make_swiss_roll` -- 2-D manifolds embedded in 3-D;
* :func:`make_boxlinecircle` -- a noisy cube, a bent line and a circle (shapes of different dimension).

:func:`load_boxlinecircle` returns the original 7100-point data set of the
authors (shipped with the package). Real data sets come from scikit-learn:
:func:`load_iris`, :func:`load_wine`, :func:`load_breast_cancer`,
:func:`load_digits`.
"""

from __future__ import annotations

from importlib import resources

import numpy as np

from ._utils import check_random_state, minmax_scale

__all__ = [
    "load_boxlinecircle",
    "load_breast_cancer",
    "load_digits",
    "load_iris",
    "load_wine",
    "make_boxlinecircle",
    "make_chainlink",
    "make_curves",
    "make_s_curve",
    "make_swiss_roll",
    "make_variety",
    "minmax_scale",
]


def make_variety(random_state=0, normalize=True):
    """Variety data: 100 points in 2-D, clusters of 22 (dense, round), 26 (elongated) and 51 (sparse) points and one outlier.

    The clusters differ in size, shape and density at the same time, which
    defeats k-means and fixed-threshold neighborhood methods; the outlier
    lies between the groups and should be found as a group of its own (label 3).
    """
    rng = check_random_state(random_state)
    a = rng.normal([0.2, 0.25], 0.035, size=(22, 2))
    t = rng.uniform(-1, 1, 26)
    b = np.column_stack([0.25 + 0.18 * t, 0.75 + 0.06 * t]) + rng.normal(0, 0.012, (26, 2))
    c = rng.uniform([0.55, 0.45], [0.95, 0.95], size=(51, 2))
    o = np.array([[0.5, 0.3]])
    X = np.vstack([a, b, c, o])
    y = np.r_[np.zeros(22), np.ones(26), 2 * np.ones(51), [3]].astype(int)
    return (minmax_scale(X) if normalize else X), y


def make_chainlink(random_state=0, normalize=True):
    """ChainLink data: 75 points in 2-D -- three compact clusters, two of which are joined by a chain of points.

    The chain keeps every minimal spanning tree edge short, so single linkage
    and length-based MST cutting merge the two clusters (chaining effect).
    Labels: clusters 0, 1, 2 and the chain 3.
    """
    rng = check_random_state(random_state)
    c1 = rng.normal([0.15, 0.5], 0.05, (20, 2))
    c2 = rng.normal([0.85, 0.5], 0.05, (20, 2))
    c3 = rng.normal([0.5, 0.12], 0.04, (20, 2))
    s = np.linspace(0.27, 0.73, 15)
    chain = np.column_stack([s, 0.5 + 0.008 * rng.normal(size=15)])
    X = np.vstack([c1, c2, c3, chain])
    y = np.r_[np.zeros(20), np.ones(20), 2 * np.ones(20), 3 * np.ones(15)].astype(int)
    return (minmax_scale(X) if normalize else X), y


def make_curves(random_state=0, normalize=True):
    """Curves data: 267 points in 2-D forming four curved clusters of different size that nearly touch.

    Two pairs of interleaved half-circles; the gap between neighboring curves
    is only slightly larger than the spacing of the points along a curve, so
    that distance thresholds and prototype methods both struggle.
    """
    rng = check_random_state(random_state)
    specs = [  # center, radius, angle range, count
        ((0.0, 0.0), 1.0, (0.0, np.pi), 70),
        ((1.0, 0.45), 1.0, (np.pi, 2 * np.pi), 55),
        ((3.6, 0.2), 0.8, (0.0, np.pi), 80),
        ((4.4, 0.55), 0.8, (np.pi, 2 * np.pi), 62),
    ]
    parts, labels = [], []
    for lab, (c, r, (a0, a1), n) in enumerate(specs):
        th = np.linspace(a0, a1, n) + rng.normal(0, 0.15 * (a1 - a0) / n, n)
        rr = r + rng.normal(0, 0.04, n)
        parts.append(np.column_stack([c[0] + rr * np.cos(th), c[1] + rr * np.sin(th)]))
        labels.append(np.full(n, lab))
    X = np.vstack(parts)
    y = np.concatenate(labels)
    return (minmax_scale(X) if normalize else X), y


def make_s_curve(n_samples=2000, noise=0.0, random_state=0):
    """S-curve manifold (scikit-learn generator); ``y`` is the position along the curve."""
    from sklearn.datasets import make_s_curve as _s

    return _s(n_samples, noise=noise, random_state=random_state)


def make_swiss_roll(n_samples=2000, noise=0.0, random_state=0):
    """Swiss roll manifold (scikit-learn generator); ``y`` is the position along the roll."""
    from sklearn.datasets import make_swiss_roll as _sr

    return _sr(n_samples, noise=noise, random_state=random_state)


def make_boxlinecircle(n_box=5000, n_line=1100, n_circle=1000, random_state=0):
    """A noisy cube, a bent line and a circle in 3-D (shapes of dimension 3, 1 and 1). Labels 0, 1, 2."""
    rng = check_random_state(random_state)
    box = rng.uniform(-6, 6, (n_box, 3))
    s = rng.uniform(0, 1, n_line)
    knee = s < 0.5
    line = np.where(
        knee[:, None],
        np.column_stack([6 + 16 * s, np.zeros_like(s), np.zeros_like(s)]),
        np.column_stack([14 + 0 * s, 12 * (s - 0.5), 12 * (s - 0.5)]),
    ) + rng.normal(0, 0.05, (n_line, 3))
    th = rng.uniform(0, 2 * np.pi, n_circle)
    circle = np.column_stack([20 + 2.5 * np.cos(th), 2.5 * np.sin(th), 2.5 * np.sin(th)]) + rng.normal(
        0, 0.05, (n_circle, 3)
    )
    X = np.vstack([box, line, circle])
    y = np.r_[np.zeros(n_box), np.ones(n_line), 2 * np.ones(n_circle)].astype(int)
    return X, y


def load_boxlinecircle():
    """The original 'boxlinecircle' data of Vathy-Fogarassy and Abonyi (7100 x 3; no labels)."""
    with resources.files("graphclust.data").joinpath("boxlinecircle.txt").open() as fh:
        return np.loadtxt(fh)


def _sk(name):
    import sklearn.datasets as d

    b = getattr(d, name)()
    return b.data.astype(float), b.target.astype(int)


def load_iris():
    """Iris flowers (150 x 4, 3 classes)."""
    return _sk("load_iris")


def load_wine():
    """Wine recognition data (178 x 13, 3 cultivars)."""
    return _sk("load_wine")


def load_breast_cancer():
    """Wisconsin diagnostic breast cancer data (569 x 30, 2 classes) as shipped with scikit-learn.

    The 2013 book used the older 9-attribute Wisconsin *original* data set
    (683 complete records); the diagnostic version is its widely used
    successor and gives qualitatively the same picture.
    """
    return _sk("load_breast_cancer")


def load_digits():
    """Handwritten digits (1797 x 64, 10 classes), a stand-in for the Semeion digits of the book."""
    return _sk("load_digits")
