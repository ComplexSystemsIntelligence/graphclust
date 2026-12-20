> Benchmark data for graph-based clustering and visualization. Synthetic generators (all return X, y and take random_state): make_variety() – three clusters of different size, shape and density plus one outlier;

Source: https://complexsystemsintelligence.github.io/graphclust/api/datasets.html

# `graphclust.datasets`

Benchmark data for graph-based clustering and visualization.

Synthetic generators (all return `X,y` and take `random_state`):

- [`make_variety()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_variety.html#graphclust.datasets.make_variety) – three clusters of different size, shape and density plus one outlier;

- [`make_chainlink()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_chainlink.html#graphclust.datasets.make_chainlink) – three compact clusters, two of them joined by a thin chain;

- [`make_curves()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_curves.html#graphclust.datasets.make_curves) – four curved, nearly touching clusters;

- [`make_s_curve()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_s_curve.html#graphclust.datasets.make_s_curve), [`make_swiss_roll()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll) – 2-D manifolds embedded in 3-D;

- [`make_boxlinecircle()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_boxlinecircle.html#graphclust.datasets.make_boxlinecircle) – a noisy cube, a bent line and a circle (shapes of different dimension).

[`load_boxlinecircle()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_boxlinecircle.html#graphclust.datasets.load_boxlinecircle) returns the original 7100-point data set of the authors (shipped with the package). Real data sets come from scikit-learn: [`load_iris()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_iris.html#graphclust.datasets.load_iris), [`load_wine()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_wine.html#graphclust.datasets.load_wine), [`load_breast_cancer()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_breast_cancer.html#graphclust.datasets.load_breast_cancer), [`load_digits()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_digits.html#graphclust.datasets.load_digits).

Synthetic generators and bundled example data.

## Functions

| [`load_boxlinecircle`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_boxlinecircle.html#graphclust.datasets.load_boxlinecircle)() | The original 'boxlinecircle' data of Vathy-Fogarassy and Abonyi (7100 x 3; no labels). |
|---|---|
| [`load_breast_cancer`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_breast_cancer.html#graphclust.datasets.load_breast_cancer)() | Wisconsin diagnostic breast cancer data (569 x 30, 2 classes) as shipped with scikit-learn. |
| [`load_digits`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_digits.html#graphclust.datasets.load_digits)() | Handwritten digits (1797 x 64, 10 classes), a stand-in for the Semeion digits of the book. |
| [`load_iris`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_iris.html#graphclust.datasets.load_iris)() | Iris flowers (150 x 4, 3 classes). |
| [`load_wine`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_wine.html#graphclust.datasets.load_wine)() | Wine recognition data (178 x 13, 3 cultivars). |
| [`make_boxlinecircle`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_boxlinecircle.html#graphclust.datasets.make_boxlinecircle)([n_box, n_line, ...]) | A noisy cube, a bent line and a circle in 3-D (shapes of dimension 3, 1 and 1). |
| [`make_chainlink`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_chainlink.html#graphclust.datasets.make_chainlink)([random_state, normalize]) | ChainLink data: 75 points in 2-D -- three compact clusters, two of which are joined by a chain of points. |
| [`make_curves`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_curves.html#graphclust.datasets.make_curves)([random_state, normalize]) | Curves data: 267 points in 2-D forming four curved clusters of different size that nearly touch. |
| [`make_s_curve`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_s_curve.html#graphclust.datasets.make_s_curve)([n_samples, noise, random_state]) | S-curve manifold (scikit-learn generator); `y` is the position along the curve. |
| [`make_swiss_roll`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)([n_samples, noise, random_state]) | Swiss roll manifold (scikit-learn generator); `y` is the position along the roll. |
| [`make_variety`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_variety.html#graphclust.datasets.make_variety)([random_state, normalize]) | Variety data: 100 points in 2-D, clusters of 22 (dense, round), 26 (elongated) and 51 (sparse) points and one outlier. |
| [`minmax_scale`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.minmax_scale.html#graphclust.datasets.minmax_scale)(X) | Scale every feature to [0, 1] (constant features become 0). |
