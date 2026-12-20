> A graph-based map is assembled from three choices: how the data are reduced to representatives (k-means or neural gas), how dissimilarities between them are measured (Euclidean, geodesic on a kNN graph, or geodesic on the TRN)…

Source: https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_01_combinations.html

# Combining quantization, distance and mapping

A graph-based map is assembled from three choices: how the data are reduced to representatives (k-means or neural gas), how dissimilarities between them are measured (Euclidean, geodesic on a kNN graph, or geodesic on the TRN), and how the dissimilarities are mapped (metric MDS, non-metric MDS or Sammon). On the swiss roll, every combination with Euclidean distances folds the roll; geodesic distances unfold it, and the TRN graph is as good as a carefully chosen kNN graph without a neighborhood size to tune.

![trustworthiness (k = 5) of the node maps](https://complexsystemsintelligence.github.io/graphclust/_images/sphx_glr_plot_01_combinations_001.png)

```
VQ       distance   mapping         trust(5) cont(5)
k-means  Euclidean  metric MDS      0.925    0.975
k-means  Euclidean  non-metric MDS  0.926    0.976
k-means  Euclidean  Sammon          0.932    0.977
k-means  kNN graph  metric MDS      0.957    0.978
k-means  kNN graph  non-metric MDS  0.957    0.977
k-means  kNN graph  Sammon          0.959    0.981
k-means  TRN graph  metric MDS      0.998    0.999
k-means  TRN graph  non-metric MDS  0.998    0.999
k-means  TRN graph  Sammon          0.999    0.999
NG       Euclidean  metric MDS      0.913    0.971
NG       Euclidean  non-metric MDS  0.918    0.972
NG       Euclidean  Sammon          0.925    0.975
NG       kNN graph  metric MDS      0.921    0.970
NG       kNN graph  non-metric MDS  0.922    0.971
NG       kNN graph  Sammon          0.935    0.978
NG       TRN graph  metric MDS      0.998    0.999
NG       TRN graph  non-metric MDS  0.998    0.999
NG       TRN graph  Sammon          0.998    0.999

```

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

from graphclust import MetricMDS, NeuralGas, NonMetricMDS, SammonMapping, graphs, metrics
from graphclust.datasets import [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)

X, t = [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)(2000, random_state=0)
n = 150

# [snippet:combine]
codebooks = {
    "k-means": [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)(n, n_init=1, random_state=0).fit(X).cluster_centers_,
    "NG": NeuralGas(n, random_state=0).fit(X).nodes_,
}
mappers = {
    "metric MDS": lambda D: MetricMDS(dissimilarity="precomputed", random_state=0).fit_transform(D),
    "non-metric MDS": lambda D: NonMetricMDS(dissimilarity="precomputed", random_state=0).fit_transform(D),
    "Sammon": lambda D: SammonMapping(dissimilarity="precomputed").fit_transform(D),
}
rows = 
for vq, W in codebooks.items():
    D_eu = [np.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html#numpy.linalg.norm)(W[:, None] - W[None], axis=-1)
    D_knn = [graphs.geodesic_distances](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html#graphclust.graphs.geodesic_distances)([graphs.knn_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.knn_graph.html#graphclust.graphs.knn_graph)(W, 5), points=W, connect=True)
    D_trn = [graphs.geodesic_distances](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html#graphclust.graphs.geodesic_distances)([graphs.competitive_hebbian_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.competitive_hebbian_graph.html#graphclust.graphs.competitive_hebbian_graph)(X, W), points=W, connect=True)
    for dist, D in [("Euclidean", D_eu), ("kNN graph", D_knn), ("TRN graph", D_trn)]:
        for mp, f in mappers.items():
            Y = f(D)
            T, C = [metrics.trustworthiness_continuity](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html#graphclust.metrics.trustworthiness_continuity)(D_trn, Y, 5, precomputed=True)
            rows.append((vq, dist, mp, T, C))
# [/snippet:combine]

print(f"{'VQ':8s} {'distance':10s} {'mapping':15s} trust(5) cont(5)")
for r in rows:
    print(f"{r[0]:8s} {r[1]:10s} {r[2]:15s} {r[3]:.3f}    {r[4]:.3f}")
M = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[r[3] for r in rows[i * 3:(i + 1) * 3]] for i in range(6)])
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.5, 4.2))
im = ax.imshow(M, cmap="viridis", vmin=0.8, vmax=1.0)
ax.set_xticks(range(3), list(mappers))
ax.set_yticks(range(6), [f"{a} / {b}" for a in codebooks for b in ("Euclidean", "kNN graph", "TRN graph")])
for i in range(6):
    for j in range(3):
        ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w" if M[i, j] < 0.93 else "k", fontsize=8)
ax.set_title("trustworthiness (k = 5) of the node maps")
fig.colorbar(im, ax=ax, shrink=0.8)
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

**Total running time of the script:** (0 minutes 1.089 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
