> On real data there is no manifold to unroll, but the comparison of the mappings still tells which ones keep local neighborhoods (trustworthiness) and which keep the global arrangement (continuity, stress).

Source: https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_03_real_data.html

# Mapping real data: Wine and Wisconsin breast cancer

On real data there is no manifold to unroll, but the comparison of the mappings still tells which ones keep local neighborhoods (trustworthiness) and which keep the global arrangement (continuity, stress). The data are standardized, every method uses 20% of the samples as nodes, and the node maps are evaluated against geodesic distances on the competitive Hebbian graph of the nodes. UMAP and t-SNE, applied to all samples, are evaluated against Euclidean distances. TRNMap is run without its internal rescaling (`normalize=False`) so that all maps live in the same distance scale.

![Wine: GNLP-NG (node majority class), Wine: DP-TRNMap (node majority class), Wine: UMAP, Wine: t-SNE, breast cancer: GNLP-NG (node majority class), breast cancer: DP-TRNMap (node majority class), breast cancer: UMAP, breast cancer: t-SNE](https://complexsystemsintelligence.github.io/graphclust/_images/sphx_glr_plot_03_real_data_001.png)

```
Wine          OVI-NG     T(5) 0.913 C(5) 0.919 Sammon 0.1368
Wine          GNLP-NG    T(5) 0.924 C(5) 0.961 Sammon 0.0421
Wine          DP-TRNMap  T(5) 0.966 C(5) 0.960 Sammon 0.0332
Wine          UMAP       T(10) 0.952 C(10) 0.951 (all samples)
Wine          t-SNE      T(10) 0.956 C(10) 0.953 (all samples)
breast cancer OVI-NG     T(5) 0.876 C(5) 0.931 Sammon 0.2129
breast cancer GNLP-NG    T(5) 0.849 C(5) 0.951 Sammon 0.0605
breast cancer DP-TRNMap  T(5) 0.927 C(5) 0.959 Sammon 0.0285
breast cancer UMAP       T(10) 0.931 C(10) 0.947 (all samples)
breast cancer t-SNE      T(10) 0.950 C(10) 0.939 (all samples)

```

```Python
import matplotlib.pyplot as plt
import numpy as np

from graphclust import GeodesicNLPNG, OnlineVisualizationNG, TRNMap, UMAPEmbedding, graphs, metrics, tsne
from graphclust.datasets import [load_breast_cancer](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_breast_cancer.html#graphclust.datasets.load_breast_cancer), [load_wine](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_wine.html#graphclust.datasets.load_wine)
from graphclust.plotting import [plot_embedding](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_embedding.html#graphclust.plotting.plot_embedding)

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(2, 4, figsize=(14, 6.8))
for row, (loader, name) in enumerate([([load_wine](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_wine.html#graphclust.datasets.load_wine), "Wine"), ([load_breast_cancer](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.load_breast_cancer.html#graphclust.datasets.load_breast_cancer), "breast cancer")]):
    X, y = loader()
    X = (X - X.mean(0)) / X.std(0)
    n = int(0.2 * len(X))
    # [snippet:real]
    models = {
        "OVI-NG": OnlineVisualizationNG(n, random_state=0),
        "GNLP-NG": GeodesicNLPNG(n, random_state=0),
        "DP-TRNMap": TRNMap(n, normalize=False, random_state=0),
    }
    for mname, m in models.items():
        m.fit(X)
        D_ref = [graphs.geodesic_distances](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html#graphclust.graphs.geodesic_distances)([graphs.competitive_hebbian_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.competitive_hebbian_graph.html#graphclust.graphs.competitive_hebbian_graph)(X, m.nodes_), points=m.nodes_, connect=True)
        q = [metrics.mapping_quality](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.mapping_quality.html#graphclust.metrics.mapping_quality)(D_ref, m.embedding_, k=(5,), precomputed=True)
        print(f"{name:13s} {mname:10s} T(5) {q['trustworthiness@5']:.3f} C(5) {q['continuity@5']:.3f} Sammon {q['sammon_stress']:.4f}")
    # [/snippet:real]
    U = UMAPEmbedding(random_state=0).fit_transform(X)
    S = tsne(X, random_state=0)
    for mname, Y in (("UMAP", U), ("t-SNE", S)):
        T, C = [metrics.trustworthiness_continuity](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html#graphclust.metrics.trustworthiness_continuity)(X, Y, 10)
        print(f"{name:13s} {mname:10s} T(10) {T:.3f} C(10) {C:.3f} (all samples)")
    for ax, (mname, m) in zip(axes[row, :2], list(models.items())[1:]):
        owner = [np.argmin](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html#numpy.argmin)(((X[:, None] - m.nodes_[None]) ** 2).sum(-1), 1)
        lab = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[np.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html#numpy.bincount)(y[owner == i], minlength=y.max() + 1).argmax() if (owner == i).any() else -1 for i in range(n)])
        [plot_embedding](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_embedding.html#graphclust.plotting.plot_embedding)(m.embedding_, lab, ax=ax, s=18, title=f"{name}: {mname} (node majority class)")
    [plot_embedding](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_embedding.html#graphclust.plotting.plot_embedding)(U, y, ax=axes[row, 2], s=5, title=f"{name}: UMAP")
    [plot_embedding](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_embedding.html#graphclust.plotting.plot_embedding)(S, y, ax=axes[row, 3], s=5, title=f"{name}: t-SNE")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

**Total running time of the script:** (0 minutes 5.222 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
