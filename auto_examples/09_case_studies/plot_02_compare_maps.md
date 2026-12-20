> OVI-NG, GNLP-NG, the two TRNMap variants and CDA are run on the swiss roll with 150 nodes and identical common parameters;

Source: https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_02_compare_maps.html

# Quantitative comparison of topology-based maps

OVI-NG, GNLP-NG, the two TRNMap variants and CDA are run on the swiss roll with 150 nodes and identical common parameters; each learns its own nodes, and every node map is evaluated against geodesic distances on the competitive Hebbian graph of its nodes. Isomap is applied to the TRNMap nodes for reference. Methods that use geodesic distances reach trustworthiness and continuity close to one at all neighborhood sizes; OVI-NG, which uses Euclidean distances, keeps the roll folded and loses continuity. TRNMap is run without its internal rescaling (`normalize=False`) so that all maps live in the same distance scale.

![trustworthiness, swiss roll, continuity, swiss roll](https://complexsystemsintelligence.github.io/graphclust/_images/sphx_glr_plot_02_compare_maps_001.png)

```
method                 Sammon      MDS    1-R^2    T(5)    C(5)    AUC
OVI-NG                 0.3617   0.4200   0.9783   0.911   0.946  0.515
GNLP-NG                0.0092   0.0054   0.0165   0.984   0.996  0.842
DP-TRNMap              0.0023   0.0014   0.0034   0.999   0.999  0.840
NP-TRNMap              0.0022   0.0014   0.0034   0.998   0.999  0.839
CDA                    0.3331   0.3014   0.8772   0.993   0.970  0.735
Isomap (TRN nodes)     0.0034   0.0010   0.0036   0.997   0.997  0.834

```

```Python
import matplotlib.pyplot as plt
import numpy as np

from graphclust import (
    CurvilinearComponentAnalysis,
    GeodesicNLPNG,
    Isomap,
    OnlineVisualizationNG,
    TRNMap,
    graphs,
    metrics,
)
from graphclust.datasets import [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)
from graphclust.plotting import [plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)

X, t = [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)(2000, random_state=0)
n = 150
ks = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, 31)

# [snippet:compare]
models = {
    "OVI-NG": OnlineVisualizationNG(n, random_state=0),
    "GNLP-NG": GeodesicNLPNG(n, random_state=0),
    "DP-TRNMap": TRNMap(n, mapping="metric", normalize=False, random_state=0),
    "NP-TRNMap": TRNMap(n, mapping="nonmetric", normalize=False, random_state=0),
    "CDA": CurvilinearComponentAnalysis(geodesic=True, n_nodes=n, k=6, n_epochs=40, random_state=0),
}
T, C, table = {}, {}, {}
for name, m in models.items():
    m.fit(X)
    W = m.nodes_
    D_ref = [graphs.geodesic_distances](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html#graphclust.graphs.geodesic_distances)([graphs.competitive_hebbian_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.competitive_hebbian_graph.html#graphclust.graphs.competitive_hebbian_graph)(X, W), points=W, connect=True)
    T[name], C[name] = [metrics.trustworthiness_continuity](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html#graphclust.metrics.trustworthiness_continuity)(D_ref, m.embedding_, ks, precomputed=True)
    table[name] = [metrics.mapping_quality](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.mapping_quality.html#graphclust.metrics.mapping_quality)(D_ref, m.embedding_, k=(5,), precomputed=True)
# [/snippet:compare]
W = models["DP-TRNMap"].nodes_
iso = Isomap(graph=[graphs.competitive_hebbian_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.competitive_hebbian_graph.html#graphclust.graphs.competitive_hebbian_graph)(X, W)).fit(W)
D_ref = [graphs.geodesic_distances](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html#graphclust.graphs.geodesic_distances)([graphs.competitive_hebbian_graph](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.competitive_hebbian_graph.html#graphclust.graphs.competitive_hebbian_graph)(X, W), points=W, connect=True)
T["Isomap (TRN nodes)"], C["Isomap (TRN nodes)"] = [metrics.trustworthiness_continuity](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html#graphclust.metrics.trustworthiness_continuity)(D_ref, iso.embedding_, ks, precomputed=True)
table["Isomap (TRN nodes)"] = [metrics.mapping_quality](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.mapping_quality.html#graphclust.metrics.mapping_quality)(D_ref, iso.embedding_, k=(5,), precomputed=True)

print(f"{'method':20s} {'Sammon':>8s} {'MDS':>8s} {'1-R^2':>8s} {'T(5)':>7s} {'C(5)':>7s} {'AUC':>6s}")
for name, q in table.items():
    print(f"{name:20s} {q['sammon_stress']:8.4f} {q['mds_stress']:8.4f} {q['residual_variance']:8.4f} "
          f"{q['trustworthiness@5']:7.3f} {q['continuity@5']:7.3f} {q['auc_rnx']:6.3f}")
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 3.8))
[plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(T, k=ks, ax=axes[0], ylabel="trustworthiness", title="trustworthiness, swiss roll")
[plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(C, k=ks, ax=axes[1], ylabel="continuity", title="continuity, swiss roll")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

**Total running time of the script:** (0 minutes 4.362 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
