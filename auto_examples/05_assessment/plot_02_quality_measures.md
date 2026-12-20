> Distance-based measures (Sammon stress, metric MDS stress, residual variance) ask whether the map distances reproduce the input distances.

Source: https://complexsystemsintelligence.github.io/graphclust/auto_examples/05_assessment/plot_02_quality_measures.html

# Measuring the quality of a map

Distance-based measures (Sammon stress, metric MDS stress, residual variance) ask whether the map distances reproduce the input distances. Rank-based measures ask whether neighbors stay neighbors: *trustworthiness* penalizes samples that look close in the map but are not, *continuity* penalizes neighbors torn apart. Both are computed from the co-ranking matrix, which also yields the $R_{NX}(K)$ curve and its area (AUC), the summary used in most recent comparisons. On the swiss roll, PCA folds the roll (low trustworthiness), whereas Isomap with geodesic distances unrolls it. Note that the distance-based measures, computed against Euclidean input distances, punish the unrolling: they should be computed against geodesic distances when the aim is to unfold a manifold.

![co-ranking matrix of PCA (first 100 ranks), trustworthiness, continuity, $R_{NX}(K)$](https://complexsystemsintelligence.github.io/graphclust/_images/sphx_glr_plot_02_quality_measures_001.png)

```
PCA {'sammon_stress': 0.083, 'mds_stress': 0.081, 'residual_variance': 0.342, 'auc_rnx': 0.546, 'trustworthiness@10': 0.875, 'continuity@10': 0.993}
Sammon {'sammon_stress': 0.056, 'mds_stress': 0.05, 'residual_variance': 0.272, 'auc_rnx': 0.569, 'trustworthiness@10': 0.889, 'continuity@10': 0.991}
Isomap {'sammon_stress': 4.204, 'mds_stress': 3.082, 'residual_variance': 0.925, 'auc_rnx': 0.673, 'trustworthiness@10': 0.999, 'continuity@10': 0.999}

```

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA)

from graphclust import Isomap, SammonMapping, metrics
from graphclust.datasets import [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)
from graphclust.plotting import [plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)

X, t = [make_swiss_roll](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_swiss_roll.html#graphclust.datasets.make_swiss_roll)(800, random_state=0)
maps = {
    "PCA": [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA)(2).fit_transform(X),
    "Sammon": SammonMapping().fit_transform(X),
    "Isomap": Isomap(k=8).fit_transform(X),
}
ks = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(1, 51)
T, C, R = {}, {}, {}
for name, Y in maps.items():
    # [snippet:quality]
    Q = [metrics.coranking_matrix](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.coranking_matrix.html#graphclust.metrics.coranking_matrix)(X, Y)
    T[name], C[name] = [metrics.trustworthiness_continuity](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html#graphclust.metrics.trustworthiness_continuity)(X, Y, ks, Q=Q)
    R[name] = [metrics.rnx_curve](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.rnx_curve.html#graphclust.metrics.rnx_curve)(Q=Q)
    print(name, {k: round(v, 3) for k, v in [metrics.mapping_quality](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.mapping_quality.html#graphclust.metrics.mapping_quality)(X, Y, k=(10,)).items()})
    # [/snippet:quality]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 4, figsize=(15, 3.6))
axes[0].imshow([np.log1p](https://numpy.org/doc/stable/reference/generated/numpy.log1p.html#numpy.log1p)([metrics.coranking_matrix](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.coranking_matrix.html#graphclust.metrics.coranking_matrix)(X, maps["PCA"])[:100, :100]), cmap="Greys")
axes[0].set_title("co-ranking matrix of PCA (first 100 ranks)")
axes[0].set_xlabel("rank in the map")
axes[0].set_ylabel("rank in the data")
[plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(T, k=ks, ax=axes[1], ylabel="trustworthiness", title="trustworthiness")
[plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(C, k=ks, ax=axes[2], ylabel="continuity", title="continuity")
[plot_quality_curves](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(R, ax=axes[3], ylabel=r"$R_{NX}(K)$", title=r"$R_{NX}(K)$", logx=True)
axes[3].set_xlabel("K")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

**Total running time of the script:** (0 minutes 1.638 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
