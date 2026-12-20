> The fuzzy neighborhood similarity replaces the crisp Jarvis–Patrick test by the share of common neighbors, |A_icap A_j|/|A_icup A_j|, and spreads it over r-order neighborhoods (neighbors of neighbors) with a first-order filter.

Source: https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_02_fuzzy_similarity.html

# Fuzzy neighborhood similarity: MDS, VAT and dendrogram

The fuzzy neighborhood similarity replaces the crisp Jarvis–Patrick test by the share of common neighbors, $|A_i\cap A_j|/|A_i\cup A_j|$, and spreads it over $r$-order neighborhoods (neighbors of neighbors) with a first-order filter. The resulting distance $1-s_{ij}$ can be fed to any distance-based tool. Here MDS separates the three clusters and the outlier, the VAT image shows three dark blocks and a single isolated sample, and the single linkage dendrogram suggests the cut at $d=0.75$.

```Python
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import [fcluster](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.fcluster.html#scipy.cluster.hierarchy.fcluster)

from graphclust import FuzzyNeighborhoodClustering, MetricMDS, fuzzy_neighborhood_similarity
from graphclust.datasets import [make_variety](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_variety.html#graphclust.datasets.make_variety)
from graphclust.plotting import [plot_dendrogram](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_dendrogram.html#graphclust.plotting.plot_dendrogram), [plot_partition](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_partition.html#graphclust.plotting.plot_partition), [plot_vat](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_vat.html#graphclust.plotting.plot_vat)
from graphclust.validity import [clustering_rate](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.validity.clustering_rate.html#graphclust.validity.clustering_rate)
from graphclust.[vat](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html#graphclust.vat.vat) import [vat](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html#graphclust.vat.vat)

X, y = [make_variety](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_variety.html#graphclust.datasets.make_variety)()

# [snippet:fns]
S = fuzzy_neighborhood_similarity(X, k=6, r_max=3, alpha=0.2)
D = 1.0 - S
[np.fill_diagonal](https://numpy.org/doc/stable/reference/generated/numpy.fill_diagonal.html#numpy.fill_diagonal)(D, 0.0)
fnc = FuzzyNeighborhoodClustering(k=6, r_max=3, alpha=0.2, linkage="single", distance_threshold=0.75).fit(X)
print("clusters:", fnc.n_clusters_, " clustering rate:", [clustering_rate](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.validity.clustering_rate.html#graphclust.validity.clustering_rate)(y, fnc.labels_))
# [/snippet:fns]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(13, 4))
Y = MetricMDS(dissimilarity="precomputed", random_state=0).fit_transform(D)
[plot_partition](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_partition.html#graphclust.plotting.plot_partition)(Y, y, ax=axes[0], title="MDS of the fuzzy neighborhood distances")
[plot_vat](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_vat.html#graphclust.plotting.plot_vat)([vat](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html#graphclust.vat.vat)(D)[0], ax=axes[1], title="VAT of the fuzzy neighborhood distances")
[plot_dendrogram](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_dendrogram.html#graphclust.plotting.plot_dendrogram)(fnc.linkage_matrix_, ax=axes[2], threshold=0.75, title="single linkage dendrogram")
axes[0].set_xticks()
axes[0].set_yticks()
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![MDS of the fuzzy neighborhood distances, VAT of the fuzzy neighborhood distances, single linkage dendrogram](https://complexsystemsintelligence.github.io/graphclust/_images/sphx_glr_plot_02_fuzzy_similarity_001.png)

```
clusters: 4  clustering rate: 1.0

```

The result is stable over a wide range of the three parameters.

```Python
for k in (3, 6, 10, 15):
    for r in (2, 3, 4):
        lab = [fcluster](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.fcluster.html#scipy.cluster.hierarchy.fcluster)(FuzzyNeighborhoodClustering(k=k, r_max=r, alpha=0.2).fit(X).linkage_matrix_, 4, "maxclust")
        print(f"k={k:2d} r_max={r}: rate with 4 groups {[clustering_rate](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.validity.clustering_rate.html#graphclust.validity.clustering_rate)(y, lab):.2f}")

```

```
k= 3 r_max=2: rate with 4 groups 0.99
k= 3 r_max=3: rate with 4 groups 0.82
k= 3 r_max=4: rate with 4 groups 0.66
k= 6 r_max=2: rate with 4 groups 1.00
k= 6 r_max=3: rate with 4 groups 1.00
k= 6 r_max=4: rate with 4 groups 1.00
k=10 r_max=2: rate with 4 groups 1.00
k=10 r_max=3: rate with 4 groups 1.00
k=10 r_max=4: rate with 4 groups 1.00
k=15 r_max=2: rate with 4 groups 1.00
k=15 r_max=3: rate with 4 groups 1.00
k=15 r_max=4: rate with 4 groups 0.66

```

**Total running time of the script:** (0 minutes 0.135 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
