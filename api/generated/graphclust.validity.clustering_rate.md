> Fraction of samples in correctly matched clusters (Hungarian matching of the labels). Noise labels (-1) in y_pred count as errors. Zahn’s MST clustering and the chaining effect

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.validity.clustering_rate.html

# graphclust.validity.clustering_rate

graphclust.validity.clustering_rate(*y_true*, *y_pred*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/validity.html#clustering_rate)

Fraction of samples in correctly matched clusters (Hungarian matching of the labels).

Noise labels (`-1`) in `y_pred` count as errors.

Examples

```
>>> clustering_rate([0, 0, 1, 1], [1, 1, 0, 0])
1.0

```

## Examples using `graphclust.validity.clustering_rate`

!

[Zahn’s MST clustering and the chaining effect](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_01_mst_zahn.html)

Zahn's MST clustering and the chaining effect

!

[Hybrid MST–Gath–Geva clustering cuts the chain](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_02_hybrid_mst_gg.html)

Hybrid MST--Gath--Geva clustering cuts the chain

!

[Hybrid MST–GG on the Iris data](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_04_iris.html)

Hybrid MST--GG on the Iris data

!

[HDBSCAN*: density-corrected spanning trees](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_05_hdbscan.html)

HDBSCAN*: density-corrected spanning trees

!

[Jarvis–Patrick clustering and its two integer parameters](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_01_jarvis_patrick.html)

Jarvis--Patrick clustering and its two integer parameters

!

[Fuzzy neighborhood similarity: MDS, VAT and dendrogram](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_02_fuzzy_similarity.html)

Fuzzy neighborhood similarity: MDS, VAT and dendrogram

!

[Fuzzy neighborhood distances on the Wine data](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_03_wine.html)

Fuzzy neighborhood distances on the Wine data

!

[Shared-neighbor density and density peaks](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_04_snn_density_peaks.html)

Shared-neighbor density and density peaks

!

[Spectral clustering and graph communities](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_05_spectral_communities.html)

Spectral clustering and graph communities
