> Variety data: 100 points in 2-D, clusters of 22 (dense, round), 26 (elongated) and 51 (sparse) points and one outlier.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.datasets.make_variety.html

# graphclust.datasets.make_variety

graphclust.datasets.make_variety(*random_state=0*, *normalize=True*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/datasets.html#make_variety)

Variety data: 100 points in 2-D, clusters of 22 (dense, round), 26 (elongated) and 51 (sparse) points and one outlier.

The clusters differ in size, shape and density at the same time, which defeats k-means and fixed-threshold neighborhood methods; the outlier lies between the groups and should be found as a group of its own (label 3).

## Examples using `graphclust.datasets.make_variety`

!

[Proximity graphs and their nesting](https://complexsystemsintelligence.github.io/graphclust/auto_examples/01_graphs/plot_01_proximity_graphs.html)

Proximity graphs and their nesting

!

[HDBSCAN*: density-corrected spanning trees](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_05_hdbscan.html)

HDBSCAN*: density-corrected spanning trees

!

[Jarvis–Patrick clustering and its two integer parameters](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_01_jarvis_patrick.html)

Jarvis--Patrick clustering and its two integer parameters

!

[Fuzzy neighborhood similarity: MDS, VAT and dendrogram](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_02_fuzzy_similarity.html)

Fuzzy neighborhood similarity: MDS, VAT and dendrogram
