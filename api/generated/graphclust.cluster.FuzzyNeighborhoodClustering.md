> Hierarchical clustering on the fuzzy neighborhood distance d_ij=1-s_ij. Computes fuzzy_neighborhood_similarity() and runs agglomerative clustering (linkage = single, average or complete) on the resulting distances;

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.FuzzyNeighborhoodClustering.html

# graphclust.cluster.FuzzyNeighborhoodClustering

classgraphclust.cluster.FuzzyNeighborhoodClustering(*n_clusters=None*, ***, *k=6*, *r_max=3*, *alpha=0.2*, *linkage='single'*, *distance_threshold=None*, *min_cluster_size=1*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/cluster.html#FuzzyNeighborhoodClustering)

Bases: [`ClusterMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClusterMixin.html#sklearn.base.ClusterMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Hierarchical clustering on the fuzzy neighborhood distance $d_{ij}=1-s_{ij}$.

Computes [`fuzzy_neighborhood_similarity()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.fuzzy_neighborhood_similarity.html#graphclust.cluster.fuzzy_neighborhood_similarity) and runs agglomerative clustering (`linkage` = single, average or complete) on the resulting distances; the dendrogram is cut either at `n_clusters` or at `distance_threshold`. Clusters smaller than `min_cluster_size` are reported as outliers (label `-1`).

Attributes:

**similarity_, linkage_matrix_ (SciPy format, for dendrograms), labels_**
