> MSTClustering (Zahn’s inconsistent edges), HybridMSTGG (Vathy-Fogarassy, Feil and Abonyi: hypervolume splitting plus Gath–Geva) and HDBSCANStar (Campello, Moulavi and Sander: hierarchy of the mutual reachability MST with cluster…

Source: https://complexsystemsintelligence.github.io/graphclust/api/cluster.html

# `graphclust.cluster`

Graph-based clustering.

Tree-based methods

[`MSTClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.MSTClustering.html#graphclust.cluster.MSTClustering) (Zahn’s inconsistent edges), [`HybridMSTGG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.HybridMSTGG.html#graphclust.cluster.HybridMSTGG) (Vathy-Fogarassy, Feil and Abonyi: hypervolume splitting plus Gath–Geva) and [`HDBSCANStar`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.HDBSCANStar.html#graphclust.cluster.HDBSCANStar) (Campello, Moulavi and Sander: hierarchy of the mutual reachability MST with cluster stability).

Neighborhood-based methods

[`JarvisPatrick`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.JarvisPatrick.html#graphclust.cluster.JarvisPatrick), [`fuzzy_neighborhood_similarity()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.fuzzy_neighborhood_similarity.html#graphclust.cluster.fuzzy_neighborhood_similarity) and [`FuzzyNeighborhoodClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.FuzzyNeighborhoodClustering.html#graphclust.cluster.FuzzyNeighborhoodClustering) (Vathy-Fogarassy, Kiss and Abonyi), [`SharedNearestNeighborClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.SharedNearestNeighborClustering.html#graphclust.cluster.SharedNearestNeighborClustering) (Ertöz, Steinbach and Kumar) and [`DensityPeaks`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.DensityPeaks.html#graphclust.cluster.DensityPeaks) (Rodriguez and Laio).

Global graph methods

[`SpectralGraphClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.SpectralGraphClustering.html#graphclust.cluster.SpectralGraphClustering) (normalized cuts with self-tuning affinities) and [`GraphCommunityClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.GraphCommunityClustering.html#graphclust.cluster.GraphCommunityClustering) (modularity communities of a neighborhood graph: Louvain, Leiden, label propagation).

Every estimator follows scikit-learn: `fit(X)` sets `labels_` (`-1` marks noise where the method has such a notion) and `fit_predict` is available.

MST, hybrid MST-Gath-Geva, HDBSCAN*, Jarvis-Patrick, fuzzy neighborhood similarity, SNN, density peaks, spectral and community clustering.

## Classes

| [`DensityPeaks`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.DensityPeaks.html#graphclust.cluster.DensityPeaks)([n_clusters, density, percent, k]) | Clustering by fast search and find of density peaks (Rodriguez and Laio 2014). |
|---|---|
| [`FuzzyNeighborhoodClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.FuzzyNeighborhoodClustering.html#graphclust.cluster.FuzzyNeighborhoodClustering)([n_clusters, k, ...]) | Hierarchical clustering on the fuzzy neighborhood distance $d_{ij}=1-s_{ij}$. |
| [`GraphCommunityClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.GraphCommunityClustering.html#graphclust.cluster.GraphCommunityClustering)([k, graph, method, ...]) | Community detection on a neighborhood graph (PhenoGraph-style pipeline). |
| [`HDBSCANStar`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.HDBSCANStar.html#graphclust.cluster.HDBSCANStar)([min_cluster_size, min_samples, ...]) | HDBSCAN* (Campello, Moulavi and Sander 2013; 2015): density clustering from a spanning tree. |
| [`HybridMSTGG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.HybridMSTGG.html#graphclust.cluster.HybridMSTGG)([max_clusters, lambda_, depth, ...]) | Hybrid minimal spanning tree -- Gath--Geva clustering (Vathy-Fogarassy, Feil and Abonyi 2005). |
| [`JarvisPatrick`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.JarvisPatrick.html#graphclust.cluster.JarvisPatrick)([k, min_shared, include_self]) | Jarvis--Patrick shared nearest neighbor clustering (1973). |
| [`MSTClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.MSTClustering.html#graphclust.cluster.MSTClustering)([n_clusters, lambda_, ...]) | Minimal spanning tree clustering with Zahn's inconsistent-edge criteria. |
| [`SharedNearestNeighborClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.SharedNearestNeighborClustering.html#graphclust.cluster.SharedNearestNeighborClustering)([k, eps, ...]) | Shared nearest neighbor density clustering (SNN; Ertöz, Steinbach and Kumar 2003). |
| [`SpectralGraphClustering`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.SpectralGraphClustering.html#graphclust.cluster.SpectralGraphClustering)([n_clusters, ...]) | Normalized spectral clustering (Ng, Jordan and Weiss 2002) on a neighborhood graph. |

## Functions

| [`fuzzy_neighborhood_similarity`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.fuzzy_neighborhood_similarity.html#graphclust.cluster.fuzzy_neighborhood_similarity)(X[, k, r_max, ...]) | Transitive fuzzy neighborhood similarity (Vathy-Fogarassy, Kiss and Abonyi 2007). |
|---|---|
| [`jaccard_knn_graph`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.jaccard_knn_graph.html#graphclust.cluster.jaccard_knn_graph)(X[, k]) | kNN graph re-weighted by the Jaccard index of the neighbor sets (PhenoGraph-style, Levine et al. 2015). |
