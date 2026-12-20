> Dimensionality reduction and visualization of high-dimensional data. classical_mds(), MetricMDS, NonMetricMDS, SammonMapping. LocalityPreservingProjection, SelfOrganizingMap, IncrementalGridGrowing.

Source: https://complexsystemsintelligence.github.io/graphclust/api/manifold.html

# `graphclust.manifold`

Dimensionality reduction and visualization of high-dimensional data.

Distance-based mappings

[`classical_mds()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.classical_mds.html#graphclust.manifold.classical_mds), [`MetricMDS`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.MetricMDS.html#graphclust.manifold.MetricMDS), [`NonMetricMDS`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.NonMetricMDS.html#graphclust.manifold.NonMetricMDS), [`SammonMapping`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.SammonMapping.html#graphclust.manifold.SammonMapping).

Neighborhood-based mappings

[`LocalityPreservingProjection`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.LocalityPreservingProjection.html#graphclust.manifold.LocalityPreservingProjection), [`SelfOrganizingMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.SelfOrganizingMap.html#graphclust.manifold.SelfOrganizingMap), [`IncrementalGridGrowing`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.IncrementalGridGrowing.html#graphclust.manifold.IncrementalGridGrowing).

Topology-based (graph distance) mappings

[`Isomap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.Isomap.html#graphclust.manifold.Isomap), [`Isotop`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.Isotop.html#graphclust.manifold.Isotop), [`CurvilinearComponentAnalysis`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.CurvilinearComponentAnalysis.html#graphclust.manifold.CurvilinearComponentAnalysis) (CCA, and CDA with `geodesic=True`), [`OnlineVisualizationNG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.OnlineVisualizationNG.html#graphclust.manifold.OnlineVisualizationNG) (OVI-NG), [`GeodesicNLPNG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.GeodesicNLPNG.html#graphclust.manifold.GeodesicNLPNG) (GNLP-NG) and [`TRNMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.TRNMap.html#graphclust.manifold.TRNMap).

Neighbor-graph embeddings (post-2013 state of the art)

[`LaplacianEigenmap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.LaplacianEigenmap.html#graphclust.manifold.LaplacianEigenmap), [`DiffusionMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.DiffusionMap.html#graphclust.manifold.DiffusionMap), [`UMAPEmbedding`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.UMAPEmbedding.html#graphclust.manifold.UMAPEmbedding) (a NumPy implementation of the UMAP algorithm) and [`tsne()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.tsne.html#graphclust.manifold.tsne) (a thin wrapper of scikit-learn’s Barnes–Hut t-SNE).

Every class has `fit(X)` and `fit_transform(X)` and stores the map in `embedding_`. The methods that first quantize the data (OVI-NG, GNLP-NG, TRNMap, Isotop with `n_nodes`) map the *nodes*: their `embedding_` has one row per node and `transform(X)` places samples at the position of their nearest node.

Distance-, neighborhood- and topology-based maps and neighbor-graph embeddings.

## Classes

| [`CurvilinearComponentAnalysis`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.CurvilinearComponentAnalysis.html#graphclust.manifold.CurvilinearComponentAnalysis)([n_components, ...]) | Curvilinear component analysis (CCA; Demartines and Hérault 1997) and curvilinear distance analysis (CDA). |
|---|---|
| [`DiffusionMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.DiffusionMap.html#graphclust.manifold.DiffusionMap)([n_components, k, epsilon, ...]) | Diffusion maps (Coifman and Lafon 2006). |
| [`GeodesicNLPNG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.GeodesicNLPNG.html#graphclust.manifold.GeodesicNLPNG)([n_nodes, n_components, ...]) | Geodesic nonlinear projection neural gas (GNLP-NG; Estévez, Chong, Held and Pérez 2006). |
| [`IncrementalGridGrowing`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.IncrementalGridGrowing.html#graphclust.manifold.IncrementalGridGrowing)(*[, max_nodes, ...]) | Incremental grid growing (Blackmore and Miikkulainen 1993). |
| [`Isomap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.Isomap.html#graphclust.manifold.Isomap)([n_components, k, eps, graph]) | Isomap (Tenenbaum, de Silva and Langford 2000). |
| [`Isotop`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.Isotop.html#graphclust.manifold.Isotop)([n_components, n_nodes, k, n_iter, ...]) | Isotop (Lee and Verleysen 2002, 2004). |
| [`LaplacianEigenmap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.LaplacianEigenmap.html#graphclust.manifold.LaplacianEigenmap)([n_components, k, t]) | Laplacian eigenmaps (Belkin and Niyogi 2003). |
| [`LocalityPreservingProjection`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.LocalityPreservingProjection.html#graphclust.manifold.LocalityPreservingProjection)([n_components, ...]) | Locality preserving projections (He and Niyogi 2003): a *linear* map that keeps neighbors close. |
| [`MetricMDS`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.MetricMDS.html#graphclust.manifold.MetricMDS)([n_components, method, ...]) | Metric multidimensional scaling. |
| [`NonMetricMDS`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.NonMetricMDS.html#graphclust.manifold.NonMetricMDS)([n_components, dissimilarity, ...]) | Non-metric (ordinal) MDS (Kruskal 1964): preserves the rank order of the dissimilarities. |
| [`OnlineVisualizationNG`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.OnlineVisualizationNG.html#graphclust.manifold.OnlineVisualizationNG)([n_nodes, ...]) | Online visualization neural gas (OVI-NG; Estévez and Figueroa 2006). |
| [`SammonMapping`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.SammonMapping.html#graphclust.manifold.SammonMapping)([n_components, dissimilarity, ...]) | Sammon's nonlinear mapping (1969). |
| [`SelfOrganizingMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.SelfOrganizingMap.html#graphclust.manifold.SelfOrganizingMap)([grid, topology, ...]) | Kohonen's self-organizing map (batch training). |
| [`TRNMap`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.TRNMap.html#graphclust.manifold.TRNMap)([n_nodes, n_components, mapping, ...]) | Topology representing network map (Vathy-Fogarassy, Kiss and Abonyi 2008). |
| [`UMAPEmbedding`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.UMAPEmbedding.html#graphclust.manifold.UMAPEmbedding)([n_components, k, min_dist, ...]) | Uniform manifold approximation and projection (UMAP; McInnes, Healy and Melville 2018), NumPy implementation. |

## Functions

| [`classical_mds`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.classical_mds.html#graphclust.manifold.classical_mds)(D[, n_components]) | Classical (Torgerson) MDS of a distance matrix. |
|---|---|
| [`tsne`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.tsne.html#graphclust.manifold.tsne)(X[, n_components, perplexity, metric, ...]) | t-distributed stochastic neighbor embedding (van der Maaten and Hinton 2008) via scikit-learn. |
