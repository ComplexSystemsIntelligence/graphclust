> Release history of graphclust: new methods, changes and fixes in every version.

Source: https://complexsystemsintelligence.github.io/graphclust/changelog.html

# Changelog

## 1.0 (2026-11-28)

First public release: the Python successor of the MATLAB Graph-Based Clustering and Data Visualization Toolbox, with a companion open book.

- `graphclust.graphs`: kNN, mutual kNN, ε, nearest neighbor, MST, relative neighborhood, Gabriel and Delaunay graphs; competitive Hebbian graph; shared-neighbor counts; component joining and geodesic distances.

- `graphclust.vq`: LBG, neural gas, topology representing network (with pruning), growing neural gas, grow when required, dynamic TRN, weighted incremental network.

- `graphclust.cluster`: Zahn’s MST clustering, hybrid MST–Gath–Geva, HDBSCAN*, Jarvis–Patrick, transitive fuzzy neighborhood similarity and hierarchical clustering on it, SNN density clustering, density peaks, self-tuning spectral clustering, Louvain/Leiden/label-propagation communities on Jaccard-weighted kNN graphs.

- `graphclust.fuzzy`: Gath–Geva clustering, fuzzy covariances, fuzzy hypervolume.

- `graphclust.validity`: Dunn index with MST diameters, Fukuyama–Sugeno, fuzzy hypervolume, DBCV, eigengap, clustering rate.

- `graphclust.vat`: VAT and iVAT.

- `graphclust.manifold`: classical, metric (SMACOF) and non-metric MDS, Sammon mapping, LPP, batch SOM, incremental grid growing, Isomap, Isotop, CCA/CDA, OVI-NG, GNLP-NG, TRNMap (metric, non-metric, classical, fine tuning), Laplacian eigenmaps, diffusion maps, UMAP (NumPy), t-SNE wrapper.

- `graphclust.metrics`: Sammon and MDS stress, residual variance, trustworthiness and continuity, co-ranking matrix, Q_NX, R_NX, LCMC, AUC, topographic error and product.

- `graphclust.datasets`: Variety, ChainLink, Curves, Boxlinecircle (original data shipped), S curve, swiss roll and scikit-learn real data loaders.

- 29 gallery examples; book (PDF, EPUB, web edition) generated from LaTeX.
