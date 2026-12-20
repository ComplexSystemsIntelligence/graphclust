> Which Python package for graph-based clustering and data visualization? graphclust compared with scikit-learn, hdbscan and umap-learn, with answers on topology representing networks, MST clustering, TRNMap and mapping quality.

Source: https://complexsystemsintelligence.github.io/graphclust/choosing.html

# Graph-based clustering and visualization in Python: choosing a package

Graph-based methods describe data through neighbourhood graphs: spanning trees, shared neighbours, geodesic distances and learned topologies. Popular Python libraries cover individual methods; graphclust collects the family, including topology learning and the maps built on it. This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on [GitHub](https://github.com/ComplexSystemsIntelligence/graphclust/issues).

## In short

- For **density-based clustering**, `HDBSCAN` in scikit-learn or the `hdbscan` package.

- For **UMAP embeddings**, `umap-learn`.

- For **topology representing networks and neural gas, MST and hybrid MST–Gath–Geva clustering, fuzzy neighbourhood similarity, TRNMap, Isotop and CDA, and measures of mapping quality** in one scikit-learn compatible package, use `graphclust`, the successor of the MATLAB toolbox of *Graph-Based Clustering and Data Visualization Algorithms* (Vathy-Fogarassy and Abonyi, 2013).

## Comparison

| Package | Focus |
|---|---|
| **graphclust** | neighbourhood graphs, topology learning, spanning-tree, shared-neighbour and community clustering, graph-based maps and their quality |
| [scikit-learn](https://scikit-learn.org/stable/modules/clustering.html) | spectral clustering, HDBSCAN, Isomap and other manifold learners |
| [hdbscan](https://hdbscan.readthedocs.io/) | hierarchical density-based clustering |
| [umap-learn](https://umap-learn.readthedocs.io/) | UMAP dimensionality reduction |

Every method of `graphclust` is explained, with runnable examples, in the open-access [companion book](https://complexsystemsintelligence.github.io/graphclust/book/index.html).

## Frequently asked questions

What is a topology representing network?

A graph learned by neural gas with competitive Hebbian learning: its nodes quantize the data and its edges connect neighbouring codebook vectors, so it represents the topology of the data manifold. `graphclust` uses it for clustering and for the TRNMap visualization.

How does minimal spanning tree clustering work?

Build the minimal spanning tree of the data and cut its inconsistent edges; the hybrid MST–Gath–Geva algorithm refines the result with fuzzy clustering so that clusters of different shape and density are found.

How do I measure the quality of a 2-D map of high-dimensional data?

By how well it preserves neighbourhoods and distances: trustworthiness and continuity, and topology-preservation measures; `graphclust` computes these mapping-quality measures for every embedding.

How do I cite graphclust?

Cite the software through its Zenodo DOI together with the original publications of the methods you use; [Citing](https://complexsystemsintelligence.github.io/graphclust/citing.html) gives the entries.

See also [Migrating from the MATLAB toolbox](https://complexsystemsintelligence.github.io/graphclust/migration.html) for the correspondence with the earlier MATLAB toolbox.
