> Graph-based clustering and data visualization: topology representing networks, MST and hybrid MST-Gath-Geva clustering, fuzzy neighborhood similarity, HDBSCAN*, TRNMap, Isotop, CDA, UMAP and mapping quality measures, scikit-learn compatible.

Source: https://complexsystemsintelligence.github.io/graphclust/

# graphclust: graph-based clustering and data visualization in Python

![graphclust](https://complexsystemsintelligence.github.io/graphclust/_images/banner.png)

**graphclust** is a scikit-learn compatible toolbox for clustering and visualizing data through graphs. It is the Python successor of the MATLAB toolbox that accompanied the monograph *Graph-Based Clustering and Data Visualization Algorithms* (Á. Vathy-Fogarassy, J. Abonyi, Springer, 2013), extended with the main graph-based methods published since then.

Graphs from data

kNN, ε, MST, relative neighborhood, Gabriel and Delaunay graphs, shared neighbors, geodesic distances.

[graphclust.graphs](https://complexsystemsintelligence.github.io/graphclust/api/graphs.html)

Topology learning

Neural gas, topology representing networks, GNG, GWR, DTRN, WINN.

[graphclust.vq](https://complexsystemsintelligence.github.io/graphclust/api/vq.html)

Clustering with trees

Zahn’s MST clustering, hybrid MST–Gath–Geva, HDBSCAN*, density peaks.

[graphclust.cluster](https://complexsystemsintelligence.github.io/graphclust/api/cluster.html)

Shared neighbors and communities

Jarvis–Patrick, fuzzy neighborhood similarity, SNN, spectral clustering, Louvain and Leiden.

[graphclust.cluster](https://complexsystemsintelligence.github.io/graphclust/api/cluster.html)

Maps

Sammon, MDS, LPP, SOM, Isomap, Isotop, CDA, OVI-NG, GNLP-NG, TRNMap, diffusion maps, UMAP, t-SNE.

[graphclust.manifold](https://complexsystemsintelligence.github.io/graphclust/api/manifold.html)

Assessment

VAT/iVAT, trustworthiness, continuity, co-ranking, DBCV.

[graphclust.metrics](https://complexsystemsintelligence.github.io/graphclust/api/metrics.html)

## Quick start

```bash
pip install graphclust

```

```python
from graphclust import TRNMap, HybridMSTGG
from graphclust.datasets import make_s_curve, make_chainlink

X, t = make_s_curve(2000, random_state=0)
tm = TRNMap(n_nodes=150, random_state=0).fit(X)
tm.embedding_          # map positions of the nodes
tm.transform(X)        # map positions of the samples

Xc, yc = make_chainlink()
HybridMSTGG(max_clusters=4, lambda_=2.5).fit(Xc).labels_

```

## Where to go next

- [Installation](https://complexsystemsintelligence.github.io/graphclust/installation.html): requirements and optional extras.

- [Example gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/index.html): the **example gallery**, one runnable script per method, each downloadable as a Jupyter notebook.

- [The book](https://complexsystemsintelligence.github.io/graphclust/book.html): the **book***Graph-Based Clustering and Data Visualization in Python*.

- [API reference](https://complexsystemsintelligence.github.io/graphclust/api/index.html): the API reference.

- [Migrating from the MATLAB toolbox](https://complexsystemsintelligence.github.io/graphclust/migration.html): coming from the MATLAB toolbox.
