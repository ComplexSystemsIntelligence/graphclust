# graphclust — design contract

This document fixes the notation, the API conventions and the code
organisation. Every module, docstring, example and book chapter follows it.

## 1. Notation (docstrings, documentation and book)

| Symbol | Meaning | Code |
|---|---|---|
| $N$, $D$ | number of samples, number of features | `X.shape` |
| $\mathbf{X}$, $\mathbf{x}_k$ | data matrix (rows are samples), $k$-th sample | `X`, `X[k]` |
| $n$, $\mathbf{w}_i$ | number of nodes (representatives), codebook vector of node $i$ | `n_nodes`, `nodes_[i]` |
| $\mathcal{G}=(V,E)$ | graph | symmetric `scipy.sparse.csr_matrix` |
| $d_{ij}$ | Euclidean distance | |
| $\delta_{ij}$ | graph (geodesic) distance | `dist_matrix_` |
| $\mathcal{N}_k(i)$ | $k$ nearest neighbors of sample $i$ | `graphs.knn_indices` |
| $c$, $\mu_{ik}$, $\mathbf{F}_i$ | clusters, memberships, fuzzy covariance matrices | `n_clusters_`, `membership_` (N, c), `covariances_` |
| $q$, $\mathbf{y}_i$ | map dimension, map position | `n_components`, `embedding_` |
| $d^*_{ij}$, $\hat d_{ij}$ | input dissimilarity, map distance | |
| $\rho_{ij}$, $r_{ij}$ | neighborhood ranks in the input space and in the map | |
| $g(t)=g_i(g_f/g_i)^{t/t_{\max}}$ | parameter schedule of online algorithms | tuples `(g_i, g_f)`, `_utils.decay` |

## 2. API conventions

* Every estimator is a scikit-learn estimator: parameters in `__init__`
  without validation, `fit(X, y=None)` returns `self`, fitted attributes end in
  an underscore, `random_state` controls all randomness.
* Graph-valued results are symmetric sparse matrices whose entries are edge
  **lengths** (Euclidean unless stated); similarity-valued graphs say so.
* Topology learners (`graphclust.vq`) set `nodes_`, `adjacency_`, `labels_`,
  `n_nodes_`, `n_edges_` and provide `predict`, `transform`,
  `quantization_error`, `graph_distances`.
* Clusterers set `labels_` (`-1` = noise where applicable) and `n_clusters_`.
* Mappings set `embedding_`; node-based mappings additionally `nodes_`,
  `adjacency_`, `dist_matrix_`, and `transform(X)` returns the position of the
  nearest node.
* Quality measures accept data matrices or, with `precomputed=True`,
  dissimilarity matrices (geodesic distances for manifolds).

## 3. Code organisation

```
src/graphclust/
  _utils.py      helpers (validation, schedules, distances, ranks)
  graphs.py      neighborhood graphs, MST, shared neighbors, geodesic distances
  vq.py          LBG, NG, TRN, GNG, GWR, DTRN, WINN
  fuzzy.py       Gath-Geva, fuzzy covariances and hypervolume
  cluster.py     tree, neighborhood, density, spectral and community clustering
  validity.py    cluster validity indices
  vat.py         VAT, iVAT
  manifold.py    mappings
  metrics.py     quality of maps
  datasets.py    generators and loaders (data/boxlinecircle.txt)
  plotting.py    plotting helpers (Okabe-Ito palette)
```

## 4. Examples and book

Every example lives in `examples/<section>/plot_xx_name.py`, generates or
loads its data, and wraps the code quoted in the book in
`# [snippet:tag]` / `# [/snippet:tag]`. `book/build_figures.py` turns its
figures into `book/figures/<section>/<script>_<n>.pdf`, referenced by
`\exfig`. The visual identity is defined once in `book/cover/brand.tex`.
