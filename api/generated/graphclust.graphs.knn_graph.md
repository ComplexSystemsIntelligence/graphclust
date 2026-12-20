> Symmetric k-nearest-neighbor graph. Samples x_i and x_j are linked when one of them is among the k nearest neighbors of the other (union rule). Proximity graphs and their nesting

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.knn_graph.html

# graphclust.graphs.knn_graph

graphclust.graphs.knn_graph(*X*, *k=5*, *metric='euclidean'*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/graphs.html#knn_graph)

Symmetric $k$-nearest-neighbor graph.

Samples $\mathbf{x}_i$ and $\mathbf{x}_j$ are linked when one of them is among the $k$ nearest neighbors of the other (union rule).

Examples

```
>>> import numpy as np
>>> A = knn_graph(np.arange(10.0).reshape(-1, 1), k=1)
>>> int(A.nnz // 2)
9

```

## Examples using `graphclust.graphs.knn_graph`

!

[Proximity graphs and their nesting](https://complexsystemsintelligence.github.io/graphclust/auto_examples/01_graphs/plot_01_proximity_graphs.html)

Proximity graphs and their nesting

!

[Geodesic distances on a neighborhood graph](https://complexsystemsintelligence.github.io/graphclust/auto_examples/01_graphs/plot_02_geodesic_distances.html)

Geodesic distances on a neighborhood graph

!

[Combining quantization, distance and mapping](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_01_combinations.html)

Combining quantization, distance and mapping
