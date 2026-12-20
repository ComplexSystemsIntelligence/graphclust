> All-pairs shortest-path (graph, geodesic) distances with Dijkstra’s algorithm. Weighted symmetric graph, e.g. from knn_graph() or the adjacency_ of a topology learner.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.geodesic_distances.html

# graphclust.graphs.geodesic_distances

graphclust.graphs.geodesic_distances(*graph*, ***, *points=None*, *connect=False*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/graphs.html#geodesic_distances)

All-pairs shortest-path (graph, geodesic) distances with Dijkstra’s algorithm.

Parameters:

**graph**`sparse``matrix``of``shape` (`n`, `n`)

Weighted symmetric graph, e.g. from [`knn_graph()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.knn_graph.html#graphclust.graphs.knn_graph) or the `adjacency_` of a topology learner.

**points**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n`, `n_features`), `optional`

Coordinates of the nodes; needed when `connect=True`.

**connect**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Join the components first with [`connect_components()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.connect_components.html#graphclust.graphs.connect_components) so that all distances are finite.

## Examples using `graphclust.graphs.geodesic_distances`

!

[Geodesic distances on a neighborhood graph](https://complexsystemsintelligence.github.io/graphclust/auto_examples/01_graphs/plot_02_geodesic_distances.html)

Geodesic distances on a neighborhood graph

!

[Combining quantization, distance and mapping](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_01_combinations.html)

Combining quantization, distance and mapping

!

[Quantitative comparison of topology-based maps](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_02_compare_maps.html)

Quantitative comparison of topology-based maps

!

[Mapping real data: Wine and Wisconsin breast cancer](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_03_real_data.html)

Mapping real data: Wine and Wisconsin breast cancer
