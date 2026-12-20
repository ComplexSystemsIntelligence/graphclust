> Common interface of the vector quantizers and topology learners. Geodesic distances between the nodes along adjacency_ (components joined if connect).

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.BaseTopologyLearner.html

# graphclust.vq.BaseTopologyLearner

classgraphclust.vq.BaseTopologyLearner[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#BaseTopologyLearner)

Bases: [`ClusterMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClusterMixin.html#sklearn.base.ClusterMixin), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Common interface of the vector quantizers and topology learners.

graph_distances(*connect=True*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#BaseTopologyLearner.graph_distances)

Geodesic distances between the nodes along `adjacency_` (components joined if `connect`).

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#BaseTopologyLearner.predict)

Index of the nearest node (best matching unit) of every sample.

quantization_error(*X*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#BaseTopologyLearner.quantization_error)

Mean squared distance of the samples to their nearest node, $\frac1N\sum_k\min_i\|\mathbf{x}_k-\mathbf{w}_i\|^2$.

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#BaseTopologyLearner.transform)

Euclidean distances of the samples to every node, shape (n_samples, n_nodes).
