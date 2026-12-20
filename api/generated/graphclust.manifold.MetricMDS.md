> Metric multidimensional scaling. method="classical" solves the eigenproblem of classical_mds(); method="smacof" minimizes the raw stress Σ_i<j(d^*_ij-d_ij)^2 by majorization (de Leeuw), started from the classical solution.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.MetricMDS.html

# graphclust.manifold.MetricMDS

classgraphclust.manifold.MetricMDS(*n_components=2*, ***, *method='smacof'*, *dissimilarity='euclidean'*, *max_iter=300*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/manifold.html#MetricMDS)

Bases: `_Mapper`

Metric multidimensional scaling.

`method="classical"` solves the eigenproblem of [`classical_mds()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.classical_mds.html#graphclust.manifold.classical_mds); `method="smacof"` minimizes the raw stress $\sum_{i<j}(d^*_{ij}-d_{ij})^2$ by majorization (de Leeuw), started from the classical solution. `dissimilarity="precomputed"` accepts any distance matrix, e.g. geodesic distances.
