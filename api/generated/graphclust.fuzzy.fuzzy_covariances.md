> Centers v_i and fuzzy covariance matrices With a crisp partition (U from labels_to_membership()) and m = 1 these are the cluster means and (biased) covariance matrices.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.fuzzy.fuzzy_covariances.html

# graphclust.fuzzy.fuzzy_covariances

graphclust.fuzzy.fuzzy_covariances(*X*, *U*, *m=1.0*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/fuzzy.html#fuzzy_covariances)

Centers $\mathbf{v}_i$ and fuzzy covariance matrices

$$
\mathbf{F}_i=\frac{\sum_k\mu_{ik}^m(\mathbf{x}_k-\mathbf{v}_i)(\mathbf{x}_k-\mathbf{v}_i)^T}{\sum_k\mu_{ik}^m}.
$$

With a crisp partition (`U` from [`labels_to_membership()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.fuzzy.labels_to_membership.html#graphclust.fuzzy.labels_to_membership)) and `m=1` these are the cluster means and (biased) covariance matrices.
