> Gath–Geva (fuzzy maximum likelihood estimates) clustering. The distance of sample k from cluster i is inversely proportional to the Gaussian likelihood,

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.fuzzy.GathGeva.html

# graphclust.fuzzy.GathGeva

classgraphclust.fuzzy.GathGeva(*n_clusters=3*, ***, *m=2.0*, *tol=0.0001*, *max_iter=100*, *init='random'*, *reg=1e-06*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/fuzzy.html#GathGeva)

Bases: [`ClusterMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClusterMixin.html#sklearn.base.ClusterMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Gath–Geva (fuzzy maximum likelihood estimates) clustering.

The distance of sample $k$ from cluster $i$ is inversely proportional to the Gaussian likelihood,

$$
D^2_{ik}=\frac{\sqrt{\det\mathbf{F}_i}}{\alpha_i}\exp\!\Big(\tfrac12
(\mathbf{x}_k-\mathbf{v}_i)^T\mathbf{F}_i^{-1}(\mathbf{x}_k-\mathbf{v}_i)\Big),
$$

with prior $\alpha_i=\frac1N\sum_k\mu_{ik}$, and the memberships are $\mu_{ik}=1/\sum_j(D_{ik}/D_{jk})^{2/(m-1)}$ (all evaluated in the log domain). GG is very sensitive to its initial partition, which is why the hybrid MST algorithm supplies one.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-4

Stop when the largest membership change is below `tol`.

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**init**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`n_samples`, `n_clusters`) `or` “random”, default=”random”

Initial membership matrix (rows are normalized).

**reg**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-6

Ridge added to the covariance matrices (relative to their trace).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState) or [`None`](https://docs.python.org/3/builtins/constants.html#None)
