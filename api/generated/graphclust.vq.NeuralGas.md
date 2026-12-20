> Neural gas vector quantization (Martinetz and Schulten 1991). In each iteration a random sample x is drawn, the nodes are ranked by their distance to it (r_j=0 for the nearest) and all of them move towards the sample,

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.NeuralGas.html

# graphclust.vq.NeuralGas

classgraphclust.vq.NeuralGas(*n_nodes=50*, ***, *max_iter=None*, *eps=(0.3,0.05)*, *lam=None*, *init='range'*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vq.html#NeuralGas)

Bases: [`BaseTopologyLearner`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.BaseTopologyLearner.html#graphclust.vq.BaseTopologyLearner)

Neural gas vector quantization (Martinetz and Schulten 1991).

In each iteration a random sample $\mathbf{x}$ is drawn, the nodes are ranked by their distance to it ($r_j=0$ for the nearest) and all of them move towards the sample,

$$
\mathbf{w}_j \leftarrow \mathbf{w}_j + \varepsilon(t)\,e^{-r_j/\lambda(t)}(\mathbf{x}-\mathbf{w}_j),
$$

with exponentially decreasing step size $\varepsilon$ and neighborhood range $\lambda$. The rank-based soft competition makes neural gas far less sensitive to its initialization than k-means. Neural gas itself learns no graph; [`TopologyRepresentingNetwork`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vq.TopologyRepresentingNetwork.html#graphclust.vq.TopologyRepresentingNetwork) adds one.

Parameters:

**n_nodes**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=50

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of adaptation steps $t_{\max}$ (default `200*n_nodes`).

**eps**([`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)), default=(0.3, 0.05)

Initial and final step size.

**lam**([`float`](https://docs.python.org/3/builtins/functions.html#float), [`float`](https://docs.python.org/3/builtins/functions.html#float)), `optional`

Initial and final neighborhood range (default `(0.2*n_nodes,0.01)`).

**init**{“range”, “sample”} `or`[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), default=”range”

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState) or [`None`](https://docs.python.org/3/builtins/constants.html#None)
