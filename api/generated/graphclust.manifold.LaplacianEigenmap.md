> Laplacian eigenmaps (Belkin and Niyogi 2003). Heat-kernel weights on the symmetric k -NN graph;

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.LaplacianEigenmap.html

# graphclust.manifold.LaplacianEigenmap

classgraphclust.manifold.LaplacianEigenmap(*n_components=2*, ***, *k=10*, *t=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/manifold.html#LaplacianEigenmap)

Bases: `_Mapper`

Laplacian eigenmaps (Belkin and Niyogi 2003).

Heat-kernel weights on the symmetric `k`-NN graph; the embedding consists of the eigenvectors of $\mathbf{L}\mathbf{f}=\lambda\mathbf{D}\mathbf{f}$ belonging to the smallest non-zero eigenvalues: the smoothest functions on the graph.
