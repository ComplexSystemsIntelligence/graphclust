> Number of shared k-nearest neighbors m_ij=|A_icap A_j| for every pair. Returns a dense integer matrix and the neighbor index array.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.shared_neighbor_counts.html

# graphclust.graphs.shared_neighbor_counts

graphclust.graphs.shared_neighbor_counts(*X*, *k=10*, ***, *include_self=True*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/graphs.html#shared_neighbor_counts)

Number of shared $k$-nearest neighbors $m_{ij}=|A_i\cap A_j|$ for every pair.

Returns a dense integer matrix and the neighbor index array. With `include_self=True` every sample is counted as its own neighbor, the convention of the original Jarvis–Patrick implementation.
