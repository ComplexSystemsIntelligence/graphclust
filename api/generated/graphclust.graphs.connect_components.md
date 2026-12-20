> Join the connected components of a graph by its shortest inter-component edges. Repeatedly takes the component of node 0 and links it to the closest node outside it, until the graph is connected (step 2 of TRNMap).

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.graphs.connect_components.html

# graphclust.graphs.connect_components

graphclust.graphs.connect_components(*points*, *adjacency*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/graphs.html#connect_components)

Join the connected components of a graph by its shortest inter-component edges.

Repeatedly takes the component of node 0 and links it to the closest node outside it, until the graph is connected (step 2 of TRNMap). The added edges are weighted by their Euclidean length.
