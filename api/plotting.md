> Plotting helpers (matplotlib) with the color scheme used in the book. Graph, partition, dendrogram, VAT, component-plane and quality-curve plots. plot_component_planes (positions, nodes[,...])

Source: https://complexsystemsintelligence.github.io/graphclust/api/plotting.html

# `graphclust.plotting`

Plotting helpers (matplotlib) with the color scheme used in the book.

Graph, partition, dendrogram, VAT, component-plane and quality-curve plots.

## Functions

| [`plot_component_planes`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_component_planes.html#graphclust.plotting.plot_component_planes)(positions, nodes[, ...]) | Component planes: the map once per feature, nodes shaded by that feature of their codebook vector. |
|---|---|
| [`plot_decision_graph`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_decision_graph.html#graphclust.plotting.plot_decision_graph)(rho, delta[, centers, ...]) | Density peaks decision graph (local density against distance to a denser sample). |
| [`plot_dendrogram`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_dendrogram.html#graphclust.plotting.plot_dendrogram)(Z, *[, ax, threshold, title]) | SciPy dendrogram of a linkage matrix with an optional cut line. |
| [`plot_embedding`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_embedding.html#graphclust.plotting.plot_embedding)(Y[, labels, ax, s, title]) | Scatter plot of a 2-D embedding colored by labels (or by a continuous value). |
| [`plot_graph`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_graph.html#graphclust.plotting.plot_graph)(positions, adjacency, *[, X, ...]) | Draw a graph whose nodes have 2-D or 3-D `positions`; optional data cloud `X` in the background. |
| [`plot_partition`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_partition.html#graphclust.plotting.plot_partition)(X, labels, *[, ax, s, title, ...]) | Scatter plot of 2-D (or 3-D) data colored by cluster label (noise `-1` in gray). |
| [`plot_quality_curves`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_quality_curves.html#graphclust.plotting.plot_quality_curves)(curves, *[, k, ax, ...]) | Plot several quality curves (e.g. trustworthiness against k) given as `{name:values}`. |
| [`plot_vat`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.plot_vat.html#graphclust.plotting.plot_vat)(image, *[, ax, title, cmap]) | Show a (i)VAT image: dark diagonal blocks are clusters. |

## Constants

| [`PALETTE`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.plotting.PALETTE.html#graphclust.plotting.PALETTE) | Okabe--Ito colors (color-blind safe), the categorical palette of all figures. |
|---|---|
