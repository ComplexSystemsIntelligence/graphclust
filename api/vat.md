> Visual assessment of cluster tendency. vat() (Bezdek and Hathaway 2002) reorders a dissimilarity matrix along the order in which Prim’s algorithm adds the samples to the minimal spanning tree;

Source: https://complexsystemsintelligence.github.io/graphclust/api/vat.html

# `graphclust.vat`

Visual assessment of cluster tendency.

[`vat()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html#graphclust.vat.vat) (Bezdek and Hathaway 2002) reorders a dissimilarity matrix along the order in which Prim’s algorithm adds the samples to the minimal spanning tree; clusters then appear as dark blocks on the diagonal of the image. [`ivat()`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.ivat.html#graphclust.vat.ivat) (Havens and Bezdek 2012) replaces every dissimilarity by the largest edge on the MST path between the two samples (the minimax path distance), which sharpens the blocks considerably for elongated or chained clusters. Both work on any dissimilarity, e.g. Euclidean, geodesic or fuzzy neighborhood distances.

VAT and iVAT.

## Functions

| [`ivat`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.ivat.html#graphclust.vat.ivat)(D) | Improved VAT image: minimax (largest MST edge on the path) distances in VAT order. |
|---|---|
| [`vat`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html#graphclust.vat.vat)(D) | Reordered dissimilarity image and the permutation. |
| [`vat_order`](https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat_order.html#graphclust.vat.vat_order)(D) | VAT ordering (Prim's order starting from an end point of the largest dissimilarity) and the MST edge weight by which every sample was attached (`0` for the first). |
