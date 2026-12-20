> Trustworthiness M_1(k) and continuity M_2(k) (Venna and Kaski 2001). where U_k(i) are the map neighbors of i that are not its input-space neighbors (ranked r in the input space) and V_k(i) the input-space neighbors missing from…

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.trustworthiness_continuity.html

# graphclust.metrics.trustworthiness_continuity

graphclust.metrics.trustworthiness_continuity(*X_high*, *Y*, *k=10*, ***, *precomputed=False*, *Q=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/metrics.html#trustworthiness_continuity)

Trustworthiness $M_1(k)$ and continuity $M_2(k)$ (Venna and Kaski 2001).

$$
M_1(k)=1-\frac{2}{Nk(2N-3k-1)}\sum_i\sum_{j\in U_k(i)}(r(i,j)-k),\qquad
M_2(k)=1-\frac{2}{Nk(2N-3k-1)}\sum_i\sum_{j\in V_k(i)}(\hat r(i,j)-k),
$$

where $U_k(i)$ are the map neighbors of $i$ that are not its input-space neighbors (ranked $r$ in the input space) and $V_k(i)$ the input-space neighbors missing from the map (ranked $\hat r$ in the map). Low trustworthiness means false neighbors in the display, low continuity means torn neighborhoods.

`k` may be an int or a sequence; arrays are returned for sequences.

## Examples using `graphclust.metrics.trustworthiness_continuity`

!

[Measuring the quality of a map](https://complexsystemsintelligence.github.io/graphclust/auto_examples/05_assessment/plot_02_quality_measures.html)

Measuring the quality of a map

!

[Number of nodes in TRNMap and the mapping quality](https://complexsystemsintelligence.github.io/graphclust/auto_examples/07_topology_maps/plot_04_number_of_nodes.html)

Number of nodes in TRNMap and the mapping quality

!

[UMAP and t-SNE on handwritten digits](https://complexsystemsintelligence.github.io/graphclust/auto_examples/08_neighbor_embedding/plot_02_umap_tsne.html)

UMAP and t-SNE on handwritten digits

!

[Combining quantization, distance and mapping](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_01_combinations.html)

Combining quantization, distance and mapping

!

[Quantitative comparison of topology-based maps](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_02_compare_maps.html)

Quantitative comparison of topology-based maps

!

[Mapping real data: Wine and Wisconsin breast cancer](https://complexsystemsintelligence.github.io/graphclust/auto_examples/09_case_studies/plot_03_real_data.html)

Mapping real data: Wine and Wisconsin breast cancer
