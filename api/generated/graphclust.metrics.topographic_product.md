> Topographic product of Bauer and Pawelzik (1992) between node vectors and their map positions. P=frac1n(n-1)Σ_jΣ_k=1^n-1log P_3(j,k). Values near 0 indicate a map dimension that matches the data;

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.metrics.topographic_product.html

# graphclust.metrics.topographic_product

graphclust.metrics.topographic_product(*nodes*, *positions*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/metrics.html#topographic_product)

Topographic product of Bauer and Pawelzik (1992) between node vectors and their map positions.

$P=\frac{1}{n(n-1)}\sum_j\sum_{k=1}^{n-1}\log P_3(j,k)$. Values near 0 indicate a map dimension that matches the data; negative values a map that is too small (folded), positive values one that is too large.
