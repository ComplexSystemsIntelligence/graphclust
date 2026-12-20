> Reordered dissimilarity image and the permutation. Fuzzy neighborhood similarity: MDS, VAT and dendrogram

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.vat.vat.html

# graphclust.vat.vat

graphclust.vat.vat(*D*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/vat.html#vat)

Reordered dissimilarity image and the permutation.

Examples

```
>>> import numpy as np
>>> D = np.abs(np.subtract.outer([0, 5, 1, 6], [0, 5, 1, 6])).astype(float)
>>> vat(D)[1].tolist()
[0, 2, 1, 3]

```

## Examples using `graphclust.vat.vat`

!

[Fuzzy neighborhood similarity: MDS, VAT and dendrogram](https://complexsystemsintelligence.github.io/graphclust/auto_examples/04_neighborhoods/plot_02_fuzzy_similarity.html)

Fuzzy neighborhood similarity: MDS, VAT and dendrogram

!

[VAT and iVAT images](https://complexsystemsintelligence.github.io/graphclust/auto_examples/05_assessment/plot_01_vat_ivat.html)

VAT and iVAT images
