> Classical (Torgerson) MDS of a distance matrix. Double-centers the squared distances, B=-tfrac12JD^(2)J, and returns the coordinates E_qLambda_q^1/2 of the q largest eigenpairs. For Euclidean distances this equals PCA.

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.classical_mds.html

# graphclust.manifold.classical_mds

graphclust.manifold.classical_mds(*D*, *n_components=2*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/manifold.html#classical_mds)

Classical (Torgerson) MDS of a distance matrix.

Double-centers the squared distances, $\mathbf{B}=-\tfrac12\mathbf{J}\mathbf{D}^{(2)}\mathbf{J}$, and returns the coordinates $\mathbf{E}_q\boldsymbol{\Lambda}_q^{1/2}$ of the $q$ largest eigenpairs. For Euclidean distances this equals PCA.
