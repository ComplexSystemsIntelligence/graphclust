> Non-metric (ordinal) MDS (Kruskal 1964): preserves the rank order of the dissimilarities. The map distances are fitted to monotone transformations (disparities) of the dissimilarities by isotonic regression inside SMACOF;

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.manifold.NonMetricMDS.html

# graphclust.manifold.NonMetricMDS

classgraphclust.manifold.NonMetricMDS(*n_components=2*, ***, *dissimilarity='euclidean'*, *max_iter=300*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/manifold.html#NonMetricMDS)

Bases: `_Mapper`

Non-metric (ordinal) MDS (Kruskal 1964): preserves the rank order of the dissimilarities.

The map distances are fitted to monotone transformations (disparities) of the dissimilarities by isotonic regression inside SMACOF; started from classical MDS. Kruskal’s stress-1 is reported in `stress_`. The solution is rescaled to fit the dissimilarities in least squares, so that distance measures remain comparable with metric maps.
