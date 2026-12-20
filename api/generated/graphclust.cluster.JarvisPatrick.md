> Jarvis–Patrick shared nearest neighbor clustering (1973). Two samples are linked when each is among the other’s k nearest neighbors and they share at least min_shared neighbors;

Source: https://complexsystemsintelligence.github.io/graphclust/api/generated/graphclust.cluster.JarvisPatrick.html

# graphclust.cluster.JarvisPatrick

classgraphclust.cluster.JarvisPatrick(*k=8*, *min_shared=4*, ***, *include_self=True*)[[source]](https://complexsystemsintelligence.github.io/graphclust/_modules/graphclust/cluster.html#JarvisPatrick)

Bases: [`ClusterMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClusterMixin.html#sklearn.base.ClusterMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Jarvis–Patrick shared nearest neighbor clustering (1973).

Two samples are linked when each is among the other’s `k` nearest neighbors and they share at least `min_shared` neighbors; the clusters are the connected components of this graph. Singletons can be read as outliers. The result reacts strongly to both integer parameters, which motivated the fuzzy neighborhood similarity.
