# 4 Clustering with spanning trees

> The minimal spanning tree connects all samples with the shortest possible set of edges, and removing its longest edges separates clusters of any shape.

Source: https://complexsystemsintelligence.github.io/graphclust/book/04-clustering-with-spanning-trees.html

## Chapter 4
Clustering with spanning trees

The minimal spanning tree connects all samples with the shortest possible set of edges, and removing its longest edges separates clusters of any shape. This chapter presents Zahn’s classical criteria for inconsistent edges, the cluster validity indices that judge tree partitions, the hybrid MST–Gath–Geva algorithm that cuts chains by a volume criterion and turns the tree clusters into a mixture of Gaussians, and HDBSCAN*, which builds the tree from density-corrected distances and selects clusters by their persistence. The density-based validity index DBCV completes the chapter.

### 4.1 Problem and idea

Removing c−1 edges from a tree leaves c subtrees, which are natural candidate clusters: every sample in a subtree can be reached from every other by short steps, and the subtrees are separated by at least the length of the removed edges. Since the tree has only N−1 edges, finding a good partition reduces to choosing a few edges among N−1 candidates. Zahn [[9](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@zahn:1971)] called the edges to remove inconsistent and proposed to recognize them by their length relative to the other edges, either all of them or those nearby.

Two difficulties remain (fig. [4.1]). Groups of different density have tree edges of different typical length, so a global threshold either cuts the sparse group or leaves the dense groups merged; a local comparison helps. More seriously, a thin chain of samples between two groups keeps every edge short, so no length criterion fires: the chaining effect of single linkage. The hybrid algorithm of Vathy-Fogarassy, Feil, and Abonyi [[2](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@vathy:2005:mst)] breaks chains with a second criterion based on the volume of the clusters; HDBSCAN* [[7](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@campello:2013:hdbscan)] breaks them by lengthening edges in sparse regions before the tree is built.

![Figure 4.1](https://complexsystemsintelligence.github.io/graphclust/book/main_web5x.svg)

Figure 4.1. The chaining effect and the volume criterion. A thin chain keeps all tree edges short; measuring the volume of the clusters reveals that the union of two groups and a chain is a poor cluster.

### 4.2 Theory

#### 4.2.1 Zahn’s inconsistent edges

Let T be the Euclidean MST of the data with edge lengths we. Zahn’s first criterion declares an edge inconsistent if it is much longer than the average edge,

| we>λ1N−1∑e′∈Twe′, | (4.1) |
|---|---|

with a user-chosen factor λ (typically 2 to 3). The second criterion compares the edge with the mean length w¯e(d) of the tree edges within d steps of its end points (the edge itself excluded) and declares it inconsistent if we>λw¯e(d). The local criterion detects the boundary between a dense and a sparse group, because the edges around the boundary edge belong to the dense group. Both criteria remove edges in the order of decreasing length; the removal of the c−1 longest edges without any criterion is single-linkage clustering [[38](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@gower:1969:mst)].

#### 4.2.2 Validity of tree partitions

Because the tree can be cut at any number of places, the number of clusters must be decided by an index. Three indices fit tree clustering particularly well.

Dunn-like index with MST diameters. Dunn’s index [[53](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@dunn:1974:validity)] divides the smallest distance between clusters by the largest cluster diameter. For elongated clusters the ordinary diameter (the largest within-cluster distance) is misleading; Pal and Biswas [[54](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@pal:1997:graph)] replaced it by the length of the longest path in the minimal spanning tree of the cluster,

| DMST=min⁡l≠mmin⁡x∈Cl,x′∈Cm‖x−x′‖max⁡ldiamMST(Cl), | (4.2) |
|---|---|

which measures the extent of a cluster along its own backbone. Large values indicate compact, well-separated clusters.

Fukuyama–Sugeno index. For a fuzzy or crisp partition with centers vi and memberships μik, the index ∑ ⁡k ∑iμikm( ‖xk−vi‖2− ‖vi−x¯‖2) [[55](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@fukuyama:1989:validity)] subtracts the separation of the centers from the compactness of the clusters; Varma and Simon [[56](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@varma:2004:mst)] used it to decide which MST edge to remove.

Fuzzy hypervolume. With the fuzzy covariance matrices

| Fi=∑kμikm(xk−vi)(xk−vi)T∑kμikm, | (4.3) |
|---|---|

the hypervolume of cluster i is Vi=det ⁡Fi and the total fuzzy hypervolume is FHV=∑ ⁡iVi [[57](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@gath:1989)]. For a crisp partition μik∈{0,1} and m=1, Fi is the ordinary covariance matrix of the cluster. A compact Gaussian group has a small volume; the union of two groups, with or without a chain between them, has a large one. Small FHV indicates a good partition.

#### 4.2.3 The hybrid MST–Gath–Geva algorithm

The hybrid algorithm [[2](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@vathy:2005:mst)] grows a binary tree of clusters by repeated splitting of the MST (algorithm [4.1]). In every step it selects the current cluster with the largest hypervolume and splits it by one of three criteria, tried in order: Zahn’s global criterion, Zahn’s local criterion, and—if neither finds an inconsistent edge—the edge of the cluster’s subtree whose removal yields the smallest total hypervolume. The third criterion evaluates all Nl−1 edges of the selected subtree. With running sums of x and xxT accumulated over the subtrees of a rooted tree, the covariance matrices of both sides of every possible cut are obtained in O(NlD2) time together, so the exhaustive search is cheap.

Cutting continues until a maximal number of clusters cmax ⁡ is reached. If the true number is unknown, cmax ⁡ is chosen somewhat larger and the clusters are merged afterwards, for instance by single linkage of the cluster centers. The tree partition can be used directly, but it is crisp and nonparametric. When a compact description is wanted, it initializes Gath–Geva clustering [[57](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@gath:1989)], the fuzzy counterpart of a Gaussian mixture, in which the distance of sample k from cluster i is inversely proportional to the Gaussian likelihood,

| Dik2=det⁡Fiαiexp⁡(12(xk−vi)TFi−1(xk−vi)),αi=1N∑kμik, | (4.4) |
|---|---|

and memberships and parameters are updated alternately, with

| μik=[∑j=1c(Dik∕Djk)2∕(m−1)]−1. | (4.5) |
|---|---|

Gath–Geva converges quickly but is notoriously sensitive to its starting partition; the tree partition, whose clusters are by construction compact and pure, is an excellent start.

![Algorithm](https://complexsystemsintelligence.github.io/graphclust/book/main_web6x.svg)

In a nutshell: Hybrid MST–Gath–Geva clustering

- Combines the shape freedom of the MST with the compact parametric description of a Gaussian mixture.
- Zahn’s criteria separate well-separated groups; the volume criterion cuts chains and bends that no length criterion detects.
- Parameters: cmax ⁡ (choose generously and merge), λ, a minimal cluster size, the fuzziness m of Gath–Geva.
- The tree partition solves the initialization problem of Gath–Geva; the Gath–Geva result adds memberships and covariance matrices.

#### 4.2.4 HDBSCAN*: a density-corrected tree

Density-based clustering, in the tradition of DBSCAN [[58](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@ester:1996:dbscan)], defines clusters as regions of high density separated by regions of low density. Campello, Moulavi, and Sander [[7](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@campello:2013:hdbscan), [10](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@campello:2015:hdbscan)] showed that the entire hierarchy of DBSCAN partitions over all density thresholds is encoded in one minimal spanning tree. Let the core distanceκ(x) be the distance of x to its ms-th nearest neighbor (the sample itself counted) and define the mutual reachability distance

| dmr(x,x′)=max⁡{κ(x),κ(x′),‖x−x′‖}. | (4.6) |
|---|---|

In dense regions dmr equals the Euclidean distance; in sparse regions it is inflated to the local core distance. The MST of the complete graph with weights dmr is the single-linkage hierarchy of this density-adjusted distance. A chain of samples between two groups is sparse, its core distances are large, and its edges become long: exactly what Zahn’s criteria lacked.

The hierarchy is then simplified. Proceeding from the root (all samples) towards the leaves with increasing density level λ=1∕dmr, a split that cuts off fewer than mc samples (the minimal cluster size) is interpreted as samples leaving the cluster rather than a new cluster appearing. In the resulting condensed tree every cluster C is born at some level λbirth(C) and loses its samples at levels λx; its stability is

| S(C)=∑x∈C(λx−λbirth(C)). | (4.7) |
|---|---|

Clusters are selected bottom-up by excess of mass: a cluster is kept if its stability exceeds the summed stability of its selected descendants, otherwise the descendants are kept. Samples that do not belong to any selected cluster are labeled noise. HDBSCAN* thus answers three questions that Zahn’s method leaves open: which edges to cut (by density level), how many clusters (by stability), and which samples are outliers.

In a nutshell: HDBSCAN*

- The MST of mutual reachability distances encodes all density-based partitions at once.
- Clusters are chosen by stability over density levels; the number of clusters follows.
- Parameters: minimal cluster size mc and the neighbor count ms of the core distance (default ms=mc).
- Returns noise labels and membership strengths; works on any distance and in moderate dimension.

#### 4.2.5 Density-based validity

Indices built on centers and variances reward spherical clusters. DBCV [[11](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@moulavi:2014:dbcv)] evaluates density-separated clusters of any shape with the same machinery as HDBSCAN*. Within each cluster an all-points core distance is computed (an average of inverse distances to all other members raised to the power of the dimension), the mutual reachability MST of the cluster is built, and its largest internal edge measures the density sparseness of the cluster. The smallest mutual reachability distance between internal nodes of two clusters measures their density separation. The validity of cluster Cl is

| V(Cl)=sep(Cl)−sparse(Cl)max⁡{sep(Cl),sparse(Cl)}, | (4.8) |
|---|---|

with sep(Cl) the separation to the nearest other cluster, and DBCV is the size-weighted average of V(Cl), with noise samples counted in the total. It ranges from −1 to 1; larger is better.

### 4.3 Using it in graphclust

graphclust.cluster

MSTClustering(n_clusters=None, lambda_=2.0, criterion="both", depth=2, min_cluster_size=1): Zahn’s method; criterion=None with n_clusters gives single linkage. HybridMSTGG(max_clusters, lambda_=2.0, depth=2, min_cluster_size=None, gath_geva=True, m=2.0): attributes tree_labels_, labels_, membership_, cluster_centers_, covariances_, split_history_. HDBSCANStar(min_cluster_size=5, min_samples=None): labels_ (noise −1), probabilities_, mst_, condensed_tree_. GathGeva is in graphclust.fuzzy; dunn_mst_index, fukuyama_sugeno, fuzzy_hypervolume, dbcv, clustering_rate in graphclust.validity.

The hybrid algorithm reports which criterion produced each split:

```
model = HybridMSTGG(max_clusters=4, lambda_=2.5, m=2.0).fit(X)
for step in model.split_history_:
    print(step["criterion"], "cut of cluster", step["cluster"], "volumes", np.round(step["volumes"], 4))
print("clustering rate:", clustering_rate(y, model.labels_))

```

### 4.4 Examples

#### 4.4.1 The chaining effect

The ChainLink data (make_chainlink) consist of three compact groups, two of which are connected by a chain of fifteen samples. Figure [4.2] shows the MST and two classical results. Zahn’s criteria with λ=2 detach the lower group, broken into two pieces, but leave the two chained groups together; increasing λ only reduces the number of pieces. Removing the three longest edges (single linkage with four clusters) isolates individual samples instead of cutting the chain.

![Figure 4.2](https://complexsystemsintelligence.github.io/graphclust/book/figures/03_trees/plot_01_mst_zahn_1.png)

Figure 4.2. Classical MST clustering of the ChainLink data. Neither Zahn’s criteria nor single linkage cut the chain between the two groups on the left and right.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/graphclust/blob/gh-pages/notebooks/auto_examples/03_trees/plot_01_mst_zahn.ipynb)[Example `plot_01_mst_zahn.py` in the gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_01_mst_zahn.html)

#### 4.4.2 Hybrid MST–Gath–Geva clustering

With cmax ⁡=4 and λ=2.5 the hybrid algorithm first removes the long edge to the lower group (global criterion) and then cuts the chained cluster twice by the volume criterion, once at each end of the chain (fig. [4.3]). Gath–Geva started from this partition describes the two groups, the lower group, and the chain by Gaussians; 74 of the 75 samples are assigned correctly (98.7%).

![Figure 4.3](https://complexsystemsintelligence.github.io/graphclust/book/figures/03_trees/plot_02_hybrid_mst_gg_1.png)

Figure 4.3. Hybrid MST–Gath–Geva clustering of the ChainLink data. The volume criterion cuts the chain at both ends; Gath–Geva turns the crisp partition into fuzzy Gaussian clusters, drawn as membership contours.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/graphclust/blob/gh-pages/notebooks/auto_examples/03_trees/plot_02_hybrid_mst_gg.ipynb)[Example `plot_02_hybrid_mst_gg.py` in the gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_02_hybrid_mst_gg.html)

#### 4.4.3 Initialization of Gaussian mixtures for curved clusters

The Curves data contain four arcs. Run with cmax ⁡=10, the hybrid algorithm separates the arcs by Zahn’s criteria and continues to split the most voluminous pieces, so that every arc is covered by two or three roughly ellipsoidal clusters. All pieces are pure; after Gath–Geva fine tuning, 98.4% of the samples are in a cluster dominated by their own arc, against 87.0% when Gath–Geva starts from random memberships (fig. [4.4]). The single linkage dendrogram of the ten centers shows which pieces belong together.

![Figure 4.4](https://complexsystemsintelligence.github.io/graphclust/book/figures/03_trees/plot_03_curves_initialization_1.png)

Figure 4.4. Hybrid initialization of Gath–Geva on curved clusters. Started from the tree partition, the Gaussian clusters respect the arcs; started at random, several clusters straddle two arcs.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/graphclust/blob/gh-pages/notebooks/auto_examples/03_trees/plot_03_curves_initialization.ipynb)[Example `plot_03_curves_initialization.py` in the gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_03_curves_initialization.html)

#### 4.4.4 The Iris data

On the four Iris measurements, the global criterion separates setosa, and the volume criterion divides the remaining cluster into versicolor and virginica. With a minimal cluster size of ten samples, 145 of the 150 flowers are grouped correctly (96.7%), both by the tree partition and after Gath–Geva (fig. [4.5]); without the size limit the volume criterion splits off eight border samples instead.

![Figure 4.5](https://complexsystemsintelligence.github.io/graphclust/book/figures/03_trees/plot_04_iris_1.png)

Figure 4.5. Hybrid MST–Gath–Geva clustering of the Iris data, shown by classical MDS. The two overlapping species are separated by the volume criterion.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/graphclust/blob/gh-pages/notebooks/auto_examples/03_trees/plot_04_iris.ipynb)[Example `plot_04_iris.py` in the gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_04_iris.html)

#### 4.4.5 HDBSCAN* and DBCV

Figure [4.6] applies HDBSCAN* to the Variety data. The MST of mutual reachability distances links the outlier and the sparse group by long edges. With a minimal cluster size of eight, three clusters are selected and the outlier is labeled noise; counting the noise label as an error, 98% of the samples are clustered correctly. DBCV rates this partition at 0.42, while Zahn’s partition of the same data, which splits off small fragments, scores 0.04.

![Figure 4.6](https://complexsystemsintelligence.github.io/graphclust/book/figures/03_trees/plot_05_hdbscan_1.png)

Figure 4.6. HDBSCAN* on the Variety data. Density-corrected edge lengths make the outlier and the sparse group stand out; noise samples are gray.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/graphclust/blob/gh-pages/notebooks/auto_examples/03_trees/plot_05_hdbscan.ipynb)[Example `plot_05_hdbscan.py` in the gallery](https://complexsystemsintelligence.github.io/graphclust/auto_examples/03_trees/plot_05_hdbscan.html)

### 4.5 Further reading

Zahn’s paper [[9](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@zahn:1971)] discusses many more criteria than the two used here, and Gower and Ross [[38](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@gower:1969:mst)] establish the link to single linkage. The hybrid algorithm and its fuzzy similarity of clusters are described by Vathy-Fogarassy, Feil, and Abonyi [[2](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@vathy:2005:mst)]; Gath and Geva [[57](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@gath:1989)] introduce the fuzzy maximum likelihood estimates and the hypervolume. Campello et al. [[10](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@campello:2015:hdbscan)] give the full theory of HDBSCAN*, including outlier scores; McInnes, Healy, and Astels [[59](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@mcinnes:2017:hdbscan)] describe an efficient implementation. DBCV is introduced by Moulavi et al. [[11](https://complexsystemsintelligence.github.io/graphclust/book/bibliography.html#cite.0@moulavi:2014:dbcv)].
