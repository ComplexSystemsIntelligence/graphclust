# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ágnes Vathy-Fogarassy, János Abonyi
"""graphclust -- graph-based clustering and data visualization in Python.

The Python successor of the MATLAB Graph-Based Clustering and Data
Visualization Toolbox of Ágnes Vathy-Fogarassy and János Abonyi, extended with
the main graph-based methods published since 2013. Modules:

* :mod:`graphclust.graphs` -- neighborhood graphs, spanning trees, geodesic distances
* :mod:`graphclust.vq` -- vector quantization and topology learning (NG, GNG, GWR, TRN, DTRN, WINN, LBG)
* :mod:`graphclust.cluster` -- graph-based clustering (MST, hybrid MST-GG, HDBSCAN*, Jarvis--Patrick,
  fuzzy neighborhood similarity, SNN, density peaks, spectral, Louvain/Leiden)
* :mod:`graphclust.manifold` -- mappings (Sammon, MDS, LPP, SOM, IGG, Isomap, Isotop, CCA/CDA,
  OVI-NG, GNLP-NG, TRNMap, Laplacian eigenmaps, diffusion maps, UMAP, t-SNE)
* :mod:`graphclust.metrics` -- mapping quality (stress, trustworthiness, continuity, co-ranking, R_NX)
* :mod:`graphclust.validity` -- cluster validity (Dunn-MST, FHV, Fukuyama--Sugeno, DBCV)
* :mod:`graphclust.vat` -- visual assessment of cluster tendency (VAT, iVAT)
* :mod:`graphclust.datasets`, :mod:`graphclust.plotting`
"""

from .cluster import (
    DensityPeaks,
    FuzzyNeighborhoodClustering,
    GraphCommunityClustering,
    HDBSCANStar,
    HybridMSTGG,
    JarvisPatrick,
    MSTClustering,
    SharedNearestNeighborClustering,
    SpectralGraphClustering,
    fuzzy_neighborhood_similarity,
)
from .fuzzy import GathGeva
from .manifold import (
    CurvilinearComponentAnalysis,
    DiffusionMap,
    GeodesicNLPNG,
    IncrementalGridGrowing,
    Isomap,
    Isotop,
    LaplacianEigenmap,
    LocalityPreservingProjection,
    MetricMDS,
    NonMetricMDS,
    OnlineVisualizationNG,
    SammonMapping,
    SelfOrganizingMap,
    TRNMap,
    UMAPEmbedding,
    classical_mds,
    tsne,
)
from .vq import (
    LBG,
    DynamicTopologyRepresentingNetwork,
    GrowingNeuralGas,
    GrowWhenRequired,
    NeuralGas,
    TopologyRepresentingNetwork,
    WeightedIncrementalNetwork,
)

__version__ = "1.0"

__all__ = [
    "LBG",
    "CurvilinearComponentAnalysis",
    "DensityPeaks",
    "DiffusionMap",
    "DynamicTopologyRepresentingNetwork",
    "FuzzyNeighborhoodClustering",
    "GathGeva",
    "GeodesicNLPNG",
    "GraphCommunityClustering",
    "GrowWhenRequired",
    "GrowingNeuralGas",
    "HDBSCANStar",
    "HybridMSTGG",
    "IncrementalGridGrowing",
    "Isomap",
    "Isotop",
    "JarvisPatrick",
    "LaplacianEigenmap",
    "LocalityPreservingProjection",
    "MSTClustering",
    "MetricMDS",
    "NeuralGas",
    "NonMetricMDS",
    "OnlineVisualizationNG",
    "SammonMapping",
    "SelfOrganizingMap",
    "SharedNearestNeighborClustering",
    "SpectralGraphClustering",
    "TRNMap",
    "TopologyRepresentingNetwork",
    "UMAPEmbedding",
    "WeightedIncrementalNetwork",
    "__version__",
    "classical_mds",
    "fuzzy_neighborhood_similarity",
    "tsne",
]
