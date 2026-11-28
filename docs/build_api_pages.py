"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("graphclust.graphs", "Graphs from data", "Neighborhood graphs, spanning trees, shared neighbors and geodesic distances."),
    ("graphclust.vq", "Vector quantization and topology learning", "LBG, neural gas, topology representing networks and growing networks."),
    ("graphclust.cluster", "Graph-based clustering", "MST, hybrid MST-Gath-Geva, HDBSCAN*, Jarvis-Patrick, fuzzy neighborhood similarity, SNN, density peaks, spectral and community clustering."),
    ("graphclust.fuzzy", "Gath-Geva clustering", "Fuzzy maximum likelihood clustering used by the hybrid MST algorithm."),
    ("graphclust.validity", "Cluster validity", "Dunn-MST, Fukuyama-Sugeno, fuzzy hypervolume, DBCV, eigengap and clustering rate."),
    ("graphclust.vat", "Visual assessment of cluster tendency", "VAT and iVAT."),
    ("graphclust.manifold", "Mappings", "Distance-, neighborhood- and topology-based maps and neighbor-graph embeddings."),
    ("graphclust.metrics", "Quality of maps", "Stress, trustworthiness, continuity and the co-ranking framework."),
    ("graphclust.datasets", "Data sets", "Synthetic generators and bundled example data."),
    ("graphclust.plotting", "Plotting helpers", "Graph, partition, dendrogram, VAT, component-plane and quality-curve plots."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "data"


def main():
    index = ["API reference", "=" * 13, "", "The public API of ``graphclust`` by module. Every estimator follows the scikit-learn conventions (``fit`` / ``fit_predict`` / ``fit_transform``); the notation of the docstrings is the one of the :doc:`book <../book>`.", "", ".. toctree::", "   :maxdepth: 1", ""]
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = list(getattr(mod, "__all__", []))
        classes = [n for n in names if kind(getattr(mod, n)) == "class"]
        funcs = [n for n in names if kind(getattr(mod, n)) == "function"]
        data = [n for n in names if kind(getattr(mod, n)) == "data"]
        slug = modname.split(".")[-1]
        lines = [f"``{modname}``", "=" * (len(modname) + 4), "", f".. currentmodule:: {modname}", "", f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, items, tmpl in [("Classes", classes, "autosummary/class.rst"), ("Functions", funcs, "autosummary/function.rst"), ("Constants", data, None)]:
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/"]
            if tmpl:
                lines.append(f"   :template: {tmpl}")
            lines.append("")
            lines += [f"   {n}" for n in items]
            lines.append("")
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


if __name__ == "__main__":
    main()
