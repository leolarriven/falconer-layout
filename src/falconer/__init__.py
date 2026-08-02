"""falconer — Falconer distance-set criterion for graph layout quality.

Inspired by Hong Wang's Fields Medal 2026 work on the Falconer distance
set problem (arXiv:1808.09346).

Quick usage::

    from falconer import evaluate_layout, select_best_layout
    result = evaluate_layout(G, layout="diffusion")
    print(result)  # {'dim_h': 0.72, 'passes': False, ...}

    best = select_best_layout(G)
    print(best["name"], best["dim_h"])  # 'diffusion', 1.10
"""

from .criterion import falconer_criterion, s_energy
from .dimension import fractal_dimension, correlation_dimension, ph_dimension
from .layouts import spring_layout, mds_layout, spectral_layout, LAYOUTS
from .metrics import pairwise_distances, graph_distances, unique_ratio, distance_entropy
from .discrepancy import star_discrepancy, discrepancy_scaling, discrepancy_proxy
from .intrinsic import twonn_intrinsic_dimension, l2n2_intrinsic_dimension, can_satisfy_falconer_2d
from .diffusion import diffusion_layout, optimal_diffusion_scale, multi_scale_diffusion_layout

import networkx as nx

# Register new layouts
LAYOUTS["diffusion"] = diffusion_layout


def evaluate_layout(
    G: nx.Graph,
    layout: str = "spring",
    d: int = 2,
    seed: int = 42,
) -> dict:
    """Evaluate a graph layout using the Falconer criterion.

    Parameters
    ----------
    G : networkx.Graph
        The input graph.
    layout : str
        One of "spring", "mds", "spectral".
    d : int
        Embedding dimension for the Falconer criterion.
    seed : int
        Random seed (used by spring layout).

    Returns
    -------
    dict with keys:
        name       : layout name
        dim_h      : fractal dimension
        threshold  : d/2
        passes     : bool
        ratio      : dim_H / threshold
        unique     : fraction of distinct Euclidean distances
        entropy    : Shannon entropy of distance distribution
        positions  : (N, d) array of node positions
    """
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout '{layout}'. Choose from {list(LAYOUTS)}")

    kwargs = {}
    if layout == "spring":
        kwargs["seed"] = seed

    fn = LAYOUTS[layout]
    positions = fn(G, **kwargs)

    crit = falconer_criterion(positions, d=d)

    return {
        "name": layout,
        "dim_h": crit["dim_h"],
        "threshold": crit["threshold"],
        "passes": crit["passes"],
        "ratio": crit["ratio"],
        "unique": unique_ratio(positions),
        "entropy": distance_entropy(positions),
        "positions": positions,
    }


def select_best_layout(
    G: nx.Graph,
    d: int = 2,
    seed: int = 42,
) -> dict:
    """Try all available layouts and return the one with highest dim_H.

    Parameters
    ----------
    G : networkx.Graph
        The input graph.
    d : int
        Embedding dimension.
    seed : int
        Random seed.

    Returns
    -------
    dict with keys:
        name       : best layout name
        dim_h      : fractal dimension of the best layout
        passes     : bool — True if the best layout passes the criterion
        best       : full evaluate_layout() result for the winner
        all        : list of all evaluate_layout() results, sorted by dim_H
        warning    : str or None — warning if no layout passes
    """
    results = []
    for name in LAYOUTS:
        r = evaluate_layout(G, layout=name, d=d, seed=seed)
        results.append(r)

    results.sort(key=lambda r: r["dim_h"], reverse=True)
    best = results[0]

    warning = None
    if not best["passes"]:
        warning = (
            f"No layout passes the Falconer criterion in {d}D "
            f"(best: {best['name']} with dim_H={best['dim_h']:.3f}, "
            f"need > {d/2:.1f}). The graph may be too small or have "
            f"intrinsically low-dimensional structure."
        )

    return {
        "name": best["name"],
        "dim_h": best["dim_h"],
        "passes": best["passes"],
        "best": best,
        "all": results,
        "warning": warning,
    }


__all__ = [
    # Core
    "evaluate_layout",
    "select_best_layout",
    "falconer_criterion",
    "s_energy",
    "fractal_dimension",
    # Layouts
    "spring_layout",
    "mds_layout",
    "spectral_layout",
    "diffusion_layout",
    "LAYOUTS",
    # Metrics
    "pairwise_distances",
    "graph_distances",
    "unique_ratio",
    "distance_entropy",
    "star_discrepancy",
    "discrepancy_scaling",
    "discrepancy_proxy",
    # Intrinsic dimension
    "twonn_intrinsic_dimension",
    "l2n2_intrinsic_dimension",
    "can_satisfy_falconer_2d",
    # Diffusion
    "optimal_diffusion_scale",
    "multi_scale_diffusion_layout",
]
