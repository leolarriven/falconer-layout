"""Diffusion-based graph layout using the heat kernel.

The algorithm embeds graph vertices via the eigenvectors of the graph
Laplacian, weighted by the heat kernel :math:`e^{-t \\mu_k}` at a
controllable time scale *t*.

* Small *t* → fine local structure is preserved (high effective dimension).
* Large *t* → only global structure survives (low effective dimension).

References
----------
Coifman & Lafon, "Diffusion Maps", Applied and Computational Harmonic
Analysis, 2007.

Belkin & Niyogi, "Towards a theoretical foundation for Laplacian
based manifold methods", JCSS, 2008.
"""

import numpy as np
import networkx as nx


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _laplacian_eigendecomposition(G: nx.Graph):
    """Return sorted eigenvalues and eigenvectors of the graph Laplacian.

    Eigenvalues are returned in ascending order
    (``0 = μ_1 ≤ μ_2 ≤ … ≤ μ_n``) together with the corresponding
    column eigenvectors.

    Returns
    -------
    eigenvalues : (n,) array
    eigenvectors : (n, n) array — columns are eigenvectors.
    """
    A = nx.to_numpy_array(G, dtype=float)
    D = np.diag(A.sum(axis=1))
    L = D - A
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    return eigenvalues, eigenvectors


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def diffusion_layout(
    G: nx.Graph,
    t: float = 1.0,
    dim: int = 2,
) -> np.ndarray:
    """Embed graph vertices via the heat-kernel diffusion map.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    t : float, optional
        Diffusion time scale.  Controls the trade-off between local
        and global structure.
    dim : int, optional
        Number of embedding dimensions (default 2).

    Returns
    -------
    positions : (N, dim) array
        Diffusion coordinates for each node in *G*.
    """
    eigenvalues, eigenvectors = _laplacian_eigendecomposition(G)

    # Skip the trivial constant mode (μ_1 = 0).
    # Indices 1 … dim correspond to μ_2 … μ_{dim+1}.
    idx = slice(1, dim + 1)
    mu = eigenvalues[idx]
    phi = eigenvectors[:, idx]

    # Heat-kernel weighting: Ψ_t(x)_k = exp(-t μ_k) φ_k(x)
    weights = np.exp(-t * mu)
    positions = phi * weights[np.newaxis, :]
    return positions


def optimal_diffusion_scale(
    G: nx.Graph,
    dim: int = 2,
    t_range: tuple = (0.1, 10.0),
    n_t: int = 20,
) -> float:
    """Find the diffusion time scale that maximises fractal dimension.

    Sweeps a logarithmic grid of *t* values, computes the diffusion
    embedding for each, estimates the box-counting (fractal) dimension
    via :func:`falconer.dimension.fractal_dimension`, and returns the
    *t* that yields the highest dimension.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    dim : int, optional
        Embedding dimension (default 2).
    t_range : tuple of float, optional
        ``(t_min, t_max)`` for the sweep.
    n_t : int, optional
        Number of time scales to sample.

    Returns
    -------
    best_t : float
        The time scale maximising the fractal dimension.
    """
    from .dimension import fractal_dimension

    t_values = np.logspace(
        np.log10(t_range[0]), np.log10(t_range[1]), n_t
    )

    best_t = t_values[0]
    best_dim = -1.0

    for t in t_values:
        pos = diffusion_layout(G, t=t, dim=dim)
        dim_h, _, _ = fractal_dimension(pos, d=dim)
        if dim_h > best_dim:
            best_dim = dim_h
            best_t = float(t)

    return best_t


def multi_scale_diffusion_layout(
    G: nx.Graph,
    dim: int = 2,
    scales: list | None = None,
) -> np.ndarray:
    """Compute a diffusion layout averaged over multiple time scales.

    For each scale the diffusion embedding is computed and the resulting
    position vectors are averaged across scales.  This blends fine and
    global structure into a single layout.

    Parameters
    ----------
    G : nx.Graph
        Input graph.
    dim : int, optional
        Number of embedding dimensions (default 2).
    scales : list of float, optional
        Time scales to average over.  Defaults to
        ``[0.1, 0.5, 1.0, 5.0]``.

    Returns
    -------
    positions : (N, dim) array
        Averaged diffusion coordinates.
    """
    if scales is None:
        scales = [0.1, 0.5, 1.0, 5.0]

    n = G.number_of_nodes()
    accumulator = np.zeros((n, dim), dtype=float)

    for t in scales:
        accumulator += diffusion_layout(G, t=t, dim=dim)

    return accumulator / len(scales)


__all__ = [
    "diffusion_layout",
    "optimal_diffusion_scale",
    "multi_scale_diffusion_layout",
]
