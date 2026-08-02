"""Falconer distance-set criterion for graph layout quality."""

import numpy as np
from .dimension import correlation_dimension


def falconer_criterion(
    positions,
    d: int = 2,
) -> dict:
    """Evaluate the Falconer criterion for a set of node positions.

    The criterion states: if dim_H(positions) > d/2, then the pairwise
    Euclidean distance set has positive Lebesgue measure — meaning the
    layout preserves a full spectrum of distances.

    Parameters
    ----------
    positions : (N, d) array
        Node coordinates in the layout.
    d : int
        Embedding dimension (default 2 for a plane layout).

    Returns
    -------
    dict with keys:
        dim_h   : estimated fractal (box-counting) dimension
        threshold : d/2
        passes  : bool — True if dim_H > d/2
        ratio   : dim_H / (d/2) — how far above/below the threshold
    """
    dim_h = correlation_dimension(positions, d=d)
    threshold = d / 2
    return {
        "dim_h": dim_h,
        "threshold": threshold,
        "passes": dim_h > threshold,
        "ratio": dim_h / threshold if threshold > 0 else float("inf"),
    }


def s_energy(positions: np.ndarray, s: float = None, d: int = 2) -> float:
    """Compute the s-energy of a point set.

    I_s(mu) = integral integral |x - y|^{-s} dx dy

    For Falconer, we need I_s < infinity for some s < d.
    Lower energy = better distance distribution.

    Parameters
    ----------
    positions : (N, d) array
        Node coordinates.
    s : float or None
        The exponent. If None, uses d - 0.5 (just below ambient dimension).
    d : int
        Ambient dimension.

    Returns
    -------
    float
        The s-energy value (lower is better).
    """
    if s is None:
        s = d - 0.5
    n = positions.shape[0]
    if n < 2:
        return 0.0
    # Pairwise distances
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    dists = np.sqrt((diff ** 2).sum(axis=2))
    # Exclude self-pairs
    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)
    dists = dists[mask]
    dists = dists[dists > 0]
    if len(dists) == 0:
        return float("inf")
    return float(np.mean(dists ** (-s)))
