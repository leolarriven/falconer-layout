"""Discrepancy-based metrics for point sets.

The key insight: for a point set with Hausdorff dimension s, the star
discrepancy satisfies D_N >= c * N^{-1/2 - 1/(2s)}.  By measuring how
discrepancy decays with N we can estimate s.
"""

from __future__ import annotations

import itertools

import numpy as np


def star_discrepancy(positions: np.ndarray, n_bins: int = 20) -> float:
    """Compute the star discrepancy of a point set.

    The star discrepancy D_N^* measures the maximum absolute deviation
    between the empirical distribution of *positions* and the uniform
    distribution over axis-aligned boxes anchored at the origin.

    For each corner of a regular n_bins grid on [0, 1]^d the quantity
    |empirical_fraction - volume_fraction| is evaluated; the supremum
    over all corners is returned.

    Parameters
    ----------
    positions : ndarray, shape (N, d)
        Points in the unit hypercube [0, 1]^d.
    n_bins : int
        Number of bins along each axis.

    Returns
    -------
    float
        Star discrepancy D_N^*.
    """
    n, d = positions.shape
    if n == 0:
        return 0.0

    # Adaptively reduce n_bins so the total corner count stays feasible.
    # Cap at ~5 000 corners to avoid memory blow-up in high dimensions.
    max_corners = 5_000
    effective_bins = min(n_bins, max(2, int(max_corners ** (1.0 / d)) - 1))

    ticks = np.linspace(0.0, 1.0, effective_bins + 1)

    # Pre-compute per-dimension containment masks:
    # mask[j][k] = array of bools, True where positions[:, j] <= ticks[k].
    # This avoids re-creating large broadcast arrays for every corner.
    masks: list[list[np.ndarray]] = []
    for j in range(d):
        dim_masks = [positions[:, j] <= t for t in ticks]
        masks.append(dim_masks)

    max_diff = 0.0
    n_corners = effective_bins + 1

    # Enumerate all corners via the Cartesian product of tick indices.
    for corner_idx in itertools.product(range(n_corners), repeat=d):
        # Empirical fraction: point i is inside iff positions[i, j] <= ticks[idx_j]
        # for every dimension j.
        inside = np.ones(n, dtype=bool)
        vol = 1.0
        for j, k in enumerate(corner_idx):
            inside &= masks[j][k]
            vol *= ticks[k]
        empirical = inside.sum() / n
        diff = abs(empirical - vol)
        if diff > max_diff:
            max_diff = diff

    return float(max_diff)


def discrepancy_scaling(positions: np.ndarray, n_subsets: int = 10) -> float:
    """Estimate the Hausdorff dimension via discrepancy scaling.

    Random subsets of sizes N/2, N/3, ... are drawn and their star
    discrepancies computed.  Fitting log(D) = alpha * log(N) + const
    gives alpha; from the lower bound D_N >= c * N^{-1/2 - 1/(2s)}
    we obtain s = -1 / (2 * alpha + 1).

    Parameters
    ----------
    positions : ndarray, shape (N, d)
        Points in [0, 1]^d.
    n_subsets : int
        Number of subset sizes to evaluate.

    Returns
    -------
    float
        Estimated intrinsic (Hausdorff) dimension *s*.
    """
    n = len(positions)
    ambient = positions.shape[1]
    if n < 4:
        return float(ambient)  # not enough points; fall back

    subset_sizes = [max(4, n // k) for k in range(2, 2 + n_subsets)]
    # Ensure strictly decreasing, unique, and within bounds.
    subset_sizes = sorted(set(subset_sizes))
    subset_sizes = [s for s in subset_sizes if 4 <= s <= n]
    if len(subset_sizes) < 2:
        return float(ambient)

    sizes_arr = np.array(subset_sizes, dtype=np.float64)
    discrepancies = np.empty(len(subset_sizes))

    rng = np.random.default_rng(42)
    for i, sz in enumerate(subset_sizes):
        idx = rng.choice(n, size=sz, replace=False)
        discrepancies[i] = star_discrepancy(positions[idx])

    # Guard against log(0).
    mask = discrepancies > 0
    if mask.sum() < 2:
        return float(ambient)

    log_n = np.log(sizes_arr[mask])
    log_d = np.log(discrepancies[mask])

    # Least-squares fit: log_d = alpha * log_n + const.
    alpha = float(np.polyfit(log_n, log_d, 1)[0])

    # Solve alpha = -1/2 - 1/(2s) for s.
    denom = 2.0 * alpha + 1.0
    if abs(denom) < 1e-12:
        return float(ambient)

    return float(-1.0 / denom)


def discrepancy_proxy(positions: np.ndarray, d: int = 2) -> dict:
    """Compute a discrepancy-based Falconer proxy.

    Estimates the intrinsic dimension via :func:`discrepancy_scaling` and
    checks the Falconer-type criterion that the estimated dimension
    exceeds d / 2.

    Parameters
    ----------
    positions : ndarray, shape (N, d)
        Points in [0, 1]^d.
    d : int
        Ambient / embedding dimension (used for the d / 2 threshold).

    Returns
    -------
    dict
        ``"dim_estimate"``  – estimated Hausdorff dimension *s*.
        ``"threshold"``     – *d / 2*.
        ``"passes"``        – whether *s >= d / 2*.
        ``"discrepancy"``   – full-data star discrepancy D_N^*.
    """
    dim_estimate = discrepancy_scaling(positions)
    threshold = d / 2.0
    disc = star_discrepancy(positions)
    return {
        "dim_estimate": dim_estimate,
        "threshold": threshold,
        "passes": bool(dim_estimate >= threshold),
        "discrepancy": disc,
    }
