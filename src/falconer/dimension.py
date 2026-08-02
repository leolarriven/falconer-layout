"""Box-counting fractal dimension estimation for point clouds."""

import numpy as np


def box_count(points: np.ndarray, eps: float) -> int:
    """Count boxes of size *eps* covering *points*."""
    pts = points - points.min(axis=0)
    coords = np.floor(pts / eps).astype(int)
    return len(set(map(tuple, coords)))


def fractal_dimension(
    points: np.ndarray,
    d: int = 2,
    n_scales: int = 30,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate box-counting (fractal) dimension of a point cloud.

    Parameters
    ----------
    points : (N, D) array
        Point coordinates in *D*-dimensional space.
    d : int
        Number of dimensions to use (first *d* columns).
    n_scales : int
        Number of scales for the box-counting sweep.

    Returns
    -------
    dim : float
        Estimated fractal dimension.
    log_eps : array
        log10 of the scales used.
    log_counts : array
        log10 of the box counts at each scale.
    """
    pts = points[:, :d]
    span = pts.max(axis=0) - pts.min(axis=0)
    max_scale = max(span)
    if max_scale == 0:
        return 0.0, np.array([]), np.array([])

    epsilons = np.logspace(-2, np.log10(max_scale * 0.8), n_scales)
    counts, valid_eps = [], []
    for eps in epsilons:
        n = box_count(pts, eps)
        if n > 0:
            counts.append(n)
            valid_eps.append(eps)

    if len(valid_eps) < 3:
        return 0.0, np.array([]), np.array([])

    log_eps = np.log10(np.array(valid_eps))
    log_counts = np.log10(np.array(counts))
    coeffs = np.polyfit(log_eps, log_counts, 1)
    return max(-coeffs[0], 0.0), log_eps, log_counts


def ph_dimension(points: np.ndarray, d: int = 2) -> float:
    """Estimate fractal dimension via persistent homology (0-dim).

    Based on Jaquette & Schweinhart 2019. For a point cloud:
    1. Compute pairwise Euclidean distances
    2. Build a Vietoris-Rips filtration (grow balls around each point)
    3. Track 0-dim PH features (connected components merging)
    4. The slope of log(count_persistent_features) vs log(1/epsilon) gives dim_H

    Simplified approach: use edge weights from the filtration.
    - Build pairwise distance graph (Delaunay for large N, full for small)
    - Sort edge weights
    - For each threshold t, count components = N - number_of_edges_with_weight <= t
    - Fit log(n_components) vs log(1/t) for the scaling region
    - The slope = dimension estimate

    Parameters: points (N, d) array, d: dimensions to use.
    Returns: float (estimated dimension).

    Handle edge cases: N < 3 returns 0.0, all points identical returns 0.0.
    Use scipy.spatial.Delaunay for triangulation.
    """
    from scipy.spatial import Delaunay

    pts = points[:, :d].astype(float)
    n = pts.shape[0]

    if n < 3:
        return 0.0

    # Check for degenerate case: all points identical
    if np.ptp(pts, axis=0).max() == 0.0:
        return 0.0

    # Build graph edges for the filtration.  We prefer the Delaunay
    # triangulation (O(N) edges in 2-D) but fall back to all pairwise
    # distances when Delaunay fails (degenerate geometry) or when the
    # point count is small enough that O(N²) is cheap.
    use_full = False
    try:
        tri = Delaunay(pts)
    except Exception:
        use_full = True

    if use_full or n <= 600:
        # Full pairwise distances — denser filtration, better scaling.
        diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=2))
        i_up, j_up = np.triu_indices(n, k=1)
        weights = dists[i_up, j_up]
    else:
        # Extract unique edges from the Delaunay triangulation.
        edge_set = set()
        for simplex in tri.simplices:
            k = len(simplex)
            for a in range(k):
                for b in range(a + 1, k):
                    edge = (min(simplex[a], simplex[b]),
                            max(simplex[a], simplex[b]))
                    edge_set.add(edge)
        weights = np.array([np.linalg.norm(pts[i] - pts[j])
                            for i, j in edge_set])

    weights.sort()
    if len(weights) == 0:
        return 0.0

    # Drop zero weights (coincident points).
    weights = weights[weights > 0]
    if len(weights) < 2:
        return 0.0

    # Unique thresholds — at each one, one merge happens so
    # n_comp drops by 1.
    thresholds = np.unique(weights)
    n_merges = len(thresholds)
    if n_merges < 2:
        return 0.0

    # Build the component-count curve: n_comp(t) = n - merges_up_to(t).
    log_inv_t = np.log(1.0 / thresholds)
    n_comp = n - np.arange(1, n_merges + 1, dtype=float)

    # Keep only the scaling region: n_comp between 5 % and 95 % of N.
    # This avoids the flat plateaus at the extremes where the slope
    # carries no dimensional information.
    lo_bound = max(1, n * 0.05)
    hi_bound = n * 0.95
    mask = (n_comp >= lo_bound) & (n_comp <= hi_bound) & np.isfinite(log_inv_t)
    log_inv_t = log_inv_t[mask]
    n_comp = n_comp[mask]

    if len(log_inv_t) < 3:
        return 0.0

    log_n = np.log(n_comp)

    # Linear regression: log(n_comp) = slope * log(1/t) + intercept.
    # The slope gives the dimension estimate.
    coeffs = np.polyfit(log_inv_t, log_n, 1)
    return max(coeffs[0], 0.0)


def correlation_dimension(points: np.ndarray, d: int = 2, n_scales: int = 20) -> float:
    """Estimate fractal dimension via correlation integral (Grassberger-Procaccia).

    The correlation integral C(r) = (2/(N*(N-1))) * sum_{i<j} Theta(r - ||x_i - x_j||)
    For a fractal of dimension D: C(r) ~ r^D as r -> 0
    So D = d(log C(r)) / d(log r)

    Algorithm:
    1. Compute all pairwise Euclidean distances (vectorized)
    2. For n_scales log-spaced values of r:
       - Count pairs with distance < r
       - C(r) = count / (N*(N-1)/2)
    3. Fit log(C(r)) vs log(r) in the linear region (middle 60% of scales)
    4. Slope = dimension estimate

    Parameters
    ----------
    points : (N, D) array
        Point coordinates.
    d : int
        Number of dimensions to use (first *d* columns).
    n_scales : int
        Number of r values for the sweep.

    Returns
    -------
    float
        Estimated correlation dimension.
    """
    pts = points[:, :d]
    n = len(pts)
    if n < 3:
        return 0.0

    # Vectorized pairwise Euclidean distances (upper triangle only).
    # For large N this is O(N^2) memory; acceptable for typical point clouds.
    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]          # (N, N, d)
    dists = np.sqrt(np.sum(diff ** 2, axis=2))                     # (N, N)
    i_upper, j_upper = np.triu_indices(n, k=1)
    pair_dists = dists[i_upper, j_upper]                           # (N*(N-1)/2,)

    max_dist = pair_dists.max()
    if max_dist == 0:
        return 0.0

    # Log-spaced r values covering the full range of pairwise distances.
    r_values = np.logspace(np.log10(max_dist * 1e-6), np.log10(max_dist), n_scales)

    total_pairs = n * (n - 1) / 2.0
    log_r = []
    log_c = []

    for r in r_values:
        count = np.count_nonzero(pair_dists < r)
        if count > 0:
            c_r = count / total_pairs
            log_r.append(np.log(r))
            log_c.append(np.log(c_r))

    if len(log_r) < 3:
        return 0.0

    log_r = np.array(log_r)
    log_c = np.array(log_c)

    # Fit in the middle 60 % of the range where C(r) > 0 (linear region).
    n_valid = len(log_r)
    lo = int(n_valid * 0.2)
    hi = int(n_valid * 0.8)
    if hi - lo < 2:
        # Too few points in the window; use all valid points.
        lo, hi = 0, n_valid

    coeffs = np.polyfit(log_r[lo:hi], log_c[lo:hi], 1)
    return max(coeffs[0], 0.0)
