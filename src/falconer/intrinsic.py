"""Intrinsic dimension estimation for graphs and point clouds.

Two estimators are provided:

* **TwoNN** — Levina & Bickel (2004) ratio-based estimator for graph data.
* **L2N2** — same estimator applied directly to Euclidean point clouds.

Both exploit the ratio of first to second nearest-neighbor distances and
fit the sorted ratios against the order statistic to recover the intrinsic
dimension.
"""

import numpy as np
import networkx as nx


def _fit_dimension(mu: np.ndarray) -> float:
    """Fit intrinsic dimension from sorted TwoNN ratios.

    Parameters
    ----------
    mu : (M,) array
        Sorted ratios r2/r1 for each point.

    Returns
    -------
    float
        Estimated dimension, or 0.0 on degenerate input.
    """
    if len(mu) < 3:
        return 0.0

    # Filter out ratios <= 1 (degenerate ties from unweighted graphs)
    mu = mu[mu > 1.0]
    if len(mu) < 3:
        return 0.0

    x = np.log(mu)
    # Check for degenerate case (all ratios ≈ 1 → log(mu) ≈ 0)
    if np.ptp(x) < 1e-12:
        return 0.0

    N = len(mu)
    y = -np.log(1.0 - np.arange(1, N + 1) / (N + 1))

    try:
        coeffs = np.polyfit(x, y, 1)
    except np.linalg.LinAlgError:
        return 0.0

    return max(float(coeffs[0]), 0.0)


def twonn_intrinsic_dimension(G: nx.Graph, k: int = 20) -> float:
    """Estimate intrinsic dimension of a graph.

    Uses a hybrid approach:
    - For weighted graphs: TwoNN ratio estimator on shortest-path distances.
    - For unweighted graphs: spectral embedding dimension from the Laplacian
      eigenvalue decay (more robust when distances are discrete integers).

    Parameters
    ----------
    G : networkx.Graph
        Input graph. Disconnected components are handled by restricting
        to the largest connected component.
    k : int
        Minimum number of reachable neighbors (for TwoNN path).

    Returns
    -------
    float
        Estimated intrinsic dimension.
    """
    if not nx.is_connected(G):
        components = list(nx.connected_components(G))
        largest = max(components, key=len)
        G = G.subgraph(largest).copy()

    n = G.number_of_nodes()
    if n < 3:
        return float(n - 1)

    # Detect unweighted: all edge weights are 1 (or absent)
    is_unweighted = all(
        d.get("weight", 1.0) == 1.0 for _, _, d in G.edges(data=True)
    )

    if is_unweighted:
        return _spectral_dimension(G)

    return _twonn_distance_dimension(G, k)


def _spectral_dimension(G: nx.Graph) -> float:
    """Estimate dimension via Laplacian eigenvalue gap.

    Uses the number of eigenvalues below a relative threshold to
    estimate the embedding dimension. For a d-dimensional grid,
    the first ~2d eigenvalues are small (paired due to symmetry).
    """
    A = nx.to_numpy_array(G, dtype=float)
    D = np.diag(A.sum(axis=1))
    L = D - A
    eigvals = np.linalg.eigvalsh(L)
    eigvals = np.sort(eigvals)
    # Remove near-zero eigenvalues (connected component)
    nonzero = eigvals[eigvals > 1e-10]
    if len(nonzero) == 0:
        return 1.0
    # Threshold: eigenvalues below 10% of the median non-zero eigenvalue
    # For a d-dim grid, ~2d eigenvalues fall below this
    threshold = np.median(nonzero) * 0.1
    n_small = int(np.sum(nonzero < threshold))
    # Divide by 2 because eigenvalues come in pairs for symmetric structures
    dim = max(1.0, n_small / 2.0)
    return float(min(dim, G.number_of_nodes() - 1))


def _twonn_distance_dimension(G: nx.Graph, k: int = 20) -> float:
    """TwoNN ratio estimator on shortest-path distances (weighted graphs)."""
    D = nx.floyd_warshall_numpy(G)
    n = D.shape[0]
    if n < 3:
        return float(n - 1)

    ratios = []
    for i in range(n):
        dists = D[i].copy()
        dists[i] = np.inf
        sorted_d = np.sort(dists)
        valid = sorted_d[~np.isinf(sorted_d)]
        if len(valid) < max(k, 2):
            continue
        r1, r2 = valid[0], valid[1]
        if r1 <= 0:
            continue
        ratios.append(r2 / r1)

    if len(ratios) < 3:
        return 0.0

    mu = np.array(sorted(ratios))
    return _fit_dimension(mu)


def l2n2_intrinsic_dimension(positions: np.ndarray) -> float:
    """Estimate intrinsic dimension of a point cloud via the TwoNN method.

    Identical algorithm to :func:`twonn_intrinsic_dimension` but operates
    on Euclidean distances between points rather than graph shortest paths.

    Parameters
    ----------
    positions : (N, d) array
        Coordinates of *N* points in *d*-dimensional space.

    Returns
    -------
    float
        Estimated intrinsic dimension.
    """
    positions = np.asarray(positions, dtype=float)
    N = positions.shape[0]
    if N < 3:
        return float(N - 1)

    # Pairwise Euclidean distances: (N, N)
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    D = np.sqrt(np.sum(diff ** 2, axis=2))

    ratios = []
    for i in range(N):
        dists = D[i].copy()
        dists[i] = np.inf
        sorted_d = np.sort(dists)
        valid = sorted_d[~np.isinf(sorted_d)]
        if len(valid) < 2:
            continue
        r1, r2 = valid[0], valid[1]
        if r1 <= 0:
            continue
        ratios.append(r2 / r1)

    if len(ratios) < 3:
        return 0.0

    mu = np.sort(np.array(ratios))
    return _fit_dimension(mu)


def can_satisfy_falconer_2d(G: nx.Graph) -> dict:
    """Check whether a graph's intrinsic dimension allows a 2-D Falconer layout.

    Computes the TwoNN intrinsic dimension and reports whether a
    2-D or 3-D embedding could satisfy the Falconer distance-set
    criterion (dim_H > d/2).

    Parameters
    ----------
    G : networkx.Graph
        Input graph.

    Returns
    -------
    dict
        ``d_int``        — estimated intrinsic dimension (float)
        ``feasible_2d``  — True if d_int ≤ 2.0
        ``feasible_3d``  — True if d_int ≤ 3.0
        ``suggestion``   — human-readable recommendation (str)
    """
    d_int = twonn_intrinsic_dimension(G)
    feasible_2d = d_int <= 2.0
    feasible_3d = d_int <= 3.0

    if feasible_2d:
        suggestion = (
            f"Intrinsic dimension ~{d_int:.2f} ≤ 2 — a 2-D layout should "
            "satisfy the Falconer criterion."
        )
    elif feasible_3d:
        suggestion = (
            f"Intrinsic dimension ~{d_int:.2f} ≤ 3 — a 3-D layout is needed; "
            "2-D will likely fail."
        )
    else:
        suggestion = (
            f"Intrinsic dimension ~{d_int:.2f} > 3 — neither 2-D nor 3-D "
            "layout can satisfy the Falconer criterion."
        )

    return {
        "d_int": d_int,
        "feasible_2d": feasible_2d,
        "feasible_3d": feasible_3d,
        "suggestion": suggestion,
    }
