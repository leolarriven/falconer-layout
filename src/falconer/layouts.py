"""Graph layout algorithms."""

import numpy as np
import networkx as nx


def spring_layout(G: nx.Graph, seed: int = 42) -> np.ndarray:
    """Force-directed spring layout.

    Returns (N, 2) array of node positions.
    """
    pos = nx.spring_layout(G, seed=seed, k=0.3, iterations=200)
    return np.array([pos[n] for n in G.nodes()])


def mds_layout(G: nx.Graph) -> np.ndarray:
    """Classical multidimensional scaling from shortest-path distances.

    Returns (N, 2) array of node positions.
    """
    d = nx.floyd_warshall_numpy(G)
    finite = d[np.isfinite(d)]
    if len(finite) == 0:
        return spring_layout(G)
    d[np.isinf(d)] = finite.max() + 1

    n = d.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    S = -0.5 * H @ (d**2) @ H
    eigvals, eigvecs = np.linalg.eigh(S)
    idx = np.argsort(eigvals)[::-1][:2]
    return eigvecs[:, idx] * np.sqrt(np.maximum(eigvals[idx], 0))


def spectral_layout(G: nx.Graph) -> np.ndarray:
    """Layout using the two smallest non-trivial eigenvectors of the Laplacian.

    Returns (N, 2) array of node positions.
    """
    A = nx.to_numpy_array(G)
    D = np.diag(A.sum(axis=1))
    L = D - A
    _, eigvecs = np.linalg.eigh(L)
    return eigvecs[:, 1:3]


LAYOUTS = {
    "spring": spring_layout,
    "mds": mds_layout,
    "spectral": spectral_layout,
}
