"""Distance metrics for graph layouts."""

import numpy as np
import networkx as nx
from itertools import combinations


def pairwise_distances(pos: np.ndarray) -> np.ndarray:
    """All pairwise Euclidean distances from an (N, 2) position array."""
    n = pos.shape[0]
    return np.array([
        np.linalg.norm(pos[i] - pos[j])
        for i, j in combinations(range(n), 2)
    ])


def graph_distances(G: nx.Graph) -> np.ndarray:
    """All pairwise shortest-path distances."""
    d = dict(nx.all_pairs_shortest_path_length(G))
    n = len(G)
    dists = [
        d[i][j]
        for i, j in combinations(range(n), 2)
        if j in d.get(i, {})
    ]
    return np.array(dists) if dists else np.array([0.0])


def unique_ratio(pos: np.ndarray) -> float:
    """Fraction of distinct pairwise distances over total pairs."""
    dists = pairwise_distances(pos)
    if len(dists) == 0:
        return 0.0
    rounded = np.round(dists, 6)
    return len(set(rounded)) / len(dists)


def distance_entropy(pos: np.ndarray, n_bins: int = 50) -> float:
    """Shannon entropy of the binned distance distribution."""
    dists = pairwise_distances(pos)
    if len(dists) == 0:
        return 0.0
    hist, _ = np.histogram(dists, bins=n_bins)
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))
