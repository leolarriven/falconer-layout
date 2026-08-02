"""P3 Literature layouts: Topolow (L1 stress) vs Maxent-stress vs Diffusion.

Compares stress-minimization and maximum-entropy graph layouts against
diffusion, spring, and spectral basals on 15 graphs.
"""

import csv
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import networkx as nx

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from falconer import falconer_criterion, spring_layout, spectral_layout, diffusion_layout

# ---------------------------------------------------------------------------
# Graph generators
# ---------------------------------------------------------------------------

def generate_graphs():
    """Return list of (graph_id, graph_type, G) tuples — 15 total."""
    graphs = []
    for seed in range(5):
        G = nx.barabasi_albert_graph(80, 3, seed=seed)
        graphs.append((f"BA_80_3_s{seed}", "BA(80,3)", G))
    for seed in range(5):
        G = nx.watts_strogatz_graph(80, 6, 0.3, seed=seed)
        graphs.append((f"WS_80_6_03_s{seed}", "WS(80,6,0.3)", G))
    for seed in range(5):
        G = nx.erdos_renyi_graph(80, 0.1, seed=seed)
        graphs.append((f"ER_80_01_s{seed}", "ER(80,0.1)", G))
    return graphs


# ---------------------------------------------------------------------------
# Literature layouts
# ---------------------------------------------------------------------------

def topolow_layout(G, seed=42):
    """Topolow-like layout: L1 stress minimization via gradient descent.

    Minimizes: sum(|d_real - d_embed|)
    Starts from spring_layout positions.

    Parameters
    ----------
    G : nx.Graph
    seed : int

    Returns
    -------
    positions : (N, 2) array
    """
    n = G.number_of_nodes()
    pos = spring_layout(G, seed=seed).copy()

    # Build vectorized graph-distance matrix (upper triangle)
    all_shortest = dict(nx.all_pairs_shortest_path_length(G))
    idx_i, idx_j = [], []
    d_real_vec = []
    for i, j in combinations(range(n), 2):
        if j in all_shortest.get(i, {}):
            idx_i.append(i)
            idx_j.append(j)
            d_real_vec.append(all_shortest[i][j])
    idx_i = np.array(idx_i, dtype=int)
    idx_j = np.array(idx_j, dtype=int)
    d_real_vec = np.array(d_real_vec, dtype=float)
    m = len(idx_i)

    lr = 0.01
    n_iter = 200

    for _ in range(n_iter):
        diff = pos[idx_i] - pos[idx_j]          # (m, 2)
        de = np.linalg.norm(diff, axis=1) + 1e-10  # (m,)
        sign = np.where(de > d_real_vec, 1.0, -1.0)
        g = (-sign / de)[:, np.newaxis] * diff   # (m, 2)

        grad = np.zeros_like(pos)
        np.add.at(grad, idx_i, g)
        np.add.at(grad, idx_j, -g)

        pos -= lr * grad

    return pos


def maxent_layout(G, seed=42, alpha=0.5):
    """Maxent-stress layout.

    Minimizes: alpha * L2_stress + (1-alpha) * (-neg_entropy)
    The negative entropy term pushes edge lengths toward uniformity.

    Parameters
    ----------
    G : nx.Graph
    seed : int
    alpha : float

    Returns
    -------
    positions : (N, 2) array
    """
    n = G.number_of_nodes()
    pos = spring_layout(G, seed=seed).copy()

    # Build vectorized graph-distance matrix
    all_shortest = dict(nx.all_pairs_shortest_path_length(G))
    idx_i, idx_j = [], []
    d_real_vec = []
    for i, j in combinations(range(n), 2):
        if j in all_shortest.get(i, {}):
            idx_i.append(i)
            idx_j.append(j)
            d_real_vec.append(all_shortest[i][j])
    idx_i = np.array(idx_i, dtype=int)
    idx_j = np.array(idx_j, dtype=int)
    d_real_vec = np.array(d_real_vec, dtype=float)

    lr = 0.01
    n_iter = 200

    for _ in range(n_iter):
        diff = pos[idx_i] - pos[idx_j]          # (m, 2)
        de = np.linalg.norm(diff, axis=1) + 1e-10  # (m,)

        # L2 stress gradient: (de - dr) * diff / de
        stress_g = ((de - d_real_vec) / de)[:, np.newaxis] * diff

        # Entropy gradient: push toward uniform lengths
        entropy_g = -diff / (de[:, np.newaxis] ** 2 + 1e-10)

        g = alpha * stress_g + (1 - alpha) * entropy_g

        grad = np.zeros_like(pos)
        np.add.at(grad, idx_i, g)
        np.add.at(grad, idx_j, -g)

        pos -= lr * grad

    return pos


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def normalized_stress(G, positions):
    """Normalized stress: sqrt(sum((d_g - s*d_e)^2) / sum((s*d_e)^2))"""
    n = G.number_of_nodes()
    all_shortest = dict(nx.all_pairs_shortest_path_length(G))
    graph_dists = []
    embed_dists = []

    for i, j in combinations(range(n), 2):
        if j in all_shortest.get(i, {}):
            graph_dists.append(all_shortest[i][j])
            embed_dists.append(np.linalg.norm(positions[i] - positions[j]))

    graph_dists = np.array(graph_dists, dtype=float)
    embed_dists = np.array(embed_dists, dtype=float)

    if len(graph_dists) == 0 or np.sum(embed_dists) == 0:
        return float("nan")

    s = np.sum(graph_dists * embed_dists) / np.sum(embed_dists ** 2)
    stress = np.sqrt(np.sum((graph_dists - s * embed_dists) ** 2) / np.sum((s * embed_dists) ** 2))
    return float(stress)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out_dir = Path(__file__).resolve().parent
    graphs = generate_graphs()

    layout_fns = {
        "topolow": topolow_layout,
        "maxent": maxent_layout,
        "diffusion": lambda G, **kw: diffusion_layout(G, t=1.0),
        "spring": spring_layout,
        "spectral": spectral_layout,
    }

    results = []

    for gid, gtype, G in graphs:
        print(f"\n--- {gid} ({gtype}) ---")
        for lname, lfn in layout_fns.items():
            t0 = time.time()
            if lname in ("spring",):
                pos = lfn(G, seed=42)
            elif lname in ("topolow", "maxent"):
                pos = lfn(G, seed=42)
            else:
                pos = lfn(G)
            elapsed = time.time() - t0

            crit = falconer_criterion(pos, d=2)
            stress = normalized_stress(G, pos)

            results.append({
                "graph_id": gid,
                "graph_type": gtype,
                "layout": lname,
                "dim_H": round(crit["dim_h"], 4),
                "stress": round(stress, 4),
                "time_s": round(elapsed, 4),
            })
            print(f"  {lname:>10s}: dim_H={crit['dim_h']:.4f}  stress={stress:.4f}  time={elapsed:.3f}s")

    # Save CSV
    csv_path = out_dir / "p3_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["graph_id", "graph_type", "layout", "dim_H", "stress", "time_s"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {csv_path}")

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY BY LAYOUT")
    print("=" * 80)
    for lname in layout_fns:
        subset = [r for r in results if r["layout"] == lname]
        dim_h_vals = [r["dim_H"] for r in subset]
        stress_vals = [r["stress"] for r in subset]
        time_vals = [r["time_s"] for r in subset]
        print(f"{lname:>10s}: dim_H={np.mean(dim_h_vals):.4f}±{np.std(dim_h_vals):.4f}  "
              f"stress={np.mean(stress_vals):.4f}±{np.std(stress_vals):.4f}  "
              f"time={np.mean(time_vals):.3f}s")

    # Analysis questions
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    topolow_stress = [r["stress"] for r in results if r["layout"] == "topolow"]
    diffusion_stress = [r["stress"] for r in results if r["layout"] == "diffusion"]
    print(f"Topolow mean stress: {np.mean(topolow_stress):.4f}")
    print(f"Diffusion mean stress: {np.mean(diffusion_stress):.4f}")
    if np.mean(topolow_stress) < np.mean(diffusion_stress):
        print("→ Topolow achieves LOWER stress than diffusion (as expected).")
    else:
        print("→ Topolow does NOT achieve lower stress than diffusion on average.")

    topolow_dim = [r["dim_H"] for r in results if r["layout"] == "topolow"]
    diffusion_dim = [r["dim_H"] for r in results if r["layout"] == "diffusion"]
    print(f"\nTopolow mean dim_H: {np.mean(topolow_dim):.4f}")
    print(f"Diffusion mean dim_H: {np.mean(diffusion_dim):.4f}")
    if np.mean(diffusion_dim) > np.mean(topolow_dim):
        print("→ Diffusion achieves HIGHER dim_H than Topolow (as expected).")
    else:
        print("→ Diffusion does NOT achieve higher dim_H than Topolow on average.")


if __name__ == "__main__":
    main()
