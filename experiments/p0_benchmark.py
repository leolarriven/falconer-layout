"""P0 Benchmark: dim_H vs graph layout quality metrics.

Generates 60 diverse graphs, evaluates 4 layouts on each, collects metrics,
computes correlations, and analyses agreement between dim_H and stress.
"""

import csv
import math
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
import networkx as nx

# Add src to path so we can import falconer
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from falconer import (
    evaluate_layout,
    fractal_dimension,
    pairwise_distances,
    graph_distances,
    unique_ratio,
    distance_entropy,
)

# ---------------------------------------------------------------------------
# Graph generators
# ---------------------------------------------------------------------------

def generate_graphs():
    """Return list of (graph_id, graph_type, G) tuples — 60 total."""
    graphs = []

    # 10 ER random graphs
    er_params = [
        (30, 0.05), (50, 0.05), (80, 0.1), (100, 0.1), (150, 0.05),
        (30, 0.1), (50, 0.15), (80, 0.05), (100, 0.15), (150, 0.1),
    ]
    for i, (n, p) in enumerate(er_params):
        G = nx.erdos_renyi_graph(n, p, seed=i)
        if not nx.is_connected(G):
            largest_cc = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest_cc).copy()
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"er_{i}", "er", G))

    # 10 BA scale-free graphs
    ba_params = [
        (30, 2), (50, 3), (80, 2), (100, 3), (150, 5),
        (30, 3), (50, 5), (80, 5), (100, 2), (150, 3),
    ]
    for i, (n, m) in enumerate(ba_params):
        G = nx.barabasi_albert_graph(n, m, seed=i)
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"ba_{i}", "ba", G))

    # 10 WS small-world graphs
    ws_params = [
        (30, 4, 0.1), (50, 4, 0.3), (80, 6, 0.1), (100, 6, 0.3), (150, 4, 0.1),
        (30, 6, 0.3), (50, 6, 0.1), (80, 4, 0.3), (100, 4, 0.1), (150, 6, 0.3),
    ]
    for i, (n, k, p) in enumerate(ws_params):
        G = nx.watts_strogatz_graph(n, k, p, seed=i)
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"ws_{i}", "ws", G))

    # 10 random trees
    tree_sizes = [30, 50, 80, 100, 150, 30, 50, 80, 100, 150]
    for i, n in enumerate(tree_sizes):
        G = nx.random_labeled_tree(n, seed=i)
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"tree_{i}", "tree", G))

    # 10 grids
    grid_sizes = [
        (6, 6), (8, 8), (10, 10), (12, 12), (6, 6),
        (8, 8), (10, 10), (12, 12), (6, 10), (8, 12),
    ]
    for i, (a, b) in enumerate(grid_sizes):
        G = nx.grid_2d_graph(a, b)
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"grid_{i}", "grid", G))

    # 10 mix — varying graph families
    mix = [
        nx.complete_graph(30),
        nx.erdos_renyi_graph(60, 0.2, seed=42),
        nx.barabasi_albert_graph(40, 4, seed=7),
        nx.watts_strogatz_graph(70, 4, 0.5, seed=3),
        nx.random_labeled_tree(55, seed=11),
        nx.erdos_renyi_graph(90, 0.08, seed=5),
        nx.barabasi_albert_graph(100, 2, seed=9),
        nx.watts_strogatz_graph(120, 6, 0.2, seed=2),
        nx.circular_ladder_graph(20),
        nx.petersen_graph(),
    ]
    for i, G in enumerate(mix):
        G = nx.convert_node_labels_to_integers(G)
        graphs.append((f"mix_{i}", "mix", G))

    return graphs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_emst_fraction(G, positions):
    """Fraction of graph edges present in the Euclidean MST of positions."""
    n = positions.shape[0]
    if n < 2:
        return 0.0

    from scipy.spatial.distance import squareform, pdist
    dist_matrix = squareform(pdist(positions))

    from scipy.sparse.csgraph import minimum_spanning_tree
    mst = minimum_spanning_tree(dist_matrix).toarray()

    # Build set of MST edges (undirected)
    mst_edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            if mst[i, j] > 0 or mst[j, i] > 0:
                mst_edges.add((i, j))

    graph_edges = set(tuple(sorted(e)) for e in G.edges())
    if len(graph_edges) == 0:
        return 0.0

    overlap = len(graph_edges & mst_edges)
    return overlap / len(graph_edges)


def normalized_stress(G, positions):
    """Normalized stress: sqrt(sum((d_g - s*d_e)^2) / sum((s*d_e)^2))"""
    n = G.number_of_nodes()
    graph_dists = []
    embed_dists = []

    all_shortest = dict(nx.all_pairs_shortest_path_length(G))
    for i, j in combinations(range(n), 2):
        if j in all_shortest.get(i, {}):
            graph_dists.append(all_shortest[i][j])
            embed_dists.append(np.linalg.norm(positions[i] - positions[j]))

    graph_dists = np.array(graph_dists, dtype=float)
    embed_dists = np.array(embed_dists, dtype=float)

    if len(graph_dists) == 0 or np.sum(embed_dists) == 0:
        return float("nan")

    # Optimal scale: s = sum(d_g * d_e) / sum(d_e^2)
    s = np.sum(graph_dists * embed_dists) / np.sum(embed_dists ** 2)
    stress = np.sqrt(np.sum((graph_dists - s * embed_dists) ** 2) / np.sum((s * embed_dists) ** 2))
    return float(stress)


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main():
    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "p0_results.csv"

    graphs = generate_graphs()
    layouts = ["spring", "mds", "spectral", "diffusion"]

    print(f"Generating {len(graphs)} graphs x {len(layouts)} layouts = "
          f"{len(graphs) * len(layouts)} evaluations")

    rows = []
    for gi, (gid, gtype, G) in enumerate(graphs):
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        print(f"[{gi+1:2d}/60] {gid} ({gtype}) n={n_nodes} m={n_edges}", end="", flush=True)

        for li, layout in enumerate(layouts):
            result = evaluate_layout(G, layout=layout, seed=42)
            positions = result["positions"]

            dim_h = result["dim_h"]
            stress_val = normalized_stress(G, positions)
            emst = compute_emst_fraction(G, positions)
            uq = result["unique"]
            ent = result["entropy"]

            rows.append({
                "graph_id": gid,
                "graph_type": gtype,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "layout": layout,
                "dim_H": round(dim_h, 6),
                "stress": round(stress_val, 6),
                "emst": round(emst, 6),
                "unique_ratio": round(uq, 6),
                "entropy": round(ent, 6),
            })
            print(f" {layout[:3]}={dim_h:.3f}", end="", flush=True)

        print()

    # Write CSV
    fieldnames = ["graph_id", "graph_type", "n_nodes", "n_edges", "layout",
                   "dim_H", "stress", "emst", "unique_ratio", "entropy"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {csv_path}")

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("CORRELATION ANALYSIS: dim_H vs other metrics")
    print("=" * 72)

    metrics = ["stress", "emst", "unique_ratio", "entropy"]
    dim_H_vals = np.array([r["dim_H"] for r in rows])

    from scipy.stats import spearmanr

    for metric in metrics:
        vals = np.array([r[metric] for r in rows])
        mask = ~(np.isnan(dim_H_vals) | np.isnan(vals))
        d = dim_H_vals[mask]
        v = vals[mask]

        if len(d) < 3:
            print(f"  {metric}: insufficient data for correlation")
            continue

        if np.std(d) > 0 and np.std(v) > 0:
            pearson_r = float(np.corrcoef(d, v)[0, 1])
        else:
            pearson_r = float("nan")

        spearman_rho, spearman_p = spearmanr(d, v)

        print(f"\n  dim_H vs {metric}:")
        print(f"    Pearson  r = {pearson_r:+.4f}")
        print(f"    Spearman rho = {spearman_rho:+.4f}  (p = {spearman_p:.4e})")

    # Full correlation matrix
    print("\n" + "-" * 72)
    print("FULL CORRELATION MATRIX (Pearson)")
    print("-" * 72)

    all_metric_names = ["dim_H"] + metrics
    all_vals = {name: np.array([r[name] for r in rows]) for name in all_metric_names}

    header = "".join(f"{name:>12s}" for name in all_metric_names)
    print(f"{'':>12s}{header}")
    for name_i in all_metric_names:
        row_str = f"{name_i:>12s}"
        for name_j in all_metric_names:
            vi = all_vals[name_i]
            vj = all_vals[name_j]
            mask = ~(np.isnan(vi) | np.isnan(vj))
            if mask.sum() >= 3 and np.std(vi[mask]) > 0 and np.std(vj[mask]) > 0:
                r = float(np.corrcoef(vi[mask], vj[mask])[0, 1])
                row_str += f"{r:>+11.4f} "
            else:
                row_str += f"{'nan':>11s} "
        print(row_str)

    # ------------------------------------------------------------------
    # Agreement analysis
    # ------------------------------------------------------------------
    print("\n" + "-" * 72)
    print("AGREEMENT: highest dim_H vs lowest stress per graph")
    print("-" * 72)

    graph_ids = list(dict.fromkeys(r["graph_id"] for r in rows))
    agree_count = 0
    total_graphs = 0
    dim_H_best_layouts = []
    stress_best_layouts = []

    for gid in graph_ids:
        graph_rows = [r for r in rows if r["graph_id"] == gid]
        valid = [r for r in graph_rows if not math.isnan(r["stress"])]
        if len(valid) < len(layouts):
            continue

        total_graphs += 1
        dim_H_best = max(valid, key=lambda r: r["dim_H"])["layout"]
        stress_best = min(valid, key=lambda r: r["stress"])["layout"]

        dim_H_best_layouts.append(dim_H_best)
        stress_best_layouts.append(stress_best)

        agree = dim_H_best == stress_best
        agree_count += agree
        print(f"  {gid:>10s}: dim_H best = {dim_H_best:>10s}  "
              f"stress best = {stress_best:>10s}  {'AGREE' if agree else ''}")

    if total_graphs > 0:
        frac = agree_count / total_graphs
        print(f"\n  Agreement: {agree_count}/{total_graphs} = {frac:.1%}")
    else:
        print("\n  No valid graphs for agreement analysis.")

    print("\n  Layout frequency as highest dim_H:")
    for layout in layouts:
        count = dim_H_best_layouts.count(layout)
        print(f"    {layout:>10s}: {count}/{total_graphs}")

    print("\n  Layout frequency as lowest stress:")
    for layout in layouts:
        count = stress_best_layouts.count(layout)
        print(f"    {layout:>10s}: {count}/{total_graphs}")


if __name__ == "__main__":
    main()
