"""P2 Scalability: dim_H, stress, and timing for diffusion vs spring layouts.

Tests on BA, WS, ER graphs of increasing size (n = 50..1000).
Measures Falconer dim_H, normalized stress, and wall-clock time.
Fits O(n^alpha) complexity from timing data.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from falconer import falconer_criterion
from falconer.layouts import spring_layout
from falconer.diffusion import diffusion_layout


# ---------------------------------------------------------------------------
# Graph generators
# ---------------------------------------------------------------------------

def generate_graphs(n: int) -> list[tuple[str, nx.Graph]]:
    """Return (label, G) triples for BA, WS, ER at a given size."""
    return [
        (f"BA-{n}", nx.barabasi_albert_graph(n, 3, seed=42)),
        (f"WS-{n}", nx.watts_strogatz_graph(n, 6, 0.3, seed=42)),
        (f"ER-{n}", nx.erdos_renyi_graph(n, 0.05, seed=42)),
    ]


# ---------------------------------------------------------------------------
# Stress (inline, as requested)
# ---------------------------------------------------------------------------

def normalized_stress(G: nx.Graph, positions: np.ndarray) -> float:
    """sqrt( sum((d_graph - s*d_embed)^2) / sum((s*d_embed)^2) )

    where s is the optimal scalar scaling factor (least-squares fit).
    """
    n = len(G)
    # Graph distances — skip disconnected pairs
    graph_dists = []
    embed_dists = []
    nodes = list(G.nodes())
    for i in range(n):
        lengths = nx.single_source_shortest_path_length(G, nodes[i])
        for j in range(i + 1, n):
            if nodes[j] in lengths:
                graph_dists.append(lengths[nodes[j]])
                d = np.linalg.norm(positions[i] - positions[j])
                embed_dists.append(d)

    graph_dists = np.array(graph_dists)
    embed_dists = np.array(embed_dists)

    if len(graph_dists) == 0 or embed_dists.max() == 0:
        return float("inf")

    # Optimal scalar: s = sum(d_g * d_e) / sum(d_e^2)
    s = np.dot(graph_dists, embed_dists) / np.dot(embed_dists, embed_dists)
    scaled = s * embed_dists
    stress = np.sqrt(np.sum((graph_dists - scaled) ** 2) / np.sum(scaled ** 2))
    return float(stress)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    sizes = [50, 100, 200, 500, 1000]
    layouts = {
        "diffusion": lambda G: diffusion_layout(G, t=1.0),
        "spring": lambda G: spring_layout(G, seed=42),
    }

    rows: list[dict] = []

    header = f"{'n':>5s}  {'graph_type':>10s}  {'layout':>10s}  {'dim_H':>8s}  {'stress':>8s}  {'time_s':>8s}"
    print(header)
    print("-" * len(header))

    for n in sizes:
        for label, G in generate_graphs(n):
            for lay_name, lay_fn in layouts.items():
                t0 = time.time()
                pos = lay_fn(G)
                elapsed = time.time() - t0

                crit = falconer_criterion(pos, d=2)
                dim_h = crit["dim_h"]
                stress = normalized_stress(G, pos)

                row = {
                    "n": n,
                    "graph_type": label.split("-")[0],
                    "layout": lay_name,
                    "dim_H": dim_h,
                    "stress": stress,
                    "time_s": elapsed,
                }
                rows.append(row)
                print(f"{n:5d}  {row['graph_type']:>10s}  {lay_name:>10s}  "
                      f"{dim_h:8.4f}  {stress:8.4f}  {elapsed:8.3f}")

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    # Average dim_H by size
    print("\n--- Average dim_H by n ---")
    for n in sizes:
        subset = [r for r in rows if r["n"] == n]
        avg = np.mean([r["dim_H"] for r in subset])
        above = avg > 1.0
        print(f"  n={n:5d}  avg dim_H = {avg:.4f}  {'PASS' if above else 'FAIL'} (>1.0)")

    # Time complexity fit: O(n^alpha) per layout
    print("\n--- Time complexity fit (O(n^alpha)) ---")
    for lay_name in layouts:
        ns = []
        ts = []
        for n in sizes:
            subset = [r for r in rows if r["n"] == n and r["layout"] == lay_name]
            # Average over graph types for this n
            avg_t = np.mean([r["time_s"] for r in subset])
            ns.append(n)
            ts.append(avg_t)

        log_n = np.log(np.array(ns, dtype=float))
        log_t = np.log(np.array(ts, dtype=float))
        coeffs = np.polyfit(log_n, log_t, 1)
        alpha = coeffs[0]
        print(f"  {lay_name:>10s}:  alpha = {alpha:.2f}  "
              f"({'≈O(n)' if 0.8 < alpha < 1.2 else '≈O(n²)' if 1.6 < alpha < 2.4 else f'≈O(n^{alpha:.1f})'})")

    # Falconer pass for n >= 200
    print("\n--- Falconer pass for n >= 200 ---")
    for lay_name in layouts:
        subset = [r for r in rows if r["n"] >= 200 and r["layout"] == lay_name]
        passes = sum(1 for r in subset if r["dim_H"] > 1.0)
        total = len(subset)
        print(f"  {lay_name:>10s}:  {passes}/{total} graphs pass (dim_H > 1.0)")

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    csv_path = Path(__file__).resolve().parent / "p2_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "graph_type", "layout", "dim_H", "stress", "time_s"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
