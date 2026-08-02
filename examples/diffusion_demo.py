#!/usr/bin/env python3
"""Getting started with falconer-layout: graph layout quality via the Falconer criterion.

This tutorial walks through the full workflow:
  1. Create a graph
  2. Check its intrinsic dimension (can it satisfy the Falconer criterion in 2-D?)
  3. Evaluate individual layouts
  4. Compare all layouts side by side
  5. Auto-select the best layout
  6. Interpret what the numbers mean

Prerequisites:
    pip install falconer-layout networkx

Run:
    python examples/diffusion_demo.py
"""

import networkx as nx

from falconer import evaluate_layout, select_best_layout
from falconer.intrinsic import can_satisfy_falconer_2d
from falconer.metrics import unique_ratio, distance_entropy

# ──────────────────────────────────────────────────────────────────────
# Step 1: Create a graph
# ──────────────────────────────────────────────────────────────────────
# We use a Barabási–Albert preferential-attachment graph — a common
# model for social networks, the web, and citation networks.
#
# Parameters:
#   n    = 200   nodes (large enough for meaningful dimension estimates)
#   m    = 3     edges per new node (controls density)
#   seed = 42    reproducibility

G = nx.barabasi_albert_graph(200, 3, seed=42)

print("Step 1 — Graph created")
print(f"  Nodes: {G.number_of_nodes()}")
print(f"  Edges: {G.number_of_edges()}")
print(f"  Density: {nx.density(G):.4f}")
print()

# ──────────────────────────────────────────────────────────────────────
# Step 2: Check intrinsic dimension
# ──────────────────────────────────────────────────────────────────────
# The Falconer criterion says: a 2-D layout preserves a full spectrum
# of distances if its fractal (Hausdorff) dimension dim_H > d/2 = 1.0.
#
# Before running any layout, we can estimate the graph's *intrinsic*
# dimension using the TwoNN method (Levina & Bickel 2004).  If the
# intrinsic dimension exceeds the embedding dimension, no layout can
# satisfy the criterion — the graph is intrinsically "too high-D" to
# flatten into 2-D without losing distance diversity.

feasibility = can_satisfy_falconer_2d(G)

print("Step 2 — Intrinsic dimension check")
print(f"  Estimated intrinsic dimension (d_int): {feasibility['d_int']:.2f}")
print(f"  Feasible in 2-D?  {feasibility['feasible_2d']}")
print(f"  Feasible in 3-D?  {feasibility['feasible_3d']}")
print(f"  → {feasibility['suggestion']}")
print()

# ──────────────────────────────────────────────────────────────────────
# Step 3: Evaluate individual layouts
# ──────────────────────────────────────────────────────────────────────
# evaluate_layout() computes:
#   dim_h     – fractal (correlation) dimension of the 2-D positions
#   threshold – d/2 = 1.0 (the Falconer threshold for 2-D)
#   passes    – True if dim_h > threshold
#   ratio     – dim_h / threshold (>1 means comfortably above)
#   unique    – fraction of distinct pairwise Euclidean distances
#   entropy   – Shannon entropy of the distance distribution
#   positions – (N, 2) array of node coordinates

print("Step 3 — Individual layout evaluation")
print()

for layout_name in ["spring", "mds", "spectral", "diffusion"]:
    result = evaluate_layout(G, layout=layout_name, seed=42)
    status = "PASS ✓" if result["passes"] else "FAIL ✗"
    print(f"  {layout_name:<12}  "
          f"dim_H = {result['dim_h']:.3f}  "
          f"unique = {result['unique']:.3f}  "
          f"entropy = {result['entropy']:.2f}  "
          f"[{status}]")

print()

# ──────────────────────────────────────────────────────────────────────
# Step 4: Compare dim_H across layouts
# ──────────────────────────────────────────────────────────────────────
# Higher dim_H means the layout preserves more distance diversity.
# A dim_H > 1.0 means the layout satisfies the Falconer criterion:
# the set of pairwise distances has positive Lebesgue measure (it is
# not "collapsed" to a lower-dimensional subset of the line).

print("Step 4 — Comparing dim_H across layouts")
print()

# Collect all results and sort by dim_H
all_results = []
for layout_name in ["spring", "mds", "spectral", "diffusion"]:
    r = evaluate_layout(G, layout=layout_name, seed=42)
    all_results.append(r)

all_results.sort(key=lambda r: r["dim_h"], reverse=True)

print(f"  {'Rank':<5} {'Layout':<12} {'dim_H':>7}  {'Passes?':>8}")
print(f"  {'─'*5} {'─'*12} {'─'*7}  {'─'*8}")
for i, r in enumerate(all_results, 1):
    mark = "YES" if r["passes"] else "NO"
    print(f"  {i:<5} {r['name']:<12} {r['dim_h']:>7.3f}  {mark:>8}")

print()

# ──────────────────────────────────────────────────────────────────────
# Step 5: Auto-select the best layout
# ──────────────────────────────────────────────────────────────────────
# select_best_layout() tries every registered layout and returns the
# one with the highest dim_H.  It also warns if no layout passes.

best = select_best_layout(G, seed=42)

print("Step 5 — Best layout selection")
print(f"  Winner:        {best['name']}")
print(f"  dim_H:         {best['dim_h']:.3f}")
print(f"  Passes Falconer? {best['passes']}")

if best["warning"]:
    print(f"  ⚠  {best['warning']}")
else:
    print(f"  The best layout ({best['name']}) comfortably satisfies the "
          f"Falconer criterion (dim_H > 1.0).")

print()

# ──────────────────────────────────────────────────────────────────────
# Step 6: Interpret the results
# ──────────────────────────────────────────────────────────────────────
# What do these numbers actually mean?
#
# • dim_H (fractal dimension):
#     Measures how "space-filling" the node positions are in 2-D.
#     A line has dim_H ≈ 1.0; a uniformly filled square has dim_H ≈ 2.0.
#     The Falconer criterion requires dim_H > d/2 = 1.0 for 2-D.
#     Higher is better — it means the layout uses the plane well and
#     preserves a rich set of pairwise distances.
#
# • unique (unique distance ratio):
#     Fraction of distinct pairwise Euclidean distances.
#     A value near 1.0 means almost every pair has a unique distance,
#     which is a hallmark of a well-spread embedding.
#
# • entropy (Shannon entropy of distances):
#     Measures how "uniform" the distance distribution is.
#     Higher entropy → more uniform spread → better distance preservation.
#
# • passes (bool):
#     The layout satisfies the Falconer criterion (dim_H > 1.0).
#     This is the strongest guarantee: the distance set has positive
#     Lebesgue measure, meaning you recover a full spectrum of scales.

best_r = best["best"]  # full result dict for the winner

print("Step 6 — Interpretation")
print()
print(f"  The {best['name']} layout achieves dim_H = {best_r['dim_h']:.3f}, "
      f"which is {'above' if best_r['passes'] else 'below'} the "
      f"Falconer threshold of 1.0.")
print()
print(f"  • The {best_r['unique']:.1%} unique-distance ratio means "
      f"nearly all {G.number_of_nodes() * (G.number_of_nodes() - 1) // 2} "
      f"pairwise distances are distinct.")
print(f"  • The distance entropy of {best_r['entropy']:.2f} bits indicates "
      f"{'good' if best_r['entropy'] > 6 else 'moderate'} spread across scales.")
print()

if best_r["passes"]:
    print("  Conclusion: This layout preserves the full distance structure.")
    print("  Downstream tasks (clustering, anomaly detection, visualization)")
    print("  can rely on Euclidean distances in the embedding.")
else:
    print("  Conclusion: This layout compresses some distance scales.")
    print("  Consider a higher-dimensional embedding or a different layout.")

print()
print("─" * 55)
print("Done! This tutorial covered the core falconer-layout workflow.")
print("For more, see: https://github.com/<repo>/falconer-layout")
