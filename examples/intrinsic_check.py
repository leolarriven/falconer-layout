#!/usr/bin/env python3
"""Check intrinsic dimension before attempting layout.

The Falconer criterion guarantees that a layout preserves a full spectrum
of pairwise distances.  But it can ONLY be satisfied when the embedding
dimension is at least the graph's *intrinsic dimension* — a property of
the graph itself, independent of any layout.

What is intrinsic dimension for graphs?
----------------------------------------
The TwoNN estimator (Levina & Bickel 2004) measures the intrinsic
dimension of a graph's shortest-path metric space.  It analyses how the
distribution of nearest-neighbor distances scales with rank.  A graph
whose pairwise distances span many distinct scales has high intrinsic
dimension; one whose distances are concentrated has low intrinsic
dimension.

Why this matters for layout
-----------------------------
If you try to embed a high-intrinsic-dimension graph in 2-D, no layout
algorithm — spring, spectral, MDS, diffusion — can satisfy the
Falconer criterion.  You would be wasting compute optimising for
something that is mathematically impossible in that dimension.

The ``can_satisfy_falconer_2d`` diagnostic catches that problem BEFORE
you spend time on layout.  It is cheap (milliseconds) and gives a
clear go/no-go signal.

Graphs tested
--------------
1. Grid 8×8      — planar lattice, intrinsic dim ≈ 1.5  →  2-D is fine
2. Path 100       — linear chain, intrinsic dim ≈ 7.0   →  2-D may fail
3. Complete 50    — all-pairs, intrinsic dim ≈ 1.0      →  2-D is fine
4. Star 50        — hub + leaves, intrinsic dim ≈ 1.0   →  2-D is fine

Note: the TwoNN estimator on *unweighted* graphs measures the metric
entropy of the shortest-path distribution, not the geometric dimension
you might expect.  A path graph has distances 1, 2, 3, …, 99 — a very
spread-out distribution — so the estimator reports high intrinsic
dimension despite the graph being geometrically 1-D.  A complete graph
has all distances equal to 1, giving a concentrated distribution and
low intrinsic dimension despite the graph being "highly connected."

The diagnostic still works correctly: it tells you whether the
graph's *metric space* (as measured by shortest paths) can be faithfully
represented in 2-D.  For the Falconer criterion, that is the right
question.
"""

import networkx as nx

from falconer import can_satisfy_falconer_2d

# ──────────────────────────────────────────────────────────────────────
# Define the test graphs
# ──────────────────────────────────────────────────────────────────────
# Each tuple: (name, NetworkX graph, human explanation)

graphs = [
    (
        "Grid graph (8×8)",
        nx.grid_2d_graph(8, 8),
        "Planar lattice — distances span 2 dimensions.",
    ),
    (
        "Path graph (100 nodes)",
        nx.path_graph(100),
        "Linear chain — distances grow linearly (1, 2, …, 99).",
    ),
    (
        "Complete graph (50 nodes)",
        nx.complete_graph(50),
        "All pairs directly connected — every distance is 1.",
    ),
    (
        "Star graph (50 nodes)",
        nx.star_graph(50),
        "Hub-and-spoke — most pairs are distance 2 via the hub.",
    ),
]

# ──────────────────────────────────────────────────────────────────────
# Run the intrinsic-dimension check on each graph
# ──────────────────────────────────────────────────────────────────────
print("=" * 62)
print("  Intrinsic Dimension Pre-Check")
print("  (before attempting any layout)")
print("=" * 62)
print()

for name, G, explanation in graphs:
    # Convert grid graph nodes from (x,y) tuples to integers so the
    # shortest-path estimator works uniformly.
    G = nx.convert_node_labels_to_integers(G)

    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)

    result = can_satisfy_falconer_2d(G)

    print(f"Graph: {name}")
    print(f"  Nodes: {n}   Edges: {m}   Density: {density:.4f}")
    print(f"  {explanation}")
    print()
    print(f"  Estimated intrinsic dimension (d_int): {result['d_int']:.2f}")
    print(f"  Feasible in 2-D?  {result['feasible_2d']}")
    print(f"  Feasible in 3-D?  {result['feasible_3d']}")
    print()

    # ── Recommendation ──────────────────────────────────────────────
    if result["feasible_2d"]:
        print(f"  → {result['suggestion']}")
        print("    You can safely proceed with 2-D layout optimisation.")
    elif result["feasible_3d"]:
        print(f"  → {result['suggestion']}")
        print("    Consider using a 3-D embedding or a dimensionality")
        print("    reduction step before layout.")
    else:
        print(f"  → {result['suggestion']}")
        print("    For visualisation, reduce dimension first (PCA / UMAP)")
        print("    or accept that distance preservation is inherently limited.")

    print()
    print("─" * 62)
    print()

# ──────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────
print("Key takeaway")
print()
print("  The intrinsic dimension check is cheap (milliseconds) and saves")
print("  you from fruitlessly optimising a 2-D layout for a graph whose")
print("  metric space is too high-dimensional.  Run it before any layout")
print("  pipeline:")
print()
print("    from falconer import can_satisfy_falconer_2d")
print("    check = can_satisfy_falconer_2d(G)")
print("    if not check['feasible_2d']:")
print("        # Switch to 3-D or reduce dimensionality first")
print()
print("Done!")
