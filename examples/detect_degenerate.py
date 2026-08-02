#!/usr/bin/env python3
"""Detecting degenerate layouts with dim_H.

The Falconer criterion (dim_H > d/2) is MOST useful not for picking the
"best" layout among good ones, but for catching BAD layouts — collapsed,
degenerate configurations that destroy distance diversity.

This script shows four scenarios where dim_H acts as a quality gate:
  1. Normal spring layout    → dim_H ≈ 2.0  (passes easily)
  2. Collapsed onto a line   → dim_H ≈ 1.0  (borderline)
  3. Single cluster (all same pos) → dim_H ≈ 0.0  (fails badly)
  4. Ring (circle)            → dim_H ≈ 1.0  (borderline)

Key insight: among GOOD layouts dim_H barely varies (r ≈ 0 with stress),
but for BAD layouts it drops sharply — making it an effective smoke alarm.
"""

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from falconer.criterion import falconer_criterion

# ── Build a graph ──────────────────────────────────────────────────────
G = nx.barabasi_albert_graph(150, 3, seed=42)
N = G.number_of_nodes()

# ── Scenario definitions ───────────────────────────────────────────────
# Each scenario produces an (N, 2) positions array by a different method.

scenarios = {
    "Normal (spring)": {
        "positions": np.array(list(nx.spring_layout(G, seed=42).values())),
        "desc": "Standard spring layout on a BA graph.",
        "expect": "dim_H ~2.0 → space-filling, distances are diverse.",
    },
    "Collapsed (line)": {
        # All nodes placed along the diagonal y = x in [0, 1].
        "positions": np.column_stack([np.linspace(0, 1, N),
                                      np.linspace(0, 1, N)]),
        "desc": "All nodes lie on a single line segment.",
        "expect": "dim_H ~1.0 → only 1-D of distance variation survives.",
    },
    "Single cluster": {
        # All nodes at the same point → zero spread.
        "positions": np.full((N, 2), 0.5),
        "desc": "Every node placed at the exact same position.",
        "expect": "dim_H = 0.0 → all pairwise distances are zero.",
    },
    "Ring (circle)": {
        # Positions built below after N is known.
        "positions": None,
        "desc": "Nodes evenly spaced on a unit circle.",
        "expect": "dim_H ~1.0 → circle is 1-D, distance set is thin.",
    },
}

# Build the ring positions.
theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
scenarios["Ring (circle)"]["positions"] = np.column_stack(
    [np.cos(theta), np.sin(theta)]
)



# ── Evaluate each scenario ─────────────────────────────────────────────
print("=" * 62)
print("Detecting Degenerate Layouts with dim_H")
print("=" * 62)
print()

results = {}
for name, cfg in scenarios.items():
    pos = cfg["positions"]
    crit = falconer_criterion(pos, d=2)
    results[name] = {**crit, "desc": cfg["desc"], "expect": cfg["expect"]}

    status = "PASS" if crit["passes"] else "FAIL"
    print(f"── {name}")
    print(f"   {cfg['desc']}")
    print(f"   dim_H   = {crit['dim_h']:.4f}")
    print(f"   threshold = {crit['threshold']:.1f}  (d/2)")
    print(f"   [{status}]  {cfg['expect']}")
    print()

# ── Summary ────────────────────────────────────────────────────────────
print("=" * 62)
print("Take-away")
print("=" * 62)
print()
print("dim_H is a smoke alarm: it catches degenerate layouts (collapsed,")
print("linear, or clustered) where distance diversity is destroyed.")
print()
print("Among GOOD layouts, dim_H varies little — it does NOT predict which")
print("layout has lowest stress or looks best visually.  Use it to reject")
print("broken embeddings, not to rank good ones.")
print()

# ── Figure: 2 × 2 subplot grid ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
fig.suptitle("dim_H Detects Degenerate Layouts", fontsize=14, y=0.98)

for ax, (name, res) in zip(axes.flat, results.items()):
    pos = scenarios[name]["positions"]
    ax.scatter(pos[:, 0], pos[:, 1], s=12, alpha=0.7, edgecolors="none")
    ax.set_aspect("equal")

    status = "PASS" if res["passes"] else "FAIL"
    color = "tab:green" if res["passes"] else "tab:red"
    ax.set_title(f"{name}\ndim_H = {res['dim_h']:.3f}  [{status}]",
                 fontsize=11, color=color, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.tight_layout(rect=[0, 0, 1, 0.95])
import os
out_path = os.path.join(os.path.dirname(__file__), "degenerate_layouts.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Figure saved to {out_path}")
plt.close(fig)
