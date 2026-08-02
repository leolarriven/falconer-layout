#!/usr/bin/env python3
"""Generate final publication figures for the Falconer layout report.

Reads experiment CSVs and produces four figures:
  p4_fig1_estimator_comparison.png  – bar chart of 3 estimators on 4 point clouds
  p4_fig2_layout_comparison.png     – grouped bars for 5 layouts (dim_H + stress)
  p4_fig3_scalability.png           – dim_H vs graph size line plot
  p4_fig4_orthogonality.png         – dim_H vs stress scatter with regression
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

EXPERIMENTS = Path(__file__).parent

# Consistent colour palette across figures
COLORS = {
    "Topolow": "#2166AC",
    "Maxent": "#B2182B",
    "Spring": "#4DAF4A",
    "Spectral": "#FF7F00",
    "Diffusion": "#984EA3",
    "MDS": "#A65628",
}

# Colour palette for estimators (fig 1)
EST_COLORS = {
    "Box-counting": "#4C72B0",
    "PH": "#55A868",
    "Correlation": "#C44E52",
}

# Colour palette for scalability (fig 3)
SCAL_COLORS = {"diffusion": "#984EA3", "spring": "#4DAF4A"}

LAYOUT_ORDER = ["Topolow", "Maxent", "Spring", "Spectral", "Diffusion"]
LAYOUT_MAP = {
    "topolow": "Topolow",
    "maxent": "Maxent",
    "spring": "Spring",
    "spectral": "Spectral",
    "diffusion": "Diffusion",
    "mds": "MDS",
}


# ===================================================================
# Figure 1 – Estimator comparison on known point clouds
# ===================================================================
def _make_point_cloud(name: str, n: int = 500, seed: int = 42) -> np.ndarray:
    """Return a (N, 3) array for one of four known point clouds."""
    rng = np.random.default_rng(seed)
    if name == "1D line":
        t = rng.uniform(0, 1, (n, 1))
        return np.hstack([t, np.zeros((n, 2))])
    if name == "2D plane":
        return rng.uniform(0, 1, (n, 3)) * np.array([1, 1, 0])
    if name == "3D cloud":
        return rng.uniform(0, 1, (n, 3))
    if name == "Sierpinski":
        # Iterative Sierpinski triangle in 2-D (embedded in 3-D).
        verts = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
        pts = np.array([0.5, 0.5])
        pts_list = []
        for _ in range(n):
            v = verts[rng.integers(0, 3)]
            pts = (pts + v) / 2
            pts_list.append(pts)
        pts = np.array(pts_list)
        return np.column_stack([pts, np.zeros(n)])
    raise ValueError(name)


def _boxcount_dim(points: np.ndarray) -> float:
    """Box-counting dimension using the project's own implementation."""
    from falconer.dimension import fractal_dimension
    dim, _, _ = fractal_dimension(points, d=min(points.shape[1], 3))
    return dim


def _ph_dim(points: np.ndarray) -> float:
    """Persistent-homology dimension (0-dim) via the project's implementation."""
    from falconer.dimension import ph_dimension
    return ph_dimension(points, d=min(points.shape[1], 3))


def _corr_dim(points: np.ndarray) -> float:
    """Correlation dimension via the project's Grassberger-Procaccia implementation."""
    from falconer.dimension import correlation_dimension
    return correlation_dimension(points, d=min(points.shape[1], 3))


def fig1_estimator_comparison():
    """Bar chart comparing 3 estimators on 4 known point clouds."""
    clouds = ["1D line", "2D plane", "3D cloud", "Sierpinski"]
    true_dims = {"1D line": 1.0, "2D plane": 2.0, "3D cloud": 3.0,
                 "Sierpinski": np.log(3) / np.log(2)}
    estimators = {
        "Box-counting": _boxcount_dim,
        "PH": _ph_dim,
        "Correlation": _corr_dim,
    }

    data = {}
    for name in clouds:
        pts = _make_point_cloud(name, n=500)
        data[name] = {est_name: fn(pts) for est_name, fn in estimators.items()}

    # Build arrays for grouped bars
    n_clouds = len(clouds)
    n_est = len(estimators)
    x = np.arange(n_clouds)
    width = 0.22

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (est_name, color) in enumerate(EST_COLORS.items()):
        vals = [data[c][est_name] for c in clouds]
        ax.bar(x + i * width, vals, width, label=est_name, color=color,
               edgecolor="white", linewidth=0.6)

    # True dimension lines
    for j, c in enumerate(clouds):
        ax.hlines(true_dims[c], x[j] - 0.05, x[j] + n_est * width - 0.05 + 0.05,
                  colors="black", linestyles="dashed", linewidth=1.2, zorder=3)

    ax.set_xticks(x + width)
    ax.set_xticklabels(clouds)
    ax.set_ylabel("Estimated Dimension")
    ax.set_title("Dimension Estimator Comparison")
    ax.set_ylim(0, 3.8)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(EXPERIMENTS / "p4_fig1_estimator_comparison.png")
    plt.close(fig)
    print("[fig1] Saved p4_fig1_estimator_comparison.png")


# ===================================================================
# Figure 2 – Layout comparison (dim_H and stress)
# ===================================================================
def fig2_layout_comparison():
    """Grouped bar chart: dim_H and stress for 5 layouts, side-by-side subplots."""
    df = pd.read_csv(EXPERIMENTS / "p3_results.csv")
    df["layout"] = df["layout"].map(LAYOUT_MAP)

    means = df.groupby("layout")[["dim_H", "stress"]].mean()
    sems = df.groupby("layout")[["dim_H", "stress"]].sem()
    means = means.reindex(LAYOUT_ORDER)
    sems = sems.reindex(LAYOUT_ORDER)

    x = np.arange(len(LAYOUT_ORDER))
    width = 0.55

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)

    # --- dim_H ---
    bars1 = ax1.bar(x, means["dim_H"], width,
                    yerr=sems["dim_H"], capsize=3, color=[COLORS[l] for l in LAYOUT_ORDER],
                    edgecolor="white", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(LAYOUT_ORDER, rotation=30, ha="right")
    ax1.set_ylabel("dim_H")
    ax1.set_title("Hausdorff Dimension")

    # --- stress ---
    bars2 = ax2.bar(x, means["stress"], width,
                    yerr=sems["stress"], capsize=3, color=[COLORS[l] for l in LAYOUT_ORDER],
                    edgecolor="white", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(LAYOUT_ORDER, rotation=30, ha="right")
    ax2.set_ylabel("Stress")
    ax2.set_title("Stress")

    fig.suptitle("Layout Comparison: dim_H and Stress", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(EXPERIMENTS / "p4_fig2_layout_comparison.png")
    plt.close(fig)
    print("[fig2] Saved p4_fig2_layout_comparison.png")


# ===================================================================
# Figure 3 – Scalability (dim_H vs graph size)
# ===================================================================
def fig3_scalability():
    """Line plot of dim_H vs n for diffusion and spring, with Falconer threshold."""
    df = pd.read_csv(EXPERIMENTS / "p2_results.csv")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    for layout, color in SCAL_COLORS.items():
        sub = df[df["layout"] == layout]
        # Mean and SEM across graph types per (n, layout)
        grouped = sub.groupby("n")["dim_H"].agg(["mean", "std", "count"])
        grouped["sem"] = grouped["std"] / np.sqrt(grouped["count"])
        ax.errorbar(grouped.index, grouped["mean"], yerr=grouped["sem"],
                    marker="o", markersize=5, linewidth=1.8, capsize=3,
                    label=layout.capitalize(), color=color)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="dim_H = 1.0 (Falconer)")
    ax.set_xlabel("Graph size (n)")
    ax.set_ylabel("dim_H")
    ax.set_title("Scalability: dim_H vs Graph Size")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.set_xticklabels(["50", "100", "200", "500", "1000"])
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(EXPERIMENTS / "p4_fig3_scalability.png")
    plt.close(fig)
    print("[fig3] Saved p4_fig3_scalability.png")


# ===================================================================
# Figure 4 – Orthogonality (dim_H vs stress scatter)
# ===================================================================
def fig4_orthogonality():
    """Scatter plot of dim_H vs stress coloured by layout, with regression line."""
    df = pd.read_csv(EXPERIMENTS / "p0_results.csv")
    df["layout"] = df["layout"].map(LAYOUT_MAP)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for layout in sorted(df["layout"].unique()):
        if layout not in COLORS:
            continue
        sub = df[df["layout"] == layout]
        ax.scatter(sub["dim_H"], sub["stress"], s=18, alpha=0.7,
                   color=COLORS[layout], label=layout, edgecolors="white",
                   linewidths=0.3)

    # Overall regression
    slope, intercept, r, p, se = sp_stats.linregress(df["dim_H"], df["stress"])
    x_fit = np.linspace(df["dim_H"].min(), df["dim_H"].max(), 200)
    ax.plot(x_fit, slope * x_fit + intercept, "k--", linewidth=1.0,
            label=f"OLS (slope={slope:.3f})")

    ax.set_xlabel("dim_H")
    ax.set_ylabel("Stress")
    ax.set_title(f"dim_H is Orthogonal to Stress (r={abs(r):.3f})")
    ax.legend(frameon=False, loc="upper left", markerscale=1.3)
    fig.tight_layout()
    fig.savefig(EXPERIMENTS / "p4_fig4_orthogonality.png")
    plt.close(fig)
    print("[fig4] Saved p4_fig4_orthogonality.png")


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    # Add the project src to the path so we can import dimension.py
    src_dir = str(EXPERIMENTS.parent / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    fig1_estimator_comparison()
    fig2_layout_comparison()
    fig3_scalability()
    fig4_orthogonality()
    print("\nAll 4 figures generated successfully.")
