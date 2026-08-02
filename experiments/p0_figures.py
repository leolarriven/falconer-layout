"""Generate publication-quality figures for Phase 0 benchmark results.

Reads p0_results.csv and produces four figures:
  1. dim_H vs Normalized Stress (scatter, colored by layout, regression line)
  2. dim_H vs EMST Shape Faithfulness (scatter, colored by layout)
  3. dim_H distribution by layout (box plot)
  4. Metric correlation heatmap

Usage:
    python experiments/p0_figures.py
"""

import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPERIMENT_DIR = Path(__file__).resolve().parent
CSV_PATH = EXPERIMENT_DIR / "p0_results.csv"

# Output paths
FIG1_PATH = EXPERIMENT_DIR / "p0_fig1_correlation_stress.png"
FIG2_PATH = EXPERIMENT_DIR / "p0_fig2_correlation_emst.png"
FIG3_PATH = EXPERIMENT_DIR / "p0_fig3_boxplot.png"
FIG4_PATH = EXPERIMENT_DIR / "p0_fig4_heatmap.png"

LAYOUTS = ["spring", "mds", "spectral", "diffusion"]
METRIC_COLS = ["dim_H", "stress", "emst", "unique_ratio", "entropy"]
METRIC_LABELS = {
    "dim_H": "dim_H",
    "stress": "Normalized Stress",
    "emst": "EMST Faithfulness",
    "unique_ratio": "Unique Ratio",
    "entropy": "Shannon Entropy",
}

# Consistent color palette (colorblind-friendly, via tab10 subset)
LAYOUT_COLORS = {
    "spring":   "#0072B2",
    "mds":      "#D55E00",
    "spectral": "#009E73",
    "diffusion": "#CC79A7",
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_csv(path: Path) -> list[dict]:
    """Load CSV into list of dicts, coercing numeric fields to float."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec = {}
            for k, v in row.items():
                if k in ("dim_H", "stress", "emst", "unique_ratio", "entropy",
                         "n_nodes", "n_edges"):
                    rec[k] = float(v) if v and v != "NaN" else float("nan")
                else:
                    rec[k] = v
            rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _setup_ax(ax, title: str, xlabel: str, ylabel: str):
    """Common axes formatting."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(labelsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.grid(True, alpha=0.25, linewidth=0.5)


def _legend_layouts(ax, present_layouts: list[str], markersize: float = 7.0):
    """Add a layout legend with consistent colors."""
    handles = [
        plt.Line2D([0], [0], marker="o", color="none",
                   markerfacecolor=LAYOUT_COLORS[lay],
                   markeredgecolor="white", markeredgewidth=0.4,
                   markersize=markersize, label=lay.capitalize())
        for lay in present_layouts
    ]
    ax.legend(handles=handles, loc="best", fontsize=9, framealpha=0.85,
              edgecolor="#cccccc", handletextpad=0.4, columnspacing=1.0)


# ---------------------------------------------------------------------------
# Figure 1: dim_H vs Normalized Stress
# ---------------------------------------------------------------------------


def _linreg(x: list[float], y: list[float]) -> tuple[float, float]:
    """Simple least-squares slope, intercept (no numpy dependency needed)."""
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    den = sum((xi - mx) ** 2 for xi in x)
    slope = num / den if den != 0 else 0.0
    intercept = my - slope * mx
    return slope, intercept


def fig1_stress(rows: list[dict]) -> None:
    """dim_H vs Normalized Stress, colored by layout, with regression line."""
    # Group by layout
    by_layout: dict[str, list[tuple[float, float]]] = {l: [] for l in LAYOUTS}
    for r in rows:
        lay = r["layout"]
        dh = r["dim_H"]
        st = r["stress"]
        if not math.isnan(dh) and not math.isnan(st):
            by_layout[lay].append((dh, st))

    fig, ax = plt.subplots(figsize=(7, 5))
    present = []
    for lay in LAYOUTS:
        pts = by_layout[lay]
        if not pts:
            continue
        present.append(lay)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.scatter(xs, ys, c=LAYOUT_COLORS[lay], s=28, alpha=0.72,
                   edgecolors="white", linewidths=0.3, zorder=3)
    _legend_layouts(ax, present)

    # Global regression line
    all_x, all_y = [], []
    for lay in LAYOUTS:
        for dh, st in by_layout[lay]:
            all_x.append(dh)
            all_y.append(st)
    if len(all_x) > 2:
        slope, intercept = _linreg(all_x, all_y)
        xs_line = [min(all_x), max(all_x)]
        ys_line = [slope * x + intercept for x in xs_line]
        ax.plot(xs_line, ys_line, color="#333333", linewidth=1.2,
                linestyle="--", zorder=4, label="_nolegend_")

    _setup_ax(ax, "dim_H vs Normalized Stress",
              "Fractal Dimension (dim_H)", "Normalized Stress")
    fig.tight_layout()
    fig.savefig(FIG1_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG1_PATH}")


# ---------------------------------------------------------------------------
# Figure 2: dim_H vs EMST Shape Faithfulness
# ---------------------------------------------------------------------------


def fig2_emst(rows: list[dict]) -> None:
    """dim_H vs EMST shape faithfulness, colored by layout."""
    by_layout: dict[str, list[tuple[float, float]]] = {l: [] for l in LAYOUTS}
    for r in rows:
        lay = r["layout"]
        dh = r["dim_H"]
        em = r["emst"]
        if not math.isnan(dh) and not math.isnan(em):
            by_layout[lay].append((dh, em))

    fig, ax = plt.subplots(figsize=(7, 5))
    present = []
    for lay in LAYOUTS:
        pts = by_layout[lay]
        if not pts:
            continue
        present.append(lay)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.scatter(xs, ys, c=LAYOUT_COLORS[lay], s=28, alpha=0.72,
                   edgecolors="white", linewidths=0.3, zorder=3)
    _legend_layouts(ax, present)

    # Global regression line
    all_x, all_y = [], []
    for lay in LAYOUTS:
        for dh, em in by_layout[lay]:
            all_x.append(dh)
            all_y.append(em)
    if len(all_x) > 2:
        slope, intercept = _linreg(all_x, all_y)
        xs_line = [min(all_x), max(all_x)]
        ys_line = [slope * x + intercept for x in xs_line]
        ax.plot(xs_line, ys_line, color="#333333", linewidth=1.2,
                linestyle="--", zorder=4, label="_nolegend_")

    _setup_ax(ax, "dim_H vs Shape Faithfulness (EMST)",
              "Fractal Dimension (dim_H)", "EMST Faithfulness")
    fig.tight_layout()
    fig.savefig(FIG2_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG2_PATH}")


# ---------------------------------------------------------------------------
# Figure 3: Box plot of dim_H by layout
# ---------------------------------------------------------------------------


def fig3_boxplot(rows: list[dict]) -> None:
    """Box plot of dim_H distribution for each layout."""
    data: dict[str, list[float]] = {l: [] for l in LAYOUTS}
    for r in rows:
        dh = r["dim_H"]
        if not math.isnan(dh):
            data[r["layout"]].append(dh)

    fig, ax = plt.subplots(figsize=(7, 5))
    present = [l for l in LAYOUTS if data[l]]
    box_data = [data[l] for l in present]
    positions = list(range(1, len(present) + 1))
    colors = [LAYOUT_COLORS[l] for l in present]

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker="o", markersize=3.5, alpha=0.5,
                        markerfacecolor="#888888", markeredgecolor="white",
                        linewidth=0.3),
        medianprops=dict(color="#333333", linewidth=1.4),
        whiskerprops=dict(linewidth=0.9, color="#555555"),
        capprops=dict(linewidth=0.9, color="#555555"),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels([l.capitalize() for l in present], fontsize=10)
    _setup_ax(ax, "dim_H Distribution by Layout",
              "Layout Algorithm", "Fractal Dimension (dim_H)")
    fig.tight_layout()
    fig.savefig(FIG3_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG3_PATH}")


# ---------------------------------------------------------------------------
# Figure 4: Correlation heatmap
# ---------------------------------------------------------------------------


def _pearson(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation coefficient."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return cov / (sx * sy)


def fig4_heatmap(rows: list[dict]) -> None:
    """Correlation heatmap between all five metrics."""
    # Collect valid rows (no NaN in any metric)
    valid = [r for r in rows
             if all(not math.isnan(r[m]) for m in METRIC_COLS)]

    if len(valid) < 3:
        print("WARNING: fewer than 3 valid rows for heatmap, skipping.")
        return

    n = len(METRIC_COLS)
    matrix = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            xi = [r[METRIC_COLS[i]] for r in valid]
            xj = [r[METRIC_COLS[j]] for r in valid]
            matrix[i][j] = _pearson(xi, xj)

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.RdBu_r
    im = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    labels = [METRIC_LABELS[c] for c in METRIC_COLS]
    ticks = range(n)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(labels, fontsize=9, rotation=45, ha="right")
    ax.set_yticks(list(ticks))
    ax.set_yticklabels(labels, fontsize=9)

    # Annotate each cell
    for i in range(n):
        for j in range(n):
            val = matrix[i][j]
            # Use white text on dark backgrounds, black on light
            brightness = abs(val)
            text_color = "white" if brightness > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color=text_color, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08, shrink=0.92)
    cbar.set_label("Pearson r", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    ax.set_title("Metric Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG4_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG4_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    if not CSV_PATH.exists():
        print(f"ERROR: CSV not found at {CSV_PATH}", file=sys.stderr)
        sys.exit(1)

    rows = load_csv(CSV_PATH)
    print(f"Loaded {len(rows)} rows from {CSV_PATH.name}")

    fig1_stress(rows)
    fig2_emst(rows)
    fig3_boxplot(rows)
    fig4_heatmap(rows)

    print("All figures generated.")


if __name__ == "__main__":
    main()
