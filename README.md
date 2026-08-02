# falconer-layout

Graph layout evaluation using the Falconer distance-set criterion.

## What is this?

The Falconer distance-set criterion (Falconer 1985) states that if a
point set in R^d has Hausdorff dimension dim_H > d/2, the pairwise
distance set has positive Lebesgue measure -- no distance scales are
missing. For 2D layouts, the threshold is dim_H > 1.0.

Inspired by Hong Wang's Fields Medal 2026 work on the Falconer problem
([arXiv:1808.09346](https://arxiv.org/abs/1808.09346)). This package
estimates fractal dimension of graph layouts and checks the criterion.

## Key finding

Fractal dimension is **orthogonal** to traditional layout quality metrics.

Across 60 graphs and 4 layout algorithms (240 instances):

| Metric                  | Pearson r | p-value |
|-------------------------|-----------|---------|
| Normalized stress       | +0.004    | 0.950   |
| EMST faithfulness       | -0.014    | 0.833   |
| Unique distance ratio   | -0.066    | 0.306   |
| Distance entropy        | +0.120    | 0.064   |

All Pearson correlations fall below |r| = 0.12. Of 60 graphs, only 4
(6.7%) produced the same "best" layout when optimizing dim_H versus
minimizing stress.

A layout can have excellent fractal dimension but poor stress, and vice
versa. The Falconer criterion is a valid diagnostic -- it measures whether
the layout fills the embedding plane with sufficient complexity -- but it
is not an optimizer for traditional quality metrics.

## Installation

```bash
pip install -e .
```

Dependencies: `networkx>=3.0`, `numpy>=1.24`, `scipy>=1.10`

Optional: `matplotlib>=3.7` (viz), `pytest>=7.0` (tests).

## Quick start

```python
from falconer import evaluate_layout, select_best_layout, can_satisfy_falconer_2d
import networkx as nx

G = nx.barabasi_albert_graph(200, 3)

# Check if the graph can satisfy the Falconer criterion in 2D
check = can_satisfy_falconer_2d(G)
print(check)  # {'d_int': 1.8, 'feasible_2d': True}

# Evaluate a layout
result = evaluate_layout(G, layout='diffusion')
print(result['dim_h'], result['passes'])

# Find the best layout across all registered methods
best = select_best_layout(G)
print(best['name'], best['dim_h'])
```

## Available layouts

| Layout      | Method                        | Best for                       |
|-------------|-------------------------------|--------------------------------|
| spring      | Fruchterman-Reingold          | General purpose, fast          |
| mds         | Classical MDS                 | Distance-preserving embedding  |
| spectral    | Laplacian eigenvectors        | Cluster structure              |
| diffusion   | Heat-kernel on graph          | Smooth, manifold-like          |

## Dimension estimators

Three estimators compared on known-dimension point clouds (n=200):

| Point cloud      | Expected | Box-counting | PH dimension | Correlation |
|------------------|----------|--------------|--------------|-------------|
| 1D line segment  | 1.0      | 0.86         | 0.88         | 1.12        |
| 2D unit square   | 2.0      | 1.01         | 1.59         | 1.98        |
| 3D cube (proj.)  | 2.0      | 1.13         | 1.99         | 2.00        |

The **correlation dimension** (Grassberger-Procaccia) is the most
accurate and is used as the default.

## Experiments

The `experiments/` directory contains the full evaluation:
p0 (correlations), p2 (scalability), p3 (literature comparison),
p4 (figures). CSV results and PNG figures are included.
See `report_results.md` for the full analysis.

## Limitations

- **dim_H does not predict layout quality.** It is an orthogonal
  diagnostic, not an optimizer for stress, crossings, or readability.
- **O(n^2) complexity** for dimension estimation. Practical limit ~1000 nodes.
- **Needs ~50+ nodes** for meaningful estimates.

## References

1. Falconer, K. *Sets with fractional dimensions and the visibility of points* (1985).
2. Wang, H., Guth, Iosevich, Ou. *On Falconer's distance set problem in the plane* (2019). [arXiv:1808.09346](https://arxiv.org/abs/1808.09346)
3. Grassberger, P. and Procaccia, I. *Measuring the strangeness of strange attractors* (1983).
4. Jaquette, J. and Schweinhart, B. *Fractal dimension estimation with persistent homology* (2019).

## License

MIT
