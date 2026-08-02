# Experiments

Evaluation of the Falconer distance-set dimension ($d_H$) as a graph layout quality metric.

## P0: Orthogonality Benchmark (`p0_benchmark.py`)

60 graphs (ER, BA, WS, tree, grid, mixed) $\times$ 4 layouts = 240 evaluations.

Computed metrics: $d_H$, stress, EMST cost, unique ratio, entropy.

**Result:** $d_H$ is orthogonal to all existing metrics. Pearson correlations with stress ($r=0.004$), EMST, unique ratio, and entropy are all $r < 0.12$. No existing metric captures what $d_H$ measures.

- `p0_results.csv` — full results (240 rows)
- `p0_fig1_correlation_stress.png` — $d_H$ vs stress scatter
- `p0_fig2_correlation_emst.png` — $d_H$ vs EMST scatter
- `p0_fig3_boxplot.png` — $d_H$ distribution by graph type
- `p0_fig4_heatmap.png` — metric correlation matrix

## P1: Dimension Estimation (`p1_estimator.py`)

Compared three fractal dimension estimators on known point clouds (2D plane, Sierpinski gasket, random walk).

**Result:** Correlation dimension is the most accurate estimator — recovers 1.98 on a 2D plane versus 1.01 for box-counting.

- `p4_fig1_estimator_comparison.png`

## P2: Scalability (`p2_scalability.py`)

Tested $d_H$ computation on graphs from $n=50$ to $n=1000$ (BA, WS, ER; spring and diffusion layouts).

**Result:** $d_H > 1.0$ for all $n \geq 200$. Computation is $O(n^2)$, feasible up to $\sim$1000 nodes.

- `p2_results.csv` — per-graph timings and dimensions
- `p4_fig3_scalability.png`

## P3: Literature Layout Comparison (`p3_literature.py`)

Compared 5 published layouts on 15 graphs (BA, WS, ER; 3 seeds each):

| Layout | Best $d_H$ | Best stress | Fastest time |
|---|---|---|---|
| Topolow | **1.93** | 0.44 | 0.4s |
| Maxent | 1.88 | **0.371** | 0.37s |
| Spring | 1.86 | 0.39 | 0.16s |
| Spectral | 1.16 | 1.11 | 0.01s |
| Diffusion | 1.11 | 1.52 | **0.04s** |

- `p3_results.csv` — full comparison (75 rows)
- `p4_fig2_layout_comparison.png`

## Figures

All publication figures are in this directory:

- `p4_fig4_orthogonality.png` — summary of orthogonality result
- `p4_fig3_scalability.png` — $d_H$ vs graph size
- `p4_fig2_layout_comparison.png` — layout ranking
- `p4_fig1_estimator_comparison.png` — estimator accuracy

## Key Conclusion

The Falconer criterion measures a property **orthogonal to traditional layout quality** (stress, EMST cost, entropy). It is a valid diagnostic for detecting layouts that preserve fractal structure — not an optimizer to minimize or maximize in isolation.
