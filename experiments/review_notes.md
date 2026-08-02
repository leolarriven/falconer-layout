# Review Notes — Results & Discussion

## Numerical Accuracy

**Correlations (Table 1):** All Pearson/Spearman values verified against CSV. Stress r=+0.004, EMST r=−0.014, unique ratio r=−0.066, entropy r=+0.120 — all correct. Best-layout agreement 4/60 = 6.7% — correct.

**P3 layout comparison (Table 3):** Topolow dim_H=1.930, Maxent stress=0.371, all values match. Note: report uses population std (ddof=0) rather than the conventional sample std (ddof=1). This is a minor methodological choice but should be stated, since e.g. Topolow dim_H std is 0.033 (pop) vs 0.034 (sample).

**P2 scalability (Table 4):** All ranges and pass rates verified exactly. 100% pass for n≥200 confirmed. 5/6 at n=50 confirmed (ER diffusion dim_H=0.0).

## Factual Errors

1. **Node range misstated.** Results §1 claims "24–150 nodes." Actual range in P0 data is **10–150** (mix_9 has n=10). Correction: "10–150 nodes."

2. **Graph family count wrong.** Both Results §1 and Discussion §1 say "five families." The CSV has **six** distinct graph_type values: er, ba, ws, tree, grid, mix. The grid family is never mentioned in the text. Either the report should list six families or explain why grid is excluded from the count (e.g., if grid_0–3 are exact duplicates of grid_4–7, which they are — all metric values identical).

3. **Grid duplicates unacknowledged.** grid_0=grid_4, grid_1=grid_5, grid_2=grid_6, grid_3=grid_7 are byte-identical across all columns. The "60 graph instances" count is inflated by these 4 duplicates (56 unique graphs). The report should either deduplicate or note the duplication.

## Logic & Tone

**Discussion follows Results logically.** The orthogonality interpretation is sound and well-supported by the data. The honest framing that dim_H does not predict layout quality is appropriate and well-calibrated.

**One overstatement:** Discussion §1 claims "stress minimization naturally produces high dim_H." The P0 Spearman ρ=0.198 is statistically significant but weak — only the P3 algorithm-level comparison (Topolow/Maxent high dim_H + low stress) supports this claim clearly. Recommend softening to "stress-minimizing algorithms tend to achieve较高 dim_H in practice" or equivalent.

**Rounding ambiguity:** Discussion says "never exceeded |r| < 0.12." The raw max is 0.1196, which is technically < 0.12, but Table 1 rounds it to 0.120. Suggest rephrasing to "never exceeded |r| = 0.12" to avoid confusion with the table.

**Tone is appropriate** — academic, measured, honest about limitations (no proxy for quality, O(n²) cost, limited discriminative power at n≥200). The open questions section is productive rather than speculative.

## Corrections Needed (Priority Order)

| # | Location | Issue | Fix |
|---|----------|-------|-----|
| 1 | Results §1 | "24–150 nodes" | Change to "10–150 nodes" |
| 2 | Results §1, Discussion §1 | "five families" | Change to "six families" and add grid to the list |
| 3 | Results §1, Discussion §1 | Grid duplicates not noted | Add note: 4 grid pairs are identical; 56 unique graphs |
| 4 | Discussion §1 | "never exceeded \|r\| < 0.12" | Rephrase to avoid conflict with Table 1 rounding |
| 5 | Discussion §1 | "stress minimization naturally produces high dim_H" | Soften — ρ=0.198 is weak; qualify with P3 context |
