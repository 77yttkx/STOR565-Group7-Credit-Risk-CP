# Part 4: CP experiments and evaluation (owner: Xiyun)

Run from the repo root (about 20 s, needs numpy/pandas/scipy/matplotlib):

```
python experiments/run_experiments.py
```

Inputs are read-only: `cp_outputs/cp_sets_test.csv` (Part 3), plus `baseline_lr_outputs/lr_probs_{calibration,test}.csv` (Part 2), used only for the re-split check. Nothing upstream is refit or changed. Test labels are used only for evaluation.

| Output | Content |
|---|---|
| `results/cp_main_metrics.csv` | Per alpha: q_hat, coverage + 95% Clopper–Pearson CI, avg set size, {0}/{1}/{0,1}/empty rates, singleton accuracy |
| `results/cp_coverage_by_class.csv` | Coverage and set mix for y = 0 and y = 1 separately |
| `results/cp_set_type_profile.csv` | Size, default rate and p_default range of each set type |
| `results/cp_coverage_by_risk_band.csv` | Coverage and set size by band of predicted probability |
| `results/cp_resplit_runs.csv`, `cp_resplit_summary.csv` | 1,000 random 6,000/6,000 calibration/test re-splits of the pooled 12,000 (seed 565) vs Beta–Binomial theory |
| `results/cp_class_decomposition.csv` | Overall coverage as π₀·Cov₀ + π₁·Cov₁, the lowest defaulter coverage that still meets the target, who the misses are, and the calibration class mix |
| `results/cp_tradeoff_increments.csv` | Extra ambiguous sets per extra covered customer between consecutive targets |
| `results/cp_variance_decomposition.csv` | Calibration vs test parts of the coverage SD (theory), and where the official split falls among re-splits |
| `results/cp_vs_baseline.csv` | Sets containing label 1 vs the LR baseline's flagged customers and recall (read-only Part 2 metrics) |
| `results/results_summary.json` | Machine-readable summary of the above |
| `verify_report_numbers.py` | Recomputes each number quoted in Section 5 from `results/`, checks that it appears in `report/05_results.md`, and checks that the LaTeX version quotes the same numbers (36 checks; exits 1 on failure) |
| `../report/figures/fig_4_set_composition.png`, `fig_4_coverage_by_class.png` | Figures 5.1 and 5.2 in `report/05_results.md` |
| `../report/figures/fig_4_coverage_vs_target.png`, `fig_4_score_geometry.png`, `fig_4_resplit_coverage.png` | Supplementary figures |
