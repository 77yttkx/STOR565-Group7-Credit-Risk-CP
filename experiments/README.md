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
| `results/results_summary.json` | Machine-readable summary of the above |
| `../report/figures/fig_4_*.png` | Figures 5.1–5.5 used in `report/05_results.md` |
