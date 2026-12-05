# 5. Experimental Results
_Owner: Xiyun. Scope: standard split conformal prediction (marginal CP) only. Numbers come from `experiments/results/` (regenerate with `python experiments/run_experiments.py`)._

The logistic regression, the 60/20/20 split and the three alpha levels are the same as in Sections 3 and 4. Test labels are used only to evaluate the sets.

## 5.1 Evaluation Metrics and Marginal Coverage

We built prediction sets Γ(x) for the 6,000 test customers at alpha = 0.20, 0.10 and 0.05, which correspond to targets of 80%, 90% and 95%. We evaluate them with two metrics:

Coverage = (1 / n_test) Σ_{i=1}^{n_test} 1{ y_i ∈ Γ(x_i) },  Average Set Size = (1 / n_test) Σ_{i=1}^{n_test} |Γ(x_i)|.

A set is one of {0} (no default), {1} (default), {0, 1} (ambiguous) or ∅ (empty). Singleton accuracy is the share of single-label sets whose label is correct.

| alpha | Target | q̂ | Coverage (95% CI) | Avg. size | {0} | {1} | {0,1} | ∅ | Singleton acc. |
|---|---|---|---|---|---|---|---|---|---|
| 0.20 | 80% | 0.431 | 78.9% (77.8–79.9) | 0.95 | 85.9% | 9.5% | 0.0% | 4.6% | 82.7% |
| 0.10 | 90% | 0.747 | 89.8% (89.0–90.5) | 1.23 | 73.5% | 3.7% | 22.9% | 0.0% | 86.7% |
| 0.05 | 95% | 0.851 | 95.0% (94.4–95.6) | 1.48 | 50.6% | 0.9% | 48.5% | 0.0% | 90.3% |

_Table 5.1. Test-set results (n = 6,000), with 95% Clopper–Pearson intervals. Source: `cp_main_metrics.csv`._

Coverage is close to every target (Table 5.1). At the 80% target, the Clopper–Pearson interval (77.8–79.9%) lies just below 80%, but this does not contradict the guarantee.

The guarantee P(Y ∈ Γ(X)) ≥ 1 − alpha (Section 4.4) averages over random calibration sets as well as new customers. The Clopper–Pearson interval, by contrast, holds this calibration set, and therefore q̂, fixed, so it reflects only test-sample noise. Once the variability of the calibration draw is included, the standard deviation of coverage is 0.73 percentage points, half of the variance coming from each source. The observed 78.9% is therefore only 1.5 standard deviations below the expected 80.0% (`cp_variance_decomposition.csv`; see also Section 5.4).

## 5.2 Coverage–Efficiency Trade-off

A higher target raises k, and with it the threshold q̂, from 0.431 to 0.747 to 0.851. With two labels, the set is an interval rule on p̂ = p̂(default | x): label 0 is included when p̂ ≤ q̂, and label 1 when p̂ ≥ 1 − q̂. Customers with 1 − q̂ ≤ p̂ ≤ q̂ therefore receive {0, 1}, and a larger q̂ widens this band.

Figure 5.1 shows the result:
- average set size rises from 0.95 to 1.48;
- the ambiguous share rises from 0% to 48.5%;
- the share of definite {1} sets falls from 9.5% to 0.9%, which is only 56 customers at the 95% target.

![Figure 5.1](figures/fig_4_set_composition.png)

*Figure 5.1. Share of test customers in each set type, by coverage target.*

Higher coverage therefore does not mean more decision value.
- Giving every customer {0, 1} would achieve 100% coverage and say nothing, so coverage must be read together with set size.
- The cost of extra coverage also rises. From 80% to 90%, each additional covered customer comes with 2.1 additional ambiguous sets; from 90% to 95%, with 4.9 (`cp_tradeoff_increments.csv`).
- The rise in singleton accuracy, from 82.7% to 90.3%, is a selection effect: the uncertain customers move into {0, 1}. It does not reflect a better model.

At the 80% target, q̂ = 0.431 is below 0.5, so there are no ambiguous sets. Instead, the 277 customers (4.6%) with 0.431 < p̂ < 0.569 receive ∅, which always misses; 53.8% of them defaulted. This happens because the baseline already reaches 81.0% accuracy at threshold 0.5 (Section 3). To meet the target and no more, CP drops labels for the customers the model is least certain about.

## 5.3 Class-wise Coverage

![Figure 5.2](figures/fig_4_coverage_by_class.png)

*Figure 5.2. Test coverage overall and by true class. Dashed lines mark the target.*

| Target | Non-default coverage (n = 4,642) | Default coverage (n = 1,358) | Lowest default coverage that still meets the target |
|---|---|---|---|
| 80% | 93.5% (92.7–94.2) | 29.0% (26.6–31.5) | 11.6% |
| 90% | 98.8% (98.4–99.1) | 58.9% (56.2–61.5) | 55.8% |
| 95% | 99.7% (99.4–99.8) | 79.2% (76.9–81.3) | 77.9% |

_Table 5.2. Coverage by true class with 95% Clopper–Pearson intervals. The last column is (1 − alpha − π₀)/π₁. Sources: `cp_coverage_by_class.csv`, `cp_class_decomposition.csv`._

Non-defaulters are over-covered at every level, whereas defaulters fall far short of the target (Figure 5.2, Table 5.2). Overall coverage is a weighted average of the two class coverages:

Coverage = π₀ · Cov₀ + π₁ · Cov₁,

where π₀ = 77.4% and π₁ = 22.6% are the class shares in the test set.

Because non-defaulters dominate, the target can be met even when defaulters are poorly covered. If every non-defaulter were covered, the target would require defaulter coverage of only (1 − alpha − π₀)/π₁: 11.6%, 55.8% and 77.9% for the three targets. At the 90% and 95% targets, the observed defaulter coverage sits just above this floor.

As the target rises, the remaining misses concentrate on defaulters, who account for 76.1%, 90.7% and 94.6% of uncovered customers. Even at the 95% target, 20.8% of defaulters receive {0}, a set that is confident and wrong.

The mechanism lies in the score distribution.
- Non-defaulters make up 78.6% of the calibration set, so their scores dominate q̂.
- Many defaulters receive a low p̂ (at the 90% target, 41.1% fall below 0.253), so their scores look like those of typical non-defaulters.
- A single threshold that only has to meet the average does so most cheaply by covering the majority class almost completely.

This is the gap between marginal and class-conditional coverage described in Section 4.4: a consequence of the guarantee, not a violation of it. In credit risk, missing a defaulter is usually the costlier error, so overall coverage alone overstates the protection the sets provide (Section 6).

## 5.4 Re-splitting Diagnostic

To gauge how much coverage varies between splits, we pooled the 12,000 calibration and test customers, with their fixed Section 3 probabilities. We then drew 1,000 random 6,000/6,000 calibration/test splits (seed 565) and recomputed q̂ and coverage each time.

This is a supplementary diagnostic, not 1,000 independent datasets. The splits reuse the same customers and the same fitted model, so they capture neither model-training variability nor population change. Nothing was tuned on them.

Table 5.3 shows the results.
- Mean coverage equals each target, and the spread matches Beta–Binomial theory.
- About half of the splits fall below target, as expected for a guarantee that holds on average.
- The official 78.9% is typical: 7.2% of splits are at or below it.
- Defaulter coverage stayed below target in all 1,000 splits at every level.

| Target | Mean coverage | Middle 95% of re-splits | Theory, middle 95% | Re-splits below target | Default coverage, middle 95% |
|---|---|---|---|---|---|
| 80% | 80.0% | 78.5–81.4% | 78.6–81.4% | 47% | 26.7–32.4% |
| 90% | 90.0% | 88.9–91.0% | 88.9–91.1% | 48% | 54.7–61.8% |
| 95% | 95.0% | 94.3–95.8% | 94.2–95.8% | 45% | 75.1–81.3% |

_Table 5.3. Coverage across 1,000 calibration/test re-splits. Sources: `cp_resplit_summary.csv`, `cp_variance_decomposition.csv`._
