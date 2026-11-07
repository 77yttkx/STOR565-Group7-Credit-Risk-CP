# STOR 565 Final Project (Group 7): Credit Default Prediction + Conformal Prediction

Baseline: **L2-regularized logistic regression**. Out-of-class method: **standard split conformal prediction (marginal CP)**.
The project explains and demonstrates this one method; it does not compare CP variants.
Data: UCI "Default of Credit Card Clients" (Taiwan, 2005), 30,000 customers, fixed 60/20/20 train / calibration / test split.

## Who owns what
| Part | Owner | Folder / files | Output others use |
|---|---|---|---|
| 1 Data + EDA | Ethan | `cleaning_eda_outputs/`, Part 1 notebook, `report/02_data.md` | `credit_card_{train,calibration,test}.csv`, `split_membership.csv` |
| 2 LR baseline | Gloria | `baseline_lr_outputs/`, Part 2 notebook, `Baseline_Section.md` | `lr_probs_calibration.csv`, `lr_probs_test.csv` |
| 3 CP implementation | Yuqi | `cp/`, `cp_outputs/`, `report/04_cp_method.md` | `cp_outputs/cp_sets_test.csv` |
| 4 CP experiments | Xiyun | `experiments/`, `report/05_results.md` | figures, result tables |
| 5 Research, report, slides | Jiayin | `report/`, `slides/` | final report, PPT |

## Data flow
```
raw .xls -> Part 1 (split) -> Part 2 (LR probabilities) -> Part 3 (prediction sets) -> Part 4 (coverage, set size) -> report
```
**Rule:** each part reads only the previous part's output files. Nobody refits the model or changes the split.

## Interface: Part 3 -> Part 4
`cp_outputs/cp_sets_test.csv`: marginal CP only, one row per (test customer, alpha), 6,000 x 3 = **18,000 rows**.

| column | meaning |
|---|---|
| `ID`, `y_true`, `p_default` | from `lr_probs_test.csv` (`y_true` is copied through for evaluation only) |
| `alpha` | 0.20, 0.10, 0.05 (targets 80/90/95%), fixed in advance |
| `q_hat` | the single threshold for this alpha, computed from calibration probabilities and calibration labels only |
| `in_set_0`, `in_set_1` | True if that label is in the prediction set. Both False = empty set, both True = {0,1} |

Coverage of a row: `in_set_1` if `y_true == 1` else `in_set_0`. Set size: `in_set_0 + in_set_1`.
Regenerate with `python cp/run_cp.py` (numpy/pandas only).

## Method (fixed)
- Score `s(x, y) = 1 - p_hat(y | x)`; `k = ceil((n+1)(1-alpha))`; `q_hat` = k-th smallest calibration score (`+inf` if k > n).
- Prediction set `{y : s(x, y) <= q_hat}`, ties included. With p = p_hat(default): 0 is in the set iff p <= q_hat, 1 is in the set iff p >= 1 - q_hat.
- Model, hyperparameters, 60/20/20 split and alpha levels are fixed. Nothing is chosen using test-set coverage.

## Project history (scope decision)
Standard split (marginal) CP was our original planned method. Class-conditional CP was an exploratory implementation that we decided **not** to include in the final project, to keep the focus on explaining and demonstrating one new method. It is not part of the official code, outputs, experiments or tests (it remains only in the git history). Part 2's notes (`docs/README_part1-2.md`, `REVIEW_RESPONSE.md`, `Baseline_Section.md`) were written before this decision and still mention a marginal vs class-conditional comparison; that is out of scope now.

## Reproducing
- Part 1 notebook runs **only in Colab** (it mounts Google Drive). Its outputs are already in the repo.
- Part 2 notebook runs in Colab or locally from the repo root (about 1 minute).
- Part 3: `pip install -r requirements.txt`, `python cp/run_cp.py`, `pytest cp/` (13 tests, including calibration-labels-only checks).
- `docs/README_part1-2.md` is Part 1-2's handoff note (contents list, key results, CP quick start).

## Working rules
See `CONTRIBUTING.md`.
