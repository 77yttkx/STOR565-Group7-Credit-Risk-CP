# STOR 565 Final Project (Group 7): Credit Default Prediction + Conformal Prediction

Baseline: **L2-regularized logistic regression**. Out-of-class method: **split conformal prediction (CP)**.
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
`cp_outputs/cp_sets_test.csv`, one row per (customer, alpha, method), 36,000 rows:

| column | meaning |
|---|---|
| `ID`, `y_true`, `p_default` | from `lr_probs_test.csv` |
| `alpha` | 0.20, 0.10, 0.05 (targets 80/90/95%), fixed in advance |
| `method` | `marginal` or `class_conditional` |
| `q_hat_0`, `q_hat_1` | thresholds used for label 0 / label 1 (equal under `marginal`) |
| `in_set_0`, `in_set_1` | True if that label is in the prediction set. Both False = empty set, both True = {0,1} |

Coverage of a row: `in_set_1` if `y_true == 1` else `in_set_0`. Set size: `in_set_0 + in_set_1`.
Regenerate with `python cp/run_cp.py` (numpy/pandas only).

## Reproducing
- Part 1 notebook runs **only in Colab** (it mounts Google Drive). Its outputs are already in the repo.
- Part 2 notebook runs in Colab or locally from the repo root (about 1 minute).
- Part 3: `pip install -r requirements.txt`, `python cp/run_cp.py`, `pytest cp/`.
- The earlier `README.md` is Part 1-2's handoff note (contents list, key results, CP quick start).

## Working rules
See `CONTRIBUTING.md`.
