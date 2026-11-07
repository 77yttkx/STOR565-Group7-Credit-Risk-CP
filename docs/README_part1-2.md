# STOR 565 Final Project — Credit Default Prediction + Conformal Prediction

This folder holds Part 1 (Ethan: data and EDA) and Part 2 (Gloria: logistic-regression baseline). Its layout mirrors the shared Drive `Final Project` folder. `REVIEW_RESPONSE.md` gives a point-by-point response to the external review of Parts 1–2.

## Running the notebooks

- **`Credit_Card_LR_Baseline_Colab.ipynb` (Part 2)** runs in Colab, from the shared Drive folder, and locally, from this folder. Running it takes about one minute and regenerates `baseline_lr_outputs/`.
- **`Credit_Card_Cleaning_EDA_Colab.ipynb` (Part 1)** as written runs **only in Colab**: it mounts Google Drive unconditionally. Its outputs are already in `cleaning_eda_outputs/`, so Part 2 does not need it to be rerun.

## Contents

| Path | What it is |
|---|---|
| `default of credit card clients.xls` | Original UCI data (Taiwan, April–September 2005) |
| `Credit_Card_Cleaning_EDA_Colab.ipynb` | Part 1: cleaning, EDA, and the fixed 60/20/20 train/calibration/test split |
| `cleaning_eda_outputs/` | Part 1 outputs: the subset CSVs and `split_membership.csv` (ID → subset) |
| `Credit_Card_LR_Baseline_Colab.ipynb` | Part 2: baseline code. Each step opens with a short "ML principle" explanation. |
| `Baseline_Section.md` | Report section 3.1–3.8, with numbered figures. Every number in it comes from `baseline_lr_outputs/results_summary.json`. |
| `REVIEW_RESPONSE.md` | Which review points were revised, which are defended, and which are passed to Parts 3–4 |
| `baseline_lr_outputs/lr_probs_calibration.csv`, `lr_probs_test.csv` | **For CP:** `row, ID, y_true, p_no_default, p_default`, 6,000 rows each. The model never saw these rows. No scikit-learn is needed to use them. |
| `baseline_lr_outputs/lr_probs_train_oof.csv` | OOF training probabilities plus `cv_fold`. For diagnostics only; never use them for CP calibration. |
| `baseline_lr_outputs/lr_baseline_model.joblib` | Fitted sklearn Pipeline. It loads only under the **exact** scikit-learn version recorded in `lr_baseline_metadata.json`, because sklearn does not support cross-version loading. On any other version, rerun the Part 2 notebook (about one minute) to refit the identical model. |
| `baseline_lr_outputs/results_summary.json` | Every number the report quotes |
| `baseline_lr_outputs/lr_baseline_metadata.json` | Hyperparameters, the exact threshold, seeds, input and model feature order, library versions, input-file SHA-256 hashes |
| `baseline_lr_outputs/*.csv` | Test metrics, bootstrap CIs, reliability bins, category contrasts, ablation, sensitivity, CV grid, coefficients |
| `baseline_lr_outputs/fig_*.png` | Figures 3.1–3.6 of the report |

## Key results (test set, n = 6,000)

- Model: one-hot categories; arcsinh(NT$) plus standardization for the amounts; L2 logistic regression with C = 0.032, chosen by 5-fold CV ROC-AUC on training data only.
- ROC-AUC 0.778 (95% CI 0.765–0.793); average precision 0.542 (0.514–0.574); log loss 0.439; Brier 0.138.
- At t = 0.5: accuracy 0.810, precision 0.660, recall 0.334. At the OOF-tuned t = 0.2515: accuracy 0.775, precision 0.503, recall 0.596. The majority-class baseline has accuracy 0.774.
- Calibration (aggregate): mean prediction 0.227 against an observed rate of 0.226; recalibration slope 1.00.
- 32% of actual defaulters have p̂ ≤ 0.2, which is why the CP stage should compare marginal and class-conditional coverage.

## CP quick start (finite-sample quantile)

```python
cal = pd.read_csv("baseline_lr_outputs/lr_probs_calibration.csv")
P_cal = cal[["p_no_default", "p_default"]].to_numpy()          # column k = p̂(y = k)
s = np.sort(1 - P_cal[np.arange(len(cal)), cal["y_true"]])       # nonconformity scores
alpha = 0.10; k = int(np.ceil((len(s) + 1) * (1 - alpha)))
q_hat = s[k - 1] if k <= len(s) else np.inf                      # k-th smallest score
# prediction set: {y : 1 - p̂_y(x) <= q_hat}
```
