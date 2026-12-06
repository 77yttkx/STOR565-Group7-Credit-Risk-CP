# Uncertainty Quantification for Credit Card Default Prediction Using Split Conformal Prediction

STOR 565 Final Project, Group 7.

We fit an L2-regularized logistic regression to predict credit card default. We then wrap its predicted probabilities with **standard split conformal prediction** (marginal CP), which returns prediction sets with a finite-sample coverage guarantee. The sets are evaluated at 80%, 90% and 95% coverage targets.

## Data

- **Source:** UCI Machine Learning Repository, *Default of Credit Card Clients*: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (Yeh & Lien, 2009). The data cover 30,000 cardholders of a Taiwanese bank, April–September 2005.
- **What is in this repo:** the cleaned data and the fixed 60/20/20 train / calibration / test split, in `cleaning_eda_outputs/`. Every later step starts from these files.
- **What is not in this repo:** the raw file `default of credit card clients.xls`. It is needed only to rerun Part 1 from scratch (see below). Download it from the UCI link above and place it in the repo root.

## Setup

We used Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

### Fast path (about 30 seconds)

These steps start from the committed split and logistic-regression probabilities. They regenerate every conformal prediction number, table and figure in Sections 4–5 of the report.

```bash
python cp/run_cp.py                          # Part 3: prediction sets -> cp_outputs/cp_sets_test.csv
pytest cp/                                   # Part 3: 13 unit tests
python experiments/run_experiments.py        # Part 4: tables and figures for Section 5
python experiments/verify_report_numbers.py  # checks every number quoted in Section 5 against the result files
```

### Full path from the raw data (about 3 minutes)

1. **Part 1, cleaning and split** (`Credit_Card_Cleaning_EDA_Colab.ipynb`). This notebook was written for Google Colab and reads the raw `.xls` from Google Drive. The cell to edit is the one under "1. Set up and read the data" that starts with `from google.colab import drive`.
   - **In Colab:** set `file_path` in that cell to the file's location in your Drive.
   - **Locally:** in that cell, delete the two `drive` lines and set `file_path = 'default of credit card clients.xls'`.
   
   It writes `cleaning_eda_outputs/`.
2. **Part 2, logistic regression baseline** (`Credit_Card_LR_Baseline_Colab.ipynb`). This notebook runs in Colab or locally from the repo root without changes. It writes `baseline_lr_outputs/`.
3. **Parts 3–4:** run the fast-path commands above.

To run a notebook from the command line:

```bash
jupyter nbconvert --to notebook --execute --output executed.ipynb <notebook>.ipynb
```

### Reproducibility check

On 5 December 2026 we reran the full path from the raw UCI file in a clean environment:

- Python 3.13.17, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, on Windows 11.
- Every output was compared with the committed version.

Results:

| Output | Result of the rerun |
|---|---|
| Part 1 split and cleaned data (`cleaning_eda_outputs/`) | Identical. File hashes also match `lr_baseline_metadata.json` once line endings are normalized. |
| Part 2 probabilities and test metrics | Identical up to floating-point noise (max abs. difference 2e-12). The selected model is the same (C = 0.032). |
| Part 3 prediction sets (18,000 rows) | Identical. All 13 unit tests pass. |
| Part 4 result tables | Identical up to 1e-12. `verify_report_numbers.py` passes 36/36 checks. |

The only differences beyond floating-point noise are in the Part 2 cross-validation grid. For weakly regularized settings (C ≥ 1), CV ROC-AUC varies in the fourth decimal across library versions, which is solver-convergence noise. This changes no selected hyperparameter and no reported result downstream.

## Where each part of the report comes from

| Report section | Code | Outputs |
|---|---|---|
| 2 Data and experimental design | `Credit_Card_Cleaning_EDA_Colab.ipynb` | `cleaning_eda_outputs/` |
| 3 Logistic regression baseline | `Credit_Card_LR_Baseline_Colab.ipynb` | `baseline_lr_outputs/` (metrics in `results_summary.json`, figures `fig_*.png`) |
| 4 Split conformal prediction | `cp/conformal.py`, `cp/run_cp.py`, `cp/test_conformal.py` | `cp_outputs/cp_sets_test.csv` |
| 5 Experimental results | `experiments/run_experiments.py`, `experiments/verify_report_numbers.py` | `experiments/results/*.csv`; Figures 5.1–5.2 are `report/figures/fig_4_set_composition.png` and `fig_4_coverage_by_class.png` |

See `experiments/README.md` for the contents of each Part 4 result file.

## Method in brief

- **Score:** s(x, y) = 1 − p̂(y | x).
- **Threshold:** with n = 6,000 calibration customers and k = ⌈(n + 1)(1 − α)⌉, q̂ is the k-th smallest calibration score.
- **Prediction set:** {y : s(x, y) ≤ q̂}.
- **Fixed in advance:** α ∈ {0.20, 0.10, 0.05}, the model, its hyperparameters and the split.
- **How labels are used:** q̂ uses calibration labels only. Test labels are used only to evaluate coverage and set size.

## Repository layout

```
cleaning_eda_outputs/   Part 1: cleaned data, train/calibration/test CSVs, split_membership.csv
baseline_lr_outputs/    Part 2: LR probabilities, metrics, model (.joblib), figures
cp/                     Part 3: conformal prediction code and unit tests
cp_outputs/             Part 3: prediction sets for the test set
experiments/            Part 4: evaluation script, report-number check, results/
report/                 Section 5 text (Markdown and LaTeX) and its figures
docs/                   Part 1-2 notes: baseline write-up, review response, handoff README
```

## Team

| Part | Member |
|---|---|
| 1 Data and EDA | Ethan |
| 2 Logistic regression baseline | Gloria |
| 3 Conformal prediction implementation | Yuqi |
| 4 Experiments and results | Xiyun |
| 5 Research, report and slides | Jiayin |
