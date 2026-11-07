# STOR 565 — Logistic Regression Baseline Section

Gloria Yang · November 6, 2026 · revised after review

This section builds and evaluates our baseline, an L2-penalized logistic regression, in five steps:

1. Specify the model.
2. Fit it by penalized maximum likelihood.
3. Tune the penalty by cross-validation.
4. Turn probabilities into labels.
5. Evaluate on held-out data.

On the 6,000-customer test set, the model reaches ROC-AUC 0.778 (95% CI 0.765–0.793). Its predicted probabilities are reasonably well calibrated in aggregate. Those probabilities become the scores for conformal prediction (Section 4). CP's coverage guarantee rests on exchangeability and a valid conformal construction, not on the base model. The quality of the model's probabilities affects how *useful* the prediction sets are, not whether they are *valid*.

All numbers below are written by the notebook to `baseline_lr_outputs/results_summary.json`.

## 3.1 Model and preprocessing

**The model.** Logistic regression models the probability that customer *i* defaults as a sigmoid of a linear score:

$$z_i = w_0 + w^\top x_i, \qquad p_i = P(y_i = 1 \mid x_i) = \frac{1}{1+e^{-z_i}}$$

The sigmoid maps any real score into (0, 1), and z = 0 gives p = 0.5. Inverting it shows what the weights mean:

$$\log\frac{p_i}{1-p_i} = w_0 + w^\top x_i$$

Each weight w_j is the change in the log-odds of default when x_j rises by one unit, holding the other inputs fixed.

**Why the inputs must be preprocessed.** The score adds up input × weight, so "one unit more" must mean something for every input. That holds for amounts and age, but not for category codes. EDUCATION is coded 1 = graduate school, 2 = university, 3 = high school, 4 = other, 0 = unknown. As a single number, it would force equal steps between unordered categories. Each categorical variable is therefore replaced by one 0/1 indicator per code (one-hot encoding). The repayment-status codes need the same treatment, because −1 means paid duly, 1–9 mean months late, and −2 and 0 are undocumented.

| Predictors | Treatment | Reason |
| --- | --- | --- |
| SEX, EDUCATION, MARRIAGE | One-hot encoding | Codes are unordered labels |
| PAY\_0, PAY\_2–PAY\_6 | One-hot encoding | Codes have no common numeric spacing |
| LIMIT\_BAL, BILL\_AMT1–6, PAY\_AMT1–6 (NT dollars) | arcsinh(x) on NT$, then standardize | Right skew; bills can be negative |
| AGE | Standardize | Mild skew |

- **arcsinh.** Monetary amounts are strongly right-skewed. In September the mean training bill is NT$51,286, but the median is NT$22,476. Applied to amounts in NT dollars, arcsinh(x) is close to sign(x)·log(2|x|) for any amount above a few dollars, equals 0 at 0, and is defined for negative bills. Because its shape depends on the unit, Section 3.7 checks arcsinh(x/1000) as an alternative.
- **Standardization.** Each numeric column is rescaled to mean 0 and unit variance on the fitting data. Numeric weights are then per one SD. This does *not* make numeric weights and 0/1-indicator weights comparable measures of importance.

After preprocessing, each customer is a vector of 87 inputs: 73 indicators and 14 numeric columns. All steps sit inside one scikit-learn Pipeline, so category lists, means and SDs are learned from training rows only. Codes that appear only outside training (PAY\_2 = 8 and PAY\_5 = 8) get all-zero indicators.

These choices matter. In training-only 5-fold cross-validation with default settings, ROC-AUC is 0.719 when category codes are fed in as numbers. It rises to 0.767 with one-hot encoding, and to 0.773 when the amounts are also arcsinh-transformed.

## 3.2 Fitting: penalized maximum likelihood

**Likelihood.** The model assigns customer *i*'s observed label the probability

$$P(y_i \mid x_i, w) = p_i^{\,y_i}\,(1-p_i)^{\,1-y_i}$$

Treating customers as independent given their inputs, the training-set likelihood is the product of these terms. A good w makes what actually happened likely.

**Loss.** The negative log of that product is the binary cross-entropy (log loss):

$$\ell(w) = -\sum_{i=1}^{n}\big[\,y_i \log p_i + (1-y_i)\log(1-p_i)\,\big]$$

Confident mistakes are punished hardest. A defaulter given p = 0.01 adds −log 0.01 ≈ 4.6 to the loss; a defaulter given p = 0.5 adds 0.69.

**L2 penalty.** The model has 87 inputs, many of them rare indicators, and the amount columns overlap. Raw adjacent-month bills correlate at r = 0.95; on the arcsinh scale the model uses, r = 0.71. An unpenalized fit would let some weights grow large and unstable. scikit-learn therefore solves

$$\hat w = \arg\min_{w}\; C\,\ell(w) + \tfrac12 \lVert w \rVert_2^2$$

The intercept is not penalized. A small C shrinks weights toward 0 (more bias, less variance); a large C does the opposite.

**Optimization.** There is no closed-form solution. The log loss is convex, and the L2 term makes the objective strictly convex in w, so a unique minimizer exists. It is found with L-BFGS, which follows the gradient

$$\nabla_w = C\,X^\top (p - y) + w$$

The first term is each customer's prediction error weighted by their inputs; the second comes from the penalty. Like gradient descent, L-BFGS steps downhill along the gradient. Unlike plain gradient descent, it approximates curvature from recent gradients, so it needs far fewer steps. The final model converged in 59 iterations.

## 3.3 Choosing the penalty by cross-validation

C, and whether to apply arcsinh, are hyperparameters: they are fixed before fitting rather than learned from the loss. Training fit always prefers the weakest penalty, and choosing on the test set would leak information. We therefore used 5-fold stratified cross-validation within the 18,000 training rows:

1. Split the training rows into 5 folds of 3,600, each keeping the training default rate.
2. For each setting, fit on 4 folds (14,400 rows) and compute ROC-AUC on the held-out fold.
3. Rotate until every fold has been held out once, then average the 5 scores.
4. Refit the best setting on all 18,000 rows.

We searched 11 log-spaced values of C from 0.001 to 100, each with and without arcsinh: 22 settings and 110 fits. ROC-AUC served as the selection criterion because it is a standard, threshold-free measure of discrimination. Log loss was tracked alongside. We do not claim that maximizing ROC-AUC minimizes conformal set size: CP sets depend on the probability values themselves, not only on the ranking.

The selected model uses arcsinh-transformed amounts and C = 0.032 (CV ROC-AUC 0.7733, fold SD 0.0057). For C between 0.01 and 100, CV ROC-AUC stays within 0.7723–0.7733, far less than the fold SD, so the exact C barely matters. Its log loss (0.4346) is also within 0.0005 of the grid's best. The arcsinh variant is 0.003–0.006 better at every C (Figure 3.1).

![Figure 3.1](baseline_lr_outputs/fig_cv_tuning.png)

*Figure 3.1. Cross-validated ROC-AUC against C, with and without arcsinh. Error bars show ±1 SD of the five fold scores, not confidence intervals. The selected C is marked.*

## 3.4 From probabilities to labels

The model produces probabilities. A label requires a threshold t (predict default if p̂ ≥ t), chosen separately from fitting. Each t sorts customers into true positives (defaulters flagged), false positives (non-defaulters flagged), true negatives, and false negatives (defaulters missed):

$$\text{Precision} = \frac{TP}{TP+FP}, \qquad \text{Recall} = \frac{TP}{TP+FN}, \qquad F_1 = \frac{2\cdot \text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$$

A lender would set t from the relative costs of missing a defaulter and wrongly flagging a good customer. We have no such costs. As an academic benchmark, we therefore report the conventional t = 0.5 and the threshold that maximizes F1. F1 is a choice of objective, not a cost model: it ignores true negatives.

We did not reweight classes during fitting. Class weighting changes the fitting objective, both intercept and slopes. Its raw outputs then no longer estimate population default probabilities, which we want to keep for interpretation.

The F1 threshold is chosen on out-of-fold (OOF) training predictions: each training row is scored by the cross-validation model that excluded it. These predictions are conditional on the hyperparameters, which were selected using all training labels. They are therefore not fully independent predictions; nested cross-validation would be cleaner. The test set was not used. The F1-maximizing OOF threshold is **t = 0.2515** (OOF precision 0.510, recall 0.576; Figure 3.2). It affects only the label-based metrics. CP uses the probabilities.

![Figure 3.2](baseline_lr_outputs/fig_threshold_choice.png)

*Figure 3.2. Precision, recall and F1 on OOF training predictions as functions of t.*

## 3.5 Test-set evaluation

The final model scored the 6,000 test customers, who were not used for fitting, tuning or choosing t.

| Model (test, n = 6,000) | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Log loss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Majority-class baseline | 0.774 | — | 0.000 | 0.000 | 0.500 | 0.226 | 0.535 | 0.175 |
| Logistic regression, t = 0.5 | 0.810 | 0.660 | 0.334 | 0.443 | 0.778 | 0.542 | 0.439 | 0.138 |
| Logistic regression, t = 0.2515 (OOF-tuned) | 0.775 | 0.503 | 0.596 | 0.546 | 0.778 | 0.542 | 0.439 | 0.138 |

The majority-class baseline predicts "no default" for everyone. For log loss and Brier, it predicts a constant probability equal to the training default rate (22.2%).

**What the metrics measure.**

- **Accuracy:** the share of correct labels. 77.4% of test customers did not default, so accuracy is a weak yardstick here.
- **ROC-AUC:** the probability that a random defaulter gets a higher p̂ than a random non-defaulter (0.5 = random ranking).
- **Average precision (AP):** the step-wise area under the precision–recall curve; a random ranking scores the default rate.
- **Log loss:** the cross-entropy of Section 3.2, on unseen customers.
- **Brier score:** the mean of (p̂ − y)².

**Uncertainty.** Resampling the test customers 2,000 times, with the model held fixed, gives these 95% intervals:

| Metric | Estimate | 95% interval |
| --- | --- | --- |
| ROC-AUC | 0.778 | 0.765–0.793 |
| Average precision | 0.542 | 0.514–0.574 |
| Log loss | 0.439 | 0.425–0.454 |
| Brier | 0.138 | 0.133–0.144 |

These intervals capture test-sample uncertainty only. They do not capture variation from refitting on a different training sample.

**Results.** At t = 0.5, the model flags 686 customers (11%). It catches 453 of the 1,358 defaulters and flags 233 non-defaulters. Moving to t = 0.2515 catches **356 more defaulters** but flags **565 more non-defaulters**: recall rises from 0.33 to 0.60 and precision falls from 0.66 to 0.50 (Figure 3.3). The threshold-free metrics show real skill. AP is 2.4 times the no-skill level, and log loss and Brier both beat the constant forecast.

![Figure 3.3](baseline_lr_outputs/fig_confusion_matrices.png)

*Figure 3.3. Test confusion matrices at t = 0.5 and t = 0.2515. Top row: counts. Bottom row: share of each actual class. At t = 0.5, two thirds of defaulters are missed.*

**Train–test comparison.** ROC-AUC is 0.777 in-sample, 0.773 OOF and 0.778 on test, so discrimination deteriorates little between training and this held-out split. This does not establish coefficient stability, subgroup performance, or robustness to other splits.

**Repeated records.** No ID repeats. Twenty-one test rows share all 23 predictors with a training or calibration row (17 with a training row); 14 of these also share the outcome. Most are accounts with no activity in any month. Removing the 21 rows leaves test ROC-AUC unchanged (0.779). Identical predictors do not prove that two rows are the same person, so no rows were deleted.

## 3.6 Calibration and its role for conformal prediction

A model is calibrated if, among customers given p̂ ≈ 0.3, about 30% default. On the test set:

- the mean prediction (0.227) matches the observed default rate (0.226);
- a logistic recalibration of outcomes on logit(p̂) has slope 1.00 and intercept −0.006;
- in 9 of 10 equal-size bins (600 customers each), the bin's mean prediction lies inside the 95% Wilson interval of its observed rate.

The exception is the second-highest bin: predicted 0.416, observed 0.460 (interval 0.42–0.50). The model therefore somewhat under-predicts risk in that range (Figure 3.4). Overall, the reliability diagram suggests reasonably good *aggregate* calibration on this test split. It does not show that individual probabilities, subgroups, or the extreme tails are accurate.

![Figure 3.4](baseline_lr_outputs/fig_roc_pr_reliability.png)

*Figure 3.4. Test ROC curve, precision–recall curve, and reliability diagram (10 equal-count bins with 95% Wilson intervals).*

**How the probabilities enter CP.** Section 4 uses the score s(x, y) = 1 − p̂_y(x) and a calibration-set cut-off q̂, giving the prediction set Γ(x) = {y : s(x, y) ≤ q̂}. For a binary outcome, with p = p̂(default):

$$0 \in \Gamma(x) \iff p \le \hat q, \qquad 1 \in \Gamma(x) \iff p \ge 1 - \hat q$$

When q̂ ≥ 0.5, no set is empty. Customers with 1 − q̂ ≤ p ≤ q̂ get {0, 1}; everyone else gets a singleton.

The distribution of p̂ then matters directly. About 65% of test customers have p̂ ≤ 0.2, but so do **32% of actual defaulters** (Figure 3.5). A defaulter with p̂ = 0.2 is covered only if q̂ ≥ 0.8. Marginal CP can therefore reach its overall coverage target while covering defaulters much less often. This motivates a planned comparison of marginal and class-conditional CP in Section 4.

![Figure 3.5](baseline_lr_outputs/fig_probability_hist.png)

*Figure 3.5. Test predictions by actual class. Left: counts. Right: density within each class.*

## 3.7 Interpreting the fitted model

**Contrasts, not single indicator weights.** All indicator columns are kept and shrunk jointly, so a single indicator's e^w is not an odds ratio against any named category. The meaningful quantity is the contrast between two codes a and b of the same variable, OR(a vs b) = exp(w_a − w_b), holding all other inputs fixed. Below, each contrast uses a named reference:

| Contrast (all other inputs fixed) | OR | Training n |
| --- | --- | --- |
| September: 2 months late vs paid duly (−1) | 3.87 | 1,576 |
| September: 3 months late vs paid duly | 2.17 | 213 |
| September: 1 month late vs paid duly | 1.03 | 2,186 |
| September: code 0 (undocumented) vs paid duly | 0.50 | 8,845 |
| September: code −2 (undocumented) vs paid duly | 0.80 | 1,638 |
| Education: university vs graduate school | 1.01 | 8,380 |
| Education: high school vs graduate school | 0.95 | 2,917 |
| Marital status: single vs married | 0.86 | 9,557 |
| Sex: female vs male | 0.90 | 10,873 |
| Credit limit, +1 SD | 0.82 | — |
| September payment, +1 SD | 0.85 | — |

These are conditional associations in a penalized model, not causal effects. Two cautions apply.

- **Being one month late in September** looks no riskier than paying duly once earlier months are in the model. Many of these customers were already coded two months late in August, so the August indicators carry their risk. The unusual frequency of code 1 in September also warrants caution, though it does not prove a coding error.
- **Codes 4–8 cover only 6–48 training customers each.** Shrinkage pulls their weights toward the variable's average, giving ORs of 1.2–1.7. That is not evidence that deeper delinquency is less risky.

Figure 3.6 shows the largest fitted weights. Weight size is not importance: indicator weights apply to groups of very different sizes, and correlated inputs share information.

![Figure 3.6](baseline_lr_outputs/fig_top_coefficients.png)

*Figure 3.6. The 15 largest fitted weights. Indicator weights are only meaningful as differences within a variable.*

**Which inputs matter: grouped ablation.** We removed one group of inputs at a time, refitted with the selected C, and measured the change in 5-fold CV ROC-AUC on training data only:

| Group removed | CV ROC-AUC | Drop |
| --- | --- | --- |
| None (selected model) | 0.773 | — |
| September status (PAY\_0) | 0.742 | 0.031 |
| All six status columns | 0.715 | 0.058 |
| Earlier five status columns | 0.769 | 0.004 |
| Payment amounts | 0.769 | 0.005 |
| Credit limit | 0.769 | 0.004 |
| Demographics (sex, education, marriage, age) | 0.772 | 0.002 |
| Bill amounts | 0.772 | 0.001 |

Among the groups tested, the most recent repayment status is by far the most informative. Groups overlap, so the drops do not add up. The small drop for demographics, and their small contrasts, do not establish fairness or irrelevance: other inputs can carry overlapping information, and subgroup error rates would be the relevant check.

**Specification checks (training CV).** Neither alternative improves the model meaningfully. A cubic spline in age, which tests the curvature hinted at in the EDA, gives CV ROC-AUC 0.7728. Using arcsinh(amount/1000) instead of arcsinh on NT$ gives 0.7730. The selected model gives 0.7733, so it is kept.

**A worked computation.** The fitted model is exactly *preprocess → linear score → sigmoid*. Take customer 2939: credit limit NT$150,000, two months late in both August and September, September bill NT$156,286, September payment NT$57. The intercept is −1.052 and the input × weight terms sum to 1.333, so z = 0.281 and p̂ = 1/(1 + e^(−0.281)) = 0.570. That matches the pipeline's output. (This customer did not default. One outcome can neither confirm nor refute a probability; the example only illustrates the computation.)

## 3.8 Limitations

- **Additive model.** Each month's status adds its own effect, so repeated delays already accumulate. What the model cannot estimate is an *extra, non-additive* effect of consecutive delays, which would need interaction terms or engineered features.
- **Repayment codes.** Codes −2 and 0 are undocumented, and the September code-1 rate is unusually high. The model treats each code as its own category without interpreting it.
- **Single split.** All results come from one fixed split. The intervals above cover test-sample uncertainty for a fixed model; repeated splits would show variation across splits.
- **Threshold tuning.** The OOF predictions used to choose t depend on hyperparameters selected with all training labels. Nested cross-validation would remove this dependence.
- **Population.** The data are Taiwanese credit-card customers in 2005. A random holdout measures generalization within that sample, not to other years or to present-day borrowers.
- **Test reuse.** The test set has been inspected repeatedly, including during review. Any further change informed by test results should be reported as exploratory.
