# Response to the review of Parts 1–2

Gloria Yang · November 6, 2026

We reproduced every numerical claim in the review. They all check out: contrast ORs 7.70 and 3.87; t = 0.251503718 with TP/FP/FN 809/798/549; 56 repeated predictor profiles, of which 21 test rows match training or calibration rows (17 match training); arcsinh-scale bill correlation 0.71.

**The fitted model and the exported probabilities are unchanged.** `lr_probs_test.csv` is byte-identical to the reviewed version. All revisions concern interpretation, reporting, diagnostics and reproducibility, so Parts 3–4 can keep their inputs.

The Decision column uses four labels:

- **Revised**: changed as suggested.
- **Defended**: kept as is, with reasons.
- **Handed off**: belongs to the conformal-prediction design in Parts 3–5; passed on with concrete notes.
- **Part 1**: belongs to Ethan's notebook; forwarded.

## Most consequential findings (1–8)

| # | Point | Decision | What changed / why |
|---|---|---|---|
| 1 | Categorical odds ratios misleading | **Revised** | §3.7 now reports pairwise contrasts exp(w_a − w_b) against named references: paid duly (−1), graduate school, married, male. Example: September 2 months late vs paid duly, OR 3.87. The new table `lr_category_contrasts.csv` includes training n. Single-indicator ORs are no longer reported, and the coefficient figure says that indicator weights are only meaningful as within-variable differences. The encoding is unchanged, as the reviewer suggested. |
| 2 | "0.25" is really 0.251503718 | **Revised** | Every label, table and figure now reads t = 0.2515; the exact value is stored in the metadata. Counts (809/798/549) are unchanged, because they were always computed at 0.2515. |
| 3 | Minority-class CP coverage is only predicted | **Handed off** | Computing CP belongs to Parts 3–4. We did not import the reviewer's exploratory test-set numbers, to avoid test-informed design (see #15). §3.6 now gives the *structural* argument: by the binary geometry, a defaulter is covered only if p̂ ≥ 1 − q̂, and 32% of defaulters have p̂ ≤ 0.2. The handoff recommends marginal vs class-conditional CP as a planned comparison. |
| 4 | Calibration claim too strong | **Revised** | The text now says "reasonably good aggregate calibration on this test split". Added: bin sizes (600 each), 95% Wilson intervals, mean prediction vs observed rate (0.227 vs 0.226), and recalibration slope 1.00 / intercept −0.006. The second-highest bin (0.416 predicted, 0.460 observed) is reported as the one bin whose mean falls outside its interval. |
| 5 | "Calibration is what CP needs" contradicts later text | **Revised** | The opening paragraph is rewritten. Validity comes from exchangeability and the conformal construction; the model affects usefulness, not validity. |
| 6 | ROC-AUC ↔ CP justification incomplete | **Revised** | ROC-AUC is now presented as a general discrimination criterion. The text explicitly says that maximizing it does not imply minimal conformal sets, and that tuning for CP efficiency would require training-only splits. |
| 7 | OOF predictions not fully independent of selection | **Revised** (wording) / **Defended** (no nested CV) | The text now calls them "OOF predictions conditional on globally selected hyperparameters" and lists nested CV as a limitation. We did not run nested CV. The CV surface is flat (0.7723–0.7733 for C ≥ 0.01), so selection-induced optimism is small, and the test evaluation is untouched. |
| 8 | "No sign of overfitting" too strong | **Revised** | Now: "discrimination deteriorates little between training and this held-out split", with the listed caveats. |

## Scientific question and final-study design (9–17)

| # | Point | Decision | Notes |
|---|---|---|---|
| 9 | State a specific research question | **Handed off** (Jiayin) | Suggested wording: *Does marginal CP protect the minority default class, and what set-size cost does class-conditional protection impose?* §3.6 sets this up. |
| 10 | Operational meaning of {0,1} | **Handed off** (Jiayin) | For example, {0,1} triggers manual review. |
| 11 | Singleton ≠ reliable | **Handed off** (Xiyun) | Listed in the handoff: report accuracy among singletons and the singleton share. |
| 12 | Trivial CP benchmarks | **Handed off** (Xiyun) | Listed in the handoff: always {0,1}; a constant-probability model. |
| 13 | Simpler / nonlinear benchmarks | **Partly revised** | The grouped ablation (§3.7) shows what September status adds (−0.031 AUC when removed) and what the rest adds. A nonlinear comparison (random forest and gradient boosting, about +0.009 test AUC) was run earlier and deliberately dropped from this deliverable to keep scope on LR; it can be restored. |
| 14 | Predefine CP methods and levels | **Revised** (handoff) | The handoff now recommends marginal *and* class-conditional CP at 80/90/95%, fixed in advance, replacing the earlier "if coverage falls short" wording. |
| 15 | Separate exploratory from confirmatory | **Revised** | Added as a limitation. The test set has been viewed repeatedly; further test-informed changes must be labelled exploratory. |
| 16 | One split ≠ stability | **Revised** (limitation) / **Handed off** | The bootstrap CIs are stated to cover test-sample uncertainty only. Repeated splits are a Part 3–4 design decision. |
| 17 | Contribution statement | **Handed off** (Jiayin) | Candidate: the gap between minority-class and marginal coverage, and its cost. |

## Conformal theory and evaluation (18–25)

| # | Point | Decision | Notes |
|---|---|---|---|
| 18 | Finite-sample quantile | **Revised** (handoff) | The README and notebook handoff now specify k = ⌈(n+1)(1−α)⌉, q̂ = k-th smallest score, and q̂ = +∞ if k > n, with code. |
| 19 | Inclusion inequality and ties | **Revised** | Γ(x) = {y : s(x,y) ≤ q̂}, with "≤" (ties included) stated in §3.6 and in the handoff. |
| 20 | Guarantee ≠ empirical coverage | **Revised** (handoff) | Noted that 89.x% at a 90% target is consistent with the guarantee. |
| 21 | Scope of the guarantee | **Handed off** | Marginal ≠ per-customer or per-subgroup; class-conditional covers labels only. |
| 22 | Binary-set geometry | **Revised** | §3.6 and the notebook now derive 0 ∈ Γ ⇔ p ≤ q̂ and 1 ∈ Γ ⇔ p ≥ 1 − q̂, replacing the histogram-based guess. |
| 23 | Empty sets need not occur | **Revised** | §3.6 states that no set is empty when q̂ ≥ 0.5. |
| 24 | Full set distribution | **Handed off** | In the handoff list: ∅, {0}, {1}, {0,1}, and coverage by true class. |
| 25 | Compare efficiency at comparable protection | **Handed off** | Passed to Xiyun with #24. |

## Data preparation and EDA (26–35)

| # | Point | Decision | Notes |
|---|---|---|---|
| 26 | Pooling education codes 0/5/6 | **Part 1** | Forwarded to Ethan: show training-only counts and rates for the original codes, plus a pooled-vs-separate sensitivity check. |
| 27 | Duplicate check used the outcome | **Revised** | It now separates repeated IDs (0), repeated predictor profiles (56 extra), and predictor + outcome repeats (35). 21 test rows match predictors outside test (17 in training); removing them gives AUC 0.7788. |
| 28 | Unchanged AUC doesn't resolve duplicates | **Revised** | The text now limits the claim to ROC-AUC and says it does not establish independence or validate calibration or CP assumptions. |
| 29 | IDs reconstructed as row + 1 | **Partly revised** / **Part 1** | IDs are now taken from `split_membership.csv` (explicit keys), with assertions on row equality and subset labels. Writing `ID` into the subset CSVs is a Part 1 change and has been forwarded. |
| 30 | Uncertainty for rare categories (EDA) | **Part 1** | Forwarded to Ethan. On our side, the contrast table reports training n and warns that codes 4–8 (n = 6–48) are shrinkage-dominated. |
| 31 | Age curvature untested | **Revised** | Spline sensitivity check (training CV): 0.7728 vs 0.7733, no gain, so the linear term is kept. |
| 32 | Correlation on the modeling scale | **Revised** | Both values are reported (raw 0.95; arcsinh 0.71). The regularization rationale is restated around 87 inputs, rare indicators and moderate overlap. |
| 33 | September code-1 anomaly | **Revised** | Now worded as "unusually frequent; warrants caution; does not prove a coding error". |
| 34 | Unstratified split isn't a defect | **Revised** | Removed from the limitations. The notebook states that the split is compatible with exchangeability and that the one-point prevalence gap is sampling variation. |
| 35 | Population scope | **Revised** | Limitation added: Taiwan, 2005; a random holdout ≠ future or contemporary borrowers. |

## Modeling and decision interpretation (36–46)

| # | Point | Decision | Notes |
|---|---|---|---|
| 36 | F1 is not a cost model | **Revised** | Stated explicitly in §3.4. |
| 37 | Threshold trade-off in counts | **Revised** | +356 defaulters caught, +565 non-defaulters flagged. |
| 38 | Proximity to prevalence ≠ explanation | **Revised** | The claim is removed; the text now says the F1 optimum depends on the joint score/outcome distribution. |
| 39 | Low prevalence doesn't make 0.5 wrong | **Revised** | 0.5 is presented as the conventional cut-off with an observed low recall, not as wrong in general. |
| 40 | Class weighting statement too absolute | **Revised** | Now: weighting changes the objective (intercept and slopes), so raw outputs no longer estimate population probabilities. |
| 41 | arcsinh depends on units | **Revised** | Units (NT$) stated. An arcsinh(x/1000) check gives 0.7730 vs 0.7733, so the transform is kept. |
| 42 | Interaction limitation too broad | **Revised** | Now: the additive indicators already accumulate; what is missing is an *extra non-additive* effect of consecutive delays. |
| 43 | Coefficient size ≠ importance | **Revised** | The plot is retitled "largest fitted coefficients (magnitude ≠ importance)". The claim about September status is now supported by grouped ablation (−0.031 AUC). |
| 44 | Small demographic weights ≠ fairness | **Revised** | Stated explicitly; subgroup error rates are named as the relevant check. |
| 45 | Worked example illustrates computation only | **Revised** | It is now labelled "a worked computation", and one outcome is described as neither confirming nor refuting a probability. |
| 46 | Uncertainty around performance | **Revised** | Bootstrap 95% CIs added for AUC, AP, log loss and Brier, with the fixed-model caveat. Fold SD is labelled as not being a CI (#54). |

## Code, reproducibility and presentation (47–60)

| # | Point | Decision | Notes |
|---|---|---|---|
| 47 | README overstates portability | **Revised** / **Part 1** | The README now says Part 1 runs only in Colab, while Part 2 runs in Colab or locally (verified). Adding a local fallback to Ethan's notebook has been forwarded. |
| 48 | Cross-version model loading | **Revised** | Docs now require the exact sklearn version, give retraining as the route on any other version, and note that the probability CSVs need no sklearn. All library versions are recorded. |
| 49 | Explicit estimator options | **Revised**, one item **defended** | `solver`, `tol`, `max_iter`, `class_weight`, and `fit_intercept` are now explicit. `penalty` is left at its default (L2) because the argument is deprecated in recent scikit-learn; this is documented in code and metadata. |
| 50 | Expand metadata | **Revised** | Added: NumPy, pandas, SciPy and joblib versions; seeds; input and model feature order; input-file SHA-256 hashes; exact threshold. |
| 51 | Export OOF fold IDs | **Revised** | `cv_fold` column in `lr_probs_train_oof.csv`. |
| 52 | Stronger export assertions | **Revised** | Calibration *and* test round-trips, both probability columns, column order, ID uniqueness, label alignment, [0,1] bounds, rows summing to 1, and calibration/test ID disjointness. |
| 53 | Numbers from saved results | **Revised** | `results_summary.json` holds every number the report quotes, and the report was cross-checked against it. |
| 54 | Label CV error bars | **Revised** | Legend and title now read "±1 SD across 5 folds, not confidence intervals". |
| 55 | Normalized confusion matrices | **Revised** | A row-normalized panel has been added under the counts. |
| 56 | Class-normalized histogram | **Revised** | A density-within-class panel has been added. |
| 57 | Readable coefficient labels | **Revised** | Labels now read like "Sep status: 2 mo. late" or "Credit limit (+1 SD)". |
| 58 | Move derivations to an appendix | **Defended** | The principle-level explanations were an explicit request for this section. The report also gains the uncertainty, sensitivity and CP-geometry content the reviewer asked for. Jiayin can move §3.1–3.2 derivations to an appendix during integration if page limits require. |
| 59 | Smaller technical statements | **Revised** | Penalized ML; strict convexity from L2 → unique minimizer; "average precision" used consistently; standardization wording fixed; figures numbered with captions. |
| 60 | Read as one study | **Handed off** (Jiayin) | Teammate names and handoff instructions stay in the notebook and README only. `Baseline_Section.md` contains none. |
