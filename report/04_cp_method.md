# 4. Conformal Prediction: Methodology
_Owner: Yuqi. Scope: standard split conformal prediction (marginal CP) only._

## 4.1 Setting
The logistic regression of Section 3 is trained on the 18,000 training customers. The 6,000 calibration customers are used only to compute a threshold; the 6,000 test customers are used only for evaluation. Conformal prediction wraps the model's probabilities p_hat(y | x) and returns a *set* of labels Gamma(x) subset of {0, 1} instead of a single label.

## 4.2 Guarantee
If calibration and test customers are exchangeable, then for any model and any alpha,

P(Y_new in Gamma(X_new)) >= 1 - alpha.

The probability is over the random calibration set and the new customer, so it is a marginal (average) statement. It does not promise coverage for every customer, subgroup or class. Observed coverage on one test set can differ slightly from 1 - alpha. The model affects how *informative* the sets are, not whether the guarantee holds.

## 4.3 Algorithm
1. Score each calibration customer: s_i = 1 - p_hat(y_i | x_i) (small = the model agrees with the true label).
2. Let n = 6,000 and k = ceil((n+1)(1-alpha)). Set q_hat = k-th smallest s_i (q_hat = +infinity if k > n).
3. For a new customer: Gamma(x) = {y : 1 - p_hat(y | x) <= q_hat} (ties included).

For alpha = 0.20, 0.10, 0.05 this gives k = 4,801; 5,401; 5,701. These levels were fixed in advance.

## 4.4 Binary geometry
Let p = p_hat(default). Then 0 in Gamma iff p <= q_hat, and 1 in Gamma iff p >= 1 - q_hat. If q_hat >= 0.5 no set is empty: customers with 1 - q_hat <= p <= q_hat get {0, 1} (ambiguous), the rest get a singleton. If q_hat < 0.5 (possible for large alpha), customers with q_hat < p < 1 - q_hat get the empty set.

## 4.5 What is not allowed
q_hat uses calibration probabilities and calibration labels only. Test labels are never used to compute q_hat, to choose alpha, or to choose the method (checked by a unit test). The logistic regression and the split are not changed.

## 4.6 Scope note
Standard split CP was our original planned method. Class-conditional CP was an exploratory implementation that we decided not to include in the final project; the report explains and demonstrates one new method and does not compare CP variants.

## 4.7 Implementation
`cp/conformal.py` (functions), `cp/run_cp.py` (writes `cp_outputs/cp_sets_test.csv`, 18,000 rows), `cp/test_conformal.py` (13 tests).
