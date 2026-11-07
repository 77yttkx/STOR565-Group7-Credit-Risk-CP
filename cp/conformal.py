"""Standard split conformal prediction (marginal CP) for binary credit default (Part 3).

Needs only numpy/pandas.
  Score:           s(x, y) = 1 - p_hat_y(x)
  Threshold:       k = ceil((n + 1)(1 - alpha)); q_hat = k-th smallest calibration score (+inf if k > n)
  Prediction set:  Gamma(x) = {y : s(x, y) <= q_hat}   (ties included)
With p = p_hat(default):  0 in Gamma <=> p <= q_hat ;  1 in Gamma <=> p >= 1 - q_hat.

q_hat is computed from CALIBRATION probabilities and CALIBRATION labels only.
Test labels are never passed to any fitting function.
"""
import numpy as np
import pandas as pd

ALPHAS = (0.20, 0.10, 0.05)   # fixed in advance: 80% / 90% / 95% targets


def conformal_quantile(scores, alpha):
    """Finite-sample quantile: k = ceil((n+1)(1-alpha)); k-th smallest score, +inf if k > n."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(s[k - 1])


def nonconformity(P, y):
    """P: (n, 2) array, column k = p_hat(y = k). Returns 1 - p_hat(true label)."""
    P = np.asarray(P, dtype=float)
    y = np.asarray(y).astype(int)
    return 1.0 - P[np.arange(len(y)), y]


def fit_marginal(P_cal, y_cal, alpha):
    """q_hat from the calibration set (probabilities and labels). Returns a float."""
    return conformal_quantile(nonconformity(P_cal, y_cal), alpha)


def predict_sets(P, q_hat):
    """Bool array (n, 2): column k is True iff label k is in the prediction set."""
    P = np.asarray(P, dtype=float)
    return np.column_stack([(1.0 - P[:, 0]) <= q_hat, (1.0 - P[:, 1]) <= q_hat])


def build_long_table(cal_csv, test_csv, alphas=ALPHAS):
    """Contract with Part 4: one row per (test customer, alpha).
    q_hat uses calibration rows only; y_true from the test file is only copied through for later evaluation."""
    cal, test = pd.read_csv(cal_csv), pd.read_csv(test_csv)
    cols = ["p_no_default", "p_default"]
    P_cal, y_cal = cal[cols].to_numpy(), cal["y_true"].to_numpy()
    P_test = test[cols].to_numpy()          # test labels are not used here
    out = []
    for alpha in alphas:
        q_hat = fit_marginal(P_cal, y_cal, alpha)
        S = predict_sets(P_test, q_hat)
        df = test[["ID", "y_true", "p_default"]].copy()
        df["alpha"], df["q_hat"] = alpha, q_hat
        df["in_set_0"], df["in_set_1"] = S[:, 0], S[:, 1]
        out.append(df)
    return pd.concat(out, ignore_index=True)
