"""Split conformal prediction for the binary credit-default task (Part 3).

Needs only numpy/pandas. Score: s(x, y) = 1 - p_hat_y(x).
Prediction set: Gamma(x) = {y : s(x, y) <= q_hat}   (ties included).
Binary geometry: 0 in Gamma <=> p_default <= ... see predict_sets (p = P(default)).
"""
import numpy as np
import pandas as pd

LABELS = (0, 1)


def conformal_quantile(scores, alpha):
    """Finite-sample quantile: k = ceil((n+1)(1-alpha)); q_hat = k-th smallest score, +inf if k > n."""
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
    """One q_hat from all calibration points. Returns {0: q, 1: q}."""
    q = conformal_quantile(nonconformity(P_cal, y_cal), alpha)
    return {0: q, 1: q}


def fit_class_conditional(P_cal, y_cal, alpha):
    """(Mondrian) one q_hat per true class, using calibration points of that class only."""
    y_cal = np.asarray(y_cal).astype(int)
    s = nonconformity(P_cal, y_cal)
    return {k: conformal_quantile(s[y_cal == k], alpha) for k in LABELS}


def predict_sets(P, q_hat):
    """Returns bool array (n, 2): column k is True iff label k is in the set.
    q_hat is a dict {0: q0, 1: q1} (marginal: both equal)."""
    P = np.asarray(P, dtype=float)
    in0 = (1.0 - P[:, 0]) <= q_hat[0]
    in1 = (1.0 - P[:, 1]) <= q_hat[1]
    return np.column_stack([in0, in1])


def build_long_table(cal_csv, test_csv, alphas=(0.20, 0.10, 0.05)):
    """Contract with Part 4: one row per (customer, alpha, method)."""
    cal, test = pd.read_csv(cal_csv), pd.read_csv(test_csv)
    cols = ["p_no_default", "p_default"]
    Pc, yc = cal[cols].to_numpy(), cal["y_true"].to_numpy()
    Pt = test[cols].to_numpy()
    out = []
    for alpha in alphas:
        for method, fit in (("marginal", fit_marginal), ("class_conditional", fit_class_conditional)):
            q = fit(Pc, yc, alpha)
            S = predict_sets(Pt, q)
            df = test[["ID", "y_true", "p_default"]].copy()
            df["alpha"], df["method"] = alpha, method
            df["q_hat_0"], df["q_hat_1"] = q[0], q[1]   # equal for marginal
            df["in_set_0"], df["in_set_1"] = S[:, 0], S[:, 1]
            out.append(df)
    return pd.concat(out, ignore_index=True)
