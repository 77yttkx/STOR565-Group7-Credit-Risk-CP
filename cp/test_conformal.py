import numpy as np
from conformal import conformal_quantile, fit_marginal, fit_class_conditional, predict_sets, nonconformity


def test_quantile_index_and_inf():
    s = np.arange(1, 10) / 10            # n = 9
    assert conformal_quantile(s, 0.20) == 0.8   # k = ceil(10*0.8) = 8
    assert conformal_quantile(s, 0.05) == np.inf  # k = ceil(10*0.95) = 10 > 9


def test_binary_geometry():
    P = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]])
    S = predict_sets(P, {0: 0.6, 1: 0.6})
    # 0 in set iff p<=q ; 1 in set iff p>=1-q
    assert S.tolist() == [[True, False], [True, True], [False, True]]


def test_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    def draw(n):
        p = rng.beta(1, 3, n); y = (rng.random(n) < p).astype(int)
        return np.column_stack([1 - p, p]), y
    Pc, yc = draw(2000); Pt, yt = draw(20000)
    for alpha in (0.2, 0.1, 0.05):
        S = predict_sets(Pt, fit_marginal(Pc, yc, alpha))
        cov = S[np.arange(len(yt)), yt].mean()
        assert cov >= 1 - alpha - 0.02


def test_class_conditional_coverage_per_class():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 3, 20000); y = (rng.random(20000) < p).astype(int)
    P = np.column_stack([1 - p, p])
    Pc, yc, Pt, yt = P[:10000], y[:10000], P[10000:], y[10000:]
    S = predict_sets(Pt, fit_class_conditional(Pc, yc, 0.1))
    for k in (0, 1):
        assert S[yt == k, k].mean() >= 0.9 - 0.03
