from pathlib import Path
import numpy as np
import pandas as pd
import conformal as cf
from conformal import conformal_quantile, fit_marginal, predict_sets, nonconformity, build_long_table

ROOT = Path(__file__).resolve().parent.parent
CAL = ROOT / "baseline_lr_outputs/lr_probs_calibration.csv"
TEST = ROOT / "baseline_lr_outputs/lr_probs_test.csv"


# ---------- unit tests ----------
def test_quantile_index_and_inf():
    s = np.arange(1, 10) / 10                      # n = 9
    assert conformal_quantile(s, 0.20) == 0.8      # k = ceil(10 * 0.8) = 8
    assert conformal_quantile(s, 0.05) == np.inf   # k = ceil(10 * 0.95) = 10 > 9


def test_nonconformity_is_one_minus_prob_of_true_label():
    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    assert np.allclose(nonconformity(P, [0, 1]), [0.1, 0.3])
    assert np.allclose(nonconformity(P, [1, 0]), [0.9, 0.7])


def test_binary_geometry():
    P = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]])
    S = predict_sets(P, 0.6)
    # 0 in set iff p <= q ; 1 in set iff p >= 1 - q
    assert S.tolist() == [[True, False], [True, True], [False, True]]


def test_ties_included():
    P = np.array([[0.6, 0.4]])
    assert predict_sets(P, 0.4).tolist() == [[True, False]]   # 1 - 0.6 == 0.4 <= q


def test_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    def draw(n):
        p = rng.beta(1, 3, n); y = (rng.random(n) < p).astype(int)
        return np.column_stack([1 - p, p]), y
    Pc, yc = draw(2000); Pt, yt = draw(20000)
    for alpha in (0.2, 0.1, 0.05):
        S = predict_sets(Pt, fit_marginal(Pc, yc, alpha))
        assert S[np.arange(len(yt)), yt].mean() >= 1 - alpha - 0.02


def test_no_class_conditional_api():
    assert not hasattr(cf, "fit_class_conditional")


# ---------- calibration-labels-only checks ----------
def test_fit_uses_only_calibration_arguments():
    import inspect
    assert list(inspect.signature(fit_marginal).parameters) == ["P_cal", "y_cal", "alpha"]


def test_qhat_independent_of_test_labels(tmp_path):
    test = pd.read_csv(TEST)
    shuffled = test.copy()
    shuffled["y_true"] = np.random.default_rng(0).permutation(test["y_true"].to_numpy())
    flipped = test.copy(); flipped["y_true"] = 1 - test["y_true"]
    base = build_long_table(CAL, TEST)
    for i, alt in enumerate((shuffled, flipped)):
        p = tmp_path / f"alt{i}.csv"; alt.to_csv(p, index=False)
        t = build_long_table(CAL, p)
        assert (t["q_hat"].to_numpy() == base["q_hat"].to_numpy()).all()
        assert (t[["in_set_0", "in_set_1"]].to_numpy() == base[["in_set_0", "in_set_1"]].to_numpy()).all()


def test_qhat_depends_on_calibration_labels(tmp_path):
    cal = pd.read_csv(CAL)
    alt = cal.copy(); alt["y_true"] = 1 - cal["y_true"]
    p = tmp_path / "cal_alt.csv"; alt.to_csv(p, index=False)
    a, b = build_long_table(CAL, TEST), build_long_table(p, TEST)
    assert not np.allclose(a["q_hat"].unique(), b["q_hat"].unique())


# ---------- regression checks on the real data ----------
def test_qhat_matches_independent_computation_and_snapshot():
    cal = pd.read_csv(CAL)
    true_p = np.where(cal["y_true"] == 1, cal["p_default"], cal["p_no_default"])
    s = np.sort(1 - true_p); n = len(s)
    assert n == 6000
    expected = {0.20: (4801, 0.4305084372), 0.10: (5401, 0.7472984876), 0.05: (5701, 0.8514966192)}
    for alpha, (k, snap) in expected.items():
        assert int(np.ceil((n + 1) * (1 - alpha))) == k
        q = fit_marginal(cal[["p_no_default", "p_default"]].to_numpy(), cal["y_true"].to_numpy(), alpha)
        assert q == s[k - 1]                      # exact
        assert abs(q - snap) < 1e-9               # snapshot of the reviewed Part 2 probabilities


def test_output_shape_and_columns():
    t = build_long_table(CAL, TEST)
    test = pd.read_csv(TEST)
    assert len(t) == 18000
    assert list(t.columns) == ["ID", "y_true", "p_default", "alpha", "q_hat", "in_set_0", "in_set_1"]
    assert sorted(t["alpha"].unique()) == [0.05, 0.10, 0.20]
    assert (t.groupby("alpha")["ID"].nunique() == 6000).all()
    assert set(t["ID"]) == set(test["ID"])
    assert t["q_hat"].groupby(t["alpha"]).nunique().eq(1).all()   # one threshold per alpha


def test_saved_output_matches_fresh_run():
    saved = ROOT / "cp_outputs/cp_sets_test.csv"
    if saved.exists():
        a, b = pd.read_csv(saved), build_long_table(CAL, TEST)
        pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-12)


def test_part2_inputs_are_calibration_and_test_disjoint():
    assert len(pd.read_csv(CAL)) == 6000 and len(pd.read_csv(TEST)) == 6000
    assert set(pd.read_csv(CAL)["ID"]).isdisjoint(set(pd.read_csv(TEST)["ID"]))
