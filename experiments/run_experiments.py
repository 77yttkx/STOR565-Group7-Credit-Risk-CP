"""Part 4: CP experiments and evaluation (standard split / marginal CP only).

Usage (from repo root):  python experiments/run_experiments.py

Inputs (read-only, produced by earlier parts):
  cp_outputs/cp_sets_test.csv                  Part 3 prediction sets (18,000 rows)
  baseline_lr_outputs/lr_probs_calibration.csv Part 2 probabilities (re-split check only)
  baseline_lr_outputs/lr_probs_test.csv        Part 2 probabilities (re-split check only)

Outputs:
  experiments/results/*.csv, experiments/results/results_summary.json
  report/figures/fig_4_*.png

Rules respected: the model, the 60/20/20 split and the alpha levels are fixed.
Test labels are used only to EVALUATE the sets, never to choose anything.
The re-split check (Section E) pools the calibration and test probabilities and
re-draws the 6,000 / 6,000 split many times, to show the run-to-run variability
that the guarantee allows. It does not change the official results.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cp"))
from conformal import fit_marginal, predict_sets  # noqa: E402  (Part 3 code, reused unchanged)

OUT = ROOT / "experiments" / "results"
FIG = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 565
N_RESPLITS = 1000
CI_LEVEL = 0.95

# ---------------------------------------------------------------- figure style
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SET_COLORS = {"{0}": BLUE, "{1}": ORANGE, "{0,1}": AQUA, "empty": YELLOW}
CLASS_COLORS = {"Non-default (y = 0)": BLUE, "Default (y = 1)": ORANGE}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT).as_posix())


def clopper_pearson(x, n, level=CI_LEVEL):
    a = 1 - level
    lo = 0.0 if x == 0 else stats.beta.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - a / 2, x + 1, n - x)
    return float(lo), float(hi)


def set_type(in0, in1):
    return np.select([in0 & ~in1, ~in0 & in1, in0 & in1], ["{0}", "{1}", "{0,1}"], "empty")


# ---------------------------------------------------------------- load Part 3 output
d = pd.read_csv(ROOT / "cp_outputs" / "cp_sets_test.csv")
assert len(d) == 18000 and d.groupby("alpha").size().eq(6000).all()
d["covered"] = np.where(d["y_true"] == 1, d["in_set_1"], d["in_set_0"])
d["size"] = d["in_set_0"].astype(int) + d["in_set_1"].astype(int)
d["set_type"] = set_type(d["in_set_0"].to_numpy(), d["in_set_1"].to_numpy())
alphas = sorted(d["alpha"].unique(), reverse=True)          # 0.20, 0.10, 0.05
n_cal = len(pd.read_csv(ROOT / "baseline_lr_outputs" / "lr_probs_calibration.csv"))

# ---------------------------------------------------------------- A. main table
rows = []
for a in alphas:
    g = d[d["alpha"] == a]
    n, x = len(g), int(g["covered"].sum())
    lo, hi = clopper_pearson(x, n)
    single = g[g["size"] == 1]
    k = int(np.ceil((n_cal + 1) * (1 - a)))
    rows.append({
        "alpha": a, "target_coverage": 1 - a, "k": k, "q_hat": g["q_hat"].iloc[0],
        "lower_p_for_label_1": 1 - g["q_hat"].iloc[0],       # 1 in set iff p >= 1 - q_hat
        "n_test": n, "n_covered": x, "coverage": x / n, "coverage_ci_low": lo, "coverage_ci_high": hi,
        # with continuous scores, expected coverage over calibration draws lies in [k/(n+1), (k+1)/(n+1)]
        "theory_mean_coverage": k / (n_cal + 1), "theory_upper_bound": (k + 1) / (n_cal + 1),
        "avg_set_size": g["size"].mean(),
        "rate_singleton": (g["size"] == 1).mean(),
        "rate_singleton_0": (g["set_type"] == "{0}").mean(),
        "rate_singleton_1": (g["set_type"] == "{1}").mean(),
        "rate_ambiguous": (g["size"] == 2).mean(),
        "rate_empty": (g["size"] == 0).mean(),
        "singleton_accuracy": single["covered"].mean() if len(single) else np.nan,
    })
main = pd.DataFrame(rows)
main.to_csv(OUT / "cp_main_metrics.csv", index=False)

# ---------------------------------------------------------------- B. coverage by true class
rows = []
for a in alphas:
    for y in (0, 1):
        g = d[(d["alpha"] == a) & (d["y_true"] == y)]
        n, x = len(g), int(g["covered"].sum())
        lo, hi = clopper_pearson(x, n)
        rows.append({
            "alpha": a, "target_coverage": 1 - a, "y_true": y, "n": n, "n_covered": x,
            "coverage": x / n, "coverage_ci_low": lo, "coverage_ci_high": hi,
            "avg_set_size": g["size"].mean(),
            "rate_singleton_0": (g["set_type"] == "{0}").mean(),
            "rate_singleton_1": (g["set_type"] == "{1}").mean(),
            "rate_ambiguous": (g["size"] == 2).mean(),
            "rate_empty": (g["size"] == 0).mean(),
        })
by_class = pd.DataFrame(rows)
by_class.to_csv(OUT / "cp_coverage_by_class.csv", index=False)

# ---------------------------------------------------------------- C. who lands in each set type
rows = []
for a in alphas:
    for t in ["{0}", "{1}", "{0,1}", "empty"]:
        g = d[(d["alpha"] == a) & (d["set_type"] == t)]
        rows.append({
            "alpha": a, "set_type": t, "n": len(g), "share_of_test": len(g) / 6000,
            "default_rate": g["y_true"].mean() if len(g) else np.nan,
            "n_defaulters": int(g["y_true"].sum()),
            "share_of_all_defaulters": g["y_true"].sum() / d.loc[d["alpha"] == a, "y_true"].sum(),
            "p_default_min": g["p_default"].min() if len(g) else np.nan,
            "p_default_max": g["p_default"].max() if len(g) else np.nan,
        })
by_set = pd.DataFrame(rows)
by_set.to_csv(OUT / "cp_set_type_profile.csv", index=False)

# ---------------------------------------------------------------- D. coverage by predicted-risk band
bands = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
d["risk_band"] = pd.cut(d["p_default"], bands, include_lowest=True)
by_band = (d.groupby(["alpha", "risk_band"], observed=True)
             .agg(n=("covered", "size"), default_rate=("y_true", "mean"),
                  coverage=("covered", "mean"), avg_set_size=("size", "mean"))
             .reset_index())
by_band["risk_band"] = by_band["risk_band"].astype(str)
by_band.to_csv(OUT / "cp_coverage_by_risk_band.csv", index=False)

# ---------------------------------------------------------------- E. re-split variability check
cal = pd.read_csv(ROOT / "baseline_lr_outputs" / "lr_probs_calibration.csv")
test = pd.read_csv(ROOT / "baseline_lr_outputs" / "lr_probs_test.csv")
pool = pd.concat([cal, test], ignore_index=True)
P = pool[["p_no_default", "p_default"]].to_numpy()
Y = pool["y_true"].to_numpy().astype(int)
rng = np.random.default_rng(SEED)
rs = []
for r in range(N_RESPLITS):
    idx = rng.permutation(len(pool))
    ci, ti = idx[:n_cal], idx[n_cal:]
    for a in alphas:
        q = fit_marginal(P[ci], Y[ci], a)
        S = predict_sets(P[ti], q)
        cov = S[np.arange(len(ti)), Y[ti]]
        yt = Y[ti]
        rs.append({"resplit": r, "alpha": a, "q_hat": q, "coverage": cov.mean(),
                   "coverage_y0": cov[yt == 0].mean(), "coverage_y1": cov[yt == 1].mean(),
                   "avg_set_size": S.sum(1).mean(), "rate_empty": (S.sum(1) == 0).mean(),
                   "rate_ambiguous": (S.sum(1) == 2).mean()})
rs = pd.DataFrame(rs)
rs.to_csv(OUT / "cp_resplit_runs.csv", index=False)


def theory_draws(a, n_cal, n_test, size, rng):
    """Coverage of split CP across calibration + test draws (continuous scores):
    C | calibration ~ Beta(k, n_cal + 1 - k); observed coverage ~ Binomial(n_test, C) / n_test."""
    k = int(np.ceil((n_cal + 1) * (1 - a)))
    return rng.binomial(n_test, rng.beta(k, n_cal + 1 - k, size)) / n_test


rows = []
for a in alphas:
    g = rs[rs["alpha"] == a]
    th = theory_draws(a, n_cal, len(pool) - n_cal, 200_000, np.random.default_rng(SEED))
    rows.append({
        "alpha": a, "target_coverage": 1 - a, "n_resplits": len(g),
        "coverage_mean": g["coverage"].mean(), "coverage_sd": g["coverage"].std(),
        "coverage_p2.5": g["coverage"].quantile(0.025), "coverage_p97.5": g["coverage"].quantile(0.975),
        "share_below_target": (g["coverage"] < 1 - a).mean(),
        "theory_sd": th.std(), "theory_p2.5": np.quantile(th, 0.025), "theory_p97.5": np.quantile(th, 0.975),
        "coverage_y0_mean": g["coverage_y0"].mean(), "coverage_y1_mean": g["coverage_y1"].mean(),
        "coverage_y1_p2.5": g["coverage_y1"].quantile(0.025), "coverage_y1_p97.5": g["coverage_y1"].quantile(0.975),
        "share_y1_below_target": (g["coverage_y1"] < 1 - a).mean(),
        "avg_set_size_mean": g["avg_set_size"].mean(), "q_hat_mean": g["q_hat"].mean(),
        "q_hat_p2.5": g["q_hat"].quantile(0.025), "q_hat_p97.5": g["q_hat"].quantile(0.975),
    })
rs_sum = pd.DataFrame(rows)
rs_sum.to_csv(OUT / "cp_resplit_summary.csv", index=False)

# ---------------------------------------------------------------- F. numbers used to interpret the results
# F1. Overall coverage = pi0 * cov0 + pi1 * cov1. Smallest defaulter coverage that still meets the
#     target if every non-defaulter were covered: (1 - alpha - pi0) / pi1. Also who the misses are.
rows = []
for a in alphas:
    c0 = by_class[(by_class.alpha == a) & (by_class.y_true == 0)].iloc[0]
    c1 = by_class[(by_class.alpha == a) & (by_class.y_true == 1)].iloc[0]
    n_all = c0["n"] + c1["n"]
    pi0, pi1 = c0["n"] / n_all, c1["n"] / n_all
    miss0, miss1 = c0["n"] - c0["n_covered"], c1["n"] - c1["n_covered"]
    rows.append({
        "alpha": a, "target_coverage": 1 - a, "pi_0": pi0, "pi_1": pi1,
        "coverage_y0": c0["coverage"], "coverage_y1": c1["coverage"],
        "contribution_y0": pi0 * c0["coverage"], "contribution_y1": pi1 * c1["coverage"],
        "coverage_overall": pi0 * c0["coverage"] + pi1 * c1["coverage"],
        "min_y1_coverage_meeting_target": max(0.0, (1 - a - pi0) / pi1),
        "n_missed": int(miss0 + miss1), "n_missed_y0": int(miss0), "n_missed_y1": int(miss1),
        "share_of_misses_y1": miss1 / (miss0 + miss1),
        "y1_rate_confident_wrong_singleton_0": c1["rate_singleton_0"],
        # class mix of the calibration set, which determines q_hat
        "n_calibration_y0": int((cal["y_true"] == 0).sum()), "n_calibration": len(cal),
        "pi_0_calibration": (cal["y_true"] == 0).mean(),
    })
decomp = pd.DataFrame(rows)
decomp.to_csv(OUT / "cp_class_decomposition.csv", index=False)

# F2. Marginal cost of a higher target: extra ambiguous {0,1} sets per extra covered customer.
cnt = main.assign(n_ambiguous=(main["rate_ambiguous"] * main["n_test"]).round().astype(int),
                  n_singleton_1=(main["rate_singleton_1"] * main["n_test"]).round().astype(int))
rows = []
for (_, lo_r), (_, hi_r) in zip(cnt.iloc[:-1].iterrows(), cnt.iloc[1:].iterrows()):
    extra_cov = int(hi_r["n_covered"] - lo_r["n_covered"])
    extra_amb = int(hi_r["n_ambiguous"] - lo_r["n_ambiguous"])
    rows.append({"from_target": lo_r["target_coverage"], "to_target": hi_r["target_coverage"],
                 "extra_covered": extra_cov, "extra_ambiguous": extra_amb,
                 "ambiguous_per_extra_covered": extra_amb / extra_cov,
                 "n_ambiguous_from": int(lo_r["n_ambiguous"]), "n_ambiguous_to": int(hi_r["n_ambiguous"]),
                 "n_singleton_1_to": int(hi_r["n_singleton_1"])})
increments = pd.DataFrame(rows)
increments.to_csv(OUT / "cp_tradeoff_increments.csv", index=False)

# F3. Where the coverage variability comes from (continuous-score theory):
#     calibration draw: C ~ Beta(k, n+1-k); test draw: Binomial(n_test, C) / n_test.
#     A Clopper-Pearson interval on one split reflects only the test part.
rows = []
for a in alphas:
    k = int(np.ceil((n_cal + 1) * (1 - a)))
    A, B = k, n_cal + 1 - k
    mean_c = A / (A + B)
    var_cal = A * B / ((A + B) ** 2 * (A + B + 1))
    var_test = (mean_c * (1 - mean_c) - var_cal) / 6000          # E[C(1-C)] / n_test
    obs = main.loc[main.alpha == a, "coverage"].iloc[0]
    g = rs[rs.alpha == a]
    rows.append({"alpha": a, "target_coverage": 1 - a, "k": k, "expected_coverage": mean_c,
                 "sd_calibration_part": np.sqrt(var_cal), "sd_test_part": np.sqrt(var_test),
                 "sd_total_theory": np.sqrt(var_cal + var_test), "sd_resplits": g["coverage"].std(),
                 "official_coverage": obs,
                 "official_z_vs_expected": (obs - mean_c) / np.sqrt(var_cal + var_test),
                 "share_resplits_at_or_below_official": (g["coverage"] <= obs + 1e-12).mean()})
var_dec = pd.DataFrame(rows)
var_dec.to_csv(OUT / "cp_variance_decomposition.csv", index=False)

# F4. Link to the baseline (read-only Part 2 files): at alpha = 0.10, label 1 is in the set iff
#     p >= 1 - q_hat, close to the OOF F1-tuned threshold. Compare who is flagged.
meta = json.loads((ROOT / "baseline_lr_outputs" / "lr_baseline_metadata.json").read_text())
lrm = pd.read_csv(ROOT / "baseline_lr_outputs" / "lr_test_metrics.csv", index_col=0)
lr_tuned = lrm.loc[[i for i in lrm.index if "OOF" in i][0]]
lr_half = lrm.loc[[i for i in lrm.index if "0.5000" in i][0]]
rows = []
for a in alphas:
    g = d[d["alpha"] == a]
    rows.append({"alpha": a, "cp_cutoff_label_1": 1 - g["q_hat"].iloc[0],
                 "cp_share_sets_with_1": g["in_set_1"].mean(),
                 "cp_n_sets_with_1": int(g["in_set_1"].sum()),
                 "cp_y1_coverage": g.loc[g.y_true == 1, "in_set_1"].mean(),
                 "cp_y1_in_singleton_1": int(((g.set_type == "{1}") & (g.y_true == 1)).sum()),
                 "cp_y1_in_ambiguous": int(((g.set_type == "{0,1}") & (g.y_true == 1)).sum()),
                 "lr_threshold_oof_f1": meta["threshold_f1_oof_exact"],
                 "lr_flagged_share": lr_tuned["Flagged share"], "lr_n_flagged": int(lr_tuned["TP"] + lr_tuned["FP"]),
                 "lr_recall": lr_tuned["Recall"], "lr_accuracy_t05": lr_half["Accuracy"]})
vs_lr = pd.DataFrame(rows)
vs_lr.to_csv(OUT / "cp_vs_baseline.csv", index=False)

# ---------------------------------------------------------------- summary json
summary = {
    "inputs": ["cp_outputs/cp_sets_test.csv", "baseline_lr_outputs/lr_probs_calibration.csv",
               "baseline_lr_outputs/lr_probs_test.csv"],
    "n_calibration": n_cal, "n_test": 6000, "seed": SEED, "n_resplits": N_RESPLITS,
    "ci": f"Clopper-Pearson {int(CI_LEVEL*100)}%",
    "main": main.to_dict(orient="records"),
    "by_class": by_class.to_dict(orient="records"),
    "resplit": rs_sum.to_dict(orient="records"),
    "class_decomposition": decomp.to_dict(orient="records"),
    "tradeoff_increments": increments.to_dict(orient="records"),
    "variance_decomposition": var_dec.to_dict(orient="records"),
    "vs_baseline": vs_lr.to_dict(orient="records"),
}
(OUT / "results_summary.json").write_text(json.dumps(summary, indent=2))
print("wrote", OUT.relative_to(ROOT).as_posix())

# ================================================================= FIGURES
targets = [1 - a for a in alphas]
tlabels = [f"{t:.0%}" for t in targets]

# ---- Fig 4.1 overall coverage vs target
fig, ax = plt.subplots(figsize=(5.2, 4.2))
lim = (0.75, 0.98)
ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=1)
ax.text(0.83, 0.838, "coverage = target", color=MUTED, fontsize=8.5, ha="left", va="bottom", rotation=45,
        rotation_mode="anchor")
ax.grid(axis="x", visible=False)
ax.vlines(main["target_coverage"], main["coverage_ci_low"], main["coverage_ci_high"], color=BLUE, lw=2,
          zorder=3)
ax.plot(main["target_coverage"], main["coverage"], "o", ms=8, color=BLUE, mec=SURFACE, mew=2, zorder=4)
for _, r in main.iterrows():
    ax.annotate(f"{r['coverage']:.1%}", (r["target_coverage"], r["coverage"]),
                xytext=(10, -3), textcoords="offset points", color=INK, fontsize=9)
ax.set(xlim=lim, ylim=lim, xticks=targets, xticklabels=tlabels,
       xlabel="Target coverage (1 − α)", ylabel="Empirical test coverage")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_title("Test coverage is close to each target", loc="left")
ax.text(0, -0.2, "Test set, n = 6,000. Bars: 95% Clopper–Pearson intervals.", transform=ax.transAxes,
        color=INK2, fontsize=8)
save(fig, "fig_4_coverage_vs_target.png")

# ---- Fig 4.2 coverage by true class
fig, ax = plt.subplots(figsize=(6.4, 4.2))
w, x0 = 0.26, np.arange(len(alphas))
series = [("Overall", main, INK2),
          ("Non-default (y = 0)", by_class[by_class.y_true == 0].reset_index(drop=True), BLUE),
          ("Default (y = 1)", by_class[by_class.y_true == 1].reset_index(drop=True), ORANGE)]
for i, (lab, tb, col) in enumerate(series):
    xs = x0 + (i - 1) * w
    ax.bar(xs, tb["coverage"], width=w - 0.03, color=col, label=lab, zorder=2)
    for xx, v in zip(xs, tb["coverage"]):
        ax.text(xx, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK)
for j, t in enumerate(targets):
    ax.hlines(t, x0[j] - 1.6 * w, x0[j] + 1.6 * w, color=INK, lw=1.2, ls="--", zorder=3)
ax.plot([], [], color=INK, lw=1.2, ls="--", label="Target 1 − α")
ax.set(xticks=x0, xticklabels=[f"α = {a:.2f}\n(target {t})" for a, t in zip(alphas, tlabels)],
       ylim=(0, 1.1), ylabel="Test coverage")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, handlelength=1.4)
ax.set_title("Defaulters are covered far less often than the target", loc="left")
save(fig, "fig_4_coverage_by_class.png")

# ---- Fig 4.3 set composition
fig, ax = plt.subplots(figsize=(6.4, 4.0))
order = ["{0}", "{1}", "{0,1}", "empty"]
names = {"{0}": "{0}  predict no default", "{1}": "{1}  predict default",
         "{0,1}": "{0,1}  ambiguous", "empty": "∅  empty"}
left = np.zeros(len(alphas))
ylab = [f"α = {a:.2f} (target {t})" for a, t in zip(alphas, tlabels)]
for t in order:
    vals = np.array([by_set[(by_set.alpha == a) & (by_set.set_type == t)]["share_of_test"].iloc[0] for a in alphas])
    ax.barh(ylab, vals, left=left, color=SET_COLORS[t], label=names[t], height=0.55,
            edgecolor=SURFACE, linewidth=2)
    for yy, (l, v) in enumerate(zip(left, vals)):
        if v >= 0.06:
            ax.text(l + v / 2, yy, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if t in ("{0}", "{1}") else INK)
    left += vals
for yy, s in enumerate(main["avg_set_size"]):
    ax.text(1.01, yy, f"avg size {s:.2f}", va="center", fontsize=8.5, color=INK2)
ax.set(xlim=(0, 1), xlabel="Share of test customers")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
ax.set_title("Higher targets buy coverage with ambiguous {0,1} sets", loc="left")
save(fig, "fig_4_set_composition.png")

# ---- Fig 4.4 geometry: p_default distribution by class with set-type regions
fig, axes = plt.subplots(len(alphas), 1, figsize=(6.6, 7.0), sharex=True)
g0 = d[d.alpha == alphas[0]]
bins = np.linspace(0, 1, 51)
for ax, a in zip(axes, alphas):
    q = main.loc[main.alpha == a, "q_hat"].iloc[0]
    lo_, hi_ = min(q, 1 - q), max(q, 1 - q)
    mid = "{0,1}" if q >= 0.5 else "empty"
    for (x1, x2, t) in [(0, lo_, "{0}"), (lo_, hi_, mid), (hi_, 1, "{1}")]:
        ax.axvspan(x1, x2, color=SET_COLORS[t], alpha=0.12, lw=0, zorder=0)
    for y, col, lab in [(0, BLUE, "Non-default (y = 0)"), (1, ORANGE, "Default (y = 1)")]:
        ax.hist(g0.loc[g0.y_true == y, "p_default"], bins=bins, histtype="step", lw=2, color=col, label=lab, zorder=2)
    for v in (q, 1 - q):
        ax.axvline(v, color=INK, lw=1, ls="--", zorder=3)
    ax.text(lo_ / 2, 0.93, "{0}", transform=ax.get_xaxis_transform(), ha="center", fontsize=9, color=INK)
    ax.text((lo_ + hi_) / 2, 0.93, "{0,1}" if q >= 0.5 else "∅", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=9, color=INK)
    ax.text((hi_ + 1) / 2, 0.93, "{1}", transform=ax.get_xaxis_transform(), ha="center", fontsize=9, color=INK)
    ax.set_title(f"α = {a:.2f} (target {1-a:.0%}):  q̂ = {q:.3f},  thresholds at p = {lo_:.3f} and {hi_:.3f}",
                 loc="left", fontsize=9.5, fontweight="normal")
    ax.set_ylabel("Customers")
    ax.set_ylim(0, 1000)
    ax.grid(axis="x", visible=False)
axes[0].legend(loc="upper right", bbox_to_anchor=(1, 0.82))
axes[-1].set_xlabel("Predicted probability of default  p̂(default | x)")
fig.suptitle("Prediction sets are intervals on p̂: many defaulters get low p̂, so 1 is left out",
             x=0.02, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "fig_4_score_geometry.png")

# ---- Fig 4.5 re-split variability
fig, axes = plt.subplots(1, len(alphas), figsize=(9.6, 3.4))
for ax, a in zip(axes, alphas):
    g = rs[rs.alpha == a]
    obs = main.loc[main.alpha == a, "coverage"].iloc[0]
    th = theory_draws(a, n_cal, len(pool) - n_cal, 200_000, np.random.default_rng(SEED))
    b = np.linspace(min(g.coverage.min(), th.min()), max(g.coverage.max(), th.max()), 36)
    ax.hist(g["coverage"], bins=b, density=True, color=BLUE, alpha=0.85, edgecolor=SURFACE, lw=1,
            label="1,000 random re-splits")
    ax.hist(th, bins=b, density=True, histtype="step", color=INK2, lw=1.6, label="Theory (Beta–Binomial)")
    ax.axvline(1 - a, color=INK, lw=1.2, ls="--", label="Target 1 − α")
    ax.axvline(obs, color=ORANGE, lw=2, label="Official split")
    ax.set_title(f"α = {a:.2f} (target {1-a:.0%})", loc="left", fontsize=10)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test coverage")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.25), ncol=4)
fig.suptitle("Across random re-splits, coverage scatters around the target as split-CP theory predicts",
             x=0.02, y=1.04, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "fig_4_resplit_coverage.png")

# ---- console summary
pd.set_option("display.width", 200, "display.precision", 4)
print(main[["alpha", "q_hat", "coverage", "coverage_ci_low", "coverage_ci_high", "avg_set_size",
            "rate_singleton", "rate_ambiguous", "rate_empty", "singleton_accuracy"]])
print(by_class[["alpha", "y_true", "n", "coverage", "coverage_ci_low", "coverage_ci_high"]])
print(rs_sum.T)
