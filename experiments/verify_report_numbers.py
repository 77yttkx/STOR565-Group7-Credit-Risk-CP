"""Check that every number quoted in Section 5 matches the result files.

Usage (from repo root, after python experiments/run_experiments.py):
    python experiments/verify_report_numbers.py

For each claim, the number is recomputed from experiments/results/*.csv, formatted the
way the report prints it, and searched for in report/05_results.md. The LaTeX version
(report/05_results.tex) is then checked to quote the same numbers as the Markdown version.
Exits with status 1 if anything is missing.
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
MD = (ROOT / "report" / "05_results.md").read_text(encoding="utf-8")
TEX = (ROOT / "report" / "05_results.tex").read_text(encoding="utf-8")


def r(x, nd, scale=1):
    """Round half up in decimal arithmetic (the way the report rounds), as a string.
    Decimal avoids float artefacts such as 0.4845 * 100 = 48.4499..."""
    d = Decimal(repr(float(x))) * scale
    return str(d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct(x, nd=1):
    return r(x, nd, scale=100)


main = pd.read_csv(RES / "cp_main_metrics.csv").set_index("alpha")
cls = pd.read_csv(RES / "cp_coverage_by_class.csv")
dec = pd.read_csv(RES / "cp_class_decomposition.csv").set_index("alpha")
inc = pd.read_csv(RES / "cp_tradeoff_increments.csv")
var = pd.read_csv(RES / "cp_variance_decomposition.csv").set_index("alpha")
prof = pd.read_csv(RES / "cp_set_type_profile.csv")
vsb = pd.read_csv(RES / "cp_vs_baseline.csv").set_index("alpha")
rss = pd.read_csv(RES / "cp_resplit_summary.csv").set_index("alpha")
A = [0.2, 0.1, 0.05]
T = {0.2: "80%", 0.1: "90%", 0.05: "95%"}

checks = []  # (description, text that must appear in the Markdown report)

# Table 5.1, one full row per alpha
for a in A:
    m = main.loc[a]
    row = (f"| {a:.2f} | {T[a]} | {r(m.q_hat, 3)} | {pct(m.coverage)}% ({pct(m.coverage_ci_low)}–{pct(m.coverage_ci_high)}) "
           f"| {r(m.avg_set_size, 2)} | {pct(m.rate_singleton_0)}% | {pct(m.rate_singleton_1)}% | {pct(m.rate_ambiguous)}% "
           f"| {pct(m.rate_empty)}% | {pct(m.singleton_accuracy)}% |")
    checks.append((f"Table 5.1 row alpha={a}", row))

# Table 5.2, one full row per alpha
for a in A:
    c0 = cls[(cls.alpha == a) & (cls.y_true == 0)].iloc[0]
    c1 = cls[(cls.alpha == a) & (cls.y_true == 1)].iloc[0]
    row = (f"| {T[a]} | {pct(c0.coverage)}% ({pct(c0.coverage_ci_low)}–{pct(c0.coverage_ci_high)}) "
           f"| {pct(c1.coverage)}% ({pct(c1.coverage_ci_low)}–{pct(c1.coverage_ci_high)}) "
           f"| {pct(dec.loc[a, 'min_y1_coverage_meeting_target'])}% |")
    checks.append((f"Table 5.2 row alpha={a}", row))
checks.append(("Table 5.2 class sizes", f"n = {int(c0.n):,}"))
checks.append(("Table 5.2 class sizes", f"n = {int(c1.n):,}"))

# Table 5.3, one full row per alpha
for a in A:
    s = rss.loc[a]
    row = (f"| {T[a]} | {pct(s.coverage_mean)}% | {pct(s['coverage_p2.5'])}–{pct(s['coverage_p97.5'])}% "
           f"| {pct(s['theory_p2.5'])}–{pct(s['theory_p97.5'])}% | {pct(s.share_below_target, 0)}% "
           f"| {pct(s['coverage_y1_p2.5'])}–{pct(s['coverage_y1_p97.5'])}% |")
    checks.append((f"Table 5.3 row alpha={a}", row))

# 5.1 text
v = var.loc[0.2]
checks += [
    ("5.1 CI at 80% target", f"({pct(main.loc[0.2, 'coverage_ci_low'])}–{pct(main.loc[0.2, 'coverage_ci_high'])}%)"),
    ("5.1 total SD of coverage", f"{r(v.sd_total_theory * 100, 2)} percentage points"),
    ("5.1 equal halves of variance", "half of the variance" if abs(v.sd_calibration_part - v.sd_test_part) < 1e-4 else "<unequal>"),
    ("5.1 z of official split", f"only {r(abs(v.official_z_vs_expected), 1)} standard deviations"),
    ("5.1 expected coverage", f"expected {pct(v.expected_coverage)}%"),
]

# 5.2 text
p1 = prof[(prof.alpha == 0.05) & (prof.set_type == "{1}")].iloc[0]
emp = prof[(prof.alpha == 0.2) & (prof.set_type == "empty")].iloc[0]
checks += [
    ("5.2 q_hat path", f"from {r(main.loc[0.2, 'q_hat'], 3)} to {r(main.loc[0.1, 'q_hat'], 3)} to {r(main.loc[0.05, 'q_hat'], 3)}"),
    ("5.2 set size path", f"from {r(main.loc[0.2, 'avg_set_size'], 2)} to {r(main.loc[0.05, 'avg_set_size'], 2)}"),
    ("5.2 ambiguous path", f"from {pct(main.loc[0.2, 'rate_ambiguous'], 0)}% to {pct(main.loc[0.05, 'rate_ambiguous'])}%"),
    ("5.2 {1} path", f"from {pct(main.loc[0.2, 'rate_singleton_1'])}% to {pct(main.loc[0.05, 'rate_singleton_1'])}%"),
    ("5.2 {1} count at 95%", f"only {int(p1.n)} customers"),
    ("5.2 cost 80->90", f"{r(inc.iloc[0].ambiguous_per_extra_covered, 1)} additional ambiguous sets"),
    ("5.2 cost 90->95", f"with {r(inc.iloc[1].ambiguous_per_extra_covered, 1)}"),
    ("5.2 singleton accuracy path", f"from {pct(main.loc[0.2, 'singleton_accuracy'])}% to {pct(main.loc[0.05, 'singleton_accuracy'])}%"),
    ("5.2 empty sets count/share", f"the {int(emp.n)} customers ({pct(emp.share_of_test)}%)"),
    ("5.2 empty band", f"{r(main.loc[0.2, 'q_hat'], 3)} < p̂ < {r(main.loc[0.2, 'lower_p_for_label_1'], 3)}"),
    ("5.2 empty default rate", f"{pct(emp.default_rate)}% of them defaulted"),
    ("5.2 baseline accuracy t=0.5", f"{pct(vsb.loc[0.2, 'lr_accuracy_t05'])}% accuracy at threshold 0.5"),
]

# 5.3 text
d = dec.loc[0.1]
checks += [
    ("5.3 class shares", f"π₀ = {pct(d.pi_0)}% and π₁ = {pct(d.pi_1)}%"),
    ("5.3 min defaulter coverage", ", ".join(f"{pct(dec.loc[a, 'min_y1_coverage_meeting_target'])}%" for a in A[:2])
     + f" and {pct(dec.loc[0.05, 'min_y1_coverage_meeting_target'])}%"),
    ("5.3 share of misses", ", ".join(f"{pct(dec.loc[a, 'share_of_misses_y1'])}%" for a in A[:2])
     + f" and {pct(dec.loc[0.05, 'share_of_misses_y1'])}% of uncovered"),
    ("5.3 confident-wrong {0} at 95%", f"{pct(dec.loc[0.05, 'y1_rate_confident_wrong_singleton_0'])}% of defaulters receive {{0}}"),
    ("5.3 calibration non-default share", f"{pct(d.pi_0_calibration)}% of the calibration set"),
    ("5.3 defaulters below cut-off", f"{pct(d.y1_rate_confident_wrong_singleton_0)}% fall below {r(vsb.loc[0.1, 'cp_cutoff_label_1'], 3)}"),
]

# 5.4 text
checks += [
    ("5.4 official split percentile", f"{pct(var.loc[0.2, 'share_resplits_at_or_below_official'])}% of splits are at or below"),
    ("5.4 defaulter below target in all re-splits",
     "all 1,000 splits" if (rss.share_y1_below_target == 1.0).all() and (rss.n_resplits == 1000).all() else "<not all>"),
]

failed = [(desc, text) for desc, text in checks if text not in MD]
for desc, text in checks:
    print(("ok   " if text in MD else "FAIL ") + f"{desc:40s} {text}")


# Markdown and LaTeX versions must quote the same numbers
def numbers(s, tex):
    if tex:
        s = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in s.splitlines())   # drop LaTeX comments
        s = s.replace("{,}", ",")
        s = re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]*\}", "", s)  # drop figure widths and paths
        s = s[s.index("\\subsection"):]
    else:
        s = re.sub(r"`[^`]*`", "", s)                     # drop file names
        s = re.sub(r"(?m)^#+ .*$", "", s)                 # drop headings (numbered by LaTeX)
        s = re.sub(r"Section 5\.\d", "", s)               # \ref in LaTeX
        s = re.sub(r"\(figures/[^)]*\)|Figure 5\.\d|Table 5\.\d", "", s)  # numbered by LaTeX
        s = s.replace("{0, 1}", "{0,1}")
        s = s[s.index("We built"):]
    return sorted(re.findall(r"\d[\d,]*\.?\d*", s))


md_nums, tex_nums = numbers(MD, False), numbers(TEX, True)
only_md = sorted(set(md_nums) - set(tex_nums))
only_tex = sorted(set(tex_nums) - set(md_nums))
print(f"\nMarkdown vs LaTeX numbers: only in .md = {only_md}, only in .tex = {only_tex}")

print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
sys.exit(1 if failed or only_md or only_tex else 0)
