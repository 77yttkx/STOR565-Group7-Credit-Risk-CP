"""Usage (from repo root):  python cp/run_cp.py
Reads Part 2 probabilities, writes cp_outputs/cp_sets_test.csv (input of Part 4).
Standard split (marginal) CP only: 6,000 test customers x 3 alpha levels = 18,000 rows."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from conformal import build_long_table, ALPHAS

root = Path(__file__).resolve().parent.parent
tbl = build_long_table(root / "baseline_lr_outputs/lr_probs_calibration.csv",
                       root / "baseline_lr_outputs/lr_probs_test.csv")
assert len(tbl) == 6000 * len(ALPHAS) == 18000, len(tbl)
out = root / "cp_outputs/cp_sets_test.csv"
tbl.to_csv(out, index=False)
print(f"wrote {out}  rows={len(tbl)}")
print(tbl.groupby("alpha")["q_hat"].first().to_string())
