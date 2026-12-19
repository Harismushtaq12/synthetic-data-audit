"""R13b: summary table of the threshold rules and the split-sample realised FPR (input: R13_thresholds.csv). Writes LaTeX and JSON."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import beta
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
d = d[~d.generator.isin(["Identity"])]            # leave the positive control out of the realised-FPR summary; it is reported on its own
rows = []; J = {}
cp = lambda x, n: (0.0 if x == 0 else beta.ppf(0.025, x, n - x + 1), 1.0 if x == n else beta.ppf(0.975, x + 1, n - x))
NEG = {"Adult": 5000, "German": 400, "Fraud": 4000, "Pima": 307}
for ds, g in d.groupby("dataset", sort=False):
    n = NEG[ds]; m = n // 2; ev = n - m; k = int(np.floor(0.01 * m)); exp_fpr = (k + 1) / (m + 1)
    fpr = g.split_fpr.mean(); lo, hi = cp(int(round(fpr * ev)), ev)
    # strict rule: share of attack scores where it lowers TPR by more than 0.005 relative to the randomised rule
    low = float(((g.tpr_rand - g.tpr_strict) > 0.005).mean())
    rows.append((ds, n, m, ev, g.tpr_interp.mean(), g.tpr_rand.mean(), g.tpr_strict.mean(), g.split_tpr.mean(), fpr, exp_fpr, lo, hi, low))
    J[ds] = dict(n_nonmembers=n, cal=m, eval=ev, tpr_interp=g.tpr_interp.mean(), tpr_rand=g.tpr_rand.mean(), tpr_strict=g.tpr_strict.mean(), tpr_split=g.split_tpr.mean(),
                 realised_fpr=fpr, expected_fpr_rule=exp_fpr, cp_lo=lo, cp_hi=hi, share_strict_lower=low, max_abs_interp_minus_rand=float((g.tpr_interp - g.tpr_rand).abs().max()))
L = [r"\begin{table}[t]\centering\small",
     r"\caption{Threshold rules for $\tpr$ and realised false-positive rate (FPR), Phase~I re-run, mean over mechanisms, attacks and seeds. Split: threshold set on half of the non-members, FPR measured on the other half.}\label{tab:thresholds}",
     r"\begin{tabular}{lrrrrrrr}\toprule",
     r"Dataset & Interp.\ & Random.\ & Strict & Split TPR & Split FPR & 95\% CI & Strict lower\\\midrule"]
for r in rows:
    L.append(f"{r[0]} & {r[4]:.3f} & {r[5]:.3f} & {r[6]:.3f} & {r[7]:.3f} & {r[8]:.4f} & [{r[10]:.4f}, {r[11]:.4f}] & {100*r[12]:.0f}\\%\\\\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip{\footnotesize Interp.: linear interpolation of the ROC curve (the code). Random.: randomised order-statistic rule (Eq.~3). Strict: lowest threshold with FPR $\le1\%$. CI: Clopper--Pearson interval for one evaluation half. Strict lower: share of attack scores where the strict rule is more than $0.005$ below the randomised rule.}", r"\end{table}"]
open(out + ".tex", "w").write("\n".join(L)); json.dump(J, open(out + ".json", "w"), indent=1, default=float); print("\n".join(L))
