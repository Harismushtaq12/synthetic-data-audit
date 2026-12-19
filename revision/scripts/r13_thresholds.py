"""R13 (reviewer 1, point 5): how the 1% false-positive threshold is set, and how far the realised FPR is from 1%.
Input: per-run attack scores saved by the Phase I re-run (checkpoints).  For every run and attack we compute
 (a) TPR from linear ROC interpolation (what sdaudit has always reported),
 (b) TPR from the randomised order-statistic rule (Eq. 3 of the revised paper),
 (c) TPR from a strict deterministic rule (lowest threshold with FPR <= 1%; zero when ties push FPR above 1%),
 (d) a split-sample check: tau is set on a random half of the non-members; TPR is measured on all members and the realised
     FPR on the other half, with a Clopper-Pearson 95% interval. Repeated over R random halvings.
Usage: python -I scripts/r13_thresholds.py <ckpt_dir> <out_csv>"""
import sys, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0, "..")
import sdaudit as S
from scipy.stats import beta
ck, out = sys.argv[1], sys.argv[2]
R = 50

def tau_rule(neg, f=0.01):
    """order-statistic threshold and tie share gamma on a set of non-member scores"""
    n = len(neg); k = f * n; nd = np.sort(neg)[::-1]; tau = nd[min(int(np.floor(k)), n - 1)]
    a = (neg > tau).sum(); b = (neg == tau).sum(); g = 0.0 if b == 0 else min(1.0, max(0.0, (k - a) / b)); return tau, g

def strict_tpr(pos, neg, f=0.01):
    ok = [t for t in np.unique(neg)[::-1] if (neg >= t).mean() <= f]
    return float((pos >= ok[-1]).mean()) if ok else 0.0

def cp(x, n, a=0.05):
    lo = 0.0 if x == 0 else beta.ppf(a / 2, x, n - x + 1); hi = 1.0 if x == n else beta.ppf(1 - a / 2, x + 1, n - x); return lo, hi

rows = []
for f in sorted(glob.glob(f"{ck}/*.pkl")):
    if "REAL_" in f: continue
    row, sc = pickle.load(open(f, "rb")); yT, A = sc; n = int((yT == 1).sum())
    for a, s in A.items():
        pos, neg = s[yT == 1], s[yT == 0]
        rs = np.random.RandomState(abs(hash((row["dataset"], row["generator"], row["seed"], a))) % 2**31)
        fpr_split, tpr_split, cov = [], [], []
        for _ in range(R):
            p = rs.permutation(len(neg)); h = len(neg) // 2; cal, ev = neg[p[:h]], neg[p[h:]]
            tau, g = tau_rule(cal)
            tpr_split.append(float((pos > tau).mean() + g * (pos == tau).mean()))
            fp = float((ev > tau).sum() + g * (ev == tau).sum())     # expected false positives on the evaluation half
            fpr_split.append(fp / len(ev))
            lo, hi = cp(int(round(fp)), len(ev)); cov.append(lo <= 0.01 <= hi)
        rows.append(dict(dataset=row["dataset"], seed=row["seed"], generator=row["generator"], attack=a, n=n,
            tpr_interp=S._tpr_at(yT, s, 0.01), tpr_rand=S.tpr_at_randomized(yT, s, 0.01)[0], tpr_strict=strict_tpr(pos, neg),
            n_tied_at_tau=int((neg == np.sort(neg)[::-1][min(int(np.floor(0.01 * n)), n - 1)]).sum()),
            split_tpr=np.mean(tpr_split), split_fpr=np.mean(fpr_split), split_fpr_sd=np.std(fpr_split), split_cp_cover=np.mean(cov)))
pd.DataFrame(rows).to_csv(out, index=False); print("rows", len(rows))
