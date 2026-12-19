"""R11 (reviewer 1, point 3): type-I error of the full dataset-level pipeline, with attack maximisation, and run-level permutation tests.
Part A  null world: for each Phase I split we take the Independent release's attack scores, permute the member labels (all three
        attacks use the SAME permutation, then take the maximum AUC) and push M null 'mechanisms' through the pipeline
        (paired one-sided t-test per dataset against the permutation-null mean, Fisher over 4 datasets, Holm over M).
Part B  observed runs: for every dataset and mechanism the statistic is the mean over seeds of the strongest-attack AUC; its
        null is built by permuting labels independently in each seed's own scores. Fisher over datasets, Holm over mechanisms.
Usage: python -I scripts/r11_typeI.py <ckpt_dir> <out_prefix> [B]"""
import sys, glob, pickle, numpy as np, pandas as pd
from scipy import stats
ck, out = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
runs = {}
for f in glob.glob(f"{ck}/*.pkl"):
    if "REAL_" in f: continue
    row, (y, A) = pickle.load(open(f, "rb"))
    runs[(row["dataset"], row["generator"], int(row["seed"]))] = dict(n=int((y == 1).sum()), ranks=np.stack([stats.rankdata(A[a]) for a in A]),
        obs=max(row[f"mia_auc_{a}"] for a in A))
GEN7 = ["Independent", "GaussianCopula", "CART", "CTGAN", "TVAE", "DDPM", "MST (ε=1)"]
DS = ["Adult", "German", "Fraud", "Pima"]
gens = sorted({k[1] for k in runs}); print("generators found:", gens)

def perm_max_auc(r, rng, k):
    """k permutations of the membership labels; returns max over attacks of the AUC, shape (k,)"""
    n, N = r["n"], 2 * r["n"]; res = np.empty(k)
    for i0 in range(0, k, 100):
        kk = min(100, k - i0); idx = np.argpartition(rng.random((kk, N)), n, axis=1)[:, :n]
        s = r["ranks"][:, idx].sum(axis=2)                       # (attacks, kk)
        res[i0:i0 + kk] = ((s - n * (n + 1) / 2) / n**2).max(axis=0)
    return res

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj

def fisher(ps): return stats.chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps))

rng = np.random.RandomState(2026)
# ---------------- Part A ----------------
ind = {k: v for k, v in runs.items() if k[1] == "Independent"}
splits = sorted(ind, key=lambda k: (DS.index(k[0]), k[2]))
if len(splits) == 16:
    mu = {k: perm_max_auc(ind[k], rng, 500).mean() for k in splits}
    M = 7; rej_single = []; fwer = []; pf = []
    for b in range(B):
        P = np.empty((M, len(DS)))
        for m in range(M):
            for di, d in enumerate(DS):
                ks = [k for k in splits if k[0] == d]
                t = np.array([perm_max_auc(ind[k], rng, 1)[0] - mu[k] for k in ks])
                tt = stats.ttest_1samp(t, 0.0, alternative="greater"); P[m, di] = tt.pvalue
        F = np.array([fisher(np.clip(P[m], 1e-12, 1)) for m in range(M)]); H = holm(F)
        rej_single.append(F < 0.05); fwer.append((H < 0.05).any()); pf.append(F)
    rs_ = np.array(rej_single); pf = np.array(pf)
    A = {"B": B, "M": M, "single_test_rejection_rate_at_0.05": float(rs_.mean()), "single_test_rejection_rate_at_0.01": float((pf < 0.01).mean()),
         "fwer_holm_at_0.05": float(np.mean(fwer)), "se_of_single_rate": float(np.sqrt(rs_.mean() * (1 - rs_.mean()) / rs_.size))}
    pd.Series(A).to_csv(out + "_A.csv"); print("Part A", A)
else:
    print("Part A skipped: need 16 Independent splits, found", len(splits))
# ---------------- Part B ----------------
rows = []
for g in gens:
    if g in ("Identity", "k-anon (k=10)"): continue
    Pd = {}
    for d in DS:
        ks = sorted(k for k in runs if k[0] == d and k[1] == g)
        if not ks: continue
        obs = np.mean([runs[k]["obs"] for k in ks])
        null = np.mean([perm_max_auc(runs[k], rng, B) for k in ks], axis=0)
        Pd[d] = (1 + (null >= obs).sum()) / (B + 1)
        rows.append(dict(generator=g, dataset=d, n_seeds=len(ks), obs_mean_auc=obs, null_mean=null.mean(), null_p95=np.percentile(null, 95), p_perm=Pd[d]))
    rows.append(dict(generator=g, dataset="Fisher", n_seeds=0, p_perm=fisher(np.array(list(Pd.values()))) if Pd else np.nan))
R = pd.DataFrame(rows); fm = R[R.dataset == "Fisher"].copy(); fm = fm[fm.generator.isin(GEN7)]
fm["p_holm"] = holm(fm.p_perm.values) if len(fm) else []
R = R.merge(fm[["generator", "dataset", "p_holm"]], how="left", on=["generator", "dataset"]); R.to_csv(out + "_B.csv", index=False)
print(R[R.dataset == "Fisher"].round(5).to_string())
