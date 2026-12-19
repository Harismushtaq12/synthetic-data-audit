"""R14b: sensitivity of the attack results to identical records across the split.
Two ways to remove identical records, then AUC and TPR@1% are recomputed. (A) one-sided: drop non-members whose record is identical to a training
record. This is biased, because the remaining non-members are rarer than the members and any frequency-based attack gains. (B) symmetric: keep only
members whose record occurs once in the training set and not among the non-members, and only non-members whose record is not in the training set. Adult uses the Phase I re-run scores (checkpoints); COMPAS is generated here for the fast
mechanisms (Identity, Independent, Gaussian copula, CART), 3 seeds.
Usage: python -I scripts/r14b_dedup_sensitivity.py <data_dir> <ckpt_dir> <out_csv>"""
import sys, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0, "..")
import sdaudit as S
S.CFG["data_dir"] = sys.argv[1]; ck = sys.argv[2]; out = sys.argv[3]
keyf = lambda d: d.astype(str).agg("|".join, axis=1)
def stats_for(y, A, keep):
    yk = y[keep]; aucs = {a: S.roc_auc_score(yk, s[keep]) for a, s in A.items()}
    return dict(auc=max(aucs.values()), tpr=max(S.tpr_at_randomized(yk, s[keep], 0.01)[0] for s in A.values()), n_non=int((yk == 0).sum()))
rows = []
def record(dataset, gen, seed, y, A, dup_non, mem_ok):
    n = int((y == 1).sum()); full = np.ones(len(y), bool); keepA = np.r_[np.ones(n, bool), ~dup_non]; keepB = np.r_[mem_ok, ~dup_non]
    f, a, b = stats_for(y, A, full), stats_for(y, A, keepA), stats_for(y, A, keepB)
    rows.append(dict(dataset=dataset, generator=gen, seed=seed, dup_share=float(dup_non.mean()), auc_full=f["auc"], auc_oneside=a["auc"], auc_sym=b["auc"], tpr_full=f["tpr"], tpr_oneside=a["tpr"], tpr_sym=b["tpr"],
                     n_mem_sym=int(mem_ok.sum()), n_non_sym=b["n_non"]))
def member_ok(mem, tr, non):
    c = keyf(tr).value_counts(); km = keyf(mem); return ((km.map(c) == 1) & ~km.isin(set(keyf(non)))).values
# ---- Adult from checkpoints
df, meta = S.load("adult")
for f in sorted(glob.glob(f"{ck}/adult_*.pkl")):
    row, (y, A) = pickle.load(open(f, "rb")); seed = int(row["seed"])
    tr, ho, te = S.make_split(df, meta, seed); n = int((y == 1).sum()); non = ho.iloc[:n]
    mem = tr.iloc[np.random.RandomState(seed).choice(len(tr), n, replace=False)]
    dup = keyf(non).isin(set(keyf(tr))).values; record("Adult", row["generator"], seed, y, A, dup, member_ok(mem, tr, non))
# ---- COMPAS generated here
df, meta = S.load("compas")
GENS = {"Identity": S.gen_identity, "Independent": S.gen_independent, "GaussianCopula": S.gen_gc, "CART": S.gen_cart}
for seed in range(3):
    tr, ho, te = S.make_split(df, meta, seed); enc = S.Encoder(tr, meta); n = min(len(ho), len(tr))
    rs = np.random.RandomState(seed); mi = rs.choice(len(tr), n, replace=False)
    mem = tr.iloc[mi].reset_index(drop=True); non = ho.iloc[:n].reset_index(drop=True)
    T = np.vstack([enc(mem), enc(non)]); y = np.r_[np.ones(n), np.zeros(n)]; dup = keyf(non).isin(set(keyf(tr))).values
    for g, fn in GENS.items():
        syn = S.postprocess(fn(tr, meta, seed), tr, meta); A = S.mia_scores(T, enc(syn), enc(te), np.random.RandomState(seed))
        record("COMPAS", g, seed, y, A, dup, member_ok(mem, tr, non)); print("COMPAS", seed, g, f"auc {rows[-1]['auc_full']:.3f} -> one-sided {rows[-1]['auc_oneside']:.3f}, symmetric {rows[-1]['auc_sym']:.3f}", flush=True)
D = pd.DataFrame(rows); D.to_csv(out, index=False)
print(D.groupby(["dataset", "generator"])[["dup_share", "auc_full", "auc_oneside", "auc_sym", "tpr_full", "tpr_oneside", "tpr_sym", "n_mem_sym", "n_non_sym"]].mean().round(3).to_string())
