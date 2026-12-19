"""R11b: negative control with real generators. CART and the Gaussian copula are trained on half of the TEST split, so neither the
members nor the non-members were used. No membership signal exists, yet CART copies its training rows closely, so this is a
demanding test of the false-alarm rate. 12 new seeds (Adult, Fraud) or 20 (German, Pima), seeds from 100. For every run we store the strongest-attack AUC,
its own 500-shuffle permutation null, and the three attack score vectors' ranks are not kept (only the summary).
Usage: python -I scripts/r11b_negative_control.py <data_dir> <out_csv>"""
import sys, numpy as np, pandas as pd, time
sys.path.insert(0, "..")
import sdaudit as S
from scipy import stats
S.CFG["data_dir"] = sys.argv[1]
rng = np.random.RandomState(77)
DS = ["german", "pima", "adult", "fraud"]; SEEDS = {"adult": range(100, 112), "fraud": range(100, 112), "german": range(100, 120), "pima": range(100, 120)}; GENS = {"CART": S.gen_cart, "GaussianCopula": S.gen_gc}
rows = []
for key in DS:
    df, meta = S.load(key)
    for seed in SEEDS[key]:
        t0 = time.time(); tr, ho, te = S.make_split(df, meta, seed); enc = S.Encoder(tr, meta)
        n = min(len(ho), len(tr)); rs = np.random.RandomState(seed); mi = rs.choice(len(tr), n, replace=False)
        mem = tr.iloc[mi].reset_index(drop=True); non = ho.iloc[:n].reset_index(drop=True)
        h = len(te) // 2; te_a, te_b = te.iloc[:h].reset_index(drop=True), te.iloc[h:].reset_index(drop=True)
        T = np.vstack([enc(mem), enc(non)]); y = np.r_[np.ones(n), np.zeros(n)]
        for g, fn in GENS.items():
            syn = S.postprocess(fn(te_a, meta, seed), te_a, meta)
            sc = S.mia_scores(T, enc(syn), enc(te_b), np.random.RandomState(seed))
            ranks = np.stack([stats.rankdata(s) for s in sc.values()]); N = 2 * n
            auc_obs = max(S.roc_auc_score(y, s) for s in sc.values())
            nulls = np.empty(500)
            for i0 in range(0, 500, 100):
                idx = np.argpartition(rng.random((100, N)), n, axis=1)[:, :n]
                nulls[i0:i0 + 100] = ((ranks[:, idx].sum(axis=2) - n * (n + 1) / 2) / n**2).max(axis=0)
            rows.append(dict(dataset=meta["name"], seed=seed, generator=g, n=n, auc=auc_obs, null_mean=nulls.mean(), null_sd=nulls.std(),
                             null_p95=np.percentile(nulls, 95), p_perm=(1 + (nulls >= auc_obs).sum()) / 501,
                             tpr_rand=max(S.tpr_at_randomized(y, s, 0.01)[0] for s in sc.values())))
        print(key, seed, f"{time.time()-t0:.0f}s", " ".join(f"{r['generator']}:{r['auc']:.3f}/p{r['p_perm']:.2f}" for r in rows[-2:]), flush=True)
        pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
