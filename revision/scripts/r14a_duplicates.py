"""R14a: where the TPR@1% ceiling comes from. For each dataset and seed we count identical records across the split,
derive the tie block of the Identity release (all members and every duplicate non-member score the same), and compare
the ceiling min(1, 0.01/q) with the TPR that the three threshold rules give. Needs only the data, no generators."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "..")
import sdaudit as S
from sklearn.neighbors import NearestNeighbors
S.CFG["data_dir"] = sys.argv[1] if len(sys.argv) > 1 else "../../dataraw"
PH1 = {"adult": range(3), "german": range(5), "fraud": range(3), "pima": range(5)}
PH2 = {"compas": range(3), "credit": range(3), "bank": range(3), "diabetes": range(3)}
rows = []
for key, seeds in {**PH1, **PH2}.items():
    df, meta = S.load(key)
    keyf = lambda d: d.astype(str).agg("|".join, axis=1)
    for seed in seeds:
        tr, ho, te = S.make_split(df, meta, seed); n = min(len(ho), len(tr))
        rs = np.random.RandomState(seed); mi = rs.choice(len(tr), n, replace=False)
        mem = tr.iloc[mi].reset_index(drop=True); non = ho.iloc[:n].reset_index(drop=True)
        ktr, kmem, knon = keyf(tr), keyf(mem), keyf(non)
        c_tr = ktr.value_counts(); in_tr = knon.isin(c_tr.index)
        q = float(in_tr.mean())
        dup_keys = knon[in_tr]
        enc = S.Encoder(tr, meta); E_tr = enc(tr); T = np.vstack([enc(mem), enc(non)]); y = np.r_[np.ones(n), np.zeros(n)]
        s = -NearestNeighbors(n_neighbors=1).fit(E_tr).kneighbors(T)[0][:, 0]       # Identity release: A1 distance score
        top = s.max(); tie_mem = float((s[y == 1] >= top - 1e-4).mean()); tie_non = float((s[y == 0] >= top - 1e-4).mean())
        # same three threshold rules as in R13
        neg = s[y == 0]; pos = s[y == 1]
        k = int(np.floor(0.01 * n)); strict_fpr_ok = [t for t in np.unique(neg)[::-1] if (neg >= t).mean() <= 0.01]
        tpr_strict = float((pos >= strict_fpr_ok[-1]).mean()) if strict_fpr_ok else 0.0
        rows.append(dict(dataset=meta["name"], seed=seed, n=n, n_cols=df.shape[1], n_train_rows=len(tr),
            q_dup_nonmember=q, q_tie_block=tie_non, member_in_tie_block=tie_mem,
            ceiling=min(1.0, 0.01 / q) if q > 0 else 1.0,
            tpr_interp=S._tpr_at(y, s, 0.01), tpr_randomised=S.tpr_at_randomized(y, s, 0.01)[0], tpr_strict=tpr_strict,
            n_dup_nonmembers=int(in_tr.sum()), n_distinct_dup_records=int(dup_keys.nunique()),
            mean_copies_in_train_of_dup=float(c_tr[dup_keys].mean()) if len(dup_keys) else 0.0,
            share_dup_with_more_than_one_train_copy=float((c_tr[dup_keys] > 1).mean()) if len(dup_keys) else 0.0,
            share_train_rows_with_a_twin_in_train=float((ktr.map(c_tr) > 1).mean()),
            share_members_also_in_nonmembers=float(kmem.isin(set(knon)).mean()),
            share_members_with_twin_in_train=float((kmem.map(c_tr) > 1).mean())))
        print(rows[-1]["dataset"], seed, f"q={q:.3f} tie={tie_non:.3f} ceil={rows[-1]['ceiling']:.3f} interp={rows[-1]['tpr_interp']:.3f} rand={rows[-1]['tpr_randomised']:.3f} strict={tpr_strict:.3f} twins_in_train={rows[-1]['share_train_rows_with_a_twin_in_train']:.3f}", flush=True)
pd.DataFrame(rows).to_csv("outputs/R14a_duplicates.csv", index=False)
