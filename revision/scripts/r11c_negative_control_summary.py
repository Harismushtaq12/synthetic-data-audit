"""R11c: false-alarm rates in the negative control (CART and Gaussian copula trained on unused data). Input: R11b_negative_control.csv."""
import json, sys, numpy as np, pandas as pd
from scipy import stats
D = pd.read_csv("outputs/R11b_negative_control.csv"); rng = np.random.RandomState(5)
NS = {"Adult": 3, "Fraud": 3, "German": 5, "Pima": 5}; out = {}
# (1) single runs: share with own-permutation p < 0.05 and AUC above own null 95th percentile
single = D.groupby(["generator", "dataset"]).apply(lambda g: pd.Series(dict(runs=len(g), rej05=float((g.p_perm < 0.05).mean()), above_p95=float((g.auc > g.null_p95).mean()), mean_auc_minus_null=float((g.auc - g.null_mean).mean())))).reset_index()
tot = D.groupby("generator").apply(lambda g: pd.Series(dict(runs=len(g), rej05=float((g.p_perm < 0.05).mean())))).reset_index()
print(single.round(3).to_string(index=False)); print(tot.round(3).to_string(index=False))
# (2) pipeline: draw seed subsets of the real design size, per-dataset one-sided paired t-test of AUC against that run's null mean, Fisher over datasets
def fisher(ps): return stats.chi2.sf(-2 * np.sum(np.log(np.maximum(ps, 1e-300))), 2 * len(ps))
R = 4000; res = {}
for g, G in D.groupby("generator"):
    rej = {"t05": 0, "t01": 0, "z05": 0}; fs_t, fs_z = [], []
    for _ in range(R):
        pt, pz = [], []
        for ds, n in NS.items():
            S = G[G.dataset == ds]; i = rng.choice(len(S), n, replace=False); s = S.iloc[i]
            diff = (s.auc - s.null_mean).values
            pt.append(stats.t.sf(diff.mean() / (diff.std(ddof=1) / np.sqrt(n)), n - 1))
            pz.append(stats.norm.sf(diff.mean() / (np.sqrt((s.null_sd ** 2).sum()) / n)))
        fs_t.append(fisher(np.array(pt))); fs_z.append(fisher(np.array(pz)))
    fs_t, fs_z = np.array(fs_t), np.array(fs_z)
    res[g] = dict(t_pipeline_rej05=float((fs_t < 0.05).mean()), t_pipeline_rej01=float((fs_t < 0.01).mean()), perm_normal_pipeline_rej05=float((fs_z < 0.05).mean()), perm_normal_pipeline_rej01=float((fs_z < 0.01).mean()))
print(json.dumps(res, indent=1))
out = dict(single=single.to_dict("records"), total=tot.to_dict("records"), pipeline=res, n_runs={g: int(len(G)) for g, G in D.groupby("generator")})
json.dump(out, open("outputs/R11c.json", "w"), indent=1, default=float)
