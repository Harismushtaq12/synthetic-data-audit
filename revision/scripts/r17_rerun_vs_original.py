"""R17: compare the Phase I re-run (new library versions) with the original executed notebook (values printed in its log).
Usage: python -I scripts/r17_rerun_vs_original.py <rerun_main_results.csv> <out_prefix>"""
import sys, numpy as np, pandas as pd
new = pd.read_csv(sys.argv[1]); old = pd.read_csv("data/phase1_original_runs_from_log.csv")
new = new.rename(columns={"util_ratio": "util", "mia_auc_max": "mia_auc_max", "mia_tpr1_max": "mia_tpr1_max", "dcr_share": "dcr"})
key = ["dataset", "generator", "seed"]
m = old.merge(new[key + ["util", "mia_auc_max", "mia_tpr1_max", "dcr", "pair" if "pair" in new else "shape"]].rename(columns=lambda c: c if c in key else c + "_new"), on=key, how="inner")
cols = {"util": "util_new", "mia_auc_max": "mia_auc_max_new", "mia_tpr1_max": "mia_tpr1_max_new", "dcr": "dcr_new"}
cell = m.groupby(["dataset", "generator"])[list(cols) + list(cols.values())].mean()
for a, b in cols.items(): cell[a + "_diff"] = cell[b] - cell[a]
cell.round(4).to_csv(sys.argv[2] + "_cells.csv")
summ = {}
for a, b in cols.items():
    d = cell[b] - cell[a]; summ[a] = dict(n_cells=len(cell), mean_diff=d.mean(), mean_abs_diff=d.abs().mean(), max_abs_diff=d.abs().max(), corr_cells=np.corrcoef(cell[a], cell[b])[0, 1],
        run_level_corr=np.corrcoef(m[a], m[b])[0, 1], run_level_mean_abs=(m[b] - m[a]).abs().mean())
S_ = pd.DataFrame(summ).T; S_.round(4).to_csv(sys.argv[2] + "_summary.csv"); print(S_.round(4).to_string()); print("runs matched:", len(m))
