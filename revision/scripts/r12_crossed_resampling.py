"""R12 (revision): crossed (dataset x mechanism) resampling and leave-one-out sensitivity.

Question (reviewer): the mechanism-clustered bootstrap ignores that all mechanisms share the same datasets and splits.
Here the run-level utility--leakage link is re-estimated with
  (a) a two-way bootstrap that resamples datasets AND mechanisms independently (a 'pigeonhole' bootstrap; cells keep their seeds),
  (b) the same, plus resampling of seeds inside each drawn cell,
  (c) leave-one-dataset-out, leave-one-mechanism-out and leave-one-cell-out (dataset, mechanism) estimates of rho.
Statistic: Spearman rho between the percentile rank (within dataset) of the utility ratio and of the strongest-attack AUC, over runs of
the synthetic mechanisms (as in the paper). Percentile ranks are recomputed inside every resample.
Then, for the dataset-level leakage test (r10), the set of mechanisms still significant at Holm 0.05 after dropping each dataset.

Run from inside revision/:  python scripts/r12_crossed_resampling.py
"""
import json, numpy as np, pandas as pd
from scipy import stats

rs = np.random.RandomState(12)
O = pd.read_csv("data/phase1_original_runs_from_log.csv")
H = pd.read_csv("../notebooks/phase2/outputs2/tables/X5_results.csv")
P1D = ["Adult", "German", "Fraud", "Pima"]; P2D = ["COMPAS", "Credit", "Bank", "Diabetes130"]
SYN1 = ["Independent", "GaussianCopula", "CART", "CTGAN", "TVAE", "DDPM", "MST (ε=1)"]
SYN2 = SYN1 + ["AR-Transformer"]
R1 = O[O.generator.isin(SYN1)].rename(columns={"util": "U", "mia_auc_max": "A", "generator": "mech"})[["dataset", "mech", "seed", "U", "A"]].reset_index(drop=True)
R2 = H[H.dataset.isin(P2D) & H.generator.isin(SYN2)].rename(columns={"util_ratio": "U", "mia_auc_max": "A", "generator": "mech"})[["dataset", "mech", "seed", "U", "A"]].reset_index(drop=True)


def rho_runs(df):
    """Spearman rho of within-dataset percentile ranks; each dataset block is ranked on its own (blocks may repeat in a bootstrap)."""
    rU = df.groupby("blk").U.rank(pct=True); rA = df.groupby("blk").A.rank(pct=True)
    if rU.nunique() < 2 or rA.nunique() < 2: return np.nan
    return stats.spearmanr(rU, rA)[0]


def with_blocks(df):
    d = df.copy(); d["blk"] = d.dataset; return d


def crossed_boot(df, B=5000, reseed=False):
    ds = sorted(df.dataset.unique()); ms = sorted(df.mech.unique()); cells = {(d, m): g for (d, m), g in df.groupby(["dataset", "mech"])}
    out = []
    for _ in range(B):
        dd = rs.choice(ds, len(ds), replace=True); mm = rs.choice(ms, len(ms), replace=True); parts = []
        for bi, d in enumerate(dd):
            for m in mm:
                g = cells[(d, m)]
                if reseed: g = g.iloc[rs.randint(0, len(g), len(g))]
                g = g.copy(); g["blk"] = f"{d}#{bi}"; parts.append(g)
        out.append(rho_runs(pd.concat(parts)))
    out = np.array(out); out = out[~np.isnan(out)]
    return np.percentile(out, [2.5, 97.5]), len(out)


def loo(df):
    base = rho_runs(with_blocks(df)); res = {"base": base, "drop_dataset": {}, "drop_mech": {}}
    for d in sorted(df.dataset.unique()): res["drop_dataset"][d] = rho_runs(with_blocks(df[df.dataset != d]))
    for m in sorted(df.mech.unique()): res["drop_mech"][m] = rho_runs(with_blocks(df[df.mech != m]))
    cell = [rho_runs(with_blocks(df[(df.dataset != d) & (df.mech != m)])) for d in df.dataset.unique() for m in df.mech.unique()]
    res["drop_cell_min"], res["drop_cell_max"] = float(np.nanmin(cell)), float(np.nanmax(cell))
    return res


OUT = {}
for tag, df in [("phase1", R1), ("heldout", R2)]:
    b = with_blocks(df); rho = rho_runs(b)
    # ordinary run bootstrap and mechanism-cluster bootstrap, for comparison
    rr = []
    for _ in range(5000):
        s = b.iloc[rs.randint(0, len(b), len(b))]; v = rho_runs(s)
        if not np.isnan(v): rr.append(v)
    ci_run = np.percentile(rr, [2.5, 97.5])
    ci_a, na = crossed_boot(df, reseed=False); ci_b, nb = crossed_boot(df, reseed=True)
    # one-way bootstraps: datasets only, mechanisms only
    def oneway(by):
        keys = sorted(df[by].unique()); out = []
        for _ in range(5000):
            pick = rs.choice(keys, len(keys), replace=True); parts = []
            for i, k in enumerate(pick):
                g = df[df[by] == k].copy(); g["blk"] = g.dataset + ("" if by == "mech" else f"#{i}"); parts.append(g)
            v = rho_runs(pd.concat(parts)); out.append(v)
        return np.nanpercentile(out, [2.5, 97.5])
    L = loo(df)
    OUT[tag] = dict(runs=len(df), rho=rho, ci_run_bootstrap=list(ci_run), ci_mechanism_cluster=list(oneway("mech")), ci_dataset_cluster=list(oneway("dataset")),
                    ci_crossed=list(ci_a), ci_crossed_with_seed_resampling=list(ci_b), leave_one_out=L)
    print(tag, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, (list, np.ndarray)) else (round(v, 3) if isinstance(v, float) else v)) for k, v in OUT[tag].items() if k != "leave_one_out"}))
    print("  drop dataset:", {k: round(v, 2) for k, v in L["drop_dataset"].items()}, "\n  drop mechanism:", {k: round(v, 2) for k, v in L["drop_mech"].items()},
          f"\n  drop one dataset and one mechanism: {L['drop_cell_min']:.2f} to {L['drop_cell_max']:.2f}")

# ---- leave-one-dataset-out for the dataset-level leakage test (uses outputs of r10)
C = pd.read_csv("outputs/R10_cells.csv")


def fisher(ps): return stats.chi2.sf(-2 * np.sum(np.log(np.maximum(ps, 1e-300))), 2 * len(ps))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


rows = []
for ph, mechs in [("I", SYN1), ("II", SYN2)]:
    cp = C[C.phase == ph]; dsets = sorted(cp.dataset.unique())
    for drop in [None] + dsets:
        use = [d for d in dsets if d != drop]
        fp = [fisher(cp[(cp.mechanism == m) & cp.dataset.isin(use)].p_t_paired.values) for m in mechs]
        hp = holm(fp); sig = [m for m, h in zip(mechs, hp) if h < 0.05]
        rows.append(dict(phase=ph, dropped_dataset=drop or "none", n_significant=len(sig), significant=", ".join(sig)))
LOO = pd.DataFrame(rows); LOO.to_csv("outputs/R12_leave_one_dataset_out.csv", index=False); print(LOO.to_string(index=False))
# leave-one-mechanism-out only changes the Holm multiplier (m-1 instead of m): significant set can only grow
json.dump(OUT, open("outputs/R12.json", "w"), indent=1, default=float)

# ---- claim C5: fidelity (pair trends) against strongest-attack AUC, same resampling schemes
R1f = O[O.generator.isin(SYN1)].rename(columns={"pair": "U", "mia_auc_max": "A", "generator": "mech"})[["dataset", "mech", "seed", "U", "A"]].reset_index(drop=True)
R2f = H[H.dataset.isin(P2D) & H.generator.isin(SYN2)].rename(columns={"pair": "U", "mia_auc_max": "A", "generator": "mech"})[["dataset", "mech", "seed", "U", "A"]].reset_index(drop=True)
C5 = {}
for tag, df in [("phase1", R1f), ("heldout", R2f)]:
    b = with_blocks(df); rho = rho_runs(b); rr = []
    for _ in range(5000):
        v = rho_runs(b.iloc[rs.randint(0, len(b), len(b))])
        if not np.isnan(v): rr.append(v)
    ci_c, _ = crossed_boot(df, B=3000, reseed=False); L = loo(df)
    C5[tag] = dict(rho=rho, ci_run=list(np.percentile(rr, [2.5, 97.5])), ci_crossed=list(ci_c), drop_dataset={k: round(v, 2) for k, v in L["drop_dataset"].items()}, drop_mech={k: round(v, 2) for k, v in L["drop_mech"].items()})
    print("C5", tag, json.dumps(C5[tag], default=float))
OUT["C5_fidelity_vs_attack"] = C5
json.dump(OUT, open("outputs/R12.json", "w"), indent=1, default=float)
