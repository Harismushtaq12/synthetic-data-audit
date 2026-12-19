"""R10 (revision): dataset as the inferential unit, computed from the real per-run observations.

Earlier version (r8_dataset_level.py) used the Phase I cell means and the confidence intervals printed in the executed notebook.
Here Phase I uses the 144 per-run lines that the executed Phase I notebook printed (data/phase1_original_runs_from_log.csv;
strongest-attack AUC to three decimals), and Phase II uses the run-level table X5_results.csv.

For each phase, mechanism g and dataset d with n_d seeds:
  d_i  = (strongest-attack AUC of seed i) - (permutation-null mean of the same dataset and seed)      [paired test]
  p_t  = one-sided one-sample t-test of d_i > 0
  p_sf = exact one-sided sign-flip test of d_i > 0 (smallest possible p is 2^-n_d: 0.125 for three seeds)
Then Fisher's method over the four datasets of the phase, and Holm over the mechanisms of the phase.
Monte Carlo error of the null mean (500 label shuffles per split) is reported next to the seed standard deviation.

Run from inside revision/:  python scripts/r10_dataset_level_runs.py
"""
import itertools, numpy as np, pandas as pd
from scipy import stats

NULL = pd.read_csv("outputs/null_controls_all.csv")[["dataset", "seed", "null_auc_mean_max", "null_auc_p95_max"]]
O = pd.read_csv("data/phase1_original_runs_from_log.csv")
H = pd.read_csv("../notebooks/phase2/outputs2/tables/X5_results.csv")
P1D = ["Adult", "German", "Fraud", "Pima"]; P2D = ["COMPAS", "Credit", "Bank", "Diabetes130"]
SYN1 = ["Independent", "GaussianCopula", "CART", "CTGAN", "TVAE", "DDPM", "MST (ε=1)"]
SYN2 = SYN1 + ["AR-Transformer"]
H = H[H.dataset.isin(P2D)][["dataset", "seed", "generator", "mia_auc_max"]].rename(columns={"mia_auc_max": "auc"})
O = O.rename(columns={"mia_auc_max": "auc"})[["dataset", "seed", "generator", "auc"]]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def signflip_p(d):
    """exact one-sided sign-flip p-value for mean(d) > 0"""
    d = np.asarray(d, float); n = len(d); obs = d.mean(); cnt = 0
    for s in itertools.product([1, -1], repeat=n):
        cnt += (np.dot(s, d) / n) >= obs - 1e-15
    return cnt / 2 ** n


def fisher(ps):
    ps = np.maximum(np.asarray(ps, float), 1e-300)
    return stats.chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps))


def run_phase(phase, df, datasets, mechs):
    cell_rows, mech_rows = [], []
    for g in mechs:
        pt, ps = [], []
        for d in datasets:
            s = df[(df.dataset == d) & (df.generator == g)].merge(NULL, on=["dataset", "seed"])
            x = s.auc.values; m0 = s.null_auc_mean_max.values; diff = x - m0; n = len(diff)
            t = diff.mean() / (diff.std(ddof=1) / np.sqrt(n)); p_t = stats.t.sf(t, n - 1); p_sf = signflip_p(diff)
            # unpaired variant: pooled null mean of the dataset (what the first re-analysis did)
            mu = NULL[NULL.dataset == d].null_auc_mean_max.mean()
            p_u = stats.t.sf((x.mean() - mu) / (x.std(ddof=1) / np.sqrt(n)), n - 1)
            pt.append(p_t); ps.append(p_sf)
            cell_rows.append(dict(phase=phase, mechanism=g, dataset=d, n_seeds=n, mean_auc=x.mean(), sd_auc=x.std(ddof=1), null_mean=m0.mean(),
                                  mean_excess=diff.mean(), t=t, p_t_paired=p_t, p_t_unpaired=p_u, p_signflip=p_sf))
        mech_rows.append(dict(phase=phase, mechanism=g, datasets_sig_05_t=int(np.sum(np.array(pt) < 0.05)), fisher_p_t=fisher(pt),
                              datasets_sig_05_signflip=int(np.sum(np.array(ps) < 0.05)), fisher_p_signflip=fisher(ps)))
    M = pd.DataFrame(mech_rows); M["holm_p_t"] = holm(M.fisher_p_t); M["holm_p_signflip"] = holm(M.fisher_p_signflip)
    return pd.DataFrame(cell_rows), M


C1, M1 = run_phase("I", O, P1D, SYN1)
C2, M2 = run_phase("II", H, P2D, SYN2)
CELLS = pd.concat([C1, C2]); MECH = pd.concat([M1, M2])
CELLS.to_csv("outputs/R10_cells.csv", index=False); MECH.to_csv("outputs/R10_mechanisms.csv", index=False)

# Monte Carlo error of the permutation null mean vs seed spread
sd_null = ((NULL.null_auc_p95_max - NULL.null_auc_mean_max) / 1.645)
print(f"Typical SD of one permuted statistic: {sd_null.mean():.4f}; Monte Carlo SE of a 500-shuffle null mean: {(sd_null / np.sqrt(500)).mean():.5f}")
print(f"Median seed SD of the strongest-attack AUC over all cells: {CELLS.sd_auc.median():.4f}")

old = pd.read_csv("outputs/R8_dataset_level_calibrated.csv")
cmp = MECH.merge(old, on=["phase", "mechanism"], suffixes=("", "_old"))
pd.set_option("display.width", 250)
print(cmp[["phase", "mechanism", "datasets_sig_05_t", "datasets_sig_05", "fisher_p_t", "fisher_p", "holm_p_t", "holm_p", "fisher_p_signflip", "holm_p_signflip"]].round(5).to_string(index=False))
print("\nMax abs difference in Holm p (new vs earlier cell-mean version):", float(np.abs(cmp.holm_p_t - cmp.holm_p).max()))
print("Verdict changes at Holm 0.05:", [(r.phase, r.mechanism) for r in cmp.itertuples() if (r.holm_p_t < .05) != (r.holm_p < .05)])
print("Verdict changes with sign-flip tests:", [(r.phase, r.mechanism) for r in cmp.itertuples() if (r.holm_p_signflip < .05) != (r.holm_p < .05)])
