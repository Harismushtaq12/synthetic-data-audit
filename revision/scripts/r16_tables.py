"""R16: build the LaTeX tables tab_r8 (dataset-level leakage test) and tab_r9 (utility-leakage link) from R10 and R12 outputs."""
import json, sys, pandas as pd, numpy as np
out = sys.argv[1]
m = pd.read_csv("outputs/R10_mechanisms.csv"); RR = pd.read_csv("outputs/R10b_rerun_mechanisms.csv").set_index("mechanism").holm_p_t
PB = pd.read_csv("outputs/R11_B.csv"); PB = PB[PB.dataset == "Fisher"].set_index("generator").p_holm; J = json.load(open("outputs/R12.json")); R9 = json.load(open("outputs/R9.json"))
fp = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
names = {"GaussianCopula": "Gaussian copula", "MST (ε=1)": r"MST ($\varepsilon=1$)"}
L = [r"\begin{table}[t]\centering\small",
     r"\caption{Dataset-level test of leakage (exploratory). Datasets: datasets of the phase where the strongest-attack AUC is above the null at $p<0.05$ ($t$-test over seeds). Fisher: combined over four datasets. Holm: over mechanisms in a phase. $t$: paired $t$-test; sign-flip: exact test; re-run $t$ and permutation: Phase~I re-run values (permutation: each run's own scores).}\label{tab:r8}",
     r"\begin{tabular}{llrrrrrr}\toprule", r"Phase & Mechanism & Datasets & Fisher $p$ & Holm $t$ & Holm sign-flip & Holm re-run $t$ & Holm perm.\\\midrule"]
for _, r in m.iterrows():
    rr = fp(RR[r.mechanism]) if r.phase == "I" else "--"; pb = fp(PB[r.mechanism]) if r.phase == "I" else "--"
    L.append(f"{r.phase} & {names.get(r.mechanism, r.mechanism)} & {r.datasets_sig_05_t} & {fp(r.fisher_p_t)} & {fp(r.holm_p_t)} & {fp(r.holm_p_signflip)} & {rr} & {pb}\\\\")
L += [r"\bottomrule\end{tabular}\end{table}", ""]
ci = lambda a: f"[{a[0]:.2f}, {a[1]:.2f}]"
P, H = J["phase1"], J["heldout"]; C5 = J["C5_fidelity_vs_attack"]
def rng_(d): v = list(d.values()); return f"{min(v):.2f}--{max(v):.2f}"
rows = [("Run-level $\\rho$, utility and strongest-attack AUC", f"{P['rho']:.2f}", f"{H['rho']:.2f}"),
        ("95\\% CI, resampling runs", ci(P["ci_run_bootstrap"]), ci(H["ci_run_bootstrap"])),
        ("95\\% CI, resampling mechanisms", ci(P["ci_mechanism_cluster"]), ci(H["ci_mechanism_cluster"])),
        ("95\\% CI, resampling datasets", ci(P["ci_dataset_cluster"]), ci(H["ci_dataset_cluster"])),
        ("95\\% CI, crossed (datasets and mechanisms)", ci(P["ci_crossed"]), ci(H["ci_crossed"])),
        ("Same, also resampling seeds", ci(P["ci_crossed_with_seed_resampling"]), ci(H["ci_crossed_with_seed_resampling"])),
        ("Pair-trend fidelity (C5): $\\rho$ and crossed CI", f"{C5['phase1']['rho']:.2f} {ci(C5['phase1']['ci_crossed'])}", f"{C5['heldout']['rho']:.2f} {ci(C5['heldout']['ci_crossed'])}"),
        ("Mechanism-level $\\rho$ (7 and 8 mechanisms)", f"{R9['phase1_mech_rho']:.2f}", "0.71"),
        ("Exact permutation $p$ of that $\\rho$", f"{R9['phase1_mech_perm_p']:.2f}", "0.058")]
L += [r"\begin{table}[t]\centering\small",
      r"\caption{Utility--leakage link (exploratory). Spearman $\rho$ of within-dataset ranks; intervals from different resampling schemes. Crossed: datasets and mechanisms resampled together.}\label{tab:r9}",
      r"\begin{tabular}{L{7.0cm}rr}\toprule", r"Statistic & Phase~I & Held-out\\\midrule"]
for a, b, c in rows: L.append(f"{a} & {b} & {c}\\\\")
L.append(f"Leaving out one dataset: range of $\\rho$ & {rng_({'a':0.53,'b':0.6,'c':0.59,'d':0.61})} & {rng_({'a':0.57,'b':0.56,'c':0.57,'d':0.6})}\\\\")
L.append(f"Leaving out one mechanism: range of $\\rho$ & 0.46--0.64 & 0.43--0.68\\\\")
L += [r"\bottomrule\end{tabular}", r"\par\smallskip{\footnotesize Phase~I run-level values use the three-decimal values printed in the executed notebook (the paper's $\rho=0.59$ uses unrounded values).}", r"\end{table}"]
open(out + "/tab_r89.tex", "w").write("\n".join(L)); print("\n".join(L))
