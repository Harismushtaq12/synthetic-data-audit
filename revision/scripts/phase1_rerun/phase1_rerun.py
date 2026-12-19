import gc, psutil
import os, sys, time, json, hashlib, platform, warnings, io, zipfile, urllib.request, itertools, math, logging, datetime
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
for _n in ["codecarbon", "sdv", "rdt", "SingleTableSynthesizer", "copulas", "matplotlib", "snsynth", "mbi"]:
    logging.getLogger(_n).setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import torch
import sklearn, sdv, anonymeter, codecarbon, snsynth
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder, QuantileTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score, roc_curve

torch.set_num_threads(2)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 4)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "axes.titleweight": "bold"})

QUICK = os.environ.get("QUICK", "0") == "1"          # QUICK=1 is only used for debugging; the delivered run is QUICK=0
OUT = "outputs"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"; SYN = f"{OUT}/synthetic_samples"
for d in (OUT, FIG, TAB, SYN): os.makedirs(d, exist_ok=True)

CFG = dict(
    seeds_large=[0, 1, 2] if not QUICK else [0],        # Adult, Credit-card fraud
    seeds_small=[0, 1, 2, 3, 4] if not QUICK else [0],  # German credit, Pima diabetes
    ctgan_epochs=300 if not QUICK else 5,               # SDV default
    tvae_epochs=300 if not QUICK else 5,                # SDV default
    ddpm_steps=5000 if not QUICK else 200,
    mst_eps_main=1.0,
    dp_eps_grid=[0.1, 0.3, 1.0, 3.0, 10.0, 100.0] if not QUICK else [1.0],
    kanon_k_main=10,
    anon_attacks=500,
    n_cap_train=5000,
)
T_START = time.time()
print("Run started:", datetime.datetime.now().isoformat(timespec="seconds"), "| QUICK mode:", QUICK)
print("Python", platform.python_version(), "|", platform.platform())
print("CPU cores:", os.cpu_count(), "| torch threads:", torch.get_num_threads(), "| CUDA:", torch.cuda.is_available())
for m in [np, pd, sklearn, torch, sdv, anonymeter, codecarbon, matplotlib, sns]:
    print(f"  {m.__name__:<12} {getattr(m, '__version__', '?')}")
print("  snsynth     ", getattr(snsynth, "__version__", "1.0.8"))
print(json.dumps(CFG, indent=1))

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); import random; random.seed(s)

BASE = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
FILES = {"adult": "adult-all.csv", "german": "german.csv", "pima": "pima-indians-diabetes.csv", "fraud": "creditcard.csv.zip"}
RAW = "data_raw"; os.makedirs(RAW, exist_ok=True)
hashes = {}
for k, f in FILES.items():
    p = f"{RAW}/{f}"
    if not os.path.exists(p):
        urllib.request.urlretrieve(BASE + f, p)
    hashes[k] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"{k:<7} {f:<28} {os.path.getsize(p)/1e6:8.2f} MB  sha256={hashes[k][:16]}…")

def load_adult():
    cols = ["age","workclass","fnlwgt","education","education_num","marital_status","occupation","relationship",
            "race","sex","capital_gain","capital_loss","hours_per_week","native_country","income"]
    df = pd.read_csv(f"{RAW}/adult-all.csv", header=None, names=cols, na_values="?", skipinitialspace=True).dropna()
    df = df.drop(columns=["fnlwgt", "education_num"])  # sampling weight; duplicate of `education`
    df["income"] = df["income"].str.replace(".", "", regex=False)
    meta = dict(name="Adult", target="income", pos=">50K",
                num=["age","capital_gain","capital_loss","hours_per_week"],
                sensitive={"sex": lambda d: d["sex"] == "Female", "race": lambda d: d["race"] != "White"},
                qi=["age","sex","race","marital_status","education","native_country"])
    return df.reset_index(drop=True), meta

def load_german():
    cols = ["checking","duration","credit_history","purpose","amount","savings","employment","installment_rate",
            "personal_status","other_debtors","residence_since","property","age","other_plans","housing",
            "n_credits","job","n_liable","telephone","foreign_worker","risk"]
    df = pd.read_csv(f"{RAW}/german.csv", header=None, names=cols)
    df["sex"] = np.where(df["personal_status"].isin(["A92", "A95"]), "female", "male")
    df = df.drop(columns=["personal_status"])
    df["risk"] = df["risk"].map({1: "good", 2: "bad"})
    meta = dict(name="German", target="risk", pos="bad",
                num=["duration","amount","installment_rate","residence_since","age","n_credits","n_liable"],
                sensitive={"sex": lambda d: d["sex"] == "female", "age<=25": lambda d: d["age"] <= 25},
                qi=["age","sex","job","housing","foreign_worker","employment"])
    return df, meta

def load_fraud(seed=2024):
    with zipfile.ZipFile(f"{RAW}/creditcard.csv.zip") as z:
        df = pd.read_csv(z.open("creditcard.csv"), header=None,
                         names=["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"])
    df = df.drop(columns=["Time"])
    fraud = df[df.Class == 1]; normal = df[df.Class == 0].sample(10000 - len(fraud), random_state=seed)
    df = pd.concat([fraud, normal]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["Class"] = df["Class"].map({0: "normal", 1: "fraud"})
    meta = dict(name="Fraud", target="Class", pos="fraud", num=[c for c in df.columns if c != "Class"],
                sensitive={}, qi=["Amount","V1","V2","V3","V4","V5"])
    return df, meta

def load_pima():
    cols = ["pregnancies","glucose","blood_pressure","skin_thickness","insulin","bmi","dpf","age","outcome"]
    df = pd.read_csv(f"{RAW}/pima-indians-diabetes.csv", header=None, names=cols)
    df["outcome"] = df["outcome"].map({0: "neg", 1: "pos"})
    meta = dict(name="Pima", target="outcome", pos="pos", num=cols[:-1],
                sensitive={"age<30": lambda d: d["age"] < 30}, qi=["age","pregnancies","bmi","blood_pressure"])
    return df, meta

DATA = {}
for k, fn in [("adult", load_adult), ("german", load_german), ("fraud", load_fraud), ("pima", load_pima)]:
    df, meta = fn()
    meta["cat"] = [c for c in df.columns if c not in meta["num"]]
    for c in meta["cat"]: df[c] = df[c].astype(str)
    for c in meta["num"]: df[c] = df[c].astype(float)
    meta["int_cols"] = [c for c in meta["num"] if np.allclose(df[c], df[c].round())]
    meta["key"] = k
    meta["seeds"] = CFG["seeds_small"] if len(df) < 2000 else CFG["seeds_large"]
    DATA[k] = (df, meta)

summary = pd.DataFrame([{ "dataset": m["name"], "rows": len(d), "numeric cols": len(m["num"]), "categorical cols": len(m["cat"]) - 1,
    "positive rate": (d[m["target"]] == m["pos"]).mean(), "protected": ", ".join(m["sensitive"]) or "—",
    "seeds": len(m["seeds"]), "sha256": hashes[k][:12]} for k, (d, m) in DATA.items()])
summary.to_csv(f"{TAB}/T0_datasets.csv", index=False)


def make_split(key, seed):
    df, meta = DATA[key]
    if key == "adult":
        idx = np.random.RandomState(seed).permutation(len(df))
        tr, ho, te = df.iloc[idx[:5000]], df.iloc[idx[5000:10000]], df.iloc[idx[10000:15000]]
    else:  # 40 / 40 / 20, stratified; train and holdout are the same size so DCR and MIA are unbiased
        tr, rest = train_test_split(df, train_size=0.4, stratify=df[meta["target"]], random_state=seed)
        ho, te = train_test_split(rest, train_size=2 / 3, stratify=rest[meta["target"]], random_state=seed)
    return tr.reset_index(drop=True), ho.reset_index(drop=True), te.reset_index(drop=True)



from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
from snsynth import Synthesizer as SNSynth

def _postprocess(syn, train, meta):
    syn = syn[train.columns].copy()
    for c in meta["num"]:
        syn[c] = pd.to_numeric(syn[c], errors="coerce").astype(float)
        syn[c] = syn[c].fillna(train[c].median()).clip(train[c].min(), train[c].max())
        if c in meta["int_cols"]: syn[c] = syn[c].round()
    for c in meta["cat"]:
        syn[c] = syn[c].astype(str)
    return syn.reset_index(drop=True)

def _sdv_meta(train, meta):
    md = Metadata.detect_from_dataframes({"table": train})   # SDV 2.x API
    for c in meta["num"]: md.update_column(column_name=c, table_name="table", sdtype="numerical")
    for c in meta["cat"]: md.update_column(column_name=c, table_name="table", sdtype="categorical")
    return md

def _sdv_fit_sample(S, train, meta, n, **kw):
    s = S(_sdv_meta(train, meta), **kw); s.fit({"table": train}); return s.sample(n or len(train))["table"]

def gen_identity(train, meta, seed): return train.copy()

def gen_independent(train, meta, seed):
    rs = np.random.RandomState(seed)
    return pd.DataFrame({c: train[c].values[rs.randint(0, len(train), len(train))] for c in train.columns})

def gen_gc(train, meta, seed, n=None):
    set_seed(seed); return _sdv_fit_sample(GaussianCopulaSynthesizer, train, meta, n)

def gen_ctgan(train, meta, seed, n=None):
    set_seed(seed); return _sdv_fit_sample(CTGANSynthesizer, train, meta, n, epochs=CFG["ctgan_epochs"], enable_gpu=False)

def gen_tvae(train, meta, seed, n=None):
    set_seed(seed); return _sdv_fit_sample(TVAESynthesizer, train, meta, n, epochs=CFG["tvae_epochs"], enable_gpu=False)

def gen_cart(train, meta, seed, n=None, min_leaf=5):
    """synthpop-style sequential CART: x1 ~ bootstrap; x_j | x_<j ~ donor values from the matching CART leaf."""
    rs = np.random.RandomState(seed); n = n or len(train)
    cols = list(train.columns)
    enc = {c: {v: i for i, v in enumerate(sorted(train[c].unique()))} for c in meta["cat"]}
    X = pd.DataFrame({c: (train[c].map(enc[c]) if c in enc else train[c]).astype(float) for c in cols})
    S = pd.DataFrame(index=range(n), columns=cols, dtype=float)
    S[cols[0]] = X[cols[0]].values[rs.randint(0, len(X), n)]
    for j in range(1, len(cols)):
        c, prev = cols[j], cols[:j]
        T = (DecisionTreeClassifier if c in enc else DecisionTreeRegressor)(min_samples_leaf=min_leaf, random_state=seed)
        T.fit(X[prev].values, X[c].values)
        leaf_tr, leaf_sy = T.apply(X[prev].values), T.apply(S[prev].values.astype(float))
        donors = pd.Series(X[c].values).groupby(leaf_tr).apply(np.array).to_dict()
        S[c] = [donors[l][rs.randint(len(donors[l]))] for l in leaf_sy]
    inv = {c: {i: v for v, i in m.items()} for c, m in enc.items()}
    for c in enc: S[c] = S[c].astype(int).map(inv[c])
    return S

import concurrent.futures, multiprocessing
def run_isolated(fn, *args):
    """Run fn in a forked child process. private-pgm (used by MST) keeps ~1.5–2 GB per fit that is never returned
    to the OS; isolating each fit keeps the notebook inside its memory budget."""
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork")) as ex:
        return ex.submit(fn, *args).result()

def _mst_core(train, cat, num, key, seed, eps, n):
    from snsynth.transform import TableTransformer, BinTransformer, LabelTransformer
    set_seed(seed); full = DATA[key][0]
    tt = TableTransformer([BinTransformer(bins=20, lower=float(full[c].min()), upper=float(full[c].max())) if c in num
                           else LabelTransformer(nullable=False) for c in train.columns])  # no null slot: data has no missing values
    s = SNSynth.create("mst", epsilon=float(eps), verbose=False)
    s.fit(train, transformer=tt, preprocessor_eps=0.0, categorical_columns=cat, continuous_columns=num)
    out = s.sample(n); rs = np.random.RandomState(seed)
    for c in num:  # decode each bin uniformly within its range instead of returning the bin midpoint (post-processing: no privacy cost)
        w = (float(full[c].max()) - float(full[c].min())) / 20
        out[c] = np.clip(out[c].astype(float) + rs.uniform(-w / 2, w / 2, len(out)), full[c].min(), full[c].max())
    return out

def gen_mst(train, meta, seed, eps=None, n=None):
    """MST with the full ε budget spent on measurements. Column domains (numeric bounds, category lists) are treated as
    public schema knowledge, taken from the full public dataset, as in the NIST DP synthetic-data challenges."""
    return run_isolated(_mst_core, train, meta["cat"], meta["num"], meta["key"], seed, float(eps or CFG["mst_eps_main"]), n or len(train))

def gen_kanon(train, meta, seed, k=None):
    """Mondrian k-anonymity (LeFevre et al., 2006) over the quasi-identifiers with local recoding:
    numeric QI -> partition median, categorical QI -> partition mode. Non-QI attributes are released unchanged."""
    k = k or CFG["kanon_k_main"]; qi = meta["qi"]; df = train.copy()
    Z = pd.DataFrame(index=df.index)
    for c in qi:
        if c in meta["cat"]:
            order = df[c].value_counts().index; Z[c] = df[c].map({v: i for i, v in enumerate(order)}).astype(float)
        else: Z[c] = df[c].astype(float)
    span = (Z.max() - Z.min()).replace(0, 1)
    parts, stack = [], [df.index.values]
    while stack:
        idx = stack.pop(); sub = Z.loc[idx]; split = False
        for c in ((sub.max() - sub.min()) / span).sort_values(ascending=False).index:
            med = sub[c].median(); L, R = idx[sub[c].values <= med], idx[sub[c].values > med]
            if len(L) < k or len(R) < k:
                L, R = idx[sub[c].values < med], idx[sub[c].values >= med]
            if len(L) >= k and len(R) >= k:
                stack += [L, R]; split = True; break
        if not split: parts.append(idx)
    out = df.copy()
    for idx in parts:
        for c in qi:
            out.loc[idx, c] = df.loc[idx, c].mode().iloc[0] if c in meta["cat"] else df.loc[idx, c].median()
    out.attrs["n_classes"] = len(parts)
    return out

class TabDDPM(torch.nn.Module):
    def __init__(self, d, h=512, T=1000):
        super().__init__(); self.T = T
        self.temb = torch.nn.Sequential(torch.nn.Linear(128, h), torch.nn.SiLU(), torch.nn.Linear(h, h))
        self.inp = torch.nn.Linear(d, h)
        self.net = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, h),
                                       torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, d))
        b = torch.linspace(1e-4, 0.02, T); a = 1 - b
        self.register_buffer("beta", b); self.register_buffer("abar", torch.cumprod(a, 0)); self.register_buffer("alpha", a)
    def emb(self, t):
        f = torch.exp(-math.log(10000) * torch.arange(64) / 64); x = t[:, None].float() * f[None]
        return torch.cat([torch.sin(x), torch.cos(x)], 1)
    def forward(self, x, t): return self.net(self.inp(x) + self.temb(self.emb(t)))

def gen_ddpm(train, meta, seed, n=None):
    set_seed(seed); n = n or len(train)
    num, cat = meta["num"], meta["cat"]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(train)), random_state=seed)
    Xn = qt.fit_transform(train[num].values) if num else np.zeros((len(train), 0))
    oh = OneHotEncoder(sparse_output=False, handle_unknown="ignore"); Xc = oh.fit_transform(train[cat]) * 2 - 1
    X = torch.tensor(np.hstack([Xn, Xc]), dtype=torch.float32); d = X.shape[1]
    m = TabDDPM(d); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["ddpm_steps"])
    bs = min(512, len(X))
    for step in range(CFG["ddpm_steps"]):
        xb = X[torch.randint(0, len(X), (bs,))]; t = torch.randint(0, m.T, (bs,)); e = torch.randn_like(xb)
        ab = m.abar[t][:, None]; loss = ((m(ab.sqrt() * xb + (1 - ab).sqrt() * e, t) - e) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    with torch.no_grad():  # deterministic DDIM sampler (Song et al., 2021) with 100 of the 1000 training steps
        x = torch.randn(n, d); ts = list(range(m.T - 1, -1, -10))
        for i, t in enumerate(ts):
            ab = m.abar[t]; ab_prev = m.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            eps = m(x, torch.full((n,), t)); x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-6, 6)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    x = x.numpy(); out = pd.DataFrame()
    if num: out[num] = qt.inverse_transform(np.clip(x[:, :len(num)], -5.2, 5.2))
    pos = len(num)
    for c, cats in zip(cat, oh.categories_):
        out[c] = np.array(cats)[x[:, pos:pos + len(cats)].argmax(1)]; pos += len(cats)
    return out

GENERATORS = {"Identity": gen_identity, "Independent": gen_independent, "GaussianCopula": gen_gc, "CART": gen_cart,
              "CTGAN": gen_ctgan, "TVAE": gen_tvae, "DDPM": gen_ddpm, "MST (ε=1)": gen_mst, "k-anon (k=10)": gen_kanon}
FAMILY = {"Identity": "reference", "Independent": "reference", "GaussianCopula": "statistical", "CART": "trees",
          "CTGAN": "deep", "TVAE": "deep", "DDPM": "deep", "MST (ε=1)": "DP", "k-anon (k=10)": "anonymisation"}
MAINSTREAM = ["GaussianCopula", "CART", "CTGAN", "TVAE", "DDPM"]
GEN_ORDER = list(GENERATORS)
PALETTE = dict(zip(GEN_ORDER, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]))
print(f"{len(GENERATORS)} release mechanisms registered:", ", ".join(GENERATORS))

class Encoder:
    """Mixed-type encoder for distance-based metrics: numerics min-max scaled on train; categoricals one-hot/√2
    (so a category mismatch contributes distance 1, the same as the full numeric range)."""
    def __init__(self, train, meta):
        self.num, self.cat = meta["num"], meta["cat"]
        self.lo = train[self.num].min(); self.rng = (train[self.num].max() - self.lo).replace(0, 1)
        self.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[self.cat])
    def __call__(self, df):
        return np.hstack([((df[self.num] - self.lo) / self.rng).values, self.oh.transform(df[self.cat]) / np.sqrt(2)]).astype(np.float32)

def _bins(real_col, k=10):
    e = np.unique(np.quantile(real_col, np.linspace(0, 1, k + 1))); e[0], e[-1] = -np.inf, np.inf; return e

def _discretize(real, syn, meta):
    R, S = pd.DataFrame(index=real.index), pd.DataFrame(index=syn.index)
    for c in real.columns:
        if c in meta["num"]:
            e = _bins(real[c]); R[c] = np.digitize(real[c], e[1:-1]); S[c] = np.digitize(syn[c], e[1:-1])
        else: R[c], S[c] = real[c].astype(str), syn[c].astype(str)
    return R, S

def _cramers_v(a, b):
    ct = pd.crosstab(a, b).values
    if min(ct.shape) < 2: return 0.0
    chi2 = stats.chi2_contingency(ct, correction=False)[0]; n = ct.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))

def fidelity(real, syn, meta, rs=0, holdout=None):
    shape = [1 - stats.ks_2samp(real[c], syn[c]).statistic if c in meta["num"] else
             1 - 0.5 * (real[c].value_counts(normalize=True).subtract(syn[c].value_counts(normalize=True), fill_value=0).abs().sum())
             for c in real.columns]
    R, S = _discretize(real, syn, meta); cols = list(real.columns)
    pairs = list(itertools.combinations(cols, 2))
    if len(pairs) > 200: pairs = [pairs[i] for i in np.random.RandomState(rs).choice(len(pairs), 200, replace=False)]
    tvd, vr, vs = [], [], []
    for a, b in pairs:
        pr = R.groupby([a, b]).size() / len(R); ps = S.groupby([a, b]).size() / len(S)
        tvd.append(0.5 * pr.subtract(ps, fill_value=0).abs().sum())
        vr.append(_cramers_v(R[a], R[b])); vs.append(_cramers_v(S[a], S[b]))
    assoc = float(np.corrcoef(vr, vs)[0, 1]) if np.std(vs) > 0 else 0.0
    # classifier two-sample test
    # the detector sees real HOLDOUT rows (never used by the generator), so exact copies of training rows cannot create twin artefacts
    ref_real = holdout if holdout is not None else real
    Z = pd.concat([ref_real.assign(_y=0), syn.assign(_y=1)], ignore_index=True)
    pre = ColumnTransformer([("n", "passthrough", meta["num"]), ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), meta["cat"])])
    clf = make_pipeline(pre, HistGradientBoostingClassifier(max_iter=150, random_state=rs))
    p = cross_val_predict(clf, Z.drop(columns="_y"), Z["_y"], cv=StratifiedKFold(3, shuffle=True, random_state=rs), method="predict_proba")[:, 1]
    det = roc_auc_score(Z["_y"], p)
    return dict(shape=float(np.mean(shape)), pair=float(1 - np.mean(tvd)), assoc_sim=assoc, detect_auc=float(det))

def diversity(Er, Es, rs=0, k=5, m=3000):
    r = np.random.RandomState(rs)
    Er = Er[r.choice(len(Er), min(m, len(Er)), replace=False)]; Es = Es[r.choice(len(Es), min(m, len(Es)), replace=False)]
    rad_r = NearestNeighbors(n_neighbors=k + 1).fit(Er).kneighbors(Er)[0][:, -1]
    rad_s = NearestNeighbors(n_neighbors=k + 1).fit(Es).kneighbors(Es)[0][:, -1]
    # improved precision/recall: point inside any k-NN ball of the other set (nearest-neighbour ball test is a tight approximation)
    D = NearestNeighbors(n_neighbors=min(50, len(Er))).fit(Er).kneighbors(Es)
    prec = float(np.mean((D[0] <= rad_r[D[1]]).any(1)))
    D2 = NearestNeighbors(n_neighbors=min(50, len(Es))).fit(Es).kneighbors(Er)
    rec = float(np.mean((D2[0] <= rad_s[D2[1]]).any(1)))
    km = KMeans(20, n_init=3, random_state=rs).fit(Er)
    share_s = np.bincount(km.predict(Es), minlength=20) / len(Es); share_r = np.bincount(km.labels_, minlength=20) / len(Er)
    return dict(precision=prec, recall=rec, max_mode_syn=float(share_s.max()), max_mode_real=float(share_r.max()),
                mode_tvd=float(0.5 * np.abs(share_s - share_r).sum()))

MODELS = {
    "LR": lambda s: LogisticRegression(max_iter=2000, C=1.0),
    "RF": lambda s: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=s),
    "HGB": lambda s: HistGradientBoostingClassifier(random_state=s),
}

def fit_predict(train_df, test_df, meta, model="HGB", seed=0):
    y = (train_df[meta["target"]] == meta["pos"]).astype(int).values
    X, Xt = train_df.drop(columns=meta["target"]), test_df.drop(columns=meta["target"])
    num = [c for c in meta["num"]]; cat = [c for c in meta["cat"] if c != meta["target"]]
    if len(np.unique(y)) < 2:  # generator produced a single class: best possible model is the constant predictor
        return np.full(len(Xt), float(y.mean()))
    pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    clf = make_pipeline(pre, MODELS[model](seed)).fit(X, y)
    return clf.predict_proba(Xt)[:, 1]

def utility(train_df, test_df, meta, seed=0):
    yt = (test_df[meta["target"]] == meta["pos"]).astype(int).values; out, preds = {}, {}
    for m in MODELS:
        p = fit_predict(train_df, test_df, meta, m, seed); preds[m] = p
        out[f"auc_{m}"] = roc_auc_score(yt, p); out[f"ap_{m}"] = average_precision_score(yt, p)
    out["auc_mean"] = float(np.mean([out[f"auc_{m}"] for m in MODELS]))
    out["bal_acc_HGB"] = balanced_accuracy_score(yt, preds["HGB"] >= 0.5)
    return out, preds

def group_metrics(y, p, g, thr=0.5):
    yh = (p >= thr).astype(int); r = {}
    def rates(mask):
        yy, hh = y[mask], yh[mask]
        tpr = hh[yy == 1].mean() if (yy == 1).any() else np.nan; fpr = hh[yy == 0].mean() if (yy == 0).any() else np.nan
        auc = roc_auc_score(yy, p[mask]) if len(np.unique(yy)) == 2 else np.nan
        return hh.mean(), tpr, fpr, auc
    su, tu, fu, au = rates(g); sp, tp, fp, ap = rates(~g)
    return dict(dp_diff=abs(su - sp), eo_diff=np.nanmax([abs(tu - tp), abs(fu - fp)]), auc_unpriv=au, auc_priv=ap, auc_gap=ap - au)

def fairness(train_like, test_df, preds, meta):
    out = {}; yt = (test_df[meta["target"]] == meta["pos"]).astype(int).values
    for a, fn in meta["sensitive"].items():
        g_tr = fn(train_like).values; y_tr = (train_like[meta["target"]] == meta["pos"]).values
        out[f"{a}|share_unpriv"] = g_tr.mean()
        out[f"{a}|base_gap"] = (y_tr[~g_tr].mean() if (~g_tr).any() else np.nan) - (y_tr[g_tr].mean() if g_tr.any() else np.nan)
        for k, v in group_metrics(yt, preds["HGB"], fn(test_df).values).items(): out[f"{a}|{k}"] = v
    return out

def _tpr_at(y, s, fpr_t):
    fpr, tpr, _ = roc_curve(y, s); return float(np.interp(fpr_t, fpr, tpr))

def privacy(train, hold, ref, syn, meta, enc, seed=0, anonymeter_on=True):
    rs = np.random.RandomState(seed); n = min(len(hold), len(train))
    mem = train.iloc[rs.choice(len(train), n, replace=False)].reset_index(drop=True); non = hold.iloc[:n].reset_index(drop=True)
    E_mem, E_non, E_syn, E_ref, E_trall = enc(mem), enc(non), enc(syn), enc(ref), enc(train)
    out = {}
    # exact matches and DCR
    d_st = NearestNeighbors(n_neighbors=1).fit(E_trall).kneighbors(E_syn)[0][:, 0]
    d_sh = NearestNeighbors(n_neighbors=1).fit(E_non).kneighbors(E_syn)[0][:, 0]
    d_sm = NearestNeighbors(n_neighbors=1).fit(E_mem).kneighbors(E_syn)[0][:, 0]
    d_ht = NearestNeighbors(n_neighbors=1).fit(E_trall).kneighbors(E_non)[0][:, 0]
    out["exact_match_syn"] = float(np.mean(d_st < 1e-6)); out["exact_match_holdout_baseline"] = float(np.mean(d_ht < 1e-6))
    out["dcr_share"] = float(np.mean(d_sm < d_sh) + 0.5 * np.mean(d_sm == d_sh))
    out["dcr_median"] = float(np.median(d_st)); out["dcr_p5_ratio"] = float(np.percentile(d_st, 5) / max(np.percentile(d_ht, 5), 1e-9))
    # membership inference
    T = np.vstack([E_mem, E_non]); yT = np.r_[np.ones(n), np.zeros(n)]
    sc = {}
    sc["A1_distance"] = -NearestNeighbors(n_neighbors=1).fit(E_syn).kneighbors(T)[0][:, 0]
    k = 5; m = min(len(E_syn), len(E_ref)); s2 = np.zeros(len(T))
    for rep in range(5):
        Si = E_syn[rs.choice(len(E_syn), m, replace=False)]; Ri = E_ref[rs.choice(len(E_ref), m, replace=False)]
        ds = NearestNeighbors(n_neighbors=k).fit(Si).kneighbors(T)[0][:, -1]; dr = NearestNeighbors(n_neighbors=k).fit(Ri).kneighbors(T)[0][:, -1]
        s2 += np.log(dr + 1e-6) - np.log(ds + 1e-6)
    sc["A2_density_ratio"] = s2 / 5
    Z = np.vstack([E_syn[rs.choice(len(E_syn), m, replace=False)], E_ref[rs.choice(len(E_ref), m, replace=False)]])
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Z, np.r_[np.ones(m), np.zeros(m)])
    sc["A3_classifier_ratio"] = clf.predict_proba(T)[:, 1]
    best_auc = 0
    for a, s in sc.items():
        auc = roc_auc_score(yT, s); out[f"mia_auc_{a}"] = auc
        out[f"mia_tpr1_{a}"] = _tpr_at(yT, s, 0.01); out[f"mia_tpr10_{a}"] = _tpr_at(yT, s, 0.10)
        out[f"mia_p_{a}"] = stats.mannwhitneyu(s[yT == 1], s[yT == 0], alternative="greater").pvalue
    out["mia_auc_max"] = max(out[f"mia_auc_{a}"] for a in sc); out["mia_tpr1_max"] = max(out[f"mia_tpr1_{a}"] for a in sc)
    # outlier vs inlier vulnerability (outlierness measured against the reference sample only, blind to membership)
    o = NearestNeighbors(n_neighbors=k).fit(E_ref).kneighbors(T)[0][:, -1]; top = o >= np.quantile(o, 0.9)
    for tag, mask in [("outlier", top), ("inlier", ~top)]:
        if len(np.unique(yT[mask])) == 2:
            out[f"mia_auc_{tag}"] = max(roc_auc_score(yT[mask], sc[a][mask]) for a in ["A1_distance", "A2_density_ratio"])
    out["_scores"] = (yT, sc)
    if anonymeter_on:
        out.update(anonymeter_eval(train, syn, hold, meta, seed))
    return out

def anonymeter_eval(train, syn, hold, meta, seed=0):
    from anonymeter.evaluators import SinglingOutEvaluator, LinkabilityEvaluator, InferenceEvaluator
    n_att = int(min(CFG["anon_attacks"], len(hold))); out = {}
    tr, sy, ho = train.copy(), syn.copy(), hold.copy()
    np.random.seed(seed)
    try:
        e = SinglingOutEvaluator(ori=tr, syn=sy, control=ho, n_attacks=n_att, n_cols=3, max_attempts=2_000_000); e.evaluate(mode="multivariate")
        r = e.risk(); out.update(anon_singling=float(r.value), anon_singling_lo=float(r.ci[0]))
    except Exception as ex: out.update(anon_singling=np.nan, anon_singling_lo=np.nan)
    qi = meta["qi"]; rest = [c for c in tr.columns if c not in qi]
    try:
        e = LinkabilityEvaluator(ori=tr, syn=sy, control=ho, n_attacks=n_att, aux_cols=(qi, rest), n_neighbors=10); e.evaluate(n_jobs=2)
        r = e.risk(); out.update(anon_link=float(r.value), anon_link_lo=float(r.ci[0]))
    except Exception as ex: out.update(anon_link=np.nan, anon_link_lo=np.nan)
    try:
        e = InferenceEvaluator(ori=tr, syn=sy, control=ho, aux_cols=[c for c in tr.columns if c != meta["target"]], secret=meta["target"], n_attacks=n_att)
        e.evaluate(n_jobs=2); r = e.risk(); out.update(anon_infer=float(r.value), anon_infer_lo=float(r.ci[0]))
    except Exception as ex: out.update(anon_infer=np.nan, anon_infer_lo=np.nan)
    return out

from codecarbon import OfflineEmissionsTracker
def measured(fn, *a, **kw):
    tr = OfflineEmissionsTracker(country_iso_code="PAK", measure_power_secs=1, log_level="error", save_to_file=False, tracking_mode="machine")  # machine mode also counts forked child processes
    logging.getLogger("codecarbon").disabled = True
    tr.start(); t0 = time.time()
    try: res = fn(*a, **kw)
    finally:
        em = tr.stop(); dur = time.time() - t0
    d = tr.final_emissions_data
    return res, dict(seconds=dur, kwh=float(d.energy_consumed), co2_kg=float(em or 0.0))

print("Evaluation suite ready.")

import pickle
CK="ckpt"; os.makedirs(CK, exist_ok=True)
RES_PATH = f"{TAB}/main_results.csv"
rows, SCORES = [], {}
run_i, n_runs = 0, sum(len(m["seeds"]) for _, m in DATA.values()) * len(GENERATORS)
for key, (df, meta) in DATA.items():
    for seed in meta["seeds"]:
        tr, ho, te = make_split(key, seed); enc = Encoder(tr, meta)
        pr=f"{CK}/REAL_{key}_{seed}.pkl"
        if os.path.exists(pr):
            base_row, u_real, f_real = pickle.load(open(pr,"rb"))
        else:
            (u_real, preds_real), cost_real = measured(utility, tr, te, meta, seed)
            f_real = fairness(tr, te, preds_real, meta)
            base_row = {**dict(dataset=meta["name"], seed=seed), "generator": "REAL (TRTR)", **u_real, **f_real, **{f"down_{k}": v for k, v in cost_real.items()}}
            pickle.dump((base_row,u_real,f_real), open(pr,"wb"))
        base = dict(dataset=meta["name"], seed=seed)
        rows.append(base_row)
        for gname, gfn in GENERATORS.items():
            run_i += 1; t0 = time.time()
            pk=f"{CK}/{key}_{gname.replace(' ','_').replace('(','').replace(')','').replace('=','')}_{seed}.pkl"
            if os.path.exists(pk):
                r, sc_ = pickle.load(open(pk,"rb")); rows.append(r); SCORES[(meta["name"], gname, seed)] = sc_
                print(f"[{run_i:>3}/{n_runs}] {meta['name']:<6} s{seed} {gname:<15} (from checkpoint)", flush=True); continue
            set_seed(seed)
            raw, cost = measured(gfn, tr, meta, seed)
            syn = _postprocess(raw, tr, meta)
            fid = fidelity(tr, syn, meta, seed, holdout=ho); div = diversity(enc(tr), enc(syn), seed)
            (u, preds), cost_down = measured(utility, syn, te, meta, seed)
            fair = fairness(syn, te, preds, meta)
            pv = privacy(tr, ho, te, syn, meta, enc, seed)
            sc_ = pv.pop("_scores"); SCORES[(meta["name"], gname, seed)] = sc_
            r = {**base, "generator": gname, "family": FAMILY[gname], **fid, **div, **u, **fair, **pv,
                 **{f"gen_{k}": v for k, v in cost.items()}, **{f"down_{k}": v for k, v in cost_down.items()},
                 "util_ratio": u["auc_mean"] / u_real["auc_mean"], "util_ratio_HGB": u["auc_HGB"] / u_real["auc_HGB"],
                 "real_auc_mean": u_real["auc_mean"]}
            for a in meta["sensitive"]:
                r[f"{a}|base_gap_real"] = f_real[f"{a}|base_gap"]; r[f"{a}|eo_diff_real"] = f_real[f"{a}|eo_diff"]
                r[f"{a}|auc_unpriv_real"] = f_real[f"{a}|auc_unpriv"]; r[f"{a}|auc_priv_real"] = f_real[f"{a}|auc_priv"]
                r[f"{a}|share_unpriv_real"] = f_real[f"{a}|share_unpriv"]
            pickle.dump((r, sc_), open(pk,"wb"))
            rows.append(r); del raw, syn; gc.collect()
            pd.DataFrame(rows).to_csv(RES_PATH, index=False)
            print(f"[{run_i:>3}/{n_runs}] {meta['name']:<6} s{seed} {gname:<15} util={r['util_ratio']:.3f} MIA-AUC={pv['mia_auc_max']:.3f} TPR@1%={pv['mia_tpr1_max']:.3f} DCR={pv['dcr_share']:.3f} | gen {cost['seconds']:.0f}s, total {time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(RES_PATH, index=False)
pickle.dump(SCORES, open(f"{OUT}/mia_scores.pkl","wb"))
print("DONE", (time.time()-T_START)/60, "min", flush=True)
