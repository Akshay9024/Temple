"""Phase 4 Part A completions: full metrics, fixed-cue LOSO, feature-distribution diagnostics,
single-class fold documentation. Uses cached features. Does not overwrite Phase 4 outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix

RNG = np.random.default_rng(0)
FEAT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4/features")
CG = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}
F4 = [f"f{i}" for i in range(32)]; FEOG = [f"f{i}" for i in range(32, 40)]
subs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv"))
P2 = {s: pd.read_csv(FEAT / f"{s}_p2.csv") for s in subs}
P5 = {s: pd.read_csv(FEAT / f"{s}_p5.csv") for s in subs}
base = {s: P2[s][P2[s].wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True) for s in subs}
allbase = pd.concat(base.values(), ignore_index=True)
pool = [s for s in subs if s != "sub-01"]


def pipe(): return make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
def auc(y, p):
    p = np.asarray(p, float); m = np.isfinite(p); y = np.asarray(y)[m]; p = p[m]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 and len(y) > 1 else np.nan
def full_metrics(y, p):
    m = np.isfinite(p); y = np.asarray(y)[m]; p = np.asarray(p)[m]
    if len(np.unique(y)) < 2: return None
    pred = (p >= 0.5).astype(int); cm = confusion_matrix(y, pred, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
    return dict(AUROC=roc_auc_score(y, p), acc=accuracy_score(y, pred), bacc=balanced_accuracy_score(y, pred),
                sens=tp/(tp+fn) if tp+fn else np.nan, spec=tn/(tn+fp) if tn+fp else np.nan,
                F1=f1_score(y, pred, zero_division=0), cm=cm.tolist())
def within_oof(df, cols, ycol="label"):
    oof = np.full(len(df), np.nan); runs = df.run.values
    for h in sorted(set(runs)):
        tr = runs != h; te = runs == h
        if len(np.unique(df[ycol].values[tr])) < 2: continue
        gs = GridSearchCV(pipe(), CG, cv=GroupKFold(2), scoring="roc_auc"); gs.fit(df.loc[tr, cols].values, df[ycol].values[tr], groups=runs[tr])
        oof[te] = gs.predict_proba(df.loc[te, cols].values)[:, 1]
    return oof
def loso_pred(allf, cols, t, ycol="label"):
    tr = allf["sub"].values != t; te = allf["sub"].values == t
    if len(np.unique(allf[ycol].values[tr])) < 2 or len(np.unique(allf[ycol].values[te])) < 2: return None
    gs = GridSearchCV(pipe(), CG, cv=GroupKFold(3), scoring="roc_auc"); gs.fit(allf.loc[tr, cols].values, allf[ycol].values[tr], groups=allf["sub"].values[tr])
    return gs.predict_proba(allf.loc[te, cols].values)[:, 1]
def boot(vals, n=2000):
    v = np.array([x for x in vals if not np.isnan(x)])
    if len(v) < 2: return (np.nan, np.nan)
    b = [np.mean(RNG.choice(v, len(v), True)) for _ in range(n)]; return (np.percentile(b, 2.5), np.percentile(b, 97.5))

# ---------- Phase 2 full metrics (within pooled OOF, and LOSO) ----------
print("######## Phase-2 full metrics ########")
for name, cols in [("EEG-4ch", F4), ("EOG-only", FEOG)]:
    wm = []; lm = []
    for s in subs:
        m = full_metrics(base[s].label.values, within_oof(base[s], cols))
        if m: wm.append(m)
    for t in pool:
        p = loso_pred(allbase[allbase["sub"].isin(pool)], cols, t)
        if p is not None:
            m = full_metrics(base[t].label.values, p);  lm.append(m) if m else None
    for lbl, M in [("WITHIN", wm), ("LOSO", lm)]:
        arr = {k: np.array([d[k] for d in M]) for k in ["AUROC", "acc", "bacc", "sens", "spec", "F1"]}
        print(f"  {name} {lbl:6} n={len(M)}: " + " ".join(f"{k}={arr[k].mean():.3f}" for k in arr))

# ---------- within vs cross paired diff (EEG-4ch) ----------
w = {s: auc(base[s].label.values, within_oof(base[s], F4)) for s in subs}
l = {t: (auc(base[t].label.values, loso_pred(allbase[allbase["sub"].isin(pool)], F4, t))) for t in pool}
dif = {s: w[s] - l[s] for s in pool if not np.isnan(w[s]) and not np.isnan(l[s])}
lo, hi = boot(list(dif.values()))
print(f"\n  within - cross (EEG-4ch) paired: n={len(dif)} mean={np.mean(list(dif.values())):+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")

# ---------- fixed-cue LOSO (cross-participant) ----------
print("\n######## Fixed-cue LOSO (cross-participant) ########")
allp5 = pd.concat([P5[s].assign(sub=s) for s in subs], ignore_index=True).dropna(subset=["prep_corr"])
elig = [s for s in pool if P5[s].label.nunique() == 2 and (allp5[allp5["sub"] != s].label.nunique() == 2)]
res = {}; excl = []
for t in pool:
    if t not in elig: excl.append(t); continue
    p = loso_pred(allp5[allp5["sub"].isin(pool)], F4, t)
    res[t] = auc(P5[t].dropna(subset=["prep_corr"]).label.values, p) if p is not None else np.nan
v = np.array([x for x in res.values() if not np.isnan(x)]); lo, hi = boot(list(res.values()))
print(f"  eligible folds={len(res)} excluded(single-class)={len(excl)}: {excl}")
print(f"  EEG-4ch fixed-cue LOSO AUROC: mean={v.mean():.3f} median={np.median(v):.3f} boot95=[{lo:.3f},{hi:.3f}]")
print("  NOTE: cross-participant fixed-cue conflates between-subject speaking speed; interpret with caution.")

# ---------- single-class fold documentation (fixed-cue) ----------
print("\n######## Single-class fixed-cue folds (per participant run class counts) ########")
for s in ["sub-08", "sub-22", "sub-01", "sub-05", "sub-21"]:
    d = P5[s]; counts = {int(r): (int(d[d.run == r].label.sum()), int((d[d.run == r].label == 0).sum())) for r in sorted(d.run.unique())}
    sc = [r for r, (a, b) in counts.items() if a == 0 or b == 0]
    print(f"  {s}: per-run (soon,later)={counts}  single-class runs={sc}")

# ---------- feature-distribution diagnostics across participants ----------
print("\n######## Feature distribution across participants (EEG-4ch) ########")
slow_idx = [i for ch in range(4) for i in range(ch*8, ch*8+5)]    # 5 bins x 4 ch
mu_idx = [6, 14, 22, 30]; beta_idx = [7, 15, 23, 31]
rows = []
for s in subs:
    X = base[s][F4].values
    rows.append(dict(sub=s, slow_absamp=np.mean(np.abs(X[:, slow_idx])), feat_var=np.mean(np.var(X, 0)),
                     logmu=np.mean(X[:, mu_idx]), logbeta=np.mean(X[:, beta_idx]),
                     medRT=np.median(P5[s].rt), loso=l.get(s, np.nan), within=w[s]))
FD = pd.DataFrame(rows)
print(FD.round(3).to_string(index=False))
print("\n  ranges across participants: slow_absamp [{:.1f},{:.1f}] logmu [{:.2f},{:.2f}] medRT [{:.0f},{:.0f}]ms".format(
    FD.slow_absamp.min(), FD.slow_absamp.max(), FD.logmu.min(), FD.logmu.max(), FD.medRT.min()*1000, FD.medRT.max()*1000))
for c in ["slow_absamp", "feat_var", "logmu", "logbeta", "medRT", "within"]:
    x = FD[c].to_numpy(float); y = FD.loso.to_numpy(float); ok = np.isfinite(x) & np.isfinite(y)   # pairwise finite (sub-01 has no LOSO)
    r = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 else np.nan
    print(f"  corr({c}, LOSO AUROC) = {r:+.2f}  (Pearson, pairwise-finite n={int(ok.sum())}; exploratory, no multiplicity adjustment)")
FD.to_csv("/Volumes/Ak_T7/Temple/data/spellitout/phase4/partA_feature_diag.csv", index=False)
print("[saved partA_feature_diag.csv]")
