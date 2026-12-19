"""PHASE 4 analyzer — within-participant LORO + cross-participant LOSO, stats, answers.
Runs on whatever participant feature CSVs exist (resumable). Single-class folds -> NaN (never 0.5).
"""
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
F4 = [f"f{i}" for i in range(32)]; F2 = [f"f{i}" for i in range(8, 24)]  # Cz(8-15),C3(16-23)
FEOG = [f"f{i}" for i in range(32, 40)]; FALL = [f"f{i}" for i in range(40)]


def pipe(): return make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))


def auc(y, p):
    p = np.asarray(p, float); m = np.isfinite(p)
    y = np.asarray(y)[m]; p = p[m]
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 and len(y) > 1 else np.nan


def metrics(y, p):
    if len(np.unique(y)) < 2:
        return dict(AUROC=np.nan, acc=np.nan, bacc=np.nan, sens=np.nan, spec=np.nan, F1=np.nan, cm=None, n=len(y), npos=int(y.sum()))
    pred = (p >= 0.5).astype(int); cm = confusion_matrix(y, pred, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
    return dict(AUROC=roc_auc_score(y, p), acc=accuracy_score(y, pred), bacc=balanced_accuracy_score(y, pred),
                sens=tp/(tp+fn) if tp+fn else np.nan, spec=tn/(tn+fp) if tn+fp else np.nan,
                F1=f1_score(y, pred, zero_division=0), cm=cm.tolist(), n=len(y), npos=int(y.sum()))


def within_loro(df, cols, ycol="label"):
    oof = np.full(len(df), np.nan); runs = df.run.values
    for h in sorted(set(runs)):
        tr = runs != h; te = runs == h
        if len(np.unique(df[ycol].values[tr])) < 2:
            continue
        gs = GridSearchCV(pipe(), CG, cv=GroupKFold(min(2, len(set(runs[tr])))), scoring="roc_auc")
        gs.fit(df.loc[tr, cols].values, df[ycol].values[tr], groups=runs[tr])
        oof[te] = gs.predict_proba(df.loc[te, cols].values)[:, 1]
    return oof


def loso(allf, cols, test_sub, ycol="label"):
    tr = allf["sub"].values != test_sub; te = allf["sub"].values == test_sub
    if len(np.unique(allf[ycol].values[tr])) < 2 or len(np.unique(allf[ycol].values[te])) < 2:
        return None
    gs = GridSearchCV(pipe(), CG, cv=GroupKFold(3), scoring="roc_auc")
    gs.fit(allf.loc[tr, cols].values, allf[ycol].values[tr], groups=allf["sub"].values[tr])
    return gs.predict_proba(allf.loc[te, cols].values)[:, 1]


def boot_ci(vals, n=2000):
    vals = np.array([v for v in vals if not np.isnan(v)])
    if len(vals) < 2:
        return (np.nan, np.nan)
    bs = [np.mean(RNG.choice(vals, len(vals), replace=True)) for _ in range(n)]
    return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))


def agg(name, d):
    v = np.array([x for x in d.values() if not np.isnan(x)])
    lo, hi = boot_ci(list(d.values()))
    print(f"  {name:22} n={len(v):2d}  mean={np.nanmean(v):.3f} median={np.nanmedian(v):.3f} "
          f"IQR=[{np.nanpercentile(v,25):.3f},{np.nanpercentile(v,75):.3f}] boot95=[{lo:.3f},{hi:.3f}]")
    return d


# ---------- load ----------
subs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv"))
P2 = {s: pd.read_csv(FEAT / f"{s}_p2.csv") for s in subs}
P5 = {s: pd.read_csv(FEAT / f"{s}_p5.csv") for s in subs if (FEAT / f"{s}_p5.csv").exists()}
print(f"participants with features: {len(subs)} -> {subs}")

base = {s: P2[s][P2[s].wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True) for s in subs}
allbase = pd.concat(base.values(), ignore_index=True)

# ================= PHASE 2 — within-participant =================
print("\n################ PHASE 2 WITHIN-PARTICIPANT (nested LORO) ################")
WcfgA = {"EEG-4ch": F4, "EEG-2ch": F2, "EOG-only": FEOG, "EEG+EOG": FALL}
Wres = {c: {} for c in WcfgA}; Wsub = {"vs_fix": {}, "vs_ant": {}}; cueocc = {}
pool4_oof = []; pool4_y = []
for s in subs:
    d = base[s]
    for c, cols in WcfgA.items():
        oof = within_loro(d, cols)
        Wres[c][s] = auc(d.label.values, oof)
        if c == "EEG-4ch":
            fe = d.wtype.isin(["pos", "easy"]).values; fa = d.wtype.isin(["pos", "anticip"]).values
            Wsub["vs_fix"][s] = auc(d.label.values[fe], oof[fe]); Wsub["vs_ant"][s] = auc(d.label.values[fa], oof[fa])
            m = np.isfinite(oof); pool4_oof.append(oof[m]); pool4_y.append(d.label.values[m])
    cueocc[s] = auc(d.label.values, d.cue_occurred.values)
for c in WcfgA:
    agg(f"AUROC {c}", Wres[c])
agg("EEG-4ch vs fixation", Wsub["vs_fix"]); agg("EEG-4ch vs anticip", Wsub["vs_ant"])
agg("cue-occurrence (diag)", cueocc)
mp = metrics(np.concatenate(pool4_y), np.concatenate(pool4_oof))
print(f"  EEG-4ch within pooled (thr 0.5): acc={mp['acc']:.3f} bacc={mp['bacc']:.3f} "
      f"sens={mp['sens']:.3f} spec={mp['spec']:.3f} F1={mp['F1']:.3f}")

# ================= PHASE 2 — cross-participant LOSO (sub-02..25; sub-01 separate) =================
print("\n################ PHASE 2 CROSS-PARTICIPANT LOSO ################")
pool = [s for s in subs if s != "sub-01"]
Lres = {c: {} for c in WcfgA}
for s in pool:
    for c, cols in WcfgA.items():
        p = loso(allbase[allbase["sub"].isin(pool)], cols, s)
        Lres[c][s] = auc(base[s].label.values, p) if p is not None else np.nan
for c in WcfgA:
    agg(f"LOSO AUROC {c}", Lres[c])
if "sub-01" in subs:
    for c, cols in WcfgA.items():
        p = loso(allbase[allbase["sub"].isin(pool + ['sub-01'])], cols, "sub-01")
        print(f"  [sub-01 exploratory] LOSO {c}: AUROC={auc(base['sub-01'].label.values, p) if p is not None else float('nan'):.3f}")

# paired participant-level differences (within-participant, identical eligible subs)
print("\n  paired within-participant AUROC diffs (bootstrap 95% CI of mean diff):")
def paired(a, b, name):
    el = [s for s in subs if not np.isnan(Wres[a][s]) and not np.isnan(Wres[b][s])]
    dif = {s: Wres[a][s] - Wres[b][s] for s in el}
    lo, hi = boot_ci(list(dif.values()))
    print(f"   {name:22} n={len(el)} mean={np.mean(list(dif.values())):+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")
paired("EEG-4ch", "EEG-2ch", "4ch - 2ch")
paired("EEG-4ch", "EOG-only", "EEG - EOG")
paired("EEG+EOG", "EOG-only", "EEG+EOG - EOG")

# paired CROSS-participant (LOSO) differences, identical participant folds (own RNG -> reproducible)
print("\n  paired CROSS-participant (LOSO) AUROC diffs (participant-bootstrap 95% CI of mean diff; same 24 folds):")
rng2 = np.random.default_rng(0)
def paired_loso(da, db, name):
    el = [s for s in pool if not np.isnan(da[s]) and not np.isnan(db[s])]
    dif = np.array([da[s] - db[s] for s in el])
    bs = [np.mean(rng2.choice(dif, len(dif), True)) for _ in range(2000)]
    print(f"   {name:16} n={len(el)} mean={dif.mean():+.3f} boot95=[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
paired_loso(Lres["EOG-only"], Lres["EEG-4ch"], "EOG - 4ch")
paired_loso(Lres["EOG-only"], Lres["EEG-2ch"], "EOG - 2ch")
paired_loso(Lres["EEG+EOG"], Lres["EOG-only"], "EEG+EOG - EOG")
paired_loso(Lres["EEG-4ch"], Lres["EEG-2ch"], "4ch - 2ch")
elw = [s for s in pool if not np.isnan(Wres["EEG-4ch"][s]) and not np.isnan(Lres["EEG-4ch"][s])]
difw = np.array([Wres["EEG-4ch"][s] - Lres["EEG-4ch"][s] for s in elw])
bsw = [np.mean(rng2.choice(difw, len(difw), True)) for _ in range(2000)]
print(f"   within-cross(4ch)  n={len(elw)} mean={difw.mean():+.3f} boot95=[{np.percentile(bsw,2.5):+.3f},{np.percentile(bsw,97.5):+.3f}]")

# ================= FIXED-CUE (supplementary) within-participant =================
print("\n################ FIXED-CUE within-participant (RT<0.75 soon); single-class -> NaN ################")
avail = {s: (int(P5[s].label.sum()), int((P5[s].label == 0).sum())) for s in P5}
print("  class availability (soon,later) per participant:", avail)
Fcfg = {"EEG-4ch": F4, "EOG-only": FEOG, "EEG+EOG": FALL,
        "corr-prep": ["prep_corr"], "EEG+corr-prep": F4 + ["prep_corr"],
        "orig-prep": ["prep_orig"], "lastlw-dur": ["lastlw_dur"], "trial-index": ["trial"]}
Fres = {c: {} for c in Fcfg}; Fbase = {}
for s in P5:
    d = P5[s].dropna(subset=["prep_corr", "prep_orig", "lastlw_dur"]).reset_index(drop=True)
    if len(np.unique(d.label.values)) < 2:
        continue
    for c, cols in Fcfg.items():
        Fres[c][s] = auc(d.label.values, within_loro(d, cols))
    Fbase[s] = d.label.mean()
for c in Fcfg:
    if Fres[c]:
        agg(f"fixed-cue {c}", Fres[c])
if any(Fres["EEG-4ch"]):
    el = [s for s in Fres["EEG-4ch"] if not np.isnan(Fres["EEG-4ch"][s]) and not np.isnan(Fres["corr-prep"][s])]
    dif = [Fres["EEG+corr-prep"][s] - Fres["corr-prep"][s] for s in el]
    lo, hi = boot_ci(dif)
    print(f"\n  incremental EEG over corrected-prep (fixed-cue): n={len(el)} mean={np.mean(dif):+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")
print("\n[analysis complete]")
