"""PHASE 2 (separate from Phase 1) — original assignment: -500..0 ms binary classification, sub-01.

Positive  : [speech_onset - 500 ms, speech_onset)
Easy neg  : [fixation + 1000 ms, fixation + 1500 ms)
Anticip   : [repetition_cue - 1500 ms, repetition_cue - 1000 ms)
Montages  : 4ch FCz/Cz/C3/C4 and 2ch Cz/C3 (separate); EOG-only control.
Split     : train runs 1+2, test run 3 (nested C selection on train); plus all-3 LORO folds.
No deep learning. No new participants. No test-driven tuning. Reproducible.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, accuracy_score,
                             f1_score, confusion_matrix)
import mne

RNG = np.random.default_rng(0)
D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/outputs/phase2"); OUT.mkdir(parents=True, exist_ok=True)
CH = ["FCz", "Cz", "C3", "C4", "EOG"]          # union; montages select subsets
WIN, CTX = 0.5, 3.0
CGRID = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}


def causal(sos, x):
    return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def ch_feats(x, sf):
    bp = butter(4, [0.1, 40], btype="band", fs=sf, output="sos")
    low = butter(4, 5, btype="low", fs=sf, output="sos")
    mu = butter(4, [8, 13], btype="band", fs=sf, output="sos")
    beta = butter(4, [13, 30], btype="band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN * sf); s = slice(-w, None)
    xf = causal(bp, causal(notch, x))
    slow = causal(low, xf)[s]
    bins = slow[:(len(slow)//5)*5].reshape(5, -1).mean(1)
    slope = np.polyfit(np.linspace(0, 1, len(slow)), slow, 1)[0]
    return list(bins) + [slope, np.log(np.mean(causal(mu, xf)[s]**2)+1e-12),
                         np.log(np.mean(causal(beta, xf)[s]**2)+1e-12)]


def extract(run):
    raw = mne.io.read_raw_brainvision(D / f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr",
                                      preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
    pk = [nmap[c.lower()] for c in CH]
    ev = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"])
    rows, wins = [], []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a":
            continue
        c = g[g.trial_type == "repetition_cue"].onset
        rw = g[g.trial_type == "repetition_word"].onset
        fx = g[g.trial_type == "fixation"].onset
        sid = g.stimulus_id.replace("n/a", pd.NA).dropna().unique()
        if len(c) == 0 or len(rw) == 0 or len(fx) == 0:
            continue
        cue = float(c.iloc[0]); onset = float(rw.min()); fix = float(fx.iloc[0])
        sent = sid[0] if len(sid) else "NA"
        # (wtype, label, win_start, win_end)
        defs = [("pos", 1, onset-0.5, onset),
                ("pos50", 1, onset-0.55, onset-0.05),
                ("pos100", 1, onset-0.60, onset-0.10),
                ("easy", 0, fix+1.0, fix+1.5),
                ("anticip", 0, cue-1.5, cue-1.0)]
        for wt, lab, a, b in defs:
            if a - CTX < 0 or b > raw.times[-1]:
                continue
            seg = raw.get_data(picks=pk, start=int((b-WIN-CTX)*sf), stop=int(b*sf)) * 1e6
            feats = sum((ch_feats(seg[j], sf) for j in range(len(CH))), [])
            rows.append(dict(run=run, trial=int(ti), sentence=sent, wtype=wt, label=lab,
                             **{f"f{i}": v for i, v in enumerate(feats)}))
            wins.append((run, int(ti), wt, a, b))
    return pd.DataFrame(rows), wins


frames, allwins = [], []
for r in (1, 2, 3):
    f, w = extract(r); frames.append(f); allwins += w
DF = pd.concat(frames, ignore_index=True)
FCOLS = [c for c in DF.columns if c.startswith("f")]          # 5ch*8=40 feature cols
# channel blocks: FCz=0-7 Cz=8-15 C3=16-23 C4=24-31 EOG=32-39
BLK = {ch: list(range(8*i, 8*i+8)) for i, ch in enumerate(CH)}
def cols(chs): return [f"f{j}" for ch in chs for j in BLK[ch]]
MONT = {"4ch(FCz,Cz,C3,C4)": ["FCz", "Cz", "C3", "C4"], "2ch(Cz,C3)": ["Cz", "C3"], "EOG-only": ["EOG"]}

# ---- overlap verification ----
def overlaps(ws):
    bad = 0
    byrun = {}
    for run, tr, wt, a, b in ws:
        byrun.setdefault(run, []).append((a, b, tr, wt))
    for run, lst in byrun.items():
        lst.sort()
        for i in range(len(lst)):
            for j in range(i+1, len(lst)):
                a1, b1, _, _ = lst[i]; a2, b2, _, _ = lst[j]
                if a2 < b1 and a1 < b2:
                    bad += 1
    return bad
print(f"=== window overlap check: {overlaps([w for w in allwins])} overlapping pairs (expect 0) ===")
print("retained windows by type:")
print(DF.groupby(["wtype"]).size().to_string())


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp/(tp+fn) if tp+fn else np.nan
    spec = tn/(tn+fp) if tn+fp else np.nan
    return dict(AUROC=roc_auc_score(y, p), acc=accuracy_score(y, pred),
                bacc=balanced_accuracy_score(y, pred), sens=sens, spec=spec,
                F1=f1_score(y, pred, zero_division=0), cm=cm, n=len(y))


def fit_eval(Xtr, ytr, gtr, Xte, yte):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
    gs = GridSearchCV(pipe, CGRID, cv=GroupKFold(2), scoring="roc_auc")
    gs.fit(Xtr, ytr, groups=gtr)
    return gs, gs.predict_proba(Xte)[:, 1]


def subset(df, poswt="pos"):
    """positive family = poswt rows; negatives = easy + anticip."""
    return df[df.wtype.isin([poswt, "easy", "anticip"])].reset_index(drop=True)


def run_split(df, montage_cols, train_runs, test_run):
    tr = df.run.isin(train_runs).values; te = (df.run == test_run).values
    gs, p = fit_eval(df.loc[tr, montage_cols].values, df.label.values[tr], df.run.values[tr],
                     df.loc[te, montage_cols].values, df.label.values[te])
    return metrics(df.label.values[te], p), gs.best_params_["logisticregression__C"], p, te


print("\n################ PRIMARY SPLIT: train runs 1+2, test run 3 ################")
base = subset(DF, "pos")
for name, chs in MONT.items():
    m, C, _, _ = run_split(base, cols(chs), [1, 2], 3)
    print(f"\n[{name}]  C={C}  n_test={m['n']}")
    print(f"  AUROC={m['AUROC']:.3f} acc={m['acc']:.3f} bacc={m['bacc']:.3f} "
          f"sens={m['sens']:.3f} spec={m['spec']:.3f} F1={m['F1']:.3f}")
    print(f"  confusion [[TN FP][FN TP]] = {m['cm'].tolist()}")

print("\n################ PRE-ONSET EXCLUSION SENSITIVITY (4ch) ################")
for poswt, lbl in [("pos", "full [-500,0)"), ("pos50", "[-550,-50) excl 50ms"), ("pos100", "[-600,-100) excl 100ms")]:
    d = subset(DF, poswt)
    m, C, _, _ = run_split(d, cols(["FCz", "Cz", "C3", "C4"]), [1, 2], 3)
    print(f"  {lbl:28} AUROC={m['AUROC']:.3f} bacc={m['bacc']:.3f} sens={m['sens']:.3f} spec={m['spec']:.3f} n={m['n']}")

print("\n################ SUB-CONTRASTS (4ch, train 1+2 test 3) ################")
for negwt in ["easy", "anticip"]:
    d = DF[DF.wtype.isin(["pos", negwt])].reset_index(drop=True)
    m, C, _, _ = run_split(d, cols(["FCz", "Cz", "C3", "C4"]), [1, 2], 3)
    print(f"  pos vs {negwt:8}: AUROC={m['AUROC']:.3f} bacc={m['bacc']:.3f} n={m['n']}")

print("\n################ BASELINES (identical split, pos vs all-neg) ################")
tr = base.run.isin([1, 2]).values; te = (base.run == 3).values
yte = base.label.values[te]
# base-rate
pbr = np.full(te.sum(), base.label.values[tr].mean())
# trial-index-only
gi, pi = fit_eval(base.loc[tr, ["trial"]].values, base.label.values[tr], base.run.values[tr],
                  base.loc[te, ["trial"]].values, yte)
# EEG-only (4ch)
meeg, _, peeg, _ = run_split(base, cols(["FCz","Cz","C3","C4"]), [1,2], 3)
# EEG + trial-index
gti, pti = fit_eval(np.c_[base.loc[tr, cols(["FCz","Cz","C3","C4"])].values, base.loc[tr,"trial"].values],
                    base.label.values[tr], base.run.values[tr],
                    np.c_[base.loc[te, cols(["FCz","Cz","C3","C4"])].values, base.loc[te,"trial"].values], yte)
# EOG-only
meog, _, peog, _ = run_split(base, cols(["EOG"]), [1,2], 3)
# sentence-history: train-mean label per sentence+wtype? label is window-type -> sentence orthogonal; expect ~base rate
smean = base[tr].groupby("sentence").label.mean()
psent = base[te].sentence.map(smean).fillna(base.label.values[tr].mean()).values
for nm, pp in [("base-rate", pbr), ("trial-index-only", pi), ("EEG-only(4ch)", peeg),
               ("EEG+trial-index", pti), ("EOG-only", peog), ("sentence-history", psent)]:
    try: a = roc_auc_score(yte, pp)
    except Exception: a = float("nan")
    b = balanced_accuracy_score(yte, (pp >= 0.5).astype(int))
    print(f"  {nm:20} AUROC={a:.3f}  bacc={b:.3f}")

print("\n################ GROUPED PERMUTATION TEST (4ch, pos vs all-neg, n=1000) ################")
print("  scheme: shuffle pos/neg labels WITHIN each run (preserves run split & per-run base rate);")
print("          sentence is orthogonal to window-type, so sentence dependency does not affect this null.")
Xall = base[cols(["FCz","Cz","C3","C4"])].values; yall = base.label.values; runs = base.run.values
obs = meeg["AUROC"]; NP = 1000; null = np.empty(NP)
for k in range(NP):
    yp = yall.copy()
    for r in (1, 2, 3):
        idx = np.where(runs == r)[0]; yp[idx] = RNG.permutation(yp[idx])
    _, pk = fit_eval(Xall[runs != 3], yp[runs != 3], runs[runs != 3], Xall[runs == 3], yp[runs == 3])
    null[k] = roc_auc_score(yp[runs == 3], pk)
pval = (1 + (null >= obs).sum()) / (1 + NP)
print(f"  observed AUROC={obs:.3f}  null mean={null.mean():.3f} sd={null.std():.3f} p95={np.percentile(null,95):.3f}  p={pval:.3f}")

print("\n################ LEAVE-ONE-RUN-OUT (4ch, nested C selection), all folds ################")
for hold in (1, 2, 3):
    m, C, _, _ = run_split(base, cols(["FCz","Cz","C3","C4"]), [r for r in (1,2,3) if r != hold], hold)
    print(f"  test run{hold}: AUROC={m['AUROC']:.3f} bacc={m['bacc']:.3f} sens={m['sens']:.3f} spec={m['spec']:.3f} "
          f"C={C} n={m['n']} cm={m['cm'].tolist()}")

DF.to_csv(OUT / "phase2_features.csv", index=False)
print(f"\n[saved] {OUT/'phase2_features.csv'}")
