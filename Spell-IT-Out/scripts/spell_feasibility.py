"""Spell-IT-Out sub-01 within-participant SPEECH-TIMING feasibility (not intent detection).

At each repetition cue, use ONLY pre-cue EEG [cue-1.0, cue) to predict whether speech
begins <=500 ms after the cue (soon) or later. Train regularized logistic regression on
runs 1+2, test once on run 3. Preprocessing statistics fit on training data only.
Cue-only baseline = constant/base-rate predictor (the cue is identical across trials).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import mne

np.random.seed(0)
D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
PICKS = ["FCz", "Cz", "C3", "C4"]
WIN = 1.0            # pre-cue window length (s)
CTX = 3.0           # context loaded before cue for causal-filter settling (s)
SOON = 0.5          # label threshold (s)


def causal(sos, x):
    return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def features(seg, sf):
    """seg: (ch, samples) raw uV over [cue-CTX, cue]; use only last WIN s. Causal filters."""
    bp = butter(4, [0.1, 40], btype="band", fs=sf, output="sos")
    low = butter(4, 5, btype="low", fs=sf, output="sos")
    mu = butter(4, [8, 13], btype="band", fs=sf, output="sos")
    beta = butter(4, [13, 30], btype="band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN * sf)
    feats = []
    for ch in seg:
        x = causal(notch, ch); x = causal(bp, x)
        xw = x[-w:]
        slow = causal(low, x)[-w:]
        bins = slow[: (len(slow)//5)*5].reshape(5, -1).mean(1)
        t = np.linspace(0, 1, len(slow))
        slope = np.polyfit(t, slow, 1)[0]
        pmu = np.log(np.mean(causal(mu, x)[-w:] ** 2) + 1e-12)
        pbeta = np.log(np.mean(causal(beta, x)[-w:] ** 2) + 1e-12)
        feats += list(bins) + [slope, pmu, pbeta]
    return np.array(feats)


def build(run):
    raw = mne.io.read_raw_brainvision(D / f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr",
                                      preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]
    nmap = {c.lower(): c for c in raw.ch_names}
    picks = [nmap[p.lower()] for p in PICKS]
    ev = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"])
    X, y = [], []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a":
            continue
        c = g[g.trial_type == "repetition_cue"].onset
        rw = g[g.trial_type == "repetition_word"].onset
        if len(c) == 0 or len(rw) == 0:
            continue
        cue = float(c.iloc[0]); rt = float(rw.min()) - cue
        if cue - CTX < 0:
            continue
        seg = raw.get_data(picks=picks, start=int((cue - CTX) * sf), stop=int(cue * sf)) * 1e6
        X.append(features(seg, sf))
        y.append(int(rt <= SOON))          # 1 = soon (<=500ms), 0 = later
    return np.array(X), np.array(y)


Xtr = [build(1), build(2)]
Xtrain = np.vstack([Xtr[0][0], Xtr[1][0]])
ytrain = np.concatenate([Xtr[0][1], Xtr[1][1]])
groups = np.concatenate([np.full(len(Xtr[0][1]), 1), np.full(len(Xtr[1][1]), 2)])
Xtest, ytest = build(3)

print("=== class counts (y: 1=soon<=500ms, 0=later) ===")
print(f"  train runs1+2: n={len(ytrain)}  soon={ytrain.sum()}  later={(ytrain==0).sum()}")
print(f"  test  run3   : n={len(ytest)}  soon={ytest.sum()}  later={(ytest==0).sum()}")

pipe = make_pipeline(StandardScaler(),
                     LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
grid = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]},
                    cv=GroupKFold(2), scoring="roc_auc")
grid.fit(Xtrain, ytrain, groups=groups)          # C chosen on TRAIN only (run1 vs run2)
print(f"\n  chosen C = {grid.best_params_['logisticregression__C']}  (inner CV AUC {grid.best_score_:.3f})")

proba = grid.predict_proba(Xtest)[:, 1]
pred = (proba >= 0.5).astype(int)
auc = roc_auc_score(ytest, proba)
bacc = balanced_accuracy_score(ytest, pred)

# cue-only baseline: cue is identical every trial -> constant/base-rate predictor
maj = int(ytrain.mean() >= 0.5)
base_bacc = balanced_accuracy_score(ytest, np.full(len(ytest), maj))

print("\n=== HELD-OUT RESULTS (run-3, tested once) ===")
print(f"  EEG logistic regression : AUC = {auc:.3f}   balanced-acc = {bacc:.3f}")
print(f"  cue-only baseline       : AUC = 0.500 (no per-trial info)   balanced-acc = {base_bacc:.3f}")
print(f"  n_test={len(ytest)} (soon={ytest.sum()}, later={(ytest==0).sum()})")
