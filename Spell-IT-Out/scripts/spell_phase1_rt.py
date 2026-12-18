"""SUPPLEMENTARY (Phase-1 family, separate from Phase-2) — continuous RT regression from pre-cue EEG.
Ridge on [cue-1.0, cue) central 4ch features -> RT (s). MAE, Spearman vs train-median baseline.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error
import mne

D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
CH = ["FCz", "Cz", "C3", "C4"]; WIN, CTX = 1.0, 3.0


def causal(sos, x): return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def ch_feats(x, sf):
    bp = butter(4, [0.1, 40], "band", fs=sf, output="sos"); low = butter(4, 5, "low", fs=sf, output="sos")
    mu = butter(4, [8, 13], "band", fs=sf, output="sos"); beta = butter(4, [13, 30], "band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN*sf); s = slice(-w, None); xf = causal(bp, causal(notch, x))
    slow = causal(low, xf)[s]; bins = slow[:(len(slow)//5)*5].reshape(5, -1).mean(1)
    slope = np.polyfit(np.linspace(0, 1, len(slow)), slow, 1)[0]
    return list(bins) + [slope, np.log(np.mean(causal(mu, xf)[s]**2)+1e-12), np.log(np.mean(causal(beta, xf)[s]**2)+1e-12)]


def extract(run):
    raw = mne.io.read_raw_brainvision(D/f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}; pk = [nmap[c.lower()] for c in CH]
    ev = pd.read_csv(D/f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); X, y, rr = [], [], []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        if len(c) == 0 or len(w) == 0 or float(c.iloc[0])-CTX < 0: continue
        cue = float(c.iloc[0]); rt = float(w.min())-cue
        seg = raw.get_data(picks=pk, start=int((cue-CTX)*sf), stop=int(cue*sf))*1e6
        X.append(sum((ch_feats(seg[j], sf) for j in range(len(CH))), [])); y.append(rt); rr.append(run)
    return np.array(X), np.array(y), np.array(rr)


Xs, ys, rs = zip(*[extract(r) for r in (1, 2, 3)])
X = np.vstack(Xs); y = np.concatenate(ys); runs = np.concatenate(rs)


def fit(Xtr, ytr, gtr, Xte):
    pipe = make_pipeline(StandardScaler(), Ridge())
    gs = GridSearchCV(pipe, {"ridge__alpha": [1, 10, 100, 1000, 10000]}, cv=GroupKFold(2),
                      scoring="neg_mean_absolute_error")
    gs.fit(Xtr, ytr, groups=gtr); return gs.predict(Xte), gs.best_params_["ridge__alpha"]


def report(tag, tr, te):
    pred, al = fit(X[tr], y[tr], runs[tr], X[te])
    base = np.full(te.sum(), np.median(y[tr]))
    rho, p = spearmanr(y[te], pred)
    print(f"  {tag}: alpha={al:<6} EEG-Ridge MAE={mean_absolute_error(y[te],pred)*1000:5.1f}ms  "
          f"Spearman r={rho:+.2f} (p={p:.2f}) | median-baseline MAE={mean_absolute_error(y[te],base)*1000:5.1f}ms")


print("=== Ridge RT regression (pre-cue EEG -> continuous RT), SUPPLEMENTARY ===")
print("train runs 1+2, test run 3:")
report("run3 ", runs != 3, runs == 3)
print("leave-one-run-out:")
for h in (1, 2, 3):
    report(f"run{h} ", runs != h, runs == h)
print(f"\nRT spread (all): median={np.median(y)*1000:.0f}ms IQR={np.percentile(y,75)*1000-np.percentile(y,25)*1000:.0f}ms")
