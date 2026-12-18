"""PHASE 3 (supplementary) — fixed-cue speech-timing control, sub-01.
Decision = cue+250 ms; EEG window [cue-250, cue+250); label soon(RT<0.5)/later(RT>=0.5),
exclude RT<=0.25. Windows generated directly from raw EEG + events (no external CSV).
No new participants, no deep learning, no feature engineering, no test-driven tuning.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
import mne

RNG = np.random.default_rng(0)
D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
P2 = Path("/Volumes/Ak_T7/Temple/data/spellitout/outputs/phase2/phase2_features.csv")
CH = ["FCz", "Cz", "C3", "C4", "EOG"]
WIN, CTX = 0.5, 3.0
DEC = 0.25           # decision at cue+250 ms = window end
CGRID = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}
F4 = [f"f{i}" for i in range(32)]; FEOG = [f"f{i}" for i in range(32, 40)]; FALL = [f"f{i}" for i in range(40)]


def causal(sos, x): return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def ch_feats(x, sf, end_idx):
    bp = butter(4, [0.1, 40], "band", fs=sf, output="sos"); low = butter(4, 5, "low", fs=sf, output="sos")
    mu = butter(4, [8, 13], "band", fs=sf, output="sos"); beta = butter(4, [13, 30], "band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN*sf); s = slice(end_idx-w, end_idx); xf = causal(bp, causal(notch, x))
    slow = causal(low, xf)[s]; bins = slow[:(len(slow)//5)*5].reshape(5, -1).mean(1)
    slope = np.polyfit(np.linspace(0, 1, len(slow)), slow, 1)[0]
    return list(bins) + [slope, np.log(np.mean(causal(mu, xf)[s]**2)+1e-12), np.log(np.mean(causal(beta, xf)[s]**2)+1e-12)]


def extract(run):
    raw = mne.io.read_raw_brainvision(D/f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}; pk = [nmap[c.lower()] for c in CH]
    ev = pd.read_csv(D/f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); rows = []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        lw = g[g.trial_type == "listening_word"].onset; sid = g.stimulus_id.replace("n/a", pd.NA).dropna().unique()
        if len(c) == 0 or len(w) == 0: continue
        cue = float(c.iloc[0]); onset = float(w.min()); rt = onset - cue           # full precision
        if rt <= DEC: continue                                                      # exclude already-started
        dec = cue + DEC
        if dec - WIN - CTX < 0: continue
        seg = raw.get_data(picks=pk, start=int((dec-WIN-CTX)*sf), stop=int(dec*sf)) * 1e6
        feats = sum((ch_feats(seg[j], sf, seg.shape[1]) for j in range(len(CH))), [])
        rows.append(dict(run=run, trial=int(ti), sentence=sid[0] if len(sid) else "NA", rt=rt,
                         label=int(rt < 0.5), prep=cue - float(lw.max()) if len(lw) else np.nan,
                         **{f"f{i}": v for i, v in enumerate(feats)}))
    return pd.DataFrame(rows), raw, pk, sf


frames = []; raw1 = pk1 = sf1 = None
for r in (1, 2, 3):
    f, raw, pk, sf = extract(r); frames.append(f)
    if r == 1: raw1, pk1, sf1 = raw, pk, sf
DF = pd.concat(frames, ignore_index=True)

print("=== (1) soon/later counts (soon=RT<0.5, later=RT>=0.5; exclude RT<=0.25) ===")
for r in (1, 2, 3):
    s = DF[DF.run == r]; print(f"  run{r}: soon={int(s.label.sum())}/later={int((s.label==0).sum())}  (n={len(s)})")
print(f"  total: soon={int(DF.label.sum())}/later={int((DF.label==0).sum())}  expected 7/13, 9/11, 14/6; total 30/30")

# causal invariance: corrupt samples at/after decision time
cue1 = float(pd.read_csv(D/"sub-01_ses-01_task-overt_run-01_events.tsv", sep="\t", keep_default_na=False)
             .pipe(lambda d: d[d.trial_type == "repetition_cue"]).onset.iloc[0])
dec1 = cue1 + DEC
seg = raw1.get_data(picks=pk1, start=int((dec1-WIN-CTX)*sf1), stop=int((dec1+0.5)*sf1)) * 1e6
end = int((WIN+CTX)*sf1)
fc = ch_feats(seg[0], sf1, end); segc = seg.copy(); segc[:, end:] = RNG.normal(0, 1e4, segc[:, end:].shape)
fk = ch_feats(segc[0], sf1, end)
print(f"\n=== (4) causal invariance (corrupt samples >= decision time) max|Δ|={np.max(np.abs(np.array(fc)-np.array(fk))):.2e} "
      f"-> {'IDENTICAL' if np.allclose(fc, fk) else 'CHANGED'} ===")
print("  prep-duration def: repetition_cue_onset - last listening_word onset (silent reading/prep interval, s)")


def loro_feats(df, cols):
    oof = np.full(len(df), np.nan)
    for h in (1, 2, 3):
        tr = df.run.values != h; te = df.run.values == h
        gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                          CGRID, cv=GroupKFold(2), scoring="roc_auc")
        gs.fit(df.loc[tr, cols].values, df.label.values[tr], groups=df.run.values[tr])
        oof[te] = gs.predict_proba(df.loc[te, cols].values)[:, 1]
    return oof


def loro_senthist(df):
    oof = np.full(len(df), np.nan)
    for h in (1, 2, 3):
        tr = df.run.values != h; te = df.run.values == h
        m = df[tr].groupby("sentence").label.mean()
        oof[te] = df[te].sentence.map(m).fillna(df.label.values[tr].mean()).values
    return oof


def loro_baserate(df):
    oof = np.full(len(df), np.nan)
    for h in (1, 2, 3):
        tr = df.run.values != h; oof[df.run.values == h] = df.label.values[tr].mean()
    return oof


def report(df, oof, tag, mask=None):
    rows = []
    for r in (1, 2, 3):
        m = (df.run.values == r) if mask is None else ((df.run.values == r) & mask)
        y = df.label.values[m]; p = oof[m]
        if len(np.unique(y)) < 2:
            rows.append((r, np.nan, np.nan, np.nan, np.nan, None)); continue
        pred = (p >= 0.5).astype(int); cm = confusion_matrix(y, pred, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
        rows.append((r, roc_auc_score(y, p), balanced_accuracy_score(y, pred),
                     tp/(tp+fn) if tp+fn else np.nan, tn/(tn+fp) if tn+fp else np.nan, cm))
    a = np.nanmean([x[1] for x in rows]); b = np.nanmean([x[2] for x in rows])
    print(f"  [{tag:26}] mean AUROC={a:.3f} bacc={b:.3f} | "
          + " ".join(f"r{x[0]}:{x[1]:.2f}" for x in rows))
    return {x[0]: x[1] for x in rows}, rows


print("\n################ EXPERIMENT B — dedicated timing classification (nested LORO) ################")
cfgB = {}
cfgB["EEG-only(4ch)"], rowsB = report(DF, loro_feats(DF, F4), "EEG-only(4ch)")
cfgB["EOG-only"], _ = report(DF, loro_feats(DF, FEOG), "EOG-only")
cfgB["EEG+EOG(diag)"], _ = report(DF, loro_feats(DF, FALL), "EEG+EOG (diagnostic)")
cfgB["prep-only"], _ = report(DF, loro_feats(DF, ["prep"]), "prep-duration-only")
cfgB["EEG+prep"], _ = report(DF, loro_feats(DF, F4 + ["prep"]), "EEG+prep-duration")
cfgB["trial-index"], _ = report(DF, loro_feats(DF, ["trial"]), "trial-index-only")
cfgB["sentence-history"], _ = report(DF, loro_senthist(DF), "sentence-history-only")
cfgB["base-rate"], _ = report(DF, loro_baserate(DF), "base-rate (constant)")

print("\n  paired mean AUROC differences (Exp B):")
mean = lambda d: np.nanmean(list(d.values()))
print(f"   EOG-EEG={mean(cfgB['EOG-only'])-mean(cfgB['EEG-only(4ch)']):+.3f}  "
      f"(EEG+EOG)-EEG={mean(cfgB['EEG+EOG(diag)'])-mean(cfgB['EEG-only(4ch)']):+.3f}  "
      f"(EEG+prep)-prep={mean(cfgB['EEG+prep'])-mean(cfgB['prep-only']):+.3f}  "
      f"EEG-prep={mean(cfgB['EEG-only(4ch)'])-mean(cfgB['prep-only']):+.3f}")

print("\n################ EXPERIMENT A — frozen Phase-2 models on Phase-3 windows (no retrain/invert) ################")
P2DF = pd.read_csv(P2); P2base = P2DF[P2DF.wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True)
def frozen(cols):
    oof = np.full(len(DF), np.nan)
    for h in (1, 2, 3):
        tr2 = P2base.run.values != h
        gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                          CGRID, cv=GroupKFold(2), scoring="roc_auc")
        gs.fit(P2base.loc[tr2, cols].values, P2base.label.values[tr2], groups=P2base.run.values[tr2])
        te = DF.run.values == h
        oof[te] = gs.predict_proba(DF.loc[te, cols].values)[:, 1]   # P(Phase2-positive) scored vs soon/later
    return oof
report(DF, frozen(F4), "frozen EEG-only(4ch)")
report(DF, frozen(FEOG), "frozen EOG-only")
report(DF, frozen(FALL), "frozen EEG+EOG (diag)")

print("\n################ (4b) ROBUSTNESS: exclude |RT-0.5|<=20ms, re-score Exp B (no retrain) ################")
mask = (np.abs(DF.rt.values - 0.5) > 0.02)
print(f"  excluded trials (|RT-0.5|<=20ms): {int((~mask).sum())} (expected 13); remaining {int(mask.sum())}")
report(DF, loro_feats(DF, F4), "EEG-only (excl near-cutoff)", mask=mask)
report(DF, loro_feats(DF, FEOG), "EOG-only (excl near-cutoff)", mask=mask)

# full per-run detail for EEG-only Exp B (confusion matrices)
print("\n################ per-run detail — Exp B EEG-only(4ch) ################")
_, rows = report(DF, loro_feats(DF, F4), "EEG-only(4ch) detail")
for r, a, b, se, sp, cm in rows:
    print(f"   run{r}: AUROC={a:.3f} bacc={b:.3f} sens={se:.3f} spec={sp:.3f} cm={cm.tolist() if cm is not None else None}")
