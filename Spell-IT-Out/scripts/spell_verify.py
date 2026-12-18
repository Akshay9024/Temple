"""Phase-1 verification of the exploratory 0.976 AUC speech-timing result (sub-01).
Model/config/split preserved. No tuning on run-3. Treat 0.976 as exploratory.
"""
from pathlib import Path
import json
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
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/outputs"); OUT.mkdir(parents=True, exist_ok=True)
CENTRAL = ["FCz", "Cz", "C3", "C4"]
WIN, CTX, SOON = 1.0, 3.0, 0.5
CGRID = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}


def causal(sos, x):
    return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def feats_from_seg(seg, sf, end_idx):
    """Causal features over window [end_idx-w, end_idx). Causal => independent of seg[end_idx:]."""
    bp = butter(4, [0.1, 40], btype="band", fs=sf, output="sos")
    low = butter(4, 5, btype="low", fs=sf, output="sos")
    mu = butter(4, [8, 13], btype="band", fs=sf, output="sos")
    beta = butter(4, [13, 30], btype="band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN * sf); s = slice(end_idx - w, end_idx)
    out = []
    for ch in seg:
        x = causal(bp, causal(notch, ch))
        xw = x[s]; slow = causal(low, x)[s]
        bins = slow[: (len(slow)//5)*5].reshape(5, -1).mean(1)
        slope = np.polyfit(np.linspace(0, 1, len(slow)), slow, 1)[0]
        out += list(bins) + [slope, np.log(np.mean(causal(mu, x)[s]**2)+1e-12),
                             np.log(np.mean(causal(beta, x)[s]**2)+1e-12)]
    return np.array(out)


def extract(run):
    raw = mne.io.read_raw_brainvision(D / f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr",
                                      preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
    cpk = [nmap[p.lower()] for p in CENTRAL]; eogk = [nmap["eog"]]
    ev = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"])
    Xc, Xe, meta = [], [], []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a":
            continue
        c = g[g.trial_type == "repetition_cue"].onset
        rw = g[g.trial_type == "repetition_word"].onset
        lw = g[g.trial_type == "listening_word"].onset
        sid = g.stimulus_id.replace("n/a", pd.NA).dropna().unique()
        if len(c) == 0 or len(rw) == 0 or float(c.iloc[0]) - CTX < 0:
            continue
        cue = float(c.iloc[0]); rt = float(rw.min()) - cue
        prep = cue - float(lw.max()) if len(lw) else np.nan
        segc = raw.get_data(picks=cpk, start=int((cue-CTX)*sf), stop=int(cue*sf)) * 1e6
        sege = raw.get_data(picks=eogk, start=int((cue-CTX)*sf), stop=int(cue*sf)) * 1e6
        Xc.append(feats_from_seg(segc, sf, segc.shape[1]))
        Xe.append(feats_from_seg(sege, sf, sege.shape[1]))
        meta.append((run, int(ti), sid[0] if len(sid) else "NA", rt, int(rt <= SOON), prep))
    return np.array(Xc), np.array(Xe), meta, raw, cpk, sf


# ---- extract (once) ----
Xc1, Xe1, m1, raw1, cpk, sf = extract(1)
Xc2, Xe2, m2, *_ = extract(2)
Xc3, Xe3, m3, raw3, cpk3, sf3 = extract(3)
META = pd.DataFrame(m1 + m2 + m3, columns=["run", "trial", "sentence", "rt", "label", "prep"])
Xc = np.vstack([Xc1, Xc2, Xc3]); Xe = np.vstack([Xe1, Xe2, Xe3])
tr = META.run.isin([1, 2]).values; te = (META.run == 3).values


def fit_predict(X, train_mask, test_mask, groups):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
    gs = GridSearchCV(pipe, CGRID, cv=GroupKFold(2), scoring="roc_auc")
    gs.fit(X[train_mask], META.label.values[train_mask], groups=groups[train_mask])
    p = gs.predict_proba(X[test_mask])[:, 1]
    return p, gs


groups = META.run.values
proba, gs = fit_predict(Xc, tr, te, groups)
ytest = META.label.values[te]
pred = (proba >= 0.5).astype(int)
auc = roc_auc_score(ytest, proba); bacc = balanced_accuracy_score(ytest, pred)

# ---- (1) export predictions ----
pt = META[te].copy()
pt["proba"] = np.round(proba, 4); pt["pred"] = pred
pt = pt[["trial", "sentence", "rt", "label", "proba", "pred"]]
pt.to_csv(OUT / "verify_run3_predictions.csv", index=False)
print("=== (1) run-3 predictions (sorted by proba) ===")
print(pt.sort_values("proba").to_string(index=False))

# ---- (2) confusion matrix + AUC cross-check ----
cm = confusion_matrix(ytest, pred)
order = np.argsort(proba)
rank = np.argsort(order); pos = ytest == 1
auc_manual = (rank[pos].sum() - pos.sum()*(pos.sum()-1)/2) / (pos.sum()*(~pos).sum())
print(f"\n=== (2) confusion matrix (rows=true 0/1, cols=pred 0/1) ===\n{cm}")
print(f"  AUC sklearn={auc:.4f}  AUC manual(Mann-Whitney)={auc_manual:.4f}  bacc={bacc:.4f}  C={gs.best_params_}")

# ---- (3) feature-label alignment ----
print("\n=== (3) feature-label alignment (first 3 test rows) ===")
for i in np.where(te)[0][:3]:
    print(f"  row{i} run{META.run[i]} trial{META.trial[i]} label{META.label[i]} "
          f"Xc[0:3]={np.round(Xc[i][:3],2)}")
assert len(Xc) == len(META) == len(Xe), "row count mismatch"
print("  OK: rows aligned; n=", len(Xc))

# ---- (4) input provenance ----
print("\n=== (4) input provenance ===")
print("  features use ONLY pre-cue EEG window [cue-1.0s, cue); segment stop=int(cue*sf) (cue excluded)")
print("  X contains 32 central-EEG numbers/trial; sentence/trial/rt/prep are metadata, NOT in Xc")

# ---- (5) causal invariance: corrupt samples at/after cue ----
cue1 = float(pd.read_csv(D/"sub-01_ses-01_task-overt_run-01_events.tsv",sep="\t",keep_default_na=False)
             .pipe(lambda d: d[d.trial_type=="repetition_cue"]).onset.iloc[0])
POST = 0.5
seg = raw1.get_data(picks=cpk, start=int((cue1-CTX)*sf), stop=int((cue1+POST)*sf)) * 1e6
end = int(CTX*sf)
f_clean = feats_from_seg(seg, sf, end)
seg_corr = seg.copy(); seg_corr[:, end:] = RNG.normal(0, 1e4, seg_corr[:, end:].shape)
f_corr = feats_from_seg(seg_corr, sf, end)
print("\n=== (5) causal invariance (corrupt all samples >= cue) ===")
print(f"  max|Δfeature| = {np.abs(f_clean-f_corr).max():.3e}  -> {'IDENTICAL' if np.allclose(f_clean,f_corr) else 'CHANGED!'}")

# ---- (6) grouped permutation test (within-run label shuffle, full pipeline) ----
NP = 1000
null = np.empty(NP)
ylab = META.label.values.copy()
for k in range(NP):
    yp = ylab.copy()
    for r in (1, 2, 3):
        idx = np.where(META.run.values == r)[0]
        yp[idx] = RNG.permutation(yp[idx])
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
    gs2 = GridSearchCV(pipe, CGRID, cv=GroupKFold(2), scoring="roc_auc")
    gs2.fit(Xc[tr], yp[tr], groups=groups[tr])
    null[k] = roc_auc_score(yp[te], gs2.predict_proba(Xc[te])[:, 1])
pval = (1 + (null >= auc).sum()) / (1 + NP)
print(f"\n=== (6) grouped permutation test (n={NP}) ===")
print(f"  observed AUC={auc:.3f}  null mean={null.mean():.3f} sd={null.std():.3f} "
      f"p95={np.percentile(null,95):.3f}  p-value={pval:.3f}")

# ---- (7) baselines ----
print("\n=== (7) baselines on run-3 ===")
pe, _ = fit_predict(Xe, tr, te, groups)
print(f"  EOG-only           : AUC={roc_auc_score(ytest,pe):.3f}  bacc={balanced_accuracy_score(ytest,(pe>=.5).astype(int)):.3f}")
# sentence-history: test sentence -> mean train label of same sentence
train_mean = META[tr].groupby("sentence").label.mean()
ph = META[te].sentence.map(train_mean).fillna(META[tr].label.mean()).values
auc_h = roc_auc_score(ytest, ph)
print(f"  sentence-history   : AUC={auc_h:.3f}  bacc={balanced_accuracy_score(ytest,(ph>=.5).astype(int)):.3f}  "
      f"(same 20 sentences repeat across runs)")
# prep-pause duration (single feature)
pp, _ = fit_predict(META[["prep"]].values, tr, te, groups)
print(f"  prep-pause-duration: AUC={roc_auc_score(ytest,pp):.3f}  bacc={balanced_accuracy_score(ytest,(pp>=.5).astype(int)):.3f}")

# ---- (8) leave-one-run-out (exploratory) ----
print("\n=== (8) leave-one-run-out, central EEG (EXPLORATORY) ===")
for hold in (1, 2, 3):
    trm = META.run.values != hold; tem = META.run.values == hold
    p, _ = fit_predict(Xc, trm, tem, groups)
    yt = META.label.values[tem]
    print(f"  test run{hold}: AUC={roc_auc_score(yt,p):.3f}  bacc={balanced_accuracy_score(yt,(p>=.5).astype(int)):.3f}  "
          f"(n={tem.sum()}, soon={yt.sum()})")
print(f"\n[saved] {OUT/'verify_run3_predictions.csv'}")
