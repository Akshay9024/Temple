"""PHASE 2 VALIDATION AUDIT (sub-01). Preserves existing results/config. No tuning, no new participants.
Reuses cached phase2_features.csv; window times recomputed from events. No neural-origin claims.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

RNG = np.random.default_rng(0)
D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/outputs/phase2")
DF = pd.read_csv(OUT / "phase2_features.csv")
CGRID = {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}
WIN, CTX = 0.5, 3.0
F4 = [f"f{i}" for i in range(32)]          # FCz,Cz,C3,C4
FEOG = [f"f{i}" for i in range(32, 40)]    # EOG
FALL = [f"f{i}" for i in range(40)]
EOG_SLOW = [f"f{i}" for i in range(32, 38)]   # 5 bins + slope (0.1-5 Hz stream)
EOG_HIGH = [f"f{i}" for i in range(38, 40)]   # mu + beta band power


# ---------- (1) counts + dropped fixation windows ----------
print("==================== (1) COUNTS & DROPPED FIXATION WINDOWS ====================")
tab = DF[DF.wtype.isin(["pos", "easy", "anticip"])].pivot_table(
    index="run", columns="wtype", values="label", aggfunc="count", fill_value=0)
print(tab.to_string())
print(f"  totals: {DF[DF.wtype.isin(['pos','easy','anticip'])].groupby('wtype').size().to_dict()}")

dropped = []
for run in (1, 2, 3):
    ev = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"])
    import mne
    dur = mne.io.read_raw_brainvision(D/f"sub-01_ses-01_task-overt_run-0{run}_eeg.vhdr", verbose="ERROR").times[-1]
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a":
            continue
        fx = g[g.trial_type == "fixation"].onset
        if len(fx) == 0:
            continue
        fix = float(fx.iloc[0]); a = fix + 1.0; b = fix + 1.5
        if a - CTX < 0 or b > dur:
            dropped.append((run, int(ti), round(fix, 2), round(a-CTX, 2), round(b, 2), round(dur, 1)))
print("  dropped easy/fixation windows (run,trial,fix_onset,win_start-CTX,win_end,rec_dur):")
for d in dropped:
    print(f"    {d}  -> {'start-CTX<0 (not enough causal pre-context)' if d[3]<0 else 'end>recording'}")
print("  => the 3 drops are early-trial fixations whose [fix-2.0 s] pre-filter context precedes t=0;")
print("     n_test=59 (run3: 20 pos+19 easy+20 anticip), pos-vs-easy n=39, pos-vs-anticip n=40 all follow from this.")


def fit_loro(cols, df):
    """LORO: each run predicted by a model trained on the other two (nested C). Returns per-row OOF proba."""
    oof = np.full(len(df), np.nan)
    for hold in (1, 2, 3):
        tr = df.run.values != hold; te = df.run.values == hold
        pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
        gs = GridSearchCV(pipe, CGRID, cv=GroupKFold(2), scoring="roc_auc")
        gs.fit(df.loc[tr, cols].values, df.label.values[tr], groups=df.run.values[tr])
        oof[te] = gs.predict_proba(df.loc[te, cols].values)[:, 1]
    return oof


def per_run_report(df, oof, tag):
    print(f"\n[{tag}]  per-run (LORO out-of-fold)")
    rows = []
    for run in (1, 2, 3):
        m = df.run.values == run
        sub = df[m]; p = oof[m]
        y = sub.label.values
        auc_all = roc_auc_score(y, p)
        bacc = balanced_accuracy_score(y, (p >= 0.5).astype(int))
        # pos vs fixation / pos vs anticipation using SAME pooled predictions
        fe = sub.wtype.isin(["pos", "easy"]).values
        fa = sub.wtype.isin(["pos", "anticip"]).values
        auc_fix = roc_auc_score(sub.label.values[fe], p[fe])
        auc_ant = roc_auc_score(sub.label.values[fa], p[fa])
        rows.append((run, auc_all, bacc, auc_fix, auc_ant))
        print(f"   run{run}: AUROC(all)={auc_all:.3f} bacc={bacc:.3f} | vs-fixation={auc_fix:.3f} vs-anticip={auc_ant:.3f}")
    arr = np.array([r[1:] for r in rows])
    print(f"   MEAN : AUROC(all)={arr[:,0].mean():.3f} bacc={arr[:,1].mean():.3f} "
          f"| vs-fixation={arr[:,2].mean():.3f} vs-anticip={arr[:,3].mean():.3f}")
    return {r[0]: r[1] for r in rows}  # run -> auc_all


base = DF[DF.wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True)
print("\n==================== (2)+(3) LORO: EEG-only, EOG-only, EEG+EOG (combined=diagnostic) ====================")
oof_eeg = fit_loro(F4, base);  a_eeg = per_run_report(base, oof_eeg, "EEG-only 4ch")
oof_eog = fit_loro(FEOG, base); a_eog = per_run_report(base, oof_eog, "EOG-only")
oof_cmb = fit_loro(FALL, base); a_cmb = per_run_report(base, oof_cmb, "EEG+EOG (diagnostic only)")
print("\n  paired per-run AUROC differences:")
for run in (1, 2, 3):
    print(f"   run{run}: EOG-EEG={a_eog[run]-a_eeg[run]:+.3f}  (EEG+EOG)-EEG={a_cmb[run]-a_eeg[run]:+.3f}")
print(f"   mean : EOG-EEG={np.mean([a_eog[r]-a_eeg[r] for r in (1,2,3)]):+.3f}  "
      f"(EEG+EOG)-EEG={np.mean([a_cmb[r]-a_eeg[r] for r in (1,2,3)]):+.3f}")

# ---------- (4) non-EEG baseline: "has repetition cue occurred by window end?" ----------
print("\n==================== (4) NON-EEG BASELINE: cue occurred by window end? ====================")
cueocc = []
for run in (1, 2, 3):
    ev = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"])
    meta = {}
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a":
            continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        f = g[g.trial_type == "fixation"].onset
        if len(c) and len(w) and len(f):
            meta[int(ti)] = (float(c.iloc[0]), float(w.min()), float(f.iloc[0]))
    for _, r in base[base.run == run].iterrows():
        cue, onset, fix = meta[r.trial]
        end = {"pos": onset, "easy": fix+1.5, "anticip": cue-1.0}[r.wtype]
        cueocc.append(int(end > cue))
base = base.assign(cue_occurred=cueocc)
print(f"  feature value by window type: {base.groupby('wtype').cue_occurred.mean().to_dict()}")
auc_cue = roc_auc_score(base.label.values, base.cue_occurred.values)
acc_cue = (base.cue_occurred.values == base.label.values).mean()
print(f"  AUROC = {auc_cue:.3f}   accuracy = {acc_cue:.3f}  -> positives end AFTER the cue, negatives BEFORE it.")
print("  => the pos/neg split is (near-)perfectly separable by cue timing alone, with NO EEG. Temporal confound.")

# ---------- (5) matched triplets + trial-preserving permutation ----------
print("\n==================== (5) MATCHED TRIPLETS + TRIAL-LEVEL PERMUTATION ====================")
cnt = base.groupby(["run", "trial"]).wtype.nunique()
full = cnt[cnt == 3].index
trip = base.set_index(["run", "trial"]).loc[full].reset_index()
print(f"  complete triplets: {len(full)} trials ({len(trip)} windows); dropped {60-len(full)} incomplete trials")
tr = trip.run.isin([1, 2]).values; te = trip.run.values == 3
pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))
gs = GridSearchCV(pipe, CGRID, cv=GroupKFold(2), scoring="roc_auc")
gs.fit(trip.loc[tr, F4].values, trip.label.values[tr], groups=trip.run.values[tr])
obs = roc_auc_score(trip.label.values[te], gs.predict_proba(trip.loc[te, F4].values)[:, 1])
print(f"  EEG-4ch train1+2/test3 on triplets: AUROC={obs:.3f}")
print("  permutation scheme: WITHIN each trial, randomly choose which of {pos,easy,anticip} is labelled 1")
print("    -> preserves 1:2 base rate, trial grouping and repeated-sentence structure (sentence ties to trial).")
NP = 1000; null = np.empty(NP)
gidx = trip.groupby(["run", "trial"]).indices
for k in range(NP):
    yp = np.zeros(len(trip), int)
    for idx in gidx.values():
        yp[idx[RNG.integers(len(idx))]] = 1
    g2 = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                      CGRID, cv=GroupKFold(2), scoring="roc_auc")
    g2.fit(trip.loc[tr, F4].values, yp[tr], groups=trip.run.values[tr])
    null[k] = roc_auc_score(yp[te], g2.predict_proba(trip.loc[te, F4].values)[:, 1])
print(f"  observed={obs:.3f}  null mean={null.mean():.3f} sd={null.std():.3f} p95={np.percentile(null,95):.3f}  "
      f"p={(1+(null>=obs).sum())/(1+NP):.3f}")

# ---------- (6) EOG slow-band vs high-band (no origin claim) ----------
print("\n==================== (6) EOG slow-band vs high-band features (LORO; NO origin claim) ====================")
a_slow = per_run_report(base.reset_index(drop=True), fit_loro(EOG_SLOW, base), "EOG slow-band (bins+slope)")
a_high = per_run_report(base.reset_index(drop=True), fit_loro(EOG_HIGH, base), "EOG high-band (mu+beta power)")
print("  (band labels are descriptive only; physiological origin is NOT inferred from frequency.)")
