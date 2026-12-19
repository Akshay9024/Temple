"""PHASE 5 — continuous pseudo-online replay (sub-02..25). Causal streaming of run-3,
trailing 500 ms window every 25 ms. Models trained on cached runs1+2 features (no retrain of definition).
No future samples / annotations / cue timestamps as detector inputs. Annotations: offline scoring only.
"""
import time, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import mne

RAWD = Path("/Volumes/Ak_T7/Temple/data/spellitout")
FEAT = RAWD / "phase4" / "features"
OUT = RAWD / "phase5"; OUT.mkdir(parents=True, exist_ok=True)
PICKS = ["FCz", "Cz", "C3", "C4", "EOG"]
F4 = [f"f{i}" for i in range(32)]; F2 = [f"f{i}" for i in range(8, 24)]; FEOG = [f"f{i}" for i in range(32, 40)]
WIN, HOP, WARM = 0.5, 0.025, 5.0
subs = [f"sub-{i:02d}" for i in range(2, 26)]
base = {s: pd.read_csv(FEAT/f"{s}_p2.csv").pipe(lambda d: d[d.wtype.isin(["pos","easy","anticip"])].reset_index(drop=True)) for s in subs}


CTX = 3.0  # pre-context (matches training feats_window)
def causal(sos, x): return sosfilt(sos, x, zi=sosfilt_zi(sos)[:, None]*x[:, :1])[0] if x.ndim == 2 else sosfilt(sos, x, zi=sosfilt_zi(sos)*x[0])[0]
_FILTS = {}
def _filts(sf):
    if sf not in _FILTS:
        _FILTS[sf] = dict(notch=tf2sos(*iirnotch(50, 30, sf)), bp=butter(4, [0.1, 40], "band", fs=sf, output="sos"),
                          low=butter(4, 5, "low", fs=sf, output="sos"), mu=butter(4, [8, 13], "band", fs=sf, output="sos"),
                          beta=butter(4, [13, 30], "band", fs=sf, output="sos"))
    return _FILTS[sf]


def stream_feats(x, sf, ends):
    """FAITHFUL per-window extraction matching training exactly: filter [e-WIN-CTX, e] (2D, zi-init),
    take last WIN. Causal, no future samples. x:(C,N)."""
    fl = _filts(sf); W = int(WIN*sf); Wc = int((WIN+CTX)*sf); C = x.shape[0]
    tnorm = np.linspace(0, 1, W); tc = tnorm - tnorm.mean(); tden = (tc**2).sum()
    out = np.zeros((len(ends), C*8))
    for i, e in enumerate(ends):
        seg = x[:, max(0, e-Wc):e]
        xf = causal(fl["bp"], causal(fl["notch"], seg))
        slow = causal(fl["low"], xf)[:, -W:]; mub = causal(fl["mu"], xf)[:, -W:]; beb = causal(fl["beta"], xf)[:, -W:]
        for c in range(C):
            sl = slow[c]; bins = sl[:(W//5)*5].reshape(5, -1).mean(1)
            slope = (tc*(sl-sl.mean())).sum()/tden
            out[i, c*8:c*8+8] = list(bins)+[slope, np.log(np.mean(mub[c]**2)+1e-12), np.log(np.mean(beb[c]**2)+1e-12)]
    return out


def events(sub, run):
    ev = pd.read_csv(RAWD/f"raw/{sub}/{sub}_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); return ev


def timeline(ev):
    """Return targets (first repetition_word onsets) and non-speech period intervals by type."""
    tgt = []; fix = []; lis = []; prep = []; speech = []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        f = g[g.trial_type == "fixation"]; lcf = g[g.phase == "sentence_listening"]
        te = g[g.trial_type == "trial_end"].onset
        if len(c) == 0 or len(w) == 0: continue
        cue = float(c.iloc[0]); on = float(w.min()); tgt.append(on)
        if len(f): fo = float(f.onset.iloc[0]); fix.append((fo, fo+float(f.duration.iloc[0])))  # annotated duration (~2.0 s), not a 1.5 s guess
        if len(lcf):  # listening: audio onset -> last listening_WORD onset+duration (not the long listening_cue, not just onset)
            lo = pd.to_numeric(lcf.onset); lw = lcf[lcf.trial_type == "listening_word"]
            wend = float((pd.to_numeric(lw.onset) + pd.to_numeric(lw.duration, errors="coerce").fillna(0.0)).max()) if len(lw) else float(lo.max())
            lis.append((float(lo.min()), wend))
        prep.append((cue, on))                               # [cue, onset): preparation (non-speech)
        end = float(te.iloc[0]) if len(te) else on+5
        speech.append((on, end))                             # ongoing speech -> excluded
    return np.array(tgt), fix, lis, prep, speech


def detect(prob, tvec, alpha=0.3, thr=0.5, refr=1.5):
    """Causal EMA smoothing + threshold + refractory. Returns alert times."""
    s = 0.0; alerts = []; last = -1e9
    for p, t in zip(prob, tvec):
        s = alpha*p + (1-alpha)*s
        if s >= thr and t-last >= refr:
            alerts.append(t); last = t
    return alerts


def _union_dur(ivs, t0, t1):
    seg = sorted((max(t0, lo), min(t1, hi)) for lo, hi in ivs if min(t1, hi) > max(t0, lo))
    tot = 0.0; cur = None
    for lo, hi in seg:
        if cur is None or lo > cur[1]:
            if cur: tot += cur[1]-cur[0]
            cur = [lo, hi]
        else: cur[1] = max(cur[1], hi)
    if cur: tot += cur[1]-cur[0]
    return tot


def score(alerts, tgt, fix, lis, prep, speech, t0, t1):
    alerts = np.array(alerts)
    def inany(a, ivs): return any(lo <= a < hi for lo, hi in ivs)
    posw = [(on-0.5, on) for on in tgt]
    # detection: first alert in [onset-0.5, onset); one-to-one; extra alerts in a used window are duplicates
    det = 0; warns = []; used = np.zeros(len(alerts), bool); dup = 0
    for on in tgt:
        cand = [i for i, a in enumerate(alerts) if on-0.5 <= a < on]
        if cand:
            used[cand[0]] = True; det += 1; warns.append(on-alerts[cand[0]]); dup += len(cand)-1
    # false alarms: alerts outside positive windows AND outside ongoing speech
    excl = posw + speech
    fa = {"fixation": 0, "listening": 0, "prep": 0, "other": 0}
    for a in alerts:
        if inany(a, excl): continue
        if inany(a, fix): fa["fixation"] += 1
        elif inany(a, lis): fa["listening"] += 1
        elif inany(a, prep): fa["prep"] += 1
        else: fa["other"] += 1
    # eligible negative exposure = scored span minus (speech + positive windows)
    neg = (t1-t0) - _union_dur(excl, t0, t1)
    return det, warns, fa, max(neg, 1e-6)/60, dup


def main():
    allb = pd.concat(base.values(), ignore_index=True)
    rows = []; lat_samples = []
    for s in subs:
        cal = base[s]; cal12 = cal[cal.run.isin([1, 2])]
        order = list(dict.fromkeys(zip(cal12.sort_values(["run", "trial"]).run, cal12.sort_values(["run", "trial"]).trial)))
        cal20 = cal12[[(r, t) in set(order[:20]) for r, t in zip(cal12.run, cal12.trial)]]
        models = {}
        for nm, cols, train in [("4ch_b40", F4, cal12), ("4ch_b20", F4, cal20), ("2ch_b40", F2, cal12), ("EOG_b40", FEOG, cal12)]:
            sc = StandardScaler().fit(train[cols].values)
            lr = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(train[cols].values), train.label.values)
            models[nm] = (sc, lr, cols)
        # zero-calibration population model (trained on other participants), 4ch
        popd = allb[allb["sub"] != s]
        scp = StandardScaler().fit(popd[F4].values)
        lrp = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(scp.transform(popd[F4].values), popd.label.values)
        models["pop_4ch"] = (scp, lrp, F4)
        # run-3 stream
        raw = mne.io.read_raw_brainvision(RAWD/f"raw/{s}/{s}_ses-01_task-overt_run-03_eeg.vhdr", preload=True, verbose="ERROR")
        sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
        x = raw.get_data(picks=[nmap[p.lower()] for p in PICKS]) * 1e6
        N = x.shape[1]; W = int(WIN*sf); hop = int(HOP*sf)
        ends = np.arange(int(WARM*sf)+W, N, hop)
        tvec = ends/sf
        F = stream_feats(x, sf, ends)
        ev = events(s, 3); tgt, fix, lis, prep, speech = timeline(ev)
        t0, t1 = tvec[0], tvec[-1]
        IDX = {"4ch_b40": list(range(32)), "4ch_b20": list(range(32)), "pop_4ch": list(range(32)),
               "2ch_b40": list(range(8, 24)), "EOG_b40": list(range(32, 40))}
        for nm, (sc, lr, cols) in models.items():
            idx = IDX[nm]
            prob = lr.predict_proba(sc.transform(F[:, idx]))[:, 1]
            # sens-FA curve over thresholds
            curve = []
            for thr in np.round(np.arange(0.30, 0.91, 0.05), 2):
                al = detect(prob, tvec, thr=thr)
                det, warns, fa, neg, dup = score(al, tgt, fix, lis, prep, speech, t0, t1)
                fam = sum(fa.values())/neg if neg > 0 else np.nan
                rows.append(dict(sub=s, model=nm, thr=thr, sens=det/len(tgt), fa_per_min=fam,
                                 med_warn=np.median(warns)*1000 if warns else np.nan,
                                 pct100=100*np.mean([w >= 0.1 for w in warns]) if warns else 0,
                                 pct200=100*np.mean([w >= 0.2 for w in warns]) if warns else 0,
                                 pct300=100*np.mean([w >= 0.3 for w in warns]) if warns else 0,
                                 fa_fix=fa["fixation"], fa_lis=fa["listening"], fa_prep=fa["prep"], fa_other=fa["other"],
                                 neg_min=neg, n_det=det, n_tgt=len(tgt), dup=dup))
        # latency: time feature extraction + inference for single update
        sc, lr, _ = models["4ch_b40"]
        for _ in range(100):
            e = ends[len(ends)//2]; t = time.perf_counter()
            ff = stream_feats(x, sf, [e])
            lr.predict_proba(sc.transform(ff[:, :32]))
            lat_samples.append((time.perf_counter()-t)*1000)
        print(f"  done {s}", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT/"phase5_curve.csv", index=False)
    lat = np.array(lat_samples)
    json.dump(dict(median_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)), p99_ms=float(np.percentile(lat, 99)),
                   model_floats=41, rt_factor=float(25/np.median(lat))), open(OUT/"phase5_latency.json", "w"))
    print("latency ms median/p95/p99:", np.median(lat), np.percentile(lat, 95), np.percentile(lat, 99))
    print("[saved] phase5_curve.csv, phase5_latency.json")


if __name__ == "__main__":
    main()
