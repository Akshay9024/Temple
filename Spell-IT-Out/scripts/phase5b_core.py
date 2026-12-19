"""Phase 5B core worker — OOF calibration thresholds (run1<->run2), frozen eval on run3."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import mne
import phase5_replay as P

MODELS = {"4ch_b40": list(range(32)), "EOG_b40": list(range(32, 40)), "2ch_b40": list(range(8, 24))}
COLS = {"4ch_b40": P.F4, "EOG_b40": P.FEOG, "2ch_b40": P.F2}
FROZEN = ("4ch_b40", "EOG_b40")
TARGETS = [0.5, 1.0, 2.0]
GRID = np.round(np.arange(0.30, 0.981, 0.01), 2)


def fit(df, cols):
    sc = StandardScaler().fit(df[cols].values)
    lr = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(df[cols].values), df.label.values)
    return sc, lr


def stream(sub, run):
    raw = mne.io.read_raw_brainvision(P.RAWD/f"raw/{sub}/{sub}_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
    x = raw.get_data(picks=[nmap[p.lower()] for p in P.PICKS])*1e6
    N = x.shape[1]; W = int(0.5*sf); hop = int(0.025*sf); E = np.arange(int(5*sf)+W, N, hop)
    assert (E <= N).all() and E[0] >= int(5*sf)+W                 # causal: ends within data, after warm-up
    return P.stream_feats(x, sf, E), E/sf, N/sf


def eval_thr(prob, tv, tl, thr):
    al = P.detect(prob, tv, thr=thr)
    det, warns, fa, neg, dup = P.score(al, *tl, tv[0], tv[-1])
    return al, det, warns, fa, neg, dup


def worker(sub, models=FROZEN):
    # cached training windows
    cal = P.base[sub]; r1 = cal[cal.run == 1]; r2 = cal[cal.run == 2]; c12 = cal[cal.run.isin([1, 2])]
    F1, tv1, dur1 = stream(sub, 1); F2, tv2, dur2 = stream(sub, 2); F3, tv3, dur3 = stream(sub, 3)
    tl1 = P.timeline(P.events(sub, 1)); tl2 = P.timeline(P.events(sub, 2)); tl3 = P.timeline(P.events(sub, 3))
    out = []
    for m in models:
        idx = MODELS[m]; cols = COLS[m]
        scA, lrA = fit(r1, cols); prob2 = lrA.predict_proba(scA.transform(F2[:, idx]))[:, 1]   # OOF run2
        scB, lrB = fit(r2, cols); prob1 = lrB.predict_proba(scB.transform(F1[:, idx]))[:, 1]   # OOF run1
        scD, lrD = fit(c12, cols); prob3 = lrD.predict_proba(scD.transform(F3[:, idx]))[:, 1]  # deployed
        # OOF threshold selection
        ntg = len(tl1[0])+len(tl2[0])
        rowsel = {}
        for th in GRID:
            _, d1, _, f1, n1, _ = eval_thr(prob1, tv1, tl1, th)
            _, d2, _, f2, n2, _ = eval_thr(prob2, tv2, tl2, th)
            rowsel[th] = ((d1+d2)/ntg, (sum(f1.values())+sum(f2.values()))/(n1+n2))
        for tgt in TARGETS:
            ok = [(th, s) for th, (s, fa) in rowsel.items() if fa <= tgt]
            thstar = max(ok, key=lambda z: z[1])[0] if ok else max(GRID)  # if none meet, lowest-FA (highest θ)
            oof_sens, oof_fa = rowsel[thstar]
            # frozen eval on run3
            al, det, warns, fa, neg, dup = eval_thr(prob3, tv3, tl3, thstar)
            n_tgt = len(tl3[0]); hits = det
            fa_tot = sum(fa.values()); unmatched = len(al)-hits
            out.append(dict(sub=sub, model=m, target=tgt, thr=round(float(thstar), 2), fallback=not ok,
                            oof_sens=oof_sens, oof_fa=oof_fa, n_onsets=n_tgt,
                            hits=hits, misses=n_tgt-hits, fa_total=fa_tot, achieved_fa_min=fa_tot/neg,
                            precision=hits/(hits+fa_tot) if hits+fa_tot else np.nan,
                            unmatched=unmatched, unmatched_per_min=unmatched/dur3*60,
                            neg_min=neg, dup=dup, dur_min=dur3/60,
                            hit50=int(sum(w >= 0.05 for w in warns)), hit100=int(sum(w >= 0.10 for w in warns)),
                            hit200=int(sum(w >= 0.20 for w in warns)), hit300=int(sum(w >= 0.30 for w in warns)),
                            med_warn=float(np.median(warns)*1000) if warns else np.nan,
                            iqr_warn=float((np.percentile(warns, 75)-np.percentile(warns, 25))*1000) if len(warns) > 1 else np.nan,
                            fa_fix=fa["fixation"], fa_lis=fa["listening"], fa_prep=fa["prep"], fa_other=fa["other"]))
        # disabled detector reference
        out.append(dict(sub=sub, model=m, target="disabled", thr=1.01, n_onsets=len(tl3[0]), hits=0, misses=len(tl3[0]),
                        fa_total=0, achieved_fa_min=0.0, precision=np.nan, unmatched=0, unmatched_per_min=0.0,
                        neg_min=np.nan, dup=0, dur_min=dur3/60, hit50=0, hit100=0, hit200=0, hit300=0,
                        med_warn=np.nan, iqr_warn=np.nan, fa_fix=0, fa_lis=0, fa_prep=0, fa_other=0))
    return out
