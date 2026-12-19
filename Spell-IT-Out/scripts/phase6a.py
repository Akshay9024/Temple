"""PHASE 6A — cue-matched speech-timing validation (sub-02..25; sub-01 excluded).
Frozen Phase-4B personalized-from-scratch LR (StandardScaler + L2 LR C=0.1 class_weight=balanced),
trained on runs 1+2 cached features; preprocessing/scaling/features unchanged. Run 3 = exploratory test.

Experiment A — matched-pair discrimination at identical cue-elapsed time.
Experiment B — cue-preserving RT-shuffle control on frozen Phase-5B 4ch@2.0 alarm streams.

No retraining, thresholding, EMA, or score inversion in Experiment A. Writes only phase6a_* files.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import phase5_replay as P
import phase5b_core as C

RES = Path(__file__).resolve().parent.parent / "results"
RESULTS = RES / "phase5b_results.csv"
SUBS = [f"sub-{i:02d}" for i in range(2, 26)]
MONT = {"4ch": list(range(32)), "2ch": list(range(8, 24)), "EOG": list(range(32, 40))}
COLS = {"4ch": P.F4, "2ch": P.F2, "EOG": P.FEOG}
HORIZONS = {0.250: 0.250, 0.100: 0.400, 0.200: 0.300}  # horizon_h -> required RT gap G (slow stays >500 ms)
NB = 10000
SEED = 20240617


def raw_run3(sub):
    raw = mne.io.read_raw_brainvision(P.RAWD / f"raw/{sub}/{sub}_ses-01_task-overt_run-03_eeg.vhdr",
                                      preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
    x = raw.get_data(picks=[nmap[p.lower()] for p in P.PICKS]) * 1e6
    return x, sf


def trials(sub):
    e = P.events(sub, 3); e["duration"] = pd.to_numeric(e["duration"]); out = []
    for ti, g in e.groupby("trial_index"):
        if ti in ("n/a", "trial_type"):
            continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        te = g[g.trial_type == "trial_end"].onset
        if len(c) == 0 or len(w) == 0:
            continue
        cue = float(c.iloc[0]); on = float(w.min())
        end = float(te.iloc[0]) if len(te) else on + 5
        out.append((str(ti), cue, on, on - cue, end))
    return out  # (trial_id, cue, onset, RT, trial_end)


def match_pairs(tr, G):
    """Max-cardinality trial-disjoint fast/slow pairs with RT_slow - RT_fast > G. RT/id-only, deterministic."""
    s = sorted(tr, key=lambda r: (r[3], r[0])); rt = [r[3] for r in s]; n = len(s); best = 0
    for k in range(1, n // 2 + 1):
        if all(rt[n - k + i] - rt[i] > G for i in range(k)):
            best = k
    return [(s[i], s[n - best + i]) for i in range(best)]  # (fast, slow)


def worker(args):
    sidx, sub = args
    frozen = pd.read_csv(RESULTS); frozen["target"] = frozen["target"].astype(str)
    x, sf = raw_run3(sub); N = x.shape[1]
    c12 = P.base[sub][P.base[sub].run.isin([1, 2])]
    mdl = {m: C.fit(c12, COLS[m]) for m in MONT}  # frozen personalized models

    # ---------- Experiment A ----------
    tr = trials(sub); expA = []
    for h, G in HORIZONS.items():
        pairs = match_pairs(tr, G)
        for pid, (f, sl) in enumerate(pairs):
            offset = f[3] - h  # cue-relative decision offset (RT_fast - h), identical for both
            ef = f[1] + offset; es = sl[1] + offset  # absolute decision (window-end) times
            assert ef <= f[2] and es <= sl[2], "future leakage: window end after speech onset"
            sf_e = int(round(ef * sf)); ss_e = int(round(es * sf))
            assert 0 < sf_e <= N and 0 < ss_e <= N and sf_e <= int(round(f[2] * sf)) and ss_e <= int(round(sl[2] * sf))
            feats = P.stream_feats(x, sf, [sf_e, ss_e])  # (2,40) exact-sample causal windows
            row = dict(sub=sub, horizon=h, G=G, pair=pid, rt_fast=f[3], rt_slow=sl[3],
                       t2s_fast=f[2] - ef, t2s_slow=sl[2] - es)
            for m, idx in MONT.items():
                sc, lr = mdl[m]; pr = lr.predict_proba(sc.transform(feats[:, idx]))[:, 1]
                row[f"p_fast_{m}"] = float(pr[0]); row[f"p_slow_{m}"] = float(pr[1])
            expA.append(row)

    # ---------- Experiment B ----------
    W = int(0.5 * sf); hop = int(0.025 * sf); E = np.arange(int(5 * sf) + W, N, hop); tv = E / sf
    F3 = P.stream_feats(x, sf, E)
    sc4, lr4 = mdl["4ch"]; prob3 = lr4.predict_proba(sc4.transform(F3[:, MONT["4ch"]]))[:, 1]
    thr = float(frozen[(frozen["sub"] == sub) & (frozen.model == "4ch_b40") & (frozen.target == "2.0")].thr.iloc[0])
    alarms = np.array(P.detect(prob3, tv, thr=thr))
    cue = np.array([t[1] for t in tr]); onset = np.array([t[2] for t in tr])
    rt = np.array([t[3] for t in tr]); nT = len(tr); A = np.sort(alarms)

    def detect_flat(on, cap=None):
        """Vectorised over any shape. hit = alarm in [on-0.5, on) (and < cap if given); nearest-alarm warn>=100ms."""
        hi = on if cap is None else np.minimum(on, cap)
        c_hi = np.searchsorted(A, hi, "left"); c_lo = np.searchsorted(A, on - 0.5, "left")
        hit = c_hi > c_lo
        idx = np.clip(c_hi - 1, 0, max(len(A) - 1, 0))
        nearest = A[idx] if len(A) else np.full(on.shape, -1e9)
        warn = hit & ((on - nearest) >= 0.1)
        return hit, warn, nearest

    obs_hit, obs_warn, _ = detect_flat(onset)
    rng = np.random.default_rng(SEED + sidx)
    non = cue[None, :] + rt[rng.permuted(np.broadcast_to(np.arange(nT), (NB, nT)), axis=1)]  # (NB,nT) cue-preserving
    on_r = onset[None, :]
    nh, nhw, nnear = detect_flat(non)                 # raw null
    vh, _, _ = detect_flat(non, cap=on_r)             # common pre-speech support (alarm < REAL onset)
    null = nh.sum(1); nullw = nhw.sum(1); nullv = vh.sum(1)
    tot = int(nh.sum()); contam_win = int((nh & (non > on_r)).sum()); contam_alarm = int((nh & (nnear >= on_r)).sum())
    return dict(sub=sub, n_trials=nT, n_alarms=int(len(alarms)), obs_hits=int(obs_hit.sum()), obs_hits100=int(obs_warn.sum()),
                null=null, nullw=nullw, nullv=nullv,
                contam_win=contam_win, contam_alarm=contam_alarm, contam_tot=tot), expA


def run():
    from concurrent.futures import ProcessPoolExecutor
    B = []; A = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for b, a in ex.map(worker, list(enumerate(SUBS))):
            B.append(b); A += a; print("  done", b["sub"], flush=True)
    pd.DataFrame(A).to_csv(RES / "phase6a_expA_pairs.csv", index=False)
    # Experiment B: pool across subs per iteration
    NBn = len(B[0]["null"])
    null = np.sum([b["null"] for b in B], 0); nullw = np.sum([b["nullw"] for b in B], 0)
    nullv = np.sum([b["nullv"] for b in B], 0)
    tot_on = sum(b["n_trials"] for b in B)
    rowsB = dict(total_onsets=tot_on, total_alarms=sum(b["n_alarms"] for b in B),
                 obs_hits=sum(b["obs_hits"] for b in B), obs_hits100=sum(b["obs_hits100"] for b in B),
                 obs_recall=sum(b["obs_hits"] for b in B) / tot_on,
                 obs_recall100=sum(b["obs_hits100"] for b in B) / tot_on,
                 null_recall_mean=null.mean() / tot_on, null_recall_lo=np.percentile(null, 2.5) / tot_on,
                 null_recall_hi=np.percentile(null, 97.5) / tot_on, null_recall_p=float((null >= sum(b["obs_hits"] for b in B)).mean()),
                 null100_mean=nullw.mean() / tot_on, null100_hi=np.percentile(nullw, 97.5) / tot_on,
                 nullvalid_mean=nullv.mean() / tot_on, nullvalid_hi=np.percentile(nullv, 97.5) / tot_on,
                 contam_win=sum(b["contam_win"] for b in B), contam_alarm=sum(b["contam_alarm"] for b in B),
                 contam_tot=sum(b["contam_tot"] for b in B))
    pd.DataFrame([rowsB]).to_csv(RES / "phase6a_expB_null.csv", index=False)
    print("[6A] saved phase6a_expA_pairs.csv, phase6a_expB_null.csv")
    report()


def report():
    rng = np.random.default_rng(0)
    A = pd.read_csv(RES / "phase6a_expA_pairs.csv")
    print("\n#### Experiment A — matched-pair concordance (imminent vs later, identical cue-elapsed time) ####")
    for h in sorted(A.horizon.unique(), reverse=True):
        d = A[A.horizon == h]
        elig = d["sub"].nunique(); npairs = len(d)
        print(f"\n horizon={int(h*1000)}ms (G>{int(d.G.iloc[0]*1000)}ms): eligible participants={elig}, pairs={npairs}, "
              f"mean pairs/participant={npairs/elig:.1f}")
        print(f" {'montage':7} {'pooled':>7} {'macro':>7} {'macro 95%CI':>18}  pairs")
        pc = {}
        for m in ["4ch", "2ch", "EOG"]:
            c = (d[f"p_fast_{m}"] > d[f"p_slow_{m}"]).astype(float)
            c[d[f"p_fast_{m}"] == d[f"p_slow_{m}"]] = 0.5
            pooled = c.mean()
            per = d.assign(c=c).groupby("sub").c.mean(); pc[m] = per
            subs = per.index.values
            bs = [per.loc[rng.choice(subs, len(subs), True)].mean() for _ in range(2000)]
            print(f" {m:7} {pooled:7.3f} {per.mean():7.3f} [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]  {len(c)}")
        for a, b in [("4ch", "EOG"), ("4ch", "2ch"), ("2ch", "EOG")]:
            common = pc[a].index.intersection(pc[b].index)
            diff = (pc[a].loc[common] - pc[b].loc[common])
            bs = [diff.loc[rng.choice(common.values, len(common), True)].mean() for _ in range(2000)]
            print(f"   Δ {a}-{b}: {diff.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")

    if (RES / "phase6a_expB_null.csv").exists():
        B = pd.read_csv(RES / "phase6a_expB_null.csv").iloc[0]
        print("\n#### Experiment B — cue-preserving RT-shuffle control (4ch@2.0, 10,000 iters) ####")
        print(f"  onsets={int(B.total_onsets)} alarms={int(B.total_alarms)}")
        print(f"  OBSERVED recall={B.obs_recall:.4f} ({int(B.obs_hits)}/{int(B.total_onsets)}) | "
              f">=100ms recall={B.obs_recall100:.4f} ({int(B.obs_hits100)})")
        print(f"  NULL recall mean={B.null_recall_mean:.4f} [{B.null_recall_lo:.4f},{B.null_recall_hi:.4f}] "
              f"| one-sided p(null>=obs)={B.null_recall_p:.4f}")
        print(f"  NULL >=100ms recall mean={B.null100_mean:.4f} (97.5%={B.null100_hi:.4f})")
        print(f"  VALID common-pre-speech-support null recall mean={B.nullvalid_mean:.4f} (97.5%={B.nullvalid_hi:.4f})")
        c = 100 * B.contam_win / max(B.contam_tot, 1); ca = 100 * B.contam_alarm / max(B.contam_tot, 1)
        print(f"  CONTAMINATION of raw null detections: window crosses real onset={c:.1f}%, "
              f"matched alarm post-onset={ca:.1f}%  (=> raw null is NOT exchangeable; treat as descriptive)")
        print(f"  Poisson reference (illustrative only): ~1.42% at 1.72 FA/min")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
