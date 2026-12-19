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
    nh, nhw, nnear = detect_flat(non)                 # raw null (full 500 ms window)
    vh, vhw, _ = detect_flat(non, cap=on_r)           # capped at REAL onset (common pre-speech support)
    null = nh.sum(1); nullw = nhw.sum(1); nullv = vh.sum(1); nullvw = vhw.sum(1)
    # unequal-opportunity diagnostics: capped window eligible duration + empties
    elig = np.clip(np.minimum(non, on_r) - (non - 0.5), None, 0.5)
    empty = elig <= 0
    tot = int(nh.sum()); contam_win = int((nh & (non > on_r)).sum()); contam_alarm = int((nh & (nnear >= on_r)).sum())

    # ---------- Experiment B2/B3 — equal-opportunity matched controls (reuse h=250 pairs) ----------
    # B2: interval ends at cue-relative RT_fast (slow interval [RT_f-0.5,RT_f) OVERLAPS slow's own [-0.5,0) positive).
    # B3: interval [RT_f-0.5, RT_f-0.25) for both -> 250 ms, and slow interval ends >=250 ms before slow onset (zero overlap).
    eqop = []
    for f, sl in match_pairs(tr, 0.250):
        fe = f[2]; se = sl[1] + f[3]                  # B2 ends (fast=onset_f; slow at identical cue-relative offset)
        fd = int(((A >= fe - 0.5) & (A < fe)).any()); sd = int(((A >= se - 0.5) & (A < se)).any())
        f3 = f[1] + f[3] - 0.25; s3 = sl[1] + f[3] - 0.25           # B3 ends ([RT_f-0.5, RT_f-0.25))
        assert abs((f3 - (f3 - 0.25)) - 0.25) < 1e-9                 # equal 250 ms duration
        assert s3 <= sl[2] - 0.5 + 1e-9                              # slow B3 interval ends <= slow positive start (zero overlap)
        fd3 = int(((A >= f3 - 0.25) & (A < f3)).any()); sd3 = int(((A >= s3 - 0.25) & (A < s3)).any())
        eqop.append(dict(sub=sub, pair=len(eqop), rt_fast=f[3], rt_slow=sl[3], rt_gap=sl[3] - f[3],
                         fast_det=fd, slow_det=sd, se_overlaps_slow_pos=bool(se > sl[2] - 0.5),
                         fast_det3=fd3, slow_det3=sd3, s3_nonoverlap=bool(s3 <= sl[2] - 0.5)))
    return dict(sub=sub, n_trials=nT, n_alarms=int(len(alarms)), obs_hits=int(obs_hit.sum()), obs_hits100=int(obs_warn.sum()),
                null=null, nullw=nullw, nullv=nullv, nullvw=nullvw,
                elig_mean=float(elig[~empty].mean()) if (~empty).any() else 0.0, elig_full=float((elig >= 0.4999).mean()),
                empty_frac=float(empty.mean()), raw_minus_capped=int(nh.sum() - vh.sum()),
                raw_minus_capped100=int(nhw.sum() - vhw.sum()),
                contam_win=contam_win, contam_alarm=contam_alarm, contam_tot=tot), expA, eqop


def run():
    from concurrent.futures import ProcessPoolExecutor
    B = []; A = []; EQ = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for b, a, eq in ex.map(worker, list(enumerate(SUBS))):
            B.append(b); A += a; EQ += eq; print("  done", b["sub"], flush=True)
    pd.DataFrame(A).to_csv(RES / "phase6a_expA_pairs.csv", index=False)
    pd.DataFrame(EQ).to_csv(RES / "phase6a_expB2_eqop.csv", index=False)
    # Experiment B: pool across subs per iteration
    null = np.sum([b["null"] for b in B], 0); nullw = np.sum([b["nullw"] for b in B], 0)
    nullv = np.sum([b["nullv"] for b in B], 0); nullvw = np.sum([b["nullvw"] for b in B], 0)
    tot_on = sum(b["n_trials"] for b in B); obs = sum(b["obs_hits"] for b in B)
    rowsB = dict(total_onsets=tot_on, total_alarms=sum(b["n_alarms"] for b in B),
                 obs_hits=obs, obs_hits100=sum(b["obs_hits100"] for b in B),
                 obs_recall=obs / tot_on, obs_recall100=sum(b["obs_hits100"] for b in B) / tot_on,
                 null_recall_mean=null.mean() / tot_on, null_recall_lo=np.percentile(null, 2.5) / tot_on,
                 null_recall_hi=np.percentile(null, 97.5) / tot_on, null_recall_p=float((null >= obs).mean()),
                 null100_mean=nullw.mean() / tot_on, null100_hi=np.percentile(nullw, 97.5) / tot_on,
                 nullvalid_mean=nullv.mean() / tot_on, nullvalid_hi=np.percentile(nullv, 97.5) / tot_on,
                 nullvalid100_mean=nullvw.mean() / tot_on, nullvalid100_hi=np.percentile(nullvw, 97.5) / tot_on,
                 elig_mean=float(np.mean([b["elig_mean"] for b in B])), elig_full=float(np.mean([b["elig_full"] for b in B])),
                 empty_frac=float(np.mean([b["empty_frac"] for b in B])),
                 raw_minus_capped=sum(b["raw_minus_capped"] for b in B), raw_minus_capped100=sum(b["raw_minus_capped100"] for b in B),
                 contam_win=sum(b["contam_win"] for b in B), contam_alarm=sum(b["contam_alarm"] for b in B),
                 contam_tot=sum(b["contam_tot"] for b in B))
    pd.DataFrame([rowsB]).to_csv(RES / "phase6a_expB_null.csv", index=False)
    print("[6A] saved phase6a_expA_pairs.csv, phase6a_expB_null.csv, phase6a_expB2_eqop.csv")
    report()


MN = ["4ch", "2ch", "EOG"]; MPAIRS = [("4ch", "EOG"), ("4ch", "2ch"), ("2ch", "EOG")]
NB_CLUSTER = 50000
N_FAMILY = 18   # 3 horizons x 3 montages x {pooled, macro} concordance intervals; Bonferroni alpha = 0.05/18 (the 18 paired differences are a second family)


def _concordance(d, m):
    c = (d[f"p_fast_{m}"] > d[f"p_slow_{m}"]).astype(float); c[d[f"p_fast_{m}"] == d[f"p_slow_{m}"]] = 0.5
    return c


def cluster_boot(d, nb=NB_CLUSTER, seed=0):
    """Participant-cluster bootstrap of matched-pair concordance: participants are resampled WITH all of their pairs
    retained, and every montage (and every paired montage difference) is evaluated on the SAME resamples."""
    subs = sorted(d["sub"].unique()); K = len(subs); rb = np.random.default_rng(seed)
    n = d.groupby("sub").size().loc[subs].to_numpy(float)
    ix = np.stack([rb.choice(K, K, True) for _ in range(nb)])
    out = {}
    for m in MN:
        g = d.assign(c=_concordance(d, m)).groupby("sub").c
        s_, mu = g.sum().loc[subs].to_numpy(), g.mean().loc[subs].to_numpy()
        out[m] = dict(pooled=s_.sum() / n.sum(), macro=mu.mean(), bp=s_[ix].sum(1) / n[ix].sum(1), bm=mu[ix].mean(1))
    return out, subs, n


def _ci(x, q=(2.5, 97.5)):
    lo, hi = np.percentile(x, q); return lo, hi


def report():
    A = pd.read_csv(RES / "phase6a_expA_pairs.csv")
    qa = 100 * 0.05 / N_FAMILY / 2
    print("\n#### Experiment A — matched-pair concordance (FROZEN onset-aligned classifier TRANSFERRED to a")
    print("#### pre-onset window; NOT horizon-specific training). Composition (subs/pairs) changes per horizon. ####")
    print(f"#### EXPLORATORY: {N_FAMILY} concordance intervals + {N_FAMILY} paired differences are reported below; none is adjusted unless stated.")
    print(f"#### All intervals: {NB_CLUSTER:,}-resample participant-cluster bootstrap (participants resampled with all their pairs retained; ")
    print("#### montages and paired differences evaluated on IDENTICAL resamples). Small K makes percentile intervals optimistic. ####")
    fam = []
    for h in sorted(A.horizon.unique(), reverse=True):
        d = A[A.horizon == h]; Bt, subs, n = cluster_boot(d); K = len(subs)
        print(f"\n horizon={int(h*1000)}ms (G>{int(d.G.iloc[0]*1000)}ms): participants K={K}, pairs={int(n.sum())}, pairs/participant "
              f"min/median/max={int(n.min())}/{int(np.median(n))}/{int(n.max())}, single-pair participants={int((n == 1).sum())}")
        bf = '%d, %.2f%%' % (N_FAMILY, 100 - 2 * qa)
        print(f" {'montage':7} {'pooled':>7} {'95% cluster':>14} {'Bonf(' + bf + ')':>22} {'macro':>7} {'95% cluster':>14} {'Bonf(' + bf + ')':>22}")
        for m in MN:
            lo, hi = _ci(Bt[m]["bp"]); blo, bhi = _ci(Bt[m]["bp"], (qa, 100 - qa)); mlo, mhi = _ci(Bt[m]["bm"]); mblo, mbhi = _ci(Bt[m]["bm"], (qa, 100 - qa))
            print(f" {m:7} {Bt[m]['pooled']:7.3f} {'[%.3f,%.3f]' % (lo, hi):>14} {'[%.3f,%.3f]' % (blo, bhi):>22} {Bt[m]['macro']:7.3f} {'[%.3f,%.3f]' % (mlo, mhi):>14} {'[%.3f,%.3f]' % (mblo, mbhi):>22}")
            for stat, (a_, b_), (c_, d_) in (("pooled", (lo, hi), (blo, bhi)), ("macro", (mlo, mhi), (mblo, mbhi))):
                fam.append((int(h * 1000), m, stat, not (a_ <= 0.5 <= b_), not (c_ <= 0.5 <= d_)))
        print("   paired montage differences (identical resamples):  pooled Δ [95%]   |   macro Δ [95%]")
        for a_, b_ in MPAIRS:
            dp = Bt[a_]["bp"] - Bt[b_]["bp"]; dm = Bt[a_]["bm"] - Bt[b_]["bm"]; pl, ph = _ci(dp); ml, mh = _ci(dm)
            print(f"     Δ {a_}-{b_}: {Bt[a_]['pooled'] - Bt[b_]['pooled']:+.3f} [{pl:+.3f},{ph:+.3f}]   |   {Bt[a_]['macro'] - Bt[b_]['macro']:+.3f} [{ml:+.3f},{mh:+.3f}]")
        for k in (2, 3):   # small-cluster sensitivity: participants with >=k pairs only
            keep = [s for s, nn in zip(subs, n) if nn >= k]
            if len(keep) < 5:
                print(f"   >={k} pairs: only K={len(keep)} participant(s) — cluster bootstrap not meaningful, not reported"); continue
            Bk, _, _ = cluster_boot(d[d["sub"].isin(keep)])
            print(f"   >={k} pairs (K={len(keep)}): " + "  ".join(
                f"{m} pooled {Bk[m]['pooled']:.3f} [{_ci(Bk[m]['bp'])[0]:.3f},{_ci(Bk[m]['bp'])[1]:.3f}] / macro {Bk[m]['macro']:.3f} [{_ci(Bk[m]['bm'])[0]:.3f},{_ci(Bk[m]['bm'])[1]:.3f}]" for m in MN))
        sp = [s for s, nn in zip(subs, n) if nn == 1]
        c4 = _concordance(d, "4ch").groupby(d["sub"]).mean()
        print(f"   single-pair participants {sp}: 4ch concordance {dict(c4.loc[sp].round(2))}")

    hit95 = [f for f in fam if f[3]]; hitB = [f for f in fam if f[4]]
    print(f"\n#### Multiplicity summary over the {len(fam)} primary concordance intervals (3 horizons x 3 montages x pooled/macro) ####")
    print(f"   excluding 0.5 at 95%: {len(hit95)} -> {[(f[0], f[1], f[2]) for f in hit95]}")
    print(f"   excluding 0.5 after Bonferroni({N_FAMILY}): {len(hitB)} -> {[(f[0], f[1], f[2]) for f in hitB]}")
    print(f"   (~{0.05 * len(fam):.1f} would be expected at 95% if all {len(fam)} were independent nulls; they are NOT independent — montages share")
    print("    channels and pairs — so this is a rough calibration only. The >=2/>=3-pair rows above are additional, post-hoc subset looks.)")
    d = A[A.horizon == 0.1]; subs = sorted(d["sub"].unique())
    print(f"\n#### Exp A 100 ms — leave-one-participant-out sensitivity (K={len(subs)}; exploratory) ####")
    cc = {m: _concordance(d, m) for m in MN}
    print("   per participant (pairs; concordance 4ch/2ch/EOG): " + "; ".join(
        f"{s} ({int((d['sub'] == s).sum())}; " + "/".join(f"{cc[m][d['sub'] == s].mean():.2f}" for m in MN) + ")" for s in subs))
    for m in MN:
        lo_ = []
        for s in subs:
            r = d[d["sub"] != s]; c = _concordance(r, m)
            lo_.append((s, c.mean(), c.groupby(r["sub"]).mean().mean()))
        pl = min(lo_, key=lambda x: x[1]); ph = max(lo_, key=lambda x: x[1]); ml = min(lo_, key=lambda x: x[2]); mh = max(lo_, key=lambda x: x[2])
        print(f"   {m:4}: pooled LOPO range [{pl[1]:.3f} (drop {pl[0]}), {ph[1]:.3f} (drop {ph[0]})]  macro LOPO range [{ml[2]:.3f} (drop {ml[0]}), {mh[2]:.3f} (drop {mh[0]})]")
    print("  NOTE: CIs spanning 0.5 indicate the pair count is too small to resolve a small effect — NOT proof")
    print("  of zero information; montage-difference CIs spanning 0 indicate not-distinguishable, NOT equivalence.")
    print("  All Phase-6A matched analyses are exploratory; a pooled interval that excludes 0.5 at one horizon/montage is not read as")
    print(f"  confirmatory when it is one of {N_FAMILY} intervals, the macro interval disagrees, and K / pairs-per-participant are small.")

    if (RES / "phase6a_expB_null.csv").exists():
        B = pd.read_csv(RES / "phase6a_expB_null.csv").iloc[0]
        print("\n#### Experiment B — cue-preserving RT-shuffle, DESCRIPTIVE (4ch@2.0, 10,000 iters) ####")
        print(f"  onsets={int(B.total_onsets)} alarms={int(B.total_alarms)}")
        print(f"  OBSERVED recall={B.obs_recall:.4f} ({int(B.obs_hits)}/{int(B.total_onsets)}) | "
              f">=100ms recall={B.obs_recall100:.4f} ({int(B.obs_hits100)})")
        print(f"  RAW null (full 500ms windows): recall mean={B.null_recall_mean:.4f} [{B.null_recall_lo:.4f},{B.null_recall_hi:.4f}]; "
              f">=100ms mean={B.null100_mean:.4f} (97.5%={B.null100_hi:.4f})  [descriptive frac above obs={B.null_recall_p:.3f}]")
        print(f"  CAPPED null (window ends at real onset): recall mean={B.nullvalid_mean:.4f} (97.5%={B.nullvalid_hi:.4f}); "
              f">=100ms mean={B.nullvalid100_mean:.4f} (97.5%={B.nullvalid100_hi:.4f})")
        print(f"  UNEQUAL OPPORTUNITY from capping: mean eligible duration={B.elig_mean*1000:.0f}ms over NON-EMPTY windows only "
              f"(mean of per-participant means; vs 500ms observed), full-500ms windows={B.elig_full*100:.1f}% and EMPTY (no pre-speech support)={B.empty_frac*100:.2f}% are shares of ALL windows;")
        print(f"     capping removes {int(B.raw_minus_capped)} raw-null detections overall and {int(B.raw_minus_capped100)} of the >=100ms ones.")
        c = 100 * B.contam_win / max(B.contam_tot, 1); ca = 100 * B.contam_alarm / max(B.contam_tot, 1)
        print(f"  CONTAMINATION — denominator = the {int(B.contam_tot):,} raw-null DETECTIONS (hits over all iterations x participants; ~{B.contam_tot/10000:.1f} per iteration), NOT all shuffled windows:")
        print(f"     detections whose shuffled window ends AFTER the real onset of that trial slot = {c:.1f}%; detections whose nearest preceding alarm is at/after the real onset = {ca:.1f}%.")
        print(f"  => raw and capped nulls are NOT exchangeable (different opportunity); reported as DESCRIPTIVE only.")

    if (RES / "phase6a_expB2_eqop.csv").exists():
        E = pd.read_csv(RES / "phase6a_expB2_eqop.csv")
        print(f"\n  h=250 pair RT gaps (RT_slow-RT_fast): [{E.rt_gap.min()*1000:.1f}, {E.rt_gap.max()*1000:.1f}] ms "
              f"(all <500 -> in B2 the slow interval overlaps the slow trial's own [-500,0) positive: {int(E.se_overlaps_slow_pos.sum())}/{len(E)})")

        def eqop_block(fcol, scol, title, nonoverlap_col=None):
            rng = np.random.default_rng(0)
            if nonoverlap_col is not None:
                assert E[nonoverlap_col].all(), "B3 slow interval must not overlap slow's own positive"
            c = np.where(E[fcol] > E[scol], 1.0, np.where(E[fcol] == E[scol], 0.5, 0.0))
            per = pd.Series(c, index=E["sub"]).groupby(level=0).mean()
            gc = {k: v.values for k, v in pd.Series(c, index=E["sub"]).groupby(level=0)}; ks = list(gc)
            bp = [np.concatenate([gc[k] for k in rng.choice(ks, len(ks), True)]).mean() for _ in range(50000)]   # pooled: resample subs, keep all their pairs
            bm = [per.loc[rng.choice(ks, len(ks), True)].mean() for _ in range(50000)]                           # macro: resample subs, mean of sub means
            both = int((E[fcol] & E[scol]).sum()); fo = int((E[fcol] & ~E[scol].astype(bool)).sum())
            so = int((~E[fcol].astype(bool) & E[scol]).sum()); ne = int((~E[fcol].astype(bool) & ~E[scol].astype(bool)).sum())
            print(f"  {title}")
            print(f"    pairs={len(E)} subs={per.size} | fast-only={fo} slow-only={so} both={both} neither={ne} | informative={fo+so}")
            print(f"    concordance POOLED={c.mean():.3f} [cluster50k {np.percentile(bp,2.5):.3f},{np.percentile(bp,97.5):.3f}] | "
                  f"MACRO={per.mean():.3f} [cluster50k {np.percentile(bm,2.5):.3f},{np.percentile(bm,97.5):.3f}] "
                  f"| paired firing-rate diff fast-slow={E[fcol].mean()-E[scol].mean():+.3f}")
        print("\n#### Experiment B2 — equal-opportunity control, interval [RT_fast-500, RT_fast) (slow OVERLAPS own positive — descriptive) ####")
        eqop_block("fast_det", "slow_det", "B2 (ends at RT_fast):")
        print("\n#### Experiment B3 — equal-opportunity control, interval [RT_fast-500, RT_fast-250) (250ms, slow NON-overlapping) ####")
        eqop_block("fast_det3", "slow_det3", "B3 (ends at RT_fast-250):", nonoverlap_col="s3_nonoverlap")
        print("    estimand: P(fire|imminent)-P(fire|matched-later), cue-elapsed time & 250ms window held equal; 0.5 = reference value for no fast/slow difference. Descriptive (underpowered).")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
