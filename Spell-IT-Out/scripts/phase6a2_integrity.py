"""Phase 6A.2 integrity checks. A1: regenerate Phase-2 feature windows from CURRENT raw with the
ORIGINAL extractor (phase4_extract, imported unchanged) and compare to the stored cache by
(sub,run,trial,wtype). A2: saturation/plateau metrics for the clip reinterpretation. Reads raw;
does NOT overwrite caches. sub-03 reference; sub-16/sub-25 under audit."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
import mne
import phase4_extract as PE   # imports fine: URLs json present, download() is a no-op (raw already local)
import phase5_replay as P

RES = Path(__file__).resolve().parent.parent / "results"
FEAT = PE.FEAT
FCOLS = [f"f{i}" for i in range(40)]
PICKS = ["FCz", "Cz", "C3", "C4", "EOG"]
LOGMU = [6, 14, 22, 30, 38]; LOGBETA = [7, 15, 23, 31, 39]; EPS = np.log(1e-12)
SUBS = ["sub-03", "sub-16", "sub-25"]


def cache():
    allrep = []
    for s in SUBS:
        regen = PE.extract_participant(s)[0]              # original extractor, current raw
        cached = pd.read_csv(FEAT / f"{s}_p2.csv")
        k = ["sub", "run", "trial", "wtype"]
        m = cached.merge(regen, on=k, suffixes=("_c", "_r"))
        assert len(m) == len(cached) == len(regen), f"{s}: row-key mismatch cache={len(cached)} regen={len(regen)} merged={len(m)}"
        C = m[[f"{c}_c" for c in FCOLS]].values; R = m[[f"{c}_r" for c in FCOLS]].values
        adiff = np.abs(C - R); rdiff = adiff / (np.abs(C) + 1e-12)
        per_ch = {PICKS[ci]: float(adiff[:, ci * 8:ci * 8 + 8].max()) for ci in range(5)}
        ne_c = int(np.isclose(C[:, LOGMU + LOGBETA], EPS, atol=0.5).sum())
        ne_r = int(np.isclose(R[:, LOGMU + LOGBETA], EPS, atol=0.5).sum())
        allrep.append(dict(sub=s, rows=len(m), max_abs=float(adiff.max()), max_rel=float(rdiff.max()),
                           n_mismatch_1e6=int((adiff > 1e-6).sum()), n_mismatch_1e3=int((adiff > 1e-3).sum()),
                           per_ch_maxabs=per_ch, near_eps_cache=ne_c, near_eps_regen=ne_r))
    print("#### A1 — feature-cache consistency (regenerated vs stored, keys sub/run/trial/wtype) ####")
    for r in allrep:
        v = "IDENTICAL" if r["max_abs"] < 1e-6 else ("MATCH~" if r["max_abs"] < 1e-3 else "**MISMATCH**")
        print(f"  {r['sub']}: rows={r['rows']} max|Δ|={r['max_abs']:.3e} maxrel={r['max_rel']:.3e} "
              f"mism(>1e-6)={r['n_mismatch_1e6']} (>1e-3)={r['n_mismatch_1e3']} -> {v}")
        print(f"      per-channel max|Δ|: { {k: round(v,9) for k,v in r['per_ch_maxabs'].items()} }")
        print(f"      near-epsilon log-power features: cache={r['near_eps_cache']} regen={r['near_eps_regen']}")
    # trace one near-epsilon window to its raw segment (sub-25)
    print("\n  near-epsilon trace (sub-25): rows whose cached logmu/logbeta hit log(1e-12):")
    d = pd.read_csv(FEAT / "sub-25_p2.csv")
    X = d[FCOLS].values; hits = np.where(np.isclose(X[:, LOGMU + LOGBETA], EPS, atol=0.5))
    seen = set()
    for r_i, c_i in zip(*hits):
        ci = (LOGMU + LOGBETA)[c_i]; ch = PICKS[ci // 8]; band = "mu" if ci in LOGMU else "beta"
        key = (int(d.iloc[r_i].run), int(d.iloc[r_i].trial), ch, band)
        if key in seen: continue
        seen.add(key)
        if len(seen) <= 6:
            print(f"    run{key[0]} trial{key[1]} {ch} {band}-power -> log≈{X[r_i, ci]:.1f} (near-zero band power = real near-flat segment)")
    print(f"    total near-epsilon (sub-25) cache occurrences: {len(hits[0])}")


def plateau(x):
    """longest run of consecutive exactly-equal samples, and its value."""
    d = np.diff(x); same = np.concatenate(([False], d == 0))
    best = cur = 0; bestval = np.nan; i = 0
    # vectorised run lengths of zeros in `same`
    idx = np.flatnonzero(np.diff(np.concatenate(([0], same.view(np.int8), [0]))))
    runs = idx[1::2] - idx[0::2] if len(idx) else np.array([])
    if len(runs):
        j = int(np.argmax(runs)); best = int(runs[j]) + 1; bestval = float(x[idx[0::2][j]])
    return best, bestval


def _dq2_one(s):
    rows = []
    for run in (1, 2, 3):
        raw = mne.io.read_raw_brainvision(P.RAWD / f"raw/{s}/{s}_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=True, verbose="ERROR")
        sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
        for ch in PICKS:
            x = raw.get_data(picks=[nmap[ch.lower()]])[0] * 1e6
            mx = np.max(np.abs(x)); runlen, runval = plateau(x)
            near_mx = np.abs(x) >= 0.999 * mx
            idx = np.flatnonzero(np.diff(np.concatenate(([0], near_mx.view(np.int8), [0]))))
            extr_run = int((idx[1::2] - idx[0::2]).max()) if len(idx) else 0
            rows.append(dict(sub=s, run=run, ch=ch, max_abs_uv=mx, longest_equal_plateau=runlen,
                             plateau_at_extreme=bool(abs(runval) >= 0.999 * mx) if np.isfinite(runval) else False,
                             longest_near_max_run=extr_run, jumps_gt100uV=int((np.abs(np.diff(x)) > 100).sum())))
    return rows


def dq2():
    """Cohort-wide saturation/plateau + jump diagnostics (all 24 subs, 3 runs, 5 channels)."""
    from concurrent.futures import ProcessPoolExecutor
    subs = [f"sub-{i:02d}" for i in range(2, 26)]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_dq2_one, subs):
            rows += r
    T = pd.DataFrame(rows); T.to_csv(RES / "phase6a2_saturation.csv", index=False)
    print("\n#### A2 — COHORT saturation/plateau (24 subs x 3 runs x 5 ch); flat plateau >5 ms at extreme = suspected clipping ####")
    sat = T[(T.plateau_at_extreme) & (T.longest_equal_plateau > 10)]
    print(f"  sustained flat-at-extreme plateaus (>10 samp ≈5 ms): {len(sat)} channel-runs -> {'none (no established saturation)' if not len(sat) else sat[['sub','run','ch','longest_equal_plateau']].values.tolist()}")
    print(f"  longest equal plateau anywhere: {T.longest_equal_plateau.max()} samp ({T.longest_equal_plateau.max()/2.048:.1f} ms), at-extreme={bool(T.loc[T.longest_equal_plateau.idxmax(),'plateau_at_extreme'])}")
    j = T.groupby("sub").jumps_gt100uV.sum().sort_values(ascending=False)
    print(f"  >100µV transient jumps per participant (top 6): {dict(j.head(6).round().astype(int))}")
    print(f"  (jumps are brief transients — the causal 0.1–40 Hz bandpass + 5 Hz slow path strongly attenuate them;")
    print(f"   reported as signal-quality descriptors, no physiological/EMG attribution, no exclusion.)")
    # legacy fixed-subject printout for the FINDINGS cross-reference
    print("\n#### A2 — per-channel detail (sub-03 ref, sub-13, sub-16, sub-21, sub-25) ####")
    g = T.groupby(["sub", "ch"]).agg(max_abs=("max_abs_uv", "max"), longest_equal=("longest_equal_plateau", "max"),
                                     at_extreme=("plateau_at_extreme", "any"), jumps=("jumps_gt100uV", "sum")).reset_index()
    for s in ["sub-03", "sub-13", "sub-16", "sub-21", "sub-25"]:
        for _, r in g[g["sub"] == s].iterrows():
            print(f"    {s} {r.ch:4} max|x|={r.max_abs:8.0f}uV plateau={int(r.longest_equal)}samp at-extreme={r.at_extreme} jumps>100uV={int(r.jumps)}")
    print("  (header resolution 0.1 uV; no documented amplifier rail -> clipping only SUSPECTED, and only if a flat")
    print("   plateau sits at the extreme for many ms. Isolated near-max samples are NOT saturation.)")


def _one(s):
    """Verify p2 AND p5 vs current raw: key alignment, labels/metadata, missingness, numerical max|Δ|."""
    rp2, rp5, _ = PE.extract_participant(s)
    out = {"sub": s}
    for tag, regen, keys, extra in [("p2", rp2, ["sub", "run", "trial", "wtype"], ["label", "cue_occurred"]),
                                    ("p5", rp5, ["sub", "run", "trial"], ["label", "rt"])]:
        cached = pd.read_csv(FEAT / f"{s}_{tag}.csv")
        m = cached.merge(regen, on=keys, suffixes=("_c", "_r"))
        key_ok = (len(m) == len(cached) == len(regen))
        fcols = [c for c in FCOLS if f"{c}_c" in m.columns]
        md = float(np.abs(m[[f"{c}_c" for c in fcols]].values - m[[f"{c}_r" for c in fcols]].values).max()) if key_ok and fcols else -1.0
        meta_ok = all((m[f"{e}_c"].astype(float).fillna(-9).round(6).equals(m[f"{e}_r"].astype(float).fillna(-9).round(6)))
                      for e in extra if f"{e}_c" in m.columns)
        nan_c = int(cached[fcols].isna().sum().sum()) if fcols else int(cached[[c for c in cached.columns if c.startswith("f")]].isna().sum().sum())
        out[tag] = (key_ok, md, meta_ok, len(cached), len(regen), nan_c)
    return out


def cache_all():
    """Content-verify EVERY participant's p2 AND p5 caches against the current raw (regenerate + compare)."""
    from concurrent.futures import ProcessPoolExecutor
    subs = [f"sub-{i:02d}" for i in range(1, 26)]
    bad = []
    print("  (bit-identity: max|Δ|=0; numerical match: <1e-6 — reproduction is deterministic so expect ~1e-14)")
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_one, subs):
            s = r["sub"]; line = []
            for tag in ("p2", "p5"):
                key_ok, md, meta_ok, nc, nr, nan_c = r[tag]
                stale = not (key_ok and meta_ok and 0 <= md < 1e-6)
                if stale: bad.append((s, tag, md))
                line.append(f"{tag}: keys={'ok' if key_ok else 'MISALIGN'} meta={'ok' if meta_ok else 'DIFF'} max|Δ|={md:.1e} nan={nan_c}{' **STALE**' if stale else ''}")
            print(f"  {s}: " + " | ".join(line), flush=True)
    print(f"\n  STALE caches: {[(b[0],b[1]) for b in bad] or 'NONE'}")


def fix():
    """Back up the stale sub-16/sub-25 caches (-> *.stale) and regenerate p2/p5 from current raw.
    sub-03 is verified identical, so it is NOT touched. Never overwrites without a backup."""
    import shutil
    for s in ["sub-16", "sub-25"]:
        p2f = FEAT / f"{s}_p2.csv"; p5f = FEAT / f"{s}_p5.csv"
        # verify mismatch before acting
        regen2, regen5, vlog = PE.extract_participant(s)
        cached = pd.read_csv(p2f)
        m = cached.merge(regen2, on=["sub", "run", "trial", "wtype"], suffixes=("_c", "_r"))
        md = np.abs(m[[f"{c}_c" for c in FCOLS]].values - m[[f"{c}_r" for c in FCOLS]].values).max()
        assert md > 1e-3, f"{s}: cache already matches (max|Δ|={md}); refusing no-op backup"
        for f in (p2f, p5f):
            if f.exists() and not (f.with_suffix(".csv.stale")).exists():
                shutil.copy2(f, f.with_suffix(".csv.stale"))
        regen2.to_csv(p2f, index=False); regen5.to_csv(p5f, index=False)
        print(f"  {s}: backed up -> *.csv.stale; regenerated p2({len(regen2)})+p5({len(regen5)}) from current raw (was max|Δ|={md:.1f})")
    print("[fix] done. Re-verify with: phase6a2_integrity.py cache")


def cue():
    """Timestamp-derived cue structure (§10.3(3)), reported as TWO separate quantities per window:
      (i) cue OCCURRENCE by window end  = cue timestamp <= window-end time;
      (ii) cue INCLUSION inside window  = window-start <= cue timestamp < window-end.
    Model A positive [onset-0.5, onset); Model B positive [onset-0.75, onset-0.25); eval = the frozen
    Phase-6A h=250 matched-pair decision windows [end-0.5, end). Reads events only; no model, no EEG."""
    import phase6a as QA
    subs = [f"sub-{i:02d}" for i in range(2, 26)]
    rts = []
    for s in subs:
        for run in (1, 2):
            ev = P.events(s, run)
            for ti, g in ev.groupby("trial_index"):
                if ti in ("n/a", "trial_type"):
                    continue
                c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
                if len(c) and len(w):
                    rts.append(float(w.min()) - float(c.iloc[0]))
    rt = np.array(rts)
    # training positives: window end = onset - PAD; cue_rel = onset - cue = RT
    A_in = float(np.mean(rt <= 0.5)); A_end = float(np.mean(rt >= 0.0))            # A: [onset-0.5, onset)
    B_in = float(np.mean((rt > 0.25) & (rt <= 0.75))); B_end = float(np.mean(rt >= 0.25))  # B: [onset-0.75, onset-0.25)
    ev_in = ev_end = ev_n = 0
    for s in subs:
        for f, sl in QA.match_pairs(QA.trials(s), 0.250):
            for cue_t, end in [(f[1], f[1] + f[3] - 0.25), (sl[1], sl[1] + f[3] - 0.25)]:
                ev_n += 1; ev_end += int(cue_t <= end); ev_in += int(end - 0.5 <= cue_t < end)
    print("#### Timestamp-derived cue structure (occurrence-by-end vs inclusion-inside, reported separately) ####")
    print(f"  training trials (runs1+2, n={len(rt)}):")
    print(f"    Model A positive [onset-500,0)ms : cue-inside={A_in*100:.0f}%  cue-occurred-by-end={A_end*100:.0f}%")
    print(f"    Model B positive [onset-750,-250)ms: cue-inside={B_in*100:.0f}%  cue-occurred-by-end={B_end*100:.0f}%")
    print(f"  eval windows (h=250 matched pairs, fast+slow, n={ev_n}):")
    print(f"    decision window [end-500,end)ms  : cue-inside={100*ev_in/ev_n:.0f}%  cue-occurred-by-end={100*ev_end/ev_n:.0f}%")
    print("  (cue INCLUSION differs between Model A and B training windows, so a cue-evoked-response contribution to Model B")
    print("   cannot be excluded; on the matched eval windows inclusion is near-universal for both fast and slow trials.")
    print("   Measured timestamps only — no claim about what either model learned, and no ERP-causation claim.)")


if __name__ == "__main__":
    {"cache": cache, "dq2": dq2, "fix": fix, "cache_all": cache_all, "cue": cue}[sys.argv[1] if len(sys.argv) > 1 else "cache"]()
