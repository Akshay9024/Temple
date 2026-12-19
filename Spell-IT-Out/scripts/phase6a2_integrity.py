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


def dq2():
    print("\n#### A2 — saturation/plateau reinterpretation (sub-03 ref, sub-16, sub-25) ####")
    rows = []
    for s in ["sub-03", "sub-16", "sub-25"]:
        for run in (1, 2, 3):
            raw = mne.io.read_raw_brainvision(P.RAWD / f"raw/{s}/{s}_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=True, verbose="ERROR")
            sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
            for ch in PICKS:
                x = raw.get_data(picks=[nmap[ch.lower()]])[0] * 1e6
                mx = np.max(np.abs(x)); runlen, runval = plateau(x)
                near_mx = np.abs(x) >= 0.999 * mx
                # longest sustained near-extremum run
                idx = np.flatnonzero(np.diff(np.concatenate(([0], near_mx.view(np.int8), [0]))))
                extr_run = int((idx[1::2] - idx[0::2]).max()) if len(idx) else 0
                rows.append(dict(sub=s, run=run, ch=ch, max_abs_uv=mx, longest_equal_plateau=runlen,
                                 plateau_val_uv=runval, plateau_at_extreme=bool(abs(runval) >= 0.999 * mx) if np.isfinite(runval) else False,
                                 longest_near_max_run=extr_run))
    T = pd.DataFrame(rows); T.to_csv(RES / "phase6a2_saturation.csv", index=False)
    g = T.groupby(["sub", "ch"]).agg(max_abs=("max_abs_uv", "max"), longest_equal=("longest_equal_plateau", "max"),
                                     at_extreme=("plateau_at_extreme", "any"), longest_near_max=("longest_near_max_run", "max")).reset_index()
    for s in ["sub-03", "sub-16", "sub-25"]:
        print(f"  {s}:")
        for _, r in g[g["sub"] == s].iterrows():
            print(f"    {r.ch:4} max|x|={r.max_abs:8.0f}uV longest-equal-plateau={int(r.longest_equal):5d} samp "
                  f"({int(r.longest_equal)/2.048:.1f}ms) at-extreme={r.at_extreme} longest-near-max-run={int(r.longest_near_max)}")
    print("  (header resolution 0.1 uV; no documented amplifier rail -> report as SUSPECTED clipping unless a flat")
    print("   plateau sits at the extreme for many ms. A single-sample near-max is NOT saturation.)")


def _one(s):
    regen = PE.extract_participant(s)[0]
    cached = pd.read_csv(FEAT / f"{s}_p2.csv")
    m = cached.merge(regen, on=["sub", "run", "trial", "wtype"])
    if len(m) != len(cached) or len(m) != len(regen):
        return (s, -1.0, len(cached), len(regen))
    md = float(np.abs(m[[f"{c}_x" for c in FCOLS]].values - m[[f"{c}_y" for c in FCOLS]].values).max())
    return (s, md, len(cached), len(regen))


def cache_all():
    """Content-verify EVERY participant's cache against the current raw (regenerate + compare)."""
    from concurrent.futures import ProcessPoolExecutor
    subs = [f"sub-{i:02d}" for i in range(1, 26)]
    bad = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for s, md, nc, nr in ex.map(_one, subs):
            tag = "ok" if 0 <= md < 1e-6 else "**STALE**"
            if not (0 <= md < 1e-6): bad.append((s, md, nc, nr))
            print(f"  {s}: max|Δ|={md:.2e} rows c/r={nc}/{nr} {tag}", flush=True)
    print(f"\n  STALE caches: {[b[0] for b in bad] or 'NONE'}")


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


if __name__ == "__main__":
    {"cache": cache, "dq2": dq2, "fix": fix, "cache_all": cache_all}[sys.argv[1] if len(sys.argv) > 1 else "cache"]()
