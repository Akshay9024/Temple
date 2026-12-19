"""Phase 6A.1 — targeted data-quality audit of sub-16 / sub-25 vs cohort (sub-02..25, all 3 runs).
Per channel FCz/Cz/C3/C4/EOG: header scaling, raw/filtered amplitude, robust RMS, flatline, clipping,
discontinuities, transients, PSD line-noise, mu/beta power, slow-feature variance, near-epsilon log-power.
Traces extreme cached features to (run,trial,channel). Retains all participants; reports exclusion
sensitivity separately. Reads raw; writes only phase6a1_dq_*.csv. No repair/removal of data."""
import sys, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
import mne
import phase5_replay as P

RES = Path(__file__).resolve().parent.parent / "results"
FEAT = P.RAWD / "phase4" / "features"
PICKS = ["FCz", "Cz", "C3", "C4", "EOG"]
SUBS = [f"sub-{i:02d}" for i in range(2, 26)]
SKIP = 2000  # drop filter-init transient (~1 s)
EPS_LOG = np.log(1e-12)  # -27.63; feature floor for near-zero band power


def hdr_res(vhdr):
    res = {}
    for l in open(vhdr, encoding="latin-1"):
        m = re.match(r"Ch\d+=([^,]+),[^,]*,([^,]+),(.*)", l.strip())
        if m:
            res[m.group(1).lower()] = (m.group(2).strip(), m.group(3).strip())
    return res


def worker(sub):
    out = []
    for run in (1, 2, 3):
        vhdr = P.RAWD / f"raw/{sub}/{sub}_ses-01_task-overt_run-0{run}_eeg.vhdr"
        hr = hdr_res(vhdr)
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
        sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
        fl = P._filts(sf)
        for ci, ch in enumerate(PICKS):
            x = raw.get_data(picks=[nmap[ch.lower()]])[0] * 1e6
            dx = np.abs(np.diff(x))
            med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
            xf = P.causal(fl["bp"], P.causal(fl["notch"], x))[SKIP:]
            slow = P.causal(fl["low"], P.causal(fl["bp"], P.causal(fl["notch"], x)))[SKIP:]
            frms = np.std(xf); fmad = np.median(np.abs(xf - np.median(xf))) * 1.4826
            f, Pw = welch(x - x.mean(), fs=sf, nperseg=4096)
            band = lambda a, b: Pw[(f >= a) & (f < b)].mean()
            neigh = Pw[((f >= 40) & (f < 49)) | ((f > 51) & (f <= 60))].mean()
            res, unit = hr.get(ch.lower(), ("n/a", "n/a"))
            out.append(dict(sub=sub, run=run, ch=ch, hdr_res=res, hdr_unit=unit,
                            raw_ptp=np.ptp(x), raw_dc=med, robust_rms=mad,
                            max_abs=np.max(np.abs(x)), clip_frac=float(np.mean(np.abs(x) >= 0.999 * np.max(np.abs(x)))),
                            flat_frac=float(np.mean(dx < 1e-4)), jumps_gt100uV=int(np.sum(dx > 100)),
                            filt_rms=frms, filt_p1_99=np.percentile(xf, 99) - np.percentile(xf, 1),
                            transient_frac=float(np.mean(np.abs(xf) > 8 * fmad)),
                            line50_ratio=float(Pw[(f >= 49) & (f <= 51)].max() / (neigh + 1e-20)),
                            mu_pow=band(8, 13), beta_pow=band(13, 30), slow_var=float(np.var(slow))))
    return out


def trace_features(sub):
    d = pd.read_csv(FEAT / f"{sub}_p2.csv"); d = d[d.wtype.isin(["pos", "easy", "anticip"])]
    X = d[[f"f{i}" for i in range(40)]].values
    fv = X.var(0)  # per-feature variance
    chvar = {ch: fv[ci * 8:ci * 8 + 8].sum() for ci, ch in enumerate(PICKS)}
    top = int(np.argmax(fv)); topch = PICKS[top // 8]; typ = ["slow0", "slow1", "slow2", "slow3", "slow4", "slope", "logmu", "logbeta"][top % 8]
    # row with the largest |feature| and its (run,trial)
    r, cidx = np.unravel_index(np.argmax(np.abs(X)), X.shape)
    row = d.iloc[r]
    logmu = X[:, [6, 14, 22, 30]]; logbeta = X[:, [7, 15, 23, 31]]
    near_eps = int(np.sum(np.isclose(logmu, EPS_LOG, atol=0.5)) + np.sum(np.isclose(logbeta, EPS_LOG, atol=0.5)))
    return dict(sub=sub, total_featvar=float(fv.sum()), top_feat=f"{topch}/{typ}", top_featvar=float(fv[top]),
                chvar=chvar, max_abs_feat=float(np.abs(X).max()), max_at=f"run{int(row.run)}/trial{int(row.trial)}/{PICKS[cidx//8]}",
                near_epsilon_logpow=near_eps)


def run():
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(worker, SUBS):
            rows += r; print("  done", r[0]["sub"], flush=True)
    D = pd.DataFrame(rows); D.to_csv(RES / "phase6a1_dq_channels.csv", index=False)
    print("[dq] saved phase6a1_dq_channels.csv"); report(D)


def report(D=None):
    if D is None:
        D = pd.read_csv(RES / "phase6a1_dq_channels.csv")
    metrics = ["raw_ptp", "robust_rms", "filt_rms", "slow_var", "line50_ratio", "mu_pow", "beta_pow",
               "flat_frac", "clip_frac", "transient_frac", "jumps_gt100uV"]
    print("\n#### Cohort per-channel distribution (median [p5,p95] over 24 subs x 3 runs) & sub-16/25 robust-z ####")
    for ch in PICKS:
        dc = D[D.ch == ch]
        print(f"\n [{ch}]")
        for mcol in metrics:
            v = dc[mcol].values; med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 + 1e-12
            p5, p95 = np.percentile(v, [5, 95])
            z16 = (dc[dc["sub"] == "sub-16"][mcol].values - med) / mad
            z25 = (dc[dc["sub"] == "sub-25"][mcol].values - med) / mad
            flag = "  <== OUTLIER" if (np.abs(z16) > 5).any() or (np.abs(z25) > 5).any() else ""
            print(f"   {mcol:16} med={med:10.3f} [p5,p95]=[{p5:9.3f},{p95:9.3f}] | sub-16 z={np.round(z16,1)} sub-25 z={np.round(z25,1)}{flag}")

    print("\n#### Cached-feature trace (sub-16, sub-25 vs a normal sub-03) ####")
    for s in ["sub-03", "sub-16", "sub-25"]:
        t = trace_features(s)
        print(f"  {s}: total feat-var={t['total_featvar']:.0f} | per-ch var={ {k: round(v,0) for k,v in t['chvar'].items()} }")
        print(f"       top feature={t['top_feat']} (var={t['top_featvar']:.0f}); max|feat|={t['max_abs_feat']:.0f} at {t['max_at']}; "
              f"near-epsilon log-power features={t['near_epsilon_logpow']}")

    # exclusion sensitivity (reads Phase 6A outputs if present)
    print("\n#### Exclusion sensitivity (retain in primary; this is a SEPARATE check) ####")
    try:
        A = pd.read_csv(RES / "phase6a_expA_pairs.csv"); d = A[A.horizon == 0.25]
        for lbl, sub in [("all", d), ("excl sub-16/25", d[~d["sub"].isin(["sub-16", "sub-25"])])]:
            c = (sub["p_fast_4ch"] > sub["p_slow_4ch"]).astype(float); c[sub["p_fast_4ch"] == sub["p_slow_4ch"]] = 0.5
            print(f"  ExpA 4ch concordance @250ms [{lbl}]: pooled={c.mean():.3f} (pairs={len(c)}, subs={sub['sub'].nunique()})")
    except FileNotFoundError:
        print("  (phase6a_expA_pairs.csv not found — run phase6a first)")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
