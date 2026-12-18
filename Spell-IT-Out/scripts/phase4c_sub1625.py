"""Investigate sub-16/sub-25 vs normal participants: header scaling, RMS/ptp/PSD, feature sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch, butter, sosfilt, sosfilt_zi
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import mne

RAWD = Path("/Volumes/Ak_T7/Temple/data/spellitout")
FEAT = RAWD / "phase4" / "features"
PICKS = ["FCz", "Cz", "C3", "C4", "EOG"]; F4 = [f"f{i}" for i in range(32)]


def stats(sub):
    d = RAWD / ("sub-01" if sub == "sub-01" else f"raw/{sub}")
    vhdr = d / f"{sub}_ses-01_task-overt_run-01_eeg.vhdr"
    res = [l.strip() for l in open(vhdr) if l.startswith("Ch") and "=" in l][:3]
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    nmap = {c.lower(): c for c in raw.ch_names}; x = raw.get_data(picks=[nmap[p.lower()] for p in PICKS]) * 1e6
    sos = butter(4, [0.1, 40], "band", fs=raw.info["sfreq"], output="sos")
    xf = np.stack([sosfilt(sos, x[c], zi=sosfilt_zi(sos)*x[c, 0])[0] for c in range(len(PICKS))])
    f, P = welch(x[1]-x[1].mean(), fs=raw.info["sfreq"], nperseg=4096)       # Cz PSD
    return dict(sub=sub, res_hdr=res[0] if res else "n/a",
                raw_ptp=np.median([np.ptp(x[c]) for c in range(4)]),
                raw_dc=np.median([np.median(x[c]) for c in range(4)]),
                filt_rms=np.median([np.std(xf[c, 2000:]) for c in range(4)]),
                filt_ptp=np.median([np.percentile(xf[c, 2000:], 99)-np.percentile(xf[c, 2000:], 1) for c in range(4)]),
                alpha_pow=P[(f >= 8) & (f <= 13)].mean(), hi_pow=P[(f >= 30) & (f <= 45)].mean())


print("######## (3) sub-16/25 vs normal (sub-02, sub-03) raw/filtered stats ########")
rows = [stats(s) for s in ["sub-02", "sub-03", "sub-16", "sub-25"]]
for r in rows:
    print(f"  {r['sub']}: raw_ptp={r['raw_ptp']:.0f}uV raw_DC={r['raw_dc']:.0f}uV filt_RMS={r['filt_rms']:.1f}uV "
          f"filt_ptp(1-99%)={r['filt_ptp']:.0f}uV alpha_pow={r['alpha_pow']:.2f} hi_pow={r['hi_pow']:.3f}")
    print(f"      hdr: {r['res_hdr']}")

# feature-distribution of sub-16/25 vs cohort (from cache)
print("\n  cached EEG-4ch feature variance (reference): typical ~30-560; sub-16=6320 sub-25=22578")
P2 = {s: pd.read_csv(FEAT/f"{s}_p2.csv") for s in ["sub-02", "sub-16", "sub-25"]}
for s in ["sub-02", "sub-16", "sub-25"]:
    b = P2[s][P2[s].wtype.isin(["pos", "easy", "anticip"])]
    X = b[F4].values
    print(f"    {s}: feat median|slowbins|={np.median(np.abs(X[:, [i for ch in range(4) for i in range(ch*8, ch*8+5)]])):.1f} "
          f"max|feat|={np.max(np.abs(X)):.0f} logmu_mean={np.mean(X[:, [6,14,22,30]]):.2f}")

# sensitivity: within-participant D(b40) and population pool WITH vs WITHOUT sub-16/25
print("\n######## sensitivity: exclude sub-16/25 ########")
allsubs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv")); pool = [s for s in allsubs if s != "sub-01"]
base = {s: pd.read_csv(FEAT/f"{s}_p2.csv").pipe(lambda d: d[d.wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True)) for s in allsubs}
def Dauc(t):
    d = base[t]; cal = d[d.run.isin([1, 2])]; te = d[d.run == 3]
    sc = StandardScaler().fit(cal[F4].values)
    lr = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(cal[F4].values), cal.label.values)
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(te.label.values, lr.predict_proba(sc.transform(te[F4].values))[:, 1])
D = {t: Dauc(t) for t in pool}
keep = [s for s in pool if s not in ("sub-16", "sub-25")]
print(f"  Strategy-D (scratch, b~40) mean AUROC: all 24 = {np.mean(list(D.values())):.3f}; "
      f"excl sub-16/25 (22) = {np.mean([D[s] for s in keep]):.3f}")
print(f"  sub-16 D={D['sub-16']:.3f}  sub-25 D={D['sub-25']:.3f}  (their own personalized models)")
