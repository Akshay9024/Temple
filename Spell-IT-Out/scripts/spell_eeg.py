"""Spell-IT-Out sub-01 overt: raw EEG quality + 3 onset-aligned trial plots.
Needs the BrainVision triplet (.vhdr/.vmrk/.eeg). No training.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, sosfilt, sosfilt_zi
import mne

D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/outputs"); OUT.mkdir(parents=True, exist_ok=True)
PICKS = ["Fz", "FCz", "Cz", "C3", "C4", "EOG"]
VHDR = D / "sub-01_ses-01_task-overt_run-01_eeg.vhdr"


def first_onsets(run: int) -> pd.DataFrame:
    d = pd.read_csv(D / f"sub-01_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    d["onset"] = pd.to_numeric(d["onset"])
    rows = []
    for ti, g in d.groupby("trial_index"):
        if ti == "n/a":
            continue
        cue = g[g.trial_type == "repetition_cue"].onset
        rw = g[g.trial_type == "repetition_word"].onset
        if len(cue) and len(rw):
            rows.append((int(ti), float(cue.iloc[0]), float(rw.min())))
    return pd.DataFrame(rows, columns=["trial", "cue", "onset"])


def main():
    raw = mne.io.read_raw_brainvision(VHDR, preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]
    nmap = {c.lower(): c for c in raw.ch_names}
    picks = [nmap[p.lower()] for p in PICKS if p.lower() in nmap]
    print(f"[EEG] sfreq={sf}  n_ch={len(raw.ch_names)}  dur={raw.times[-1]:.1f}s")
    print(f"[EEG] picks resolved: {picks}")
    print(f"[EEG] channel units (uV conversion via *1e6); reference=CPz (from eeg.json)")

    # ---- quality + PSD + line noise, on a mid-recording clean-ish minute ----
    t0 = raw.times[-1] / 2
    d = raw.get_data(picks=picks, start=int(t0 * sf), stop=int((t0 + 60) * sf)) * 1e6
    print("\n[QUALITY] ch | DC median(uV) | AC ptp(uV, 1-40Hz) | 50Hz/their-bg ratio")
    sos_hp = butter(4, 1.0, btype="high", fs=sf, output="sos")
    for ch, x in zip(picks, d):
        xh = sosfilt(sos_hp, x, zi=sosfilt_zi(sos_hp) * x[0])[0]
        f, P = welch(x - x.mean(), fs=sf, nperseg=int(4 * sf))
        line = P[(f >= 49) & (f <= 51)].max()
        bg = np.median(P[(f >= 40) & (f <= 48)])
        print(f"   {ch:4} {np.median(x):11.1f} {np.ptp(xh[int(sf):]):14.1f} {line/bg:10.1f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    for ch, x in zip(picks, d):
        f, P = welch(x - x.mean(), fs=sf, nperseg=int(4 * sf))
        ax.semilogy(f, P, lw=0.8, label=ch)
    ax.axvline(50, color="r", ls="--", lw=0.8, label="50 Hz line")
    ax.set_xlim(0, 100); ax.set_xlabel("Hz"); ax.set_ylabel("PSD (µV²/Hz)")
    ax.legend(fontsize=8); ax.set_title("Spell-IT-Out sub-01 overt run-01 — PSD (mid-recording 60 s)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "spell_psd.png", dpi=140); plt.close(fig)
    print(f"[PLOT] {OUT/'spell_psd.png'}")

    # ---- 3 representative onset-aligned trials (RT near p25/p50/p75) ----
    T = first_onsets(1)
    T["rt"] = T.onset - T.cue
    sel = [T.iloc[(T.rt - T.rt.quantile(q)).abs().argmin()] for q in (0.25, 0.5, 0.75)]
    sos = butter(4, [0.3, 40], btype="band", fs=sf, output="sos")
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=False)
    for ax, r in zip(axes, sel):
        cue, onset = r.cue, r.onset
        seg = raw.copy().crop(cue - 2.0, onset + 1.0).load_data(verbose="ERROR").pick(picks)
        x = seg.get_data() * 1e6
        xf = np.stack([sosfilt(sos, x[c], zi=sosfilt_zi(sos) * x[c, 0])[0] for c in range(len(picks))])
        t = seg.times + (cue - 2.0)
        off = np.arange(len(picks)) * 120
        for i, ch in enumerate(picks):
            ax.plot(t, xf[i] + off[i], lw=0.5, color="#1f3b63")
            ax.text(cue - 1.95, off[i] + 30, ch, fontsize=7, color="#1f3b63")
        ax.axvline(cue, color="#2a9d8f", lw=1.3)
        ax.axvline(onset, color="#c1121f", lw=1.3)
        ax.axvspan(onset - 0.5, onset, color="#c1121f", alpha=0.12)
        ax.set_xlim(cue - 1.0, onset + 0.5); ax.set_yticks([])
        ax.set_title(f"trial {int(r.trial)}  cue(green)  speech-onset(red)  RT={r.rt*1000:.0f}ms  "
                     f"shaded=-500..0ms  (causal 0.3-40Hz)", fontsize=9)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Spell-IT-Out sub-01 overt run-01 — onset-aligned trials (Fz/FCz/Cz/C3/C4/EOG)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.99]); fig.savefig(OUT / "spell_onset_trials.png", dpi=140); plt.close(fig)
    print(f"[PLOT] {OUT/'spell_onset_trials.png'}")


if __name__ == "__main__":
    main()
