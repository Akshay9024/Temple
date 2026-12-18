"""One-recording sanity check for UGR-MINDVOICE (sub-01 ses-01, task-VCV).

Verifies: EDF readable, Fz/Cz/C3/C4 present, audio session-synchronized,
and that an acoustic speech onset can be derived inside the cued Speech window.
Produces one figure (Fz, Cz, C3, C4 + audio envelope) marking the go-cue,
the acoustic onset, and the shaded -500..0 ms intent window before onset.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfilt_zi

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
EDF = DATA / "sub-01_ses-01_task-VCV_run-01_eeg.edf"
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
EVENTS = DATA / "sub-01_ses-01_task-VCV_run-01_events.tsv"
OUT = Path("/Volumes/Ak_T7/Temple/data/ugr/outputs")
PICKS = ["Fz", "Cz", "C3", "C4"]


def pick_overt_trials(ev: pd.DataFrame, n: int = 8):
    """First N overt spoken Text-word trials as (cue, end, content)."""
    pat = re.compile(r"RealWordsExperimentStartSpeech:Text_(?!silence$)(.+)$")
    starts = [(r.onset, pat.match(str(r.trial_type)).group(1))
              for _, r in ev.iterrows() if pat.match(str(r.trial_type))]
    ends = ev[ev.trial_type.astype(str).str.match(
        r"RealWordsExperimentEndSpeech:Text_")].onset.to_numpy()
    return [(c, ends[ends > c][0], content) for c, content in starts[:n]]


def acoustic_onset(env: np.ndarray, sr: int, t_cue: float, t_end: float):
    """First sustained speech burst after the cue.

    Threshold is a fraction of the trial's own burst height above a quiet pre-cue
    floor (scale-robust); the burst must persist >=60 ms to reject transient blips.
    """
    lo, hi = int(t_cue * sr), int(t_end * sr)
    seg = env[lo:hi]
    floor_seg = env[int((t_cue - 0.4) * sr):lo]
    med = np.median(floor_seg) if len(floor_seg) else float(seg.min())
    mad = np.median(np.abs(floor_seg - med)) + 1e-9
    floor = np.percentile(floor_seg, 25) if len(floor_seg) else float(seg.min())
    peak = float(seg.max())
    if peak < med + 6.0 * mad:
        return None, floor                                  # no real burst
    thr = floor + 0.15 * (peak - floor)
    hold = int(0.06 * sr)
    above = seg > thr
    for i in range(len(above) - hold):
        if above[i:i + hold].all():
            return (lo + i) / sr, thr
    return None, thr


def envelope(x: np.ndarray, sr: int) -> np.ndarray:
    w = max(1, int(0.02 * sr))
    return np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same"))


def read_audio_abs(sr: int, t0: float, t1: float):
    """Read [t0, t1) using absolute recording-clock seconds; returns (env, start_sample)."""
    lo = int(t0 * sr)
    aud, _ = sf.read(str(WAV), start=lo, stop=int(t1 * sr), dtype="float32")
    if aud.ndim > 1:
        aud = aud.mean(1)
    return aud, lo


def main() -> None:
    import mne
    OUT.mkdir(parents=True, exist_ok=True)

    raw = mne.io.read_raw_edf(EDF, preload=False, verbose="ERROR")
    sfreq = raw.info["sfreq"]
    name_map = {c.lower(): c for c in raw.ch_names}
    missing = [p for p in PICKS if p.lower() not in name_map]
    if missing:
        raise SystemExit(f"Missing target channels: {missing}")
    picks = [name_map[p.lower()] for p in PICKS]
    print(f"[EEG] sfreq={sfreq} Hz  n_ch={len(raw.ch_names)}  dur={raw.times[-1]:.1f} s")
    print(f"[EEG] target channels resolved: {picks}")

    info = sf.info(str(WAV))
    aud_dur = info.frames / info.samplerate
    print(f"[AUDIO] sr={info.samplerate} Hz  ch={info.channels}  dur={aud_dur:.1f} s")
    print(f"[SYNC] |EEG dur - audio dur| = {abs(raw.times[-1] - aud_dur):.2f} s")

    ev = pd.read_csv(EVENTS, sep="\t", encoding="utf-8-sig", keep_default_na=False)
    trials = pick_overt_trials(ev, n=12)
    sr = info.samplerate

    print("\n[SYNC CHECK] reaction time (acoustic onset - go cue), first overt Text words:")
    rows = []
    for t_cue, t_end, content in trials:
        aud, lo = read_audio_abs(sr, t_cue - 0.5, t_end + 0.5)
        env = np.zeros(int((t_end + 0.5) * sr) + 1, dtype="float32")
        e = envelope(aud, sr)
        env[lo:lo + len(e)] = e
        t0, _ = acoustic_onset(env, sr, t_cue, t_end)
        rt = None if t0 is None else (t0 - t_cue) * 1000
        rows.append((t_cue, t_end, content, t0))
        print(f"   cue={t_cue:8.3f}s  end={t_end:8.3f}s  word={content:>5}  "
              f"onset={'   NA   ' if t0 is None else f'{t0:8.3f}s'}  "
              f"RT={'  NA' if rt is None else f'{rt:4.0f} ms'}")

    chosen = next((r for r in rows if r[3] is not None), None)
    if chosen is None:
        raise SystemExit("No acoustic onset found -> audio/sync check FAILED.")
    t_cue, t_end, content, t0 = chosen
    print(f"\n[CHOSEN] word={content!r}  cue={t_cue:.3f}s  onset={t0:.3f}s  RT={(t0-t_cue)*1000:.0f} ms")

    pad = 2.0
    seg = raw.copy().crop(t_cue - pad, min(t0 + 1.0, raw.times[-1])).load_data(verbose="ERROR")
    seg.pick(picks)
    x = seg.get_data() * 1e6
    sos = butter(4, [0.3, 40], btype="band", fs=sfreq, output="sos")
    zi0 = sosfilt_zi(sos)
    xf = np.stack([sosfilt(sos, x[c], zi=zi0 * x[c, 0])[0] for c in range(x.shape[0])])
    t = seg.times + (t_cue - pad)

    aud, lo = read_audio_abs(sr, t_cue - pad, t0 + 1.0)
    env = envelope(aud, sr)
    t_aud = (lo + np.arange(len(aud))) / sr

    fig, axes = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
    view = (t_cue - 1.0, t0 + 0.5)
    for ax, ch, row in zip(axes[:4], picks, xf):
        ax.plot(t, row, lw=0.6, color="#1f3b63")
        ax.set_ylabel(f"{ch}\n(µV)")
        ax.axvline(t_cue, color="#2a9d8f", lw=1.3)
        ax.axvline(t0, color="#c1121f", lw=1.3)
        ax.axvspan(t0 - 0.5, t0, color="#c1121f", alpha=0.12)
        ax.grid(alpha=0.25)
    axes[4].plot(t_aud, env, lw=0.6, color="#555")
    axes[4].set_ylabel("audio\nenv")
    axes[4].axvline(t_cue, color="#2a9d8f", lw=1.3, label="go-cue (StartSpeech)")
    axes[4].axvline(t0, color="#c1121f", lw=1.3, label="acoustic onset")
    axes[4].axvspan(t0 - 0.5, t0, color="#c1121f", alpha=0.12, label="-500..0 ms (intent)")
    axes[4].legend(loc="upper left", fontsize=8)
    axes[4].set_xlabel("time (s, EEG recording clock)")
    axes[0].set_title(
        f"UGR-MINDVOICE sub-01 ses-01 — overt Text word {content!r}  |  "
        f"cue={t_cue:.2f}s  onset={t0:.2f}s  RT={(t0-t_cue)*1000:.0f} ms  (causal 0.3-40 Hz)")
    for ax in axes:
        ax.set_xlim(*view)
    fig.tight_layout()
    fp = OUT / "sanity_sub-01_ses-01_overt_text.png"
    fig.savefig(fp, dpi=140)
    print(f"\n[PLOT] saved {fp}")


if __name__ == "__main__":
    main()
