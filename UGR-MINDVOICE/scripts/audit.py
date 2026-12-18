"""Synchronization & speech-onset validation audit for UGR-MINDVOICE sub-01 ses-01 only.

No model training, no extra downloads. Does not assume equal clock origins and does
not use participant reaction times as anchors. Anchors = auditory stimulus playback
captured in the microphone (StartStimulus:Audio events), which are behaviour-independent.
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
from scipy.signal import butter, sosfilt, sosfilt_zi, stft
from scipy.stats import theilslopes
import mne

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
EDF = DATA / "sub-01_ses-01_task-VCV_run-01_eeg.edf"
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
EVENTS = DATA / "sub-01_ses-01_task-VCV_run-01_events.tsv"
OUT = Path("/Volumes/Ak_T7/Temple/data/ugr/outputs")
PICKS = ["Fz", "Cz", "C3", "C4"]
OUT.mkdir(parents=True, exist_ok=True)


def hp_env(a: np.ndarray, sr: int, lo: float = 300.0, hi: float = 4000.0, smooth: float = 0.01):
    """Causal high-band energy envelope (robust to low-freq room/handling noise)."""
    sos = butter(4, [lo, min(hi, sr / 2 - 1)], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, a, zi=sosfilt_zi(sos) * a[0])[0]
    w = max(1, int(smooth * sr))
    return np.sqrt(np.convolve(y ** 2, np.ones(w) / w, mode="same"))


def onset_in(env: np.ndarray, sr: int, s_lo: float, s_hi: float, ref_lo: float, ref_hi: float,
             abs0: float, k_mad: float = 10.0, frac: float = 0.15, hold: float = 0.05):
    """First sustained rise inside [s_lo,s_hi) (abs seconds); floor from [ref_lo,ref_hi)."""
    r = env[int((ref_lo - abs0) * sr):int((ref_hi - abs0) * sr)]
    med = np.median(r); mad = np.median(np.abs(r - med)) + 1e-12
    floor = np.percentile(r, 25)
    seg = env[int((s_lo - abs0) * sr):int((s_hi - abs0) * sr)]
    if len(seg) == 0:
        return None
    peak = float(seg.max())
    if peak < med + k_mad * mad:
        return None
    thr = max(floor + frac * (peak - floor), med + k_mad * mad)
    h = int(hold * sr)
    above = seg > thr
    for i in range(len(above) - h):
        if above[i:i + h].all():
            return s_lo + i / sr
    return None


def read_abs(sr: int, t0: float, t1: float):
    a, _ = sf.read(str(WAV), start=int(t0 * sr), stop=int(t1 * sr), dtype="float32")
    return a.mean(1) if a.ndim > 1 else a


def panel(ax, a: np.ndarray, sr: int, abs0: float, lines, title: str, view):
    f, tt, Z = stft(a, fs=sr, nperseg=512, noverlap=384)
    S = 20 * np.log10(np.abs(Z) + 1e-6)
    ax.pcolormesh(tt + abs0, f, S, shading="auto", cmap="magma", vmin=S.max() - 70, vmax=S.max())
    env = np.abs(a); env = env / (env.max() + 1e-9) * (f.max() * 0.9)
    tax = abs0 + np.arange(len(a)) / sr
    ax.plot(tax, env, color="#7fd0ff", lw=0.4, alpha=0.8)
    for x, c, _lab in lines:
        if x is not None:
            ax.axvline(x, color=c, lw=1.2)
    ax.set_ylim(0, 5000); ax.set_xlim(*view)
    ax.set_title(title, fontsize=8); ax.set_ylabel("Hz", fontsize=7)
    ax.tick_params(labelsize=6)


def main() -> None:
    raw = mne.io.read_raw_edf(EDF, preload=False, verbose="ERROR")
    sfe = raw.info["sfreq"]; n = raw.n_times
    info = sf.info(str(WAV)); sr = info.samplerate
    eeg_dur, aud_dur = n / sfe, info.frames / sr
    print(f"EEG dur={eeg_dur:.3f}s ({n} samp)  AUDIO dur={aud_dur:.3f}s ({info.frames} frames)  "
          f"nominal mismatch={eeg_dur-aud_dur:+.3f}s")

    name_map = {c.lower(): c for c in raw.ch_names}
    picks = [name_map[p.lower()] for p in PICKS]
    ev = pd.read_csv(EVENTS, sep="\t", encoding="utf-8-sig", keep_default_na=False)

    # ---- amplitude / DC audit (unfiltered vs causal high-pass) ----
    d = raw.get_data(picks=picks, start=int(2570 * sfe), stop=int(2576 * sfe)) * 1e6
    sos_hp = butter(4, 0.5, btype="high", fs=sfe, output="sos")
    dhp = np.stack([sosfilt(sos_hp, d[c], zi=sosfilt_zi(sos_hp) * d[c, 0])[0] for c in range(len(picks))])
    print("\n[AMPLITUDE] ch | raw median(uV) | raw ptp(uV) | hp ptp(uV)")
    for ch, r, h in zip(picks, d, dhp):
        print(f"   {ch:3} {np.median(r):10.1f} {np.ptp(r):9.1f} {np.ptp(h):9.1f}")

    # ---- stimulus anchors: Audio StartStimulus, non-silence ----
    pat = re.compile(r".*StartStimulus:Audio_(?!silence$)(.+)$")
    pat_end = re.compile(r".*EndStimulus:Audio_(?!silence$)")
    aud_ev = [(r.onset, pat.match(str(r.trial_type)).group(1)) for _, r in ev.iterrows()
              if pat.match(str(r.trial_type))]
    aud_ev.sort()
    idx = list(range(5)) + list(range(len(aud_ev)//2, len(aud_ev)//2+5)) + list(range(len(aud_ev)-5, len(aud_ev)))
    anchors = [aud_ev[i] for i in idx]

    print("\n[STIMULUS ANCHORS] detect playback onset in WAV (search event-0.40..+0.12 s; excludes repetition blob)")
    rows_fig, pairs = [], []
    for e_on, word in anchors:
        a = read_abs(sr, e_on - 0.9, e_on + 0.3)
        env = hp_env(a, sr)
        a_on = onset_in(env, sr, e_on - 0.40, e_on + 0.12, e_on - 0.9, e_on - 0.45, e_on - 0.9,
                        k_mad=8, frac=0.18, hold=0.04)
        pairs.append((a_on, e_on, word))
        rel = None if a_on is None else (a_on - e_on) * 1000
        print(f"   t={e_on:9.3f}s word={word:>8}  stim_onset={'   NA   ' if a_on is None else f'{a_on:9.3f}s'}"
              f"  onset-event={'  NA' if rel is None else f'{rel:7.1f} ms'}")
        rows_fig.append((a, e_on, word, a_on))

    good = [(a, e) for (a, e, w) in pairs if a is not None]
    print(f"\n[ANCHOR FIT] usable anchors: {len(good)}/{len(pairs)}  (robust Theil-Sen; audio A -> EEG E)")
    fit = None
    if len(good) >= 6:
        A = np.array([g[0] for g in good]); E = np.array([g[1] for g in good])
        order = np.argsort(A); A, E = A[order], E[order]
        ho = np.zeros(len(A), bool); ho[::3] = True           # hold out ~1/3, spread across clusters
        At, Et, Av, Ev_ = A[~ho], E[~ho], A[ho], E[ho]
        beta, alpha, blo, bhi = theilslopes(Et, At)
        res_tr = Et - (alpha + beta * At)
        res_ho = Ev_ - (alpha + beta * Av)
        ppm = (beta - 1) * 1e6
        mid = (A.min() + A.max()) / 2
        off_mid = (alpha + beta * mid) - mid
        print(f"   E = {alpha:+.4f} + {beta:.9f}*A    drift = {ppm:+.1f} ppm  (95% slope CI "
              f"[{(blo-1)*1e6:+.1f},{(bhi-1)*1e6:+.1f}] ppm)")
        print(f"   offset EEG-audio at session midpoint = {off_mid*1000:+.1f} ms")
        print(f"   train  resid: median|r|={np.median(np.abs(res_tr))*1000:.1f} ms  max={np.abs(res_tr).max()*1000:.1f} ms (n={len(At)})")
        print(f"   HELD-OUT resid: median|r|={np.median(np.abs(res_ho))*1000:.1f} ms  max={np.abs(res_ho).max()*1000:.1f} ms (n={len(Av)})")
        pred_end = alpha + beta * aud_dur
        print(f"   audio end {aud_dur:.3f}s -> predicted EEG {pred_end:.3f}s; EEG true end {eeg_dur:.3f}s; "
              f"trailing gap {eeg_dur-pred_end:+.3f}s (unexplained by offset+drift)")
        fit = (alpha, beta, At, Et, Av, Ev_)

    # ---- Figure A: stimulus anchors ----
    fig, axes = plt.subplots(5, 3, figsize=(16, 12))
    for ax, (a, e_on, word, a_on) in zip(axes.ravel(), rows_fig):
        panel(ax, a, sr, e_on - 0.9,
              [(e_on, "#39ff14", "event"), (a_on, "#ff2a2a", "stim onset")],
              f"Audio stim '{word}'  event={e_on:.2f}s  "
              f"{'' if a_on is None else f'Δ={(a_on-e_on)*1000:+.0f}ms'}",
              (e_on - 0.5, e_on + 0.25))
    fig.suptitle("Fig A — Stimulus-playback anchors in mic (green=StartStimulus event, red=detected playback onset)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "audit_A_stimulus_anchors.png", dpi=120); plt.close(fig)
    print(f"\n[PLOT] {OUT/'audit_A_stimulus_anchors.png'}")

    # ---- overt text/picture trials for manual onset verification ----
    sp = re.compile(r"RealWords(?:Experiment)StartSpeech:(Text|Pictures)_(?!silence$)(.+)$")
    sp_syl = re.compile(r"RealSyllablesExperimentStartSpeech:Text_(?!silence$)(.+)$")
    speech = []
    for _, r in ev.iterrows():
        tt = str(r.trial_type)
        m = sp.match(tt)
        if m:
            speech.append((r.onset, m.group(1), m.group(2)))
        elif sp_syl.match(tt):
            speech.append((r.onset, "Text", sp_syl.match(tt).group(1)))
    speech.sort()
    sel = speech[:5] + speech[len(speech)//2:len(speech)//2+5] + speech[-5:]

    print("\n[OVERT SPEECH ONSETS] cue -> first speech burst (manual-verify via Fig B)")
    fig, axes = plt.subplots(5, 3, figsize=(16, 12))
    for ax, (cue, mod, word) in zip(axes.ravel(), sel):
        a = read_abs(sr, cue - 0.5, cue + 2.3)
        env = hp_env(a, sr, lo=120.0)
        t0 = onset_in(env, sr, cue, cue + 2.0, cue - 0.45, cue, cue - 0.5, k_mad=8, frac=0.12, hold=0.06)
        rt = None if t0 is None else (t0 - cue) * 1000
        print(f"   cue={cue:9.3f}s {mod:8} word={word:>8}  onset={'   NA   ' if t0 is None else f'{t0:9.3f}s'}"
              f"  RT={'  NA' if rt is None else f'{rt:5.0f} ms'}")
        panel(ax, a, sr, cue - 0.5,
              [(cue, "#39ff14", "cue"), (t0, "#ff2a2a", "onset")],
              f"{mod} '{word}'  cue={cue:.1f}s  {'RT=NA' if rt is None else f'RT={rt:.0f}ms'}",
              (cue - 0.4, cue + 2.1))
    fig.suptitle("Fig B — Overt text/picture trials: waveform+spectrogram (green=go-cue, red=detected speech onset)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "audit_B_overt_onsets.png", dpi=120); plt.close(fig)
    print(f"[PLOT] {OUT/'audit_B_overt_onsets.png'}")

    # ---- Figure C: bufanda 145 vs 187 ms, and raw vs high-pass EEG ----
    cue_b = 2575.587
    a = read_abs(sr, cue_b - 0.5, cue_b + 1.2)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    panel(axes[0], a, sr, cue_b - 0.5,
          [(cue_b, "#39ff14", "cue"), (2575.732, "#ffd21a", "crude 145ms"), (2575.774, "#ff2a2a", "burst 187ms")],
          "Fig C1 — 'bufanda' onset: crude detector (yellow, 145ms) vs first voiced burst (red, 187ms)",
          (cue_b - 0.3, cue_b + 1.0))
    t = 2570 + np.arange(d.shape[1]) / sfe
    axes[1].plot(t, d[0] - np.median(d[0]), lw=0.5, label="Fz raw (DC removed for view)", color="#999")
    axes[1].plot(t, dhp[0], lw=0.5, label="Fz causal 0.5 Hz high-pass", color="#1f3b63")
    axes[1].set_xlim(2574.6, 2576.2); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    axes[1].set_title(f"Fig C2 — EEG amplitude: Fz raw DC offset ~{np.median(d[0]):.0f} µV, AC ptp ~{np.ptp(dhp[0]):.0f} µV",
                      fontsize=9)
    axes[1].set_xlabel("time (s)"); axes[1].set_ylabel("µV")
    fig.tight_layout()
    fig.savefig(OUT / "audit_C_bufanda_amplitude.png", dpi=130); plt.close(fig)
    print(f"[PLOT] {OUT/'audit_C_bufanda_amplitude.png'}")


if __name__ == "__main__":
    main()
