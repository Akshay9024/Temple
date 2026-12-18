"""Reproduce the 5 held-out stimulus anchors and export BLIND clips for manual onset marking.

Blind = no onset/event lines drawn, outlier not indicated. Hidden diagnostics (auto onset,
residual, outlier id) are written to a side file the user is not shown.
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

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
EVENTS = DATA / "sub-01_ses-01_task-VCV_run-01_events.tsv"
OUT = Path("/Volumes/Ak_T7/Temple/data/ugr/outputs/blind_anchor_clips")
OUT.mkdir(parents=True, exist_ok=True)
ALPHA, BETA = 0.1745, 0.9999952


def hp_env(a, sr, lo=300.0, hi=4000.0, smooth=0.01):
    sos = butter(4, [lo, min(hi, sr / 2 - 1)], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, a, zi=sosfilt_zi(sos) * a[0])[0]
    w = max(1, int(smooth * sr))
    return np.sqrt(np.convolve(y ** 2, np.ones(w) / w, mode="same"))


def onset_in(env, sr, s_lo, s_hi, ref_lo, ref_hi, abs0, k_mad=8, frac=0.18, hold=0.04):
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


def read_abs(sr, t0, t1):
    a, _ = sf.read(str(WAV), start=int(t0 * sr), stop=int(t1 * sr), dtype="float32")
    return a.mean(1) if a.ndim > 1 else a


info = sf.info(str(WAV)); sr = info.samplerate
ev = pd.read_csv(EVENTS, sep="\t", encoding="utf-8-sig", keep_default_na=False)
pat = re.compile(r".*StartStimulus:Audio_(?!silence$)(.+)$")
aud_ev = [(r.onset, pat.match(str(r.trial_type)).group(1)) for _, r in ev.iterrows()
          if pat.match(str(r.trial_type))]
aud_ev.sort()
idx = list(range(5)) + list(range(len(aud_ev)//2, len(aud_ev)//2+5)) + list(range(len(aud_ev)-5, len(aud_ev)))
anchors = [aud_ev[i] for i in idx]

good = []
for e_on, word in anchors:
    a = read_abs(sr, e_on - 0.9, e_on + 0.3)
    env = hp_env(a, sr)
    a_on = onset_in(env, sr, e_on - 0.40, e_on + 0.12, e_on - 0.9, e_on - 0.45, e_on - 0.9)
    if a_on is not None:
        good.append((a_on, e_on, word))

good.sort(key=lambda g: g[0])                       # sort by A, same as audit
heldout = [good[i] for i in range(0, len(good), 3)]  # ho[::3]

# ----- user-facing (blind) clips + figure -----
PRE, POST = 0.65, 0.35
rows = []
fig, axes = plt.subplots(len(heldout), 1, figsize=(14, 3.0 * len(heldout)))
for k, (a_on, e_on, word) in enumerate(sorted(heldout, key=lambda g: g[1]), start=1):
    t0, t1 = e_on - PRE, e_on + POST
    clip = read_abs(sr, t0, t1)
    norm = clip / (np.abs(clip).max() + 1e-9) * 0.9
    fn = OUT / f"clip{k}_{word.strip()}.wav"
    sf.write(str(fn), norm.astype("float32"), sr)
    rows.append((k, word.strip(), t0, t1, fn.name, a_on, e_on))

    ax = axes[k - 1]
    f, tt, Z = stft(clip, fs=sr, nperseg=256, noverlap=224)
    S = 20 * np.log10(np.abs(Z) + 1e-6)
    ax.pcolormesh(tt + t0, f, S, shading="auto", cmap="magma", vmin=S.max() - 70, vmax=S.max())
    w = np.abs(clip); w = w / (w.max() + 1e-9) * f.max() * 0.9
    ax.plot(t0 + np.arange(len(clip)) / sr, w, color="#7fd0ff", lw=0.4, alpha=0.8)
    ax.set_ylim(0, 5000); ax.set_xlim(t0, t1)
    ax.set_xticks(np.arange(np.ceil(t0 * 10) / 10, t1, 0.1))
    ax.set_xticks(np.arange(np.round(t0, 2), t1, 0.05), minor=True)
    ax.grid(which="both", axis="x", alpha=0.25, color="w", lw=0.4)
    ax.set_title(f"Clip {k} — '{word.strip()}'   WAV {t0:.3f}–{t1:.3f} s", fontsize=9)
    ax.set_ylabel("Hz", fontsize=8); ax.tick_params(labelsize=7)
axes[-1].set_xlabel("time (s, original WAV timeline)")
fig.suptitle("Blind stimulus-playback clips — mark earliest audible playback onset (no marks shown)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.99])
fig.savefig(OUT / "blind_clips.png", dpi=140); plt.close(fig)

print("USER-FACING (no onset info):")
print(f"{'Clip':>4} {'TrialID(word)':>14} {'WAV_start':>11} {'WAV_end':>11}  file")
for k, word, t0, t1, fn, _, _ in rows:
    print(f"{k:>4} {word:>14} {t0:>11.3f} {t1:>11.3f}  {fn}")

# ----- hidden diagnostics (do NOT show user until they annotate) -----
hid = OUT / "_HIDDEN_truth.txt"
with open(hid, "w") as fh:
    fh.write("HIDDEN — auto onsets / residuals vs E=0.1745+0.9999952*A\n")
    for k, word, t0, t1, fn, a_on, e_on in rows:
        pred = ALPHA + BETA * a_on
        resid = (e_on - pred) * 1000
        fh.write(f"Clip {k} {word:>10}: event_E={e_on:.3f}  auto_A={a_on:.3f}  resid={resid:+.1f} ms\n")
print(f"\n[hidden truth written to {hid} — not for user]")
print(f"[figure] {OUT/'blind_clips.png'}")
