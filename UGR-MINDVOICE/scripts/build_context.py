"""Re-export the same 5 held-out anchors with full trial context (prompt -> ISI -> reply),
blind (no onset/event lines), plus a comparison against the original prompt recordings.
Timing correction is untouched; nothing is refit.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import stft

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
OUT = Path("/Volumes/Ak_T7/Temple/data/ugr/outputs/blind_anchor_clips")
CTX = OUT / "context"; CTX.mkdir(parents=True, exist_ok=True)
PROMPTS = Path("/private/tmp/claude-501/s/346710092405/scratchpad/prompts")

# (word, block_kind, StartStimulus, EndSpeech, prompt_file, pre_roll)
TR = [
    ("CLO", "covert",  22.822,   26.328, "clo.wav", 0.6),
    ("JI", "covert",  121.834,  125.228, "ji.wav", 1.4),
    ("BA", "overt",  2274.970, 2278.502, "ba.wav", 0.6),
    ("arpa", "overt", 5957.120, 5961.265, "arpa.wav", 0.6),
    ("gatulón", "overt", 6011.170, 6015.465, "gatulon.wav", 0.6),
]
POST = 0.6


def read_abs(sr, t0, t1):
    a, _ = sf.read(str(WAV), start=int(t0 * sr), stop=int(t1 * sr), dtype="float32")
    return a.mean(1) if a.ndim > 1 else a


def spec(ax, a, sr, abs0, view, title):
    f, tt, Z = stft(a, fs=sr, nperseg=512, noverlap=448)
    S = 20 * np.log10(np.abs(Z) + 1e-6)
    ax.pcolormesh(tt + abs0, f, S, shading="auto", cmap="magma", vmin=S.max() - 70, vmax=S.max())
    w = np.abs(a); w = w / (w.max() + 1e-9) * f.max() * 0.9
    ax.plot(abs0 + np.arange(len(a)) / sr, w, color="#7fd0ff", lw=0.35, alpha=0.8)
    ax.set_ylim(0, 5000); ax.set_xlim(*view); ax.set_ylabel("Hz", fontsize=8)
    ax.set_title(title, fontsize=9); ax.tick_params(labelsize=7)
    ax.grid(axis="x", which="both", alpha=0.2, color="w", lw=0.4)


info = sf.info(str(WAV)); sr = info.samplerate

# ---- blind full-context mic clips ----
fig, axes = plt.subplots(len(TR), 1, figsize=(15, 3.1 * len(TR)))
for ax, (word, kind, e_on, end_sp, pf, pre) in zip(axes, TR):
    t0, t1 = e_on - pre, end_sp + POST
    a = read_abs(sr, t0, t1)
    norm = (a / (np.abs(a).max() + 1e-9) * 0.9).astype("float32")
    sf.write(str(CTX / f"ctx_{word.strip()}.wav"), norm, sr)
    ax.set_xticks(np.arange(np.ceil(t0), t1, 0.5))
    ax.set_xticks(np.arange(round(t0, 1), t1, 0.1), minor=True)
    spec(ax, a, sr, t0, (t0, t1),
         f"{word.strip()} — {kind} ({'reply present' if kind=='overt' else 'NO spoken reply'})"
         f"   WAV {t0:.3f}-{t1:.3f}s")
axes[-1].set_xlabel("time (s, original WAV timeline)")
fig.suptitle("Blind full-context clips: prompt -> ISI -> reply (no onset/event marks)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.99])
fig.savefig(OUT / "context_clips.png", dpi=135); plt.close(fig)
print(f"[ctx figure] {OUT/'context_clips.png'}")

# ---- original prompt recordings (own 0-axis) + playable copies ----
PO = OUT / "prompts"; PO.mkdir(exist_ok=True)
fig, axes = plt.subplots(len(TR), 1, figsize=(9, 2.3 * len(TR)))
for ax, (word, kind, e_on, end_sp, pf, pre) in zip(axes, TR):
    p, psr = sf.read(str(PROMPTS / pf), dtype="float32")
    if p.ndim > 1:
        p = p.mean(1)
    sf.write(str(PO / f"prompt_{word.strip()}.wav"),
             (p / (np.abs(p).max() + 1e-9) * 0.9).astype("float32"), psr)
    spec(ax, p, psr, 0.0, (0, len(p) / psr),
         f"original prompt '{pf}'  dur={len(p)/psr:.3f}s  sr={psr}")
    ax.set_xlabel("")
axes[-1].set_xlabel("time (s, prompt file, starts at 0)")
fig.suptitle("Original prompt recordings (clean, not pitch-shifted) — match envelope/duration to mic", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.99])
fig.savefig(OUT / "prompt_refs.png", dpi=135); plt.close(fig)
print(f"[prompt figure] {OUT/'prompt_refs.png'}")

print("\n[context clip windows, WAV s]")
for word, kind, e_on, end_sp, pf, pre in TR:
    print(f"   {word.strip():8} {kind:7} window [{e_on-pre:.3f}, {end_sp+POST:.3f}]  "
          f"dur {(end_sp+POST)-(e_on-pre):.2f}s  prompt {pf}")
