"""Locate each prompt's playback in the mic by pitch-invariant ENVELOPE cross-correlation.

Proposes a stimulus start time (mic WAV clock) per trial + a match-quality score and flags.
The timing correction E = 0.1745 + 0.9999952*A is used ONLY to report a residual; it is
never refit. JI gets 2 in-block neighbours (DA, BE) as control sounds.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
PROMPTS = Path("/private/tmp/claude-501/s/346710092405/scratchpad/prompts")
OUT = Path("/Volumes/Ak_T7/Temple/data/ugr/outputs/blind_anchor_clips")
ALPHA, BETA = 0.1745, 0.9999952
FS = 1000  # common envelope rate

MAIN = [("CLO", 22.822, "clo.wav"), ("JI", 121.834, "ji.wav"), ("BA", 2274.970, "ba.wav"),
        ("arpa", 5957.120, "arpa.wav"), ("gatulón", 6011.170, "gatulon.wav")]
NEIGH = [("DA", 116.638, "da.wav"), ("BE", 137.443, "be.wav")]


def envelope(x: np.ndarray, sr: int) -> np.ndarray:
    w = max(1, int(0.015 * sr))
    e = np.sqrt(np.convolve(x.astype(float) ** 2, np.ones(w) / w, mode="same"))
    n = int(len(e) / sr * FS)
    return np.interp(np.linspace(0, len(e) - 1, n), np.arange(len(e)), e)


def prompt_env(pf: str):
    p, psr = sf.read(str(PROMPTS / pf))
    if p.ndim > 1:
        p = p.mean(1)
    e = envelope(p, psr)
    m = e > 0.08 * e.max()
    i0, i1 = np.argmax(m), len(m) - np.argmax(m[::-1])
    return e[i0:i1]                                   # trim to sound span


def match(word, E, pf, pre=0.8, post=1.0):
    lo = E - pre
    a, _ = sf.read(str(WAV), start=int(lo * 16000), stop=int((E + post) * 16000), dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    menv = envelope(a, 16000)
    penv = prompt_env(pf)
    Lp = len(penv)
    pz = (penv - penv.mean()) / (penv.std() + 1e-12)
    rs = np.full(len(menv) - Lp, -1.0)
    for lag in range(len(rs)):
        seg = menv[lag:lag + Lp]
        rs[lag] = np.dot(pz, (seg - seg.mean()) / (seg.std() + 1e-12)) / Lp
    best = int(np.argmax(rs)); r = rs[best]
    onset = lo + best / FS
    # ambiguity: strongest competing peak >150 ms away
    mask = np.abs(np.arange(len(rs)) - best) > int(0.15 * FS)
    r2 = rs[mask].max() if mask.any() else -1.0
    pred = ALPHA + BETA * onset
    resid = (E - pred) * 1000
    flag = []
    if r < 0.55:
        flag.append("WEAK")
    if r2 / (r + 1e-9) > 0.85:
        flag.append("AMBIGUOUS")
    return dict(word=word, E=E, onset=onset, r=r, r2=r2, resid=resid,
                flag=",".join(flag) or "ok", menv=menv, penv=penv, lo=lo, best=best)


def report(rows, title):
    print(f"\n=== {title} ===")
    print(f"{'word':>8} {'proposed_A(s)':>14} {'quality_r':>10} {'2nd/r':>7} {'resid_ms':>9}  flag")
    for d in rows:
        print(f"{d['word']:>8} {d['onset']:>14.3f} {d['r']:>10.3f} {d['r2']/(d['r']+1e-9):>7.2f} "
              f"{d['resid']:>+9.1f}  {d['flag']}")


main = [match(*t) for t in MAIN]
neigh = [match(*t) for t in NEIGH]
report(main, "MAIN 5 (template match; correction UNCHANGED)")
rr = [d["resid"] for d in main]
print(f"   median|resid|={np.median(np.abs(rr)):.1f} ms  max|resid|={np.max(np.abs(rr)):.1f} ms"
      f"   gate: median<=20, max<=50")
report(neigh, "JI NEIGHBOURS (control sounds, same SilentSyllables block)")

# figure: mic env + matched prompt env overlay + proposed start
allr = main + neigh
fig, axes = plt.subplots(len(allr), 1, figsize=(13, 2.0 * len(allr)))
for ax, d in zip(axes, allr):
    t = d["lo"] + np.arange(len(d["menv"])) / FS
    ax.plot(t, d["menv"] / (d["menv"].max() + 1e-9), color="#1f3b63", lw=0.8, label="mic env")
    tp = d["onset"] + np.arange(len(d["penv"])) / FS
    ax.plot(tp, d["penv"] / (d["penv"].max() + 1e-9), color="#e07a00", lw=1.2, label="prompt env @proposed")
    ax.axvline(d["onset"], color="#c1121f", lw=1.3)
    ax.set_title(f"{d['word']}  proposed A={d['onset']:.3f}s  r={d['r']:.2f}  resid={d['resid']:+.0f}ms  [{d['flag']}]",
                 fontsize=9)
    ax.set_xlim(d["lo"], d["E"] + 1.0); ax.tick_params(labelsize=7); ax.grid(alpha=0.25)
axes[0].legend(fontsize=7, loc="upper right")
axes[-1].set_xlabel("time (s, original WAV timeline)")
fig.suptitle("Prompt→mic envelope match: red=proposed start, orange=prompt env (correction unchanged)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.99])
fig.savefig(OUT / "prompt_match.png", dpi=130)
print(f"\n[figure] {OUT/'prompt_match.png'}")
