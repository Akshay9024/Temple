"""Reproduce the audit's timing tables and verify the reported median/max/outlier.
Uses the IDENTICAL detection helpers and anchor split from audit.py. Reads nothing
from memory; recomputes from events + WAV. Changes nothing, marks nothing, trains nothing.
"""
import re
import sys
sys.path.insert(0, "/private/tmp/claude-501/s/346710092405/scratchpad")
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import theilslopes
import audit  # identical hp_env / onset_in / read_abs / constants

ALPHA_PUB, BETA_PUB = 0.1745, 0.9999952   # the published (rounded) correction

info = sf.info(str(audit.WAV)); sr = info.samplerate
ev = pd.read_csv(audit.EVENTS, sep="\t", encoding="utf-8-sig", keep_default_na=False)

# ---- identical anchor selection to audit.py ----
pat = re.compile(r".*StartStimulus:Audio_(?!silence$)(.+)$")
aud_ev = [(r.onset, pat.match(str(r.trial_type)).group(1)) for _, r in ev.iterrows()
          if pat.match(str(r.trial_type))]
aud_ev.sort()
idx = list(range(5)) + list(range(len(aud_ev)//2, len(aud_ev)//2+5)) + list(range(len(aud_ev)-5, len(aud_ev)))
anchors = [aud_ev[i] for i in idx]

# ---- identical detection to audit.py ----
rows = []
for e_on, word in anchors:
    a = audit.read_abs(sr, e_on - 0.9, e_on + 0.3)
    env = audit.hp_env(a, sr)
    a_on = audit.onset_in(env, sr, e_on - 0.40, e_on + 0.12, e_on - 0.9, e_on - 0.45, e_on - 0.9,
                          k_mad=8, frac=0.18, hold=0.04)   # EXACT audit params
    rows.append([word.strip(), e_on, a_on])

print("================ TABLE 1 — ORIGINAL anchor timing (energy detector) ================")
print(f"{'#':>2} {'word':>9} {'E_event(EEG s)':>15} {'A_detect(aud s)':>16} {'Δ=A-E(ms)':>11}")
for i, (w, E, A) in enumerate(rows):
    d = "   NA " if A is None else f"{(A-E)*1000:8.1f}"
    aa = "   NA    " if A is None else f"{A:16.3f}"
    print(f"{i:>2} {w:>9} {E:15.3f} {aa} {d:>11}")
na = [w for w, E, A in rows if A is None]
print(f"detected: {len(rows)-len(na)}/{len(rows)}   NA (no onset): {na}")

# ---- identical fit + split to audit.py ----
good = [(A, E, w) for (w, E, A) in rows if A is not None]
A = np.array([g[0] for g in good]); E = np.array([g[1] for g in good]); W = [g[2] for g in good]
order = np.argsort(A); A, E, W = A[order], E[order], [W[i] for i in order]
ho = np.zeros(len(A), bool); ho[::3] = True
beta, alpha, blo, bhi = theilslopes(E[~ho], A[~ho])   # fit on TRAIN only
print("\n================ CORRECTION (Theil-Sen on TRAIN anchors) ================")
print(f"full precision : E = {alpha:.10f} + {beta:.12f} * A")
print(f"published round: E = {ALPHA_PUB} + {BETA_PUB} * A     (drift {(BETA_PUB-1)*1e6:+.1f} ppm)")

def resids(al, be):
    return E - (al + be * A)

for label, al, be in [("full-precision Theil-Sen", alpha, beta), ("published rounded", ALPHA_PUB, BETA_PUB)]:
    r = resids(al, be) * 1000
    print(f"\n======= TABLE 2 — DERIVED residuals using {label} =======")
    print(f"{'word':>9} {'split':>8} {'A(aud s)':>12} {'pred_E':>12} {'resid(ms)':>10}")
    for i in range(len(A)):
        print(f"{W[i]:>9} {'HELD-OUT' if ho[i] else 'train':>8} {A[i]:12.3f} "
              f"{al+be*A[i]:12.3f} {r[i]:+10.1f}")
    rt, rh = np.abs(r[~ho]), np.abs(r[ho])
    k = int(np.argmax(rh))
    print(f"  TRAIN   (n={(~ho).sum()}): median|r|={np.median(rt):.1f} ms  max|r|={rt.max():.1f} ms")
    print(f"  HELD-OUT(n={ho.sum()}): median|r|={np.median(rh):.1f} ms  max|r|={rh.max():.1f} ms  "
          f"-> outlier = {np.array(W)[ho][k]} ({r[ho][k]:+.1f} ms)")
