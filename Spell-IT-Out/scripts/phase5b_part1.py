"""Phase 5B Part 1 — run-3 timing reconciliation for all 24 participants (no streaming)."""
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import phase5_replay as P

subs = [f"sub-{i:02d}" for i in range(2, 26)]
WARM = 5.0
rows = []
for s in subs:
    raw = mne.io.read_raw_brainvision(P.RAWD/f"raw/{s}/{s}_ses-01_task-overt_run-03_eeg.vhdr", preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; dur = raw.n_times/sf
    ev = P.events(s, 3); tgt, fix, lis, prep, speech = P.timeline(ev)
    t0, t1 = WARM + 0.5, dur                       # scored span starts after warm-up+window
    posw = [(on-0.5, on) for on in tgt]
    speech_d = P._union_dur(speech, t0, t1); pos_d = P._union_dur(posw, t0, t1)
    fix_d = P._union_dur(fix, t0, t1); lis_d = P._union_dur(lis, t0, t1); prep_d = P._union_dur(prep, t0, t1)
    elig = (t1-t0) - P._union_dur(posw+speech, t0, t1)
    other_d = elig - P._union_dur(fix+lis+[(a, b) for a, b in prep], t0, t1)  # approx; periods may overlap posw
    rows.append(dict(sub=s, dur_s=round(dur, 1), onsets=len(tgt), warmup_s=WARM,
                     speech_min=round(speech_d/60, 2), pos_min=round(pos_d/60, 3),
                     fix_min=round(fix_d/60, 2), lis_min=round(lis_d/60, 2), prep_min=round(prep_d/60, 2),
                     elig_neg_min=round(elig/60, 2)))
T = pd.DataFrame(rows)
print(T.to_string(index=False))
print(f"\nTOTALS: onsets={T.onsets.sum()} (expect 480)  total_rec={T.dur_s.sum()/60:.1f} min  "
      f"speech={T.speech_min.sum():.1f} min  positive={T.pos_min.sum():.2f} min  "
      f"ELIGIBLE NEGATIVE={T.elig_neg_min.sum():.1f} min")
print(f"  breakdown: fixation={T.fix_min.sum():.1f}  listening={T.lis_min.sum():.1f}  preparation={T.prep_min.sum():.1f} min")
print(f"  reconciliation: total_rec - speech - positive - warmup(24*5s={24*5/60:.1f}m) ≈ eligible negative")
T.to_csv(P.RAWD/"phase5/phase5b_part1.csv", index=False)
