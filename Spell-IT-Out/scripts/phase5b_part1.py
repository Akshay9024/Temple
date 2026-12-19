"""Phase 5B Part 1 — run-3 timing reconciliation for all 24 participants (no streaming, headers + events only).
The scored span is exactly the streamed window-end timestamps of phase5b_core.stream: first = 5 s warm-up + the
initial 0.5 s window, last = the final E/sf (E = arange(int(5*sf)+W, N, hop)); values are kept unrounded (4 dp)."""
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import phase5_replay as P

subs = [f"sub-{i:02d}" for i in range(2, 26)]
WARM = 5.0
rows = []; rts = []; per_med = {}
for s in subs:
    raw = mne.io.read_raw_brainvision(P.RAWD/f"raw/{s}/{s}_ses-01_task-overt_run-03_eeg.vhdr", preload=False, verbose="ERROR")
    sf = raw.info["sfreq"]; N = raw.n_times; dur = N/sf
    W = int(0.5*sf); hop = int(0.025*sf); E = np.arange(int(WARM*sf)+W, N, hop)
    t0, t1 = E[0]/sf, E[-1]/sf                       # first / actual final scored timestamp
    ev = P.events(s, 3); tgt, fix, lis, prep, speech = P.timeline(ev)
    posw = [(on-0.5, on) for on in tgt]
    speech_d = P._union_dur(speech, t0, t1); pos_d = P._union_dur(posw, t0, t1)
    fix_d = P._union_dur(fix, t0, t1); lis_d = P._union_dur(lis, t0, t1); prep_d = P._union_dur(prep, t0, t1)
    elig = (t1-t0) - P._union_dur(posw+speech, t0, t1)
    rt = np.array([b-a for a, b in prep]); rts += list(rt); per_med[s] = float(np.median(rt))   # cue->onset = RT, this participant
    rows.append(dict(sub=s, dur_s=dur, onsets=len(tgt), warmup_s=WARM, t0_s=t0, t1_s=t1, span_min=(t1-t0)/60,
                     speech_min=speech_d/60, pos_min=pos_d/60, fix_min=fix_d/60, lis_min=lis_d/60, prep_min=prep_d/60,
                     elig_neg_min=elig/60))
T = pd.DataFrame(rows)
print(T.round(4).to_string(index=False))
pre = (T.t0_s.sum())/60; tail = (T.dur_s - T.t1_s).sum()/60; span = T.span_min.sum(); rec = T.dur_s.sum()/60
print(f"\nTOTALS (unrounded): onsets={T.onsets.sum()} (expect 480)  recording={rec:.3f} min")
print(f"  recording = pre-scoring {pre:.3f} (24 x [5 s warm-up + 0.5 s initial window]) + tail after final scored timestamp {tail:.3f} + scored span {span:.3f}"
      f"  -> {pre+tail+span:.3f}")
print(f"  scored span = positive {T.pos_min.sum():.3f} + production region {T.speech_min.sum():.3f} + P0 ELIGIBLE NEGATIVE {T.elig_neg_min.sum():.4f}"
      f"  -> {T.pos_min.sum()+T.speech_min.sum()+T.elig_neg_min.sum():.3f}")
print(f"  per-type interval unions (overlapping, NOT a partition): fixation={T.fix_min.sum():.3f}  listening={T.lis_min.sum():.3f}  preparation(cue->onset)={T.prep_min.sum():.3f} min")
rt = np.array(rts); inside = np.minimum(rt, 0.5).sum()/60; excl = np.maximum(rt-0.5, 0).sum()/60
print(f"  cohort run-3 RT (cue->onset), sub-02..25, n={len(rt)}: median {np.median(rt)*1000:.0f} ms, mean {rt.mean()*1000:.0f} ms, IQR [{np.percentile(rt,25)*1000:.0f},{np.percentile(rt,75)*1000:.0f}] ms; "
      f"per-participant medians [{min(per_med.values())*1000:.0f},{max(per_med.values())*1000:.0f}] ms; RT<0.5 s in {np.mean(rt<0.5)*100:.0f}% of trials")
print(f"  preparation {rt.sum()/60:.3f} min = inside the -500->0 ms positive window {inside:.3f} + EXCLUSIVELY eligible (sum of max(0,RT-0.5)) {excl:.3f}")
T.round(4).to_csv(P.RAWD/"phase5"/"phase5b_part1.csv", index=False)
