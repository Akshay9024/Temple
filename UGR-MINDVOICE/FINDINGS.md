# UGR-MINDVOICE audit — findings (sub-01 ses-01, task-VCV)

All results are from **one recording** (sub-01 ses-01). No model was trained. No other
sessions were downloaded. Reference figures are in `results/`.

## Dataset structure (verified)
- BIDS, 15 subjects, OSF `6sh5d`. Task `VCV`. EEG = **64 ch @ 1000 Hz**, continuous,
  ~105 min/session, EDF. One continuous **16 kHz mono** `anonymized.wav` per session
  (pitch-shifted, temporally intact).
- Trials: `{Real|Silent}{Words|Syllables}{Experiment|Practice}` × `{Text|Pictures|Audio}`;
  periods Fixation→Stimulus→ISI→**Speech**→ITI. **`Real*` = overt, `Silent*` = covert**;
  `_silence` content = no-go negatives.
- Target channels **Fz, Cz, C3, C4 present** (full 10-10 + FCz, EOG1/2). `EEGReference`
  is **`n/a`** (undocumented); amplitudes are physiological on the AC component.
- `StartSpeech`/`EndSpeech` are a **fixed cued window (go-cue)**, NOT acoustic onset.
  Speech onset must be derived from the audio. No pre-computed onset markers exist.

## Synchronization (the core result)
Anchors = **auditory stimulus playback captured in the mic** (`StartStimulus:Audio`
events), behaviour-independent. Energy-detector onsets `A` (audio clock) vs event
markers `E` (EEG clock), robust Theil–Sen on 8 training anchors:

- **Correction:** `E = 0.1745271622 + 0.999995242275·A`  (reported rounded:
  `E = 0.1745 + 0.9999952·A`), **drift −4.8 ppm** (95% CI includes 0), **offset ≈ +0.16–0.18 s
  (EEG = audio + ~0.17 s)**.
- **Held-out residuals (n=5): median 18.4 ms, max 226.1 ms (JI).**
  Train (n=8): median 11.0 ms, max 125.2 ms (rodilla).
- Reproducible but **sensitive to detection params** (`k_mad=8, frac=0.18, hold=0.04`);
  defaults drop `rodilla` and shift the numbers. See `reproduce_timing.py`.

### The 480 ms duration mismatch — explained, not drift
EEG 6307.000 s vs audio 6306.520 s = **0.480 s** = ~+0.17 s start-origin offset
+ **~0.335 s trailing truncation** (audio stops before EEG) + negligible drift.
Do not assume equal origins or force duration-matching.

### Playback-latency caveat
The stimulus-derived offset carries a constant, unmeasured playback latency L (DAC+buffer
+speaker→mic, ~tens of ms). Speech labels mapped by this correction are biased **early by
≤ ~40–60 ms**, constant (no added jitter). Not resolvable without a hardware loopback.

## Prompt verification
Original prompt recordings exist in OSF **Materials** (PsychoPy stimuli, clean, 44.1 kHz).
Envelope template-matching confirms the words/playback are present ~170 ms before the
`StartStimulus` marker (consistent with the offset), but is **imprecise** (±60–580 ms) and
fails on some trials (arpa/BE ambiguous, gatulón weak) — it does **not** beat the
energy-onset anchors for timing and is a secondary identity check only.

## EEG amplitude / units
Data is **DC-coupled/unreferenced** (`channels.tsv low_cutoff=0.0`); per-channel DC offsets
are large (Fz −9706, C4 −8330 µV) but **AC swing is normal (~370–400 µV ptp)**. Units µV.
Causal IIR must be initialized (`sosfilt_zi·x[0]`) or it adds a DC-sized cold-start ramp.

## Onset-labeling status
No onset markers in the dataset. A ~10-line envelope detector is only sanity-grade
(~40–50% wrong on overt speech, catching later/louder syllables). Robust labeling needs
Silero VAD + manual QC. Short RTs (~187 ms audio-relative; ~350 ms after the +0.16 s clock
correction) mean the −500→0 ms window overlaps the go-cue — a cue-locking confound.

## Recommendation at pause
UGR-MINDVOICE is usable (channels present, audio synchronizable with a validated, stable
offset) but requires: per-session offset re-estimation, VAD+manual onset labeling, and
handling the trailing no-audio tail. Project chose **Spell-IT-Out** as primary instead
(hand-corrected word onsets, no audio-sync step). Work here is paused, not discarded.
