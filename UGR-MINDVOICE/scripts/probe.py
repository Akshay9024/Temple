"""Pre-audit probes: EEG units/amplitude, exact clock frame counts, stimulus-in-mic presence."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import soundfile as sf
import mne

DATA = Path("/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01")
EDF = DATA / "sub-01_ses-01_task-VCV_run-01_eeg.edf"
WAV = DATA / "sub-01_ses-01_task-VCV_run-01_audio.wav"
EVENTS = DATA / "sub-01_ses-01_task-VCV_run-01_events.tsv"
PICKS = ["Fz", "Cz", "C3", "C4"]

raw = mne.io.read_raw_edf(EDF, preload=False, verbose="ERROR")
sf_eeg = raw.info["sfreq"]
print("=== EEG clock ===")
print("sfreq", sf_eeg, "n_times", raw.n_times, "dur_s", raw.n_times / sf_eeg)
print("ch units (meas):", {ch: raw._orig_units.get(ch) for ch in raw.ch_names[:4]} if hasattr(raw, "_orig_units") else "n/a")

info = sf.info(str(WAV))
print("\n=== AUDIO clock ===")
print("samplerate", info.samplerate, "frames", info.frames, "dur_s", info.frames / info.samplerate, "subtype", info.subtype)
print("nominal mismatch vs EEG dur (s):", raw.n_times / sf_eeg - info.frames / info.samplerate)

name_map = {c.lower(): c for c in raw.ch_names}
picks = [name_map[p.lower()] for p in PICKS]
# quiet-ish window pre-bufanda (fixation region ~2573-2575)
d = raw.get_data(picks=picks, start=int(2570 * sf_eeg), stop=int(2575 * sf_eeg)) * 1e6
print("\n=== RAW EEG amplitude (uV), 2570-2575 s, UNFILTERED ===")
for ch, row in zip(picks, d):
    print(f"  {ch:3} median={np.median(row):9.1f}  p1={np.percentile(row,1):9.1f}  "
          f"p99={np.percentile(row,99):9.1f}  maxabs={np.abs(row).max():9.1f}  ptp={np.ptp(row):9.1f}")

ev = pd.read_csv(EVENTS, sep="\t", encoding="utf-8-sig", keep_default_na=False)
# Audio-modality StartStimulus, non-silence, any block (stimulus playback event)
pat = re.compile(r".*StartStimulus:Audio_(?!silence$)(.+)$")
aud = [(r.onset, int(r["sample"]), pat.match(str(r.trial_type)).group(1))
       for _, r in ev.iterrows() if pat.match(str(r.trial_type))]
print(f"\n=== Audio StartStimulus (non-silence) events: {len(aud)} total ===")
print("first 3, mid 3, last 3 onsets (s):",
      [round(a[0], 2) for a in aud[:3]], [round(a[0], 2) for a in aud[len(aud)//2:len(aud)//2+3]],
      [round(a[0], 2) for a in aud[-3:]])

def env(x, sr, w=0.01):
    k = max(1, int(w * sr))
    return np.sqrt(np.convolve(x ** 2, np.ones(k) / k, mode="same"))

sr = info.samplerate
print("\n=== Stimulus-in-mic probe: WAV energy around 3 Audio StartStimulus events ===")
print("(searching audio-time = event EEG-time +/- 0.6 s; report first strong rise)")
for onset, samp, word in [aud[1], aud[len(aud)//2], aud[-2]]:
    lo = int((onset - 0.6) * sr)
    a, _ = sf.read(str(WAV), start=lo, stop=int((onset + 0.8) * sr), dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    e = env(a, sr)
    floor = np.percentile(e[:int(0.4 * sr)], 50)
    mad = np.median(np.abs(e[:int(0.4 * sr)] - floor)) + 1e-9
    thr = floor + 8 * mad
    hold = int(0.03 * sr)
    hit = None
    above = e > thr
    for i in range(len(above) - hold):
        if above[i:i + hold].all():
            hit = (lo + i) / sr
            break
    rel = None if hit is None else (hit - onset) * 1000
    print(f"  word={word:>5}  event={onset:9.3f}s  first_rise={'NA' if hit is None else f'{hit:9.3f}s'}  "
          f"rise-event={'NA' if rel is None else f'{rel:7.1f} ms'}  peak_env={e.max():.5f} floor={floor:.5f}")
