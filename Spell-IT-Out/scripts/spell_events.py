"""Spell-IT-Out sub-01 overt: events-only feasibility (no EEG needed).
RT distribution, cue-timer fixed-tau counts, preceding silence, candidate negatives, usable counts.
"""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path("/Volumes/Ak_T7/Temple/data/spellitout/sub-01")
RUNS = [D / f"sub-01_ses-01_task-overt_run-0{r}_events.tsv" for r in (1, 2, 3)]


def trial_table(f: Path) -> pd.DataFrame:
    d = pd.read_csv(f, sep="\t", keep_default_na=False)
    d["onset"] = pd.to_numeric(d["onset"])
    rows = []
    for ti, g in d.groupby("trial_index"):
        if ti == "n/a":
            continue
        cue = g[g.trial_type == "repetition_cue"].onset
        rw = g[g.trial_type == "repetition_word"].onset
        fix = g[g.trial_type == "fixation"].onset
        lcue = g[g.trial_type == "listening_cue"].onset
        # last listening_word offset ~ end of audio stimulus before prep pause
        lw = g[g.trial_type == "listening_word"].onset
        if len(cue) == 0 or len(rw) == 0:
            continue
        cue = float(cue.iloc[0]); onset = float(rw.min())
        rows.append(dict(run=f.name[-13:-11], trial=int(ti), cue=cue, onset=onset,
                         rt=onset - cue,
                         fix=float(fix.iloc[0]) if len(fix) else np.nan,
                         prep=cue - float(lw.max()) if len(lw) else np.nan))
    return pd.DataFrame(rows)


T = pd.concat([trial_table(f) for f in RUNS], ignore_index=True)
print(f"usable repetition trials (cue + >=1 repetition_word): {len(T)} / 60 expected")
rt = T.rt.to_numpy() * 1000
print("\n=== cue -> speech RT (ms) ===")
for q in (0, 5, 25, 50, 75, 95, 100):
    print(f"  p{q:<3} = {np.percentile(rt, q):7.1f}")
print(f"  mean={rt.mean():.1f}  sd={rt.std():.1f}  min={rt.min():.1f}  max={rt.max():.1f}")
print(f"  RT<500ms (cue inside -500..0 window): {(rt<500).sum()}/{len(rt)}")
print(f"  RT>=1000ms (window >=500ms clear of cue): {(rt>=1000).sum()}/{len(rt)}")

print("\n=== preceding-silence proxies ===")
print(f"  prep pause (repetition_cue - last listening_word), s: "
      f"median={np.nanmedian(T.prep):.2f}  min={np.nanmin(T.prep):.2f}  max={np.nanmax(T.prep):.2f}")
print(f"  pre-onset silent gap = RT itself (participant silent cue->onset): "
      f"median={np.median(T.rt):.2f}s; trials with RT>=0.5s: {(T.rt>=0.5).sum()}")

print("\n=== CUE-TIMER fixed-tau counting (decision at cue+tau) ===")
print("  tau(s) | excluded(already spoke) | usable | imminent(<=+500ms) | later(>+500ms) | imminent_frac")
rt_s = T.rt.to_numpy()
for tau in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0):
    started = rt_s <= tau
    usable = ~started
    imminent = usable & (rt_s <= tau + 0.5)
    later = usable & (rt_s > tau + 0.5)
    n = usable.sum()
    frac = imminent.sum() / n if n else float("nan")
    print(f"   {tau:4.1f}  | {started.sum():10d} | {n:6d} | {imminent.sum():9d} | {later.sum():6d} | {frac:6.2f}")
print("  (imminent_frac = base rate a cue-only timer firing at cue+tau would be 'right in 500ms')")
