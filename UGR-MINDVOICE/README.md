# UGR-MINDVOICE — synchronization & onset-labeling audit (archived)

**Status: PAUSED (2026-12-18).** Project switched primary dataset to Spell-IT-Out
(OpenNeuro ds008968 v1.1.0). This folder preserves all UGR-MINDVOICE work; nothing here
is to be deleted or modified.

## What this was
Feasibility + synchronization audit of UGR-MINDVOICE (OSF `6sh5d`, "BCI Dataset for
Spanish Speech Synthesis", 15 subjects, `task-VCV`) as a candidate dataset for
intent-to-speak detection. Work was limited to **sub-01 ses-01** (one recording).

## Folder map
```
UGR-MINDVOICE/
  README.md            this file
  FINDINGS.md          audit results, numbers, limitations
  scripts/             analysis scripts (run with the conda env `temple`)
    sanity_check.py        first readability + 4-channel onset plot
    probe.py               units/amplitude/stimulus-in-mic probes
    audit.py               sync audit: anchors, offset/drift fit, PSD-free checks, Figs A/B/C
    prep_blind_clips.py     blind held-out anchor clips for manual marking
    build_context.py        full-context (prompt->reply) blind clips + prompt refs
    template_match.py       envelope template match of prompts vs mic
    reproduce_timing.py     regenerates the timing tables + verifies reported stats
  results/             figures + audio clips produced by the scripts
```

## Raw data (not in repo)
Large raw files live outside the repo at:
`/Volumes/Ak_T7/Temple/data/ugr/sub-01_ses-01/`  (EDF ~809 MB, WAV ~202 MB, sidecars)
and prompt recordings fetched to the scratchpad. Scripts reference these absolute paths.

## Reproduce
Conda env: `/Volumes/Ak_T7/opt/miniconda3/envs/temple`. Run scripts with `python -I`.
`reproduce_timing.py` imports `audit.py` and regenerates Tables 1–2; it needs the raw WAV.
