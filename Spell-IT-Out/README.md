# Spell-IT-Out (ds008968 v1.1.0) — intent-to-speak investigation

**Primary dataset** for the project (switched from UGR-MINDVOICE on 2026-12-18).
OpenNeuro **ds008968 v1.1.0**, 25 participants, overt sentence-repetition task,
61 EEG + 1 EOG @ 2048 Hz, reference CPz, ground AFz.

## Status
Phases 1–4C complete and reported in `FINDINGS.md`. Phase 5 (continuous pseudo-online
replay) in progress at time of writing; its results append to `FINDINGS.md` when done.

## Folder map
```
Spell-IT-Out/
  README.md         this file
  FINDINGS.md       measured results, all phases
  scripts/          analysis scripts (run with conda env `temple`, python -I)
    spell_events.py / spell_eeg.py / spell_feasibility.py / spell_verify.py
    spell_phase2.py / spell_phase2_audit.py / spell_phase3.py / spell_phase1_rt.py
    phase4_extract.py (+ fast/fast2/extract_list) / phase4_analyze.py
    phase4b_partA.py / phase4b_calib.py / phase4b_extra.py
    phase4c_audit.py / phase4c_sub1625.py / phase5_replay.py / phase5_report.py
  results/          figures + small CSVs/logs produced by the scripts
    spell_psd.png, spell_onset_trials.png            (feasibility)
    verify_run3_predictions.csv                      (Phase-1 verify)
    calib_curves.png, calib_individual.png, calib_results.csv  (Phase 4B)
    analysis_results.txt, verify_log.csv, partA_feature_diag.csv (Phase 4 / audit)
```

## Raw data (not in repo)
`/Volumes/Ak_T7/Temple/data/spellitout/` — 25 participants' overt BrainVision EEG
(~25 GB), per-participant cached feature CSVs (`phase4/features/*_p2.csv`, `*_p5.csv`),
and all generated outputs. Scripts reference these absolute paths.

## Reproduce
Conda env `/Volumes/Ak_T7/opt/miniconda3/envs/temple`. Feature caches let the analysis
scripts run without re-reading raw EEG; only extraction and Phase-5 replay need the raw.
Seeds fixed (`np.random.default_rng(0)`); hyperparameters selected on training/source only.
