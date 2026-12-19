# Spell-IT-Out (ds008968 v1.1.0) — intent-to-speak investigation

**Primary dataset** for the project (switched from UGR-MINDVOICE on 2026-12-18).
OpenNeuro **ds008968 v1.1.0**, 25 participants, overt sentence-repetition task,
61 EEG + 1 EOG @ 2048 Hz, reference CPz, ground AFz.

## Status
Phases 1–6A complete and reported in `FINDINGS.md` (incl. the Phase 6A.1 corrections §10.1).
Phase 5/5B = continuous pseudo-online replay + scoring audit; Phase 6A = cue-matched speech-timing
validation. Phase 6B not started. All analyses exploratory on held-out run 3; see §10.1 for the
one corrected target-run-3 leak (Strategy-C λ) and the sub-16/25 data-quality audit.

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
    phase4c_audit.py / phase4c_sub1625.py / phase4c_nested.py (6A.1 nested-λ Strategy C)
    phase5_replay.py / phase5_report.py / phase5b_core.py / phase5b_part1.py / phase5b_report.py
    phase5b_run.py / phase5b_audit.py (5B scoring audit: part1/rescore/report/oof modes)
    phase6a.py (cue-matched Exp A/B/B2) / phase6a1_dq.py (data-quality audit)
  results/          figures + small CSVs/logs produced by the scripts
    spell_psd.png, spell_onset_trials.png            (feasibility)
    verify_run3_predictions.csv                      (Phase-1 verify)
    calib_curves.png, calib_individual.png, calib_results.csv  (Phase 4B)
    analysis_results.txt, verify_log.csv, partA_feature_diag.csv (Phase 4 / audit)
    phase5b_* (5B audit: results, part1, oof_curves, audit_rescore/warns)
    phase6a_expA_pairs / phase6a_expB_null / phase6a_expB2_eqop / phase4c_nested / phase6a1_dq_channels (Phase 6A/6A.1)
```

## Raw data (not in repo)
`/Volumes/Ak_T7/Temple/data/spellitout/` — 25 participants' overt BrainVision EEG
(~25 GB), per-participant cached feature CSVs (`phase4/features/*_p2.csv`, `*_p5.csv`),
and all generated outputs. Scripts reference these absolute paths.

## Reproduce
Conda env `/Volumes/Ak_T7/opt/miniconda3/envs/temple`. Feature caches let the analysis
scripts run without re-reading raw EEG; only extraction, Phase-5/6A replay and the data-quality
audit need the raw. Seeds fixed (`np.random.default_rng(0)`; Phase 6A seed 20240617). Hyperparameters
are selected on training/source only, **with one exception corrected in §10.1(4)**: the original
Phase-4B Strategy-C adaptation λ used run-3 of sub-02..09 (nested source-only correction in
`phase4c_nested.py`; conclusion unchanged).
