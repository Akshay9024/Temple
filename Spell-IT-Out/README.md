# Spell-IT-Out (ds008968 v1.1.0) — intent-to-speak investigation

**Primary dataset** for the project (switched from UGR-MINDVOICE on 2026-12-18).
OpenNeuro **ds008968 v1.1.0**, 25 participants, overt sentence-repetition task,
61 EEG + 1 EOG @ 2048 Hz, reference CPz, ground AFz.

## Status
Phases 1–6B complete and reported in `FINDINGS.md` (incl. Phase 6A.1 §10.1 and Phase 6A.2 §10.2).
Phase 5/5B = continuous replay + scoring audit; Phase 6A = cue-matched validation; Phase 6B = horizon-specific
(advance-warning) training, supplementary to the assignment's −500→0 ms task. All run-3 analyses are
**exploratory** (not a pre-registered confirmatory test). **Integrity note (§10.2):** a stale sub-16/25
feature cache (earlier partial download + resumable-skip) was found and corrected (stale copies kept as
`features/*_p2.csv.stale` / `*_p5.csv.stale`); all 25 p2+p5 caches now verify against current raw (unique keys,
exact f0–f39 columns, finite features, and cached-vs-regenerated label/cue_occurred/sentence/rt/prep_orig/
prep_corr/lastlw_dur values; feature max|Δ|≈1e-14; `results/verify_log.csv`; a failed check sets `status` to
FAIL and `phase4_extract.py verify` then exits nonzero), and affected analyses (Ph
4B/4C/5B/6A/6B) were regenerated. The extractor's import-time scratchpad-URL dependency is removed and it now
re-extracts when any extraction input (raw, headers, events) is newer than the cache.
**Phase 6B.1 audit (§10.3):** the Phase-6A/6B macro values were driven by four single-pair participants; the
pooled 6A concordance is 0.564 (participant-cluster 95% interval [0.472,0.656], includes 0.5) and the paired-pooled
6B ΔB−A is −0.027 ([−0.107,+0.043], includes 0). Cohort DQ shows sub-13 (not sub-16) has the most transients and
no clipping is established. Strategy-C leak fixed in place; the remaining C−D gap (−0.017 at 20 trials, −0.028 at
40) is small and confounded by the λ grid floor, so it is not attributed to pretraining. One corrected
target-run-3 leak (Strategy-C λ, §10.1(4)).

## Folder map
```
Spell-IT-Out/
  README.md         this file
  FINDINGS.md       measured results, all phases
  scripts/          analysis scripts (run from this dir with conda env `temple`; the multi-module scripts
                    — phase6a/6b, phase5b_audit, phase6a2_integrity — need the scripts dir on sys.path, so do
                    NOT use `python -I` for those, it drops the script dir and breaks the sibling imports)
    spell_events.py / spell_eeg.py / spell_feasibility.py / spell_verify.py
    spell_phase2.py / spell_phase2_audit.py / spell_phase3.py / spell_phase1_rt.py
    phase4_extract.py (+ fast/fast2/extract_list) / phase4_analyze.py
    phase4b_partA.py / phase4b_calib.py / phase4b_extra.py
    phase4c_audit.py / phase4c_sub1625.py / phase4c_nested.py (6A.1 nested-λ Strategy C)
    phase5_replay.py / phase5_report.py / phase5b_core.py / phase5b_part1.py / phase5b_report.py
    phase5b_run.py [2ch] / phase5b_audit.py (5B scoring audit: part1/rescore/report/oof modes; `2ch` = Cz/C3 replay extension)
    phase6a.py (cue-matched Exp A/B/B2/B3) / phase6a1_dq.py (data-quality audit)
    phase6a2_integrity.py (cache-integrity: cache/cache_all/fix/dq2) / phase6b.py (horizon-specific A vs B)
  results/          figures + small CSVs/logs produced by the scripts
    spell_psd.png, spell_onset_trials.png            (feasibility)
    verify_run3_predictions.csv                      (Phase-1 verify)
    calib_curves.png, calib_individual.png, calib_results.csv  (Phase 4B)
    analysis_results.txt, verify_log.csv, partA_feature_diag.csv (Phase 4 / audit)
    phase5b_* (5B audit: results, part1, oof_curves, audit_rescore/warns; phase5b_2ch_* = Cz/C3 replay extension)
    phase6a_expA_pairs / phase6a_expB_null / phase6a_expB2_eqop / phase4c_nested / phase6a1_dq_channels (Phase 6A/6A.1)
    phase6a2_saturation / phase6b_pairs / phase6b_provenance (Phase 6A.2 / 6B)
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
