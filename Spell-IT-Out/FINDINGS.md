# Spell-IT-Out — measured findings (sub-01 exploratory; sub-02…25 confirmatory)

All numbers are measured on ds008968 v1.1.0. No deep learning. No target run-3 tuning.
Seeds fixed. "cue-occurrence confound" = the structural fact that positive windows end
**after** the repetition cue while both negatives end **before** it.

## 0. Dataset & task (verified, 25/25 participants)
- 2048 Hz, 61 EEG + 1 EOG, **reference CPz, ground AFz** (documented), units V.
- Fz/FCz/Cz/C3/C4/EOG present in all. 20 trials/run × 3 overt runs = 60 trials/participant
  (sub-08/14/20 have 59 — one missing annotation each).
- Speech onset = first `repetition_word` (token_index 1) after each `repetition_cue`,
  hand-annotated. **No participant audio is distributed** → onset labels cannot be
  independently re-verified.

## 1. Feasibility (sub-01)
Clean PSD (1/f + alpha, low broadband EMG), one isolated 50 Hz line. Post-onset speech
artifact visible → causal filtering mandatory. Cue→speech RT very narrow
(median 491 ms, max 714 ms) → **a cue-only timer predicts the −500→0 ms window almost
perfectly** ("87.2 %-style" cue-timing effect). See `spell_psd.png`, `spell_onset_trials.png`.

## 2. Assignment −500→0 ms binary classification (primary task)
Positive [onset−500 ms, onset); negatives fixation [+1.0,+1.5 s], anticipation
[cue−1.5,−1.0 s]; windows verified non-overlapping. Causal features (slow bins+slope,
mu/beta log-power), L2 logistic regression, train runs 1+2 / test run 3, nested C.

**Within-participant (25), AUROC:** EEG-4ch **0.713**, 2ch 0.639, EOG-only 0.733,
EEG+EOG 0.790. vs fixation 0.733, vs anticipation 0.694.
**Cue-occurrence baseline AUROC = 1.000** in every participant (temporal confound).
Full metrics (EEG-4ch within): acc 0.681, bacc 0.663, sens 0.609, spec 0.718, F1 0.566.

## 3. Fixed-cue control (removes the cue-timing shortcut)
Window [cue−250, cue+250), decision at cue+250 ms; label soon(RT<0.5)/later. Within
sub-01 the EEG signal fell to ~chance; across participants (Phase 4) the fixed-cue task
is ~chance for every montage (see §5). Confirms the Phase-2 separability was largely the
temporal/cue confound.

## 4. Verification of the exploratory sub-01 result (Phase-1 "0.976")
Held-out run-3 soon/later from pre-cue EEG gave AUROC 0.976 on a single 20-trial run, but
inner-CV was 0.59 and LORO ranged 0.65–0.98 → **small-sample optimism**. Leakage-free
(causal-invariant, feature-label aligned, permutation p=0.001), not EOG (0.55) or sentence
identity (0.48); partly a **preparation-duration timing confound** (0.73). Continuous RT
regression failed (MAE ≥ median baseline, Spearman n.s.). `verify_run3_predictions.csv`.

## 5. Multi-participant validation (Phase 4, 25 participants)
- **Within-participant** EEG-4ch 0.713; **cross-participant LOSO 0.503 (chance)** on every
  metric (bacc 0.501, F1 0.374). **within−cross paired = +0.212 [+0.163,+0.268]**.
- EOG: within 0.733, LOSO 0.565. Paired (within): 4ch−2ch +0.074 [0.052,0.098];
  EEG−EOG −0.020 [−0.059,+0.018] (tied); EEG+EOG−EOG +0.058 [0.038,0.079].
- **Fixed-cue** within-participant ≈ chance for all montages (EEG 0.488, EOG 0.485,
  corrected-prep 0.435); fixed-cue LOSO 0.513.
- **Feature heterogeneity is extreme** across participants (slow-amplitude 4×, median-RT 2×);
  **sub-16/sub-25 are feature-variance outliers** but have **no data-quality failure**
  (headers 0.1 µV/µV, filtered RMS normal) → retained (sensitivity: D-mean 0.747 vs 0.755
  excl). `partA_feature_diag.csv`, `verify_log.csv`.

## 6. Calibration efficiency (Phase 4B) — primary new result
Target = Phase-2 task. Strategies on unseen participant: A zero-cal population,
B unlabelled per-participant normalization, C population+adapt (L2 toward population),
D personalized-from-scratch. 4ch, chronological budgets {0,5,10,20,40 trials}.

**4ch learning curve (mean AUROC):** A 0.478 (flat, chance) · B ~0.55 · C 0.58→0.64 ·
**D 0.60→0.75**. Paired (b=20): B−A +0.067, C−A +0.129, D−A +0.200, **C−D −0.071**
(population pretraining *hurts* vs scratch). **D−A at b=40: 24/24 improve, +0.269.**
Montage under D (b40): 4ch 0.747, 2ch 0.677, EOG 0.748; 4ch−2ch +0.069, 4ch−EOG ≈0.
Calibration duration: 20 trials ≈ 11 min, 40 ≈ 23 min. `calib_curves.png`,
`calib_individual.png`, `calib_results.csv`.

**Answer:** limited per-participant calibration overcomes the cross-participant failure, and
**personalized-from-scratch (≈20–40 trials, one session) is best**; population pretraining
gives no benefit. EEG and EOG benefit equally; 4ch > 2ch. (On the cue-confounded task.)

## 7. Phase 4C audit (reconciliations + a genuine fix)
- within(pool)=0.714, cross LOSO(all runs)=0.503, Strategy-A(run3 only)=0.478 → paired
  +0.212 reconciled. LOSO vs Strategy-A differ by test set (all runs vs run 3).
- **Genuine bug fixed:** Strategy-C adaptation used an *unweighted* loss (population LR is
  class-balanced) → sensitivity collapsed (0.19→0.08), flat bacc. **Class-weighted**
  adaptation restores bacc 0.566→0.605, sens→0.62; AUROC unchanged; D still > C.
- Random-20 (both runs) 0.719 > chronological-20 (run-1 only) 0.678 → part of the 20→40
  gain is cross-run diversity.
- **Cue-timer (480 events) reconciled exactly:** personalized (cue+max(0,medRT−250 ms))
  451 success / 10 early / 19 late; fixed (cue+250 ms) 359 / 121 / 0. Personalized
  anticipates 94 % of events ~212 ms early.

## 8. Phase 5 — continuous pseudo-online replay (held-out run 3, 24 participants)
Causal streaming of run 3: trailing 500 ms window every 25 ms; per-window causal filtering
**verified bit-identical to training** (max|Δ|=0.0 — the earlier 3-s pre-context vs
continuous-filter discrepancy, median 1.76, is resolved by matching training exactly).
EMA-smoothed probability + threshold + 1.5 s refractory. Event detection = first alert in
[onset−500 ms, onset). FA counted over eligible non-speech time (fixation/listening/prep/other),
excluding ongoing speech and positive windows.

**Event sensitivity vs false-alarms/min (held-out mean):**
| model | sens@0.5 FA/min | @1 | @2 | sens@thr0.5 (FA/min) |
|---|---|---|---|---|
| 4ch scratch b40 | 0.04 | 0.05 | 0.07 | 0.37 (26 FA/min) |
| 4ch scratch b20 | 0.04 | 0.05 | 0.06 | 0.34 (27) |
| 2ch scratch | 0.02 | 0.02 | 0.04 | 0.34 (29) |
| EOG-only | 0.03 | 0.04 | 0.07 | 0.42 (26) |
| zero-cal population | 0.00 | 0.01 | 0.02 | 0.30 (32) |

Warning times (4ch, nearest FA≤2/min): median **76 ms**, only 16% ≥100 ms early, 5% ≥200 ms.
FA by period (4ch, thr0.5, pooled): fixation 277, **listening 946** (auditory activity),
prep 33, other 1287; negative exposure 97 min; duplicates 0.
**Latency: 1.93 ms/update median (p95 2.5, p99 4.5), 41-float model, 12.9× real-time** — compute is not the limit.
See `phase5_sens_fa.png`, `phase5_curve.csv`, `phase5_latency.json`.

**Answer — does the calibrated classifier give useful early warning under continuous operation?
No.** The isolated-window AUROC (0.71–0.75) does **not** translate: at deployable false-alarm
rates (≤2/min) sensitivity is **~4–7 %**, and the few detections lead onset by a median of only
76 ms. Window-classification accuracy ≠ deployable event detection.

## Interpretation discipline (held throughout)
Cue-occurrence AUROC 1.0 shows the task is temporally confounded; it does NOT prove the
classifier learned only cue timing. A CI spanning 0 means not-distinguishable, not
equivalent. Above-chance (even 0.75 with calibration) does NOT establish neural intent.
Poor LOSO does NOT doom all approaches — calibration recovered it.

## Bottom line (phases 1–4C)
Within a participant the −500→0 ms window is separable above chance, but this is
cue-timing-confounded and **does not generalize across people (LOSO ≈ chance)**.
**Personalized calibration (~20–40 trials) recovers within-participant performance**, best
via training-from-scratch. Under the cue-timing control, no montage carries reliable
information. None of this is evidence of neural speech intent.
