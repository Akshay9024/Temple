# Spell-IT-Out — measured findings (sub-01 exploratory; sub-02…25 confirmatory)

All numbers are measured on ds008968 v1.1.0. No deep learning. No target run-3 tuning **except the
original Phase 4B Strategy-C adaptation λ, selected on run-3 of sub-02..09 — a mild leak corrected in
§10.1(4); it does not change any conclusion.** All other phases select hyperparameters on train/source only.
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
  **sub-16/sub-25 are feature-variance outliers.** **[Phase 6A.1 correction — see §10.1(3)]** the
  earlier "no data-quality failure" was too strong: a per-channel/all-runs audit finds **genuine
  artifacts** — sub-16 has persistent high-frequency/EMG contamination (β-power z≈13–28 across
  FCz/Cz/C3/C4, thousands of >100 µV jumps, all 3 runs); sub-25 shows near-rail clipping in FCz/EOG,
  large EOG drift, and elevated run-3 line noise (run-to-run shift). Header scaling is normal (0.1 µV,
  so not a units bug). **Retained in the primary analysis; exclusion barely moves results** (Phase-4B
  D-mean 0.747→0.755; Phase-6A ExpA 4ch concordance 0.564→0.559). `phase6a1_dq_channels.csv`.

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
**[Phase 6A.1 correction — see §10.1(4)]** the original Strategy C used a single **global adaptation
λ selected on run-3 of sub-02..09** (mild target-run-3 leak). Re-run with **nested source-only λ**
(per target, that participant excluded from every inner fit): λ\*=0.1 for all 24, C_nested mean AUROC
0.638 vs D 0.747, **paired C_nested−D = −0.109 [−0.155,−0.066], C>D in 4/24** — D>C is unchanged and
in fact stronger at full budget. (Phase 4C's audit already used a fixed λ=0.1, matching the nested choice.)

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

## 9. Phase 5B — continuous-replay validation audit (proper frozen thresholds)
Fixes Phase 5's operating-point caveat: thresholds are selected on **out-of-fold calibration
streams** (run1→run2 and run2→run1, preprocessing fit within each fold) maximizing event
sensitivity subject to FA/min ≤ {0.5,1,2}, then **frozen** and applied to run 3. EMA/refractory
unchanged. Includes a disabled-detector reference.

- **Part 1 reconciled:** 480 onsets; recording 280.2 min = speech 177.3 + positive 4.0 +
  warm-up 2.0 + **eligible negative 96.8 min** (fixation 11.3 / listening 35.5 / preparation 5.2 /
  other ~44.8). (`phase5b_part1.csv`) **[audit correction — see §9B]** the 177.3 is the overt-speech
  *production region* (repetition **+ paced syllabification**), not vocalization; annotated spoken tokens
  are only **118.4 min** (58.9 min are inter-token pauses). Fixation 11.3 used a hardcoded 1.5 s guess;
  the annotation is ~2.0 s → **16.0 min**.
- **Part 3 — frozen thresholds on run 3 (held-out):**
  | model | target | achieved FA/min | recall (hits/480) | precision |
  |---|---|---|---|---|
  | 4ch scratch | 0.5 | 0.36 | 0.013 | 0.15 |
  | 4ch scratch | 1.0 | 0.73 | 0.027 | 0.16 |
  | 4ch scratch | 2.0 | 1.72 | 0.052 | 0.13 |
  | EOG-only | 2.0 | 2.07 | 0.067 | 0.14 |

  Achieved FA/min tracks the targets (thresholds generalize), but **recall is 1–7 %** and
  **precision ~13–16 %** (most alerts are false).
- **Part 4 — counts (4ch, target 2 FA/min):** 480 onsets → **25 hits / 455 misses**;
  hits ≥50 ms=17, ≥100 ms=11, ≥200 ms=4, ≥300 ms=2; **15/24 participants get zero hits**.
  Hit-conditioned warning median 57–71 ms (IQR ~30–109).
- **Part 5 — FA by period (target 2):** fixation 1.60/min, **listening 1.83/min**, preparation
  0.39/min, other 1.81/min; total 1.72/min; unmatched alarms 1.80 per total recording minute.
- **Part 6 — latency/causality:** computation 1.93 ms/update (p95 2.46, p99 4.49); causality
  verified (window ends ≤ decision time; streaming feats == training feats, Δ=0); annotations used
  only for offline scoring. **[audit correction — see §9B(4)]** the warning is a **simulated
  algorithmic** quantity: alarms are timestamped by window-end time (`E/sf`) in the offline replay.
  EMA (~58 ms) and causal filtering shape that decision timestamp; real-world acquisition, actual
  computation, and output-delivery latencies are unmeasured here (compute is separately benchmarked
  at ~1.9 ms/update). No physiological-lead claim is made — neither ~zero nor warning-plus-delays.

**Conclusion (confirmed, stronger than Phase 5):** with proper, non-test-tuned thresholds the
detector gives **1–7 % recall at ≤2 FA/min, zero hits for 15/24 participants**, and a simulated
algorithmic warning of only ~60–90 ms. The calibrated window-classifier is **not** a useful
continuous early-warning detector.

## 9B. Phase 5B scoring audit (external-review verification; `phase5b_audit.py`)
Frozen alarms regenerated deterministically on run 3 at the stored thresholds and **re-scored**;
original P0 counts reproduced **bit-exact** (144/144 rows). Prior outputs preserved; only confirmed
implementation errors fixed minimally. (`phase5b_audit_rescore.csv`, `phase5b_audit_warns.csv`,
`phase5b_part1_corrected.csv`)

**(1) Timing masks — all 5 reference measurements reproduced exactly (sub-02–25, run 3):**
first-rep-word→trial_end 177.27 · annotated spoken tokens (repetition+syllabification) 118.37 ·
last-listening-end→cue 27.36 · cue→onset 5.16 · fixation 16.02 min. Root causes: the `speech` mask
`[first_rep_word, trial_end]` is the **overt-production region** (the task has a 3rd overt phase —
*paced syllabification*, confirmed in `eeg.json`), of which 58.9 min is inter-token pauses, not
vocalization; fixation was a hardcoded 1.5 s (fixed → annotated ~2.0 s). The denominator was *not*
wrong (it already excluded via trial_end); the errors were the **"speech" label** and the fixation
**FA categorization**.

**(2) Rescore — original (P0) vs corrected (P2), 95% participant-bootstrap CI.** P2 excludes the union
of annotated spoken tokens (repetition_word + syllabification_syllable) each **widened by a ±100 ms guard**
(`GUARD=0.1`, annotation-jitter margin); every remaining non-positive instant is an eligible negative,
sub-categorised fixation(2.0 s)/listening/reading-gap/prep/**task-pause**/other. "task-pause" = gaps inside
the overt-production region — these are **not confirmed silence** (the participant is mid-production in a
paced task, guards aside). P0 and P2 are **two alternative scoring policies** (P0 excludes the whole
production region; P2 counts its pauses as eligible negatives), not mathematical bounds on a true value.
| model | tgt | hits/480 | recall [95% CI] | P0 FA/elig-min | P2 FA/elig-min | prec_elig P0→P2 | prec_all |
|---|---|---|---|---|---|---|---|
| 4ch | 0.5 | 6 | 0.013 [0.000,0.033] | 0.36 [0.20,0.55] | 0.30 [0.16,0.47] | 0.146→0.130 | 0.056 |
| 4ch | 1.0 | 13 | 0.027 [0.002,0.060] | 0.73 [0.40,1.15] | 0.66 [0.39,1.00] | 0.155→0.129 | 0.056 |
| 4ch | 2.0 | 25 | 0.052 [0.017,0.096] | 1.72 [1.13,2.36] | 1.64 [1.11,2.21] | 0.131→0.103 | 0.047 |
| EOG | 2.0 | 32 | 0.067 [0.033,0.106] | 2.07 [1.59,2.55] | 2.19 [1.71,2.65] | 0.138→0.099 | 0.035 |

Recall is **policy-independent** (exclusion masks don't affect hit matching). Under P2, 53 extra 4ch@2.0
alarms fall in production-region **task pauses** (FA/min there 1.46, vs 1.51 fixation / 1.83 listening /
1.21 reading-gap / 2.39 other) — i.e. firing in production-region pauses is of the same order as in
confirmed-silent periods; no claim is made about speech-time locking (alarms in annotated speech are
excluded by construction, not measured). All-emitted-alarm precision is 2–6 % (most alarms land during
speech/task). **Scoring-mask discrepancies corrected:** the implemented P0 `fix` interval was the hardcoded
1.5 s (now the annotated ~2.0 s); the documented "speech=ongoing speech" is the production region, not
vocalization; P2 guards and categories are as stated above.

**(3) Threshold fallback — verified against actual OOF curves (`phase5b_oof_curves.csv`).** A stored
θ=0.98 **alone does not** prove fallback: the recomputed run1↔run2 OOF curves show the detector is truly
*infeasible* (no grid threshold meets the OOF FA target) for only **5/24** at 4ch@0.5 (sub-08,09,12,14,19)
and **1/24** at 4ch@1.0; **0** elsewhere (my earlier θ≥0.98 count of 8/24 over-counted — 3 subs reached
0.98 via the *feasible* path). The feasible-path + fallback selection **reproduces every stored threshold
24/24**, confirming the pipeline; selection uses only OOF (run1↔run2) — **no run-3 leakage**. *Sensitivity
— disable infeasible detectors* (recall 0 / FA 0 for the fallback subs): aggregate recall is **unchanged**
(Δ=0 at every target) and FA/min barely moves (4ch@0.5 0.36→0.34, ΔFA=−9; elsewhere ~0). The fallback is
benign and never inflates recall.

**(4) Latency — simulated-warning framing (see §9 Part 6).** Pooled hit-level warning (4ch@2.0)
median **86 ms (IQR 108)** — a *simulated algorithmic* warning from the offline `E/sf` alarm timestamps;
participant median-of-medians **71 ms**, reported separately. Recall over all 480 onsets at
≥50/100/200/300 ms = 0.035/0.023/0.008/0.004 (4ch@2.0). EMA (~58 ms) + causal filtering shape the decision
timestamp; acquisition / real compute / output-delivery latencies are unmeasured (compute separately
benchmarked ~1.9 ms). **No physiological-lead claim** — the earlier "~0 lead" and the "+170 ms" inference
are both withdrawn.

**(5) Participant concentration (4ch@2.0, verified).** Hits are concentrated: **sub-04 (8) + sub-16 (6) =
14/25 hits**; 15/24 participants get **zero** hits (per-participant hits 0–8, median structure ≈ 0). FA is
also dispersed: **10/24** exceed 2 FA/min under P0 (sub-04,05,06,09,10,15,16,17,19,20; per-sub FA/min
0–6.38, median 1.24). Only **5** participants (sub-04,05,06,16,18) produce *any* ≥100 ms warning. The
aggregate "detector" is a handful of participants, not a population capability.

**Does any conclusion change? No.** Recall 1–7 % at ≤2 FA/min and 15/24 zero-hit are unchanged; precision
is marginally lower under the stricter P2 mask. Interpretive errors corrected (177 min ≠ vocalization;
physiological-lead claims withdrawn; true OOF fallback 5/24 not 8/24; "not speech-locked" withdrawn) and one
real bug fixed (fixation 1.5 s→2.0 s, affects only FA categorization, not recall/total-FA). **Outstanding
limitations:** no participant audio → onset labels unverifiable; pre-onset signal origin (neural intent vs
preparatory EMG / cue timing) unresolved; production-region pauses are not confirmed silence, so P2's
"eligible negatives" there are a strict but imperfect proxy.

## 10. Phase 6A — cue-matched speech-timing validation (`phase6a.py`; sub-02–25, sub-01 excluded)
**Question:** does the frozen Phase-4B personalized LR distinguish imminent from later speech when
elapsed time since the repetition cue is held identical? Frozen config/preprocessing/scaling/features;
runs 1+2 train, run 3 exploratory. No retrain/threshold/EMA/inversion in Exp A.

**Experiment A — matched-pair discrimination.** This tests **transfer of the frozen onset-aligned
classifier** (trained on [onset−500,0] ms positives) to a *shifted* pre-onset window — it is **not** a
horizon-specifically-trained detector, so a null result conflates absence of speech-proximity signal with
train/test window misalignment. Per participant, max-cardinality trial-disjoint fast/slow pairs with
RT_slow−RT_fast > G (RT/trial-id only, model-blind); decision window ends at cue+(RT_fast−h), *identical
cue-elapsed time* in both trials; fast is h from speech, slow stays >500 ms (leakage asserted, exact
samples). Concordance = P(p_fast>p_slow), ties ½. Participant composition **changes across horizons**
(different subs qualify as G grows), so horizons are not directly comparable.
| horizon | G | subs | pairs | 4ch pooled/macro [95% CI] | 2ch macro | EOG macro | Δ4ch−EOG |
|---|---|---|---|---|---|---|---|
| **250 ms** | >250 | 24 | 110 | 0.564 / **0.603 [0.497,0.707]** | 0.564 [0.452,0.675] | 0.565 [0.434,0.691] | +0.038 [−0.097,+0.194] |
| 200 ms | >300 | 19 | 72 | 0.500 / 0.494 [0.356,0.638] | 0.591 | 0.531 | −0.038 [−0.263,+0.187] |
| 100 ms | >400 | 13 | 27 | 0.704 / 0.692 [0.462,0.885] | 0.705 | 0.609 | +0.083 [−0.282,+0.423] |

Every CI spans 0.5; montage-difference CIs span 0. Point estimates are weakly above chance at 250 ms
(4ch macro 0.60) and higher at 100 ms (0.69) but on only 27 pairs / 13 subs — **underpowered; the CIs do
not resolve a small effect**. A CI spanning 0.5 is **not** proof of zero speech-proximity information, and
the montage CIs spanning 0 mean 4ch/2ch/EOG are **not distinguishable here, not equivalent**. (Both
`pooled` and participant-`macro` concordance reported above; per-participant counts in `phase6a_expA_pairs.csv`.)

**Experiment B — cue-preserving RT-shuffle, DESCRIPTIVE** (4ch@2.0 frozen alarms; cue times, alarm sequence &
refractory fixed; RTs shuffled within participant; 10,000 iters, seed 20240617). 480 onsets, 529 alarms.
Observed recall **0.0521** (25/480); ≥100 ms **0.0229** (11).
- RAW null (full 500 ms windows): recall **0.0436 [0.0312,0.0563]**; ≥100 ms **0.0245** (97.5 %=0.0354).
  Descriptive fraction of iterations ≥ observed = 0.105 (**not** an inferential p-value — the null is not exchangeable).
- CAPPED null (window ends at the real onset): recall **0.0291 (97.5 %=0.0375)**; ≥100 ms **0.0183 (97.5 %=0.0271)**.
- **Unequal opportunity:** capping shortens the mean eligible window to **438 ms** (vs 500 ms observed; 52.8 %
  stay full, 0.3 % empty) and removes many null detections — so capped vs observed is **not** an equal-opportunity
  comparison either. **Contamination of the raw null:** 63.3 % of its windows cross the real onset, 33.3 % match a
  post-onset alarm. Both nulls are reported **descriptively**; no significance is claimed.
- **Experiment B2 — equal-opportunity matched control** (`phase6a_expB2_eqop.csv`): for each fast/slow pair,
  the detector is evaluated over **identical 500 ms cue-relative intervals ending before both onsets** (frozen
  alarms, refractory & participant grouping preserved). Estimand: P(fire | imminent) − P(fire | matched-later),
  cue-elapsed time and window length held equal; 0.5 = no speech-proximity effect. Result: 110 pairs, **fire in
  neither 103, fast-only 5, slow-only 2, both 0**; concordance pooled 0.514, macro 0.512 [0.490,0.535]. Only
  **7 informative pairs** → underpowered; descriptive. Homogeneous-Poisson 1.42 % is an illustrative reference only.

### Phase 6A answers (defensible)
1. **Discrimination after matching cue timing?** Not demonstrated at this power. The frozen classifier,
   *transferred* to the shifted window, gives 4ch concordance ~0.56–0.60 at 250 ms with CIs spanning 0.5; the
   equal-opportunity detection control is 0.51 [0.49,0.54] on 7 informative pairs. This is **too underpowered to
   confirm or exclude** a small speech-proximity signal — not proof of none.
2. **EEG > EOG under matched conditions?** Not distinguishable — all montage-difference CIs span 0. This does
   **not** establish equivalence; the data cannot separate the montages at these pair counts.
3. **Detection > cue-preserving baseline?** Not established. Observed recall exceeds the capped null for overall
   recall but **not** for the ≥100 ms advance fraction, and neither null is exchangeable (contamination / unequal
   opportunity), so no significance is claimed. The results are **consistent with** cue-timing structure; they do
   not prove the detections are caused by cue timing.
4. **Concentrated in a few participants?** Yes — 14/25 hits from sub-04+sub-16; 15/24 zero hits; 5 subs give any
   ≥100 ms warning; matched-pair concordance varies widely across participants (CIs ±0.1).
5. **Justify an advance-warning-trained classifier?** **Insufficient evidence.** The matched-pair point
   estimates are a weak, underpowered, non-monotone hint, not grounded by an EEG>EOG or a cue-preserving-null
   win. It is hypothesis-generating at most; a confirmatory, pre-registered design on more data/sessions would
   be needed before building one.
6. **Assignment conclusions (three tasks kept separate):**
   (a) *assignment-window −500→0 ms classification* — within-participant above chance (4ch AUROC ~0.71) but
   cue-timing-confounded and LOSO ≈ chance; (b) *cue-matched timing discrimination (Phase 6A)* — point estimates
   near chance with CIs too wide to confirm or exclude a small effect; no detectable montage difference; (c)
   *continuous event detection (Phase 5/5B)* — not usable (1–7 % recall at ≤2 FA/min, 15/24 zero-hit, not shown
   to beat a proper null). **None of the three demonstrates** neural intent-to-speak detection from 2–4 EEG
   channels; none is positioned to **refute** it either — the matched analyses are underpowered.

*Measured:* concordances/CIs, observed & null recalls, contamination fractions, per-channel DQ stats.
*Interpretation:* "underpowered / not distinguishable", "consistent with cue-timing structure", "insufficient
to justify 6B". Negative/underpowered findings reported as such; no significance claimed on non-exchangeable nulls.

## 10.1 Phase 6A.1 — methodological corrections & data-quality audit (`phase6a1_dq.py`, `phase4c_nested.py`)
Preserves all prior outputs; corrects confirmed issues minimally.

**(1) Exp B corrected** — see §10 above. Added the **capped-null ≥100 ms** result (0.0183, 97.5 %=0.0271),
quantified **unequal opportunity** (capped mean window 438 ms vs 500 ms; 0.3 % empty) and **contamination**
(63.3 % / 33.3 %); both raw & capped nulls labelled descriptive; added the **equal-opportunity matched control**
(concordance 0.51 [0.49,0.54], 7 informative pairs). Removed the earlier "significant"/"cue-causation" phrasings.

**(2) Exp A corrected** — reframed as frozen **onset-aligned-classifier transfer** (not horizon-trained);
report pooled + macro concordance and note changing participant/pair composition; CIs spanning chance are
**not** read as proof of no information or of EEG=EOG.

**(3) Data-quality audit (sub-16, sub-25; per channel, all 3 runs vs cohort).** Confirmed artifacts (header
scaling normal at 0.1 µV, so not a units bug): **sub-16** persistent high-frequency/EMG contamination (β-power
robust-z ≈ 13–28 across FCz/Cz/C3/C4; thousands of >100 µV sample jumps; all 3 runs) — consistent with its
over-firing (6 hits/26 FA); **sub-25** near-rail clipping in FCz/EOG (clip-frac z ≈ 10–11), large EOG drift
(slow-var/filt-rms z ≈ 2–2.7), elevated **run-3 line noise** (z ≈ 3–4) → run-to-run shift. Cached-feature
variance traces to the EOG and FCz slow/slope features (sub-25 "22578" = mean over 32 4ch-features; EOG
dominates the full 40-feature total) with ~240–288 near-ε (log 1e-12) band-power features. **Retained in
primary; exclusion barely moves results** (D-mean 0.747→0.755; ExpA 4ch concordance 0.564→0.559). Not repaired
or removed. `phase6a1_dq_channels.csv`.

**(4) Strategy C leakage corrected** — see §6. Nested source-only λ (λ\*=0.1 ∀ targets); C_nested−D =
−0.109 [−0.155,−0.066]; **D>C unchanged** (stronger at full budget). `phase4c_nested.csv`.

**(5) Minor fixes.** (a) `ncal_trials` now counts unique (run,trial) pairs — was `trial.nunique()`=20 for all
(run-1/2 share trial numbers); true counts 40, **sub-08/14/20 = 39**; the calibration *set* always used
(run,trial) pairs, so **predictions were unaffected** — logging only. (b) Disabled-detector sensitivity now
reports **full-cohort FA/min on unchanged total exposure** (4ch@0.5: 26 FA / 96.73 min = **0.269**), **active-only**
FA/min (26/76.46 = 0.340) and **coverage** (19/24 active) separately. (c) P0/P2 described as alternative scoring
policies, not bounds. (d) Timing/exposure confirmed on unrounded values (total eligible-negative 96.73 min).

**Before → after (what the corrections changed).**
| item | before | after | conclusion changed? |
|---|---|---|---|
| Exp B null | "obs>null p=0.105 / valid null" as near-inferential | descriptive raw+capped nulls + equal-opportunity control (0.51) | no — still not shown to beat a proper null |
| latency (from §9B) | "physiological lead ≈0" / "+170 ms" | simulated algorithmic warning ~86 ms; no lead claim | no |
| threshold fallback | "8/24 (θ≥0.98)" | true OOF-infeasible **5/24**; disable → recall Δ0, FA/min 0.36→0.27 | no |
| sub-16/25 | "no data-quality failure" | real EMG (16) / clipping+drift+line-noise (25); exclusion barely moves results | no |
| Strategy C λ | global leaky λ (run-3 of sub-02..09) | nested source-only λ; C−D = −0.109 | no — D>C stronger |
| ncal_trials | `trial.nunique()`=20 | unique (run,trial): 40 (39 for sub-08/14/20); predictions unaffected | no |

**Confirmed bugs:** Strategy-C global-λ run-3 leak (corrected); `ncal_trials` miscount (reporting only); earlier
over-strong latency, fallback-count, "not speech-locked", and "no data-quality failure" statements (all corrected).
**Unresolved limitations:** no participant audio → onsets unverifiable; matched analyses underpowered (≤110 pairs,
≤7 informative in B2); pre-onset signal origin (neural vs EMG/cue-timing) unresolved; sub-16/25 artifacts are real
but retained; P0/P2 pauses are not confirmed silence. **No primary scientific conclusion changes.**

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
