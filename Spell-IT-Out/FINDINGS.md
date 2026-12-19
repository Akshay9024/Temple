# Spell-IT-Out — measured findings (sub-01 exploratory; sub-02…25 **exploratory on held-out run 3**, not a pre-registered confirmatory test)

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
mu/beta log-power), L2 logistic regression. The within-participant AUROC is **nested 3-fold leave-one-run-out**
(each run held out in turn; inner GridSearch selects C per fold) with **pooled out-of-fold predictions per
participant** (n=25) — this is a different protocol from the Phase-4B personalized result (fixed C=0.1, train
runs 1+2 / test run 3, n=24; §6), and the two must not be conflated.

**Within-participant (25), AUROC** (corrected caches §10.2(1); stale-cache values in parentheses):
EEG-4ch **0.722** (0.713), EOG-only **0.739** (0.733), 2ch 0.641, EEG+EOG 0.795. vs fixation 0.742, vs anticipation 0.703.
**Cue-occurrence baseline AUROC = 1.000** in every participant (temporal confound).
Full metrics (EEG-4ch within, pooled OOF at thr 0.5): acc 0.687, bacc 0.671, sens 0.621, spec 0.721, F1 0.574.

## 3. Fixed-cue control (removes the cue-timing shortcut)
Window [cue−250, cue+250), decision at cue+250 ms; Phase-4 label soon(**RT<0.75**)/later, with trials whose
RT≤250 ms excluded (speech already begun by the decision point); `p5` `label=int(rt<0.75)`. (sub-01's Phase-1
probe used RT<0.5.) Within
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
- **Within-participant** EEG-4ch **0.722**; **cross-participant LOSO 0.520 (≈chance)** (bacc 0.522,
  F1 0.388). **within−cross paired = +0.204 [+0.152,+0.263]**. (Corrected caches §10.2(1); stale: 0.713 / 0.503 / +0.212.)
- EOG: within 0.739, LOSO 0.606. Paired (within): 4ch−2ch +0.081 [0.056,0.107];
  EEG−EOG −0.016 [−0.056,+0.020] (tied); EEG+EOG−EOG +0.056 [0.037,0.077].
- **Cross-participant (LOSO), all four montages + paired contrasts** (`phase4_analyze.py`): EOG
  **0.606 [0.537,0.682]**, EEG+EOG **0.631 [0.577,0.691]**, 2ch 0.545 [0.505,0.583], 4ch 0.520 [0.475,0.562].
  Paired participant-bootstrap (identical 24 folds): **EOG−4ch +0.086 [+0.021,+0.148]**, EOG−2ch +0.061
  [−0.027,+0.154], EEG+EOG−EOG +0.025 [−0.006,+0.057], 4ch−2ch −0.025 [−0.082,+0.028]. Reading: the
  **EOG-containing montages carry the most cross-participant *predictive* signal** (EOG significantly beats the
  4-channel scalp montage), but EOG is **not distinguishable from 2ch**, 2ch itself is marginally above chance,
  and adding EEG to EOG adds nothing detectable — and the within-subject 4ch>2ch advantage does **not** survive
  across people. This ranks **predictive channel performance**; it does **not** establish that the signal's
  physiological **origin** is ocular, nor that scalp EEG carries none. Practical implication (unchanged): keep
  mandatory EOG/EMG audit channels and require EEG-after-artifact-regression to beat the witness-only (EOG)
  baseline before any neural-intent claim.
- **Fixed-cue** within-participant ≈ chance for all montages (EEG 0.498, EOG 0.484,
  corrected-prep 0.435); fixed-cue LOSO 0.513.
- **Feature heterogeneity across participants** (slow-amplitude ~3×, median-RT 2×). **[Phase 6A.2
  correction — see §10.2(1)]** the earlier "sub-16/25 feature-variance outliers / data-quality failure"
  was a **STALE-CACHE ARTIFACT**: their cached Phase-2 features had been extracted from an earlier
  *partial* download (flat+spike segments; 500–600 near-ε log-power windows) and the resumable
  extractor never re-ran after the raw was completed. Regenerating from the current raw gives
  **cohort-normal features** (sub-16 4ch feat-var 84, sub-25 26; near-ε = 0; verified **numerically identical**
  (max|Δ|≈1e-14, not bit-identity) to a fresh extraction, cohort-wide). The caches were corrected (stale copies kept as `*.csv.stale`).
  Residual **real** raw properties (cohort-wide audit, §10.2(2); do **not** single out sub-16): the
  largest >100 µV transient-jump counts are **sub-13 ≫ sub-16 > sub-17** (2.83M / 0.60M / 0.28M over all
  runs; sub-13 also has the highest log-β feature 4.26 vs sub-16 3.24); the worst 50 Hz line noise is
  **sub-21 run 2** (ratio ≈25,664); sub-25 is nearly clean (only mild EOG drift). **No amplifier clipping
  is established anywhere** — cohort-wide the longest equal-value plateau is ≤5 samples (≤2.4 ms) and never
  at the extreme, so high `clip_frac` was isolated near-max samples, not saturation. These are brief
  transients heavily attenuated by the causal 0.1–40 Hz + 5 Hz slow path; **no physiological/EMG attribution,
  no exclusion**. **All retained; exclusion barely moves results** (Phase-4B D-mean 0.758→0.755; Phase-6A
  ExpA 4ch pooled 0.564→0.559). `phase6a1_dq_channels.csv`, `phase6a2_saturation.csv`.

## 6. Calibration efficiency (Phase 4B) — primary new result
Target = Phase-2 task. Strategies on unseen participant: A zero-cal population,
B unlabelled per-participant normalization, C population+adapt (L2 toward population),
D personalized-from-scratch. 4ch, chronological budgets {0,5,10,20,40 trials}.

**4ch learning curve (mean AUROC; corrected caches §10.2(1), class-weighted C, fixed λ=0.1):** A 0.519
(flat, ~chance) · B ~0.57 · C 0.611→0.731 · **D 0.610→0.758**. Paired (b=20): B−A +0.048 [0.008,0.083],
C−A +0.156 [0.090,0.228], D−A +0.173 [0.108,0.244], **C−D −0.017 [−0.049,+0.010]**. Montage C(b40): 4ch
0.731, 2ch 0.675, EOG 0.736. Calibration duration: 20 trials ≈ 11.3 min, 40 ≈ 22.7 min. `calib_curves.png`,
`calib_results.csv`. **[Phase 6A.2 correction]** on the stale caches C−D read −0.071 ("population pretraining
hurts"); on corrected caches **C−D = −0.017 at b=20 (CI includes 0)** and the nested full-budget value is
−0.028 [−0.058,−0.003] — but that gap is **within a boundary-clamp/regularization-scaling confound** (§10.1(4)),
so **C ≈ D**, NOT "population pretraining hurts".

**Strategy A→D by montage & budget (run-3 eval; req-4 paired participant-bootstrap, `phase4b_calib.py`).** Both
montages gain from a little calibration: **4ch D−A +0.173 [+0.105,+0.242] (b20) → +0.240 [+0.182,+0.299] (b40)**;
**EOG D−A +0.103 [+0.042,+0.179] (b20) → +0.142 [+0.084,+0.218] (b40)** (zero-cal base A: 4ch 0.519, EOG 0.610;
D b20/b40: 4ch 0.692/0.758, EOG 0.713/0.752). **Difference-in-improvements** (4ch gain − EOG gain, paired):
+0.070 [−0.011,+0.147] at 20 trials (indistinguishable) but **+0.097 [+0.011,+0.178] at 40** — 4ch's calibration
gain exceeds EOG's by 40 trials, from a lower zero-cal base. (The 4ch b20 +0.173 is the same contrast as the
primary paired block above; its CI [+0.105,+0.242] vs [0.108,0.244] differs only by bootstrap resample.)
**Zero-cal vs personalized endpoints** side by side — A: 4ch 0.519, EOG 0.610; personalized D(b40): 4ch 0.758,
EOG 0.752. The paired **personalized 4ch−EOG at 40 trials is +0.006 [−0.043,+0.063]** — not distinguishable at
this budget, which is a statement about *predictive performance*, **not** an equivalence or identical-ceiling
claim, and not evidence that population pretraining helps or harms.

**Answer:** limited per-participant calibration (≈20–40 trials, one session) overcomes the
cross-participant failure (D−A +0.173). **Personalized-from-scratch (D) and population+adapt (C) are
comparable** (C−D indistinguishable; the small full-budget gap is within a regularization-scaling/boundary
confound, §10.1(4)) — the earlier "scratch strictly best / population pretraining hurts" does not survive the
cache fix. EEG and EOG both benefit — comparably at ~20 trials, with 4ch's gain the larger by 40 (above);
4ch > 2ch. (On the cue-confounded task.) **[Phase 6A.1 — §10.1(4)]**
the original Strategy C also used a leaky global λ (run-3 of sub-02..09); both the leak and an unweighted loss
are now fixed in `phase4b_calib.py`.

## 7. Phase 4C audit (reconciliations + a genuine fix) — corrected caches (§10.2(1))
- within(matched pool, n=24; excl sub-01)=**0.724**, cross LOSO(all runs)=0.520, Strategy-A(run3 only)=0.519 → paired
  **+0.204** reconciled. LOSO vs Strategy-A differ by test set (all runs vs run 3). (Stale caches
  read 0.714 / 0.503 / 0.478 / +0.212; the cache fix shifts these ≤0.02; conclusion unchanged.)
- **Genuine bug fixed:** Strategy-C adaptation used an *unweighted* loss (population LR is
  class-balanced) → sensitivity collapsed. **Class-weighted** adaptation restores it: b40 **bacc 0.674,
  sens 0.642** (vs unweighted sens 0.306), AUROC unchanged (0.731).
- Random-20 (both runs) **0.729** > chronological-20 (run-1 only) **0.692**, paired +0.037 [0.013,0.065]
  → part of the 20→40 gain is cross-run diversity.
- **Cue-timer (480 events) reconciled:** personalized (cue+max(0,medRT−250 ms)) 451 success / 10 early /
  19 late; fixed (cue+250 ms) 359 / 121 / 0. Personalized anticipates 94 % of events ~217 ms early.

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
*(§8 Phase-5 numbers predate the §10.2(1) cache fix and are superseded by the corrected §9/§9B; not re-run.)*
FA by period (4ch, thr0.5, pooled): fixation 277, **listening 946** (auditory activity),
prep 33, other 1287; negative exposure 97 min; duplicates 0.
**Latency: 1.93 ms/update median (p95 2.5, p99 4.5), 41-float model, 12.9× real-time** — compute is not the limit.
See `phase5_sens_fa.png`, `phase5_curve.csv`, `phase5_latency.json`.

**Answer — does the calibrated classifier give useful early warning under continuous operation?
No.** The isolated-window AUROCs (4ch 0.72 / EOG 0.74 / EEG+EOG 0.80; §2) do **not** translate: at deployable
false-alarm rates (≤2/min) sensitivity is only a few percent, and the few detections lead onset by a median of
~76 ms. *(These are the superseded pre-cache-fix Phase-5 operating points; the authoritative continuous-replay
headlines are §9/§9B — recall **1.0–7.5 %** at ≤2 FA/min, ~**71 ms** simulated warning.)* Window-classification
accuracy ≠ deployable event detection.

## 9. Phase 5B — continuous-replay validation audit (proper frozen thresholds)
Fixes Phase 5's operating-point caveat: thresholds are selected on **out-of-fold calibration
streams** (run1→run2 and run2→run1, preprocessing fit within each fold) maximizing event
sensitivity subject to FA/min ≤ {0.5,1,2}, then **frozen** and applied to run 3. EMA/refractory
unchanged. Includes a disabled-detector reference.

- **Part 1 reconciled:** 480 onsets; recording 280.2 min = speech 177.3 + positive 4.0 +
  warm-up 2.0 + **eligible negative 96.8 min** (fixation 15.1 / listening 37.1 / preparation 5.2 /
  other ~39.3). (`phase5b_part1.csv`) **[audit correction — see §9B]** the 177.3 is the overt-speech
  *production region* (repetition **+ paced syllabification**), not vocalization; annotated spoken tokens
  are only **118.4 min** (58.9 min are inter-token pauses). Fixation now uses the annotated ~2.0 s (was a
  hardcoded 1.5 s guess): P0 post-warm-up exposure **15.1 min**, full-annotation (P2) **16.0 min**.
  *The fixation/listening/preparation split above is a per-type union that overlaps the positive window; it is
  not a mutually-exclusive partition of the 96.8 min.* On the **mutually-exclusive** P2 accounting (positive
  windows + spoken tokens removed first), **preparation exposure is only 1.3 min** — the cue→onset gap
  (median RT ≈ 0.49 s) lies almost entirely inside the −500→0 ms positive window — alongside fixation 15.2 /
  listening 37.1 / reading-gap 27.2 / production-pause 36.2 / other 15.6 (total eligible-neg 132.6 min under
  P2 vs 96.8 under P0; `phase5b_audit_rescore.csv`).
- **Part 3 — frozen thresholds on run 3 (held-out; corrected caches §10.2(1)):**
  | model | target | achieved FA/min | recall (hits/480) | eligible-neg precision |
  |---|---|---|---|---|
  | 4ch scratch | 0.5 | 0.35 | 0.010 (5) | 0.13 |
  | 4ch scratch | 1.0 | 0.64 | 0.021 (10) | 0.14 |
  | 4ch scratch | 2.0 | 1.67 | 0.046 (22) | 0.12 |
  | EOG-only | 0.5 | 0.78 | 0.015 (7) | 0.085 |
  | EOG-only | 1.0 | 1.11 | 0.040 (19) | 0.15 |
  | EOG-only | 2.0 | 2.17 | 0.075 (36) | 0.15 |

  Achieved FA/min tracks the targets (thresholds generalize), but **recall is 1–7.5 %** and
  **precision ~12–15 %** (most alerts are false). (Stale caches read recall 0.013/0.027/0.052/0.067;
  the cache fix lowers 4ch — sub-16 dropped from 6 stale-cache hits to 1 — and raises EOG@2.0 to 0.075.)
- **Part 4 — counts (4ch, target 2 FA/min):** 480 onsets → **22 hits / 458 misses**;
  hits ≥50 ms=14, ≥100 ms=8, ≥200 ms=3, ≥300 ms=2; **14/24 participants get zero hits**.
  Pooled hit-level warning median 71 ms (IQR 88); participant median-of-medians 67 ms.
- **Part 5 — FA by period (target 2, P2 categories):** fixation ~1.6/min, **listening ~1.7/min**,
  reading-gap ~1.2/min, preparation ~1.5/min, production-task-pause ~1.3/min, other ~2.1/min;
  total 1.67/min; unmatched alarms 1.82 per total recording minute.
- **Part 6 — latency/causality:** computation 1.93 ms/update (p95 2.46, p99 4.49); causality
  verified (window ends ≤ decision time; streaming feats == training feats, Δ=0); annotations used
  only for offline scoring. **[audit correction — see §9B(4)]** the warning is a **simulated
  algorithmic** quantity: alarms are timestamped by window-end time (`E/sf`) in the offline replay.
  EMA (~58 ms) and causal filtering shape that decision timestamp; real-world acquisition, actual
  computation, and output-delivery latencies are unmeasured here (compute is separately benchmarked
  at ~1.9 ms/update). No physiological-lead claim is made — neither ~zero nor warning-plus-delays.

**Conclusion (confirmed, stronger than Phase 5):** with proper, non-test-tuned thresholds the
detector gives **1–7.5 % recall at ≤2 FA/min, zero hits for 14/24 participants**, and a simulated
algorithmic warning of only ~70–90 ms. The calibrated window-classifier is **not** a useful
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
(corrected caches §10.2(1))
| model | tgt | hits/480 | recall [95% CI] | P0 FA/elig-min | P2 FA/elig-min | prec_elig P0→P2 | prec_all |
|---|---|---|---|---|---|---|---|
| 4ch | 0.5 | 5 | 0.010 [0.000,0.031] | 0.35 [0.21,0.51] | 0.27 [0.14,0.42] | 0.128→0.122 | 0.043 |
| 4ch | 1.0 | 10 | 0.021 [0.000,0.052] | 0.64 [0.41,0.90] | 0.57 [0.37,0.77] | 0.139→0.118 | 0.045 |
| 4ch | 2.0 | 22 | 0.046 [0.017,0.083] | 1.67 [1.20,2.18] | 1.55 [1.14,1.96] | 0.120→0.097 | 0.041 |
| EOG | 2.0 | 36 | 0.075 [0.040,0.115] | 2.17 [1.71,2.61] | 2.34 [1.87,2.79] | 0.146→0.104 | 0.035 |

Recall is **policy-independent** (exclusion masks don't affect hit matching). Under P2, 48 extra 4ch@2.0
alarms fall in production-region **task pauses** (FA/min there ~1.3, vs ~1.6 fixation / ~1.7 listening /
~1.2 reading-gap / ~2.1 other) — i.e. firing in production-region pauses is of the same order as in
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
(Δ=0 at every target); **full-cohort FA/min on unchanged total exposure 0.351→0.258** (FA 34→25, 4ch@0.5),
active-only 0.327, coverage 19/24. The fallback is benign and never inflates recall.

**(4) Latency — simulated-warning framing (see §9 Part 6).** Pooled hit-level warning (4ch@2.0)
median **71 ms (IQR 88)** — a *simulated algorithmic* warning from the offline `E/sf` alarm timestamps;
participant median-of-medians **67 ms**, reported separately. Recall over all 480 onsets at
≥50/100/200/300 ms = **0.029/0.017/0.006/0.004** (4ch@2.0). EMA (~58 ms) + causal filtering shape the decision
timestamp; acquisition / real compute / output-delivery latencies are unmeasured (compute separately
benchmarked ~1.9 ms). **No physiological-lead claim** — the earlier "~0 lead" and the "+170 ms" inference
are both withdrawn.

**(5) Participant concentration (4ch@2.0, corrected caches).** Hits are concentrated: **sub-04 alone = 8/22**,
top-2 (sub-04 8, sub-06 3) = **11/22**; **14/24 participants get zero** hits. FA is dispersed: **11/24**
exceed 2 FA/min. Only **5** participants (sub-04,05,06,16,18) produce *any* ≥100 ms warning. (On the stale
cache sub-16 appeared as a 6-hit co-leader; with correct features it has 1 hit — another reason the result is
carried by a few participants, now chiefly sub-04.) The aggregate "detector" is a handful of participants.

**Does any conclusion change? No** (the cache fix in §10.2 shifts individual numbers but not conclusions). Recall 1–7.5 % at ≤2 FA/min and 14/24 zero-hit; precision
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
| **250 ms** | >250 | 24 | 110 | 0.564 / **0.639 [0.545,0.734]** | 0.564 [0.452,0.675] | 0.565 [0.434,0.691] | +0.074 [−0.084,+0.240] |
| 200 ms | >300 | 19 | 72 | 0.500 / 0.494 [0.356,0.638] | 0.580 | 0.531 | −0.038 [−0.263,+0.187] |
| 100 ms | >400 | 13 | 27 | 0.667 / 0.654 [0.462,0.846] | 0.667 | 0.609 | +0.045 [−0.314,+0.391] |

**[Phase 6B.1 correction §10.3(2)]** the macro 0.639 [0.545,0.734] is a **small-cluster artifact**, not a
signal: **all four single-pair participants (sub-10,11,22,25) happen to score 1.0**, and the 50k
participant-cluster bootstrap on only participants with **≥2 pairs gives macro 0.567 [0.481,0.655]** and
**≥3 pairs 0.552 [0.458,0.643] — both CIs include 0.5**. The robust **pooled** concordance is **0.564
(62/110, ≈+1.3 SD above chance)** and **did not change with the cache fix**. So there is **no established
above-chance matched signal**; 200 ms is at chance, 100 ms is tiny. A CI spanning 0.5 is not proof of no
information, and montage-difference CIs spanning 0 mean 4ch/2ch/EOG are **not distinguishable, not
equivalent** (pooled + macro + ≥2/≥3-pair reported; counts in `phase6a_expA_pairs.csv`).

**Experiment B — cue-preserving RT-shuffle, DESCRIPTIVE** (4ch@2.0 frozen alarms; cue times, alarm sequence &
refractory fixed; RTs shuffled within participant; 10,000 iters, seed 20240617). 480 onsets, 531 alarms.
Observed recall **0.0458** (22/480); ≥100 ms **0.0167** (8).
- RAW null (full 500 ms windows): recall **0.0417 [0.0292,0.0542]**; ≥100 ms **0.0214** (97.5 %=0.0312).
  Descriptive fraction of iterations ≥ observed = 0.302 (**not** an inferential p-value — the null is not exchangeable).
- CAPPED null (window ends at the real onset): recall **0.0261 (97.5 %=0.0354)**; ≥100 ms **0.0153 (97.5 %=0.0229)**.
- **Unequal opportunity:** capping shortens the mean eligible window to **438 ms** (vs 500 ms; 52.8 % stay full,
  0.3 % empty) and removes many null detections — so capped vs observed is **not** equal-opportunity either.
  **Contamination of the raw null:** 65.0 % of its windows cross the real onset, 37.4 % match a post-onset alarm.
  Both nulls are reported **descriptively**; no significance is claimed. (Observed overall 0.0458 exceeds the
  capped 97.5 % 0.0354, but observed ≥100 ms 0.0167 is **below** the capped ≥100 ms 97.5 % 0.0229.)
- **Experiment B2/B3 — equal-opportunity matched controls** (`phase6a_expB2_eqop.csv`). All 110 h=250 pairs have
  RT gaps **251.6–486.2 ms (<500)**, so the **B2** slow interval [RT_f−500,RT_f) overlaps the slow trial's own
  [−500,0) positive (110/110) — descriptive only: 104 neither / 4 fast-only / 2 slow-only; concordance 0.509
  [0.488,0.532]. **B3** uses the non-overlapping interval **[RT_f−500, RT_f−250)** (250 ms; the slow B3 window
  **ends ≥500 ms before slow onset**, i.e. entirely before the slow trial's own [−500,0) positive, asserted
  `s3 ≤ onset−0.5`): **108 neither / 1 fast-only / 1 slow-only, concordance 0.500 [0.487,0.521]** — the frozen
  alarm stream essentially **never fires** in the clean pre-speech interval. Poisson 1.42 % illustrative only.

### Phase 6A answers (defensible)
1. **Discrimination after matching cue timing?** **Not established.** The robust **pooled** concordance is
   0.564 (62/110, ≈+1.3 SD, within chance) and unchanged by the cache fix; the macro 0.639 is a single-pair
   artifact that collapses to 0.567 [0.481,0.655] (≥2 pairs) / 0.552 [0.458,0.643] (≥3 pairs), CI including
   0.5. 200 ms is at chance; the alarm-level equal-opportunity control (B3) is 0.500 [0.487,0.521] (fires in
   neither interval 108/110). So no reliable speech-proximity discrimination beyond cue timing — **underpowered**,
   not proof either way.
2. **EEG > EOG under matched conditions?** Not distinguishable — all montage-difference CIs span 0. This does
   **not** establish equivalence; the data cannot separate the montages at these pair counts.
3. **Detection > cue-preserving baseline?** Not established. Observed recall exceeds the capped null for overall
   recall but **not** for the ≥100 ms advance fraction, and neither null is exchangeable (contamination / unequal
   opportunity), so no significance is claimed. The results are **consistent with** cue-timing structure; they do
   not prove the detections are caused by cue timing.
4. **Concentrated in a few participants?** Yes — 4ch@2.0 detection: sub-04 alone 8/22, top-2 11/22, 14/24 zero
   hits, 5 subs give any ≥100 ms warning; matched-pair concordance varies widely across participants.
5. **Justify an advance-warning-trained classifier?** **Insufficient evidence.** The matched-pair point
   estimates are a weak, underpowered, non-monotone hint, not grounded by an EEG>EOG or a cue-preserving-null
   win. It is hypothesis-generating at most; a confirmatory, pre-registered design on more data/sessions would
   be needed before building one.
6. **Assignment conclusions (three tasks kept separate):**
   (a) *assignment-window −500→0 ms classification* — within-participant above chance (4ch AUROC 0.722) but
   cue-timing-confounded and LOSO ≈ chance; (b) *cue-matched timing discrimination (Phase 6A)* — **no
   established signal** (pooled 0.564 ≈ chance; the macro 0.639 is a single-pair artifact, §10.3(2)); no
   detectable montage difference; (c) *continuous event detection (Phase 5/5B)* — not usable (1–7.5 % recall at ≤2 FA/min, 14/24
   zero-hit, not shown to beat a proper null). **None of the three demonstrates** neural intent-to-speak detection from 2–4 EEG
   channels; none is positioned to **refute** it either — the matched analyses are underpowered.

*Measured:* concordances/CIs, observed & null recalls, contamination fractions, per-channel DQ stats.
*Interpretation:* "underpowered / not distinguishable", "consistent with cue-timing structure", "insufficient
to justify 6B". Negative/underpowered findings reported as such; no significance claimed on non-exchangeable nulls.

## 10.1 Phase 6A.1 — methodological corrections & data-quality audit (`phase6a1_dq.py`, `phase4c_nested.py`)
Preserves all prior outputs; corrects confirmed issues minimally.

**(1) Exp B corrected** — see §10 (regenerated numbers there). Added the **capped-null ≥100 ms** result
(0.0153, 97.5 %=0.0229), quantified **unequal opportunity** (capped mean window 438 ms vs 500 ms; 0.3 % empty)
and **contamination** (65.0 % window-crosses-onset / 37.4 % post-onset-alarm); both raw & capped nulls
labelled descriptive; added the **equal-opportunity matched controls** (B2 0.509, 6 informative; **B3** — the
non-overlapping fix — 0.500, 2 informative). Removed the earlier "significant"/"cue-causation" phrasings.

**(2) Exp A corrected** — reframed as frozen **onset-aligned-classifier transfer** (not horizon-trained);
report pooled + macro concordance and note changing participant/pair composition; CIs spanning chance are
**not** read as proof of no information or of EEG=EOG.

**(3) Data-quality audit — ⚠ SUPERSEDED by §10.2(1).** The Phase-6A.1 reading ("sub-16 confirmed EMG / sub-25
clipping / feature-variance outliers 6320/22578") was itself driven by a **stale feature cache**. The
Phase-6A.2 cache-integrity check proved those caches were corrupt; on corrected features sub-16/25 are
cohort-normal, and the clipping is **not** established (plateau analysis). See §10.2(1) for the corrected
account (header scaling is normal; sub-16's raw β power is elevated but **not the cohort maximum — sub-13 is
higher** (§10.2(2)), and there is no "failure").

**(4) Strategy C — legacy leaky C removed; nested kept descriptively.** The original `phase4b_calib.py` used
an **unweighted** adaptation loss **and** a global leaky `pick_lambda` (scored on run-3 of sub-02..09), which
collapsed Strategy-C balanced-accuracy. Both are fixed in place: adaptation is now **class-weighted** and λ is
**fixed at 0.1** (no run-3 selection), so `calib_results.csv` C is no longer leaky/collapsed. The separate
nested source-only selection (`phase4c_nested.py`) returns **λ\*=0.1 for all 24 — the grid floor [0.1,1,10,100]**,
so it is **boundary-clamped**; and C's normalized adaptation loss applies stronger effective L2 shrinkage toward
the (poor) population weights than D's C=0.1 toward zero. Given those confounds, the nested full-budget
C_nested−D = **−0.028 [−0.058,−0.003]** (b20 calib C−D −0.017 [−0.049,+0.010]) should be read as **C ≈ D, not a
real D>C** — the tiny gap is within the regularization-scaling/boundary confound. Kept descriptively; no further
HPO. `phase4c_nested.csv`.

**(5) Minor fixes.** (a) `ncal_trials` now counts unique (run,trial) pairs — was `trial.nunique()`=20 for all
(run-1/2 share trial numbers); true counts 40, **sub-08/14/20 = 39**; the calibration *set* always used
(run,trial) pairs, so **predictions were unaffected** — logging only (`calib_results.csv` metadata now correct).
(b) Disabled-detector sensitivity now reports **full-cohort FA/min on unchanged total exposure** (4ch@0.5,
corrected caches: **25 FA / 96.73 min = 0.258**; pre-fix it was 26/0.269), **active-only** FA/min (0.327) and
**coverage** (19/24 active) separately. (c) P0/P2 described as alternative scoring policies, not bounds.
(d) Timing/exposure confirmed on unrounded values (total eligible-negative 96.73 min).

**Before → after (what the corrections changed).**
| item | before | after | conclusion changed? |
|---|---|---|---|
| Exp B null | "obs>null p=0.105 / valid null" as near-inferential | descriptive raw+capped nulls + equal-opportunity controls (B2 0.51 overlapping, **B3 0.50 clean**) | no — still not shown to beat a proper null |
| latency (from §9B) | "physiological lead ≈0" / "+170 ms" | simulated algorithmic warning ~71 ms (IQR 88); no lead claim | no |
| threshold fallback | "8/24 (θ≥0.98)" | true OOF-infeasible **5/24**; disable → recall Δ0, FA/min 0.351→0.258 | no |
| sub-16/25 DQ | "data-quality failure / outliers" (6A.1) | **stale-cache artifact** (6A.2); corrected features cohort-normal; clipping not established | no |
| **sub-16/25 feature cache** | stale (partial download; max\|Δ\|~10⁴) | regenerated, numerically identical (≈1e-14); **Ph 5B/6A/4B re-run** | no (numbers shift; see below) |
| Strategy C λ | global leaky λ (run-3 of sub-02..09) | nested source-only λ; corrected-cache **C−D = −0.028** | **refined**: C≈D (was "D≫C") |
| ncal_trials | `trial.nunique()`=20 | unique (run,trial): 40 (39 for sub-08/14/20); predictions unaffected | no |
| Phase-5B 4ch@2.0 recall | 0.052 (stale cache) | **0.046** (sub-16 6→1 hits) | no |
| Phase-6A 4ch (250 ms) | "macro 0.603" | **pooled 0.564 (unchanged); macro 0.639 is a single-pair artifact → ≥2-pair 0.567 [0.481,0.655]** | corrected: **no established signal** |
| Phase-6B 4ch ΔB−A | "macro −0.108 (horizon hurts?)" | **pooled −0.027; ≥2/≥3-pair macro −0.030/+0.025 (sign flips)** | corrected: **no horizon effect** |

**Confirmed bugs:** **stale sub-16/25 feature cache** (partial download + resumable-skip; corrected, downstream
re-run); Strategy-C global-λ run-3 leak (corrected); `ncal_trials` miscount (reporting only); earlier over-strong
latency, fallback-count, "not speech-locked", "no data-quality failure", "clipping", and "population-pretraining-hurts"
statements (all corrected). **Unresolved limitations:** no participant audio → onsets unverifiable; matched analyses
underpowered (≤110 pairs, ≤6 informative in B2, ≤2 in B3); pre-onset signal origin (neural vs EMG/cue-timing)
unresolved; the cohort has real raw-β-power differences (highest **sub-13**, then sub-16, §10.2(2)); P0/P2
pauses are not confirmed silence. **No primary scientific
conclusion changes.**

## 10.2 Phase 6A.2 integrity checks + Phase 6B (`phase6a2_integrity.py`, `phase6b.py`)

**(1) Feature-cache integrity — a real bug found and fixed (highest-priority check).** Regenerating the
Phase-2 feature windows from the **current** raw with the original extractor and comparing to the stored
cache by (sub,run,trial,wtype): **sub-03 reference numerically identical** (max\|Δ\|=1.4e-14, deterministic
reproduction — not literal bit-identity) — but **sub-16 and
sub-25 MISMATCHED** (max\|Δ\|≈1.0–1.2×10⁴ µV; 2155–2440 features off; cache held **500–600 near-ε
(log 1e-12) windows, regeneration 0**). Root cause: their caches were extracted from an **earlier partial
download** (flat/zero + spike segments) and the resumable extractor's skip-if-exists never re-ran after the
raw was completed (confirmed: sub-16 raw mtime 22:59 > cache 22:56). **Fix:** regenerated from current raw
(now **numerically identical**, max|Δ|≈1e-14; stale copies kept as `*.csv.stale`), and a **cohort-wide content
check confirmed all 25 caches reproduce the current raw** (only sub-16/25 were affected). **Downstream re-run on corrected caches:** Phase 5B
(results/audit/OOF), Phase 6A (A/B/B2/B3), Phase 6B, Phase 4B/4C. Net effect: the dramatic sub-16/25
"outlier/data-quality-failure" narrative was an artifact and is **withdrawn**; individual numbers shift (see
the before→after table and the per-section corrections), and **no primary conclusion changes**.

**(2) Data-quality reinterpretation (A2), cohort-wide (`phase6a2_saturation.csv`).** `clip_frac` measured
proximity to each channel's **own** maximum, not amplifier saturation. **Cohort-wide plateau analysis
(24 subs × 3 runs × 5 ch): 0 sustained flat-at-extreme plateaus** (longest equal-value run anywhere = 5
samples ≈ 2.4 ms, never at the extreme) → **clipping is NOT established** — the earlier "clip z≈10–11" for
sub-25 was isolated near-max samples. Do **not** single out sub-16: the largest >100 µV transient-jump counts
are **sub-13 (2.83M) ≫ sub-16 (0.60M) > sub-17 (0.28M)**, and sub-13 also has the highest log-β feature
(4.26 vs sub-16 3.24); worst 50 Hz line noise is **sub-21 run 2 (≈25,664)**; sub-25 is nearly clean. These
are brief transients the causal 0.1–40 Hz + 5 Hz slow path strongly attenuate; **no physiological/EMG
attribution and no exclusion** — all retained.

**(3) Phase 6B — horizon-specific training (supplementary to the assignment task).** Model A positives
[onset−500,0) vs Model B [onset−750,−250); **identical** fixation+anticipation negatives (only the positive
window differs); personalized runs 1+2 train, evaluated on the **same 110 h=250 matched pairs**; StandardScaler
on train only; class-balanced L2 LR C=0.1; no tuning. Provenance: posA=40, posB=40, neg≈78 per participant;
windows context-valid, pre-onset, no future leakage (asserted). **Reproduction check: Model A 4ch pooled
concordance 0.564 == Phase-6A Exp A 0.564** (Model A *is* the frozen Phase-6A model).
| montage | A pooled/macro | B pooled/macro | ΔB−A macro [95% CI] |
|---|---|---|---|
| **4ch (primary)** | 0.564 / 0.639 | 0.536 / 0.531 | **−0.108 [−0.245,+0.017]** |
| 2ch | 0.555 / 0.564 | 0.545 / 0.566 | +0.002 [−0.094,+0.118] |
| EOG | 0.591 / 0.565 | 0.527 / 0.465 | −0.100 [−0.274,+0.074] |

**[Phase 6B.1 correction §10.3(2)]** the macro ΔB−A = −0.108 is a **single-pair artifact**: the robust
**pooled** ΔB−A is **−0.027** (62/110 vs 59/110 = 3 pairs), and two single-pair subjects (sub-11, sub-25,
each flipping 1.0→0.0) contribute **−0.083 of −0.108**. On the 50k cluster bootstrap over participants with
**≥2 pairs ΔB−A macro = −0.030 [−0.125,+0.058]** and **≥3 pairs +0.025 [−0.052,+0.101]** (sign flips) — i.e.
**no effect**. 6 improve / 10 tie / 8 worse. Model B 4ch−EOG macro +0.065 [−0.070,+0.206].

**Scope boundary (cue-occurrence from timestamps, §10.3(3)).** Model B [onset−750,−250) **straddles the
repetition_cue in 64 % of training trials** (vs 15 % for Model A), while the pre-cue fixation/anticipation
negatives are unchanged — so Model B can lean *more* on the visual cue-evoked response in ordinary
classification. On cue-matched pairs the decision windows contain the cue in **99 %** of cases for **both**
fast and slow trials, so that shortcut cancels and a cue-reliant Model B collapses toward pooled chance
(0.536). Phase 6B therefore only falsifies **shifted-positive vs pre-cue-negative** training; it does **not**
test a horizon model trained with cue-matched/post-cue negatives or a paired ranking loss. (Measured cue
inclusion; no ERP-causation claim.)

**Phase 6B answers.** (1) *Does 250 ms horizon-aligned training improve cue-matched discrimination?* **No** —
pooled ΔB−A = −0.027; the ≥2/≥3-pair macro CIs include 0 and flip sign; the −0.108 macro was a single-pair
artifact. (2) *EEG>EOG under Model B?* Not distinguishable (4ch−EOG +0.065, CI spans 0). (3) *Sufficient
evidence to justify an advance-warning prototype?* **No** — no improvement, no robust Model-A signal (pooled
0.564, within chance), uncorroborated by the alarm-level B3 control, and the design confounds the cue ERP
(scope boundary above). This is cue-matched *discrimination transfer*, **not** proven continuous detection or
neural specificity.

**Assignment-ready conclusions & recommended architecture.** For the assignment's −500→0 ms intent-to-speak
task, the defensible, honest claim is: **within-participant above-chance classification (4ch AUROC 0.722,
EOG 0.739) that is cue-timing-confounded, does not generalize across people (LOSO ≈ chance ≈ 0.52), and is
recoverable by ~20–40 trials of per-participant calibration (D−A +0.17; C≈D).** As a *continuous early-warning
detector* it is not usable (1–7.5 % recall at ≤2 FA/min; a few participants carry it; ~70–90 ms simulated
warning only). **Recommended architecture (for the write-up):** 4-channel FCz/Cz/C3/C4 (+EOG for artifact
control) at low sampling rate; causal 0.1–40 Hz filtering; slow-potential + μ/β log-power features over a
trailing 500 ms window; a **personalized** class-balanced L2 logistic regression calibrated on ~20–40 of the
user's own trials (training-from-scratch — population pretraining gives no reliable advantage); report
within-subject AUROC with the cue-timing confound stated explicitly, and realistic continuous-operation
recall/FA rather than isolated-window accuracy. Deep nets / many-channel montages are not justified by this
evidence. Treat any advance-warning (horizon-trained) detector as **not yet supported** — Phase 6B shows the
250 ms variant does not improve matched discrimination.

## 10.3 Phase 6B.1 — final integrity & reporting audit (`phase6a2_integrity.py`, no new scripts)
1. **Caches (p2 AND p5, all 25) re-verified** against current raw: keys aligned, labels/metadata equal,
   0 missing features, numerical max|Δ|≈1e-14 (deterministic reproduction, not literal bit-identity). The
   extractor's import-time dependency on a scratchpad URL JSON is removed (loads if present else `{}`, env
   override); writes are atomic (`.tmp`+`os.replace`); the resumable skip now re-extracts when the raw is
   newer than the cache (prevents the stale-cache recurrence). `phase6a2_integrity.py cache_all`.
2. **Phase 6A/6B recomputed with 50k participant-cluster bootstrap (resample participants, retaining all of
   each one's pairs) + ≥2/≥3-pair sensitivity + contribution decomposition.** Pooled is the robust metric;
   macro is single-pair-sensitive, and both are kept. 6A 4ch@250: **pooled 0.564, cluster-50k [0.472,0.656]**;
   macro 0.639 (cluster-50k [0.543,0.737]) →(≥2 pairs) 0.567 [0.481,0.655]→(≥3) 0.552 [0.458,0.643]. 6B 4ch
   ΔB−A: **paired-pooled −0.027, cluster-50k [−0.107,+0.043]**; macro −0.108→(≥2) −0.030 [−0.125,+0.058]→(≥3)
   +0.025; sub-11+sub-25 (single-pair) = −0.083 of −0.108. Both pooled cluster CIs span the null (0.5 / 0).
   Exclusions exploratory; everyone retained in primary.
3. **Cue occurrence derived from timestamps** (not window labels): Model A positives include the cue in 15 %
   of trials, Model B 64 % (straddles cue), eval windows 99 % (both trials). Distinguishes shifted-positive
   training (what 6B tests) from cue-matched/post-cue-negative training (untested). No ERP-causation claim.
4. **Legacy vs nested Strategy C separated** (§10.1(4)): leaky unweighted C fixed in place; nested λ boundary-
   clamped ⇒ C≈D (no real D>C). Leaky C removed from primary.
5. **Cohort DQ extended** (24×3×5): no clipping established anywhere; transient-jump ranking sub-13≫sub-16>sub-17;
   line-noise sub-21 run2. No exclusion.
6. **Listening endpoint fixed** (last listening-**word** onset+duration): listening exposure 35.5→37.1 min;
   **overall hits and eligible-negative totals unchanged** (asserted). B3 slow-window ends **≥500 ms** before
   slow onset (description corrected).
7. **Stale downstream regenerated** on corrected caches: `analysis_results.txt` (within 0.722 / LOSO 0.520),
   `partA_feature_diag.csv` (sub-16 feat-var 84 not 6320), `phase5b_part1.csv` (fix 2.0 s), `calib_results.csv`
   + `calib_curves.png` + `calib_individual.png`, audit rescore/report. §2/§5/§9B reconciled to these.

### Final evidence table (authoritative, submission-ready) — measurement · evaluation protocol · sample size · uncertainty · interpretation · limitation
All numbers verified directly from the regenerated source outputs (`analysis_results.txt`, `calib_results.csv`,
`phase5b_audit_rescore.csv`, `phase6a_expA_pairs.csv`, `phase6b_pairs.csv`); CIs are seeded bootstraps.

| measurement | evaluation protocol | sample size | uncertainty (95% CI) | interpretation | key limitation |
|---|---|---|---|---|---|
| **Within-participant −500→0 ms AUROC**: 4ch **0.722** (EOG 0.739, 2ch 0.641, EEG+EOG 0.795) | **nested 3-fold leave-one-run-out, pooled out-of-fold predictions per participant** (inner GridSearch C) — not the train-1+2/test-3 personalized protocol | n=25 participants | 4ch boot95 **[0.688,0.759]**; EOG [0.691,0.786] | separable **above chance** within a person | **cue-timing confounded** (cue-occurrence AUROC 1.0; no participant audio) |
| **Cross-participant LOSO AUROC**: 4ch **0.520** (2ch 0.545, EOG **0.606**, EEG+EOG 0.631); EOG−4ch **+0.086** | leave-one-subject-out, all runs, pooled cohort | n=24 participants | 4ch [0.475,0.562]; EOG [0.537,0.682]; EOG−4ch [+0.021,+0.148]; EOG−2ch +0.061 [−0.027,+0.154] | scalp 4ch **≈ chance**; EOG-containing montages have the highest cross-participant **predictive** performance (EOG>4ch), but EOG **not distinguishable from 2ch** — a channel-performance ranking, **not** evidence of ocular physiological origin | between-subject speaking-rate heterogeneity |
| **Personalization gain** D−A: 4ch **+0.173**(b20)→**+0.240**(b40); EOG +0.103→+0.142; C≈D | personalized-from-scratch (D) vs zero-cal population (A), chronological budgets, run-3 eval | n=24 participants | 4ch D−A b20 [+0.105,+0.242]; diff-in-improv b40 [+0.011,+0.178] | ~20–40 own trials recover within-subject performance; scratch ≈ pop+adapt | on the cue-confounded task; needs the user's own data |
| **Cue-matched discrimination**: pooled **0.564**; macro 0.639 single-pair artifact (≥2-pair 0.567); 6B ΔB−A pooled **−0.027**; B3 **0.500** | frozen onset-aligned transfer (6A) / horizon-trained (6B), matched fast/slow pairs at identical cue-elapsed time, run 3 | 110 pairs, 24 subs (≤6 informative B2, ≤2 B3) | ≥2-pair macro [0.481,0.655]; cluster-50k CIs span chance; B3 [0.487,0.521] | **no established** speech-proximity signal; horizon training no help | underpowered; cue inside 99 % of eval windows (cue-ERP confound) |
| **Continuous replay**: recall **1.0–7.5 %** at ≤2 FA/min; 14/24 zero-hit; ~71 ms simulated warning | frozen OOF thresholds (run1↔run2) applied to held-out run 3; EMA + 1.5 s refractory | 480 onsets, 24 subs | 4ch@2.0 recall [0.017,0.083]; FA/elig-min [1.20,2.18] | **not a usable** early-warning detector | signal origin (neural vs EMG/cue) unresolved; production-region pauses not confirmed silence |

**Discrepancies before→after this audit:** 6A macro "0.639 excludes 0.5" → single-pair artifact (pooled 0.564 unchanged); 6B "−0.108 horizon hurts" → pooled −0.027, no effect; "sub-16 EMG/clipping" → sub-13≫sub-16 jumps, no clipping; latency "86 ms" → 71 ms; fallback "0.34" → 0.258; within/LOSO 0.713/0.503 → 0.722/0.520; Strategy-C "D≫C" → C≈D. **No primary conclusion changed** — all five rows above are unchanged in direction. **Unresolved blockers:** none (all caches verified; all flagged stale files regenerated). Residual limitations are scientific (underpowered matched tests, unverifiable onsets, cue confound), not data-integrity.

## Interpretation discipline (held throughout)
Cue-occurrence AUROC 1.0 shows the task is temporally confounded; it does NOT prove the
classifier learned only cue timing. A CI spanning 0 means not-distinguishable, not
equivalent. Above-chance (even 0.75 with calibration) does NOT establish neural intent.
Poor LOSO does NOT doom all approaches — calibration recovered it.

## Bottom line (phases 1–6B)
Within a participant the −500→0 ms window is separable above chance (4ch AUROC 0.722), but this is
**cue-timing-confounded** and **does not generalize across people (LOSO ≈ chance ≈ 0.52)**.
**Personalized calibration (~20–40 trials) recovers within-participant performance** (D−A +0.17);
training-from-scratch (D) and population+adapt (C) are **comparable** (C−D ≈ −0.02 to −0.03; the earlier
"scratch strictly best / pretraining hurts" was a stale-cache artifact). As a **continuous early-warning
detector the system is not usable** (1–7.5 % recall at ≤2 FA/min, 14/24 zero-hit, ~70–90 ms simulated
warning). Under cue-matched conditions (Phase 6A) there is **no established** speech-proximity signal
(pooled concordance 0.564 ≈ chance; the apparent macro 0.639 was a single-pair-participant artifact that
vanishes with ≥2-pair clustering); **horizon-specific training (Phase 6B) does not improve it** (pooled
ΔB−A −0.027). A one-time **feature-cache bug** (sub-16/25, stale partial-download extraction) was
found and fixed, downstream re-run; it changed individual numbers but **no primary conclusion**. **None of
this is evidence of neural speech-intent detection from 2–4 EEG channels.**
