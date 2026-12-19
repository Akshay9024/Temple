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
artifact visible → causal filtering mandatory. In **sub-01** the cue→speech RT is narrow
(median 491 ms, max 714 ms) → **in sub-01 a cue-only timer predicts the −500→0 ms window almost
perfectly** ("87.2 %-style" cue-timing effect). This is one participant's statistic: across sub-02..25 the run-3
median RT is 642 ms (IQR 520–756 ms) and per-participant medians span 385–806 ms (§9). See `spell_psd.png`,
`spell_onset_trials.png`.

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
Full metrics at thr 0.5 (EEG-4ch, **per-participant means**, `phase4b_partA.py`): within (n=25) acc 0.687,
bacc 0.671, sens 0.621, spec 0.721, F1 0.577; LOSO (n=24) acc 0.534, bacc 0.522, sens 0.487, spec 0.558, F1 0.388.
(Pooled-OOF within F1 is 0.574, `phase4_analyze.py`; the two aggregation conventions are not interchangeable.)

## 3. Fixed-cue control (holds cue-elapsed time constant)
Window [cue−250, cue+250), decision at cue+250 ms; trials with RT≤250 ms excluded (speech already begun at the
decision point). The soon/later label **differs by phase**: sub-01-only Phase 3 uses soon = **RT<0.5**
(`spell_phase3.py`: `int(rt < 0.5)`); the 25-participant Phase 4 uses soon = **RT<0.75** (`phase4_extract.py`:
`label=int(rt < 0.75)`). (Phase 1's pre-cue label is different again, §4.) Within sub-01 the Phase-3 EEG signal
fell to ~chance; across participants (Phase 4) the fixed-cue task is ~chance for every montage (§5). Because
cue-elapsed time is held constant, a cue-timing shortcut is unavailable here; the drop to ~chance is **consistent
with** a contribution of cue timing to the Phase-2 separability, but the two tasks differ in label, window and
sample, so this does not by itself isolate that contribution.

## 4. Verification of the exploratory sub-01 result (Phase-1 "0.976")
Held-out run-3 soon/later (**soon = RT ≤ 0.5 s**, `spell_verify.py`: `int(rt <= SOON)`, SOON=0.5) from the 1.0 s of
pre-cue EEG [cue−1.0, cue) gave AUROC 0.976 on a single 20-trial run (14 soon / 6 later; a trial-level bootstrap
interval is roughly [0.89, 1.00]), but inner-CV was 0.59 and LORO ranged 0.65–0.98 — **consistent with
small-sample optimism**, which these data cannot separate from a real effect. The checks that were run found **no
evidence of leakage** (features invariant to post-cue samples on the tested segment, feature–label rows aligned,
within-run permutation p = 0.001, which is the floor of a 1000-permutation test); passing them does not prove the
absence of leakage. EOG-only (0.55) and sentence-history (0.48) baselines scored lower, but on the same 20 trials
(6 in the minority class), so they **do not exclude** those explanations; a preparation-duration baseline scored
0.73, so a **preparation-timing confound is plausible and not excluded**. Continuous RT regression failed (MAE ≥
median baseline, Spearman n.s.). `verify_run3_predictions.csv`.

## 5. Multi-participant validation (Phase 4, 25 participants)
- **Within-participant** EEG-4ch **0.722** (n=25; **0.724** on the n=24 matched cohort excluding sub-01);
  **cross-participant LOSO 0.520 [0.475,0.562] (n=24)** (bacc 0.522, F1 0.388). **within−cross paired (n=24) =
  +0.204 [+0.152,+0.263]**. (Corrected caches §10.2(1); stale: within 0.713 for n=25 / 0.714 for n=24, LOSO 0.503,
  paired +0.212.)
- EOG: within 0.739, LOSO 0.606. Paired (within): 4ch−2ch +0.081 [0.056,0.107];
  EEG−EOG −0.016 [−0.056,+0.020] (tied); EEG+EOG−EOG +0.056 [0.037,0.077].
- **Cross-participant (LOSO), all four montages + paired contrasts** (`phase4_analyze.py`): EOG
  **0.606 [0.537,0.682]**, EEG+EOG **0.631 [0.577,0.691]**, 2ch 0.545 [0.505,0.583], 4ch 0.520 [0.475,0.562].
  Paired participant-bootstrap (identical 24 folds): **EOG−4ch +0.086 [+0.021,+0.148]**, EOG−2ch +0.061
  [−0.027,+0.154], EEG+EOG−EOG +0.025 [−0.006,+0.057], 4ch−2ch −0.025 [−0.082,+0.028]. Reading: the
  **EOG-containing montages have the highest cross-participant *predictive* performance** (EEG+EOG 0.631 and EOG
  0.606; the EOG−4ch interval excludes 0), but EOG is **not distinguishable from 2ch**, 2ch itself is marginally above chance,
  and adding EEG to EOG adds nothing detectable — and the within-subject 4ch>2ch advantage does **not** survive
  across people. This ranks **predictive channel performance**; it does **not** establish that the signal's
  physiological **origin** is ocular, nor that scalp EEG carries none. Practical implication (unchanged): keep
  mandatory EOG/EMG audit channels and require EEG-after-artifact-regression to beat the witness-only (EOG)
  baseline before any neural-intent claim.
- **Fixed-cue (Phase 4, soon = RT<0.75)** within-participant ≈ chance for all montages (EEG 0.498, EOG 0.484,
  corrected-prep 0.435); fixed-cue LOSO 0.513 [0.469,0.555] (n=22; sub-05 and sub-21 are single-class and excluded).
- **Feature heterogeneity across participants** (slow-amplitude ~4× [4.2–16.7], median-RT ~2× [417–837 ms]). **[Phase 6A.2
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
  ExpA 4ch pooled 0.564→0.559). `phase6a1_dq_channels.csv`, `phase6a2_saturation.csv`. Across the 24 LOSO
  participants none of these heterogeneity measures (slow amplitude, feature variance, log-μ, log-β, median RT) and
  not the within-participant AUROC correlates appreciably with that participant's 4ch LOSO AUROC (Pearson r from
  −0.12 to +0.08, pairwise-finite n=24; exploratory, 6 uncorrected correlations, so a modest association is not excluded).

## 6. Calibration efficiency (Phase 4B) — primary new result
Target = Phase-2 task. Strategies on unseen participant: A zero-cal population,
B per-participant normalization **without class labels** (z-scoring with the target's calibration-window statistics;
the windows themselves are the *event-selected* calibration windows — onset-aligned positives plus fixation/
anticipation negatives — so B uses no labels in the normalization (labels only gate the budget, requiring both
classes present) but is **not** a label-free continuous-stream normalization and inherits the event-selection
design), C population+adapt (L2 toward population),
D personalized-from-scratch. 4ch, chronological budgets {0,5,10,20,40 trials}.

**4ch learning curve (mean AUROC; corrected caches §10.2(1), class-weighted C, fixed λ=0.1):** A 0.519
(flat, ~chance) · B ~0.57 · C 0.611→0.731 · **D 0.610→0.758**. Paired (b=20): B−A +0.048 [0.008,0.083],
C−A +0.156 [0.090,0.228], D−A +0.173 [0.108,0.244], **C−D −0.017 [−0.049,+0.010]**. Montage C(b40): 4ch
0.731, 2ch 0.675, EOG 0.736. Calibration duration: 20 trials ≈ 11.3 min, 40 ≈ 22.7 min. `calib_curves.png`,
`calib_results.csv`. **[Phase 6A.2 correction]** on the stale caches C−D read −0.071, which had been read as
"population pretraining hurts". On corrected caches C trails D in mean AUROC at every budget ≥10 trials (b10
−0.011; b20 **−0.017 [−0.049,+0.010]**; b40 **−0.028 [−0.058,−0.003]**; C>D in 12/24 participants at b20 and
8/24 at b40). The b20 interval includes 0 and the b40 interval does not, so the gap is small and its size is
uncertain. Because λ was clamped at the grid floor and C's adaptation loss shrinks toward the population weights
with a different effective strength than D's L2 (§10.1(4)), the gap **cannot be attributed to population
pretraining itself**, and the earlier "pretraining hurts" reading is not supported.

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

**Answer:** limited per-participant calibration (≈20–40 trials, one session) raised held-out run-3 AUROC well
above the zero-calibration population model on this cohort (4ch D−A +0.173 at 20 trials, +0.240 at 40).
Personalized-from-scratch (D) was at least as good as population+adapt (C) at every budget ≥10 trials, by a
small and uncertain margin (above); these data neither show a benefit of population pretraining nor isolate why
none appeared, and the earlier "scratch strictly best / pretraining hurts" reading does not survive the cache
fix. EEG and EOG both gain — by 20 trials the two gains are not distinguishable, and by 40 the 4ch gain is the
larger (above); 4ch exceeds 2ch within-participant (+0.081 [0.056,0.107], §5). (On the cue-confounded task.)
**[Phase 6A.1 — §10.1(4)]**
the original Strategy C also used a leaky global λ (run-3 of sub-02..09); both the leak and an unweighted loss
are now fixed in `phase4b_calib.py`.

## 7. Phase 4C audit (reconciliations + a genuine fix) — corrected caches (§10.2(1))
- within(matched pool, n=24; excl sub-01)=**0.724**, cross LOSO(all runs)=0.520, Strategy-A(run3 only)=0.519 → paired
  **+0.204** reconciled. LOSO vs Strategy-A differ by test set (all runs vs run 3). (Stale caches read within
  0.714 / LOSO 0.503 / Strategy-A 0.478 / paired +0.212. The cache fix moved these by +0.010 / +0.017 / **+0.041**
  / −0.008 respectively; the zero-calibration Strategy-A value moved most, and the reason was not isolated here.)
- **Genuine bug fixed:** Strategy-C adaptation used an *unweighted* loss (population LR is
  class-balanced) → sensitivity collapsed. **Class-weighted** adaptation restores it: b40 **bacc 0.674,
  sens 0.642** (vs unweighted sens 0.306), AUROC unchanged (0.731).
- Random-20 (both runs) **0.729** > chronological-20 (run-1 only) **0.692**, paired +0.037 [0.013,0.065]
  → **compatible with** a cross-run-diversity contribution to the 20→40 gain, but the two selections also differ
  in recency and ordering, so this comparison does not isolate it.
- **Cue-timer (480 events) reconciled:** personalized (cue+max(0,medRT−250 ms)) 451 success / 10 early /
  19 late; fixed (cue+250 ms) 359 / 121 / 0. Personalized anticipates 94 % of events ~217 ms early.

## 8. Phase 5 — continuous pseudo-online replay (held-out run 3, 24 participants) — **SUPERSEDED by §9/§9B**
*Historical: pre-cache-fix, test-set threshold sweep. Kept for the method description and the latency benchmark only;
do not quote its sensitivity/FA figures as results.*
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

**Answer (historical).** The Phase-5 sweep already showed that the isolated-window AUROCs (4ch 0.72 / EOG 0.74 /
EEG+EOG 0.80; §2) do not translate to continuous operation. The authoritative continuous-replay result is §9
(4ch at the 2 FA/min target: 22/480 onsets detected, 8/480 with ≥100 ms simulated warning, achieved 1.675 FA/min,
14/24 participants with zero hits). Window-classification AUROC ≠ deployable event detection.

## 9. Phase 5B — continuous-replay validation audit (proper frozen thresholds)
Fixes Phase 5's operating-point caveat: thresholds are selected on **out-of-fold calibration
streams** (run1→run2 and run2→run1, preprocessing fit within each fold) maximizing event
sensitivity subject to FA/min ≤ {0.5,1,2}, then **frozen** and applied to run 3. EMA/refractory
unchanged. Includes a disabled-detector reference.

- **Part 1 reconciled on unrounded scoring timestamps** (`phase5b_part1.py`; 480 onsets, 24 participants). The scored
  span starts at **5.5 s** (5 s warm-up **plus the initial 500 ms window**) and ends at the **actual final streamed
  window-end timestamp** (hop = 51 samples = 24.9 ms; e.g. sub-25 ends at 701.645 s of a 701.669 s recording).
  Closure of the 280.211 min run-3 recording: pre-scoring 2.200 (24 × 5.5 s) + tail after the final scored
  timestamp 0.006 + scored span 278.006; **scored span = positive windows 4.000 + production region 177.271 +
  P0 eligible negative 96.734**. (The earlier "warm-up 2.0 + eligible 96.8" omitted the 0.5 s initial windows
  [0.2 min] and summed per-participant values rounded to 0.01.) **[audit correction — see §9B]** the 177.3 is
  the overt-speech *production region* (repetition **+ paced syllabification**), not vocalization; annotated
  spoken tokens are only **118.4 min** (58.9 min are inter-token pauses).
- **Fixation accounting — three different quantities.** (i) **Full-recording annotation 16.02 min** (480
  annotated fixations ≈ 2.0 s each). (ii) **Scored-span (post-warm-up) fixation 15.215 min**; the earlier 15.1 came
  from summing per-participant values rounded to 0.01 (0.63 × 24 = 15.12), a rounding artifact. (iii) **P2 eligible
  fixation 15.215 min** — identical to (ii), since fixation overlaps neither the positive windows nor annotated
  spoken tokens. The first-draft 11.3 min used a hardcoded 1.5 s guess.
- **Overlapping durations vs mutually-exclusive exposure; cohort RT.** The per-type unions over the scored span —
  fixation 15.215 / listening 37.111 / preparation (cue→onset) 5.165 min — **overlap** the positive window and are
  not a partition of the 96.734 min. The cue→onset interval is the participant's RT: across the 480 run-3 trials
  the **cohort median RT is 642 ms** (mean 646, IQR 520–756 ms; per-participant medians 385–806 ms; 20 % of trials
  have RT < 0.5 s). The 0.49 s figure used in an earlier draft was **sub-01's** median and is not a cohort
  statistic. Consequently only about three quarters of preparation time lies inside the positive window:
  **3.866 of 5.165 min is overlapped, and 1.299 min (Σ max(0, RT − 0.5 s)) is exclusively eligible**. The
  **mutually-exclusive** P2 accounting (positive windows and spoken tokens ±100 ms removed first, then assigned in
  priority order fixation > listening > reading-gap > preparation > production-pause > other) gives
  fixation 15.2 / listening 37.1 / reading-gap 27.2 / **preparation 1.3** / production-pause 36.2 / other 15.6
  = **132.609 min**, versus **96.734 min under P0** (which removes the whole production region;
  `phase5b_audit_rescore.csv`).
- **Part 3 — frozen thresholds on run 3 (held-out; corrected caches §10.2(1)):**
  Aggregate rates are pooled FA ÷ pooled exposure; P0 exposure 96.734 min, P2 exposure 132.609 min (above).
  | model | target FA/min | hits/480 (recall) | achieved FA/min, P0 | achieved FA/min, P2 | eligible-neg precision P0 → P2 |
  |---|---|---|---|---|---|
  | 4ch scratch | 0.5 | 5 (0.010) | 0.35 | 0.27 | 0.128 → 0.122 |
  | 4ch scratch | 1.0 | 10 (0.021) | 0.64 | 0.57 | 0.139 → 0.118 |
  | 4ch scratch | 2.0 | **22 (0.046)** | **1.675** | 1.55 | 0.120 → 0.097 |
  | EOG-only | 0.5 | 7 (0.015) | 0.78 | 0.80 | 0.085 → 0.062 |
  | EOG-only | 1.0 | 19 (0.040) | 1.11 | 1.23 | 0.151 → 0.104 |
  | EOG-only | 2.0 | 36 (0.075) | 2.17 | 2.34 | 0.146 → 0.104 |

  The OOF-selected thresholds do **not** land on their targets on run 3, and the two models miss in opposite
  directions: the **4-channel aggregate FA rate undershoots all three targets** (0.35 < 0.5, 0.64 < 1.0,
  1.675 < 2.0 under P0; 0.27 / 0.57 / 1.55 under P2) while the **EOG aggregate overshoots all three** (0.78 > 0.5,
  1.11 > 1.0, 2.17 > 2.0 under P0; 0.80 / 1.23 / 2.34 under P2). The two models are therefore **not at matched
  operating points** and their recalls are not directly comparable. 4ch recall spans 1.0–4.6 % over its three
  targets and EOG 1.5–7.5 % over its three. Eligible-negative precision is **8.5–15.1 % under P0** (4ch
  12.0–13.9 %, EOG 8.5–15.1 %) and **6.2–12.2 % under P2** (4ch 9.7–12.2 %, EOG 6.2–10.4 %). (Stale caches read
  recall 0.013 / 0.027 / 0.052 for 4ch@0.5/1.0/2.0 and 0.067 for EOG@2.0; the cache fix lowers 4ch — sub-16 dropped
  from 6 stale-cache hits to 1 — and raises EOG@2.0 to 0.075.)
- **Part 4 — counts (4ch, target 2 FA/min):** 480 onsets → **22 hits / 458 misses**;
  hits ≥50 ms=14, ≥100 ms=8, ≥200 ms=3, ≥300 ms=2; **14/24 participants get zero hits**.
  Pooled hit-level warning median 71 ms (IQR 88); participant median-of-medians 67 ms.
- **Part 4b — participant-level joint operational success** (`phase5b_audit.py report`; descriptive, thresholds
  unchanged, 24 participants). A participant "meets budget" if its own FA/elig-min ≤ the target (zero-alarm
  participants count); "+detect" additionally requires ≥1 hit; "+warn100" additionally requires ≥1 hit with a
  simulated warning ≥100 ms. Hits and warnings are policy-independent; only the FA denominator differs.

  | model | target | P0 budget | P0 +detect | P0 +warn100 | P2 budget | P2 +detect | P2 +warn100 |
  |---|---|---|---|---|---|---|---|
  | 4ch | 0.5 | 19 | 0 | 0 | 19 | 0 | 0 |
  | 4ch | 1.0 | 18 | 2 | 1 | 18 | 2 | 1 |
  | **4ch** | **2.0** | **13** | **3** | **1** | 17 | 6 | **3** |
  | EOG | 0.5 | 11 | 0 | 0 | 10 | 0 | 0 |
  | EOG | 1.0 | 15 | 1 | 0 | 11 | 0 | 0 |
  | EOG | 2.0 | 11 | 5 | 2 | 10 | 3 | 2 |

  At 4ch@2.0 under P0 only **13/24** participants meet their FA budget, **3/24** meet it *and* detect at least one
  onset, and **1/24** meets it and also gives a ≥100 ms warning (**3/24** under P2, where the larger denominator
  admits more participants). Participants per cell are few and each rate rests on ≈4 min of eligible exposure, so
  these counts are descriptive only and the P0/P2 difference is a denominator effect, not a performance change.
- **Part 5 — FA by period, 4ch@2.0 (P2 categories).** Each rate is that category's FAs ÷ its own
  mutually-exclusive exposure: fixation 25 / 15.2 min = **1.64**/min; listening 63 / 37.1 = **1.70**;
  reading-gap 33 / 27.2 = 1.21; preparation 2 / 1.3 = 1.54; production-task-pause 48 / 36.2 = 1.33; other
  34 / 15.6 = **2.18**; **P2 total 205 / 132.6 = 1.55/min**. The 1.675/min headline is the **P0** total
  (162 FA / 96.734 min) and must not be paired with these P2 categories. Unmatched alarms (not matched to a
  positive window) = 1.82 per total recording minute.
- **Part 6 — latency/causality:** computation 1.93 ms/update (p95 2.46, p99 4.49); causality
  verified (window ends ≤ decision time; streaming feats == training feats, Δ=0); annotations used
  only for offline scoring. **[audit correction — see §9B(4)]** the warning is a **simulated
  algorithmic** quantity: alarms are timestamped by window-end time (`E/sf`) in the offline replay.
  EMA (~58 ms) and causal filtering shape that decision timestamp; real-world acquisition, actual
  computation, and output-delivery latencies are unmeasured here (compute is separately benchmarked
  at ~1.9 ms/update). No physiological-lead claim is made — neither ~zero nor warning-plus-delays.

**Primary replay headline (4-channel, 2 FA/min target, frozen OOF thresholds, held-out run 3):** **22/480
onsets detected (4.6 %)**, **8/480 (1.7 %) with ≥100 ms simulated warning**, at an **achieved 1.675 FA/min** (P0
aggregate; 1.55 under P2), with **14/24 participants having zero hits**; simulated algorithmic warning, pooled
median 71 ms (IQR 88). EOG-only is reported separately — at its own 2 FA/min target it detects 36/480 (7.5 %) but
overshoots to 2.17 FA/min (P0). At these operating points the calibrated window-classifier is **not** a useful
continuous early-warning detector. (A Cz/C3 two-channel replay under the identical protocol is in §9C.)

## 9B. Phase 5B scoring audit (external-review verification; `phase5b_audit.py`)
Frozen alarms regenerated deterministically on run 3 at the stored thresholds and **re-scored**;
original P0 counts reproduced **bit-exact** (144/144 rows). Prior outputs preserved; only confirmed
implementation errors fixed minimally. (`phase5b_audit_rescore.csv`, `phase5b_audit_warns.csv`,
`phase5b_part1_corrected.csv`)

**(1) Timing masks — the 5 reference measurements recomputed on unrounded annotation values (sub-02–25, run 3):**
first-rep-word→trial_end 177.27 · annotated spoken tokens (repetition+syllabification) 118.36 ·
last-listening-end→cue 27.36 · cue→onset 5.17 · fixation 16.02 min (these are per-type totals, not a partition;
cue→onset and the positive window overlap). Root causes: the `speech` mask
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
| model | target | hits/480 | recall [95% CI] | P0 FA/elig-min [CI] (96.734 min) | P2 FA/elig-min [CI] (132.609 min) | prec_elig P0→P2 | prec_all |
|---|---|---|---|---|---|---|---|
| 4ch | 0.5 | 5 | 0.010 [0.000,0.031] | 0.35 [0.21,0.51] | 0.27 [0.14,0.42] | 0.128→0.122 | 0.043 |
| 4ch | 1.0 | 10 | 0.021 [0.000,0.052] | 0.64 [0.41,0.90] | 0.57 [0.37,0.77] | 0.139→0.118 | 0.045 |
| 4ch | 2.0 | 22 | 0.046 [0.017,0.083] | 1.675 [1.20,2.18] | 1.55 [1.14,1.96] | 0.120→0.097 | 0.041 |
| EOG | 0.5 | 7 | 0.015 [0.000,0.031] | 0.78 [0.50,1.11] | 0.80 [0.53,1.10] | 0.085→0.062 | 0.019 |
| EOG | 1.0 | 19 | 0.040 [0.013,0.071] | 1.11 [0.75,1.49] | 1.23 [0.89,1.59] | 0.151→0.104 | 0.033 |
| EOG | 2.0 | 36 | 0.075 [0.040,0.115] | 2.17 [1.71,2.61] | 2.34 [1.87,2.79] | 0.146→0.104 | 0.035 |

Recall and hit counts are **policy-independent** (exclusion masks don't affect hit matching; the recall CI endpoints
differ by ≤0.003 between the P0 and P2 report runs only through bootstrap resampling; P0 intervals shown). The
4ch aggregate FA rate is **below** every target and the EOG rate **above** every target (§9 Part 3), so the two
models are not at matched operating points. Under P2, 48 extra 4ch@2.0 alarms fall in production-region
**task pauses** (1.33/min there, vs 1.64 fixation / 1.70 listening / 1.21 reading-gap / 2.18 other) — i.e. firing
in production-region pauses is of the same order as in the other eligible periods; no claim is made about
speech-time locking (alarms in annotated speech are excluded by construction, not measured). All-emitted-alarm
precision is 1.9–4.5 % (most alarms land during speech/task). **Scoring-mask discrepancies corrected:** the implemented P0 `fix` interval was the hardcoded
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

**Does any conclusion change? No** (the cache fix in §10.2 shifts individual numbers but not the direction of the
conclusions). 4ch@2.0: 22/480 detected, 8/480 with ≥100 ms warning, 1.675 FA/min (P0), 14/24 zero-hit; eligible-
negative precision is lower under the P2 mask for every row (§9 Part 3). Interpretive errors corrected (177 min ≠ vocalization;
physiological-lead claims withdrawn; true OOF fallback 5/24 not 8/24; "not speech-locked" withdrawn) and one
real bug fixed (fixation 1.5 s→2.0 s, affects only FA categorization, not recall/total-FA). **Outstanding
limitations:** no participant audio → onset labels unverifiable; pre-onset signal origin (neural intent vs
preparatory EMG / cue timing) unresolved; production-region pauses are not confirmed silence, so P2's
"eligible negatives" there are a strict but imperfect proxy.

## 9C. Phase 5B extension — personalized Cz/C3 two-channel replay (`phase5b_run.py 2ch`, `phase5b_audit.py rescore|report 2ch`)
The §9 methodology applied **unchanged** to the Cz/C3 montage (cached features f8–f23): sub-02…25 (24 participants),
calibration = runs 1+2 (b40, class-balanced L2 logistic regression, fixed C = 0.1), thresholds chosen on the
out-of-fold run1↔run2 streams over the same grid (0.30–0.98) to maximize event sensitivity subject to FA/min ≤
{0.5, 1, 2}, then frozen on held-out run 3; EMA α = 0.3, 1.5 s refractory; P0/P2 scoring policies of §9B. Only the
feature subset differs; nothing was tuned on run 3. This is a **post-hoc, exploratory extension**.

**Reference reproduced first.** The 4-channel pipeline was re-run end-to-end in the same job (OOF thresholds →
run-3 evaluation → P0/P2 rescore). All 72 rows (24 participants × 3 targets) reproduce the stored results:
thresholds, hits, total FA, achieved FA/min, precision, all 37 hit-level warnings and every P0/P2 count and exposure
are identical (0 difference over 25 columns); 22/480, 8/480 ≥100 ms, 1.675 FA/min and 14/24 zero-hit are reproduced,
as are the OOF-infeasible (θ = 0.98 fallback) counts of §9B(3) (5/24 at 0.5, 1/24 at 1.0, 0 at 2.0). One cosmetic
exception: in the stored legacy `phase5b_results.csv`, 2 of the 72 rows (sub-06 and sub-20 at 2.0) place one false
alarm in "other" where the current listening mask places it in "listening" — consistent with the pre-fix listening
endpoint noted in §10.3(6); totals are unaffected and no headline uses those two columns. The 8 existing result
files are byte-identical after this extension; new outputs are the separate `phase5b_2ch_results.csv`,
`phase5b_2ch_rescore.csv` and `phase5b_2ch_warns.csv`.

| model | target | hits/480 (recall) | ≥100 ms warning /480 | achieved FA/min P0 / P2 | all-emitted precision | eligible-neg precision P0 → P2 | pooled median warning, ms (IQR) | zero-hit (of 24) |
|---|---|---|---|---|---|---|---|---|
| 4ch | 0.5 | 5 (0.010) | 0 | 0.35 / 0.27 | 0.043 | 0.128 → 0.122 | 52 (30) | 23 |
| 4ch | 1.0 | 10 (0.021) | 3 | 0.64 / 0.57 | 0.045 | 0.139 → 0.118 | 62 (75) | 21 |
| 4ch | 2.0 | 22 (0.046) | 8 | 1.675 / 1.55 | 0.041 | 0.120 → 0.097 | 71 (88) | 14 |
| 2ch Cz/C3 | 0.5 | 3 (0.006) | 2 | 0.32 / 0.30 | 0.025 | 0.088 → 0.070 | 145 (177) | 21 |
| 2ch Cz/C3 | 1.0 | 5 (0.010) | 2 | 0.78 / 0.72 | 0.019 | 0.062 → 0.050 | 71 (135) | 21 |
| 2ch Cz/C3 | 2.0 | 10 (0.021) | 3 | 1.50 / 1.43 | 0.019 | 0.065 → 0.050 | 61 (86) | 19 |

2ch recall 95 % intervals (participant bootstrap): 0.5 [0.000,0.013], 1.0 [0.000,0.023], 2.0 [0.004,0.042]; 2ch FA/elig-min
at 2.0: P0 1.50 [1.05,2.00], P2 1.43 [0.98,1.89] (4ch intervals in §9B(2)).

**Paired 2ch − 4ch** (`phase5b_audit.py report 2ch`): 50,000 participant-cluster resamples (seed 0), the same resamples
for both montages, targets and metrics; pooled ratio-of-sums statistics; 95 % percentile intervals.

| 2ch − 4ch | target 0.5 | target 1.0 | target 2.0 |
|---|---|---|---|
| event recall | −0.004 [−0.025,+0.008] | −0.010 [−0.035,+0.008] | **−0.025 [−0.050,−0.004]** |
| all-emitted precision | −0.018 [−0.079,+0.041] | −0.026 [−0.072,+0.018] | **−0.022 [−0.045,−0.004]** |
| ≥100 ms warning recall | +0.004 [+0.000,+0.010] | −0.002 [−0.008,+0.004] | **−0.010 [−0.021,−0.002]** |
| median simulated warning, ms | +92.6 [−18.0,+335.6]† | +8.6 [−18.0,+257.6]† | −10.1 [−50.2,+31.0] |
| achieved FA/min, P0 | −0.03 [−0.24,+0.20] | +0.13 [−0.24,+0.55] | −0.18 [−0.59,+0.25] |
| achieved FA/min, P2 | +0.03 [−0.16,+0.25] | +0.15 [−0.19,+0.53] | −0.12 [−0.53,+0.29] |
| zero-hit participants | −2 [−5,0] | 0 [−3,+3] | **+5 [+1,+9]** |

† only 63.8 % (0.5) and 93.1 % (1.0) of resamples define a median for both montages; at 0.5 all five 4ch hits come from
sub-04, so that median's own interval is degenerate ([52,52]), not precise.

**Interpretation (exploratory, qualified).**
- **Direction vs. evidence.** The 2ch montage has nominally lower recall at all three targets, but only the 2.0 target's
  intervals exclude 0 (recall, all-emitted precision, ≥100 ms recall and zero-hit count — four metrics that all derive from
  the same hit counts and are not independent); at 0.5 and 1.0 every interval includes 0 (at 0.5 the ≥100 ms and zero-hit
  intervals have an end-point exactly at 0). The table is 21 paired intervals with **no multiplicity adjustment**.
- **Operating points are not matched.** Both montages undershoot all three targets in aggregate (2ch 0.32 / 0.78 / 1.50,
  4ch 0.35 / 0.64 / 1.675 FA/min, P0) and all six paired FA/min intervals include 0, so the FA rates are not
  distinguishable in this sample, yet the OOF-selected thresholds do not yield equal realized operating points. The recall
  gap therefore cannot be attributed to channel information alone; a matched-FA comparison was **not run**.
- **Concentration.** At 2.0 the 4ch hits come from 10 participants (sub-04 8/22) and the 2ch hits from 5 (sub-04 3/10,
  sub-05 3/10); 5 (4ch) vs 2 (2ch) participants produce any ≥100 ms warning. Median-warning contrasts rest on 3–22 hits.
- **Calibration stage.** OOF-infeasible participants: 2ch 2/24, 1/24, 0/24 vs 4ch 5/24, 1/24, 0/24 (targets 0.5/1/2); mean
  OOF sensitivity 0.5 / 1.6 / 2.5 % (2ch) vs 1.25 / 2.3 / 4.2 % (4ch) at mean OOF FA 0.46 / 0.87 / 1.70 vs 0.52 / 0.86 /
  1.77 per min — same participants, so not independent confirmation.
- **Joint success** (budget / +detect / +warn100 of 24; descriptive): 2ch P0 18/3/2, 19/3/2, 17/1/0 and P2 21/3/2,
  18/2/2, 19/3/1 at targets 0.5/1/2 (4ch in §9 Part 4b).
- **Reading.** Under this protocol Cz/C3 does not give a better continuous detector than the four-channel montage, and at
  its own 2 FA/min target (10/480 detected, 3/480 with ≥100 ms warning, 1.50 FA/min, 19/24 zero-hit) it is likewise not a
  usable early-warning detector. The direction matches the within-participant AUROC ordering (4ch−2ch +0.081
  [0.056,0.107], §5), a different protocol; no claim is made about *why* (spatial coverage, FCz/C4 contribution). The
  architecture recommendation is unchanged.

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
*All Phase-6A matched-pair intervals below are **exploratory** and use the same method (`phase6a.py report`): a
50,000-resample **participant-cluster bootstrap** (participants resampled with all of their pairs retained;
every montage and every paired difference is evaluated on the **identical** resamples). "Pooled" = mean over all
pairs; "macro" = mean of per-participant means. Percentile intervals from small K (13–24) are optimistic.*

| horizon (G) | K / pairs (per-participant min/med/max; single-pair) | montage | pooled [95% cluster] | pooled, Bonferroni(18) [99.72%] | macro [95% cluster] |
|---|---|---|---|---|---|
| **250 ms** (>250) | 24 / 110 (1/5/10; 4) | 4ch | 0.564 [0.472,0.656] | [0.426,0.701] | 0.639 [0.543,0.737] |
| | | 2ch | 0.555 [0.471,0.642] | [0.425,0.688] | 0.564 [0.454,0.671] |
| | | EOG | 0.591 [0.495,0.684] | [0.438,0.731] | 0.565 [0.438,0.688] |
| **200 ms** (>300) | 19 / 72 (1/4/8; 2) | 4ch | 0.500 [0.364,0.638] | [0.297,0.707] | 0.494 [0.351,0.638] |
| | | 2ch | 0.583 [0.457,0.718] | [0.391,0.787] | 0.580 [0.423,0.734] |
| | | EOG | 0.556 [0.420,0.676] | [0.348,0.731] | 0.531 [0.382,0.677] |
| **100 ms** (>400) | 13 / 27 (1/2/4; 4) | 4ch | **0.667 [0.517,0.833]** | [0.429,0.917] | 0.654 [0.462,0.846] |
| | | 2ch | **0.667 [0.524,0.826]** | [0.450,0.913] | 0.667 [0.462,0.846] |
| | | EOG | 0.630 [0.458,0.792] | [0.348,0.870] | 0.609 [0.397,0.808] |

**Paired montage differences** (identical resamples; pooled Δ [95%] | macro Δ [95%]) — every one of the 18 intervals
includes 0, so no montage is distinguished from another at any horizon (this is **not** evidence of equivalence):
250 ms 4ch−EOG −0.027 [−0.151,+0.101] | +0.074 [−0.083,+0.249]; 4ch−2ch +0.009 [−0.092,+0.112] | +0.075
[−0.055,+0.224]; 2ch−EOG −0.036 [−0.142,+0.077] | −0.002 [−0.115,+0.127]. 200 ms 4ch−EOG −0.056 [−0.232,+0.123] |
−0.038 [−0.256,+0.184]; 4ch−2ch −0.083 [−0.243,+0.077] | −0.087 [−0.234,+0.063]; 2ch−EOG +0.028 [−0.148,+0.213] |
+0.049 [−0.156,+0.252]. 100 ms 4ch−EOG +0.037 [−0.200,+0.300] | +0.045 [−0.308,+0.391]; 4ch−2ch +0.000
[−0.111,+0.100] | −0.013 [−0.115,+0.077]; 2ch−EOG +0.037 [−0.192,+0.308] | +0.058 [−0.288,+0.404].

**What the 250 ms results show.** The macro 0.639 [0.543,0.737] is **driven by the four single-pair participants**
(sub-10, 11, 22, 25 — each scores 1.0 on its one pair): restricted to participants with **≥2 pairs the 4ch macro is
0.567 [0.481,0.654]** and with **≥3 pairs 0.552 [0.459,0.644]**, both including 0.5. The 4ch **pooled** concordance
0.564 (62/110) has a cluster interval [0.472,0.656] that includes 0.5 (the binomial z ≈ +1.3 treats the 110 pairs as
independent and is optimistic). Pooled did not change with the cache fix.

**What the 100 ms results show — reported alongside, not instead of, the rest.** The pooled 4ch and 2ch intervals
(0.667 [0.517,0.833], 0.667 [0.524,0.826]) exclude 0.5 narrowly, while the macro intervals ([0.462,0.846]) and the
EOG pooled interval ([0.458,0.792]) include it. This rests on **13 participants / 27 pairs** (median 2 pairs each;
4 single-pair participants: sub-02 and sub-17 score 0.0, sub-12 and sub-15 score 1.0 on 4ch). *Leave-one-participant-
out* (`phase6a.py report`) moves the 4ch pooled estimate only within **0.625 (dropping sub-07) – 0.696 (dropping
sub-03)** and 2ch within 0.640 (sub-08) – 0.696 (sub-03), EOG 0.600 (sub-09) – 0.680 (sub-23); macro ranges are
0.625–0.708 (4ch), 0.639–0.722 (2ch), 0.576–0.660 (EOG) — so no single participant drives the point estimate, but the
**intervals** are the fragile part (K=13). Participants with ≥2 pairs (K=9) give pooled 0.696 [0.545,0.870] (4ch) and
0.696 [0.571,0.857] (2ch); the ≥3-pair subset has only K=3 participants and is not reported. 4ch and 2ch are not
distinguishable (pooled Δ +0.000 [−0.111,+0.100]). The 100 ms estimate does not sit on a monotone trend (250 ms 0.564,
200 ms 0.500, 100 ms 0.667) and the participant set differs by horizon.

**Multiplicity and selective-reporting check.** 18 concordance intervals (3 horizons × 3 montages × pooled/macro)
and 18 paired differences are reported. At 95%, **3 of the 18 concordance intervals exclude 0.5** (250 ms 4ch
macro; 100 ms 4ch pooled; 100 ms 2ch pooled); **none exclude it after Bonferroni(18)**, e.g. 100 ms 4ch pooled
[0.429,0.917]. (Roughly 0.9 would be expected at 95% if all 18 were independent nulls; they are not independent —
montages share channels and pairs.) The post-hoc ≥2/≥3-pair subsets add further looks, and a few of those also just
exclude 0.5 (250 ms EOG ≥2 pairs: pooled 0.604 [0.505,0.699], macro 0.628 [0.526,0.731]; 200 ms 2ch ≥3 pairs: macro
0.644 [0.517,0.777]) while most do not. **Conclusion:** these data **do not establish** above-chance matched
discrimination at any horizon or montage; the 100 ms pooled 4ch/2ch values are a **hypothesis-generating**
observation that is neither supported by the macro statistic nor robust to multiplicity, and no horizon or montage
claim should be built on them. A CI spanning 0.5 is not proof of no information (pooled + macro + ≥2/≥3-pair
reported; counts in `phase6a_expA_pairs.csv`).

**Experiment B — cue-preserving RT-shuffle, DESCRIPTIVE** (4ch@2.0 frozen alarms; cue times, alarm sequence &
refractory fixed; RTs shuffled within participant; 10,000 iters, seed 20240617). 480 onsets, 531 alarms.
Observed recall **0.0458** (22/480); ≥100 ms **0.0167** (8).
- RAW null (full 500 ms windows): recall **0.0417 [0.0292,0.0542]**; ≥100 ms **0.0214** (97.5 %=0.0312).
  Descriptive fraction of iterations ≥ observed = 0.302 (**not** an inferential p-value — the null is not exchangeable).
- CAPPED null (window ends at the real onset): recall **0.0261 (97.5 %=0.0354)**; ≥100 ms **0.0153 (97.5 %=0.0229)**.
- **Unequal opportunity:** capping shortens the mean eligible window to **438 ms** (vs 500 ms) and removes many null
  detections — so capped vs observed is **not** equal-opportunity either. The 438 ms is a mean over **non-empty
  windows only** (averaged unweighted across participants); including the 0.25 % empty windows as 0 ms would give
  ≈437 ms (approximate: per-participant weights are not stored). 52.8 % and 0.25 % are shares of **all** shuffled windows.
  **Contamination of the raw null — denominator = its 200,171 raw-null *detections*** (≈20.0 per iteration, summed
  over 10,000 iterations × participants), **not** all shuffled windows: **65.0 % of those detections** (130,033)
  come from a shuffled window that ends *after the real onset* at that trial slot, and **37.4 %** (74,923) have
  their nearest preceding alarm at/after the real onset. Both nulls are reported **descriptively**; no significance is claimed. (Observed overall 0.0458 exceeds the
  capped 97.5 % 0.0354, but observed ≥100 ms 0.0167 is **below** the capped ≥100 ms 97.5 % 0.0229.)
- **Experiment B2/B3 — equal-opportunity matched controls** (`phase6a_expB2_eqop.csv`). All 110 h=250 pairs have
  RT gaps **251.6–486.2 ms (<500)**, so the **B2** slow interval [RT_f−500,RT_f) overlaps the slow trial's own
  [−500,0) positive (110/110) — descriptive only: 104 neither / 4 fast-only / 2 slow-only; **pooled 0.509
  [0.485,0.534]**, macro 0.509 [0.489,0.531] (50k participant-cluster bootstrap, each interval for its own
  statistic). **B3** uses the non-overlapping interval **[RT_f−500, RT_f−250)** (250 ms; the slow B3 window
  **ends ≥500 ms before slow onset**, i.e. entirely before the slow trial's own [−500,0) positive, asserted
  `s3 ≤ onset−0.5`): **108 neither / 1 fast-only / 1 slow-only; pooled 0.500 [0.487,0.514], macro 0.503
  [0.487,0.521]** — the frozen alarm stream fired in 2 of the 220 clean pre-speech intervals (1 fast, 1 slow),
  so this control has almost no informative pairs.

### Phase 6A answers (defensible)
1. **Discrimination after matching cue timing?** **Not established.** Pooled concordance is 0.564 (62/110) with
   a 50k participant-cluster interval [0.472,0.656] that includes 0.5, unchanged by the cache fix; the macro 0.639
   is driven by four single-pair participants and falls to 0.567 [0.481,0.654] (≥2 pairs) / 0.552 [0.459,0.644]
   (≥3 pairs), both including 0.5. At 200 ms pooled concordance is 0.500; at 100 ms the pooled 4ch/2ch intervals
   (0.667 [0.517,0.833] / [0.524,0.826]) narrowly exclude 0.5 but the macro intervals do not, K=13, and none of the
   18 intervals survives Bonferroni(18). The alarm-level equal-opportunity control (B3) is pooled 0.500
   [0.487,0.514] (no alarm in either interval for 108/110 pairs). The analysis is **underpowered**: it neither
   establishes nor excludes a speech-proximity signal.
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
   established signal** (pooled 0.564, cluster interval [0.472,0.656] includes 0.5; the macro 0.639 is driven by
   four single-pair participants, §10.3(2)); no detectable montage difference; (c) *continuous event detection
   (Phase 5/5B)* — 4ch at the 2 FA/min target: 22/480 detected, 8/480 with ≥100 ms simulated warning, achieved
   1.675 FA/min, 14/24 zero-hit; not shown to beat a proper null. **None of the three demonstrates** neural
   intent-to-speak detection from 2–4 EEG channels; none is positioned to **refute** it either — the matched
   analyses are underpowered.

*Measured:* concordances/CIs, observed & null recalls, contamination fractions, per-channel DQ stats.
*Interpretation:* "underpowered / not distinguishable", "consistent with cue-timing structure", "insufficient
to justify 6B". Negative/underpowered findings reported as such; no significance claimed on non-exchangeable nulls.

## 10.1 Phase 6A.1 — methodological corrections & data-quality audit (`phase6a1_dq.py`, `phase4c_nested.py`)
Preserves all prior outputs; corrects confirmed issues minimally.

**(1) Exp B corrected** — see §10 (regenerated numbers there). Added the **capped-null ≥100 ms** result
(0.0153, 97.5 %=0.0229), quantified **unequal opportunity** (capped mean window 438 ms over non-empty windows vs 500 ms; 0.25 % of windows empty)
and **contamination** (of the raw null's 200,171 *detections*: 65.0 % from a shuffled window ending after the real
onset, 37.4 % with the nearest preceding alarm at/after the real onset); both raw & capped nulls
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
so it is **boundary-clamped**; and C's normalized adaptation loss applies a different (stronger) effective L2
shrinkage toward the (poor) population weights than D's C=0.1 toward zero. Measured: nested full-budget
C_nested−D = **−0.028 [−0.058,−0.003]** (C>D in 8/24 participants); b20 calib C−D −0.017 [−0.049,+0.010]
(C>D in 12/24). The sign is consistently D-favouring and the size small, but because the λ grid floor was
binding and the two regularizers are not on the same scale, the gap **cannot be attributed to population
pretraining versus from-scratch training**, and neither "C ≈ D" nor "D > C" is established. Kept descriptively; no
further HPO. `phase4c_nested.csv`.

**(5) Minor fixes.** (a) `ncal_trials` now counts unique (run,trial) pairs — was `trial.nunique()`=20 for all
(run-1/2 share trial numbers); true counts 40, **sub-08/14/20 = 39**; the calibration *set* always used
(run,trial) pairs, so **predictions were unaffected** — logging only (`calib_results.csv` metadata now correct).
(b) Disabled-detector sensitivity now reports **full-cohort FA/min on unchanged total exposure** (4ch@0.5,
corrected caches: **25 FA / 96.734 min = 0.258**; pre-fix it was 26/0.269), **active-only** FA/min (0.327) and
**coverage** (19/24 active) separately. (c) P0/P2 described as alternative scoring policies, not bounds.
(d) Timing/exposure confirmed on unrounded values (total eligible-negative 96.734 min).

**Before → after (what the corrections changed).**
| item | before | after | conclusion changed? |
|---|---|---|---|
| Exp B null | "obs>null p=0.105 / valid null" as near-inferential | descriptive raw+capped nulls + equal-opportunity controls (B2 0.51 overlapping, **B3 0.50 clean**) | no — still not shown to beat a proper null |
| latency (from §9B) | "physiological lead ≈0" / "+170 ms" | simulated algorithmic warning ~71 ms (IQR 88); no lead claim | no |
| threshold fallback | "8/24 (θ≥0.98)" | true OOF-infeasible **5/24**; disable → recall Δ0, FA/min 0.351→0.258 | no |
| sub-16/25 DQ | "data-quality failure / outliers" (6A.1) | **stale-cache artifact** (6A.2); corrected features cohort-normal; clipping not established | no |
| **sub-16/25 feature cache** | stale (partial download; max\|Δ\|~10⁴) | regenerated, numerically identical (≈1e-14); **Ph 5B/6A/4B re-run** | no (numbers shift; see below) |
| Strategy C λ | global leaky λ (run-3 of sub-02..09) | fixed/nested λ=0.1 (grid floor); corrected-cache **C−D = −0.017 [−0.049,+0.010] (b20), −0.028 [−0.058,−0.003] (b40)** | **refined**: small D-favouring gap of uncertain size and not attributable to pretraining (was "D≫C") |
| ncal_trials | `trial.nunique()`=20 | unique (run,trial): 40 (39 for sub-08/14/20); predictions unaffected | no |
| Phase-5B 4ch@2.0 recall | 0.052 (stale cache) | **0.046** (sub-16 6→1 hits) | no |
| Phase-6A 4ch (250 ms) | "macro 0.603" | **pooled 0.564 (unchanged); macro 0.639 is driven by four single-pair participants → ≥2-pair 0.567 [0.481,0.654]** | corrected: **no established signal** |
| Phase-6B 4ch ΔB−A | "macro −0.108 (horizon hurts?)" | **pooled −0.027 [−0.107,+0.043] (cluster-50k); ≥2/≥3-pair macro −0.030/+0.025 (sign flips)** | corrected: **no detectable horizon-training difference** (CI spans 0) |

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

**[Phase 6B.1 correction §10.3(2)]** the macro ΔB−A = −0.108 is **driven by single-pair participants**: the
**pooled** ΔB−A is **−0.027** (B 59/110 vs A 62/110 = 3 pairs; paired-pooled 50k participant-cluster interval
**[−0.107,+0.043]**), and two single-pair participants (sub-11, sub-25, each flipping 1.0→0.0) contribute
**−0.083 of −0.108**. On the 50k cluster bootstrap over participants with **≥2 pairs ΔB−A macro = −0.030
[−0.125,+0.058]** and **≥3 pairs +0.025 [−0.052,+0.101]** (sign flips). Every interval includes 0, so **no
difference between Model A and Model B is detected**; this does not show that none exists. 6 improve / 10 tie /
8 worse. Model B 4ch−EOG macro +0.065 [−0.070,+0.206].

**Scope boundary (cue occurrence vs cue inclusion, from timestamps, §10.3(3)).** The cue is *inside* the window for
**15 %** of Model A training positives but **64 %** of Model B's ([onset−750,−250) straddles the repetition_cue),
while the pre-cue fixation/anticipation negatives are the same for both. A cue-evoked-response contribution to
Model B therefore **cannot be excluded**, and was not tested. On the cue-matched evaluation pairs the cue lies inside
the decision window in **99 %** of windows (fast and slow alike), so cue inclusion does not differ between the two
trials of a pair. Model B's pooled concordance (0.536) is lower than Model A's (0.564), but with the interval
above that difference is not distinguishable from 0, and no mechanism for it was tested. Phase 6B tests only
**shifted-positive vs pre-cue-negative** training; it does **not** test a horizon model trained with
cue-matched/post-cue negatives or a paired ranking loss. (Measured timestamps; no claim about what either model
learned, and no ERP-causation claim.)

**Phase 6B answers.** (1) *Does 250 ms horizon-aligned training improve cue-matched discrimination?* **Not
detected** — pooled ΔB−A = −0.027 [−0.107,+0.043]; the ≥2/≥3-pair macro CIs include 0 and flip sign; the −0.108
macro is driven by single-pair participants. (2) *EEG>EOG under Model B?* Not distinguishable (4ch−EOG +0.065,
CI spans 0). (3) *Sufficient evidence to justify an advance-warning prototype?* **No** — no improvement
detected, no established Model-A signal (pooled 0.564, cluster interval includes 0.5), uncorroborated by the
alarm-level B3 control, and the training windows differ in cue inclusion (scope boundary above). This is
cue-matched *discrimination transfer*, **not** proven continuous detection or neural specificity.

**Assignment-ready conclusions & recommended architecture.** For the assignment's −500→0 ms intent-to-speak
task, the defensible, honest claim is: **within-participant above-chance classification (4ch AUROC 0.722,
EOG 0.739) that is cue-timing-confounded, does not generalize across people (LOSO ≈ chance ≈ 0.52 for 4ch), and
is improved by ~20–40 trials of per-participant calibration (run-3 AUROC 0.692–0.758 vs 0.519 zero-calibration;
D−A +0.173 at 20 trials, +0.240 at 40).** As a *continuous early-warning detector* it is not usable (4ch at the
2 FA/min target: 22/480 detected, 8/480 with ≥100 ms simulated warning, achieved 1.675 FA/min, 14/24 zero-hit; a
few participants carry it). **Recommended architecture (for the write-up):** 4-channel FCz/Cz/C3/C4 (+EOG for
artifact control) at low sampling rate; causal 0.1–40 Hz filtering; slow-potential + μ/β log-power features over a
trailing 500 ms window; a **personalized** class-balanced L2 logistic regression calibrated on ~20–40 of the
user's own trials (training-from-scratch — in these data population+adapt showed no measured advantage, trailing
from-scratch by 0.011–0.028 AUROC at budgets ≥10, confounded as in §10.1(4)); report within-subject AUROC with the
cue-timing confound stated explicitly, and realistic continuous-operation recall/FA rather than isolated-window
accuracy. Deep nets / many-channel montages are not justified by this evidence. Treat any advance-warning
(horizon-trained) detector as **not yet supported** — in Phase 6B the 250 ms variant showed no detectable
improvement in matched discrimination (pooled ΔB−A −0.027 [−0.107,+0.043]).

## 10.3 Phase 6B.1 — final integrity & reporting audit (`phase6a2_integrity.py`, no new scripts)
1. **Caches (p2 AND p5, all 25) re-verified** against current raw (`phase4_extract.py verify` → `verify_log.csv`,
   25 rows, all `ok`, process exit 0): unique keys; the **exact** f0–f39 feature-column set; finite features; valid labels; and the
   **metadata values** compared cached-vs-regenerated — label, cue_occurred, sentence identity (p2); label, rt,
   sentence identity, prep_orig, prep_corr, lastlw_dur (p5) — with the missing-value pattern required to match
   (no metadata cell happens to be missing in any of the 25 caches, so that branch is exercised only by a
   synthetic corruption check, which detected every injected mismatch). Feature max|Δ|≈1e-14 (deterministic
   reproduction, not literal bit-identity). A skip never overwrites a complete record; a genuine failure does, and
   a participant whose p2 or p5 check fails gets `status = "FAIL p2/p5"` (never `ok`); `verify` records the full log
   first and then exits **nonzero** if any participant is not `ok` (validated on in-memory synthetic caches only,
   not on the real caches). The
   extractor's import-time dependency on a scratchpad URL JSON is removed (loads if present else `{}`, env
   override); writes are atomic (`.tmp`+`os.replace`); the resumable skip now re-extracts when the raw is
   newer than the cache (prevents the stale-cache recurrence). `phase6a2_integrity.py cache_all`.
2. **Phase 6A/6B recomputed with 50k participant-cluster bootstrap (resample participants, retaining all of
   each one's pairs) + ≥2/≥3-pair sensitivity + contribution decomposition.** Pooled is the robust metric;
   macro is single-pair-sensitive, and both are kept. (§10 now reports the same cluster bootstrap for **every horizon and montage**, pooled and macro, with paired
   montage differences on identical resamples and 100 ms leave-one-participant-out sensitivity.) 6A 4ch@250: **pooled 0.564, cluster-50k [0.472,0.656]**;
   macro 0.639 (cluster-50k [0.543,0.737]) →(≥2 pairs) 0.567 [0.481,0.654]→(≥3) 0.552 [0.459,0.644]. 6B 4ch
   ΔB−A: **paired-pooled −0.027, cluster-50k [−0.107,+0.043]**; macro −0.108→(≥2) −0.030 [−0.125,+0.058]→(≥3)
   +0.025; sub-11+sub-25 (single-pair) = −0.083 of −0.108. Both pooled cluster CIs span the null (0.5 / 0).
   Exclusions exploratory; everyone retained in primary.
3. **Cue occurrence and cue inclusion derived from timestamps, reported separately** (`phase6a2_integrity.py cue`):
   *occurrence by window end* (cue time ≤ window end) is 100 % for Model A positives, Model B positives and the
   eval windows alike, so it does not distinguish them; *inclusion inside the window* is 15 % (Model A), 64 %
   (Model B) and 99 % (eval, fast and slow trials). This distinguishes shifted-positive training (what 6B tests)
   from cue-matched/post-cue-negative training (untested). No claim about what either model learned and no
   ERP-causation claim.
4. **Legacy vs nested Strategy C separated** (§10.1(4)): leaky unweighted C fixed in place; nested λ boundary-
   clamped, so the small D-favouring gap (b20 −0.017, b40 −0.028) is not attributable to pretraining vs
   from-scratch training. Leaky C removed from primary.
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
`phase5b_audit_rescore.csv`, `phase5b_2ch_rescore.csv`, `phase6a_expA_pairs.csv`, `phase6b_pairs.csv`); CIs are seeded bootstraps.

| measurement | evaluation protocol | sample size | uncertainty (95% CI) | interpretation | key limitation |
|---|---|---|---|---|---|
| **Within-participant −500→0 ms AUROC**: 4ch **0.722** (EOG 0.739, 2ch 0.641, EEG+EOG 0.795) | **nested 3-fold leave-one-run-out, pooled out-of-fold predictions per participant** (inner GridSearch C) — not the train-1+2/test-3 personalized protocol | n=25 participants | 4ch boot95 **[0.688,0.759]**; EOG [0.691,0.786] | separable **above chance** within a person | **cue-timing confounded** (cue-occurrence AUROC 1.0; no participant audio) |
| **Cross-participant LOSO AUROC**: 4ch **0.520** (2ch 0.545, EOG **0.606**, EEG+EOG 0.631); EOG−4ch **+0.086** | leave-one-subject-out, all runs, pooled cohort | n=24 participants | 4ch [0.475,0.562]; EOG [0.537,0.682]; EOG−4ch [+0.021,+0.148]; EOG−2ch +0.061 [−0.027,+0.154] | scalp 4ch **≈ chance**; EOG-containing montages have the highest cross-participant **predictive** performance (EOG>4ch), but EOG **not distinguishable from 2ch** — a channel-performance ranking, **not** evidence of ocular physiological origin | between-subject speaking-rate heterogeneity |
| **Personalization, 4ch vs EOG** — zero-cal A: 4ch **0.519**, EOG **0.610**; personalized D at 20 / 40 trials: 4ch **0.692 / 0.758**, EOG **0.713 / 0.752**; gains D−A: 4ch **+0.173 / +0.240**, EOG **+0.103 / +0.142**; paired personalized 4ch−EOG at 40 trials **+0.006**; difference-in-improvements (4ch gain − EOG gain) **+0.070 (b20) / +0.097 (b40)** | personalized-from-scratch D (class-balanced L2 LR, C=0.1) vs zero-cal population A; chronological budgets of runs 1+2, **train runs 1+2 / test run 3, fixed C** (a different protocol from row 1) | n=24 participants (sub-02..25) | D−A 4ch b20 [+0.105,+0.242], b40 [+0.182,+0.299]; EOG b20 [+0.042,+0.179], b40 [+0.084,+0.218]; **4ch−EOG at b40 [−0.043,+0.063]**; diff-in-improvements b20 [−0.011,+0.147], **b40 [+0.011,+0.178]** | ~20–40 own trials raise run-3 AUROC well above zero-calibration for both montages; the 4ch gain exceeds EOG's by 40 trials, but the personalized endpoints themselves are not distinguishable at 40 (a statement about that CI, not an equivalence or identical ceiling). Population+adapt (C) trailed D by 0.017 (b20) / 0.028 (b40) — small and confounded by the λ clamp / regularization scaling, so not attributable to pretraining | cue-confounded task; one held-out run; needs the user's own data |
| **Cue-matched discrimination** (all horizons/montages; 4ch h=250 ms shown first) — Model A 4ch pooled concordance **0.564** (62/110), macro 0.639, macro ≥2 pairs 0.567, ≥3 pairs 0.552; 100 ms pooled 4ch / 2ch **0.667 / 0.667**; Model B vs A **paired-pooled ΔB−A −0.027** (macro −0.108); alarm-level B3 pooled **0.500** (macro 0.503) | frozen onset-aligned transfer (6A) / shifted-positive horizon training (6B); matched fast/slow pairs at identical cue-elapsed time, run 3; 50k participant-cluster bootstrap (participants resampled with all pairs retained; montages on identical resamples) | 250 ms: 110 pairs / 24 participants (4 single-pair); 200 ms: 72 / 19; **100 ms: 27 / 13** (median 2 pairs, 4 single-pair); ≤6 informative pairs in B2, 2 in B3 | 250 ms 4ch pooled **[0.472,0.656]**, macro [0.543,0.737], ≥2-pair macro [0.481,0.654], ≥3-pair [0.459,0.644]; **100 ms pooled 4ch [0.517,0.833], 2ch [0.524,0.826]** (macro [0.462,0.846]; Bonferroni(18) 4ch [0.429,0.917]); ΔB−A pooled **[−0.107,+0.043]**; B3 pooled [0.487,0.514], macro [0.487,0.521]; all 18 paired montage differences include 0 | **no established** speech-proximity signal at any horizon or montage: 3 of the 18 concordance intervals exclude 0.5 at 95% (250 ms 4ch macro — driven by 4 single-pair participants; 100 ms 4ch and 2ch pooled), **none after Bonferroni(18)**; **no detectable** Model B − Model A difference (every ΔB−A interval includes 0) | exploratory and underpowered (small K; macro and pooled disagree at 100 ms; participant set changes with horizon); cue inside 99 % of eval windows and in 64 % (vs 15 % for Model A) of Model B training positives, so a cue-evoked-response contribution cannot be excluded or confirmed |
| **Continuous replay, 4ch at the 2 FA/min target (primary)** — **22/480** onsets detected (4.6 %), **8/480** (1.7 %) with ≥100 ms simulated warning, achieved **1.675 FA/min** (P0; 1.55 under P2), **14/24** participants zero-hit, pooled warning median 71 ms. EOG-only at its own 2 FA/min target (separate): 36/480 (7.5 %), achieved 2.17 FA/min (P0) | frozen OOF thresholds (run1↔run2) applied to held-out run 3; EMA + 1.5 s refractory; P0 (96.734 min) and P2 (132.609 min) exposure reported separately | 480 onsets, 24 participants (5 with any ≥100 ms warning; sub-04 alone 8/22 hits) | 4ch@2.0 recall [0.017,0.083]; FA/elig-min P0 [1.20,2.18], P2 [1.14,1.96]; EOG recall [0.040,0.115], FA/elig-min P0 [1.71,2.61] | **not a usable** early-warning detector at these operating points | 4ch aggregate FA undershoots all three targets (0.35 / 0.64 / 1.675 vs 0.5 / 1 / 2) and EOG overshoots them (0.78 / 1.11 / 2.17), so not matched operating points; eligible-negative precision 8.5–15.1 % (P0) / 6.2–12.2 % (P2); signal origin (neural vs EMG/cue) unresolved; production pauses not confirmed silence |
| **Continuous replay, Cz/C3 2ch vs 4ch at the 2 FA/min target (exploratory extension)** — 2ch **10/480** (2.1 %) onsets detected, **3/480** with ≥100 ms simulated warning, achieved **1.50 FA/min** (P0; 1.43 P2), **19/24** zero-hit, pooled warning median 61 ms, all-emitted precision 1.9 %; paired 2ch−4ch at 2.0: recall **−0.025 [−0.050,−0.004]**, ≥100 ms recall −0.010 [−0.021,−0.002], all-emitted precision −0.022 [−0.045,−0.004], achieved FA/min (P0) −0.18 [−0.59,+0.25], zero-hit +5 [+1,+9]; at the 0.5 and 1.0 targets every paired interval includes 0 | identical to the 4ch replay (§9): frozen OOF thresholds (run1↔run2) → held-out run 3, EMA + 1.5 s refractory, b40, fixed C=0.1, P0/P2; 4ch reference re-run end-to-end first (72/72 rows identical); paired participant-cluster bootstrap, B=50,000, identical resamples for both montages | 480 onsets, 24 participants (2ch hits from 5 participants, sub-04 and sub-05 3 each; 2 participants with any ≥100 ms warning) | 2ch@2.0 recall [0.004,0.042]; FA/elig-min P0 [1.05,2.00], P2 [0.98,1.89]; paired intervals as stated | Cz/C3 does **not** outperform the 4-channel replay and is also **not a usable** early-warning detector; recall is nominally lower at all three targets but only the 2.0 target's intervals exclude 0 | exploratory: 21 unadjusted paired intervals, hit-count metrics not independent, hits concentrated in a few participants; operating points not matched (both montages undershoot every target), so the recall gap is not attributable to channel information alone and no matched-FA comparison was run; same cue-timing confound and unverifiable onsets |

**Discrepancies before→after this audit:** 6A macro "0.639 excludes 0.5" → driven by four single-pair participants (pooled 0.564 unchanged, cluster interval [0.472,0.656]); 6B "−0.108 horizon hurts" → pooled −0.027 [−0.107,+0.043], no detectable difference; "sub-16 EMG/clipping" → sub-13≫sub-16 jumps, no clipping established; latency "86 ms" → 71 ms; fallback "0.34" → 0.258; within/LOSO 0.713/0.503 → 0.722/0.520 (n=25 / n=24); Strategy-C "D≫C" → small, confounded D-favouring gap (−0.017 b20 / −0.028 b40); continuous-replay "1–7.5 % at ≤2 FA/min" (which mixed 4ch and EOG at unmatched operating points) → separate 4ch and EOG rows (§9 Part 3). **No primary conclusion changed** — all earlier rows are unchanged in direction (the Cz/C3 replay row is a new exploratory negative result). **Remaining limitations** are scientific (underpowered matched tests, unverifiable onsets, cue confound), not data-integrity.

## Interpretation discipline (held throughout)
Cue-occurrence AUROC 1.0 shows the task is temporally confounded; it does NOT prove the
classifier learned only cue timing. A CI spanning 0 means not-distinguishable, not
equivalent. Above-chance (even 0.75 with calibration) does NOT establish neural intent.
Poor LOSO does NOT doom all approaches — calibration improved held-out performance (on this cue-confounded task).

## Bottom line (phases 1–6B)
Within a participant the −500→0 ms window is separable above chance (4ch AUROC 0.722, nested LORO), but this is
**cue-timing-confounded** and **does not generalize across people**: 4ch LOSO 0.520 [0.475,0.562] ≈ chance, whereas
EEG+EOG 0.631 [0.577,0.691], EOG 0.606 [0.537,0.682] and 2ch 0.545 [0.505,0.583] have intervals excluding 0.5
(EEG+EOG is nominally highest, EEG+EOG−EOG +0.025 [−0.006,+0.057] is not distinguishable, and EOG−4ch +0.086
[+0.021,+0.148] excludes 0) — a predictive-performance ranking, not an origin claim. **Personalized
calibration (~20–40 trials) raised run-3 AUROC well above zero-calibration** (4ch D−A +0.173 at 20 trials, +0.240
at 40; protocol differs from the LORO figure); population+adapt (C) trailed from-scratch (D) by a small,
confounded 0.011–0.028 AUROC at budgets ≥10, which these data cannot attribute to pretraining (the earlier
"scratch strictly best / pretraining hurts" was a stale-cache artifact). As a **continuous early-warning detector
the system is not usable**: 4ch at the 2 FA/min target detects 22/480 onsets (8/480 with ≥100 ms simulated
warning) at an achieved 1.675 FA/min, with 14/24 participants zero-hit; the Cz/C3 two-channel montage under the identical frozen-threshold protocol is nominally lower still (10/480 detected, 3/480 with ≥100 ms warning, 1.50 FA/min, 19/24 zero-hit; paired recall −0.025 [−0.050,−0.004] vs 4ch at the 2 FA/min target, exploratory and not matched on operating point) and is not usable either. Under cue-matched conditions (Phase 6A)
there is **no established** speech-proximity signal (pooled concordance 0.564, cluster interval [0.472,0.656]
includes 0.5; the apparent macro 0.639 is driven by four single-pair participants); **horizon-specific training
(Phase 6B) shows no detectable improvement** (pooled ΔB−A −0.027 [−0.107,+0.043]). A one-time **feature-cache
bug** (sub-16/25, stale partial-download extraction) was found and fixed, downstream re-run; it changed individual
numbers but **no primary conclusion**. **None of this is evidence of neural speech-intent detection from 2–4 EEG
channels.**
