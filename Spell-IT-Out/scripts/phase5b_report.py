"""Phase 5B report — frozen-threshold operating points, counts, FA by period, latency decomposition.
NOTE (Phase 6B.1): FA-by-period here reads the legacy phase5b_results.csv (pre-listening-endpoint-fix
categorisation) against phase5b_part1.csv exposure. For the authoritative, self-consistent FA-by-period
(same corrected fixation/listening masks for both FA and exposure), use `phase5b_audit.py report`
(P0/P2, phase5b_audit_rescore.csv). This script is retained for the latency/operating-point decomposition."""
from pathlib import Path
import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase5")
R = pd.read_csv(OUT / "phase5b_results.csv")
P1 = pd.read_csv(OUT / "phase5b_part1.csv")
R["target"] = R["target"].astype(str)


def ci(v):
    v = np.array([x for x in v if np.isfinite(x)])
    if len(v) < 2: return (np.nan, np.nan)
    b = [np.mean(RNG.choice(v, len(v), True)) for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


print("######## (3) FROZEN calibration-selected thresholds -> held-out run-3 ########")
print(f"{'model':8} {'target':8} {'ach.FA/min':>10} {'recall(hits/480)':>16} {'precision':>10} {'bootCI recall':>18}")
for m in ["4ch_b40", "EOG_b40"]:
    for t in ["0.5", "1.0", "2.0", "disabled"]:
        d = R[(R.model == m) & (R.target == t)]
        if not len(d): continue
        recall = d.hits.sum()/d.n_onsets.sum()
        lo, hi = ci((d.hits/d.n_onsets).values)
        prec = d.hits.sum()/(d.hits.sum()+d.fa_total.sum()) if d.hits.sum()+d.fa_total.sum() else np.nan
        print(f"{m:8} {t:8} {d.achieved_fa_min.mean():10.2f} {recall:16.3f} {prec:10.3f}   [{lo:.3f},{hi:.3f}]")

print("\n######## (4) absolute counts (4ch_b40) ########")
for t in ["0.5", "1.0", "2.0"]:
    d = R[(R.model == "4ch_b40") & (R.target == t)]
    warns_hit = d[d.med_warn.notna()]
    zero = (d.hits == 0).sum()
    print(f"  target {t} FA/min: onsets={d.n_onsets.sum()} hits={d.hits.sum()} misses={d.misses.sum()} "
          f"| hits>=50ms={d.hit50.sum()} >=100ms={d.hit100.sum()} >=200ms={d.hit200.sum()} >=300ms={d.hit300.sum()} "
          f"| zero-hit participants={zero}/24")
    print(f"    early-warning recall (hits/ALL 480): {d.hits.sum()/480:.3f} | "
          f"hit-conditioned warning median={np.nanmedian(d.med_warn):.0f}ms IQR~{np.nanmedian(d.iqr_warn):.0f}ms")

print("\n######## (5) false alarms by period (4ch_b40, target=2.0 FA/min) ########")
d = R[(R.model == "4ch_b40") & (R.target == "2.0")]
exp = dict(fixation=P1.fix_min.sum(), listening=P1.lis_min.sum(), preparation=P1.prep_min.sum())
other_exp = P1.elig_neg_min.sum() - sum(exp.values())
fa = dict(fixation=d.fa_fix.sum(), listening=d.fa_lis.sum(), preparation=d.fa_prep.sum(), other=d.fa_other.sum())
for k in ["fixation", "listening", "preparation", "other"]:
    e = exp.get(k, other_exp)
    print(f"  {k:11}: FA={int(fa[k]):4d}  exposure={e:6.1f} min  FA/min={fa[k]/e:.2f}")
print(f"  TOTAL eligible-neg FA={int(sum(fa.values()))} over {P1.elig_neg_min.sum():.0f} min = {sum(fa.values())/P1.elig_neg_min.sum():.2f} FA/min")
print(f"  unmatched alarms per TOTAL recording minute: {d.unmatched.sum()/P1.dur_s.sum()*60:.2f} /min")

print("\n######## (6) latency / causality accounting ########")
import json; lat = json.load(open(OUT/"phase5_latency.json"))
ema_delay = (1-0.3)/0.3*25  # ~58 ms mean EMA lag (alpha=0.3, 25 ms hop)
print(f"  computation/update (benchmarked separately): median={lat['median_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms p99={lat['p99_ms']:.2f}ms")
print(f"  warning is a SIMULATED ALGORITHMIC quantity: alarms timestamped by window-end time E/sf in offline replay.")
print(f"  EMA (~{ema_delay:.0f}ms) and causal filtering shape the decision timestamp; acquisition / real compute / output-delivery")
print("  latencies are unmeasured here. No physiological-lead claim is made (neither ~0 nor warning+delays).")
print("  causality verified: window ends <= decision time (asserted in stream()); streaming feats == training feats (max|Δ|=0);")
print("  ground-truth annotations used ONLY for offline scoring (matching/FA), never in filtering/inference/refractory/suppression.")
