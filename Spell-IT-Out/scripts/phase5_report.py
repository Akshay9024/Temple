"""Phase 5 report: aggregate held-out sens-FA curves, operating points, warning times, plots, latency."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase5")
R = pd.read_csv(OUT / "phase5_curve.csv")
lat = json.load(open(OUT / "phase5_latency.json"))
MODELS = ["4ch_b40", "4ch_b20", "2ch_b40", "EOG_b40", "pop_4ch"]


def boot(v, n=2000):
    v = np.array([x for x in v if np.isfinite(x)])
    if len(v) < 2: return (np.nan, np.nan)
    b = [np.mean(RNG.choice(v, len(v), True)) for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def sens_at_fa(sub_df, target):
    """Interpolate held-out sensitivity at a target FA/min along this participant's own curve."""
    d = sub_df.sort_values("fa_per_min")
    fa = d.fa_per_min.values; se = d.sens.values
    if np.nanmax(fa) < target: return se[np.nanargmax(fa)]  # cannot reach target FA; report max-FA sens
    return float(np.interp(target, fa, se))


print("######## PHASE 5 — held-out continuous replay (run-3) ########")
print(f"latency/update: median={lat['median_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms p99={lat['p99_ms']:.2f}ms "
      f"model={lat['model_floats']} floats  real-time factor={lat['rt_factor']:.1f}x (25ms budget)")
print(f"\n{'model':9} | mean sens @ FA/min=  0.5     1.0     2.0   | sens@thr0.5  FA/min@thr0.5")
summary = {}
for m in MODELS:
    dm = R[R.model == m]
    at = {}
    for tgt in (0.5, 1.0, 2.0):
        vals = [sens_at_fa(dm[dm["sub"] == s], tgt) for s in dm["sub"].unique()]
        at[tgt] = (np.nanmean(vals), *boot(vals))
    ref = dm[dm.thr == 0.5]
    summary[m] = at
    print(f"{m:9} |  {at[0.5][0]:.2f}[{at[0.5][1]:.2f},{at[0.5][2]:.2f}]  {at[1.0][0]:.2f}  {at[2.0][0]:.2f}  |  "
          f"{ref.sens.mean():.2f}       {ref.fa_per_min.mean():.1f}")

# warning-time + early fractions at a usable operating point (per-participant curve point nearest FA=2/min)
print("\n######## warning times & early fractions (4ch_b40, held-out, nearest FA<=2/min) ########")
dm = R[R.model == "4ch_b40"]; mw = []; p1 = []; p2 = []; p3 = []
for s in dm["sub"].unique():
    d = dm[dm["sub"] == s]; cand = d[d.fa_per_min <= 2.0]
    row = (cand.sort_values("sens").iloc[-1] if len(cand) else d.sort_values("fa_per_min").iloc[0])
    mw.append(row.med_warn); p1.append(row.pct100); p2.append(row.pct200); p3.append(row.pct300)
print(f"  median warning={np.nanmedian(mw):.0f}ms | >=100ms early={np.nanmean(p1):.0f}% >=200ms={np.nanmean(p2):.0f}% >=300ms={np.nanmean(p3):.0f}%")

# FA breakdown by period at thr=0.5 (4ch_b40), pooled
fb = R[(R.model == "4ch_b40") & (R.thr == 0.5)][["fa_fix", "fa_lis", "fa_prep", "fa_other", "neg_min", "dup"]].sum()
print(f"\n######## FA by period (4ch_b40, thr0.5, pooled over 24): fixation={int(fb.fa_fix)} listening={int(fb.fa_lis)} "
      f"prep={int(fb.fa_prep)} other={int(fb.fa_other)} | total neg exposure={fb.neg_min:.0f} min | duplicates={int(fb.dup)}")

# plots
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for m, c in zip(MODELS, ["#c1121f", "#e07a00", "#1f3b63", "#2a9d8f", "#888"]):
    dm = R[R.model == m].groupby("thr").agg(sens=("sens", "mean"), fa=("fa_per_min", "mean")).sort_values("fa")
    ax[0].plot(dm.fa, dm.sens, "-o", color=c, label=m, ms=3)
ax[0].set_xlabel("false alarms / min (held-out)"); ax[0].set_ylabel("event sensitivity"); ax[0].set_title("Sensitivity vs false-alarms/min")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3); ax[0].set_xlim(0, 12)
for s in R[R.model == "4ch_b40"]["sub"].unique():
    d = R[(R.model == "4ch_b40") & (R["sub"] == s)].sort_values("fa_per_min")
    ax[1].plot(d.fa_per_min, d.sens, "-", color="#1f3b63", alpha=0.3, lw=0.8)
dm = R[R.model == "4ch_b40"].groupby("thr").agg(sens=("sens", "mean"), fa=("fa_per_min", "mean")).sort_values("fa")
ax[1].plot(dm.fa, dm.sens, "-o", color="#c1121f", lw=2.5, label="mean"); ax[1].legend()
ax[1].set_xlabel("false alarms / min"); ax[1].set_ylabel("sensitivity"); ax[1].set_title("4ch personalized — per-participant"); ax[1].grid(alpha=0.3); ax[1].set_xlim(0, 12)
fig.suptitle("Phase 5 — continuous pseudo-online replay (held-out run 3)")
fig.tight_layout(); fig.savefig(OUT / "phase5_sens_fa.png", dpi=140); plt.close(fig)
print(f"\n[saved] phase5_sens_fa.png")
