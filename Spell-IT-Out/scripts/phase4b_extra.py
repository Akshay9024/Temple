"""Phase 4B extras: montage comparison under calibration, B4 generalization diagnostics,
B6 personalized cue-timer benchmark, individual + paired plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4b")
P4 = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4")
RAWD = Path("/Volumes/Ak_T7/Temple/data/spellitout")
R = pd.read_csv(OUT / "calib_results.csv")
pool = sorted(R.target.unique())


def bootmean(v, n=2000):
    v = np.array([x for x in v if not np.isnan(x)])
    if len(v) < 2: return (np.nan, np.nan, np.nan)
    bs = [np.mean(RNG.choice(v, len(v), True)) for _ in range(n)]
    return np.mean(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print("######## montage under personalized calibration (strat D) ########")
for m in ["4ch", "2ch", "EOG"]:
    line = []
    for b in [5, 20, 40]:
        d = R[(R.montage == m) & (R.strat == "D") & (R.budget == b)].auc
        mn, lo, hi = bootmean(d.values); line.append(f"b{b}:{mn:.3f}[{lo:.2f},{hi:.2f}]")
    print(f"  {m} D: " + "  ".join(line))
print("  paired (b=40) 4ch-2ch and 4ch-EOG, strat D:")
for other in ["2ch", "EOG"]:
    a = R[(R.montage == "4ch") & (R.strat == "D") & (R.budget == 40)].set_index("target").auc
    b = R[(R.montage == other) & (R.strat == "D") & (R.budget == 40)].set_index("target").auc
    c = a.index.intersection(b.index); diff = (a[c]-b[c]).dropna()
    mn, lo, hi = bootmean(diff.values); print(f"   4ch-{other}: mean={mn:+.3f} boot95=[{lo:+.3f},{hi:+.3f}] n={len(diff)}")

# consistency across participants: how many improve with calibration (D-A, b40)
a = R[(R.montage == "4ch") & (R.strat == "A") & (R.budget == 40)].set_index("target").auc
d = R[(R.montage == "4ch") & (R.strat == "D") & (R.budget == 40)].set_index("target").auc
imp = (d - a).dropna()
print(f"\n  D-A gain (b40,4ch) per participant: {int((imp>0).sum())}/{len(imp)} improve; mean={imp.mean():+.3f} range[{imp.min():+.2f},{imp.max():+.2f}]")

# ---------- B4 generalization diagnostics (corrected correlations) ----------
print("\n######## B4 diagnostics: associations with LOSO AUROC (masked NaN) ########")
FD = pd.read_csv(P4 / "partA_feature_diag.csv")
FD = FD[FD["sub"].isin(pool)].dropna(subset=["loso"])
for c in ["slow_absamp", "feat_var", "logmu", "logbeta", "medRT", "within"]:
    r = np.corrcoef(FD[c], FD.loso)[0, 1]
    print(f"   corr({c}, LOSO) = {r:+.2f}")
print(f"   extreme feature-variance participants: {FD.nlargest(3,'feat_var')[['sub','feat_var']].values.tolist()}")

# ---------- B6 personalized cue-timer benchmark ----------
print("\n######## B6 personalized cue-timer benchmark (event-timing; privileged cue) ########")
def rts(sub, run):
    ev = pd.read_csv(RAWD/("sub-01" if sub=="sub-01" else f"raw/{sub}")/f"{sub}_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); out = []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        if len(c) and len(w): out.append((float(c.iloc[0]), float(w.min())))
    return out

def timer_eval(alert_fn, sub):
    train = rts(sub, 1) + rts(sub, 2); medRT = np.median([o-c for c, o in train])
    test = rts(sub, 3); warns = []; early=0; late=0; ok=0
    for c, o in test:
        a = alert_fn(c, medRT)
        if a >= o: late += 1
        elif a < o-0.5: early += 1
        else: ok += 1; warns.append(o-a)
    n = len(test)
    return dict(sub=sub, n=n, pct_ok=100*ok/n, pct_100=100*sum(w>=0.1 for w in warns)/n,
                pct_200=100*sum(w>=0.2 for w in warns)/n,
                med_warn=np.median(warns)*1000 if warns else np.nan, early=early, late=late)

pers = [timer_eval(lambda c, m: c + max(0, m-0.25), s) for s in pool]
fix = [timer_eval(lambda c, m: c + 0.25, s) for s in pool]
PD = pd.DataFrame(pers); FX = pd.DataFrame(fix)
for nm, T in [("personalized (cue+max(0,medRT-250ms))", PD), ("fixed (cue+250ms)", FX)]:
    print(f"  {nm}: anticipated={T.pct_ok.mean():.0f}%  >=100ms_early={T.pct_100.mean():.0f}%  "
          f">=200ms_early={T.pct_200.mean():.0f}%  med_warn={np.nanmedian(T.med_warn):.0f}ms  "
          f"too_early/trial={T.early.mean():.1f}  at/after_onset/trial={T.late.mean():.1f}")

# ---------- plots: individual D curves + paired improvement ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for t in pool:
    ys = [R[(R.montage=="4ch")&(R.strat=="D")&(R.target==t)&(R.budget==b)].auc.mean() for b in [5,10,20,40]]
    ax[0].plot([5,10,20,40], ys, "-", color="#1f3b63", alpha=0.3, lw=0.8)
mD = [R[(R.montage=="4ch")&(R.strat=="D")&(R.budget==b)].auc.mean() for b in [5,10,20,40]]
ax[0].plot([5,10,20,40], mD, "-o", color="#c1121f", lw=2.5, label="mean (scratch)")
ax[0].axhline(0.5, color="k", ls=":"); ax[0].set_title("Individual 4ch scratch-calibration curves"); ax[0].set_xlabel("calibration trials"); ax[0].set_ylabel("AUROC"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].bar(range(len(imp)), imp.sort_values().values, color=["#2a9d8f" if v>0 else "#c1121f" for v in imp.sort_values().values])
ax[1].axhline(0, color="k"); ax[1].set_title("Per-participant gain: scratch(b40) - zero-cal (4ch)"); ax[1].set_xlabel("participants (sorted)"); ax[1].set_ylabel("Δ AUROC"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "calib_individual.png", dpi=140); plt.close(fig)
print(f"\n[saved] calib_individual.png")
