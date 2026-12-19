"""Phase 4C audit: reconciliations, Strategy-C class-weight fix, full metrics per budget,
calibration duration, 39-trial participants, random-subset robustness, cue-timer count reconciliation.
Cached features + events. No target run-3 tuning. Preserves prior outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix

RNG = np.random.default_rng(0)
FEAT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4/features")
RAWD = Path("/Volumes/Ak_T7/Temple/data/spellitout")
F4 = [f"f{i}" for i in range(32)]
CG = [0.01, 0.03, 0.1, 0.3, 1, 3]
subs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv"))
pool = [s for s in subs if s != "sub-01"]
P2 = {s: pd.read_csv(FEAT / f"{s}_p2.csv") for s in subs}
P5 = {s: pd.read_csv(FEAT / f"{s}_p5.csv") for s in subs}
base = {s: P2[s][P2[s].wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True) for s in subs}
allbase = pd.concat(base.values(), ignore_index=True)
sig = lambda z: 1/(1+np.exp(-z))


def pop_model(df, cols):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                      {"logisticregression__C": CG}, cv=GroupKFold(3), scoring="roc_auc")
    gs.fit(df[cols].values, df.label.values, groups=df["sub"].values)
    return gs.best_estimator_.named_steps["standardscaler"], gs.best_estimator_.named_steps["logisticregression"]


def metrics(y, p):
    m = np.isfinite(p); y = np.asarray(y)[m]; p = np.asarray(p)[m]
    pred = (p >= 0.5).astype(int); cm = confusion_matrix(y, pred, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
    return dict(AUROC=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
                acc=accuracy_score(y, pred), bacc=balanced_accuracy_score(y, pred),
                sens=tp/(tp+fn) if tp+fn else np.nan, spec=tn/(tn+fp) if tn+fp else np.nan,
                F1=f1_score(y, pred, zero_division=0))


def adapt(Xc, yc, w, b, lam, weighted=True):
    off = Xc @ w + b; y = 2*yc-1
    if weighted:
        n1 = yc.sum(); n0 = len(yc)-n1
        sw = np.where(yc == 1, len(yc)/(2*max(n1, 1)), len(yc)/(2*max(n0, 1)))
    else:
        sw = np.ones(len(yc))
    sw = sw/sw.sum()
    def f(th):
        dw = th[:-1]; db = th[-1]; z = off + Xc@dw + db
        loss = np.sum(sw*np.logaddexp(0, -y*z)) + lam*np.sum(dw**2)
        s = -sw*y*sig(-y*z); g = np.append(Xc.T@s + 2*lam*dw, np.sum(s))
        return loss, g
    r = minimize(f, np.zeros(Xc.shape[1]+1), jac=True, method="L-BFGS-B")
    return r.x[:-1], r.x[-1]


def chrono(df):
    d = df.sort_values(["run", "trial"]); return list(dict.fromkeys(zip(d.run, d.trial)))

# ===== (1) reconciliation: within / cross / paired; LOSO(all-runs) vs StrategyA(run3) =====
print("######## (1) NUMERICAL RECONCILIATION ########")
within = {}; crossall = {}; A_run3 = {}
for s in subs:
    d = base[s]; oof = np.full(len(d), np.nan)
    for h in (1, 2, 3):
        tr = d.run.values != h; te = d.run.values == h
        sc, lr = pop_model(d[tr].assign(sub=s), F4) if False else (None, None)
        gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                          {"logisticregression__C": CG}, cv=GroupKFold(2), scoring="roc_auc")
        gs.fit(d.loc[tr, F4].values, d.label.values[tr], groups=d.run.values[tr])
        oof[te] = gs.predict_proba(d.loc[te, F4].values)[:, 1]
    within[s] = roc_auc_score(d.label.values, oof)
for t in pool:
    tr = allbase["sub"].values != t
    sc, lr = pop_model(allbase[allbase["sub"].isin(pool) & (allbase["sub"] != t)], F4)
    dt = base[t]
    crossall[t] = roc_auc_score(dt.label.values, lr.predict_proba(sc.transform(dt[F4].values))[:, 1])          # all runs
    r3 = dt[dt.run == 3]
    A_run3[t] = roc_auc_score(r3.label.values, lr.predict_proba(sc.transform(r3[F4].values))[:, 1])            # run3 only
wp = np.mean([within[s] for s in pool]); ca = np.mean([crossall[s] for s in pool]); a3 = np.mean([A_run3[s] for s in pool])
paired = np.mean([within[s]-crossall[s] for s in pool])
print(f"  within mean (25)= {np.mean(list(within.values())):.3f}; within mean (pool 24)= {wp:.3f}")
print(f"  cross LOSO all-runs mean (24)= {ca:.3f}  (pre-cache-fix value was 0.503)")
print(f"  Strategy-A run3-only mean (24)= {a3:.3f}  (pre-cache-fix value was 0.478)")
print(f"  paired within-cross(all-runs) mean (24)= {paired:+.3f}  (pre-cache-fix +0.212; (wp-ca)={wp-ca:+.3f})")
print("  => the paired mean is over the 24 pool participants (sub-01 excluded); the within mean differs for n=25 vs n=24.")
print("  => LOSO tests ALL target runs; Strategy-A tests run-3 only -> different test sets, not directly comparable.")

# ===== (2) Strategy C: unweighted vs class-weighted adaptation (full metrics) =====
print("\n######## (2) STRATEGY C — class-weight fix (full metrics, 4ch, budgets) ########")
BUD = [5, 10, 20, 40]
for weighted in (False, True):
    agg = {b: [] for b in BUD}
    for t in pool:
        src = allbase[allbase["sub"].isin(pool) & (allbase["sub"] != t)]
        sc, lr = pop_model(src, F4)
        d = base[t]; cal_all = d[d.run.isin([1, 2])]; te = d[d.run == 3]
        Xt = sc.transform(te[F4].values); off = Xt@lr.coef_[0]+lr.intercept_[0]
        order = chrono(cal_all)
        for b in BUD:
            key = set(order[:b]); cal = cal_all[[ (r, tr) in key for r, tr in zip(cal_all.run, cal_all.trial)]]
            if cal.label.nunique() < 2: continue
            Xc = sc.transform(cal[F4].values)
            dw, db = adapt(Xc, cal.label.values, lr.coef_[0], lr.intercept_[0], 0.1, weighted=weighted)
            agg[b].append(metrics(te.label.values, sig(off + Xt@dw + db)))
    tag = "WEIGHTED(fixed)" if weighted else "unweighted(orig)"
    print(f"  C {tag}:")
    for b in BUD:
        M = agg[b]; print(f"    b{b}: AUROC={np.nanmean([m['AUROC'] for m in M]):.3f} bacc={np.mean([m['bacc'] for m in M]):.3f} "
                           f"sens={np.nanmean([m['sens'] for m in M]):.3f} spec={np.nanmean([m['spec'] for m in M]):.3f} F1={np.mean([m['F1'] for m in M]):.3f}")

# ===== (4) calibration duration (minutes) + (5) 39-trial participants =====
print("\n######## (4)+(5) calibration duration & trial counts ########")
def trial_times(sub, run):
    ev = pd.read_csv(RAWD/("sub-01" if sub=="sub-01" else f"raw/{sub}")/f"{sub}_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); out = {}
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        ts = g[g.trial_type == "trial_start"].onset; tdur = g[g.trial_type == "trial_end"].onset
        if len(ts) and len(tdur): out[int(ti)] = (float(ts.iloc[0]), float(tdur.iloc[0]))
    return out
ncal = {}; durs = {b: [] for b in BUD}
for s in pool:
    d = base[s]; order = chrono(d[d.run.isin([1, 2])]); ncal[s] = len(order)
    tt = {1: trial_times(s, 1), 2: trial_times(s, 2)}
    for b in BUD:
        tot = sum(tt[r][tr][1]-tt[r][tr][0] for r, tr in order[:b] if tr in tt[r])
        durs[b].append(tot/60)
print("  cal trials available per participant:", {k: v for k, v in ncal.items() if v != 40})
print("  participants with 39 cal trials:", [s for s, v in ncal.items() if v == 39])
for b in BUD: print(f"  budget {b} trials -> calibration duration median={np.median(durs[b]):.1f} min (IQR {np.percentile(durs[b],25):.1f}-{np.percentile(durs[b],75):.1f})")

# ===== (8) random-subset robustness (budget 20, both runs) vs chronological-20 (run1 only) =====
print("\n######## (8) random vs chronological budget-20 (4ch, strat D) ########")
def dmetric(cal, te):
    scD = StandardScaler().fit(cal[F4].values)
    lrD = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(scD.transform(cal[F4].values), cal.label.values)
    return roc_auc_score(te.label.values, lrD.predict_proba(scD.transform(te[F4].values))[:, 1])
chrono20 = {}; rand20 = {}
for t in pool:
    d = base[t]; cal_all = d[d.run.isin([1, 2])]; te = d[d.run == 3]; order = chrono(cal_all)
    key = set(order[:20]); chrono20[t] = dmetric(cal_all[[ (r, tr) in key for r, tr in zip(cal_all.run, cal_all.trial)]], te)
    rr = []
    for seed in range(10):
        rg = np.random.default_rng(seed); pick = set(map(tuple, np.array(order)[rg.choice(len(order), 20, replace=False)]))
        rr.append(dmetric(cal_all[[ (r, tr) in pick for r, tr in zip(cal_all.run, cal_all.trial)]], te))
    rand20[t] = np.mean(rr)
print(f"  chronological-20 (run1 only): mean AUROC={np.mean(list(chrono20.values())):.3f}")
print(f"  random-20 (both runs, 10 seeds): mean AUROC={np.mean(list(rand20.values())):.3f}")
dif = [rand20[t]-chrono20[t] for t in pool]; bs = [np.mean(RNG.choice(dif, len(dif), True)) for _ in range(2000)]
print(f"  random-chrono paired: mean={np.mean(dif):+.3f} boot95=[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")

# ===== (5-cuetimer) reconcile counts =====
print("\n######## (5) cue-timer count reconciliation (sub-02..25, 480 events) ########")
def rts(sub, run):
    ev = pd.read_csv(RAWD/("sub-01" if sub=="sub-01" else f"raw/{sub}")/f"{sub}_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"]); out = []
    for ti, g in ev.groupby("trial_index"):
        if ti == "n/a": continue
        c = g[g.trial_type == "repetition_cue"].onset; w = g[g.trial_type == "repetition_word"].onset
        if len(c) and len(w): out.append((float(c.iloc[0]), float(w.min())))
    return out
for nm, afn in [("personalized cue+max(0,medRT-250ms)", lambda c, m: c+max(0, m-0.25)), ("fixed cue+250ms", lambda c, m: c+0.25)]:
    ok = early = late = 0; warns = []; permed = []
    for s in pool:
        tr = rts(s, 1)+rts(s, 2); med = np.median([o-c for c, o in tr]); wl = []
        for c, o in rts(s, 3):
            a = afn(c, med)
            if a >= o: late += 1
            elif a < o-0.5: early += 1
            else: ok += 1; warns.append(o-a); wl.append(o-a)
        if wl: permed.append(np.median(wl))
    print(f"  {nm}: total={ok+early+late} success={ok} too_early={early} late={late} | "
          f"pooled_med_warn={np.median(warns)*1000:.0f}ms  median-of-participant-medians={np.median(permed)*1000:.0f}ms")
