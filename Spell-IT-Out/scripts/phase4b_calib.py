"""Phase 4B — calibration efficiency. Strategies A(zero-cal) B(unlabelled-norm) C(pop+adapt) D(scratch),
budgets {0,5,10,20,40} chronological nested, montages 4ch/2ch/EOG. Cached features.
Adaptation lambda is FIXED at 0.1 (LAM below): the earlier leaky global `pick_lambda` (which scored one lambda
on run-3 of sub-02..09 who were then evaluated -> a mild target-run-3 leak for Strategy C) is REMOVED. The
nested source-only selection (`phase4c_nested.py`) also returns lambda*=0.1 for all 24 (grid floor,
boundary-clamped), so the corrected Strategy C no longer leaks. The measured C−D gap is small (see the paired
output below) and is entangled with C's different regularization scaling, so these data do not separate
population pretraining from from-scratch training. Strategy-C adaptation loss is class-weighted (population LR
is class-balanced). All strategies select on source/train only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
FEAT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4/features")
RAW = Path("/Volumes/Ak_T7/Temple/data/spellitout")
OUT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4b"); OUT.mkdir(parents=True, exist_ok=True)
CG = [0.01, 0.03, 0.1, 0.3, 1, 3]
F4 = [f"f{i}" for i in range(32)]; F2 = [f"f{i}" for i in range(8, 24)]; FEOG = [f"f{i}" for i in range(32, 40)]
MONT = {"4ch": F4, "2ch": F2, "EOG": FEOG}
BUD = [0, 5, 10, 20, 40]
subs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv"))
pool = [s for s in subs if s != "sub-01"]
P2 = {s: pd.read_csv(FEAT / f"{s}_p2.csv") for s in subs}
base = {s: P2[s][P2[s].wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True) for s in subs}


def sig(z): return 1/(1+np.exp(-z))
def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
def bacc(y, p): return balanced_accuracy_score(y, (np.asarray(p) >= 0.5).astype(int))


def pop_model(Xtr, ytr, gtr):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                      {"logisticregression__C": CG}, cv=GroupKFold(3), scoring="roc_auc")
    gs.fit(Xtr, ytr, groups=gtr)
    sc = gs.best_estimator_.named_steps["standardscaler"]; lr = gs.best_estimator_.named_steps["logisticregression"]
    return sc, lr


def adapt(Xcal, ycal, w, b, lam):  # class-weighted (Phase 4C fix; population LR is class-balanced)
    off = Xcal @ w + b; y = 2*ycal-1
    n1 = ycal.sum(); n0 = len(ycal)-n1
    sw = np.where(ycal == 1, len(ycal)/(2*max(n1, 1)), len(ycal)/(2*max(n0, 1))); sw = sw/sw.sum()
    def f(th):
        dw = th[:-1]; db = th[-1]; z = off + Xcal@dw + db
        l = np.sum(sw*np.logaddexp(0, -y*z)) + lam*np.sum(dw**2)
        s = -sw*y*sig(-y*z); g = np.append(Xcal.T@s + 2*lam*dw, np.sum(s))
        return l, g
    r = minimize(f, np.zeros(Xcal.shape[1]+1), jac=True, method="L-BFGS-B")
    return r.x[:-1], r.x[-1]


def chrono_trials(df):
    return list(dict.fromkeys(zip(df.sort_values(["run", "trial"]).run, df.sort_values(["run", "trial"]).trial)))


def cal_mask(df, trials_b):
    key = set(trials_b); return df.apply(lambda r: (r.run, r.trial) in key, axis=1).values


# Adaptation lambda is FIXED at 0.1 (NO target-run-3 selection). This removes the old leaky `pick_lambda`
# (which scored on run-3 of sub-02..09). The nested source-only selection (phase4c_nested.py) returns
# lambda*=0.1 for all 24 targets, so 0.1 is also the nested choice. No hyperparameter search here.
LAM = {m: 0.1 for m in MONT}
print("adaptation lambda (fixed, no run-3 selection):", LAM, flush=True)

rows = []
for m, cols in MONT.items():
    for t in pool:
        src = [s for s in pool if s != t]
        Xtr = pd.concat([base[s] for s in src]); g = Xtr["sub"].values
        sc, lr = pop_model(Xtr[cols].values, Xtr.label.values, g)   # population model (strategy A)
        cal_all = base[t][base[t].run.isin([1, 2])].reset_index(drop=True)
        te = base[t][base[t].run == 3]; yte = te.label.values
        order = chrono_trials(cal_all)
        Xt = sc.transform(te[cols].values); off_t = Xt @ lr.coef_[0] + lr.intercept_[0]
        pA = sig(off_t)
        for b in BUD:
            r = dict(montage=m, target=t, budget=b, strat=None)
            # A (same all budgets)
            rows.append({**r, "strat": "A", "auc": auc(yte, pA), "bacc": bacc(yte, pA), "ncal_trials": 0})
            if b == 0:
                continue
            cal = cal_all[cal_mask(cal_all, order[:b])]
            if cal.label.nunique() < 2:
                continue
            Xc = sc.transform(cal[cols].values)
            # B: per-participant z-norm (source by own runs1+2, target by cal_b)
            def znorm(df, mu, sd): return (df[cols].values - mu) / (sd + 1e-9)
            srcZ = []; srcY = []; srcG = []
            for s in src:
                d12 = base[s][base[s].run.isin([1, 2])]
                mu, sd = d12[cols].values.mean(0), d12[cols].values.std(0)
                srcZ.append(znorm(base[s], mu, sd)); srcY.append(base[s].label.values); srcG.append([s]*len(base[s]))
            lrB = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(np.vstack(srcZ), np.concatenate(srcY))
            muT, sdT = cal[cols].values.mean(0), cal[cols].values.std(0)
            pB = lrB.predict_proba((te[cols].values - muT)/(sdT+1e-9))[:, 1]
            # C: adapt toward population
            dw, db = adapt(Xc, cal.label.values, lr.coef_[0], lr.intercept_[0], LAM[m])
            pC = sig(off_t + Xt@dw + db)
            # D: scratch on cal
            scD = StandardScaler().fit(cal[cols].values)
            lrD = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(scD.transform(cal[cols].values), cal.label.values)
            pD = lrD.predict_proba(scD.transform(te[cols].values))[:, 1]
            for st, p in [("B", pB), ("C", pC), ("D", pD)]:
                rows.append({**r, "strat": st, "auc": auc(yte, p), "bacc": bacc(yte, p), "ncal_trials": len(set(zip(cal.run, cal.trial)))})
    print(f"  done montage {m}", flush=True)

R = pd.DataFrame(rows); R.to_csv(OUT / "calib_results.csv", index=False)

def agg(df):
    v = df.auc.dropna().values; lo, hi = (np.nan, np.nan)
    if len(v) > 1:
        bs = [np.mean(RNG.choice(v, len(v), True)) for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    return np.nanmean(v), np.nanmedian(v), lo, hi, len(v)

print("\n######## CALIBRATION LEARNING CURVE (4ch) — mean AUROC [boot95] ########")
for st in ["A", "B", "C", "D"]:
    line = []
    for b in BUD:
        d = R[(R.montage == "4ch") & (R.strat == st) & (R.budget == b)]
        if len(d):
            mn, md, lo, hi, n = agg(d); line.append(f"b{b}:{mn:.3f}[{lo:.2f},{hi:.2f}]")
    print(f"  {st}: " + "  ".join(line))

print("\n######## paired diffs at budget=20 (4ch), participant-level ########")
def paired(a, b, bud=20, m="4ch"):
    da = R[(R.montage == m) & (R.strat == a) & (R.budget == bud)].set_index("target").auc
    db = R[(R.montage == m) & (R.strat == b) & (R.budget == bud)].set_index("target").auc
    common = da.index.intersection(db.index); d = (da[common] - db[common]).dropna()
    bs = [np.mean(RNG.choice(d.values, len(d), True)) for _ in range(2000)] if len(d) > 1 else [np.nan]
    print(f"  {a}-{b} (b={bud}): n={len(d)} mean={d.mean():+.3f} boot95=[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
paired("B", "A"); paired("C", "A"); paired("D", "A"); paired("C", "D")

print("\n######## montage at full budget (b=40) ########")
for m in MONT:
    for st in ["A", "C"]:
        d = R[(R.montage == m) & (R.strat == st) & (R.budget == 40)]
        if len(d):
            mn, md, lo, hi, n = agg(d); print(f"  {m} {st}(b40): mean={mn:.3f} boot95=[{lo:.2f},{hi:.2f}] n={n}")

print("\n######## Strategy A vs D calibration gains — EEG(4ch) & EOG at budgets 20/40 (run-3 eval) ########")
def _adboot(dif):  # fresh seeded RNG per contrast -> reproducible from calib_results.csv alone
    rng = np.random.default_rng(0); v = dif.values
    bs = [np.mean(rng.choice(v, len(v), True)) for _ in range(2000)] if len(v) > 1 else [np.nan]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
DmA = {}
for m in ["4ch", "EOG"]:
    for b in (20, 40):
        a = R[(R.montage == m) & (R.strat == "A") & (R.budget == b)].set_index("target").auc
        d = R[(R.montage == m) & (R.strat == "D") & (R.budget == b)].set_index("target").auc
        common = a.index.intersection(d.index); dif = (d[common] - a[common]).dropna(); DmA[(m, b)] = dif
        lo, hi = _adboot(dif)
        print(f"  {m} b{b}: A={a.mean():.3f} D={d.mean():.3f}  paired D-A n={len(dif)} mean={dif.mean():+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")
for b in (20, 40):  # difference-in-improvements: does 4ch gain more from calibration than EOG?
    d4 = DmA[("4ch", b)]; de = DmA[("EOG", b)]; common = d4.index.intersection(de.index)
    di = (d4[common] - de[common]).dropna(); lo, hi = _adboot(di)
    print(f"  difference-in-improvements (4ch D-A) minus (EOG D-A) b{b}: n={len(di)} mean={di.mean():+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")
# personalized (D) 4ch vs EOG endpoint at 40 trials — predictive-performance contrast (NOT an equivalence claim)
d4b = R[(R.montage == "4ch") & (R.strat == "D") & (R.budget == 40)].set_index("target").auc
deb = R[(R.montage == "EOG") & (R.strat == "D") & (R.budget == 40)].set_index("target").auc
cm = d4b.index.intersection(deb.index); dd = (d4b[cm] - deb[cm]).dropna(); lo, hi = _adboot(dd)
print(f"  personalized (D) 4ch-EOG at b40 (D 4ch {d4b.mean():.3f} vs EOG {deb.mean():.3f}): n={len(dd)} mean={dd.mean():+.3f} boot95=[{lo:+.3f},{hi:+.3f}]")

# learning-curve plots
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for st, c in zip("ABCD", ["#888", "#2a9d8f", "#c1121f", "#1f3b63"]):
    ys = [R[(R.montage == "4ch") & (R.strat == st) & (R.budget == b)].auc.mean() for b in BUD]
    ax[0].plot(BUD, ys, "-o", color=c, label=st)
    ys2 = [R[(R.montage == "4ch") & (R.strat == st) & (R.budget == b)].bacc.mean() for b in BUD]
    ax[1].plot(BUD, ys2, "-o", color=c, label=st)
ax[0].axhline(0.5, color="k", ls=":", lw=0.7); ax[0].set_title("4ch AUROC vs calibration trials"); ax[0].set_xlabel("calibration trials"); ax[0].set_ylabel("mean AUROC"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].axhline(0.5, color="k", ls=":", lw=0.7); ax[1].set_title("4ch balanced-acc vs calibration trials"); ax[1].set_xlabel("calibration trials"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.suptitle("Phase 4B — calibration learning curves (A=zero-cal, B=unlabelled-norm, C=pop+adapt, D=scratch)")
fig.tight_layout(); fig.savefig(OUT / "calib_curves.png", dpi=140); plt.close(fig)
print(f"\n[saved] {OUT/'calib_results.csv'} and calib_curves.png")
