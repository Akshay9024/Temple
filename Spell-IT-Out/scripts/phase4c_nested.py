"""Phase 6A.1 Item 4 — corrected Strategy C with NESTED source-only lambda selection.
The original phase4b_calib.pick_lambda chose ONE global lambda per montage using run-3 AUROC of
pool[:8] (sub-02..09), who are then evaluated -> target run-3 leakage. Here lambda is selected
per outer target using source participants only: for outer target t, every inner population fit and
the lambda choice exclude t entirely. Class-weighted adaptation (Phase 4C fix) + existing grid.
Target calibration = full runs 1+2; frozen eval on run 3. Compares corrected C vs D (paired + boot).
Reads cached features only; writes phase4c_nested.csv. No Git, no new raw."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parent.parent / "results"
FEAT = Path("/Volumes/Ak_T7/Temple/data/spellitout/phase4/features")
CG = [0.01, 0.03, 0.1, 0.3, 1, 3]
LAM_GRID = [0.1, 1, 10, 100]
F4 = [f"f{i}" for i in range(32)]
subs = sorted(p.stem[:-3] for p in FEAT.glob("*_p2.csv"))
POOL = [s for s in subs if s != "sub-01"]
base = {s: pd.read_csv(FEAT / f"{s}_p2.csv").pipe(lambda d: d[d.wtype.isin(["pos", "easy", "anticip"])].reset_index(drop=True))
        for s in subs}
sig = lambda z: 1 / (1 + np.exp(-z))


def pop_model(df, cols=F4):
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000)),
                      {"logisticregression__C": CG}, cv=GroupKFold(3), scoring="roc_auc")
    gs.fit(df[cols].values, df.label.values, groups=df["sub"].values)
    return gs.best_estimator_.named_steps["standardscaler"], gs.best_estimator_.named_steps["logisticregression"]


def adapt(Xc, yc, w, b, lam):  # class-weighted (Phase 4C fix)
    off = Xc @ w + b; y = 2 * yc - 1
    n1 = yc.sum(); n0 = len(yc) - n1
    sw = np.where(yc == 1, len(yc) / (2 * max(n1, 1)), len(yc) / (2 * max(n0, 1))); sw = sw / sw.sum()

    def f(th):
        dw = th[:-1]; db = th[-1]; z = off + Xc @ dw + db
        loss = np.sum(sw * np.logaddexp(0, -y * z)) + lam * np.sum(dw ** 2)
        s = -sw * y * sig(-y * z); g = np.append(Xc.T @ s + 2 * lam * dw, np.sum(s))
        return loss, g
    r = minimize(f, np.zeros(Xc.shape[1] + 1), jac=True, method="L-BFGS-B")
    return r.x[:-1], r.x[-1]


def C_adapt(src_subs, t, lam):
    """Fit population on src_subs (excludes t), adapt on t runs1+2, eval t run3."""
    sc, lr = pop_model(pd.concat([base[s] for s in src_subs]))
    d = base[t]; cal = d[d.run.isin([1, 2])]; te = d[d.run == 3]
    Xc = sc.transform(cal[F4].values); Xt = sc.transform(te[F4].values)
    dw, db = adapt(Xc, cal.label.values, lr.coef_[0], lr.intercept_[0], lam)
    p = sig(Xt @ lr.coef_[0] + lr.intercept_[0] + Xt @ dw + db)
    return roc_auc_score(te.label.values, p)


def worker(t):
    inner = [s for s in POOL if s != t][:8]          # inner pseudo-targets, t excluded entirely
    lam_scores = {lam: [] for lam in LAM_GRID}
    for pt in inner:
        src_inner = [s for s in POOL if s not in (t, pt)]
        sc, lr = pop_model(pd.concat([base[s] for s in src_inner]))
        d = base[pt]; cal = d[d.run.isin([1, 2])]; te = d[d.run == 3]
        Xc = sc.transform(cal[F4].values); Xt = sc.transform(te[F4].values)
        off = Xt @ lr.coef_[0] + lr.intercept_[0]
        for lam in LAM_GRID:
            dw, db = adapt(Xc, cal.label.values, lr.coef_[0], lr.intercept_[0], lam)
            lam_scores[lam].append(roc_auc_score(te.label.values, sig(off + Xt @ dw + db)))
    lam_star = max(LAM_GRID, key=lambda L: np.nanmean(lam_scores[L]))
    src = [s for s in POOL if s != t]
    c_corr = C_adapt(src, t, lam_star)
    # D: scratch on t runs1+2
    d = base[t]; cal = d[d.run.isin([1, 2])]; te = d[d.run == 3]
    scD = StandardScaler().fit(cal[F4].values)
    lrD = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(scD.transform(cal[F4].values), cal.label.values)
    dauc = roc_auc_score(te.label.values, lrD.predict_proba(scD.transform(te[F4].values))[:, 1])
    return dict(target=t, lam_star=lam_star, C_nested=c_corr, D=dauc)


def run():
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(worker, POOL):
            rows.append(r); print("  done", r["target"], "lam*", r["lam_star"], flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "phase4c_nested.csv", index=False); report(R)


def report(R=None):
    if R is None:
        R = pd.read_csv(RES / "phase4c_nested.csv")
    rng = np.random.default_rng(0)
    d = (R.C_nested - R.D).values
    bs = [np.mean(rng.choice(d, len(d), True)) for _ in range(2000)]
    print(f"\n#### Corrected Strategy C (nested source-only lambda) vs D — full runs-1+2 calibration, 4ch ####")
    print(f"  lambda* distribution: {pd.Series(R.lam_star).value_counts().to_dict()}")
    print(f"  C_nested mean AUROC = {R.C_nested.mean():.3f} (median {R.C_nested.median():.3f})")
    print(f"  D        mean AUROC = {R.D.mean():.3f} (median {R.D.median():.3f})")
    print(f"  paired C_nested - D: n={len(d)} mean={d.mean():+.3f} boot95=[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] "
          f"| C>D in {(d>0).sum()}/{len(d)}")
    print("  (Original Phase 4B used a single GLOBAL leaky lambda; Phase 4C audit used a FIXED lambda=0.1. "
          "Here lambda is nested source-only per target.)")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
