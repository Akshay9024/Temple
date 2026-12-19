"""PHASE 6B — horizon-specific advance-warning feasibility (supplementary to the −500→0 ms task).
Model A: original onset-aligned positives [onset−500, onset).  Model B: horizon-aligned positives
[onset−750, onset−250).  IDENTICAL original fixation/anticipation negatives for both (only the positive
training window changes).  Personalized per participant (runs 1+2 train, run 3 eval on the SAME 110
Phase-6A h=250 matched pairs).  StandardScaler on train only; class-balanced L2 LR C=0.1; no tuning.
Frozen extractor (phase4_extract) for provenance; eval uses phase5_replay.stream_feats (= Phase 6A).
Writes only phase6b_*.csv. No Git."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import mne
import phase4_extract as PE
import phase5_replay as P
import phase6a as Q

RES = Path(__file__).resolve().parent.parent / "results"
MONT = {"4ch": list(range(32)), "2ch": list(range(8, 24)), "EOG": list(range(32, 40))}
COLS = {"4ch": P.F4, "2ch": P.F2, "EOG": P.FEOG}
FC = [f"f{i}" for i in range(40)]
H = 0.250


def raw_arr(sub, run):
    raw = mne.io.read_raw_brainvision(P.RAWD / f"raw/{sub}/{sub}_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
    arr = raw.get_data(picks=[nmap[p.lower()] for p in P.PICKS]) * 1e6   # (5,N) in uV
    return arr, sf


def onsets_map(sub, run):
    ev = P.events(sub, run); out = {}
    for ti, g in ev.groupby("trial_index"):
        if ti in ("n/a", "trial_type"): continue
        rw = g[g.trial_type == "repetition_word"].onset
        if len(rw): out[int(ti)] = float(rw.min())
    return out


def fit(Xpos, Xneg, cols_idx):
    X = np.vstack([Xpos[:, cols_idx], Xneg[:, cols_idx]]); y = np.r_[np.ones(len(Xpos)), np.zeros(len(Xneg))]
    sc = StandardScaler().fit(X); lr = LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
    return sc, lr


def worker(sub):
    base = P.base[sub]; c12 = base[base.run.isin([1, 2])]
    neg = c12[c12.wtype.isin(["easy", "anticip"])][FC].values            # identical negatives for A and B
    posA = c12[c12.wtype == "pos"][FC].values                            # Model A positives (cached, = Phase-6A)
    # Model B positives: re-extract at end_t = onset-0.25 from raw (provenance via frozen extractor)
    posB = []
    for run in (1, 2):
        arr, sf = raw_arr(sub, run); arrV = arr / 1e6                     # PE.feats_window multiplies by 1e6 internally
        on = onsets_map(sub, run)
        rows = c12[(c12.run == run) & (c12.wtype == "pos")]
        for _, r in rows.iterrows():
            onset = on.get(int(r.trial))
            if onset is None: continue
            endt = onset - 0.25                                          # window [onset-0.75, onset-0.25)
            assert endt < onset                                          # pre-speech
            f = PE.feats_window(arrV, sf, endt)                          # None if context invalid / out of bounds
            if f is not None: posB.append(f)
    posB = np.array(posB)
    mdl = {}
    for m, idx in MONT.items():
        mdl[(m, "A")] = fit(posA, neg, idx); mdl[(m, "B")] = fit(posB, neg, idx)
    # evaluate on the SAME h=250 matched pairs
    x3, sf3 = raw_arr(sub, 3); N = x3.shape[1]
    pairs = Q.match_pairs(Q.trials(sub), H)
    rows = []
    for pid, (f, sl) in enumerate(pairs):
        offset = f[3] - H
        ends = [int(round((f[1] + offset) * sf3)), int(round((sl[1] + offset) * sf3))]
        assert ends[0] <= int(round(f[2] * sf3)) and ends[1] <= int(round(sl[2] * sf3))   # no future leakage
        feats = P.stream_feats(x3, sf3, ends)                            # (2,40), = Phase-6A eval
        row = dict(sub=sub, pair=pid)
        for m, idx in MONT.items():
            for mod in ("A", "B"):
                sc, lr = mdl[(m, mod)]; pr = lr.predict_proba(sc.transform(feats[:, idx]))[:, 1]
                row[f"p_fast_{m}_{mod}"] = float(pr[0]); row[f"p_slow_{m}_{mod}"] = float(pr[1])
        rows.append(row)
    return rows, dict(sub=sub, n_posA=len(posA), n_posB=len(posB), n_neg=len(neg))


def run():
    from concurrent.futures import ProcessPoolExecutor
    subs = [f"sub-{i:02d}" for i in range(2, 26)]; rows = []; prov = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r, pv in ex.map(worker, subs):
            rows += r; prov.append(pv); print("  done", pv["sub"], f"posA={pv['n_posA']} posB={pv['n_posB']} neg={pv['n_neg']}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "phase6b_pairs.csv", index=False)
    pd.DataFrame(prov).to_csv(RES / "phase6b_provenance.csv", index=False)
    print("[6B] saved phase6b_pairs.csv, phase6b_provenance.csv"); report()


def _conc(d, m, mod):
    c = np.where(d[f"p_fast_{m}_{mod}"] > d[f"p_slow_{m}_{mod}"], 1.0,
                 np.where(d[f"p_fast_{m}_{mod}"] == d[f"p_slow_{m}_{mod}"], 0.5, 0.0))
    return pd.Series(c, index=d["sub"].values)


def report():
    rng = np.random.default_rng(0)
    D = pd.read_csv(RES / "phase6b_pairs.csv")
    print(f"\n#### Phase 6B — horizon-specific training (Model B [onset-750,-250)) vs onset-aligned (Model A), {len(D)} h=250 pairs ####")
    # reproduce Model A vs Phase 6A
    try:
        EA = pd.read_csv(RES / "phase6a_expA_pairs.csv"); ea = EA[EA.horizon == 0.25]
        ca = np.where(ea.p_fast_4ch > ea.p_slow_4ch, 1.0, np.where(ea.p_fast_4ch == ea.p_slow_4ch, 0.5, 0.0)).mean()
        print(f"  [repro check] Model A 4ch pooled concordance={_conc(D,'4ch','A').mean():.3f}  vs Phase-6A ExpA 4ch pooled={ca:.3f}")
    except FileNotFoundError:
        pass
    for excl in [None, ["sub-16", "sub-25"]]:
        d = D[~D["sub"].isin(excl)] if excl else D
        tag = "all 24" if not excl else "excl sub-16/25 (22)"
        print(f"\n  [{tag}]  {'montage':7} {'A pooled/macro':>16} {'B pooled/macro':>16}  {'ΔB-A macro [95%CI]':>24}")
        for m in ["4ch", "2ch", "EOG"]:
            cA = _conc(d, m, "A"); cB = _conc(d, m, "B")
            pA = cA.groupby(level=0).mean(); pB = cB.groupby(level=0).mean()
            diff = pB - pA; bs = [diff.iloc[rng.choice(len(diff), len(diff), True)].mean() for _ in range(2000)]
            print(f"  {'':7} {m:7} {cA.mean():.3f}/{pA.mean():.3f}     {cB.mean():.3f}/{pB.mean():.3f}     "
                  f"{diff.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
        if not excl:
            cA = _conc(d, "4ch", "A"); cB = _conc(d, "4ch", "B"); pA = cA.groupby(level=0).mean(); pB = cB.groupby(level=0).mean()
            diff = (pB - pA); print(f"    PRIMARY 4ch ΔB-A macro: n={len(diff)} improve={(diff>0).sum()} tie={(diff==0).sum()} worse={(diff<0).sum()}")
            # EEG vs EOG under Model B
            eB = _conc(d, "EOG", "B").groupby(level=0).mean(); d4 = pB - eB
            bs = [d4.iloc[rng.choice(len(d4), len(d4), True)].mean() for _ in range(2000)]
            print(f"    Model B 4ch-EOG macro diff: {d4.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
    # ---- §10.3(2) robustness: pooled ΔB-A, 50k participant-cluster bootstrap, >=2/>=3-pair, single-pair contribution ----
    rb = np.random.default_rng(0)
    def _clci(v, nb=50000):
        idx = v.index.values
        bs = [v.loc[rb.choice(idx, len(idx), True)].mean() for _ in range(nb)]
        return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    print("\n#### 6B ΔB-A robustness (4ch primary) — pooled; 50k participant-cluster bootstrap; pair-count sensitivity ####")
    cA = _conc(D, "4ch", "A"); cB = _conc(D, "4ch", "B")
    pA = cA.groupby(level=0).mean(); pB = cB.groupby(level=0).mean(); diff = pB - pA; npair = cA.groupby(level=0).size()
    print(f"  pooled ΔB-A = {cB.mean() - cA.mean():+.3f} (B {int((cB == 1).sum())}/{len(cB)} vs A {int((cA == 1).sum())}/{len(cA)}); macro(all {len(diff)})={diff.mean():+.3f}")
    # paired-POOLED ΔB-A, 50k participant-cluster bootstrap (resample subjects, retain all their pairs)
    rbp = np.random.default_rng(0)
    gA = {s: cA[cA.index == s].values for s in cA.index.unique()}; gB = {s: cB[cB.index == s].values for s in cB.index.unique()}; ks = list(gA)
    bp = []
    for _ in range(50000):
        pk = rbp.choice(ks, len(ks), True)
        bp.append(np.concatenate([gB[k] for k in pk]).mean() - np.concatenate([gA[k] for k in pk]).mean())
    print(f"  paired-POOLED ΔB-A cluster50k=[{np.percentile(bp,2.5):+.3f},{np.percentile(bp,97.5):+.3f}] (macro kept separately below)")
    for k in (2, 3):
        keep = npair[npair >= k].index; sub = diff.loc[keep]; lo, hi = _clci(sub)
        print(f"      >={k} pairs: subs={len(keep)} macro={sub.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
    sp = npair[npair == 1].index
    print(f"      single-pair subs={list(sp)} ΔB-A each={dict(diff.loc[sp].round(3))}; they contribute "
          f"{diff.loc[sp].sum() / len(diff):+.3f} of the macro {diff.mean():+.3f}")
    print("  NOTE: this is cue-matched DISCRIMINATION transfer, not continuous detection or neural specificity;")
    print("  improved matched discrimination here does NOT prove deployable early warning. Descriptive, underpowered (≤110 pairs).")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
