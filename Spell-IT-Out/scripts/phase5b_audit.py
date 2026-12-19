"""Phase-5B scoring audit. Preserves all prior outputs; writes only phase5b_audit_* / phase5b_part1_corrected.
Modes:
  part1   independent reproduction of the run-3 timing reference measurements (annotation arithmetic).
  rescore regenerate run-3 alarms deterministically at the FROZEN thresholds (phase5b_results.csv) and
          rescore under the ORIGINAL (P0) and CORRECTED (P2) exclusion policies. Parallel (6 workers).
  report  aggregate the rescore CSVs: P0 vs P2, participant-bootstrap 95% CIs, pooled hit-level warnings.
rescore/report take an optional 2nd argument: `frozen` (default; 4ch+EOG, phase5b_audit_*) or `2ch`
(4ch reference + Cz/C3 2ch from phase5b_2ch_results.csv -> phase5b_2ch_*; adds paired 2ch-4ch participant bootstrap).

P0 = deployed scorer (speech-excluded = [first_repetition_word, trial_end]; fixation guessed 1.5 s).
P2 = speech-excluded = union of annotated spoken tokens (repetition_word + syllabification_syllable,
     actual durations, GUARD each side); every non-positive, non-token instant is an eligible negative,
     so inter-token pauses inside the paced production region become eligible negatives.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import phase5_replay as P
import phase5b_core as C

GUARD = 0.1
RES = Path(__file__).resolve().parent.parent / "results"
RESULTS = RES / "phase5b_results.csv"
SUBS = [f"sub-{i:02d}" for i in range(2, 26)]
SETS = {"frozen": dict(models=C.FROZEN, results=RESULTS, stem="phase5b_audit"),
        "2ch": dict(models=("4ch_b40", "2ch_b40"), results=RES / "phase5b_2ch_results.csv", stem="phase5b_2ch")}


def _union(ivs):
    ivs = sorted((lo, hi) for lo, hi in ivs if hi > lo); tot = 0.0; cur = None
    for lo, hi in ivs:
        if cur is None or lo > cur[1]:
            if cur: tot += cur[1] - cur[0]
            cur = [lo, hi]
        else: cur[1] = max(cur[1], hi)
    if cur: tot += cur[1] - cur[0]
    return tot


def part1():
    rows = []
    for s in SUBS:
        e = P.events(s, 3); e["duration"] = pd.to_numeric(e["duration"])
        A = Brep = Bsyl = Cc = Dd = Ee = syltask = 0.0
        for ti, g in e.groupby("trial_index"):
            if ti == "trial_type": continue
            rw = g[g.trial_type == "repetition_word"]; ss = g[g.trial_type == "syllabification_syllable"]
            lw = g[g.trial_type == "listening_word"]; cue = g[g.trial_type == "repetition_cue"].onset
            te = g[g.trial_type == "trial_end"].onset; fx = g[g.trial_type == "fixation"]
            if len(rw) == 0 or len(cue) == 0: continue
            on = float(rw.onset.min()); cue0 = float(cue.iloc[0])
            end = float(te.iloc[0]) if len(te) else on + 5
            rep_iv = [(float(o), float(o + d)) for o, d in zip(rw.onset, rw.duration)]
            syl_iv = [(float(o), float(o + d)) for o, d in zip(ss.onset, ss.duration)]
            A += end - on; Brep += _union(rep_iv); Bsyl += _union(rep_iv + syl_iv); Dd += on - cue0
            if len(ss): syltask += end - float(ss.onset.min())
            if len(lw): Cc += cue0 - float((lw.onset + lw.duration).max())
            if len(fx): Ee += _union([(float(o), float(o + d)) for o, d in zip(fx.onset, fx.duration)])
        rows.append(dict(sub=s, prod_region_min=A / 60, spoken_tokens_min=Bsyl / 60, rep_tokens_min=Brep / 60,
                         read_gap_min=Cc / 60, prep_min=Dd / 60, fixation_min=Ee / 60, syllab_span_min=syltask / 60,
                         inter_token_pause_min=(A - Bsyl) / 60))
    T = pd.DataFrame(rows); T.round(3).to_csv(RES / "phase5b_part1_corrected.csv", index=False)
    s = T.sum()
    print(f"[part1] prod-region(=current 'speech')={s.prod_region_min:.2f}  spoken-tokens={s.spoken_tokens_min:.2f}  "
          f"read-gap={s.read_gap_min:.2f}  prep={s.prep_min:.2f}  fixation={s.fixation_min:.2f}  "
          f"syllab-span={s.syllab_span_min:.2f}  inter-token-pause={s.inter_token_pause_min:.2f} (min)")
    print(f"[part1] saved {RES/'phase5b_part1_corrected.csv'}")


def masks(sub):
    e = P.events(sub, 3); e["duration"] = pd.to_numeric(e["duration"])
    tgt, fix15, lis, prep, speech = P.timeline(e)
    fix_real, read_gap, spoken = [], [], []
    for ti, g in e.groupby("trial_index"):
        if ti == "trial_type": continue
        rw = g[g.trial_type == "repetition_word"]; ss = g[g.trial_type == "syllabification_syllable"]
        lw = g[g.trial_type == "listening_word"]; cue = g[g.trial_type == "repetition_cue"].onset
        fx = g[g.trial_type == "fixation"]
        if len(rw) == 0 or len(cue) == 0: continue
        for o, d in zip(fx.onset, fx.duration): fix_real.append((float(o), float(o + d)))
        if len(lw): read_gap.append((float((lw.onset + lw.duration).max()), float(cue.iloc[0])))
        for df in (rw, ss):
            for o, d in zip(df.onset, df.duration): spoken.append((float(o) - GUARD, float(o + d) + GUARD))
    return tgt, fix15, lis, prep, speech, fix_real, read_gap, spoken


def _score_p2(al, tgt, fix_real, lis, read_gap, prep, prod, spoken, t0, t1):
    al = np.array(al); posw = [(on - 0.5, on) for on in tgt]
    inany = lambda a, ivs: any(lo <= a < hi for lo, hi in ivs)
    excl = posw + spoken; det = 0; warns = []
    for on in tgt:
        cand = [a for a in al if on - 0.5 <= a < on]
        if cand: det += 1; warns.append(on - min(cand))
    fa = dict(fixation=0, listening=0, reading_gap=0, prep=0, task_pause=0, other=0)
    for a in al:
        if inany(a, excl): continue
        if inany(a, fix_real): fa["fixation"] += 1
        elif inany(a, lis): fa["listening"] += 1
        elif inany(a, read_gap): fa["reading_gap"] += 1
        elif inany(a, prep): fa["prep"] += 1
        elif inany(a, prod): fa["task_pause"] += 1
        else: fa["other"] += 1
    neg = (t1 - t0) - P._union_dur(excl, t0, t1)
    acc = list(excl); exp = {}
    for name, ivs in [("fixation", fix_real), ("listening", lis), ("reading_gap", read_gap),
                      ("prep", prep), ("task_pause", prod)]:
        before = P._union_dur(acc, t0, t1); acc = acc + ivs
        exp[name] = (P._union_dur(acc, t0, t1) - before) / 60
    exp["other"] = max(neg / 60 - sum(exp.values()), 0.0)
    return det, warns, fa, max(neg, 1e-6) / 60, exp


def run_sub(sub, S):
    frozen = pd.read_csv(S["results"]); frozen["target"] = frozen["target"].astype(str)
    c12 = P.base[sub][P.base[sub].run.isin([1, 2])]
    F3, tv3, dur3 = C.stream(sub, 3)
    tgt, fix15, lis, prep, speech, fix_real, read_gap, spoken = masks(sub)
    t0, t1 = tv3[0], tv3[-1]; out = []; warns_d = []
    for m in S["models"]:
        idx = C.MODELS[m]
        scD, lrD = C.fit(c12, C.COLS[m]); prob3 = lrD.predict_proba(scD.transform(F3[:, idx]))[:, 1]
        for t in ["0.5", "1.0", "2.0"]:
            thr = float(frozen[(frozen["sub"] == sub) & (frozen.model == m) & (frozen.target == t)].thr.iloc[0])
            al = P.detect(prob3, tv3, thr=thr)
            d0, w0, fa0, neg0, _ = P.score(al, tgt, fix15, lis, prep, speech, t0, t1)
            d2, w2, fa2, neg2, exp2 = _score_p2(al, tgt, fix_real, lis, read_gap, prep, speech, spoken, t0, t1)
            out.append(dict(sub=sub, model=m, target=t, thr=thr, n_alarms=len(al), n_onsets=len(tgt), dur_min=dur3 / 60,
                            hits0=d0, fa0=sum(fa0.values()), neg0_min=neg0,
                            hits2=d2, fa2=sum(fa2.values()), neg2_min=neg2,
                            **{f"fa2_{k}": v for k, v in fa2.items()}, **{f"exp2_{k}": v for k, v in exp2.items()}))
            for w in w0: warns_d.append(dict(sub=sub, model=m, target=t, warn_ms=w * 1000))
    return out, warns_d


def rescore(S):
    from concurrent.futures import ProcessPoolExecutor
    rows = []; wd = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r, w in ex.map(run_sub, SUBS, [S] * len(SUBS)):
            rows += r; wd += w; print("  done", r[0]["sub"], flush=True)
    pd.DataFrame(rows).to_csv(RES / f"{S['stem']}_rescore.csv", index=False)
    pd.DataFrame(wd).to_csv(RES / f"{S['stem']}_warns.csv", index=False)
    print(f"[rescore] saved {S['stem']}_rescore.csv + {S['stem']}_warns.csv")


def report(S):
    rng = np.random.default_rng(0)
    A = pd.read_csv(RES / f"{S['stem']}_rescore.csv"); A["target"] = A["target"].astype(str)
    W = pd.read_csv(RES / f"{S['stem']}_warns.csv"); W["target"] = W["target"].astype(str)

    def ci(d, num, den, n=2000):
        g = d.groupby("sub")[[num, den]].sum(); subs = g.index.values; v = []
        for _ in range(n):
            s = rng.choice(subs, len(subs), True); gd = g.loc[s, den].sum()
            v.append(g.loc[s, num].sum() / gd if gd else np.nan)
        v = np.array([x for x in v if np.isfinite(x)]); return np.percentile(v, 2.5), np.percentile(v, 97.5)

    for pol, h, fa, neg in [("P0 original", "hits0", "fa0", "neg0_min"), ("P2 corrected", "hits2", "fa2", "neg2_min")]:
        print(f"\n#### {pol} ####")
        print(f"{'model':8} {'tgt':4} {'hits':>4} {'FA':>4} {'recall[95CI]':>20} {'FA/elig-min[95CI]':>21} "
              f"{'unmatch/recmin':>13} {'prec_elig':>9} {'prec_all':>8}")
        for mod in S["models"]:
            for t in ["0.5", "1.0", "2.0"]:
                d = A[(A.model == mod) & (A.target == t)]; on = d.n_onsets.sum(); hh = d[h].sum(); ff = d[fa].sum()
                ng = d[neg].sum(); al = d.n_alarms.sum()
                rl, rh = ci(d.rename(columns={h: "n", "n_onsets": "d"}), "n", "d")
                fl, fh = ci(d.rename(columns={fa: "n", neg: "d"}), "n", "d")
                pe = hh / (hh + ff) if hh + ff else np.nan
                print(f"{mod:8} {t:4} {hh:4d} {ff:4d} {hh/on:7.3f}[{rl:.3f},{rh:.3f}] {ff/ng:8.2f}[{fl:.2f},{fh:.2f}] "
                      f"{(al-hh)/d.dur_min.sum():13.2f} {pe:9.3f} {hh/al if al else np.nan:8.3f}")
    print("\n#### pooled hit-level warnings (policy-independent) ####")
    for mod in S["models"]:
        for t in ["0.5", "1.0", "2.0"]:
            w = W[(W.model == mod) & (W.target == t)].warn_ms.values; on = 480
            if not len(w): continue
            med = np.median(w); iqr = np.percentile(w, 75) - np.percentile(w, 25)
            pmm = W[(W.model == mod) & (W.target == t)].groupby("sub").warn_ms.median().median()
            r = {k: (w >= k).sum() for k in (50, 100, 200, 300)}
            print(f"{mod} t={t}: hits={len(w)} pooled_med={med:.0f}ms IQR={iqr:.0f}ms | part-med-of-med={pmm:.0f}ms | "
                  f"recall@>=50/100/200/300ms={r[50]/on:.3f}/{r[100]/on:.3f}/{r[200]/on:.3f}/{r[300]/on:.3f}")

    print("\n#### participant-level JOINT operational success at each frozen threshold (descriptive; thresholds unchanged) ####")
    print("   budget = participant's FA/elig-min <= target (zero-alarm participants count); +detect = budget AND >=1 hit;")
    print("   +warn100 = budget AND >=1 hit with simulated warning >=100 ms. Hits/warnings are policy-independent; only the FA denominator differs.")
    print(f"   {'model':8} {'tgt':4} | {'P0 budget':>9} {'+detect':>8} {'+warn100':>9} | {'P2 budget':>9} {'+detect':>8} {'+warn100':>9}  (of {A['sub'].nunique()} participants)")
    for mod in S["models"]:
        for t in ["0.5", "1.0", "2.0"]:
            d = A[(A.model == mod) & (A.target == t)]
            w100 = W[(W.model == mod) & (W.target == t) & (W.warn_ms >= 100)].groupby("sub").size()
            has_w = d["sub"].map(w100).fillna(0).to_numpy() >= 1
            cells = []
            for fa, neg, h in [("fa0", "neg0_min", "hits0"), ("fa2", "neg2_min", "hits2")]:
                ok = ((d[fa] / d[neg]) <= float(t) + 1e-12).to_numpy()
                cells += [int(ok.sum()), int((ok & (d[h].to_numpy() >= 1)).sum()), int((ok & has_w).sum())]
            print(f"   {mod:8} {t:4} | {cells[0]:9d} {cells[1]:8d} {cells[2]:9d} | {cells[3]:9d} {cells[4]:8d} {cells[5]:9d}")
    if "2ch_b40" in S["models"]:
        paired(A, W)


def paired(A, W, base="4ch_b40", alt="2ch_b40", B=50_000, seed=0):
    """Paired participant-cluster bootstrap (B resamples of the 24 participants, identical for both montages,
    all targets and all metrics). Pooled ratio-of-sums statistics; weighted pooled hit-level median warning."""
    assert (A.hits0 == A.hits2).all()
    n = len(SUBS); Cn = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B)

    def ratio(num, den):
        d = Cn @ den; return np.where(d > 0, (Cn @ num) / np.where(d > 0, d, 1), np.nan)

    def wmed(w, si):
        o = np.argsort(w, kind="stable"); v = w[o]; cw = np.cumsum(Cn[:, si[o]], axis=1); T = cw[:, -1]
        lo = v[(cw >= np.ceil(T / 2)[:, None]).argmax(1)]; hi = v[(cw >= (np.floor(T / 2) + 1)[:, None]).argmax(1)]
        return np.where(T > 0, (lo + hi) / 2, np.nan)

    def ci(x): return np.nanpercentile(x, [2.5, 97.5])

    print(f"\n#### PAIRED {alt} - {base}: participant-cluster bootstrap, B={B}, seed={seed}, identical resamples for both montages; "
          f"pooled statistics; EXPLORATORY (no multiplicity adjustment across 3 targets x 7 metrics) ####")
    print("   recall = hits/480; prec_all = hits/ALL emitted alarms; w>=100 = hits with simulated warning >=100 ms /480;")
    print("   FA/min = pooled FA / pooled eligible minutes (P0 deployed scorer; P2 spoken-token +-100 ms guard);")
    print("   med warn = pooled hit-level median (ms); zero-hit = participants (of 24) with no detected onset. Resample draws without a defined value are dropped.")
    for t in ["0.5", "1.0", "2.0"]:
        M = {}
        for m in (base, alt):
            d = A[(A.model == m) & (A.target == t)].set_index("sub").loc[SUBS]
            w = W[(W.model == m) & (W.target == t)].copy(); w["si"] = w["sub"].map({s: i for i, s in enumerate(SUBS)})
            n100 = w[w.warn_ms >= 100].groupby("sub").size().reindex(SUBS, fill_value=0).to_numpy(float)
            on = d.n_onsets.to_numpy(float); h = d.hits0.to_numpy(float)
            st = {"recall": (h, on), "prec_all": (h, d.n_alarms.to_numpy(float)), "w>=100": (n100, on),
                  "FA/min P0": (d.fa0.to_numpy(float), d.neg0_min.to_numpy(float)),
                  "FA/min P2": (d.fa2.to_numpy(float), d.neg2_min.to_numpy(float))}
            r = {k: (a.sum() / b.sum() if b.sum() else np.nan, ratio(a, b)) for k, (a, b) in st.items()}
            r["med warn"] = (np.median(w.warn_ms) if len(w) else np.nan,
                             wmed(w.warn_ms.to_numpy(float), w.si.to_numpy(int)) if len(w) else np.full(B, np.nan))
            z = (h == 0).astype(float); r["zero-hit"] = (z.sum(), Cn @ z)
            M[m] = (r, h)
        print(f"\n  target {t} FA/min    {base:>26} {alt:>26} {alt + '-' + base:>30}")
        for k in ["recall", "prec_all", "w>=100", "med warn", "FA/min P0", "FA/min P2", "zero-hit"]:
            (pb, db), (pa, da) = M[base][0][k], M[alt][0][k]; dd = da - db; f = 1 if k in ("med warn", "zero-hit") else 3 if k != "FA/min P0" and k != "FA/min P2" else 2
            cb, ca, cd = ci(db), ci(da), ci(dd)
            print(f"    {k:10} {pb:10.{f}f} [{cb[0]:.{f}f},{cb[1]:.{f}f}] {pa:10.{f}f} [{ca[0]:.{f}f},{ca[1]:.{f}f}] {pa - pb:+10.{f}f} [{cd[0]:+.{f}f},{cd[1]:+.{f}f}]"
                  f"{'' if np.isfinite(dd).all() else f'  (valid draws {np.isfinite(dd).mean():.3f})'}")
        hb, ha = M[base][1], M[alt][1]
        print(f"    participants by detected onsets, {alt} vs {base}: more={int((ha > hb).sum())} equal={int((ha == hb).sum())} fewer={int((ha < hb).sum())}"
              f" | participants contributing >=1 hit: {base}={int((hb > 0).sum())} {alt}={int((ha > 0).sum())}"
              f" (med-warn intervals are degenerate when one participant supplies all hits)")


def worker_oof(sub):
    """Recompute the actual OOF calibration curves (run1<->run2 pooled) per model, per threshold."""
    cal = P.base[sub]; r1 = cal[cal.run == 1]; r2 = cal[cal.run == 2]
    F1, tv1, _ = C.stream(sub, 1); F2, tv2, _ = C.stream(sub, 2)
    tl1 = P.timeline(P.events(sub, 1)); tl2 = P.timeline(P.events(sub, 2))
    ntg = len(tl1[0]) + len(tl2[0]); out = []
    for m in C.FROZEN:
        idx = C.MODELS[m]; cols = C.COLS[m]
        scA, lrA = C.fit(r1, cols); prob2 = lrA.predict_proba(scA.transform(F2[:, idx]))[:, 1]
        scB, lrB = C.fit(r2, cols); prob1 = lrB.predict_proba(scB.transform(F1[:, idx]))[:, 1]
        for th in C.GRID:
            _, d1, _, f1, n1, _ = C.eval_thr(prob1, tv1, tl1, th)
            _, d2, _, f2, n2, _ = C.eval_thr(prob2, tv2, tl2, th)
            out.append(dict(sub=sub, model=m, thr=round(float(th), 2),
                            oof_sens=(d1 + d2) / ntg, oof_fa=(sum(f1.values()) + sum(f2.values())) / (n1 + n2)))
    return out


def oof():
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(worker_oof, SUBS):
            rows += r; print("  done", r[0]["sub"], flush=True)
    O = pd.DataFrame(rows); O.to_csv(RES / "phase5b_oof_curves.csv", index=False)
    print("[oof] saved phase5b_oof_curves.csv"); oof_report(O)


def oof_report(O=None):
    if O is None:
        O = pd.read_csv(RES / "phase5b_oof_curves.csv")
    A = pd.read_csv(RES / "phase5b_audit_rescore.csv"); A["target"] = A["target"].astype(str)
    stored = pd.read_csv(RESULTS); stored["target"] = stored["target"].astype(str)
    print(f"\n#### Threshold-fallback verification from ACTUAL OOF curves ####")
    for m in ["4ch_b40", "EOG_b40"]:
        for tgt in [0.5, 1.0, 2.0]:
            fb = []; feas_sel = {}; val = 0
            for s in SUBS:
                c = O[(O["sub"] == s) & (O.model == m)].sort_values("thr")
                feasible = c[c.oof_fa <= tgt]
                infeasible = len(feasible) == 0  # even min-FA (highest thr) OOF FA > target
                if infeasible:
                    fb.append(s)
                else:
                    sel = feasible.loc[feasible.oof_sens.idxmax()].thr  # max sens among feasible
                    feas_sel[s] = sel
                st = stored[(stored["sub"] == s) & (stored.model == m) & (stored.target == str(tgt))].thr.iloc[0]
                exp = 0.98 if infeasible else feas_sel[s]
                val += abs(round(exp, 2) - round(float(st), 2)) < 1e-9
            # sensitivity: disable infeasible detectors (0 hits / 0 FA for those subs)
            d = A[(A.model == m) & (A.target == str(tgt))]
            hits_all = d.hits0.sum(); fa_all = d.fa0.sum(); neg_all = d.neg0_min.sum()
            dd = d[~d["sub"].isin(fb)]
            hits_dis = dd.hits0.sum(); fa_dis = dd.fa0.sum(); neg_dis = dd.neg0_min.sum()
            cov = len(dd) / len(d)
            print(f"  {m} tgt={tgt}: fallback(infeasible@OOF)={len(fb)}/24 {sorted(fb) if fb else ''} "
                  f"| selection matches stored thr: {val}/24")
            print(f"      as-run(θ=0.98 kept): recall={hits_all/480:.3f}  FA/min(full-cohort,total exp {neg_all:.2f}min)={fa_all/neg_all:.3f}")
            print(f"      disable-infeasible: recall={hits_dis/480:.3f}  FA={fa_dis} | "
                  f"full-cohort FA/min (UNCHANGED total exp {neg_all:.2f}min)={fa_dis/neg_all:.3f} | "
                  f"active-only FA/min (exp {neg_dis:.2f}min)={fa_dis/neg_dis:.3f} | coverage={cov:.2f} ({len(dd)}/{len(d)} active) "
                  f"[Δrecall={hits_dis/480-hits_all/480:+.3f}]")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "report"
    S = SETS[sys.argv[2] if len(sys.argv) > 2 else "frozen"]
    {"part1": part1, "rescore": lambda: rescore(S), "report": lambda: report(S), "oof": oof, "oof_report": oof_report}[mode]()
