"""PHASE 4 extractor — download + verify + feature-cache for sub-01..25 (resumable, incremental).
Writes per-participant Phase-2 and fixed-cue feature CSVs + a verification log. No modeling here.
Frozen pipeline: causal per-window filtering (3 s pre-context, sosfilt_zi init), WIN=0.5 s.
"""
import os, sys, json, traceback, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, iirnotch, tf2sos
import mne

BASE = Path("/Volumes/Ak_T7/Temple/data/spellitout")
FEAT = BASE / "phase4" / "features"; FEAT.mkdir(parents=True, exist_ok=True)
LOG = BASE / "phase4" / "verify_log.csv"
# Download URLs are optional: the raw is already local, so (re)download is a no-op. Load the list if present,
# else {}. Do NOT fail import on a missing scratchpad file (prevents a hard import-time dependency). Override
# with env DS008968_URLS.
_URLJSON = os.environ.get("DS008968_URLS", "/private/tmp/claude-501/s/346710092405/scratchpad/ds008968_all_urls.json")
URLS = json.load(open(_URLJSON)) if os.path.exists(_URLJSON) else {}
CH = ["FCz", "Cz", "C3", "C4", "EOG"]; WIN, CTX, DEC = 0.5, 3.0, 0.25


def raw_mtime(sub):
    """Max mtime of the participant's run .eeg files (for stale-cache provenance)."""
    d = BASE / "sub-01" if sub == "sub-01" else BASE / "raw" / sub
    ms = [os.path.getmtime(p) for p in d.glob(f"{sub}_ses-01_task-overt_run-0*_eeg.eeg")]
    return max(ms) if ms else 0.0


def cache_fresh(sub, *cache_files):
    """True iff every cache exists AND is newer than the raw (guards against stale-cache reuse)."""
    rm = raw_mtime(sub)
    return all(f.exists() and f.stat().st_size > 0 and os.path.getmtime(f) >= rm for f in cache_files)


def atomic_to_csv(df, path):
    """Write then os.replace, so a cache file is never left half-written."""
    tmp = Path(str(path) + ".tmp"); df.to_csv(tmp, index=False); os.replace(tmp, path)


def raw_dir(sub):
    return BASE / "sub-01" if sub == "sub-01" else BASE / "raw" / sub


def causal(sos, x): return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def ch_feats(seg_ch, sf):
    bp = butter(4, [0.1, 40], "band", fs=sf, output="sos"); low = butter(4, 5, "low", fs=sf, output="sos")
    mu = butter(4, [8, 13], "band", fs=sf, output="sos"); beta = butter(4, [13, 30], "band", fs=sf, output="sos")
    b0, a0 = iirnotch(50, 30, sf); notch = tf2sos(b0, a0)
    w = int(WIN*sf); s = slice(-w, None); xf = causal(bp, causal(notch, seg_ch))
    slow = causal(low, xf)[s]; bins = slow[:(len(slow)//5)*5].reshape(5, -1).mean(1)
    slope = np.polyfit(np.linspace(0, 1, len(slow)), slow, 1)[0]
    return list(bins) + [slope, np.log(np.mean(causal(mu, xf)[s]**2)+1e-12), np.log(np.mean(causal(beta, xf)[s]**2)+1e-12)]


def download(sub):
    d = raw_dir(sub); d.mkdir(parents=True, exist_ok=True)
    for fn, url in URLS.get(sub, {}).items():
        fp = d / fn
        if fp.exists() and fp.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(url, fp)
    return d


def feats_window(raw_pre, sf, end_t):
    """end_t in seconds; window=[end_t-WIN, end_t). Causal, 3 s pre-context. raw_pre=preloaded data (ch,N)."""
    e = int(end_t * sf); a = e - int((WIN+CTX)*sf)
    if a < 0 or e > raw_pre.shape[1]:
        return None
    seg = raw_pre[:, a:e] * 1e6
    return sum((ch_feats(seg[j], sf) for j in range(len(CH))), [])


def extract_participant(sub):
    d = download(sub)
    eegjson = json.load(open(d / f"{sub}_ses-01_task-overt_eeg.json"))
    chtsv = pd.read_csv(d / f"{sub}_ses-01_task-overt_channels.tsv", sep="\t", keep_default_na=False)
    present = {c.lower() for c in chtsv.name}
    missing = [c for c in CH if c.lower() not in present]
    vlog = dict(sub=sub, sfreq=eegjson.get("SamplingFrequency"), ref=eegjson.get("EEGReference"),
                nch=eegjson.get("EEGChannelCount"), units=chtsv.units.iloc[0] if len(chtsv) else "n/a",
                missing_channels=";".join(missing) or "none")
    if missing:
        vlog["status"] = f"SKIP missing {missing}"; return None, None, vlog

    p2rows, p5rows = [], []
    n_trials = 0; n_excl_p2 = 0; n_excl_started = 0; miss_annot = 0
    for run in (1, 2, 3):
        raw = mne.io.read_raw_brainvision(d / f"{sub}_ses-01_task-overt_run-0{run}_eeg.vhdr", preload=True, verbose="ERROR")
        sf = raw.info["sfreq"]; nmap = {c.lower(): c for c in raw.ch_names}
        order = [nmap[c.lower()] for c in CH]
        arr = raw.get_data(picks=order)                      # (5, N) in Volts
        dur = raw.n_times / sf
        ev = pd.read_csv(d / f"{sub}_ses-01_task-overt_run-0{run}_events.tsv", sep="\t", keep_default_na=False)
        ev["onset"] = pd.to_numeric(ev["onset"]); ev["duration"] = pd.to_numeric(ev["duration"], errors="coerce")
        for ti, g in ev.groupby("trial_index"):
            if ti == "n/a":
                continue
            c = g[g.trial_type == "repetition_cue"].onset; rw = g[g.trial_type == "repetition_word"].onset
            fx = g[g.trial_type == "fixation"].onset; lw = g[g.trial_type == "listening_word"]
            sid = g.stimulus_id.replace("n/a", pd.NA).dropna().unique()
            if len(c) == 0 or len(rw) == 0 or len(fx) == 0:
                miss_annot += 1; continue
            n_trials += 1
            cue = float(c.iloc[0]); onset = float(rw.min()); fix = float(fx.iloc[0]); rt = onset - cue
            sent = sid[0] if len(sid) else "NA"
            lw_last = lw.sort_values("onset").iloc[-1] if len(lw) else None
            prep_orig = cue - float(lw_last.onset) if lw_last is not None else np.nan
            prep_corr = cue - (float(lw_last.onset) + float(lw_last.duration)) if lw_last is not None and not np.isnan(lw_last.duration) else np.nan
            lastlw_dur = float(lw_last.duration) if lw_last is not None and not np.isnan(lw_last.duration) else np.nan
            # ---- Phase-2 windows ----
            for wt, lab, end_t, cueocc in [("pos", 1, onset, 1), ("pos50", 1, onset-0.05, 1), ("pos100", 1, onset-0.10, 1),
                                           ("easy", 0, fix+1.5, 0), ("anticip", 0, cue-1.0, 0)]:
                f = feats_window(arr, sf, end_t)
                if f is None:
                    if wt in ("pos", "easy", "anticip"): n_excl_p2 += 1
                    continue
                p2rows.append(dict(sub=sub, run=run, trial=int(ti), sentence=sent, wtype=wt, label=lab,
                                   cue_occurred=cueocc, **{f"f{i}": v for i, v in enumerate(f)}))
            # ---- Fixed-cue window ----
            if rt <= DEC:
                n_excl_started += 1
            else:
                f = feats_window(arr, sf, cue+DEC)
                if f is not None:
                    p5rows.append(dict(sub=sub, run=run, trial=int(ti), sentence=sent, rt=rt,
                                       label=int(rt < 0.75), prep_orig=prep_orig, prep_corr=prep_corr,
                                       lastlw_dur=lastlw_dur, **{f"f{i}": v for i, v in enumerate(f)}))
        del raw, arr
    vlog.update(status="ok", n_trials=n_trials, n_excl_p2_boundary=n_excl_p2,
                n_excl_speech_started=n_excl_started, n_missing_annot=miss_annot,
                dur_s=round(dur, 1))
    return pd.DataFrame(p2rows), pd.DataFrame(p5rows), vlog


def extract_and_save(sub):
    """Process-pool worker: extract one participant, write CSVs, return verify log."""
    p2f = FEAT / f"{sub}_p2.csv"; p5f = FEAT / f"{sub}_p5.csv"
    if cache_fresh(sub, p2f, p5f):                       # skip only if caches are newer than the raw
        return dict(sub=sub, status="skip")
    try:
        p2, p5, vlog = extract_participant(sub)
        if p2 is not None:
            atomic_to_csv(p2, p2f); atomic_to_csv(p5, p5f)
        return vlog
    except Exception:
        import traceback
        return dict(sub=sub, status="ERROR", err=traceback.format_exc()[-300:])


def main(subs):
    logs = []
    if LOG.exists():
        logs = pd.read_csv(LOG).to_dict("records")
    done = {l["sub"] for l in logs}
    for sub in subs:
        p2f = FEAT / f"{sub}_p2.csv"; p5f = FEAT / f"{sub}_p5.csv"
        if cache_fresh(sub, p2f, p5f):
            print(f"[skip] {sub} caches fresh (newer than raw)", flush=True); continue
        try:
            print(f"[extract] {sub} ...", flush=True)
            p2, p5, vlog = extract_participant(sub)
            if p2 is not None:
                atomic_to_csv(p2, p2f); atomic_to_csv(p5, p5f)
            logs = [l for l in logs if l.get("sub") != sub] + [vlog]
            pd.DataFrame(logs).to_csv(LOG, index=False)
            print(f"[done] {sub}: {vlog}", flush=True)
        except Exception:
            print(f"[FAIL] {sub}\n{traceback.format_exc()}", flush=True)
            logs = [l for l in logs if l.get("sub") != sub] + [dict(sub=sub, status="ERROR")]
            pd.DataFrame(logs).to_csv(LOG, index=False)
    print("ALL PARTICIPANTS PROCESSED", flush=True)


if __name__ == "__main__":
    subs = [f"sub-{i:02d}" for i in range(1, 26)]
    main(subs)
