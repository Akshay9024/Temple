"""Fast finish: 10-worker parallel download of MISSING files + 6-core parallel extraction."""
import os, urllib.request
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import pandas as pd
import phase4_extract as P

ALL = [f"sub-{i:02d}" for i in range(1, 26)]
needed = [s for s in ALL if not (P.FEAT / f"{s}_p2.csv").exists()]


def file_ok(fp, url):
    if not fp.exists() or fp.stat().st_size == 0:
        return False
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rc"})
        exp = int(urllib.request.urlopen(req, timeout=30).headers.get("Content-Length", 0))
        return exp == 0 or fp.stat().st_size == exp
    except Exception:
        return True


def dl(t):
    fp, url = t; tmp = fp.with_suffix(fp.suffix + ".part")
    urllib.request.urlretrieve(url, tmp); os.replace(tmp, fp); return fp.name


if __name__ == "__main__":
    print("needed:", needed, flush=True)
    tasks = []
    for s in needed:
        d = P.raw_dir(s); d.mkdir(parents=True, exist_ok=True)
        for fn, url in P.URLS.get(s, {}).items():
            fp = d / fn
            if not (fp.exists() and fp.stat().st_size > 1_000_000) and not (fn.endswith((".tsv", ".json", ".vhdr", ".vmrk")) and fp.exists()):
                tasks.append((fp, url))
    print(f"downloading {len(tasks)} missing files (10 workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        for i, n in enumerate(ex.map(dl, tasks), 1):
            print(f"  dl [{i}/{len(tasks)}] {n}", flush=True)
    print("DOWNLOADS DONE -> parallel extract (6 cores)", flush=True)
    logs = pd.read_csv(P.LOG).to_dict("records") if P.LOG.exists() else []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for vlog in ex.map(P.extract_and_save, needed):
            logs = [l for l in logs if l.get("sub") != vlog.get("sub")] + [vlog]
            pd.DataFrame(logs).to_csv(P.LOG, index=False)
            print(f"  extracted {vlog.get('sub')}: {vlog.get('status')}", flush=True)
    print("ALL DONE", flush=True)
