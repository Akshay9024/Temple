"""Parallel download (6 workers, atomic) for participants not yet extracted, then sequential extract."""
import os, shutil, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import phase4_extract as P

ALL = [f"sub-{i:02d}" for i in range(1, 26)]
needed = [s for s in ALL if not (P.FEAT / f"{s}_p2.csv").exists()]
print("needed:", needed, flush=True)

# clear any partial raw for needed participants (keep extracted ones untouched)
for s in needed:
    if s != "sub-01":
        shutil.rmtree(P.raw_dir(s), ignore_errors=True)

tasks = []
for s in needed:
    d = P.raw_dir(s); d.mkdir(parents=True, exist_ok=True)
    for fn, url in P.URLS.get(s, {}).items():
        tasks.append((d / fn, url))

def dl(t):
    fp, url = t
    tmp = fp.with_suffix(fp.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, fp)
    return fp.name

print(f"downloading {len(tasks)} files with 6 workers ...", flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    for i, name in enumerate(ex.map(dl, tasks), 1):
        print(f"  [{i}/{len(tasks)}] {name}", flush=True)
print("ALL DOWNLOADS DONE -> extracting", flush=True)

P.main(ALL)   # skips extracted, extracts the rest (files already present)
