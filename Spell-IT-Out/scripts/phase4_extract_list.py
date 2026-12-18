"""Parallel-extract a given participant list (already downloaded) on 6 cores."""
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import phase4_extract as P

if __name__ == "__main__":
    subs = sys.argv[1:]
    logs = pd.read_csv(P.LOG).to_dict("records") if P.LOG.exists() else []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for vlog in ex.map(P.extract_and_save, subs):
            logs = [l for l in logs if l.get("sub") != vlog.get("sub")] + [vlog]
            pd.DataFrame(logs).to_csv(P.LOG, index=False)
            print(f"extracted {vlog.get('sub')}: {vlog.get('status')}", flush=True)
    print("LIST EXTRACTION DONE", flush=True)
