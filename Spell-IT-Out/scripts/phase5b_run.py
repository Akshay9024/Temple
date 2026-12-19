"""Run Phase 5B worker across 24 participants (6 cores), save results."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import phase5_replay as P
import phase5b_core as C

if __name__ == "__main__":
    subs = [f"sub-{i:02d}" for i in range(2, 26)]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(C.worker, subs):
            rows += res
            print(f"  done {res[0]['sub']}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(P.RAWD/"phase5/phase5b_results.csv", index=False)
    print("SAVED phase5b_results.csv", flush=True)
