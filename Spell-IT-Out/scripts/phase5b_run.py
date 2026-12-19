"""Run Phase 5B worker across 24 participants (6 cores), save results.
  (no arg)  frozen set (4ch, EOG)            -> data-side phase5/phase5b_results.csv
  2ch       4ch reference + Cz/C3 2ch (b40)  -> results/phase5b_2ch_results.csv (existing results untouched)"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import phase5_replay as P
import phase5b_core as C

if __name__ == "__main__":
    two = sys.argv[1:] == ["2ch"]
    models = ("4ch_b40", "2ch_b40") if two else C.FROZEN
    dest = Path(__file__).resolve().parent.parent/"results/phase5b_2ch_results.csv" if two else P.RAWD/"phase5/phase5b_results.csv"
    subs = [f"sub-{i:02d}" for i in range(2, 26)]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(C.worker, subs, [models]*len(subs)):
            rows += res
            print(f"  done {res[0]['sub']}", flush=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"SAVED {dest}", flush=True)
