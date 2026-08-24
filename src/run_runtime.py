from pathlib import Path
import time
import pandas as pd
import torch
from mirage_fl import load_processed, run_federated

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'raw' / 'runtime_microbenchmark.csv'
METHODS = ['FedAvg', 'Krum', 'GeoMedian', 'FLTrust', 'MIRAGE-FL']


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_processed(ROOT / 'data' / 'processed')
    tr, te = data['UNSW-NB15']
    rows = []
    # One warm-up call is excluded from timing.
    run_federated(tr, te, 'FedAvg', 7000, rounds=1, train_cap=4000, test_cap=1000,
                  challenge_n=200, client_step_n=128, alpha=.5, k_clients=20, mal_frac=.2)
    for method in METHODS:
        for rep in range(3):
            t0 = time.perf_counter()
            run_federated(tr, te, method, 9000 + rep, rounds=5, train_cap=14000, test_cap=5000,
                          challenge_n=500, client_step_n=256, alpha=.5, k_clients=20, mal_frac=.2)
            rows.append({'domain': 'UNSW-NB15', 'method': method, 'repeat': rep,
                         'seconds': time.perf_counter() - t0})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).groupby('method').seconds.agg(['mean', 'std']))


if __name__ == '__main__':
    main()
