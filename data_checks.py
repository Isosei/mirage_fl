"""Properties of the processed corpora that bear on the interpretation of the results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from panelfl import data

rows = []
for corpus in data.CORPORA:
    tr, te = data.load(corpus, "data")
    key = lambda d: d[data.BASE].astype(float).round(6).astype(str).agg("|".join, axis=1)
    seen = set(key(tr))
    dup = key(te).isin(seen)
    mal = te.label == 1
    rows.append(dict(corpus=corpus, train=len(tr), test=len(te), benign_train=float((tr.label == 0).mean()),
                     test_vectors_seen_in_training=float(dup.mean()), malicious_test_vectors_seen_in_training=float(dup[mal].mean()),
                     duration_at_or_below_1ms_malicious=float((tr.duration_ms[tr.label == 1] <= 1.0).mean()),
                     duration_at_or_below_1ms_benign=float((tr.duration_ms[tr.label == 0] <= 1.0).mean()),
                     duration_at_counter_limit=float((tr.duration_ms >= 4.29e6).mean())))
out = pd.DataFrame(rows)
out.to_csv("results/table_data_checks.csv", index=False)
print(out.round(3).to_string(index=False))
runs = pd.DataFrame([json.loads(l) for l in open("results/runs.jsonl")])
print("mean seconds per federated run", round(runs.secs.dropna().mean(), 1))
for corpus in ("UNSW-NB15",):
    tr, te = data.load(corpus, "data")
    counts = [int((data.split(tr, te, s)[0].family == "reconnaissance").sum()) for s in range(2026, 2036)]
    print("reconnaissance records in the 500-record panel per seed", counts, "in the first 50", [int((data.split(tr, te, s)[0].family.iloc[:50] == "reconnaissance").sum()) for s in range(2026, 2036)])
