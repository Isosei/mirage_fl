"""Loading of the flow corpora, the capped sample of each run and the split into a server panel and client shards."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = ["protocol", "in_bytes", "out_bytes", "in_pkts", "out_pkts", "duration_ms"]
FEATURES = BASE + ["pkt_rate", "byte_rate"]
CORPORA = {"UNSW-NB15": "unsw_nb15", "NF-BoT-IoT": "nf_bot_iot", "NF-ToN-IoT": "nf_ton_iot"}
PANEL_SLOTS = 500


def derive_features(df):
    """Add packet and byte rates, with the duration floored at one millisecond."""
    x = df.copy()
    num = lambda c: pd.to_numeric(x[c], errors="coerce").fillna(0).to_numpy(float)
    dur = np.maximum(num("duration_ms") / 1000.0, 1e-3)
    x["pkt_rate"] = (num("in_pkts") + num("out_pkts")) / dur
    x["byte_rate"] = (num("in_bytes") + num("out_bytes")) / dur
    return x


def load(corpus, data_dir):
    stem = CORPORA[corpus]
    d = Path(data_dir)
    return derive_features(pd.read_csv(d / f"{stem}_train.csv")), derive_features(pd.read_csv(d / f"{stem}_test.csv"))


def capped_sample(df, n, seed, floor=20):
    """Draw n records in proportion to the family sizes while keeping at least `floor` records of every family."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keys = df["family"].astype(str) + "|" + df["label"].astype(str)
    counts = keys.value_counts()
    alloc = {k: max(floor, int(round(n * v / len(df)))) for k, v in counts.items()}
    while sum(alloc.values()) > n:
        k = max(alloc, key=alloc.get)
        if alloc[k] <= floor:
            break
        alloc[k] -= 1
    chosen = []
    for k, g in df.groupby(keys):
        chosen.extend(rng.choice(g.index.to_numpy(), size=min(len(g), alloc[k]), replace=False).tolist())
    if len(chosen) < n:
        rest = np.setdiff1d(df.index.to_numpy(), np.asarray(chosen, dtype=int))
        chosen.extend(rng.choice(rest, size=min(n - len(chosen), len(rest)), replace=False).tolist())
    return df.loc[chosen[:n]].sample(frac=1, random_state=seed).reset_index(drop=True)


def dirichlet_partition(df, k, alpha, seed, min_n=100):
    """Split the records of every label and family among k clients with Dirichlet proportions."""
    rng = np.random.default_rng(seed)
    strata = (df["label"].astype(str) + "|" + df["family"].astype(str)).to_numpy()
    buckets = [[] for _ in range(k)]
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        cuts = rng.multinomial(len(idx), rng.dirichlet(np.ones(k) * alpha))
        pos = 0
        for i, c in enumerate(cuts):
            buckets[i].extend(idx[pos:pos + c].tolist())
            pos += c
    for i in np.argsort([len(b) for b in buckets]):
        while len(buckets[i]) < min_n:
            j = int(np.argmax([len(b) for b in buckets]))
            if j == i or len(buckets[j]) <= min_n:
                break
            buckets[i].append(buckets[j].pop())
    for b in buckets:
        rng.shuffle(b)
    return buckets


def split(train, test, seed, k=20, alpha=0.5, train_cap=14000, test_cap=5000):
    """Return the 500 reserved panel records, the client pool, the client index lists and the test sample.

    The panel of a run is a prefix of the reserved records, so that the client shards do not depend on the panel size.
    """
    tr = capped_sample(train, train_cap, seed)
    te = capped_sample(test, test_cap, seed + 991)
    order = np.random.default_rng(seed + 17).permutation(len(tr))
    panel = tr.iloc[order[:PANEL_SLOTS]].reset_index(drop=True)
    pool = tr.iloc[order[PANEL_SLOTS:]].reset_index(drop=True)
    return panel, pool, dirichlet_partition(pool, k, alpha, seed + 33), te
