"""Builds data/*.csv from the original downloads placed in data/raw.

UNSW-NB15: the two partition files of the official release (the larger file, 175,341 rows, is the training set).
NF-BoT-IoT: the per-attack files NF-BoT-IoT-DoS.csv, NF-BoT-IoT-DDoS.csv and NF-BoT-IoT-Recon.csv of the NetFlow v1 release.
NF-ToN-IoT: the per-attack files NF-ToN-IoT-DoS.csv, NF-ToN-IoT-Malware.csv and NF-ToN-IoT-Scan.csv of the same release.

For the two NetFlow corpora the files are concatenated, records that are identical in the eight retained columns are
dropped, at most 60,000 records are kept (an equal quota per family first, the remainder at random), and the result
is divided three to one into training and test partitions, stratified by family, with a fixed seed.
"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")
OUT = Path("data")
PROTOCOLS = {"tcp": 6, "udp": 17, "icmp": 1, "icmp6": 58, "ipv6-icmp": 58, "arp": 0, "igmp": 2, "sctp": 132, "rtp": 17}


def num(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def protocol_number(x):
    if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
        return float(x)
    s = str(x).strip().lower()
    if s in PROTOCOLS:
        return float(PROTOCOLS[s])
    try:
        return float(s)
    except ValueError:
        return float(int(hashlib.sha256(s.encode()).hexdigest()[:4], 16) % 256)


def unsw():
    def convert(df):
        out = pd.DataFrame()
        out["protocol"] = df["proto"].map(protocol_number)
        out["in_bytes"] = num(df["sbytes"]).clip(lower=0)
        out["out_bytes"] = num(df["dbytes"]).clip(lower=0)
        out["in_pkts"] = num(df["spkts"]).clip(lower=0)
        out["out_pkts"] = num(df["dpkts"]).clip(lower=0)
        out["duration_ms"] = num(df["dur"]).clip(lower=0) * 1000.0
        out["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
        out["family"] = df["attack_cat"].astype(str).str.lower().replace({"normal": "benign"})
        return out
    return convert(pd.read_csv(RAW / "UNSW_NB15_testing-set.csv")), convert(pd.read_csv(RAW / "UNSW_NB15_training-set.csv"))


def netflow(files, seed=13, max_total=60000, test_frac=0.25):
    parts = []
    for name in files:
        df = pd.read_csv(RAW / name)
        out = pd.DataFrame()
        out["protocol"] = num(df["PROTOCOL"])
        out["in_bytes"] = num(df["IN_BYTES"]).clip(lower=0)
        out["out_bytes"] = num(df["OUT_BYTES"]).clip(lower=0)
        out["in_pkts"] = num(df["IN_PKTS"]).clip(lower=0)
        out["out_pkts"] = num(df["OUT_PKTS"]).clip(lower=0)
        out["duration_ms"] = num(df["FLOW_DURATION_MILLISECONDS"]).clip(lower=0)
        out["label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype(int)
        out["family"] = df["Attack"].astype(str).str.lower()
        parts.append(out)
    df = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    if len(df) > max_total:
        rng = np.random.default_rng(seed)
        quota = max(200, max_total // max(1, df["family"].nunique()))
        chosen = []
        for _, g in df.groupby("family"):
            chosen.extend(rng.choice(g.index.to_numpy(), size=min(len(g), quota), replace=False).tolist())
        chosen = list(dict.fromkeys(chosen))
        if len(chosen) < max_total:
            rest = np.setdiff1d(df.index.to_numpy(), np.asarray(chosen, dtype=int))
            chosen.extend(rng.choice(rest, size=min(max_total - len(chosen), len(rest)), replace=False).tolist())
        df = df.loc[chosen[:max_total]].reset_index(drop=True)
    strat = df["family"] if df["family"].value_counts().min() >= 2 else df["label"]
    tr, te = train_test_split(df, test_size=test_frac, random_state=seed, stratify=strat)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    corpora = {"unsw_nb15": unsw(),
               "nf_bot_iot": netflow(["NF-BoT-IoT-DoS.csv", "NF-BoT-IoT-DDoS.csv", "NF-BoT-IoT-Recon.csv"]),
               "nf_ton_iot": netflow(["NF-ToN-IoT-DoS.csv", "NF-ToN-IoT-Malware.csv", "NF-ToN-IoT-Scan.csv"])}
    for stem, (tr, te) in corpora.items():
        tr.to_csv(out / f"{stem}_train.csv", index=False)
        te.to_csv(out / f"{stem}_test.csv", index=False)
        print(stem, len(tr), len(te))
