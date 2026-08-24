from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROC = ROOT / 'data' / 'processed'


def _safe_num(s):
    return pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0)


def proto_to_num(x):
    if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
        return float(x)
    s = str(x).strip().lower()
    mp = {'tcp': 6, 'udp': 17, 'icmp': 1, 'icmp6': 58, 'ipv6-icmp': 58,
          'arp': 0, 'igmp': 2, 'sctp': 132, 'rtp': 17}
    if s in mp:
        return float(mp[s])
    try:
        return float(s)
    except Exception:
        return float(int(hashlib.sha256(s.encode()).hexdigest()[:4], 16) % 256)


def load_unsw():
    # The retained mirror filenames have the larger official training split under
    # "testing-set" and the smaller official test split under "training-set".
    tr = pd.read_csv(RAW / 'UNSW_NB15_testing-set.csv')
    te = pd.read_csv(RAW / 'UNSW_NB15_training-set.csv')

    def conv(df):
        out = pd.DataFrame()
        out['protocol'] = df['proto'].map(proto_to_num)
        out['in_bytes'] = _safe_num(df['sbytes']).clip(lower=0)
        out['out_bytes'] = _safe_num(df['dbytes']).clip(lower=0)
        out['in_pkts'] = _safe_num(df['spkts']).clip(lower=0)
        out['out_pkts'] = _safe_num(df['dpkts']).clip(lower=0)
        out['duration_ms'] = _safe_num(df['dur']).clip(lower=0) * 1000.0
        out['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
        out['family'] = df['attack_cat'].astype(str).str.lower().replace({'normal': 'benign'})
        return out
    return conv(tr), conv(te)


def load_nf(files, seed=13, max_total=60000, test_frac=0.25):
    dfs = []
    for fn in files:
        df = pd.read_csv(RAW / fn)
        out = pd.DataFrame()
        out['protocol'] = _safe_num(df['PROTOCOL'])
        out['in_bytes'] = _safe_num(df['IN_BYTES']).clip(lower=0)
        out['out_bytes'] = _safe_num(df['OUT_BYTES']).clip(lower=0)
        out['in_pkts'] = _safe_num(df['IN_PKTS']).clip(lower=0)
        out['out_pkts'] = _safe_num(df['OUT_PKTS']).clip(lower=0)
        out['duration_ms'] = _safe_num(df['FLOW_DURATION_MILLISECONDS']).clip(lower=0)
        out['label'] = pd.to_numeric(df['Label'], errors='coerce').fillna(0).astype(int)
        out['family'] = df['Attack'].astype(str).str.lower()
        dfs.append(out)
    df = pd.concat(dfs, ignore_index=True).drop_duplicates().reset_index(drop=True)
    if max_total and len(df) > max_total:
        rng = np.random.default_rng(seed)
        selected = []
        per = max(200, max_total // max(1, df['family'].nunique()))
        for _, g in df.groupby('family'):
            n = min(len(g), per)
            selected.extend(rng.choice(g.index.to_numpy(), size=n, replace=False).tolist())
        selected = list(dict.fromkeys(selected))
        if len(selected) < max_total:
            remaining = np.setdiff1d(df.index.to_numpy(), np.asarray(selected, dtype=int))
            extra_n = min(max_total - len(selected), len(remaining))
            if extra_n:
                selected.extend(rng.choice(remaining, size=extra_n, replace=False).tolist())
        df = df.loc[selected[:max_total]].reset_index(drop=True)
    strat = df['family'] if df['family'].value_counts().min() >= 2 else df['label']
    tr, te = train_test_split(df, test_size=test_frac, random_state=seed, stratify=strat)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def load_mirai():
    tr = pd.read_csv(RAW / 'mirai_training-flow.csv')
    te = pd.read_csv(RAW / 'mirai_test-flow.csv')

    def conv(df):
        out = pd.DataFrame()
        out['protocol'] = _safe_num(df['protocol'])
        out['in_bytes'] = _safe_num(df['total_length_of_forward_packets']).clip(lower=0)
        out['out_bytes'] = _safe_num(df['total_length_of_backward_packets']).clip(lower=0)
        out['in_pkts'] = _safe_num(df['total_forward_packets']).clip(lower=0)
        out['out_pkts'] = _safe_num(df['total_backward_packets']).clip(lower=0)
        out['duration_ms'] = _safe_num(df['flow_iat_total']).clip(lower=0) * 1000.0
        out['label'] = pd.to_numeric(df['attack_flag'], errors='coerce').fillna(0).astype(int)
        out['family'] = df['attack_step'].fillna('-').astype(str).str.lower().replace({'-': 'benign'})
        return out
    return conv(tr), conv(te)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    domains = {
        'unsw_nb15': load_unsw(),
        'nf_bot_iot': load_nf(['NF-BoT-IoT-DoS.csv', 'NF-BoT-IoT-DDoS.csv', 'NF-BoT-IoT-Recon.csv']),
        'nf_ton_iot': load_nf(['NF-ToN-IoT-DoS.csv', 'NF-ToN-IoT-Malware.csv', 'NF-ToN-IoT-Scan.csv']),
        'mirai_flow': load_mirai(),
    }
    for slug, (tr, te) in domains.items():
        tr.to_csv(PROC / f'{slug}_train.csv', index=False)
        te.to_csv(PROC / f'{slug}_test.csv', index=False)
        print(slug, len(tr), len(te))


if __name__ == '__main__':
    main()
