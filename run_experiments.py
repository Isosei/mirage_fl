"""Runs the experiment grid and appends one JSON line per run to the results file; finished runs are skipped on restart."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from panelfl import data, model as M, rules as R
from panelfl.federation import Federation

K = 20
TARGET = {"UNSW-NB15": "reconnaissance", "NF-BoT-IoT": "reconnaissance"}
PANEL_SIZES = (25, 50, 100, 200, 500)
GEOMETRIC = ("FedAvg", "Krum", "TrimmedMean", "GeoMedian")


def grid(corpus, seed_rank=0):
    """Configurations of one corpus and seed as (block, rule, panel size, attack, compromised clients)."""
    g = []
    for r in GEOMETRIC:
        g.append(("main", r, 0, "ascent", 4))
    for r in R.PANEL_RULES:
        for n in (50, 500):
            g.append(("main", r, n, "ascent", 4))
    g.append(("clean", "FedAvg", 0, None, 0))
    if corpus == "UNSW-NB15":
        side = [(r, 0) for r in GEOMETRIC] + [(r, 50) for r in R.PANEL_RULES] + [("FLTrust", 500), ("FedVal", 500), ("Minimax", 500)]
        for block, attack, bad in (("clean", None, 0), ("targeted", "targeted", 4)):
            for r, n in side:
                if (block, r, n, attack, bad) not in g:
                    g.append((block, r, n, attack, bad))
        for n in (25, 100, 200):
            for r in ("FLTrust", "FedVal", "ScoreAvg", "Minimax"):
                g.append(("panel", r, n, "ascent", 4))
        for bad in (2, 6, 8):
            for r, n in (("FedAvg", 0), ("Krum", 0), ("TrimmedMean", 0), ("GeoMedian", 0), ("FLTrust", 50), ("FLTrust", 500), ("LFR", 50), ("Zeno", 50),
                         ("ScoreAvg", 50), ("Minimax", 50), ("Minimax", 500)):
                g.append(("fraction", r, n, "ascent", bad))
        for r, n in [(r, 0) for r in GEOMETRIC] + [(r, 50) for r in R.PANEL_RULES] + [("FLTrust", 500), ("ScoreAvg", 500), ("Minimax", 500)]:
            g.append(("alie", r, n, "alie", 4))
        for r in ("MinimaxNoShrink", "MinimaxFree"):
            for bad in (4, 8):
                g.append(("ablation", r, 50, "ascent", bad))
    return g


def run_seed(fed, corpus, seed, rounds, data_dir, out, blocks, seed_rank=0):
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["corpus"], r["seed"], r["block"], r["rule"], r["panel"], r["attack"], r["bad"]))
    todo = [c for c in grid(corpus, seed_rank) if c[0] in blocks and (corpus, seed) + c not in done]
    refs_needed = "refs" in blocks and ((corpus, seed, "refs", "CentralPooled", 0, None, 0) not in done or (corpus, seed, "refs", "PanelOnly", 25, None, 0) not in done)
    if not todo and not refs_needed:
        return
    train, test = data.load(corpus, data_dir)
    panel_df, pool, parts, te = data.split(train, test, seed, k=K)
    shard_dir = Path("shards") / corpus / f"seed{seed}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for c, idx in enumerate(parts):
        s = pool.iloc[idx]
        np.savez(shard_dir / f"client{c}.npz", raw=s[data.FEATURES].to_numpy(float), y=s["label"].to_numpy(int), family=np.asarray(s["family"].astype(str).to_numpy(), dtype="U"))
    scaler = fed.load_shards(shard_dir)
    te_xv = M.views(te[data.FEATURES].to_numpy(float), scaler)
    te_y = torch.tensor(te["label"].to_numpy(), dtype=torch.float32)
    te_fam = np.asarray(te["family"].astype(str).to_numpy(), dtype="U")
    p_xv = M.views(panel_df[data.FEATURES].to_numpy(float), scaler)
    p_y = torch.tensor(panel_df["label"].to_numpy(), dtype=torch.float32)
    p_fam = np.asarray(panel_df["family"].astype(str).to_numpy(), dtype="U")
    panel = lambda n: R.Panel(p_xv[:, :n], p_y[:n], p_fam[:n])

    def emit(block, rule, n, attack, bad, vec, **extra):
        row = dict(corpus=corpus, seed=seed, block=block, rule=rule, panel=n, attack=attack, bad=bad)
        row.update(M.evaluate(vec, te_xv, te_y, te_fam))
        row.update(extra)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    if refs_needed:
        raw_te = te[data.FEATURES].to_numpy(float)
        raw_p = panel_df[data.FEATURES].to_numpy(float)
        for n in PANEL_SIZES:
            if (corpus, seed, "refs", "PanelOnly", n, None, 0) in done:
                continue
            # the panel-only detector is standardised with constants computed from its own n records
            own = M.Scaler.from_moments([M.Scaler.moments(raw_p[:n])])
            vec = M.train_steps(M.init_vector(seed + 1), M.views(raw_p[:n], own), p_y[:n], seed + 2, 1000, 0.01)
            row = dict(corpus=corpus, seed=seed, block="refs", rule="PanelOnly", panel=n, attack=None, bad=0)
            row.update(M.evaluate(vec, M.views(raw_te, own), te_y, te_fam))
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
        if (corpus, seed, "refs", "CentralPooled", 0, None, 0) not in done:
            pooled = np.concatenate([np.load(shard_dir / f"client{c}.npz")["raw"] for c in range(K)])
            pooled_y = np.concatenate([np.load(shard_dir / f"client{c}.npz")["y"] for c in range(K)])
            emit("refs", "CentralPooled", 0, None, 0, M.train_steps(M.init_vector(seed + 1), M.views(pooled, scaler), torch.tensor(pooled_y, dtype=torch.float32), seed + 2, 5000, 0.01))
    for block, rule, n, attack, bad in todo:
        t0 = time.time()
        ctx = R.Context(panel=panel(n) if n else None, seed=seed)
        vec = M.init_vector(seed + 1)
        bad_w = []
        for rnd in range(rounds):
            ctx.rnd = rnd
            D = fed.round(vec, seed, rnd, attack, bad, TARGET.get(corpus))
            agg, w = R.RULES[rule](vec, D, ctx)
            vec = vec + agg
            bad_w.append(float(np.sum(w[:bad])))
        extra = dict(bad_weight=float(np.mean(bad_w)), secs=round(time.time() - t0, 1))
        if n:
            p = ctx.panel
            ft = M.evaluate(M.train_steps(vec, p.xv, p.y, seed + 5, 100, 0.001), te_xv, te_y, te_fam)
            extra.update(ft_clean=ft["clean"], ft_robust=ft["robust"], ft_family_recall=ft["family_recall"])
        emit(block, rule, n, attack, bad, vec, **extra)
        print(corpus, seed, block, rule, n, attack, bad, extra["secs"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="UNSW-NB15,NF-BoT-IoT,NF-ToN-IoT")
    ap.add_argument("--seeds", default="2026,2027,2028,2029,2030,2031,2032,2033,2034,2035")
    ap.add_argument("--blocks", default="refs,main,clean,targeted,panel,fraction,alie,ablation")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/runs.jsonl")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fed = Federation(K)
    for rank, seed in enumerate(int(s) for s in a.seeds.split(",")):
        for corpus in a.corpora.split(","):
            run_seed(fed, corpus, seed, a.rounds, a.data, out, a.blocks.split(","), rank)
    fed.close()
