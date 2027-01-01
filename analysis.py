"""Builds the tables and figures of the paper from results/runs.jsonl."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results")
RNG = np.random.default_rng(0)
GEOMETRIC = ["Krum", "TrimmedMean", "GeoMedian"]
PANEL_RULES = ["FLTrust", "LFR", "Zeno", "FedVal", "ScoreAvg", "Minimax"]
CORPORA = ["UNSW-NB15", "NF-BoT-IoT", "NF-ToN-IoT"]


def load(path=OUT / "runs.jsonl"):
    df = pd.DataFrame([json.loads(l) for l in open(path)])
    df["attack"] = df["attack"].fillna("none")
    return df


def paired(a, b):
    """Mean paired difference a - b over common seeds with a bootstrap interval, wins and a Wilcoxon p-value."""
    j = a.set_index("seed").join(b.set_index("seed"), lsuffix="_a", rsuffix="_b", how="inner")
    d = (j.iloc[:, 0] - j.iloc[:, 1]).to_numpy()
    if len(d) == 0:
        return None
    boot = RNG.choice(d, (10000, len(d))).mean(1)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return dict(diff=d.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), wins=int((d > 0).sum()), n=len(d), p=p)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def family_holm(t):
    """Holm adjustment within each corpus and panel size, which is one family of comparisons against one reference."""
    if len(t):
        t["p_holm"] = np.nan
        for _, idx in t.groupby(["corpus", "panel"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    return t


def sel(df, corpus, block, rule, panel, col="robust", **kw):
    m = (df.corpus == corpus) & (df.block == block) & (df.rule == rule) & (df.panel == panel)
    for k, v in kw.items():
        m &= df[k] == v
    return df.loc[m, ["seed", col]].dropna()


def main_table(df):
    rows = []
    for c in CORPORA:
        def add(label, panel, s):
            if len(s):
                rows.append(dict(corpus=c, method=label, panel=panel, mean=s.iloc[:, 1].mean(), sd=s.iloc[:, 1].std(), n=len(s)))
        add("Central pooled (no attack)", 0, sel(df, c, "refs", "CentralPooled", 0))
        add("FedAvg (no attack)", 0, sel(df, c, "clean", "FedAvg", 0))
        add("FedAvg", 0, sel(df, c, "main", "FedAvg", 0))
        for r in GEOMETRIC:
            add(r, 0, sel(df, c, "main", r, 0))
        for n in (50, 500):
            add("Panel only", n, sel(df, c, "refs", "PanelOnly", n))
            for r in PANEL_RULES:
                add(r, n, sel(df, c, "main", r, n))
                add(r + " + FT", n, sel(df, c, "main", r, n, col="ft_robust"))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_main.csv", index=False)
    return t


def versus(df, ref_rule, ref_block, ref_panel_fixed=None, name="vs_panel_only"):
    rows = []
    for c in CORPORA:
        for n in (50, 500):
            ref = sel(df, c, ref_block, ref_rule, n if ref_panel_fixed is None else ref_panel_fixed)
            for r in PANEL_RULES:
                for col, label in (("robust", r), ("ft_robust", r + " + FT")):
                    res = paired(sel(df, c, "main", r, n, col=col), ref)
                    if res:
                        rows.append(dict(corpus=c, panel=n, method=label, **res))
            if ref_rule == "PanelOnly":
                for r in GEOMETRIC:
                    res = paired(sel(df, c, "main", r, 0), ref)
                    if res:
                        rows.append(dict(corpus=c, panel=n, method=r, **res))
    t = family_holm(pd.DataFrame(rows))
    t.to_csv(OUT / f"table_{name}.csv", index=False)
    return t


def minimax_contrasts(df):
    rows = []
    for c in CORPORA:
        for n in (50, 500):
            for other in ("ScoreAvg", "FLTrust", "FedVal", "LFR", "Zeno"):
                res = paired(sel(df, c, "main", "Minimax", n), sel(df, c, "main", other, n))
                if res:
                    rows.append(dict(corpus=c, panel=n, contrast=f"Minimax - {other}", **res))
            res = paired(sel(df, c, "main", "Minimax", n), sel(df, c, "main", "GeoMedian", 0))
            if res:
                rows.append(dict(corpus=c, panel=n, contrast="Minimax - GeoMedian", **res))
    t = family_holm(pd.DataFrame(rows))
    t.to_csv(OUT / "table_minimax_contrasts.csv", index=False)
    return t


def versus_trimmed(df):
    """Panel-scored rules against the trimmed mean, which uses no panel."""
    rows = []
    for c in CORPORA:
        ref = sel(df, c, "main", "TrimmedMean", 0)
        for n in (50, 500):
            for r in PANEL_RULES:
                res = paired(sel(df, c, "main", r, n), ref)
                if res:
                    rows.append(dict(corpus=c, panel=n, method=r, **res))
    t = family_holm(pd.DataFrame(rows))
    t.to_csv(OUT / "table_vs_trimmed.csv", index=False)
    return t


def panel_composition(df_unused=None, data_dir="data"):
    """Benign records in the 50-record panel of every seed, with the score of the two stratum-based rules."""
    from panelfl import data
    df = load()
    rows = []
    for c in CORPORA:
        train, test = data.load(c, data_dir)
        for seed in sorted(df[df.corpus == c].seed.unique()):
            panel = data.split(train, test, int(seed))[0]
            row = dict(corpus=c, seed=int(seed), benign_in_50=int((panel.label.iloc[:50] == 0).sum()), malicious_in_50=int((panel.label.iloc[:50] == 1).sum()))
            for r in ("ScoreAvg", "Minimax", "Zeno", "FLTrust"):
                v = sel(df[df.seed == seed], c, "main", r, 50)
                row[r] = float(v.robust.iloc[0]) if len(v) else np.nan
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_panel_composition.csv", index=False)
    return t


def targeted_table(df, corpus="UNSW-NB15", family="reconnaissance"):
    d = df[(df.corpus == corpus) & df.block.isin(["clean", "targeted"])].copy()
    d["target_recall"] = d["family_recall"].apply(lambda r: r.get(family, np.nan))
    g = d.groupby(["rule", "panel", "block"]).agg(robust=("robust", "mean"), recall=("target_recall", "mean"), recall_min=("target_recall", "min"), bad_weight=("bad_weight", "mean"), n=("seed", "count")).reset_index()
    t = g.pivot(index=["rule", "panel"], columns="block", values=["robust", "recall", "recall_min", "bad_weight", "n"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.reset_index()
    t.to_csv(OUT / "table_targeted.csv", index=False)
    return t


FRACTION_RULES = [("FedAvg", 0), ("Krum", 0), ("TrimmedMean", 0), ("GeoMedian", 0), ("FLTrust", 50), ("FLTrust", 500), ("LFR", 50), ("Zeno", 50),
                  ("ScoreAvg", 50), ("Minimax", 50), ("Minimax", 500)]


def sweep_tables(df, corpus="UNSW-NB15"):
    d = df[df.corpus == corpus]
    p = pd.concat([d[(d.block.isin(["main", "panel"])) & d.rule.isin(["FLTrust", "FedVal", "ScoreAvg", "Minimax"]) & (d.bad == 4)],
                   d[(d.block == "refs") & (d.rule == "PanelOnly")]])
    panel = p.groupby(["rule", "panel"]).robust.agg(["mean", "std", "count"]).reset_index()
    panel.to_csv(OUT / "table_panel_sweep.csv", index=False)
    f = d[d.block.isin(["main", "clean", "fraction"]) & (d.attack != "targeted")]
    f = f[f.apply(lambda r: (r.rule, r.panel) in set(FRACTION_RULES), axis=1)]
    frac = f.groupby(["rule", "panel", "bad"]).robust.agg(mean="mean", std="std", count="count", below_055=lambda v: int((v < 0.55).sum())).reset_index()
    frac.to_csv(OUT / "table_fraction_sweep.csv", index=False)
    return panel, frac, d


def alie_table(df, corpus="UNSW-NB15"):
    d = df[(df.corpus == corpus) & df.block.isin(["clean", "alie", "main"])]
    g = d.groupby(["rule", "panel", "block"]).robust.agg(["mean", "std", "count"]).reset_index()
    t = g.pivot(index=["rule", "panel"], columns="block", values=["mean", "std", "count"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.reset_index()
    t = t[t.mean_alie.notna()]
    t.to_csv(OUT / "table_alie.csv", index=False)
    return t


def ablation_table(df, corpus="UNSW-NB15"):
    rows = []
    for bad in (4, 8):
        for rule in ("Minimax", "MinimaxNoShrink", "MinimaxFree", "ScoreAvg"):
            d = df[(df.corpus == corpus) & (df.rule == rule) & (df.panel == 50) & (df.bad == bad) & (df.attack == "ascent")]
            if len(d):
                rows.append(dict(rule=rule, bad=bad, mean=d.robust.mean(), std=d.robust.std(), count=len(d), bad_weight=d.bad_weight.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_ablation.csv", index=False)
    return t


def figures(df, panel, frac):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    style = {"PanelOnly": ("k", "o", "-", "Panel only"), "Minimax": ("#D55E00", "s", "-", "Minimax"), "ScoreAvg": ("#0072B2", "^", "-", "ScoreAvg"),
             "FLTrust": ("#009E73", "D", "--", "FLTrust"), "FedVal": ("#CC79A7", "v", "--", "FedVal")}
    for r, (col, mk, ls, lab) in style.items():
        s = panel[panel.rule == r].sort_values("panel")
        ax.errorbar(s.panel, s["mean"], yerr=s["std"] / np.sqrt(s["count"]), color=col, marker=mk, ms=4, lw=1.2, ls=ls, capsize=2, label=lab)
    main = df[(df.corpus == "UNSW-NB15") & (df.block == "main")]
    ax.axhline(main[main.rule == "TrimmedMean"].robust.mean(), color="0.35", ls=":", lw=1.2, label="Trimmed mean (no panel)")
    ax.axhline(main[main.rule == "GeoMedian"].robust.mean(), color="0.65", ls="-.", lw=1.0, label="GeoMedian (no panel)")
    ax.set_xscale("log"); ax.set_xticks([25, 50, 100, 200, 500]); ax.set_xticklabels([25, 50, 100, 200, 500]); ax.minorticks_off()
    ax.set_xlabel("Labelled panel records"); ax.set_ylabel("Robust balanced accuracy"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_panel_size.pdf"); fig.savefig(OUT / "fig_panel_size.png", dpi=700); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    style = {("FedAvg", 0): ("0.6", "x", ":", "FedAvg"), ("Krum", 0): ("0.3", "P", "-.", "Krum"), ("TrimmedMean", 0): ("k", "o", "-", "Trimmed mean"),
             ("GeoMedian", 0): ("0.5", "*", "--", "GeoMedian"), ("FLTrust", 500): ("#009E73", "D", "-", "FLTrust, 500"), ("Zeno", 50): ("#E69F00", "v", "-", "Zeno, 50"),
             ("ScoreAvg", 50): ("#0072B2", "^", "-", "ScoreAvg, 50"), ("Minimax", 50): ("#D55E00", "s", "-", "Minimax, 50")}
    for k, ((r, n), (col, mk, ls, lab)) in enumerate(style.items()):
        s = frac[(frac.rule == r) & (frac.panel == n)].sort_values("bad")
        ax.errorbar(s.bad / 20 * 100 + (k - 3.5) * 0.25, s["mean"], yerr=s["std"] / np.sqrt(s["count"]), color=col, marker=mk, ms=4, lw=1.2, ls=ls, capsize=2, label=lab)
    ax.axvline(25, color="0.8", lw=0.8)
    ax.set_xlabel("Compromised clients (%)"); ax.set_ylabel("Robust balanced accuracy")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_fraction.pdf"); fig.savefig(OUT / "fig_fraction.png", dpi=700); plt.close(fig)


if __name__ == "__main__":
    df = load()
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.float_format", lambda v: f"{v:.3f}")
    print("runs", len(df), "seeds per corpus", df.groupby("corpus").seed.nunique().to_dict())
    print(main_table(df).to_string(index=False))
    print(versus(df, "PanelOnly", "refs").to_string(index=False))
    print(minimax_contrasts(df).to_string(index=False))
    print(versus_trimmed(df).to_string(index=False))
    print(panel_composition().to_string(index=False))
    print(targeted_table(df).to_string(index=False))
    panel, frac, _ = sweep_tables(df)
    print(panel.to_string(index=False)); print(frac.to_string(index=False))
    print(alie_table(df).to_string(index=False)); print(ablation_table(df).to_string(index=False))
    figures(df, panel, frac)
