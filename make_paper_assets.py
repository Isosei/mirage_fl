"""Writes the LaTeX tables of the paper from the CSV tables that analysis.py produces."""
from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results")
OUT = Path("results/tex")
OUT.mkdir(parents=True, exist_ok=True)
CORPORA = ["UNSW-NB15", "NF-BoT-IoT", "NF-ToN-IoT"]
PANEL_RULES = ["FLTrust", "LFR", "Zeno", "FedVal", "ScoreAvg", "Minimax"]


def ms(t, corpus, method, panel):
    r = t[(t.corpus == corpus) & (t.method == method) & (t.panel == panel)]
    return f"{r['mean'].iloc[0]:.3f} $\\pm$ {r['sd'].iloc[0]:.3f}" if len(r) else "--"


def main_table():
    t = pd.read_csv(R / "table_main.csv")
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Method & Panel & " + " & ".join(CORPORA) + " \\\\", "\\midrule"]
    def row(label, method, panel, ptxt):
        lines.append(f"{label} & {ptxt} & " + " & ".join(ms(t, c, method, panel) for c in CORPORA) + " \\\\")
    row("Central pooled, no attack", "Central pooled (no attack)", 0, "--")
    row("FedAvg, no attack", "FedAvg (no attack)", 0, "--")
    lines.append("\\midrule")
    for m in ["FedAvg", "Krum", "TrimmedMean", "GeoMedian"]:
        row(m, m, 0, "--")
    for n in (50, 500):
        lines.append("\\midrule")
        row("Panel only", "Panel only", n, str(n))
        for m in PANEL_RULES:
            row(m, m, n, str(n))
        for m in PANEL_RULES:
            row(m + " +FT", m + " + FT", n, str(n))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_main.tex").write_text("\n".join(lines))


def cell(r):
    star = "$^{*}$" if r.p_holm < 0.05 else ""
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] {int(r.wins)}/{int(r.n)}{star}"


def versus_table():
    v = pd.read_csv(R / "table_vs_panel_only.csv")
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Method & Panel & " + " & ".join(CORPORA) + " \\\\", "\\midrule"]
    for n in (50, 500):
        for m in ["Krum", "TrimmedMean", "GeoMedian"] + PANEL_RULES + [p + " + FT" for p in PANEL_RULES]:
            cells = []
            for c in CORPORA:
                r = v[(v.corpus == c) & (v.panel == n) & (v.method == m)]
                cells.append(cell(r.iloc[0]) if len(r) else "--")
            lines.append(f"{m.replace(' + FT', ' +FT')} & {n} & " + " & ".join(cells) + " \\\\")
        if n == 50:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_versus.tex").write_text("\n".join(lines))


def contrast_table():
    v = pd.read_csv(R / "table_minimax_contrasts.csv")
    names = list(dict.fromkeys(v.contrast))
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Contrast & Panel & " + " & ".join(CORPORA) + " \\\\", "\\midrule"]
    for n in (50, 500):
        for m in names:
            cells = []
            for c in CORPORA:
                r = v[(v.corpus == c) & (v.panel == n) & (v.contrast == m)]
                cells.append(cell(r.iloc[0]) if len(r) else "--")
            lines.append(f"{m.replace(' - ', ' $-$ ')} & {n} & " + " & ".join(cells) + " \\\\")
        if n == 50:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_contrasts.tex").write_text("\n".join(lines))


def targeted_table():
    t = pd.read_csv(R / "table_targeted.csv")
    order = [("FedAvg", 0), ("Krum", 0), ("TrimmedMean", 0), ("GeoMedian", 0)] + [(r, 50) for r in PANEL_RULES] + [("FLTrust", 500), ("FedVal", 500), ("Minimax", 500)]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Robust bal.\\ accuracy} & \\multicolumn{3}{c}{Target-family recall} & Attacker \\\\",
             "Method & Panel & no attack & targeted & no attack & targeted & lowest seed & weight \\\\", "\\midrule"]
    for rule, n in order:
        r = t[(t.rule == rule) & (t.panel == n)]
        if not len(r):
            continue
        r = r.iloc[0]
        wt = "--" if pd.isna(r.bad_weight_targeted) else f"{r.bad_weight_targeted:.3f}"
        lines.append(f"{rule} & {n if n else '--'} & {r.robust_clean:.3f} & {r.robust_targeted:.3f} & {r.recall_clean:.3f} & {r.recall_targeted:.3f} & {r.recall_min_targeted:.3f} & {wt} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_targeted.tex").write_text("\n".join(lines))


def trimmed_table():
    v = pd.read_csv(R / "table_vs_trimmed.csv")
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Method & Panel & " + " & ".join(CORPORA) + " \\\\", "\\midrule"]
    for n in (50, 500):
        for m in PANEL_RULES:
            cells = []
            for c in CORPORA:
                r = v[(v.corpus == c) & (v.panel == n) & (v.method == m)]
                cells.append(cell(r.iloc[0]) if len(r) else "--")
            lines.append(f"{m} & {n} & " + " & ".join(cells) + " \\\\")
        if n == 50:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_trimmed.tex").write_text("\n".join(lines))


def fraction_table():
    t = pd.read_csv(R / "table_fraction_sweep.csv")
    order = [("FedAvg", 0), ("Krum", 0), ("TrimmedMean", 0), ("GeoMedian", 0), ("FLTrust", 50), ("FLTrust", 500), ("LFR", 50), ("Zeno", 50), ("ScoreAvg", 50), ("Minimax", 50), ("Minimax", 500)]
    lines = ["\\begin{tabular}{llccccc}", "\\toprule", "Method & Panel & 0\\% & 10\\% & 20\\% & 30\\% & 40\\% \\\\", "\\midrule"]
    for rule, n in order:
        cells = []
        for bad in (0, 2, 4, 6, 8):
            r = t[(t.rule == rule) & (t.panel == n) & (t.bad == bad)]
            cells.append(f"{r['mean'].iloc[0]:.3f} $\\pm$ {r['std'].iloc[0]:.3f} ({int(r.below_055.iloc[0])})" if len(r) else "--")
        lines.append(f"{rule} & {n if n else '--'} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_fraction.tex").write_text("\n".join(lines))


def alie_ablation_tables():
    t = pd.read_csv(R / "table_alie.csv")
    order = [("FedAvg", 0), ("Krum", 0), ("TrimmedMean", 0), ("GeoMedian", 0)] + [(r, 50) for r in PANEL_RULES] + [("FLTrust", 500), ("ScoreAvg", 500), ("Minimax", 500)]
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Method & Panel & No attack & Ascent & Statistics \\\\", "\\midrule"]
    f = lambda r, c: f"{r['mean_' + c]:.3f} $\\pm$ {r['std_' + c]:.3f}" if ('mean_' + c) in r and not pd.isna(r['mean_' + c]) else "--"
    for rule, n in order:
        r = t[(t.rule == rule) & (t.panel == n)]
        if len(r):
            r = r.iloc[0]
            lines.append(f"{rule} & {n if n else '--'} & {f(r, 'clean')} & {f(r, 'main')} & {f(r, 'alie')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_alie.tex").write_text("\n".join(lines))
    a = pd.read_csv(R / "table_ablation.csv")
    names = {"Minimax": "Minimax (cap 0.09, shrinkage 0.85)", "MinimaxNoShrink": "Minimax without shrinkage", "MinimaxFree": "Minimax without cap or shrinkage", "ScoreAvg": "ScoreAvg"}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", " & \\multicolumn{2}{c}{20\\% compromised} & \\multicolumn{2}{c}{40\\% compromised} \\\\",
             "Rule & Accuracy & Attacker weight & Accuracy & Attacker weight \\\\", "\\midrule"]
    for rule, label in names.items():
        cells = []
        for bad in (4, 8):
            r = a[(a.rule == rule) & (a.bad == bad)]
            cells += [f"{r['mean'].iloc[0]:.3f} $\\pm$ {r['std'].iloc[0]:.3f}", f"{r.bad_weight.iloc[0]:.3f}"] if len(r) else ["--", "--"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_ablation.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main_table(); versus_table(); contrast_table(); targeted_table(); trimmed_table(); fraction_table(); alie_ablation_tables()
    print("tables written to", OUT)
