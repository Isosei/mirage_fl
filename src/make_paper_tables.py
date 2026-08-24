from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]; T=ROOT/'results'/'tables'; G=ROOT/'paper'/'generated';G.mkdir(exist_ok=True)
LABEL={'MIRAGE-FL':'MIRAGE-FL','FedAvg':'FedAvg','FedProx':'FedProx','FedAT':'Fed-AT','Krum':'Krum','TrimmedMean':'Trimmed mean','GeoMedian':'Geom. median','FLTrust':'FLTrust','SDEA':'SDEA-inspired','NoTimingAT':'w/o PTAT','NoMinimax':'w/o CMSA','NoStrata':'w/o strata','NoCap':'w/o clipping'}
DOM=['UNSW-NB15','NF-BoT-IoT','NF-ToN-IoT','Mirai-Flow']

def esc(s): return str(s).replace('&','\\&').replace('_','\\_')
def write(name,txt): (G/name).write_text(txt)

# dataset
x=pd.read_csv(T/'dataset_characterization.csv')
lines=['\\begin{tabular}{lrrrr}','\\toprule','Domain & Rows & Mal. (\\%) & Families & Med. duration (ms) \\\\','\\midrule']
for _,r in x.iterrows(): lines.append(f"{esc(r.domain)} & {int(r.rows):,} & {100*r.malicious_fraction:.1f} & {int(r.families)} & {r.median_duration_ms:.1f} \\\\")
lines+=['\\bottomrule','\\end{tabular}'];write('dataset_table.tex','\n'.join(lines))
# headline
x=pd.read_csv(T/'headline_summary.csv');methods=['FedAvg','FedProx','FedAT','Krum','TrimmedMean','GeoMedian','FLTrust','SDEA','MIRAGE-FL']
lines=['\\begin{tabular}{llcc}','\\toprule','Domain & Method & Clean BAcc & Robust BAcc \\\\','\\midrule']
for d in DOM:
 for m in methods:
  r=x[(x.domain==d)&(x.method==m)].iloc[0]; mark='\\textbf{' if m=='MIRAGE-FL' else ''; end='}' if m=='MIRAGE-FL' else ''
  lines.append(f"{esc(d) if m==methods[0] else ''} & {mark}{esc(LABEL[m])}{end} & {r.clean_bacc_mean:.3f}$\\pm${r.clean_bacc_sd:.3f} & {r.robust_bacc_mean:.3f}$\\pm${r.robust_bacc_sd:.3f} \\\\")
 lines.append('\\addlinespace')
lines+=['\\bottomrule','\\end{tabular}'];write('headline_table.tex','\n'.join(lines))
# stats
x=pd.read_csv(T/'paired_macro_statistics.csv')
lines=['\\begin{tabular}{lrrrr}','\\toprule','Comparator & $\\Delta$ robust BAcc & 95\\% CI & Cohen $d_z$ & Holm $p$ \\\\','\\midrule']
for _,r in x.iterrows(): lines.append(f"{esc(r.baseline_label)} & {r.mean_diff:+.3f} & [{r.ci_low:+.3f},{r.ci_high:+.3f}] & {r.cohen_dz:.2f} & {r.holm_p_wilcoxon:.4f} \\\\")
lines+=['\\bottomrule','\\end{tabular}'];write('stats_table.tex','\n'.join(lines))
# ablation macro
x=pd.read_csv(T/'ablation_summary.csv').groupby('method').agg(mean=('mean','mean'),sd=('mean','std')).reset_index(); order=['NoMinimax','NoStrata','NoTimingAT','NoCap','MIRAGE-FL'];
lines=['\\begin{tabular}{lcc}','\\toprule','Configuration & Robust BAcc & Change vs full \\\\','\\midrule'];full=float(x[x.method=='MIRAGE-FL'].iloc[0]['mean'])
for m in order:
 r=x[x.method==m].iloc[0]; lines.append(f"{esc(LABEL[m])} & {r['mean']:.3f} & {r['mean']-full:+.3f} \\\\")
lines+=['\\bottomrule','\\end{tabular}'];write('ablation_table.tex','\n'.join(lines))
# fraction macro
x=pd.read_csv(T/'malicious_fraction_summary.csv'); z=x.groupby(['mal_frac','method'])['mean'].mean().reset_index(); ms=['FedAvg','Krum','FLTrust','MIRAGE-FL']
lines=['\\begin{tabular}{r'+'c'*len(ms)+'}','\\toprule','Compromised & '+' & '.join(esc(LABEL[m]) for m in ms)+' \\\\','\\midrule']
for f in sorted(z.mal_frac.unique()):
 vals=[z[(z.mal_frac==f)&(z.method==m)]['mean'].iloc[0] for m in ms]; lines.append(f"{int(round(100*f))}\\% & "+' & '.join(f'{v:.3f}' for v in vals)+' \\\\')
lines+=['\\bottomrule','\\end{tabular}'];write('fraction_table.tex','\n'.join(lines))
# cross
x=pd.read_csv(T/'cross_domain_summary.csv');ms=['FedAvg','Krum','FLTrust','SDEA','MIRAGE-FL'];
lines=['\\begin{tabular}{l'+'c'*len(ms)+'}','\\toprule','Held-out & '+' & '.join(esc(LABEL[m]) for m in ms)+' \\\\','\\midrule']
for d in DOM:
 vals=[x[(x.domain==d)&(x.method==m)]['mean'].iloc[0] for m in ms];lines.append(esc(d)+' & '+' & '.join(f'{v:.3f}' for v in vals)+' \\\\')
lines+=['\\bottomrule','\\end{tabular}'];write('cross_table.tex','\n'.join(lines))
# weights
x=pd.read_csv(T/'cmsa_weight_separation.csv');lines=['\\begin{tabular}{lcc}','\\toprule','Domain & Honest weight & Malicious weight \\\\','\\midrule']
for d in DOM:
 a=x[(x.domain==d)&(x.malicious==0)].iloc[0];b=x[(x.domain==d)&(x.malicious==1)].iloc[0];lines.append(f"{esc(d)} & {a.mean_weight:.4f} & {b.mean_weight:.4f} \\\\")
lines+=['\\bottomrule','\\end{tabular}'];write('weight_table.tex','\n'.join(lines))
print('tables written')
