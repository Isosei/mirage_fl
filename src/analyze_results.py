from pathlib import Path
import json,glob,math,hashlib
import numpy as np,pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'results'/'raw'; TAB=ROOT/'results'/'tables'; FIG=ROOT/'results'/'figures'; TAB.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
LABEL={'MIRAGE-FL':'MIRAGE-FL','FedAvg':'FedAvg','FedProx':'FedProx','FedAT':'Fed-AT','Krum':'Krum','TrimmedMean':'Trimmed Mean','GeoMedian':'Geometric Median','FLTrust':'FLTrust','SDEA':'SDEA-inspired','NoTimingAT':'w/o PTAT','NoMinimax':'w/o CMSA','NoStrata':'w/o risk strata','NoCap':'w/o clipping'}
DOMAINS=['UNSW-NB15','NF-BoT-IoT','NF-ToN-IoT','Mirai-Flow']

def load_kind(kind):
    fs=glob.glob(str(RAW/f'{kind}_*_runs.csv')); return pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
def load_aux(kind,suffix):
    fs=glob.glob(str(RAW/f'{kind}_*_{suffix}.csv')); return pd.concat([pd.read_csv(f) for f in fs],ignore_index=True) if fs else pd.DataFrame()

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); prev=0
    for rank,i in enumerate(order):
        val=min(1.0,(len(p)-rank)*p[i]); prev=max(prev,val); out[i]=prev
    return out

def summary_stats(head):
    sm=head.groupby(['domain','method']).agg(n=('robust_bacc','size'),clean_bacc_mean=('clean_bacc','mean'),clean_bacc_sd=('clean_bacc','std'),robust_bacc_mean=('robust_bacc','mean'),robust_bacc_sd=('robust_bacc','std'),robust_auc_mean=('robust_auc','mean'),evasion_mean=('robust_evasion_rate','mean')).reset_index()
    sm['method_label']=sm.method.map(LABEL); sm.to_csv(TAB/'headline_summary.csv',index=False)
    macro=head.groupby(['seed','method'])['robust_bacc'].mean().reset_index()
    rows=[]
    prop=macro[macro.method=='MIRAGE-FL'].set_index('seed').robust_bacc
    for m in sorted(set(macro.method)-{'MIRAGE-FL'}):
        b=macro[macro.method==m].set_index('seed').robust_bacc; common=prop.index.intersection(b.index); d=(prop.loc[common]-b.loc[common]).to_numpy();
        tt=stats.ttest_rel(prop.loc[common],b.loc[common]); wz=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided') if np.any(np.abs(d)>1e-12) else type('X',(object,),{'statistic':0,'pvalue':1})()
        dz=float(np.mean(d)/(np.std(d,ddof=1)+1e-12)); ci=stats.t.interval(.95,len(d)-1,loc=np.mean(d),scale=stats.sem(d)) if len(d)>1 else (np.nan,np.nan)
        rows.append({'baseline':m,'baseline_label':LABEL[m],'n':len(d),'mean_diff':np.mean(d),'ci_low':ci[0],'ci_high':ci[1],'t':tt.statistic,'p_t':tt.pvalue,'wilcoxon_W':wz.statistic,'p_wilcoxon':wz.pvalue,'cohen_dz':dz})
    st=pd.DataFrame(rows); st['holm_p_t']=holm(st.p_t); st['holm_p_wilcoxon']=holm(st.p_wilcoxon); st.to_csv(TAB/'paired_macro_statistics.csv',index=False)
    return sm,st,macro

def dataset_characterization():
    rows=[]; distributions={}
    for dom in DOMAINS:
        slug=dom.lower().replace('-','_')
        candidates=list((ROOT/'data'/'processed').glob(slug+'*.csv'))
        # explicit mapping
        mp={'UNSW-NB15':'unsw_nb15','NF-BoT-IoT':'nf_bot_iot','NF-ToN-IoT':'nf_ton_iot','Mirai-Flow':'mirai_flow'}; base=mp[dom]
        tr=pd.read_csv(ROOT/'data'/'processed'/f'{base}_train.csv'); te=pd.read_csv(ROOT/'data'/'processed'/f'{base}_test.csv'); df=pd.concat([tr,te],ignore_index=True)
        rows.append({'domain':dom,'rows':len(df),'train_rows':len(tr),'test_rows':len(te),'malicious_fraction':df.label.mean(),'families':df.family.astype(str).nunique(),'median_duration_ms':df.duration_ms.median(),'median_total_bytes':(df.in_bytes+df.out_bytes).median(),'median_total_packets':(df.in_pkts+df.out_pkts).median()})
        distributions[dom]=df
        fc=df.groupby(['family','label']).size().reset_index(name='n'); fc.insert(0,'domain',dom); fc.to_csv(TAB/f'families_{base}.csv',index=False)
    pd.DataFrame(rows).to_csv(TAB/'dataset_characterization.csv',index=False)
    # pairwise domain distance: mean JS divergence over six log-binned numeric features + protocol
    feats=['protocol','in_bytes','out_bytes','in_pkts','out_pkts','duration_ms']; mat=np.zeros((4,4))
    for i,a in enumerate(DOMAINS):
        for j,b in enumerate(DOMAINS):
            if i>=j: continue
            vals=[]
            for f in feats:
                xa=distributions[a][f].to_numpy(float); xb=distributions[b][f].to_numpy(float)
                if f!='protocol': xa=np.log1p(np.clip(xa,0,None)); xb=np.log1p(np.clip(xb,0,None))
                lo=min(np.quantile(xa,.001),np.quantile(xb,.001)); hi=max(np.quantile(xa,.999),np.quantile(xb,.999));
                if hi<=lo: vals.append(0.); continue
                bins=np.linspace(lo,hi,41); pa=np.histogram(np.clip(xa,lo,hi),bins=bins)[0]+1e-8; pb=np.histogram(np.clip(xb,lo,hi),bins=bins)[0]+1e-8; pa=pa/pa.sum();pb=pb/pb.sum(); vals.append(float(jensenshannon(pa,pb,base=2.0)**2))
            mat[i,j]=mat[j,i]=np.mean(vals)
    pd.DataFrame(mat,index=DOMAINS,columns=DOMAINS).to_csv(TAB/'domain_js_distance.csv')
    return pd.DataFrame(rows),mat

def family_table():
    fam=load_aux('headline','family'); fam=fam[fam.method.isin(['MIRAGE-FL'])]
    out=fam.groupby(['domain','family']).agg(n=('n','mean'),robust_recall=('robust_recall','mean'),robust_recall_sd=('robust_recall','std'),evasion_rate=('evasion_rate','mean')).reset_index(); out.to_csv(TAB/'mirage_family_robustness.csv',index=False); return out

def weight_table():
    w=load_aux('headline','weights'); w=w[w.method=='MIRAGE-FL']; out=w.groupby(['domain','malicious']).agg(mean_weight=('weight','mean'),median_weight=('weight','median'),sd_weight=('weight','std'),n=('weight','size')).reset_index(); out.to_csv(TAB/'cmsa_weight_separation.csv',index=False); return w,out

def plots(head,sm,macro,ab,cross,frac,hist,w,fam,distmat):
    plt.rcParams.update({'font.size':17,'axes.titlesize':19,'axes.labelsize':18,'xtick.labelsize':16,'ytick.labelsize':16,'legend.fontsize':15,'pdf.fonttype':42})
    methods=['FedAvg','FedAT','Krum','TrimmedMean','GeoMedian','FLTrust','SDEA','MIRAGE-FL']; colors=plt.cm.tab10(np.linspace(0,1,len(methods))); hatches=['//','\\\\','xx','--','..','++','oo','**']
    # 1 architecture
    fig,ax=plt.subplots(figsize=(15,5.6));ax.set_xlim(0,15);ax.set_ylim(0,5);ax.axis('off')
    boxes=[(0.3,2,'20 non-IID clients\nreal flow records'),(3.1,2,'Packet-timing\nadversarial local training'),(6.0,2,'Adaptive poisoned\nclient updates'),(8.9,2,'Counterfactual\nserver evaluation'),(11.8,2,'Minimax risk-stratum\naggregation')]
    for x,y,t in boxes:
        p=FancyBboxPatch((x,y),2.35,1.15,boxstyle='round,pad=0.05,rounding_size=.08',fc='white',ec='black',lw=1.6);ax.add_patch(p);ax.text(x+1.175,y+.575,t,ha='center',va='center',fontsize=16)
    for (x,_,_),(nx,_,_) in zip(boxes[:-1],boxes[1:]):ax.add_patch(FancyArrowPatch((x+2.35,2.575),(nx,2.575),arrowstyle='-|>',mutation_scale=18,lw=1.6))
    ax.text(10.1,4.1,'clean benign | clean malicious | timing-evasive families',ha='center',fontsize=17);ax.add_patch(FancyArrowPatch((10.1,3.95),(10.1,3.15),arrowstyle='-|>',mutation_scale=18,lw=1.5))
    ax.text(7.5,.65,'MIRAGE-FL: local executable-evasion hardening + CMSA',ha='center',fontsize=19,fontweight='bold');fig.tight_layout();fig.savefig(FIG/'fig01_architecture.pdf',bbox_inches='tight');plt.close(fig)
    # 2 headline grouped bars
    piv=sm.pivot(index='domain',columns='method',values='robust_bacc_mean'); sd=sm.pivot(index='domain',columns='method',values='robust_bacc_sd');
    fig,ax=plt.subplots(figsize=(16,7));x=np.arange(4);width=.1
    for j,m in enumerate(methods):
        ax.bar(x+(j-3.5)*width,piv[m].reindex(DOMAINS),width,yerr=sd[m].reindex(DOMAINS),capsize=2,label=LABEL[m],color=colors[j],edgecolor='black',hatch=hatches[j],linewidth=.7)
    ax.set_xticks(x);ax.set_xticklabels(DOMAINS,rotation=10);ax.set_ylabel('Robust balanced accuracy');ax.set_ylim(0.35,1.02);ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01));ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig02_headline_robustness.pdf',bbox_inches='tight');plt.close(fig)
    # 3 macro mean paired
    mm=macro.groupby('method').robust_bacc.agg(['mean','std']).sort_values('mean',ascending=True); fig,ax=plt.subplots(figsize=(11,7)); yy=np.arange(len(mm)); ax.barh(yy,mm['mean'],xerr=mm['std'],edgecolor='black',hatch='//');ax.set_yticks(yy);ax.set_yticklabels([LABEL[x] for x in mm.index]);ax.set_xlabel('Four-domain mean robust balanced accuracy');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig03_macro_robustness.pdf',bbox_inches='tight');plt.close(fig)
    # 4 round trajectories averaged domains/seeds, shadows
    hh=hist[hist.method.isin(['FedAvg','Krum','FLTrust','MIRAGE-FL'])].copy();
    fig,ax=plt.subplots(figsize=(11,7))
    for m,c in zip(['FedAvg','Krum','FLTrust','MIRAGE-FL'],plt.cm.tab10([0,1,2,3])):
        g=hh[hh.method==m].groupby('round').robust_bacc.agg(['mean','sem']); ax.plot(g.index,g['mean'],marker='o',lw=2.2,label=LABEL[m],color=c);ax.fill_between(g.index,g['mean']-1.96*g['sem'],g['mean']+1.96*g['sem'],alpha=.18,color=c)
    ax.set_xlabel('Communication round');ax.set_ylabel('Robust balanced accuracy');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig04_round_trajectories.pdf',bbox_inches='tight');plt.close(fig)
    # 5 fraction sweep
    fig,ax=plt.subplots(figsize=(11,7));
    for m,c in zip(['FedAvg','Krum','FLTrust','MIRAGE-FL'],plt.cm.Set1(np.linspace(0,1,4))):
        g=frac[frac.method==m].groupby('mal_frac').robust_bacc.agg(['mean','sem']); ax.plot(g.index*100,g['mean'],marker='o',lw=2.2,label=LABEL[m],color=c);ax.fill_between(g.index*100,g['mean']-1.96*g['sem'],g['mean']+1.96*g['sem'],alpha=.18,color=c)
    ax.set_xlabel('Compromised clients (%)');ax.set_ylabel('Robust balanced accuracy');ax.set_ylim(.42,.9);ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig05_malicious_fraction.pdf',bbox_inches='tight');plt.close(fig)
    # 6 ablations macro
    order=['NoMinimax','NoStrata','NoTimingAT','NoCap','MIRAGE-FL']; g=ab.groupby('method').robust_bacc.agg(['mean','std']).reindex(order);fig,ax=plt.subplots(figsize=(11,7));bars=ax.bar(np.arange(len(g)),g['mean'],yerr=g['std'],edgecolor='black');
    for b,h in zip(bars,['//','xx','..','\\\\','**']): b.set_hatch(h)
    ax.set_xticks(np.arange(len(g)));ax.set_xticklabels([LABEL[x] for x in g.index],rotation=12);ax.set_ylabel('Four-domain robust balanced accuracy');ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig06_ablation.pdf',bbox_inches='tight');plt.close(fig)
    # 7 cross domain
    cp=cross.groupby(['domain','method']).robust_bacc.mean().unstack();fig,ax=plt.subplots(figsize=(14,7)); x=np.arange(4); ms=['FedAvg','Krum','FLTrust','SDEA','MIRAGE-FL'];wd=.15
    for j,m in enumerate(ms): ax.bar(x+(j-2)*wd,cp[m].reindex(DOMAINS),wd,label=LABEL[m],edgecolor='black',hatch=hatches[j])
    ax.set_xticks(x);ax.set_xticklabels(DOMAINS,rotation=10);ax.set_ylabel('Leave-one-domain-out robust BAcc');ax.legend(ncol=3);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig07_cross_domain.pdf',bbox_inches='tight');plt.close(fig)
    # 8 weights
    ww=w[w.method=='MIRAGE-FL']; fig,ax=plt.subplots(figsize=(12,7)); data=[];labs=[]
    for d in DOMAINS:
        for mal in [0,1]: data.append(ww[(ww.domain==d)&(ww.malicious==mal)].weight.to_numpy());labs.append(d+'\n'+('malicious' if mal else 'honest'))
    bp=ax.boxplot(data,patch_artist=True,showfliers=False);[p.set_hatch('//' if i%2 else '..') for i,p in enumerate(bp['boxes'])];ax.set_xticklabels(labs,rotation=25,ha='right');ax.set_ylabel('CMSA aggregation weight');ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig08_client_weight_separation.pdf',bbox_inches='tight');plt.close(fig)
    # 9 domain distance heatmap
    fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(distmat,cmap='viridis');ax.set_xticks(range(4));ax.set_yticks(range(4));ax.set_xticklabels(DOMAINS,rotation=35,ha='right');ax.set_yticklabels(DOMAINS)
    for i in range(4):
        for j in range(4): ax.text(j,i,f'{distmat[i,j]:.2f}',ha='center',va='center',fontsize=16,color='white' if distmat[i,j]>.25 else 'black')
    cb=fig.colorbar(im,ax=ax);cb.set_label('Mean Jensen-Shannon divergence');fig.tight_layout();fig.savefig(FIG/'fig09_domain_distance.pdf',bbox_inches='tight');plt.close(fig)
    # 10 family robustness top families
    ff=fam.copy(); ff['key']=ff.domain+' | '+ff.family.astype(str); ff=ff.sort_values('n',ascending=False).head(16).sort_values('robust_recall');fig,ax=plt.subplots(figsize=(12,9));bars=ax.barh(np.arange(len(ff)),ff.robust_recall,edgecolor='black');
    for i,b in enumerate(bars): b.set_hatch(['//','\\\\','xx','..'][i%4])
    ax.set_yticks(np.arange(len(ff)));ax.set_yticklabels(ff.key);ax.set_xlabel('MIRAGE-FL robust recall under timing evasion');ax.set_xlim(0,1.02);ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig10_family_robustness.pdf',bbox_inches='tight');plt.close(fig)
    # 11 packet transform invariant
    inv=json.loads((ROOT/'packet_validation'/'validation.json').read_text());fig,ax=plt.subplots(figsize=(9,6));vals=[inv['duration_before_s'],inv['duration_after_s']]; bars=ax.bar(['Before dilation','After dilation'],vals,edgecolor='black');bars[0].set_hatch('//');bars[1].set_hatch('xx');ax.set_ylabel('Capture duration (s)');ax.text(.5,max(vals)*.75,f"Packet bytes identical: {inv['same_packet_bytes']}\nDuration ratio: {inv['duration_ratio']:.3f}",ha='center',fontsize=18);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(FIG/'fig11_packet_timing_validator.pdf',bbox_inches='tight');plt.close(fig)

def main():
    head=load_kind('headline'); ab=load_kind('ablation'); cross=load_kind('cross'); frac=load_kind('fraction'); hist=load_aux('headline','history')
    sm,st,macro=summary_stats(head); ds,dist=dataset_characterization(); fam=family_table(); w,wsm=weight_table()
    absm=ab.groupby(['domain','method']).agg(mean=('robust_bacc','mean'),sd=('robust_bacc','std')).reset_index();absm['method_label']=absm.method.map(LABEL);absm.to_csv(TAB/'ablation_summary.csv',index=False)
    cross.groupby(['domain','method']).robust_bacc.agg(['mean','std']).reset_index().to_csv(TAB/'cross_domain_summary.csv',index=False)
    frac.groupby(['domain','mal_frac','method']).robust_bacc.agg(['mean','std']).reset_index().to_csv(TAB/'malicious_fraction_summary.csv',index=False)
    plots(head,sm,macro,ab,cross,frac,hist,w,fam,dist)
    facts={'headline_runs':len(head),'ablation_runs':len(ab),'fraction_runs':len(frac),'cross_runs':len(cross),'seeds_headline':int(head.seed.nunique()),'clients':20,'primary_malicious_fraction':.2,'macro_robust_bacc':macro.groupby('method').robust_bacc.mean().to_dict(),'packet_validation':json.loads((ROOT/'packet_validation'/'validation.json').read_text())}
    (TAB/'analysis_facts.json').write_text(json.dumps(facts,indent=2))
    print(json.dumps(facts,indent=2))
if __name__=='__main__': main()
