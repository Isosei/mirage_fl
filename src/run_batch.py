from pathlib import Path
import sys,time,json,traceback
import pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor,as_completed
from run_experiments import init_worker, one, OUT

def build(kind,dom):
    seeds=list(range(2026,2036)); tasks=[]
    if kind=='headline':
        for s in seeds:
            for m in ['FedAvg','FedProx','FedAT','Krum','TrimmedMean','GeoMedian','FLTrust','SDEA','MIRAGE-FL']: tasks.append({'kind':kind,'domain':dom,'seed':s,'method':m})
    elif kind=='ablation':
        for s in seeds:
            for m in ['MIRAGE-FL','NoTimingAT','NoMinimax','NoStrata','NoCap']: tasks.append({'kind':kind,'domain':dom,'seed':s,'method':m})
    elif kind=='fraction':
        for s in seeds[:3]:
            for frac in [0.,.1,.2,.3,.4]:
                for m in ['FedAvg','Krum','FLTrust','MIRAGE-FL']: tasks.append({'kind':kind,'domain':dom,'seed':s,'method':m,'mal_frac':frac})
    elif kind=='cross':
        for s in seeds[:5]:
            for m in ['FedAvg','Krum','FLTrust','SDEA','MIRAGE-FL']: tasks.append({'kind':kind,'domain':dom,'seed':s,'method':m})
    return tasks

def main(kind,dom):
    tasks=build(kind,dom); rows=[];hist=[];weights=[];fam=[];err=[];t0=time.time()
    with ProcessPoolExecutor(max_workers=4,initializer=init_worker) as ex:
        fut={ex.submit(one,t):t for t in tasks}
        for fu in as_completed(fut):
            try:
                r,h,w,f=fu.result();rows.append(r);hist.append(h);weights.append(w);fam.append(f)
            except Exception as e: err.append({**fut[fu],'error':repr(e),'trace':traceback.format_exc()})
    slug=dom.lower().replace('-','_')
    pd.DataFrame(rows).to_csv(OUT/f'{kind}_{slug}_runs.csv',index=False)
    pd.concat(hist,ignore_index=True).to_csv(OUT/f'{kind}_{slug}_history.csv',index=False)
    pd.concat(weights,ignore_index=True).to_csv(OUT/f'{kind}_{slug}_weights.csv',index=False)
    pd.concat(fam,ignore_index=True).to_csv(OUT/f'{kind}_{slug}_family.csv',index=False)
    (OUT/f'{kind}_{slug}_errors.json').write_text(json.dumps(err,indent=2))
    print(kind,dom,'runs',len(rows),'errors',len(err),'seconds',round(time.time()-t0,1))
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
