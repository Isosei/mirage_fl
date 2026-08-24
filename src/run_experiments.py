from pathlib import Path
import os, json, time, traceback
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
from mirage_fl import load_processed, run_federated

ROOT=Path(__file__).resolve().parents[1]
PROC=ROOT/'data'/'processed'; OUT=ROOT/'results'/'raw'; OUT.mkdir(parents=True,exist_ok=True)
GLOBAL=None

def init_worker():
    global GLOBAL
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    GLOBAL=load_processed(PROC)

def one(task):
    global GLOBAL
    kind=task['kind']; dom=task['domain']; seed=task['seed']; method=task['method']
    if kind=='cross':
        source=[]
        for name,(tr,te) in GLOBAL.items():
            if name==dom: continue
            z=tr.copy(); z['family']=name+'::'+z['family'].astype(str); source.append(z)
        tr=pd.concat(source,ignore_index=True); te=GLOBAL[dom][1]
        kwargs=dict(rounds=5,train_cap=18000,test_cap=5000,challenge_n=500,client_step_n=256,alpha=.5,k_clients=20,mal_frac=.2)
    elif kind=='fraction':
        tr,te=GLOBAL[dom]; kwargs=dict(rounds=5,train_cap=14000,test_cap=5000,challenge_n=500,client_step_n=256,alpha=.5,k_clients=20,mal_frac=task['mal_frac'])
    else:
        tr,te=GLOBAL[dom]; kwargs=dict(rounds=5,train_cap=14000,test_cap=5000,challenge_n=500,client_step_n=256,alpha=.5,k_clients=20,mal_frac=.2)
    res,h,w,f,*_=run_federated(tr,te,method,seed,**kwargs)
    rec={'kind':kind,'domain':dom,'seed':seed,'method':method,**res}
    if kind=='fraction': rec['mal_frac']=task['mal_frac']
    # per-run compact ancillary outputs
    h['kind']=kind;h['domain']=dom;h['seed']=seed;h['method']=method
    if kind=='fraction': h['mal_frac']=task['mal_frac']
    w['kind']=kind;w['domain']=dom;w['seed']=seed;w['method']=method
    if kind=='fraction': w['mal_frac']=task['mal_frac']
    f['kind']=kind;f['domain']=dom;f['seed']=seed;f['method']=method
    if kind=='fraction': f['mal_frac']=task['mal_frac']
    return rec,h,w,f

def main():
    domains=['UNSW-NB15','NF-BoT-IoT','NF-ToN-IoT','Mirai-Flow']
    seeds=list(range(2026,2036))
    methods=['FedAvg','FedProx','FedAT','Krum','TrimmedMean','GeoMedian','FLTrust','SDEA','MIRAGE-FL']
    tasks=[]
    for d in domains:
        for s in seeds:
            for m in methods: tasks.append({'kind':'headline','domain':d,'seed':s,'method':m})
    # ablations: 10 matched seeds
    for d in domains:
        for s in seeds:
            for m in ['MIRAGE-FL','NoTimingAT','NoMinimax','NoStrata','NoCap']:
                tasks.append({'kind':'ablation','domain':d,'seed':s,'method':m})
    # malicious fraction: three matched seeds to control compute, all 20-client settings
    for d in domains:
        for s in seeds[:3]:
            for frac in [0.0,0.1,0.2,0.3,0.4]:
                for m in ['FedAvg','Krum','FLTrust','MIRAGE-FL']:
                    tasks.append({'kind':'fraction','domain':d,'seed':s,'method':m,'mal_frac':frac})
    # leave-one-domain-out: five matched seeds
    for d in domains:
        for s in seeds[:3]:
            for m in ['FedAvg','Krum','FLTrust','SDEA','MIRAGE-FL']:
                tasks.append({'kind':'cross','domain':d,'seed':s,'method':m})
    print('tasks',len(tasks),flush=True)
    rows=[]; hist=[]; weights=[]; fam=[]; errors=[]; t0=time.time()
    with ProcessPoolExecutor(max_workers=4,initializer=init_worker) as ex:
        fut={ex.submit(one,t):t for t in tasks}
        for i,future in enumerate(as_completed(fut),1):
            t=fut[future]
            try:
                r,h,w,fa=future.result(); rows.append(r); hist.append(h); weights.append(w); fam.append(fa)
            except Exception as e:
                errors.append({**t,'error':repr(e),'trace':traceback.format_exc()})
            if i%50==0: print(i,'/',len(tasks),'elapsed',round(time.time()-t0,1),'errors',len(errors),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'all_runs.csv',index=False)
    pd.concat(hist,ignore_index=True).to_csv(OUT/'round_history.csv',index=False)
    pd.concat(weights,ignore_index=True).to_csv(OUT/'client_weights.csv',index=False)
    pd.concat(fam,ignore_index=True).to_csv(OUT/'family_results.csv',index=False)
    (OUT/'errors.json').write_text(json.dumps(errors,indent=2))
    print('done',len(rows),'errors',len(errors),'seconds',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
