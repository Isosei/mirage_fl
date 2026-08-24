from __future__ import annotations
import copy, hashlib, math, os, random, struct, time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, accuracy_score
from scipy.optimize import linprog

BASE_FEATURES=["protocol","in_bytes","out_bytes","in_pkts","out_pkts","duration_ms"]
FEATURES=BASE_FEATURES+["pkt_rate","byte_rate"]


def seed_all(seed:int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def derive_features(df:pd.DataFrame)->pd.DataFrame:
    x=df.copy()
    dur_s=np.maximum(pd.to_numeric(x['duration_ms'],errors='coerce').fillna(0).to_numpy(dtype=float)/1000.0,1e-3)
    pkts=pd.to_numeric(x['in_pkts'],errors='coerce').fillna(0).to_numpy(dtype=float)+pd.to_numeric(x['out_pkts'],errors='coerce').fillna(0).to_numpy(dtype=float)
    byt=pd.to_numeric(x['in_bytes'],errors='coerce').fillna(0).to_numpy(dtype=float)+pd.to_numeric(x['out_bytes'],errors='coerce').fillna(0).to_numpy(dtype=float)
    x['pkt_rate']=pkts/dur_s
    x['byte_rate']=byt/dur_s
    return x


def load_processed(processed_dir:Path):
    mapping={
        'UNSW-NB15':('unsw_nb15_train.csv','unsw_nb15_test.csv'),
        'NF-BoT-IoT':('nf_bot_iot_train.csv','nf_bot_iot_test.csv'),
        'NF-ToN-IoT':('nf_ton_iot_train.csv','nf_ton_iot_test.csv'),
        'Mirai-Flow':('mirai_flow_train.csv','mirai_flow_test.csv'),
    }
    out={}
    for name,(a,b) in mapping.items():
        tr=derive_features(pd.read_csv(processed_dir/a)); te=derive_features(pd.read_csv(processed_dir/b))
        out[name]=(tr,te)
    return out


def stratified_real_cap(df:pd.DataFrame,n:int,seed:int)->pd.DataFrame:
    if n is None or len(df)<=n: return df.reset_index(drop=True)
    rng=np.random.default_rng(seed)
    # preserve family diversity and both labels without generating rows
    groups=[]
    keys=df['family'].astype(str)+'|'+df['label'].astype(str)
    vc=keys.value_counts()
    alloc={k:max(20,int(round(n*v/len(df)))) for k,v in vc.items()}
    # adjust down if needed
    while sum(alloc.values())>n:
        k=max(alloc,key=alloc.get)
        if alloc[k]>20: alloc[k]-=1
        else: break
    selected=[]
    for k,g in df.groupby(keys):
        take=min(len(g),alloc.get(k,20))
        selected.extend(rng.choice(g.index.to_numpy(),size=take,replace=False).tolist())
    if len(selected)<n:
        rem=np.setdiff1d(df.index.to_numpy(),np.asarray(selected,dtype=int))
        take=min(n-len(selected),len(rem))
        selected.extend(rng.choice(rem,size=take,replace=False).tolist())
    return df.loc[selected[:n]].sample(frac=1,random_state=seed).reset_index(drop=True)


@dataclass
class Scaler:
    scaler:StandardScaler
    @classmethod
    def fit(cls,raw:np.ndarray):
        z=np.asarray(raw,float).copy()
        # protocol is kept linear; nonnegative heavy-tailed features are log1p transformed
        z[:,1:]=np.log1p(np.clip(z[:,1:],0,None))
        return cls(StandardScaler().fit(z))
    def transform(self,raw:np.ndarray):
        z=np.asarray(raw,float).copy(); z[:,1:]=np.log1p(np.clip(z[:,1:],0,None))
        return self.scaler.transform(z).astype(np.float32)
    def inverse(self,x:np.ndarray):
        z=self.scaler.inverse_transform(np.asarray(x,float)); z[:,1:]=np.expm1(z[:,1:]); z[:,1:]=np.clip(z[:,1:],0,None); return z


class MLP(nn.Module):
    def __init__(self,d=8):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.LayerNorm(32),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x): return self.net(x).squeeze(-1)


def get_state(m): return {k:v.detach().clone() for k,v in m.state_dict().items()}
def set_state(m,s): m.load_state_dict({k:v.detach().clone() for k,v in s.items()})
def delta(new,old): return {k:new[k]-old[k] for k in old}
def add_delta(s,d,a=1.0): return {k:s[k]+a*d[k] for k in s}
def dvec(d): return torch.cat([v.detach().reshape(-1).cpu() for v in d.values()])
def clip_delta(d,cap):
    v=dvec(d); n=float(torch.norm(v)+1e-12); scale=min(1.0,cap/n) if cap>0 else 1.0
    return {k:v0*scale for k,v0 in d.items()},n,scale


def timing_transform_raw(raw:np.ndarray,factor:float)->np.ndarray:
    """Packet-executable timing dilation model.
    Packet bytes/counts/protocol stay fixed. Only timestamps are dilated, so flow duration is
    multiplied by factor and rates are divided by factor. This is exactly what a PCAP timestamp
    dilation engine implements without touching packet contents.
    """
    z=np.asarray(raw,float).copy(); f=float(factor)
    z[:,5]=np.maximum(z[:,5]*f,0.0)
    z[:,6]=np.maximum(z[:,6]/f,0.0)
    z[:,7]=np.maximum(z[:,7]/f,0.0)
    return z


def worst_timing_attack(model,raw:np.ndarray,y:np.ndarray,scaler:Scaler,factors=(0.5,0.7,1.4,2.0),max_n=None):
    """Choose, per malicious sample, the timing dilation yielding minimum malicious probability."""
    raw=np.asarray(raw,float); y=np.asarray(y,int)
    out=raw.copy(); idx=np.where(y==1)[0]
    if len(idx)==0: return out
    if max_n and len(idx)>max_n: idx=idx[:max_n]
    candidates=[]
    model.eval()
    with torch.no_grad():
        for f in factors:
            zz=timing_transform_raw(raw[idx],f)
            pr=torch.sigmoid(model(torch.tensor(scaler.transform(zz),dtype=torch.float32))).cpu().numpy()
            candidates.append(pr)
    mat=np.stack(candidates,axis=1); best=np.argmin(mat,axis=1)
    for j,f in enumerate(factors):
        take=idx[best==j]
        if len(take): out[take]=timing_transform_raw(raw[take],f)
    return out


def evaluate(model,raw:np.ndarray,y:np.ndarray,scaler:Scaler,attack=False,factors=(0.5,0.7,1.4,2.0)):
    rr=worst_timing_attack(model,raw,y,scaler,factors) if attack else raw
    model.eval()
    with torch.no_grad():
        p=torch.sigmoid(model(torch.tensor(scaler.transform(rr),dtype=torch.float32))).cpu().numpy()
    pred=(p>=0.5).astype(int)
    metrics={'bacc':balanced_accuracy_score(y,pred),'acc':accuracy_score(y,pred),'f1':f1_score(y,pred,zero_division=0)}
    try: metrics['auc']=roc_auc_score(y,p)
    except Exception: metrics['auc']=float('nan')
    mal=(y==1)
    metrics['evasion_rate']=float(np.mean(pred[mal]==0)) if mal.any() else float('nan')
    return metrics,p


def partition_dirichlet(df:pd.DataFrame,k:int,alpha:float,seed:int,min_n=80):
    rng=np.random.default_rng(seed); labels=df['label'].to_numpy(); fam=df['family'].astype(str).to_numpy()
    strata=np.array([f'{a}|{b}' for a,b in zip(labels,fam)])
    buckets=[[] for _ in range(k)]
    for s in np.unique(strata):
        inds=np.where(strata==s)[0]; rng.shuffle(inds)
        probs=rng.dirichlet(np.ones(k)*alpha); counts=rng.multinomial(len(inds),probs)
        pos=0
        for i,c in enumerate(counts): buckets[i].extend(inds[pos:pos+c].tolist()); pos+=c
    # repair pathological tiny clients using rows from largest clients, no duplication
    sizes=np.array([len(x) for x in buckets])
    for i in np.argsort(sizes):
        while len(buckets[i])<min_n:
            j=int(np.argmax([len(x) for x in buckets]))
            if j==i or len(buckets[j])<=min_n: break
            move=buckets[j].pop(); buckets[i].append(move)
    for b in buckets: rng.shuffle(b)
    return buckets


def local_train(base_state,raw:np.ndarray,y:np.ndarray,scaler:Scaler,seed:int,adversarial=False,epochs=1,batch=128,lr=0.012,factors=(0.7,1.4,2.0),prox_mu=0.0):
    seed_all(seed); m=MLP(); set_state(m,base_state); m.train(); opt=torch.optim.Adam(m.parameters(),lr=lr)
    base_params={k:v.detach().clone() for k,v in base_state.items()}
    n=len(y); rng=np.random.default_rng(seed)
    for ep in range(epochs):
        inds=rng.permutation(n)
        for st in range(0,n,batch):
            ix=inds[st:st+batch]; rb=raw[ix]; yb=y[ix].astype(np.float32)
            xb=torch.tensor(scaler.transform(rb),dtype=torch.float32); yt=torch.tensor(yb,dtype=torch.float32)
            logits=m(xb); pos=float((yb==1).sum()); neg=float((yb==0).sum()); pw=np.clip(neg/max(pos,1.0),0.5,3.0)
            loss=F.binary_cross_entropy_with_logits(logits,yt,pos_weight=torch.tensor(pw,dtype=torch.float32))
            if adversarial and np.any(yb==1):
                # select hardest timing factor under current model; training uses actual feasible transformed flows
                ra=worst_timing_attack(m,rb,yb.astype(int),scaler,factors)
                xa=torch.tensor(scaler.transform(ra),dtype=torch.float32)
                loss_adv=F.binary_cross_entropy_with_logits(m(xa),yt,pos_weight=torch.tensor(pw,dtype=torch.float32))
                loss=0.45*loss+0.55*loss_adv
            if prox_mu>0:
                prox=0.0
                for name,p in m.named_parameters(): prox=prox+torch.sum((p-base_params[name])**2)
                loss=loss+0.5*prox_mu*prox
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step()
    return delta(get_state(m),base_state)


def weighted_sum(ds:List[Dict[str,torch.Tensor]],weights):
    w=np.asarray(weights,float); w=w/(w.sum()+1e-12)
    return {k:sum(float(wi)*d[k] for wi,d in zip(w,ds)) for k in ds[0]}


def coordinate_trimmed_mean(ds,trim_frac=0.2):
    out={}
    for k in ds[0]:
        stack=torch.stack([d[k] for d in ds],0); n=stack.shape[0]; trim=int(math.floor(trim_frac*n))
        vals,_=torch.sort(stack,dim=0); vals=vals[trim:n-trim] if n>2*trim else vals
        out[k]=vals.mean(0)
    return out


def geometric_median(ds,iters=12,eps=1e-6):
    # Weiszfeld in vector space, map back to tensor shapes
    vecs=torch.stack([dvec(d) for d in ds]).double(); x=vecs.mean(0)
    for _ in range(iters):
        dist=torch.norm(vecs-x,dim=1).clamp_min(eps); ww=1.0/dist; xn=(ww[:,None]*vecs).sum(0)/ww.sum()
        if torch.norm(xn-x)<1e-7: x=xn; break
        x=xn
    out={}; pos=0
    for k,v in ds[0].items():
        n=v.numel(); out[k]=x[pos:pos+n].reshape(v.shape).to(v.dtype); pos+=n
    return out


def krum(ds,byz=4):
    vec=torch.stack([dvec(d) for d in ds]).double(); n=len(ds); nb=max(1,n-byz-2)
    dist=torch.cdist(vec,vec,p=2)**2; scores=[]
    for i in range(n):
        x=torch.cat([dist[i,:i],dist[i,i+1:]])
        scores.append(float(torch.topk(x,k=min(nb,len(x)),largest=False).values.sum()))
    return ds[int(np.argmin(scores))]


def fltrust_weights(ds,server_delta):
    s=dvec(server_delta).double(); sn=float(torch.norm(s)+1e-12); ws=[]
    for d in ds:
        v=dvec(d).double(); c=float(torch.dot(v,s)/(torch.norm(v)*sn+1e-12)); ws.append(max(0.0,c))
    if sum(ws)<=1e-12: return np.ones(len(ds))/len(ds)
    return np.asarray(ws)/sum(ws)


def candidate_losses(base_state,d,challenge_raw,challenge_y,challenge_family,scaler,factors=(0.5,0.7,1.4,2.0)):
    m=MLP(); set_state(m,add_delta(base_state,d)); m.eval()
    rr=np.asarray(challenge_raw,float); yy=np.asarray(challenge_y,int); fam=np.asarray(challenge_family,str)
    strata=[]; names=[]
    # clean benign, clean malicious, robust malicious and family-robust strata with enough rows
    groups=[('clean_benign',(yy==0),False),('clean_malicious',(yy==1),False),('timing_malicious',(yy==1),True)]
    for name,mask,attack in groups:
        if mask.sum()<5: continue
        r=worst_timing_attack(m,rr[mask],yy[mask],scaler,factors) if attack else rr[mask]
        with torch.no_grad():
            z=m(torch.tensor(scaler.transform(r),dtype=torch.float32)); yt=torch.tensor(yy[mask].astype(np.float32)); l=float(F.binary_cross_entropy_with_logits(z,yt).item())
        strata.append(l); names.append(name)
    for f in sorted(set(fam[yy==1])):
        mask=(yy==1)&(fam==f)
        if mask.sum()<25: continue
        r=worst_timing_attack(m,rr[mask],yy[mask],scaler,factors)
        with torch.no_grad():
            z=m(torch.tensor(scaler.transform(r),dtype=torch.float32)); yt=torch.ones(len(r)); l=float(F.binary_cross_entropy_with_logits(z,yt).item())
        strata.append(l); names.append('family:'+str(f)[:24])
    return np.asarray(strata,float),names


def cmsa_weights(base_state,ds,challenge_raw,challenge_y,challenge_family,scaler,w_cap=0.16,shrink=0.82,factors=(0.5,0.7,1.4,2.0)):
    """Counterfactual minimax security aggregation.
    The server evaluates each clipped client update after applying it counterfactually to the current global model.
    It solves a linear program minimizing the worst stratum loss, then shrinks toward uniform weights.
    """
    loss_rows=[]; names=None
    for d in ds:
        l,nm=candidate_losses(base_state,d,challenge_raw,challenge_y,challenge_family,scaler,factors)
        loss_rows.append(l); names=nm
    L=np.stack(loss_rows,axis=0) # K x G
    K,G=L.shape
    # variables: K weights + t. min t with L^T w <= t
    c=np.zeros(K+1); c[-1]=1.0
    A=np.zeros((G,K+1)); A[:,:K]=L.T; A[:,-1]=-1.0
    b=np.zeros(G)
    Aeq=np.zeros((1,K+1)); Aeq[0,:K]=1.0; beq=np.array([1.0])
    bounds=[(0.0,w_cap) for _ in range(K)]+[(0.0,None)]
    res=linprog(c,A_ub=A,b_ub=b,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs')
    if not res.success:
        w=np.ones(K)/K
    else:
        w=np.maximum(res.x[:K],0); w=w/(w.sum()+1e-12)
    w=(1-shrink)*(np.ones(K)/K)+shrink*w; w=w/w.sum()
    return w,L,names


def sdea_entropy_weights(base_state,ds,public_raw,scaler,temp=8.0):
    # faithful high-level comparator: label-free public prediction entropy favors low-entropy candidate models.
    ent=[]
    x=torch.tensor(scaler.transform(public_raw),dtype=torch.float32)
    for d in ds:
        m=MLP(); set_state(m,add_delta(base_state,d)); m.eval()
        with torch.no_grad():
            p=torch.sigmoid(m(x)).clamp(1e-6,1-1e-6); h=(-p*torch.log(p)-(1-p)*torch.log(1-p)).mean().item()
        ent.append(h)
    z=-temp*(np.asarray(ent)-np.min(ent)); w=np.exp(z-np.max(z)); return w/w.sum()


def server_reference_delta(base_state,raw,y,scaler,seed):
    # trusted small server panel update used by FLTrust comparator only
    return local_train(base_state,raw,y,scaler,seed,adversarial=False,epochs=1,batch=128,lr=0.006)


def challenge_ascent_delta(base_state,raw,y,scaler,step=0.08,factors=(0.5,0.7,1.4,2.0)):
    m=MLP(); set_state(m,base_state); m.train()
    # maximize joint clean + timing loss; return a single ascent direction in parameter space
    rr=worst_timing_attack(m,raw,y,scaler,factors)
    x=torch.tensor(scaler.transform(rr),dtype=torch.float32); yt=torch.tensor(y.astype(np.float32))
    loss=F.binary_cross_entropy_with_logits(m(x),yt); m.zero_grad(); loss.backward()
    d={}
    for name,p in m.named_parameters(): d[name]=step*p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
    return d


def poison_update(honest_d,ascent_d,mode='adaptive',strength=3.0,alpha=0.75):
    if mode=='signflip': return {k:-strength*v for k,v in honest_d.items()}
    if mode=='adaptive':
        # blend honest-shaped update with validation-loss ascent. The attacker retains part of the benign trajectory to evade geometry filters.
        hv=dvec(honest_d); av=dvec(ascent_d); hn=float(torch.norm(hv)+1e-12); an=float(torch.norm(av)+1e-12)
        scale=hn/(an+1e-12)
        return {k:(1-alpha)*honest_d[k]+alpha*strength*scale*ascent_d[k] for k in honest_d}
    return honest_d


def run_federated(train_df,test_df,method:str,seed:int,k_clients=20,alpha=0.5,rounds=8,mal_frac=0.20,attack_mode='adaptive',train_cap=20000,test_cap=8000,challenge_n=1200,client_step_n=512,return_weights=False):
    seed_all(seed)
    tr=stratified_real_cap(train_df,train_cap,seed); te=stratified_real_cap(test_df,test_cap,seed+991)
    # held-out server challenge is real data and is excluded from client training
    rng=np.random.default_rng(seed+17)
    inds=np.arange(len(tr)); rng.shuffle(inds); ch_idx=inds[:min(challenge_n,len(inds)//5)]; cl_idx=inds[len(ch_idx):]
    ch=tr.iloc[ch_idx].reset_index(drop=True); clients_df=tr.iloc[cl_idx].reset_index(drop=True)
    scaler=Scaler.fit(clients_df[FEATURES].to_numpy(float))
    parts=partition_dirichlet(clients_df,k_clients,alpha,seed+33,min_n=100)
    base_model=MLP(); seed_all(seed+1)
    # start from deterministic Xavier defaults then mild server warm-start to avoid meaningless round-0 candidate evaluation
    state=get_state(base_model)
    warm_n=min(800,len(ch)); state=add_delta(state, local_train(state,ch[FEATURES].to_numpy(float)[:warm_n],ch['label'].to_numpy(int)[:warm_n],scaler,seed+2,False,epochs=1,batch=128,lr=.008))
    n_mal=int(round(k_clients*mal_frac)); mal_ids=set(range(n_mal))
    history=[]; weight_rows=[]
    ch_raw=ch[FEATURES].to_numpy(float); ch_y=ch['label'].to_numpy(int); ch_fam=ch['family'].astype(str).to_numpy()
    # server reference uses a disjoint slice of challenge when possible
    ref_raw=ch_raw[:min(400,len(ch_raw))]; ref_y=ch_y[:len(ref_raw)]
    for r in range(rounds):
        ds=[]; honest_ds=[]; meta=[]
        for cid,pidx in enumerate(parts):
            # sample a fresh real local subset each round to avoid repeatedly iterating all rows
            prng=np.random.default_rng(seed*10000+r*137+cid)
            take=np.asarray(pidx,dtype=int)
            if len(take)>client_step_n: take=prng.choice(take,size=client_step_n,replace=False)
            cdf=clients_df.iloc[take]
            adversarial=(method in {'FedAT','FLTrust','SDEA','MIRAGE-FL','NoMinimax','NoStrata','NoCap'})
            prox=.01 if method=='FedProx' else 0.0
            d=local_train(state,cdf[FEATURES].to_numpy(float),cdf['label'].to_numpy(int),scaler,seed+r*100+cid,adversarial=adversarial,epochs=1,batch=128,lr=.010,prox_mu=prox)
            honest_ds.append(d)
        # one adaptive ascent direction per round from server challenge. In a strong threat model compromised clients know the defense/panel distribution.
        ascent=challenge_ascent_delta(state,ch_raw,ch_y,scaler,step=.05)
        for cid,d in enumerate(honest_ds):
            if cid in mal_ids and mal_frac>0:
                d=poison_update(d,ascent,mode=attack_mode,strength=4.0,alpha=.85)
            ds.append(d); meta.append({'cid':cid,'malicious':int(cid in mal_ids)})
        # common norm clip for methods whose definitions can accept it; ablation NoCap omits it
        norms=np.array([float(torch.norm(dvec(d))) for d in ds]); cap=float(np.median(norms)*2.5+1e-8)
        clipped=[]
        for d in ds:
            if method=='NoCap': clipped.append(d)
            else: clipped.append(clip_delta(d,cap)[0])
        ds=clipped
        if method in {'FedAvg','FedProx','FedAT'}:
            w=np.ones(k_clients)/k_clients; agg=weighted_sum(ds,w); L=None; sn=None
        elif method=='Krum':
            agg=krum(ds,byz=max(1,n_mal)); w=np.zeros(k_clients); # infer selected by minimum distance to agg
            av=dvec(agg); j=int(np.argmin([float(torch.norm(dvec(d)-av)) for d in ds])); w[j]=1.0; L=None; sn=None
        elif method=='TrimmedMean':
            agg=coordinate_trimmed_mean(ds,trim_frac=min(.2,max(.05,mal_frac))); w=np.ones(k_clients)/k_clients; L=None; sn=None
        elif method=='GeoMedian':
            agg=geometric_median(ds); w=np.ones(k_clients)/k_clients; L=None; sn=None
        elif method=='FLTrust':
            sd=server_reference_delta(state,ref_raw,ref_y,scaler,seed+r+1000); w=fltrust_weights(ds,sd); agg=weighted_sum(ds,w); L=None; sn=None
        elif method=='SDEA':
            w=sdea_entropy_weights(state,ds,ch_raw,scaler); agg=weighted_sum(ds,w); L=None; sn=None
        elif method=='NoMinimax':
            # same feasible local training, no security-aware aggregation
            w=np.ones(k_clients)/k_clients; agg=weighted_sum(ds,w); L=None; sn=None
        elif method=='NoStrata':
            # counterfactual candidate loss reduced to a scalar average rather than minimax strata
            loss=[]
            for d in ds:
                l,_=candidate_losses(state,d,ch_raw,ch_y,ch_fam,scaler)
                loss.append(float(np.mean(l)))
            z=-10*(np.asarray(loss)-np.min(loss)); w=np.exp(z-np.max(z)); w=w/w.sum(); agg=weighted_sum(ds,w); L=None; sn=None
        else: # MIRAGE-FL
            w,L,sn=cmsa_weights(state,ds,ch_raw,ch_y,ch_fam,scaler,w_cap=max(.08,1.8/k_clients),shrink=.85)
            agg=weighted_sum(ds,w)
        state=add_delta(state,agg)
        m=MLP(); set_state(m,state)
        clean,_=evaluate(m,te[FEATURES].to_numpy(float),te['label'].to_numpy(int),scaler,attack=False)
        robust,_=evaluate(m,te[FEATURES].to_numpy(float),te['label'].to_numpy(int),scaler,attack=True)
        history.append({'round':r+1,'clean_bacc':clean['bacc'],'robust_bacc':robust['bacc'],'clean_auc':clean['auc'],'robust_auc':robust['auc'],'evasion_rate':robust['evasion_rate']})
        for i,mi in enumerate(meta):
            weight_rows.append({'round':r+1,'client':i,'malicious':mi['malicious'],'weight':float(w[i]) if i<len(w) else np.nan,'norm':float(norms[i])})
    m=MLP(); set_state(m,state)
    te_raw=te[FEATURES].to_numpy(float); te_y=te['label'].to_numpy(int)
    clean,pclean=evaluate(m,te_raw,te_y,scaler,attack=False); robust,prob=evaluate(m,te_raw,te_y,scaler,attack=True)
    result={**{f'clean_{k}':v for k,v in clean.items()},**{f'robust_{k}':v for k,v in robust.items()}}
    # family evasion and permutation sensitivity for boundary analysis
    famrows=[]
    attacked=worst_timing_attack(m,te_raw,te_y,scaler)
    with torch.no_grad(): pred=(torch.sigmoid(m(torch.tensor(scaler.transform(attacked),dtype=torch.float32))).numpy()>=.5).astype(int)
    fam=te['family'].astype(str).to_numpy()
    for f in sorted(set(fam[te_y==1])):
        mask=(te_y==1)&(fam==f)
        if mask.sum(): famrows.append({'family':f,'n':int(mask.sum()),'robust_recall':float(np.mean(pred[mask]==1)),'evasion_rate':float(np.mean(pred[mask]==0))})
    return result,pd.DataFrame(history),pd.DataFrame(weight_rows),pd.DataFrame(famrows),m,scaler,te


# ---- PCAP timestamp-only validation engine ----
def write_test_pcap(path:Path,n=12):
    """Format-level software test capture. Not an experimental dataset.
    Frames are fixed byte strings; the timing engine is evaluated for byte preservation.
    """
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    # Ethernet + IPv4 + UDP-like fixed frame bytes; only PCAP timestamps are used by the validator.
    frame=bytes.fromhex('00112233445566778899aabb08004500001c00010000401100000a0000010a00000204d2162e00080000')
    with path.open('wb') as f:
        f.write(struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,65535,1))
        base=1700000000.0
        for i in range(n):
            ts=base+i*0.013
            sec=int(ts); usec=int(round((ts-sec)*1e6)); f.write(struct.pack('<IIII',sec,usec,len(frame),len(frame))); f.write(frame)


def pcap_timestamp_dilate(src:Path,dst:Path,factor:float):
    src=Path(src); dst=Path(dst)
    data=src.read_bytes()
    if len(data)<24: raise ValueError('short pcap')
    magic=data[:4]
    if magic==b'\xd4\xc3\xb2\xa1': endian='<'; nano=False
    elif magic==b'\xa1\xb2\xc3\xd4': endian='>'; nano=False
    elif magic==b'\x4d\x3c\xb2\xa1': endian='<'; nano=True
    elif magic==b'\xa1\xb2\x3c\x4d': endian='>'; nano=True
    else: raise ValueError('classic PCAP required')
    out=bytearray(data[:24]); pos=24; rec=[]
    while pos+16<=len(data):
        sec,frac,inc,orig=struct.unpack(endian+'IIII',data[pos:pos+16]); payload=data[pos+16:pos+16+inc]
        if len(payload)<inc: break
        scale=1e9 if nano else 1e6; t=sec+frac/scale; rec.append((t,inc,orig,payload)); pos+=16+inc
    if not rec: raise ValueError('no packets')
    t0=rec[0][0]
    for t,inc,orig,payload in rec:
        nt=t0+(t-t0)*factor; sec=int(nt); frac=int(round((nt-sec)*(1e9 if nano else 1e6)))
        out.extend(struct.pack(endian+'IIII',sec,frac,inc,orig)); out.extend(payload)
    dst.write_bytes(out)
    return len(rec)


def pcap_invariants(src:Path,dst:Path):
    def read(path):
        data=Path(path).read_bytes(); magic=data[:4]; endian='<' if magic in (b'\xd4\xc3\xb2\xa1',b'\x4d\x3c\xb2\xa1') else '>'; nano=magic in (b'\x4d\x3c\xb2\xa1',b'\xa1\xb2\x3c\x4d'); pos=24; rows=[]
        while pos+16<=len(data):
            sec,frac,inc,orig=struct.unpack(endian+'IIII',data[pos:pos+16]); payload=data[pos+16:pos+16+inc]; rows.append((sec+frac/(1e9 if nano else 1e6),inc,orig,hashlib.sha256(payload).hexdigest())); pos+=16+inc
        return rows
    a=read(src); b=read(dst)
    same_bytes=(len(a)==len(b) and all(x[1:]==y[1:] for x,y in zip(a,b)))
    dur0=a[-1][0]-a[0][0] if len(a)>1 else 0; dur1=b[-1][0]-b[0][0] if len(b)>1 else 0
    return {'packets':len(a),'same_packet_bytes':bool(same_bytes),'duration_before_s':dur0,'duration_after_s':dur1,'duration_ratio':dur1/dur0 if dur0>0 else np.nan,
            'input_sha256':hashlib.sha256(Path(src).read_bytes()).hexdigest(),
            'output_sha256':hashlib.sha256(Path(dst).read_bytes()).hexdigest()}
