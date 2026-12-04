#!/usr/bin/env python3
"""H11b: exact coupled finite-box excess certificate, matched H11a checkpoint replay.
Uses a piecewise-linear reduction; independent full LP reference in self-test.
Requires numpy, scipy (self-test only). No inference, no task holdout.
"""
import argparse, csv, hashlib, importlib.util, json, math, tempfile, time
from collections import defaultdict
from pathlib import Path
import numpy as np

EPS=1e-8
H11A_MANIFEST='cca7d8691eba74f5a4ef53a64bfa6c3165136d75fcfa725c1f1438be7e9d6c2b'
H11A_HELPER='49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27'
FRACS=(0.,.25,.5,.75,1.)
RHOS=(.5,0.,.25,1.)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def save(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0])); w.writeheader();w.writerows(rr)
def helper(path):
    req(sha(path)==H11A_HELPER,'H11a source hash mismatch')
    spec=importlib.util.spec_from_file_location('h11a_pinned',path); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def coupled(L,H,p,rho):
    """All C(a)=max_R [r(a,R)-min_b r(b,R)] on one feasible prefix.
    Arrays indexed by comparator b, numerator competitor c, worst task j.
    Complexity O(n^2 q^2+n^2 q log q), memory O(n^2 q^2).
    """
    L,H,p=np.asarray(L,float),np.asarray(H,float),np.asarray(p,float)
    n,q=L.shape
    req(H.shape==L.shape and p.shape==(q,) and np.all(L<=H) and np.all(p>=0) and abs(p.sum()-1)<EPS and 0<=rho<=1,'Invalid inputs')
    if n==1:return np.zeros(1)
    alpha=1-rho
    # Comparator b takes H_b. All nonactive competitors take L_d.
    D=H[None,:,:]-H[:,None,:] # b,c,j
    A=L[None,:,:]-H[:,None,:]
    base=alpha*(A@p)+rho*A.max(axis=-1); idx=np.arange(n);base[idx,idx]=0
    # K_{bc}=max_{d!=c} g(L_d-H_b), including zero self comparison.
    ib=base.argmax(axis=1); kb=base.max(axis=1)
    second=np.where(idx[None,:]==ib[:,None],-np.inf,base).max(axis=1)
    K=np.maximum(0,np.where(idx[None,:]==ib[:,None],second[:,None],kb[:,None]))
    # g(t)=alpha sum p_i min(D_i,t)+rho*t, t in [min D,max D].
    T=np.sort(D,axis=-1)
    f=alpha*(np.minimum(D[:,:,None,:],T[:,:,:,None])@p)+rho*T
    # First crossing of K, clamped to domain endpoints. Interpolate exactly
    # on the piecewise-linear segment (ties/flat segments handled explicitly).
    if q==1: root=T[:,:,0]
    else:
        j=np.sum(f<K[:,:,None],axis=-1)
        hi=np.clip(j,1,q-1); lo=hi-1
        pick=lambda x,k:np.take_along_axis(x,k[:,:,None],axis=-1)[:,:,0]
        tl,th,fl,fh=pick(T,lo),pick(T,hi),pick(f,lo),pick(f,hi)
        ratio=np.divide(K-fl,fh-fl,out=np.zeros_like(K),where=fh>fl)
        root=tl+np.clip(ratio,0,1)*(th-tl)
        root=np.where(j==0,T[:,:,0],np.where(j==q,T[:,:,-1],root))
    t=np.maximum(np.maximum(A.max(axis=-1)[:,:,None],D),root[:,:,None])
    mean=alpha*(np.minimum(D[:,:,None,:],t[:,:,:,None])@p)
    correction=mean+rho*D-np.maximum(K[:,:,None],mean+rho*t)
    # c=b: R_c=H_b fixed, not a free active row.
    correction[idx,idx,:]=-np.maximum(0,kb)[:,None]
    # c=a self witness is zero (cannot give positive excess); exclude.
    best_idx=correction.argmax(axis=1); best=correction.max(axis=1)
    alt=np.where(idx[None,:,None]==best_idx[:,None,:],-np.inf,correction).max(axis=1)
    diff=H[None,:,:]-L[:,None,:] # a,b,j
    scores=alpha*(diff@p)[:,:,None]+rho*diff+np.where(idx[:,None,None]==best_idx[None,:,:],alt[None,:,:],best[None,:,:])
    scores[idx,idx,:]=0
    return np.maximum(0,scores.max(axis=(1,2)))

def lp_reference(L,H,p,rho):
    """Independent full-box LP enumeration, not the reduced solver."""
    from scipy.optimize import linprog
    n,q=L.shape; W=(1-rho)*p[None,:]+rho*np.eye(q)
    def witnesses(a):
        vv=[]
        for c in range(n):
            for w in W:
                x=np.zeros((n,q));x[c]+=w;x[a]-=w;vv.append(x.ravel())
        return np.unique(vv,axis=0)
    V=[witnesses(a) for a in range(n)]; out=np.zeros(n); box=list(zip(L.ravel(),H.ravel()))+[(None,None)]
    objective=np.r_[np.zeros(n*q),-1.]
    for a in range(n):
        for b in range(n):
            if a==b:continue
            for u in V[a]:
                if not np.any(u):continue
                # t <= (u-v)^T R for every comparator witness v.
                mat=np.column_stack((V[b]-u,np.ones(len(V[b]))))
                res=linprog(objective,A_ub=mat,b_ub=np.zeros(len(mat)),bounds=box,method='highs')
                req(res.success,'LP failed: '+res.message);out[a]=max(out[a],-res.fun)
    return out

def regrets(R,p,rho):
    d=R[None,:,:]-R[:,None,:]; return ((1-rho)*(d@p)+rho*d.max(axis=-1)).max(axis=1)
def self_test():
    rng=np.random.default_rng(20261204); checks=0; max_err=0.
    for rho in RHOS:
        for n,q in [(1,2),(2,1),(2,3),(3,2),(3,3),(4,2)]:
            for mode in ('continuous','discrete','exact'):
                p=rng.random(q);p/=p.sum();l=rng.random((n,q));h=l+(1-l)*rng.random((n,q))
                if mode=='discrete':l=np.round(l*2)/2;h=np.maximum(l,np.round(h*2)/2)
                if mode=='exact':h=l.copy()
                c=coupled(l,h,p,rho); ref=lp_reference(l,h,p,rho);err=float(np.max(np.abs(c-ref)));max_err=max(max_err,err);req(err<EPS,'Reduced solver/LP mismatch');checks+=1
                r=l+(h-l)*rng.random(l.shape);v=regrets(r,p,rho);req(np.all(v-v.min()<=c+EPS),'Containment');ll=l.copy();hh=h.copy();ll[0,0]=hh[0,0]=r[0,0];req(np.all(coupled(ll,hh,p,rho)<=c+EPS),'Nonmonotone coupled certificate')
                if mode=='exact':req(np.allclose(c,v-v.min(),atol=EPS),'Exact reward box')
    # Degenerate nominal weights and ties.
    for rho in RHOS:
        l=np.array([[0,0,0],[.5,0,1],[0,.5,0.]]);h=np.array([[1,1,1],[.5,1,1],[1,.5,1.]])
        p=np.array([0.,1.,0.]);req(np.allclose(coupled(l,h,p,rho),lp_reference(l,h,p,rho),atol=EPS),'Degenerate weights');checks+=1
    print(json.dumps(dict(status='self_test_passed',lp_cross_checks=checks,max_abs_lp_error=max_err,model_calls=0),indent=2))

def choose(v):return int(np.flatnonzero(v<=v.min()+1e-10)[0])

def inspect_state(e,L,H,rho,h11):
    records=[]; t=time.perf_counter(); p=e['p']
    old=h11.bounds(L,H,p,rho,e['ends']); truth=h11.bounds(e['M'],e['M'],p,rho,e['ends'])
    for k,w,(lo,up),(_,r) in zip(e['ends'],e['w'],old,truth):
        c=coupled(L[:k],H[:k],p,rho); a=choose(up); b=choose(c); g=float(up.min()-lo.min());x=r-r.min()
        req(c[a]<=g+EPS and c[b]<=c[a]+EPS and np.all(x<=c+EPS),'Certificate containment/dominance')
        records.append(dict(feasible=int(k),weight=float(w),old_action=e['A'][a],coupled_action=e['A'][b],old_gap=max(0.,g),coupled_incumbent=float(c[a]),coupled_optimum=float(c[b]),old_excess=float(x[a]),coupled_excess=float(x[b]),decision_changed=int(a!=b),strict_certificate_gain=int(g-c[a]>EPS),strict_policy_gain=int(c[a]-c[b]>EPS)))
    keys=('old_gap','coupled_incumbent','coupled_optimum','old_excess','coupled_excess','decision_changed','strict_certificate_gain','strict_policy_gain')
    agg={k:float(sum(r['weight']*r[k] for r in records)) for k in keys};agg['solver_seconds']=time.perf_counter()-t
    return agg,records

def aggregate(rr,keys,metrics):
    groups=defaultdict(list)
    for r in rr: groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{m:float(np.mean([r[m] for r in v])) for m in metrics}) for k,v in sorted(groups.items())]

def run(root,output,helper_path):
    req(not output.exists(),'Output exists; preserve previous results');h11=helper(helper_path);eps=h11.load_episodes(root);base=root/'results/memgallery/h11a_certificate_acquisition_replay_v1';h11.verify(base,H11A_MANIFEST)
    summary=read(base/'summary.json');req(summary['status']=='replay_complete' and summary['script_sha256']==H11A_HELPER and summary['model_calls']==0 and summary['input_pins']==h11.PIN,'H11a linkage mismatch')
    traces=defaultdict(list)
    for r in rows(base/'acquisition_trace.csv'):traces[(r['episode'],float(r['rho']),r['method'],int(r['seed']))].append(r)
    checkpoints={(r['episode'],float(r['rho']),r['method'],int(r['seed']),float(r['checkpoint'])):r for r in rows(base/'checkpoints.csv')}
    epmap={e['ep']:e for e in eps};expected={(e['ep'],rho,m,s) for e in eps for rho in RHOS for m in h11.METHODS for s in range(20 if m=='random' else 1)};req(set(traces)==expected,'Trace coverage mismatch')
    states=[];budget_rows=[];cache={};max_error=0.;last={}
    for ep,rho,method,seed in sorted(expected):
        e=epmap[ep];L=np.where(e['cal'],e['L'],0.);H=np.where(e['cal'],e['H'],1.);seen=e['cal'].copy();N=int((~seen).sum());tt=sorted(traces[ep,rho,method,seed],key=lambda r:int(r['step']));req(len(tt)==N,'Trace length mismatch');step=0;prev=None
        for frac in FRACS:
            upto=math.ceil(frac*N)
            while step<upto:
                r=tt[step];i=e['A'].index(r['allocation']);j=e['Q'].index(r['probe']);req(int(r['step'])==step+1 and not seen[i,j] and float(r['observed_lower'])==e['L'][i,j] and float(r['observed_upper'])==e['H'][i,j],'Trace mismatch');seen[i,j]=True;L[i,j]=e['L'][i,j];H[i,j]=e['H'][i,j];step+=1
            key=(ep,rho,seen.tobytes());cached=key in cache
            if not cached:cache[key]=inspect_state(e,L,H,rho,h11)
            agg,br=cache[key];original=checkpoints[ep,rho,method,seed,frac];err=max(abs(agg['old_gap']-float(original['gap'])),abs(agg['old_excess']-float(original['excess_mid'])));max_error=max(max_error,err);req(err<EPS,'H11a checkpoint reproduction mismatch')
            req(prev is None or agg['coupled_optimum']<=prev+EPS,'Optimal coupled certificate nonmonotone');prev=agg['coupled_optimum']
            meta=dict(episode=ep,rho=rho,method=method,seed=seed,checkpoint=frac,additional_calls=step,total_calls=int(e['cal'].sum())+step)
            states.append(dict(meta,**{**agg,'solver_seconds':0. if cached else agg['solver_seconds']},cached=int(cached)))
            budget_rows.extend(dict(meta,**r) for r in br)
        req(np.all(seen),'Incomplete replay');last[(ep,rho,method,seed)]=True
        if method=='singleton_priority':print(f'{ep} rho={rho} matched checkpoints complete',flush=True)
    metrics=('old_gap','coupled_incumbent','coupled_optimum','old_excess','coupled_excess','decision_changed','strict_certificate_gain','strict_policy_gain')
    ep=aggregate(states,('episode','rho','method','checkpoint'),metrics); macro=[];multi={x['ep'] for x in eps if x['targets']>1}
    for subset in ('all','multi_target'):
        rr=[r for r in ep if subset=='all' or r['episode'] in multi];macro.extend(dict(r,subset=subset,episodes=5 if subset=='all' else len(multi)) for r in aggregate(rr,('rho','method','checkpoint'),metrics))
    primary=[r for r in macro if r['rho']==.5 and r['subset']=='all'];res=dict(protocol='bamo-h11b-coupled-certificate-audit-v1',status='matched_checkpoint_audit_complete',source_manifest_sha256=H11A_MANIFEST,script_sha256=sha(Path(__file__)),episodes=5,trace_runs=len(expected),checkpoint_states=len(states),unique_states=len(cache),budget_rows=len(budget_rows),max_h11a_reproduction_error=max_error,rho_primary=.5,primary=primary,model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,limitations=['Matched H11a acquisition traces, not a new acquisition algorithm. Checkpoints, not full trajectory AUC.','Finite box over existing synthetic tasks, not future-task coverage or calibrated population guarantee.','Piecewise-linear exactness in real arithmetic; floating point tolerance, no formally verified numerical certificate.','Five episodes; target coverage incomplete, H9 development reused.','Only small enumerated action sets; no scalable search guarantee.','Midpoint excess descriptive; one original partial interval remains.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir()
        for name,rr in [('checkpoint_states',states),('budget_decisions',budget_rows),('episode_checkpoints',ep),('macro_checkpoints',macro)]:save(d/(name+'.csv'),rr)
        dump(d/'summary.json',res);report=['# H11b — Coupled certificate audit','','Same H11a observations; no new model calls. Primary rho=.5.','','| Method | Checkpoint | Old gap | Coupled incumbent | Coupled optimum | Old midpoint excess | Coupled midpoint excess |','|---|---:|---:|---:|---:|---:|---:|']
        for r in primary:report.append(f"| {r['method']} | {r['checkpoint']:.2f} | {r['old_gap']:.6f} | {r['coupled_incumbent']:.6f} | {r['coupled_optimum']:.6f} | {r['old_excess']:.6f} | {r['coupled_excess']:.6f} |")
        report+=['','## Limits']+['- '+v for v in res['limitations']];(d/'REPORT.md').write_text('\n'.join(report)+'\n');dump(d/'manifest.json',{p.name:sha(p) for p in sorted(d.iterdir())});d.rename(output)
    print(json.dumps({k:v for k,v in res.items() if k!='primary'},indent=2));print((output/'REPORT.md').read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,default=Path('results/memgallery/h11b_coupled_certificate_audit_v1'));ap.add_argument('--helper',type=Path,default=Path(__file__).with_name('replay_h11_certificate_acquisition.py'));a=ap.parse_args()
    if a.action=='self-test':self_test()
    else:run(a.root.resolve(),(a.root/a.output).resolve(),a.helper.resolve())
if __name__=='__main__':main()
