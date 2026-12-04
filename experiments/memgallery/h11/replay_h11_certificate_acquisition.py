#!/usr/bin/env python3
"""H11a: matched-call finite-pool replay; no new model calls. Requires numpy."""
import argparse, csv, hashlib, itertools, json, math, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
EPS=1e-10
RHOS=(.5,0.,.25,1.)
FRACS=(0.,.25,.5,.75,1.)
METHODS=('random','singleton_priority','active_witness','expected_gap_final_budget','expected_gap_shared')
PIN={'audit':'790788086e6d8254bcd7d2390824572e125a8679adadce8fa18a2fcb9ef53668','b1':'a233297224c56bdc20509318a11e2235e8d948f2280cc133395bb8da4a83944e','b1_summary':'d36479de2f457b28061f8442cdcabe667f54dbf8c361688e5d7a38452de129a0'}
KEYS=('gap','excess_mid','excess_lower','excess_upper','robust_regret_mid','oracle_regret_mid','terminal_gap')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def save_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def verify(d,h):
    require(sha(d/'manifest.json')==h,'Manifest pin mismatch: '+str(d))
    for k,v in read(d/'manifest.json').items():
        p=(d/k).resolve(); require(p.is_relative_to(d.resolve()) and sha(p)==v,'Hash mismatch: '+str(p))
def load_episodes(root):
    base=root/'results/memgallery'; audit=base/'h9_full_allocation_matrix_audit_v1'; b1=base/'h10b_target_unobserved_audit_v1'
    verify(audit,PIN['audit']); verify(b1,PIN['b1']); require(sha(b1/'summary.json')==PIN['b1_summary'],'B1 summary mismatch')
    au=read(audit/'audit_summary.json'); b=read(b1/'summary.json')
    require(au['status']=='audit_passed' and b['status']=='audit_complete' and not au['context_certified'] and not b['context_certified'] and b['input_hashes']['h9d_manifest']==PIN['audit'],'Invalid audit linkage')
    require(all(au['checks'][k]==0 for k in ('target_qa_fields_used','validation_test_dialogue_files_opened','model_calls_during_audit')),'Scope mismatch')
    rows=defaultdict(list)
    with (audit/'all_cells.csv').open(newline='') as f:
        for r in csv.DictReader(f): rows[r['episode_alias']].append(r)
    out=[]
    for ep,rr in sorted(rows.items()):
        m=int(rr[0]['n_images']); A=sorted(''.join(x) for x in itertools.product('DLM',repeat=m)); Q=sorted({x['probe_id'] for x in rr}); costs={}; targets={}; cells={}
        for r in rr:
            a,z=r['allocation'],r['probe_id']; c=int(r['memory_bytes']); t=r['image_id']; k=(a,z)
            require(a in A and k not in cells and int(r['n_images'])==m and costs.get(a,c)==c and targets.get(z,t)==t,'Invalid cell metadata'); costs[a]=c; targets[z]=t; cells[k]=r
        require(len(cells)==len(A)*len(Q),'Incomplete grid'); A.sort(key=lambda a:(costs[a],a)); cost=np.array([costs[a] for a in A]); budgets=np.unique(cost); ends=np.searchsorted(cost,budgets,side='right'); w=np.r_[np.diff(budgets)/(budgets[-1]-budgets[0]),0.]
        require(A[0]=='D'*m and A[-1]=='M'*m,'Endpoints')
        L,M,H=[np.array([[float(cells[a,z]['reward_'+lab]) for z in Q] for a in A]) for lab in ('lower','midpoint','upper')]; require(np.all((0<=L)&(L<=M)&(M<=H)&(H<=1)) and np.allclose(M,(L+H)/2),'Reward bounds')
        groups=Counter(targets.values()); p=np.array([1/(len(groups)*groups[targets[z]]) for z in Q]); cal=np.zeros_like(L,dtype=bool); prior=np.empty_like(L)
        for j,z in enumerate(Q):
            i=int(targets[z][1:])-1; require(0<=i<m,'Target index')
            for s in 'DLM': cal[A.index('D'*i+s+'D'*(m-i-1)),j]=True
            for k,a in enumerate(A): prior[k,j]=M[A.index('D'*i+a[i]+'D'*(m-i-1)),j]
        for i,a in enumerate(A):
            for j,z in enumerate(Q): require(cal[i,j]==(cells[a,z]['stage']=='H9d.1_calibration'),'Calibration mismatch')
        out.append(dict(ep=ep,A=A,Q=Q,L=L,M=M,H=H,p=p,w=w,ends=ends,cal=cal,prior=prior,targets=len(groups)))
    require(len(out)==5 and sum(x['L'].size for x in out)==153 and sum(x['cal'].sum() for x in out)==39 and sum(len(x['Q']) for x in out)==13,'Cohort mismatch'); return out
def contrast(L,H,p,rho):
    d=H[...,None,:,:]-L[...,:,None,:]; k=np.arange(d.shape[-2]); d[...,k,k,:]=0.
    return (1-rho)*np.sum(d*p,axis=-1)+rho*np.max(d,axis=-1)
def bounds(L,H,p,rho,ends):
    lo=contrast(H,L,p,rho); hi=contrast(L,H,p,rho)
    return [(lo[...,:k,:k].max(axis=-1),hi[...,:k,:k].max(axis=-1)) for k in ends]
def gaps(L,H,p,rho,ends): return np.stack([u.min(axis=-1)-l.min(axis=-1) for l,u in bounds(L,H,p,rho,ends)],axis=-1)
def witness(L,H,p,rho,ends,w,unknown):
    score=np.zeros_like(L)
    for k,wb in zip(ends,w):
        if wb==0: continue
        for C,D in ((contrast(L,H,p,rho),H[None,:,:]-L[:,None,:]),(contrast(H,L,p,rho),L[None,:,:]-H[:,None,:])):
            c=C[:k,:k]; r=c.max(axis=1); aa=np.flatnonzero(np.isclose(r,r.min(),atol=EPS,rtol=0))
            for a in aa:
                bb=np.flatnonzero(np.isclose(c[a],r[a],atol=EPS,rtol=0))
                for b in bb:
                    if a==b: continue
                    d=D[a,b]; worst=np.isclose(d,d.max(),atol=EPS,rtol=0); mass=((1-rho)*p+rho*worst/worst.sum())*wb/(len(aa)*len(bb)); score[a]+=mass; score[b]+=mass
    return tuple(np.unravel_index(np.argmax(np.where(unknown,score*(H-L),-np.inf)),score.shape))
def expected(L,H,p,rho,ends,w,unknown,prior,final=False):
    ij=np.argwhere(unknown); n=len(ij); values=np.column_stack([np.tile([0.,.5,1.],(n,1)),prior[tuple(ij.T)]])
    ll=np.repeat(L[None,:,:],n*4,axis=0); hh=np.repeat(H[None,:,:],n*4,axis=0); idx=np.repeat(ij,4,axis=0); batch=np.arange(n*4)
    ll[batch,idx[:,0],idx[:,1]]=values.ravel(); hh[batch,idx[:,0],idx[:,1]]=values.ravel()
    gg=gaps(ll,hh,p,rho,ends); obj=gg[:,-1] if final else gg@w; ev=obj.reshape(n,4)@np.array([1/6,1/6,1/6,.5]); best=np.flatnonzero(ev<=ev.min()+EPS)[0]
    return tuple(ij[best]),float(ev[best])
def metrics(L,H,e,rho,oracle):
    vals=[]
    for (l,u),(fl,fu),(_,mu) in zip(bounds(L,H,e['p'],rho,e['ends']),*oracle):
        a=int(np.flatnonzero(u<=u.min()+EPS)[0]); gap=float(u.min()-l.min()); ex=float(mu[a]-mu.min()); low=max(0.,float(fl[a]-fu.min())); high=max(0.,float(fu[a]-fl.min()))
        require(-EPS<=gap and low<=ex+EPS and ex<=high+EPS and high<=gap+2*EPS,'Certificate violation'); vals.append([max(0.,gap),ex,low,high,float(mu[a]),float(mu.min())])
    v=np.array(vals); out={k:float(x) for k,x in zip(KEYS[:-1],e['w']@v)}; out['terminal_gap']=float(v[-1,0]); return out
def replay(e,rho,method,seed):
    L=np.where(e['cal'],e['L'],0.); H=np.where(e['cal'],e['H'],1.); seen=e['cal'].copy(); total=int((~seen).sum()); ncal=int(seen.sum()); p=e['p']; ends=e['ends']; w=e['w']; prior=e['prior']; rng=np.random.default_rng(seed)
    oracle=(bounds(e['L'],e['H'],p,rho,ends),bounds(e['M'],e['M'],p,rho,ends)); rows=[]; trace=[]; prev=2.; secs=0.
    for step in range(total+1):
        v=metrics(L,H,e,rho,oracle); require(v['gap']<=prev+EPS,'Nonmonotone certificate'); prev=v['gap']; rows.append(dict(episode=e['ep'],rho=rho,method=method,seed=seed,step=step,additional_cells=total,total_calls=ncal+step,additional_fraction=step/total,selection_seconds=secs,**v))
        if step==total: break
        unk=~seen; t=time.perf_counter(); pred=None
        if method=='random': ij=np.argwhere(unk); cell=tuple(ij[rng.integers(len(ij))])
        elif method=='singleton_priority': cell=tuple(np.unravel_index(np.argmax(np.where(unk,prior,-np.inf)),prior.shape))
        elif method=='active_witness': cell=witness(L,H,p,rho,ends,w,unk)
        else: cell,pred=expected(L,H,p,rho,ends,w,unk,prior,method=='expected_gap_final_budget')
        secs+=time.perf_counter()-t; require(unk[cell],'Repeated acquisition'); i,j=cell
        trace.append(dict(episode=e['ep'],rho=rho,method=method,seed=seed,step=step+1,allocation=e['A'][i],probe=e['Q'][j],predicted_next_objective=pred,observed_lower=float(e['L'][cell]),observed_upper=float(e['H'][cell])))
        seen[cell]=True; L[cell]=e['L'][cell]; H[cell]=e['H'][cell]
    return rows,trace
def self_test():
    p=np.array([.5,.5]); en=np.array([1,2]); l=np.zeros((2,2)); h=np.ones_like(l); require(np.allclose(gaps(l,h,p,.5,en),[0,1]),'Self/unknown'); r=np.array([[1.,0.],[0.,1.]]); require(np.allclose(gaps(r,r,p,.5,en),0),'Exact')
    rng=np.random.default_rng(42); en=np.array([1,2,3])
    for rho in RHOS:
        for _ in range(25):
            l=rng.random((3,2)); h=l+(1-l)*rng.random((3,2)); r=l+(h-l)*rng.random((3,2)); before=gaps(l,h,p,rho,en)
            for (lo,hi),(v,_) in zip(bounds(l,h,p,rho,en),bounds(r,r,p,rho,en)): require(np.all(lo<=v+EPS) and np.all(v<=hi+EPS),'Containment')
            l[1,0]=h[1,0]=r[1,0]; require(np.all(gaps(l,h,p,rho,en)<=before+EPS),'Monotonicity')
    l=np.zeros((3,2)); h=np.ones_like(l); l[0]=h[0]=[0.,.5]; mask=l!=h; pr=rng.choice([0.,.25,.5,1.],size=l.shape); w=np.array([.3,.7,0.]); c,v=expected(l,h,p,.5,en,w,mask,pr); vals=[]
    for idx in map(tuple,np.argwhere(mask)):
        z=0.
        for value,prob in zip([0.,.5,1.,pr[idx]],[1/6,1/6,1/6,.5]):
            ll=l.copy(); hh=h.copy(); ll[idx]=hh[idx]=value; z+=prob*(gaps(ll,hh,p,.5,en)@w)
        vals.append((z,idx))
    require(abs(v-min(x[0] for x in vals))<EPS and abs(next(z for z,i in vals if i==c)-v)<EPS,'Batch equivalence'); print('H11a self-test passed: self contrasts, exact bounds, randomized containment and monotonicity, scalar/batch lookahead equivalence. No inference.')
def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{f:float(np.mean([r[f] for r in v])) for f in (*KEYS,'selection_seconds')}) for k,v in sorted(groups.items())]
def run(root,output):
    require(not output.exists(),'Output exists; preserve prior result'); eps=load_episodes(root); trajectories=[]; traces=[]; checkpoints=[]; run_auc=[]
    for rho in RHOS:
        for e in eps:
            for method in METHODS:
                for seed in range(20 if method=='random' else 1):
                    rr,tt=replay(e,rho,method,seed); trajectories.extend(rr); traces.extend(tt); N=len(rr)-1
                    for f in FRACS: checkpoints.append(dict(rr[math.ceil(f*N)],checkpoint=f))
                    run_auc.append(dict(episode=e['ep'],rho=rho,method=method,seed=seed,**{k:float((sum(r[k] for r in rr)-.5*(rr[0][k]+rr[-1][k]))/N) for k in KEYS},selection_seconds=rr[-1]['selection_seconds']))
            print(f"rho={rho} {e['ep']} replay complete",flush=True)
    ep_agg=aggregate(checkpoints,('episode','rho','method','checkpoint')); auc_ep=aggregate(run_auc,('episode','rho','method')); multi={e['ep'] for e in eps if e['targets']>1}; macro=[]; auc_macro=[]
    for subset in ('all','multi_target'):
        for src,dst,keys in ((ep_agg,macro,('rho','method','checkpoint')),(auc_ep,auc_macro,('rho','method'))):
            keep=[r for r in src if subset=='all' or r['episode'] in multi]; dst.extend(dict(r,subset=subset,episodes=5 if subset=='all' else len(multi)) for r in aggregate(keep,keys))
    primary=[r for r in auc_macro if r['rho']==.5 and r['subset']=='all']; summary=dict(protocol='bamo-h11a-certificate-acquisition-replay-v1',status='replay_complete',cohort=dict(episodes=5,probes=13,cells=153,common_calibration=39,remaining=114,multi_target_episodes=3),rho_primary=.5,rho_sensitivity=[0,.25,1],methods=METHODS,random_seeds=20,prior='half uniform on {0,.5,1}; half at observed singleton midpoint; predictive heuristic only',primary_acquisition_auc=primary,input_pins=PIN,script_sha256=sha(Path(__file__)),scope='H9 retrospective finite-pool replay; no task holdout, no new inference, not calibrated transfer or scalability evidence',model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,limitations=['One partial observed calibration cell remains an interval; terminal gap need not be zero.','All methods use the same min-upper-bound policy; comparisons isolate acquisition ordering.','Exact one-step expected reduction only under the fixed discrete prior; not optimal multi-step acquisition or worst-case guarantee.','Compute times measure acquisition selection, not inference. Equal calls are not equal tokens/latency.','Five episodes only; target coverage incomplete. H9 was used for method development. No held-out transfer claim.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir()
        for name,rows in [('trajectories',trajectories),('acquisition_trace',traces),('checkpoints',checkpoints),('episode_checkpoints',ep_agg),('macro_checkpoints',macro),('episode_acquisition_auc',auc_ep),('macro_acquisition_auc',auc_macro)]: save_csv(d/(name+'.csv'),rows)
        write(d/'summary.json',summary); report=['# H11a — Certificate acquisition replay','','Development only; no new model calls. Primary rho=0.5, equal episode weighting.','','| Method | Gap acquisition AUC | Midpoint excess AUC | Excess upper AUC | Selection seconds per episode |','|---|---:|---:|---:|---:|']
        for r in primary: report.append(f"| {r['method']} | {r['gap']:.6f} | {r['excess_mid']:.6f} | {r['excess_upper']:.6f} | {r['selection_seconds']:.4f} |")
        report+=['','## Limits']+['- '+v for v in summary['limitations']];(d/'REPORT.md').write_text('\n'.join(report)+'\n');write(d/'manifest.json',{p.name:sha(p) for p in sorted(d.iterdir())});d.rename(output)
    print(json.dumps(summary,indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','run'],nargs='?',default='run');p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h11a_certificate_acquisition_replay_v1'));a=p.parse_args()
    if a.action=='self-test':self_test()
    else:run(a.root.resolve(),(a.root/a.output).resolve())
if __name__=='__main__':main()
