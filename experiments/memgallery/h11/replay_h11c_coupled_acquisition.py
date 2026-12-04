#!/usr/bin/env python3
"""H11c: same-pool matched-call acquisition replay with exact coupled certificates."""
import argparse,csv,hashlib,importlib.util,json,math,tempfile,time
from collections import defaultdict
from pathlib import Path
import numpy as np
EPS=1e-8
PINS={'a':'49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27','b':'6297257d9398c7df94beb8171a8d53cb4b397d88dfbb34b168edddd347b47ff7','am':'cca7d8691eba74f5a4ef53a64bfa6c3165136d75fcfa725c1f1438be7e9d6c2b','bm':'3198f6d86bb145547dbe79d599adbe99f10bce8123226e990cee919b1563e2aa'}
NEW=('coupled_expected_shared','coupled_expected_final')
MET=('old_gap','old_excess','coupled_incumbent','coupled_optimum','coupled_excess','max_certificate','terminal_certificate')
RHOS=(.5,0.,.25,1.)
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def load(p,pin):
    req(sha(p)==pin,'Helper hash mismatch '+str(p));s=importlib.util.spec_from_file_location(p.stem,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,r):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def choose(v):return int(np.flatnonzero(v<=v.min()+1e-10)[0])

def batch_coupled(L,H,p,rho):
    """Batched H11b solver: [batch, action, task]."""
    z,n,q=L.shape
    if n==1:return np.zeros((z,1))
    alpha=1-rho;idx=np.arange(n)
    D=H[:,None,:,:]-H[:,:,None,:];A=L[:,None,:,:]-H[:,:,None,:]
    base=alpha*(A@p)+rho*A.max(axis=-1);base[:,idx,idx]=0
    ib=base.argmax(axis=2);kb=base.max(axis=2)
    second=np.where(idx[None,None,:]==ib[:,:,None],-np.inf,base).max(axis=2)
    K=np.maximum(0,np.where(idx[None,None,:]==ib[:,:,None],second[:,:,None],kb[:,:,None]))
    T=np.sort(D,axis=-1);f=alpha*(np.minimum(D[:,:,:,None,:],T[:,:,:,:,None])@p)+rho*T
    if q==1:root=T[...,0]
    else:
        j=np.sum(f<K[...,None],axis=-1);hi=np.clip(j,1,q-1);lo=hi-1
        pick=lambda x,k:np.take_along_axis(x,k[...,None],axis=-1)[...,0]
        tl,th,fl,fh=pick(T,lo),pick(T,hi),pick(f,lo),pick(f,hi)
        ratio=np.divide(K-fl,fh-fl,out=np.zeros_like(K),where=fh>fl)
        root=np.where(j==0,T[...,0],np.where(j==q,T[...,-1],tl+np.clip(ratio,0,1)*(th-tl)))
    t=np.maximum(np.maximum(A.max(axis=-1)[...,None],D),root[...,None]);mean=alpha*(np.minimum(D[:,:,:,None,:],t[...,None])@p)
    correction=mean+rho*D-np.maximum(K[...,None],mean+rho*t);correction[:,idx,idx,:]=-np.maximum(0,kb)[...,None]
    best_idx=correction.argmax(axis=2);best=correction.max(axis=2);alt=np.where(idx[None,None,:,None]==best_idx[:,:,None,:],-np.inf,correction).max(axis=2)
    diff=H[:,None,:,:]-L[:,:,None,:];scores=alpha*(diff@p)[...,None]+rho*diff+np.where(idx[None,:,None,None]==best_idx[:,None,:,:],alt[:,None,:,:],best[:,None,:,:]);scores[:,idx,idx,:]=0
    return np.maximum(0,scores.max(axis=(2,3)))

def expected(L,H,p,rho,ends,w,unknown,prior,final=False):
    ij=np.argwhere(unknown);n=len(ij);req(n>0,'No candidates')
    vals=np.column_stack([np.tile([0.,.5,1.],(n,1)),prior[tuple(ij.T)]]);obj=np.zeros(n*4)
    weights=np.zeros(len(w)) if final else w.copy()
    if final:weights[-1]=1.
    for start in range(0,n*4,32):
        ids=np.arange(start,min(start+32,n*4));cell=ij[ids//4];v=vals.ravel()[ids]
        ll=np.repeat(L[None],len(ids),axis=0);hh=np.repeat(H[None],len(ids),axis=0);b=np.arange(len(ids));ll[b,cell[:,0],cell[:,1]]=hh[b,cell[:,0],cell[:,1]]=v
        for k,wb in zip(ends,weights):
            if wb:obj[ids]+=wb*batch_coupled(ll[:,:k],hh[:,:k],p,rho).min(axis=1)
    ev=obj.reshape(n,4)@np.array([1/6,1/6,1/6,.5]);a=choose(ev);return tuple(ij[a]),float(ev[a])

def self_test(b):
    rng=np.random.default_rng(20261204);checks=0;err=0.
    for rho in RHOS:
        for n,q in [(1,1),(2,1),(3,2),(4,3),(9,4),(27,2)]:
            p=rng.random(q);p/=p.sum();l=rng.random((5,n,q));h=l+(1-l)*rng.random(l.shape)
            if n==4:p=np.array([0.,1.,0.])
            got=batch_coupled(l,h,p,rho);ref=np.stack([b.coupled(a,c,p,rho) for a,c in zip(l,h)]);err=max(err,float(np.max(abs(got-ref))));checks+=len(l);req(np.allclose(got,ref,atol=EPS,rtol=0),'Batch mismatch')
        l=np.zeros((4,2));h=np.ones_like(l);l[0]=h[0]=[0.,.5];unk=l!=h;prior=np.full_like(l,.5);p=np.array([.5,.5]);ends=np.arange(1,5);w=np.array([.2,.3,.5,0.])
        for final in (False,True):
            idx,val=expected(l,h,p,rho,ends,w,unk,prior,final);ref=[]
            for i,j in np.argwhere(unk):
                ev=0.
                for y,pr in zip([0.,.5,1.,prior[i,j]],[1/6,1/6,1/6,.5]):
                    ll=l.copy();hh=h.copy();ll[i,j]=hh[i,j]=y;cs=[b.coupled(ll[:k],hh[:k],p,rho).min() for k in ends];ev+=pr*(cs[-1] if final else np.dot(cs,w))
                ref.append(ev)
            req(abs(val-min(ref))<EPS and idx==tuple(np.argwhere(unk)[choose(np.array(ref))]),'Lookahead mismatch')
    print(json.dumps(dict(status='self_test_passed',batch_scalar_checks=checks,max_error=err,lookahead_checks=8,model_calls=0)))

def state(L,H,e,rho,a,b,truth):
    out=[];p=e['p']
    for k,(lo,up),mid in zip(e['ends'],a.bounds(L,H,p,rho,e['ends']),truth):
        c=b.coupled(L[:k],H[:k],p,rho);old=choose(up);new=choose(c);gap=float(up.min()-lo.min());ex=mid-mid.min()
        req(c[new]<=c[old]+EPS and c[old]<=gap+EPS and np.all(ex<=c+EPS),'Containment/dominance failure');out.append([gap,ex[old],c[old],c[new],ex[new]])
    v=np.array(out);result=dict(zip(MET[:5],map(float,e['w']@v)));result['max_certificate']=float(v[:,3].max());result['terminal_certificate']=float(v[-1,3]);return result

def agg(rr,keys,metrics):
    groups=defaultdict(list)
    for r in rr:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{m:float(np.mean([r[m] for r in v])) for m in metrics}) for k,v in sorted(groups.items())]

def run(root,out,a,b,rhos):
    req(not out.exists(),'Output exists');base=root/'results/memgallery';ad=base/'h11a_certificate_acquisition_replay_v1';bd=base/'h11b_coupled_certificate_audit_v1';a.verify(ad,PINS['am']);a.verify(bd,PINS['bm']);bs=read(bd/'summary.json');req(bs['status']=='matched_checkpoint_audit_complete' and bs['source_manifest_sha256']==PINS['am'] and bs['script_sha256']==PINS['b'],'B linkage mismatch')
    eps=a.load_episodes(root);traces=defaultdict(list)
    for r in rows(ad/'acquisition_trace.csv'):traces[(r['episode'],float(r['rho']),r['method'],int(r['seed']))].append(r)
    aa={(r['episode'],float(r['rho']),r['method'],int(r['seed']),int(r['step'])):r for r in rows(ad/'trajectories.csv')};bb={(r['episode'],float(r['rho']),r['method'],int(r['seed']),float(r['checkpoint'])):r for r in rows(bd/'checkpoint_states.csv')}
    allrows=[];newtr=[];aucs=[];stops=[];checks=[];max_error=0.;state_count=0
    for rho in rhos:
        for e in eps:
            p=e['p'];ends=e['ends'];w=e['w'];N=int((~e['cal']).sum());nc=int(e['cal'].sum());cache={};truth=[u for _,u in a.bounds(e['M'],e['M'],p,rho,ends)]
            for method in (*a.METHODS,*NEW):
                for seed in range(20 if method=='random' else 1):
                    key=(e['ep'],rho,method,seed);new=method in NEW;tt=[] if new else sorted(traces[key],key=lambda r:int(r['step']));req(new or len(tt)==N,'Baseline trace incomplete')
                    seen=e['cal'].copy();L=np.where(seen,e['L'],0.);H=np.where(seen,e['H'],1.);prior=e['prior'];rr=[];sec=0.
                    for step in range(N+1):
                        ck=seen.tobytes()
                        if ck not in cache:cache[ck]=state(L,H,e,rho,a,b,truth)
                        v=cache[ck];req(not rr or v['coupled_optimum']<=rr[-1]['coupled_optimum']+EPS,'Nonmonotone min C')
                        meta=dict(episode=e['ep'],rho=rho,method=method,seed=seed,step=step,additional_fraction=step/N,total_calls=nc+step)
                        rr.append(dict(meta,**v,selection_seconds=sec if new else float(aa[(*key,step)]['selection_seconds'])))
                        if not new:
                            old=aa[(*key,step)];err=max(abs(v['old_gap']-float(old['gap'])),abs(v['old_excess']-float(old['excess_mid'])));max_error=max(max_error,err);req(err<EPS,'H11a reproduction mismatch')
                        if step==N:break
                        if new:
                            t=time.perf_counter();cell,ev=expected(L,H,p,rho,ends,w,~seen,prior,method==NEW[1]);sec+=time.perf_counter()-t
                        else:
                            r=tt[step];cell=e['A'].index(r['allocation']),e['Q'].index(r['probe']);req(int(r['step'])==step+1 and float(r['observed_lower'])==e['L'][cell] and float(r['observed_upper'])==e['H'][cell],'Trace mismatch');ev=None
                        req(not seen[cell],'Repeat');seen[cell]=True;L[cell]=e['L'][cell];H[cell]=e['H'][cell]
                        if new:newtr.append(dict(meta,acquisition_step=step+1,allocation=e['A'][cell[0]],probe=e['Q'][cell[1]],predicted_next_objective=ev,observed_lower=float(L[cell]),observed_upper=float(H[cell])))
                    for f in (0.,.25,.5,.75,1.):
                        r=rr[math.ceil(f*N)];checks.append(dict(r,checkpoint=f))
                        if not new:
                            old=bb[(*key,f)];err=max(abs(r[k]-float(old[k])) for k in ('coupled_incumbent','coupled_optimum','coupled_excess'));max_error=max(max_error,err);req(err<EPS,'H11b reproduction mismatch')
                    info=dict(episode=e['ep'],rho=rho,method=method,seed=seed);allrows.extend(rr);aucs.append(dict(info,**{k:float((sum(r[k] for r in rr)-.5*(rr[0][k]+rr[-1][k]))/N) for k in MET},selection_seconds=rr[-1]['selection_seconds']))
                    for metric in ('coupled_optimum','max_certificate'):
                        for threshold in (.1,.05,.01,0.):
                            hit=next((r for r in rr if r[metric]<=threshold+1e-10),None);r=hit or rr[-1];stops.append(dict(info,metric=metric,threshold=threshold,reached=int(hit is not None),additional_calls=r['step'],total_calls=r['total_calls'],additional_fraction=r['additional_fraction'],saved_fraction_all_calls=(nc+N-r['total_calls'])/(nc+N) if hit else 0.,certificate_at_stop=r[metric],excess_at_stop=r['coupled_excess']))
            state_count+=len(cache);print(f'{e["ep"]} rho={rho} complete',flush=True)
    sm=('reached','additional_calls','total_calls','additional_fraction','saved_fraction_all_calls','certificate_at_stop','excess_at_stop');epauc=agg(aucs,('episode','rho','method'),(*MET,'selection_seconds'));epstop=agg(stops,('episode','rho','method','metric','threshold'),sm);epcheck=agg(checks,('episode','rho','method','checkpoint'),MET)
    macro=[];ms=[];mc=[];multi={e['ep'] for e in eps if e['targets']>1}
    for subset in ('all','multi_target'):
        for src,dst,keys,metrics in [(epauc,macro,('rho','method'),(*MET,'selection_seconds')),(epstop,ms,('rho','method','metric','threshold'),sm),(epcheck,mc,('rho','method','checkpoint'),MET)]:
            dst.extend(dict(r,subset=subset) for r in agg([r for r in src if subset=='all' or r['episode'] in multi],keys,metrics))
    primary=[r for r in macro if r['rho']==.5 and r['subset']=='all'];st=[r for r in ms if r['rho']==.5 and r['subset']=='all' and r['threshold'] in (0.,.05)]
    summary=dict(protocol='bamo-h11c-coupled-acquisition-replay-v1',status='replay_complete',pins=PINS,script_sha256=sha(Path(__file__)),episodes=5,rhos=rhos,runs=len(aucs),trajectory_rows=len(allrows),unique_observed_states=state_count,max_baseline_reproduction_error=max_error,primary=primary,primary_stopping=st,model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,limitations=['Retrospective H9 development replay; no independent tasks.','Same min-C policy applied to all acquisition methods; old policy reported separately.','One-step expectation under uncalibrated discrete singleton prior; no multi-step optimality guarantee.','Byte-weighted AUC excludes terminal endpoint; maximum certificate includes it.','Stopping zero uses 1e-10 numerical tolerance; unreached thresholds censored at full calls.','Baseline selection times from H11a archive and new times from this run are not matched hardware benchmarks.','Five episodes; incomplete target coverage; no scalability claim.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir()
        for name,rr in [('trajectories',allrows),('new_acquisition_trace',newtr),('run_auc',aucs),('episode_auc',epauc),('macro_auc',macro),('run_stopping',stops),('episode_stopping',epstop),('macro_stopping',ms),('macro_checkpoints',mc)]:save(d/(name+'.csv'),rr)
        dump(d/'summary.json',summary);report=['# H11c — Coupled acquisition replay','','Primary rho=.5, equal episode macro. All methods evaluated with min-C policy.','','| Method | min-C AUC | midpoint excess AUC | max-C AUC |','|---|---:|---:|---:|']+[f"| {r['method']} | {r['coupled_optimum']:.6f} | {r['coupled_excess']:.6f} | {r['max_certificate']:.6f} |" for r in primary]+['','## Limits']+['- '+v for v in summary['limitations']];(d/'REPORT.md').write_text('\n'.join(report)+'\n');dump(d/'manifest.json',{p.name:sha(p) for p in sorted(d.iterdir())});d.rename(out)
    print((out/'REPORT.md').read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,default=Path('results/memgallery/h11c_coupled_acquisition_replay_v1'));ap.add_argument('--helper-dir',type=Path,default=Path(__file__).parent);ap.add_argument('--primary-only',action='store_true');args=ap.parse_args();a=load(args.helper_dir/'replay_h11_certificate_acquisition.py',PINS['a']);b=load(args.helper_dir/'audit_h11b_coupled_certificate.py',PINS['b']);
    if args.action=='self-test':self_test(b)
    else:run(args.root.resolve(),(args.root/args.output).resolve(),a,b,(.5,) if args.primary_only else RHOS)
if __name__=='__main__':main()
