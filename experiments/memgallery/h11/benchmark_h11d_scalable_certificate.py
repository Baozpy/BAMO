#!/usr/bin/env python3
"""H11d.1: exact memory-bounded coupled certificate kernel, no inference.
Independent comparison against pinned H11b and real H11c checkpoints.
Synthetic scale tests are kernel tests, not evidence of real-task performance.
"""
import argparse, csv, hashlib, importlib.util, json, math, tempfile, time
from collections import defaultdict
from pathlib import Path
import numpy as np

EPS=1e-8
RHOS=(0.,.25,.5,1.)
PINS={'a':'49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27',
      'b':'6297257d9398c7df94beb8171a8d53cb4b397d88dfbb34b168edddd347b47ff7',
      'am':'cca7d8691eba74f5a4ef53a64bfa6c3165136d75fcfa725c1f1438be7e9d6c2b',
      'cm':'ec738163aa1ea9916c9bcf2f65081b8ff0600b2614026a66c0e090bc8199bcf1',
      'cs':'725bafd91ca853ce58503ef9646843af83cb059006807122dd26493fd12bed0d',
      'c':'33308b94408e5318d4e23749ad7f9a8cc09353227b27c4663086546b2ef2d203'}
NEW=('coupled_expected_shared','coupled_expected_final')
FRACS=(0.,.25,.5,.75,1.)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def save(path,rr):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def load(path,pin):
    req(sha(path)==pin,'Helper hash mismatch: '+str(path));s=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def project(x,p,rho):return (1-rho)*(x@p)[:,None]+rho*x

def exact_box(R,p,rho):
    x=project(R,p,rho);r=(x.max(axis=0)-x).max(axis=1);return np.maximum(0,r-r.min())

def quotient(L,H):
    """Keep first three original rows of each identical interval class.
    Map every original row to its first representative. All rows in a class
    have equal C by permutation symmetry; mapping preserves original ties.
    """
    _,inv=np.unique(np.concatenate([L,H],axis=1),axis=0,return_inverse=True)
    inv=inv.reshape(-1);nclass=int(inv.max())+1
    cnt=np.zeros(nclass,dtype=int);first=np.full(nclass,-1,dtype=int);keep=[]
    for i,g in enumerate(inv):
        if cnt[g]<3:
            if cnt[g]==0:first[g]=len(keep)
            keep.append(i);cnt[g]+=1
    return np.array(keep,dtype=int),first[inv],nclass

def lower_witness_top3(X):
    """Top three distinct row indices per task; at most two exclusions."""
    n,q=X.shape;k=min(n,3)
    inds=np.argpartition(-X,k-1,axis=0)[:k]
    vals=np.take_along_axis(X,inds,axis=0)
    order=np.argsort(-vals,axis=0,kind='stable')
    inds=np.take_along_axis(inds,order,axis=0);vals=np.take_along_axis(vals,order,axis=0)
    if k<3:
        inds=np.concatenate([inds,np.full((3-k,q),-1,dtype=int)])
        vals=np.concatenate([vals,np.full((3-k,q),-np.inf)])
    return inds,vals

def lower_envelope(bi,XP,inds,vals):
    ok=(inds[None,:,:]!=bi[:,None,None])&(inds[None,:,:]>=0)
    v=np.where(ok,vals[None,:,:]-XP[bi,None,:],-np.inf)
    ix=v.reshape(len(bi),-1).argmax(axis=1);bestrow=inds.reshape(-1)[ix]
    kb=np.maximum(0,v.reshape(len(bi),-1).max(axis=1))
    v2=np.where(ok&(inds[None,:,:]!=bestrow[:,None,None]),v,-np.inf)
    second=np.maximum(0,v2.reshape(len(bi),-1).max(axis=1))
    return bestrow,kb,second

def corrections(Lc,Hc,Hb,K,p,rho):
    """[b,c,j] correction. Sorted prefix sums eliminate q-by-q tensor."""
    alpha=1-rho;D=Hc[None,:,:]-Hb[:,None,:];A=Lc[None,:,:]-Hb[:,None,:]
    order=np.argsort(D,axis=-1,kind='stable');T=np.take_along_axis(D,order,axis=-1);P=p[order]
    mass=np.cumsum(P,axis=-1);weighted=np.cumsum(P*T,axis=-1)
    capped=weighted+T*np.maximum(0,1-mass)
    f=alpha*capped+rho*T;q=D.shape[-1]
    if q==1:root=T[...,0]
    else:
        j=np.sum(f<K[...,None],axis=-1);hi=np.clip(j,1,q-1);lo=hi-1
        pick=lambda x,i:np.take_along_axis(x,i[...,None],axis=-1)[...,0]
        tl,th,fl,fh=pick(T,lo),pick(T,hi),pick(f,lo),pick(f,hi)
        ratio=np.divide(K-fl,fh-fl,out=np.zeros_like(K),where=fh>fl)
        root=np.where(j==0,T[...,0],np.where(j==q,T[...,-1],tl+np.clip(ratio,0,1)*(th-tl)))
    t0=np.maximum(root,A.max(axis=-1));t=np.maximum(t0[...,None],D)
    base=(np.minimum(D,t0[...,None])@p)[...,None]
    at_D=np.empty_like(D);np.put_along_axis(at_D,order,capped,axis=-1)
    mean=alpha*np.maximum(base,at_D)
    return mean+rho*D-np.maximum(K[...,None],mean+rho*t)

def blocked(L,H,p,rho,block=64):
    """Exact all-action coupled certificate without dense quadratic storage.
    O(n^2 q log(q+1)) time, O(nq + block^2 q) workspace, fixed block.
    """
    n,q=L.shape
    if n==1:return np.zeros(1)
    if np.array_equal(L,H):return exact_box(L,p,rho)
    XL,XH=project(L,p,rho),project(H,p,rho);inds,vals=lower_witness_top3(XL)
    result=np.zeros(n)
    for start in range(0,n,block):
        bi=np.arange(start,min(start+block,n));b=len(bi)
        bestrow,kb,second=lower_envelope(bi,XH,inds,vals)
        best=np.full((b,q),-np.inf);alt=best.copy();bestid=np.full((b,q),-1,dtype=int)
        for c0 in range(0,n,block):
            ci=np.arange(c0,min(c0+block,n))
            K=np.where(ci[None,:]==bestrow[:,None],second[:,None],kb[:,None])
            cor=corrections(L[ci],H[ci],H[bi],K,p,rho)
            cor=np.where((bi[:,None]==ci[None,:])[...,None],-kb[:,None,None],cor)
            pos=cor.argmax(axis=1);v=cor.max(axis=1);ids=ci[pos]
            v2=np.where(ci[None,:,None]==ids[:,None,:],-np.inf,cor).max(axis=1)
            take=v>best
            alt=np.where(take,np.maximum(best,v2),np.maximum(alt,v))
            bestid=np.where(take,ids,bestid);best=np.maximum(best,v)
        for a0 in range(0,n,block):
            ai=np.arange(a0,min(a0+block,n))
            s=XH[bi][None,:,:]-XL[ai][:,None,:]+np.where(ai[:,None,None]==bestid[None,:,:],alt[None,:,:],best[None,:,:])
            s=np.where((ai[:,None]==bi[None,:])[...,None],0,s)
            result[ai]=np.maximum(result[ai],s.max(axis=(1,2)))
    return result

def solve(L,H,p,rho,block=64,compress=True):
    L,H,p=np.asarray(L,float),np.asarray(H,float),np.asarray(p,float)
    req(L.ndim==2 and H.shape==L.shape and min(L.shape)>0 and p.shape==(L.shape[1],) and np.isfinite(L).all() and np.isfinite(H).all() and np.isfinite(p).all() and np.all((0<=L)&(L<=H)&(H<=1)) and np.all(p>=0) and abs(p.sum()-1)<1e-12 and 0<=rho<=1 and block>=1,'Invalid certificate input')
    n,q=L.shape
    if np.array_equal(L,H):return exact_box(L,p,rho),dict(original_actions=n,retained_actions=n,interval_classes=None,path='exact_box_linear')
    if compress:keep,mapping,nclass=quotient(L,H)
    else:keep=mapping=np.arange(n);nclass=None
    v=blocked(L[keep],H[keep],p,rho,block)
    return v[mapping],dict(original_actions=n,retained_actions=len(keep),interval_classes=nclass,path='blocked_quotient' if compress else 'blocked')

def self_test(b):
    rng=np.random.default_rng(20261204);checks=0;lpchecks=0;err=0.;quotient_checks=0
    for rho in RHOS:
        for n,q in [(1,1),(2,1),(2,3),(3,3),(4,2),(9,4),(27,6)]:
            for mode in ('continuous','discrete','duplicates','exact','unknown'):
                p=rng.random(q);p/=p.sum()
                if mode=='discrete':p=np.eye(q)[0]
                L=rng.random((n,q));H=L+(1-L)*rng.random((n,q))
                if mode=='discrete':L=np.round(2*L)/2;H=np.maximum(L,np.round(2*H)/2)
                if mode=='duplicates':L[2:]=L[0];H[2:]=H[0]
                if mode=='exact':H=L.copy()
                if mode=='unknown':L[:]=0;H[:]=1
                ref=b.coupled(L,H,p,rho)
                for block in (1,3,16):
                    for compress in (False,True):
                        v,_=solve(L,H,p,rho,block,compress);e=float(np.max(abs(v-ref)));err=max(err,e);req(e<EPS,'Dense mismatch');checks+=1;quotient_checks+=int(compress)
                if n<=3 and mode in ('continuous','duplicates'):
                    lp=b.lp_reference(L,H,p,rho);req(np.max(abs(ref-lp))<EPS,'LP mismatch');lpchecks+=1
    for rho in RHOS:
        p=np.array([.3,.7]);L=np.repeat([[0.,0.],[.2,.7],[.8,.1]], [6,4,5],axis=0);H=np.repeat([[1.,1.],[.9,.8],[.9,.8]],[6,4,5],axis=0)
        v,info=solve(L,H,p,rho,2);req(info['retained_actions']==9 and np.max(abs(v-b.coupled(L,H,p,rho)))<EPS,'Quotient mixture mismatch');checks+=1
        R=L+(H-L)*rng.random(L.shape);ll=L.copy();hh=H.copy();ll[4,1]=hh[4,1]=R[4,1];after,_=solve(ll,hh,p,rho,2);req(np.all(after<=v+EPS),'Interval monotonicity');req(np.all(exact_box(R,p,rho)<=v+EPS),'Containment')
    return dict(status='self_test_passed',dense_cross_checks=checks,lp_cross_checks=lpchecks,quotient_cross_checks=quotient_checks,max_abs_dense_error=err,model_calls=0)

def actual_replay(root,a,b,block):
    base=root/'results/memgallery';ad=base/'h11a_certificate_acquisition_replay_v1';cd=base/'h11c_coupled_acquisition_replay_v1';a.verify(ad,PINS['am']);a.verify(cd,PINS['cm']);req(sha(cd/'summary.json')==PINS['cs'],'H11c summary pin mismatch');s=read(cd/'summary.json');req(s['status']=='replay_complete' and s['script_sha256']==PINS['c'] and s['runs']==520 and set(s['rhos'])==set(RHOS) and s['model_calls']==0,'H11c scope mismatch')
    eps=a.load_episodes(root);traces=defaultdict(list)
    for path,new in [(ad/'acquisition_trace.csv',False),(cd/'new_acquisition_trace.csv',True)]:
        for r in rows(path):
            if int(r['seed'])!=0:continue
            traces[(r['episode'],float(r['rho']),r['method'])].append((int(r['acquisition_step'] if new else r['step']),r))
    observed={(r['episode'],float(r['rho']),r['method'],int(r['step'])):r for r in rows(cd/'trajectories.csv') if int(r['seed'])==0}
    out=[];max_error=0.;max_trajectory_error=0.;cache={}
    for e in eps:
        for rho in RHOS:
            for method in (*a.METHODS,*NEW):
                key=(e['ep'],rho,method);tt=sorted(traces[key]);seen=e['cal'].copy();L=np.where(seen,e['L'],0.);H=np.where(seen,e['H'],1.);N=int((~seen).sum());req(len(tt)==N,'Incomplete trace');step=0
                for f in FRACS:
                    upto=math.ceil(f*N)
                    while step<upto:
                        j,r=tt[step];i=e['A'].index(r['allocation']);k=e['Q'].index(r['probe']);req(j==step+1 and not seen[i,k] and float(r['observed_lower'])==e['L'][i,k] and float(r['observed_upper'])==e['H'][i,k],'Trace mismatch');seen[i,k]=True;L[i,k]=e['L'][i,k];H[i,k]=e['H'][i,k];step+=1
                    cert=[]
                    for end,w in zip(e['ends'],e['w']):
                        ck=(e['ep'],rho,int(end),seen[:end].tobytes())
                        if ck not in cache:
                            ref=b.coupled(L[:end],H[:end],e['p'],rho);got,info=solve(L[:end],H[:end],e['p'],rho,block);error=float(np.max(abs(ref-got)));req(error<EPS,'H9 dense mismatch');cache[ck]=(error,float(got.min()),info,int(np.flatnonzero(got<=got.min()+1e-10)[0]==np.flatnonzero(ref<=ref.min()+1e-10)[0]))
                        error,v,info,same=cache[ck];max_error=max(max_error,error);req(same,'Original tie-breaking mismatch');cert.append(v);out.append(dict(episode=e['ep'],rho=rho,method=method,checkpoint=f,step=step,weight=float(w),certificate=v,max_abs_error=error,decision_match=same,**info))
                    old=observed[(*key,step)];error=max(abs(np.dot(e['w'],cert)-float(old['coupled_optimum'])),abs(max(cert)-float(old['max_certificate'])));max_trajectory_error=max(max_trajectory_error,float(error));req(error<EPS,'H11c trajectory mismatch')
                req(seen.all(),'Replay incomplete')
        print(e['ep']+' matched checkpoints complete',flush=True)
    return out,dict(checkpoint_states=5*4*7*5,budget_rows=len(out),unique_budget_states=len(cache),max_abs_error=max_error,max_h11c_error=max_trajectory_error,decision_mismatches=sum(1-r['decision_match'] for r in out))

def timed(fn,reps=2):
    times=[];result=None
    for _ in range(reps):
        t=time.perf_counter();result=fn();times.append(time.perf_counter()-t)
    return result,float(min(times))

def synthetic(b,block,max_unique_m):
    out=[];rng=np.random.default_rng(20421)
    for m in range(2,9):
        n=3**m;q=2*m;p=np.full(q,1/q)
        for regime in ('unknown','sparse_rows_5pct','exact','unique_intervals'):
            if regime=='unique_intervals' and m>max_unique_m:continue
            L=np.zeros((n,q));H=np.ones((n,q))
            if regime=='sparse_rows_5pct':
                ix=rng.choice(n,size=max(1,int(.05*n)),replace=False);jj=rng.integers(q,size=len(ix));L[ix,jj]=H[ix,jj]=rng.random(len(ix))
            elif regime=='exact':L=rng.random((n,q));H=L.copy()
            elif regime=='unique_intervals':L=rng.random((n,q));H=L+(1-L)*rng.random(L.shape)
            (v,info),sec=timed(lambda:solve(L,H,p,.5,block),2)
            k=info['retained_actions'];dense_sec=None;error=None
            if m<=5:
                ref,dense_sec=timed(lambda:b.coupled(L,H,p,.5),2);error=float(np.max(abs(ref-v)));req(error<EPS,'Synthetic dense mismatch')
            elif regime=='unknown':req(np.allclose(v,1,atol=EPS),'Unknown certificate mismatch')
            elif regime=='exact':req(np.array_equal(v,exact_box(L,p,.5)),'Exact shortcut mismatch')
            out.append(dict(images=m,actions=n,tasks=q,regime=regime,retained_actions=k,interval_classes=info['interval_classes'],path=info['path'],block=block,seconds=sec,dense_seconds=dense_sec,dense_speedup=None if dense_sec is None else dense_sec/max(sec,1e-12),max_abs_dense_error=error,old_q_squared_tensor_bytes=8*n*n*q*q,new_pair_tensor_bytes=0 if regime=='exact' else 8*min(block,k)**2*q,certificate_min=float(v.min()),certificate_max=float(v.max())))
            print(f'synthetic m={m} {regime} n={n} retained={k} seconds={sec:.4f}',flush=True)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--helper-dir',type=Path,default=Path(__file__).parent);ap.add_argument('--output',type=Path,default=Path('results/memgallery/h11d_scalable_certificate_v1'));ap.add_argument('--block',type=int,default=64);ap.add_argument('--max-unique-m',type=int,choices=range(5,9),default=6);args=ap.parse_args();req(args.block>=1,'Invalid block')
    b=load(args.helper_dir/'audit_h11b_coupled_certificate.py',PINS['b'])
    if args.action=='self-test':print(json.dumps(self_test(b),indent=2));return
    root=args.root.resolve();out=(root/args.output).resolve();req(not out.exists(),'Output already exists; preserve it')
    a=load(args.helper_dir/'replay_h11_certificate_acquisition.py',PINS['a']);actual,stats=actual_replay(root,a,b,args.block);syn=synthetic(b,args.block,args.max_unique_m)
    summary=dict(protocol='bamo-h11d-scalable-certificate-v1',status='exact_kernel_benchmark_complete',script_sha256=sha(__file__),pins=PINS,block=args.block,max_unique_m=args.max_unique_m,actual=stats,synthetic_cases=len(syn),synthetic_dense_comparisons=sum(r['max_abs_dense_error'] is not None for r in syn),model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,limitations=['Exact real-arithmetic kernel; floating-point tolerance, not formal numerical verification.','Only single-budget kernel scaling; no new acquisition schedule, no cross-budget amortization, no end-to-end scalability claim.','Synthetic boxes have no real-task rewards; sparse rows are a deliberately separate regime, not assumed representative.','Full original action values retained; quotient depends only on currently observed bounds, never hidden reward or future target.','Memory values are sizes of one specified array, not measured process peak memory.','Dense timing on same machine only for m<=5; timings minimum of two, not a statistical latency benchmark.','H9 real-data comparisons are five fixed checkpoints per method/rho/episode, random seed 0 only, not independent episodes.','Worst-case runtime remains quadratic in retained actions; 3^m candidate enumeration remains.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir();save(d/'matched_budget_states.csv',actual);save(d/'synthetic_scaling.csv',syn);dump(d/'summary.json',summary)
        report=['# H11d.1 — Exact memory-bounded coupled certificate kernel','','| Images | Regime | Actions | Retained | New sec | Dense sec |','|---:|---|---:|---:|---:|---:|']
        for r in syn:report.append(f"| {r['images']} | {r['regime']} | {r['actions']} | {r['retained_actions']} | {r['seconds']:.6f} | {r['dense_seconds'] if r['dense_seconds'] is not None else 'not run'} |")
        report+=['','## Limits']+['- '+v for v in summary['limitations']];(d/'REPORT.md').write_text('\n'.join(report)+'\n');dump(d/'manifest.json',{p.name:sha(p) for p in sorted(d.iterdir())});d.rename(out)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
