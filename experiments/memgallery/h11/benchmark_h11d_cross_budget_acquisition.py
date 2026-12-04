#!/usr/bin/env python3
"""H11d.2 exact cross-budget one-step acquisition, using capped class counts.
No inference. Full action universe; finite prior only. Dependencies: numpy,
pinned H11a, H11c and H11d.1 scripts. Never access target QA or test dialogues.
"""
import argparse, csv, hashlib, json, math, tempfile, time
from collections import defaultdict, OrderedDict, Counter
from pathlib import Path
import numpy as np
import importlib.util

EPS=1e-8
TIE=1e-10
RHOS=(0.,.25,.5,1.)
PINS={'a':'49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27',
      'c':'33308b94408e5318d4e23749ad7f9a8cc09353227b27c4663086546b2ef2d203',
      'd':'881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31',
      'cm':'ec738163aa1ea9916c9bcf2f65081b8ff0600b2614026a66c0e090bc8199bcf1',
      'cs':'725bafd91ca853ce58503ef9646843af83cb059006807122dd26493fd12bed0d',
      'dm':'cff23c67a01cd59c631b1e3be45c4b67f4425028d7a690837af43adc2acce584',
      'ds':'a9ab91e8b2fb67dfc34cb63cca5237be65af277d319ef84f581863a85120f7d4'}

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def load(p,pin):
    req(sha(p)==pin,'Helper hash mismatch: '+str(p));s=importlib.util.spec_from_file_location(p.stem,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def save(p,rs):
    req(bool(rs),'Empty table');
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

class BoundedCache:
    def __init__(self,capacity):self.capacity=capacity;self.data=OrderedDict()
    def get(self,key):
        if key not in self.data:return None
        self.data.move_to_end(key);return self.data[key]
    def put(self,key,value):
        self.data[key]=value;self.data.move_to_end(key)
        if len(self.data)>self.capacity:self.data.popitem(last=False)

class Sweep:
    """One observation state, one weight vector, one fixed p/rho.
    Count cap FOUR is necessary for a hypothetical removal followed by cap THREE.
    Budget segments store only change events; no dense budget x class table.
    Certificate and transition caches are bounded; rows are interned exactly.
    """
    def __init__(self,L,H,p,rho,ends,w,d,block=64,cache_size=4096,transition_cache=512):
        self.L=np.asarray(L,float);self.H=np.asarray(H,float);self.p=np.asarray(p,float);self.rho=float(rho);self.ends=np.asarray(ends,int);self.w=np.asarray(w,float);self.d=d;self.block=block
        n,q=self.L.shape;self.q=q
        req(self.H.shape==(n,q) and self.p.shape==(q,) and np.all(np.isfinite(self.L)) and np.all(np.isfinite(self.H)) and np.all((0<=self.L)&(self.L<=self.H)&(self.H<=1)) and np.all(self.p>=0) and abs(self.p.sum()-1)<1e-12 and 0<=rho<=1,'Invalid box')
        req(len(self.ends)==len(self.w)>0 and self.ends[0]>=1 and self.ends[-1]==n and np.all(np.diff(self.ends)>0) and np.all(self.w>=0) and abs(self.w.sum()-1)<1e-12,'Invalid budget weights')
        req(cache_size>0 and transition_cache>0 and block>0,'Invalid cache configuration')
        self.classes=[];self.ids={};self.g=np.array([self.intern(l,h) for l,h in zip(self.L,self.H)],int);self.original_classes=len(self.classes)
        self.cert_cache=BoundedCache(cache_size);self.transition_cache=BoundedCache(transition_cache);self.stats=Counter()
        self.entry=np.searchsorted(self.ends,np.arange(n),side='right');self.prefix=np.r_[0.,np.cumsum(self.w)]
        self.events=[];self.starts=[];counts=Counter();prev=0
        for b,end in enumerate(self.ends):
            changes={}
            for i in range(prev,int(end)):
                g=int(self.g[i]);old=counts[g];new=min(4,old+1);counts[g]=new
                if new!=old:changes[g]=new
            if changes:self.starts.append(b);self.events.append(tuple(sorted(changes.items())))
            prev=end
        self.starts=np.array(self.starts,int);self.stops=np.r_[self.starts[1:],len(self.ends)];self.seg_of=np.searchsorted(self.starts,np.arange(len(self.ends)),side='right')-1
        self.mass=self.prefix[self.stops]-self.prefix[self.starts];self.base=np.zeros(len(self.starts));counts={}
        for s,change in enumerate(self.events):
            counts.update(change)
            if self.mass[s]>0:self.base[s]=self.value(counts)
        self.objective=float(self.base@self.mass);self.base_suffix=self.suffix(self.base)
    def intern(self,l,h):
        r=np.concatenate([l,h]).astype(np.float64,copy=False);r[r==0]=0. # signed zero canonicalization
        key=r.tobytes();g=self.ids.get(key)
        if g is None:g=len(self.classes);self.ids[key]=g;self.classes.append(r.copy())
        return g
    def value(self,counts):
        key=tuple(sorted((g,min(3,v)) for g,v in counts.items() if v>0));req(bool(key),'Empty feasible set')
        self.stats['certificate_requests']+=1;hit=self.cert_cache.get(key)
        if hit is not None:self.stats['certificate_cache_hits']+=1;return hit
        R=np.repeat(np.stack([self.classes[g] for g,v in key]),[v for g,v in key],axis=0)
        x=self.d.blocked(R[:,:self.q],R[:,self.q:],self.p,self.rho,self.block);val=float(x.min());self.stats['kernel_calls']+=1;self.stats['kernel_rows_sum']+=len(R);self.stats['kernel_rows_max']=max(self.stats['kernel_rows_max'],len(R));self.cert_cache.put(key,val);return val
    def suffix(self,values):return np.r_[np.cumsum((values*self.mass)[::-1])[::-1],0.]
    def at_entry(self,values,suffix,b):
        s=int(self.seg_of[b]);return float(values[s]*(self.prefix[self.stops[s]]-self.prefix[b])+suffix[s+1])
    def upper(self,i):return self.at_entry(self.base,self.base_suffix,int(self.entry[i]))
    def transition(self,g,new):
        if g==new:return np.zeros(len(self.starts)),np.zeros(len(self.starts)+1)
        key=(g,new);hit=self.transition_cache.get(key)
        if hit is not None:self.stats['transition_cache_hits']+=1;return hit
        self.stats['transition_misses']+=1;counts={};delta=np.zeros(len(self.starts))
        for s,change in enumerate(self.events):
            counts.update(change)
            if not self.mass[s] or not counts.get(g,0):continue
            # If a class contains 4 or more rows, subtracting one leaves >=3.
            # Adding to any already saturated class cannot change cap-3 signature.
            old=counts[g];added=counts.get(new,0);counts[g]=old-1;counts[new]=added+1
            v=self.value(counts);counts[g]=old
            if added:counts[new]=added
            else:del counts[new]
            diff=self.base[s]-v;req(diff>=-EPS,'Hypothetical refinement increased certificate')
            delta[s]=max(0.,diff)
        hit=(delta,self.suffix(delta));self.transition_cache.put(key,hit);return hit
    def score(self,i,j,prior):
        g=int(self.g[i]);b=int(self.entry[i]);gain=0.;outcomes=defaultdict(float)
        for y,prob in zip((0.,.5,1.,float(prior)),(1/6,1/6,1/6,.5)):outcomes[y]+=prob
        for y,prob in outcomes.items():
            l=self.L[i].copy();h=self.H[i].copy();l[j]=h[j]=y;new=self.intern(l,h)
            delta,suffix=self.transition(g,new);gain+=prob*self.at_entry(delta,suffix,b)
        req(-EPS<=gain<=self.upper(i)+EPS,'Gain bound violated');return float(self.objective-gain)
    def select(self,unknown,prior,prune=True,return_scores=False):
        unknown=np.asarray(unknown,bool);prior=np.asarray(prior,float);req(unknown.shape==prior.shape==self.L.shape and np.any(unknown),'Invalid candidates')
        req(np.all(self.L[unknown]==0) and np.all(self.H[unknown]==1) and np.all(np.isfinite(prior[unknown])) and np.all((prior[unknown]>=0)&(prior[unknown]<=1)),'Unseen cells must have full [0,1] interval; no re-query of partial labels')
        ij=np.argwhere(unknown);scores=np.full(len(ij),np.inf);best=np.inf
        # Cost-sorted original row order, then task index: preserve H11c tie rule.
        # The lower bound on expected remaining objective is current prefix mass.
        for k,(i,j) in enumerate(ij):
            lower=self.objective-self.upper(int(i))
            if prune and lower>best+TIE+EPS:
                self.stats['pruned']+=1;continue
            val=self.score(int(i),int(j),prior[i,j]);scores[k]=val;best=min(best,val);self.stats['evaluated']+=1
        k=int(np.flatnonzero(scores<=best+TIE)[0]);stats=dict(candidates=len(ij),evaluated=self.stats['evaluated'],pruned=self.stats['pruned'],budget_nodes=len(self.ends),segments=len(self.starts),original_classes=self.original_classes,interned_classes=len(self.classes),naive_kernel_evaluations=int(len(ij)*4*np.count_nonzero(self.w)),certificate_requests=self.stats['certificate_requests'],kernel_calls=self.stats['kernel_calls'],certificate_cache_hits=self.stats['certificate_cache_hits'],transition_misses=self.stats['transition_misses'],transition_cache_hits=self.stats['transition_cache_hits'],kernel_rows_max=self.stats['kernel_rows_max'],kernel_rows_sum=self.stats['kernel_rows_sum'],base_objective=self.objective)
        return tuple(map(int,ij[k])),float(scores[k]),stats,scores if return_scores else None

def expected(L,H,p,rho,ends,w,unknown,prior,d,final=False,prune=True,return_scores=False,cache_size=4096,transition_cache=512):
    weights=np.array(w,float,copy=True)
    if final:weights[:]=0;weights[-1]=1
    return Sweep(L,H,p,rho,ends,weights,d,cache_size=cache_size,transition_cache=transition_cache).select(unknown,prior,prune,return_scores)

def dense_scores(L,H,p,rho,ends,w,unknown,prior,c,final=False):
    # Independent exhaustive H11c batch kernel; used only on small states.
    ij=np.argwhere(unknown);weights=np.array(w,float,copy=True)
    if final:weights[:]=0;weights[-1]=1
    out=[]
    for i,j in ij:
        vals=np.array([0.,.5,1.,prior[i,j]]);ll=np.repeat(L[None],4,axis=0);hh=np.repeat(H[None],4,axis=0);ll[:,i,j]=hh[:,i,j]=vals;v=np.zeros(4)
        for end,wb in zip(ends,weights):
            if wb:v+=wb*c.batch_coupled(ll[:,:end],hh[:,:end],p,rho).min(axis=1)
        out.append(float(v@np.array([1/6,1/6,1/6,.5])))
    return np.array(out)

def self_test(c,d):
    rng=np.random.default_rng(20261204);checks=0;cells=0;err=0.;pruned=0
    for rho in RHOS:
        for n,q in [(1,1),(3,2),(4,2),(5,3),(9,4),(12,2)]:
            for mode in ('unknown','mixed','saturated'):
                L=np.zeros((n,q));H=np.ones_like(L);unknown=np.ones_like(L,bool)
                if mode=='mixed':
                    mask=rng.random(L.shape)<.35;L[mask]=H[mask]=rng.choice([0.,.25,.5,1.],size=mask.sum());unknown[mask]=False
                    # Observed interval is not a candidate.
                    if n>=3:L[0,0]=.25;H[0,0]=.75;unknown[0,0]=False
                if mode=='saturated' and n>=5:L[-1,0]=H[-1,0]=.5;unknown[-1,0]=False
                if not unknown.any():continue
                ends=np.unique(np.r_[np.arange(1,n+1,2),n]);w=rng.random(len(ends));w[-1]=0 if len(w)>1 else w[-1];w/=w.sum();p=rng.random(q);p/=p.sum();prior=rng.choice([0.,.25,.5,.75,1.],size=L.shape)
                if mode=='saturated':p=np.eye(q)[0]
                for final in (False,True):
                    ref=dense_scores(L,H,p,rho,ends,w,unknown,prior,c,final);idx=tuple(np.argwhere(unknown)[np.flatnonzero(ref<=ref.min()+TIE)[0]])
                    for prune in (False,True):
                        i,v,st,sc=expected(L,H,p,rho,ends,w,unknown,prior,d,final,prune,True,cache_size=7,transition_cache=3)
                        mask=np.isfinite(sc);e=float(np.max(abs(sc[mask]-ref[mask])));err=max(err,e);req(e<EPS and i==idx and abs(v-ref[np.flatnonzero(ref<=ref.min()+TIE)[0]])<EPS,'Exhaustive objective/winner mismatch');req(np.all(ref[~mask]>v+TIE),'Unsafe pruning');checks+=1;cells+=len(ref);pruned+=st['pruned']
    # Four vs three: a class containing four identical rows must retain three after a hypothetical split.
    L=np.zeros((8,2));H=np.ones_like(L);unknown=np.ones_like(L,bool);p=np.array([.5,.5]);ends=np.arange(1,9);w=np.full(8,1/8);prior=np.full_like(L,.5)
    s=Sweep(L,H,p,.5,ends,w,d);req(len(s.starts)==4,'Four-count segmentation');req(s.starts.tolist()==[0,1,2,3],'Saturation boundary')
    # Cache signatures use multiplicity, not reward equality or row deletion from future actions.
    req(s.original_classes==1 and s.entry[-1]==7,'Full original universe missing')
    return dict(status='self_test_passed',comparisons=checks,exhaustive_candidate_values=cells,max_abs_objective_error=err,pruned_candidates=pruned,model_calls=0)

def actual(root,a,c,d):
    base=root/'results/memgallery';cd=base/'h11c_coupled_acquisition_replay_v1';dd=base/'h11d_scalable_certificate_v1';a.verify(cd,PINS['cm']);a.verify(dd,PINS['dm']);req(sha(cd/'summary.json')==PINS['cs'] and sha(dd/'summary.json')==PINS['ds'],'Input summary pin mismatch')
    ds=read(dd/'summary.json');cs=read(cd/'summary.json');req(ds['status']=='exact_kernel_benchmark_complete' and ds['script_sha256']==PINS['d'] and ds['pins']['cm']==PINS['cm'] and cs['status']=='replay_complete' and cs['script_sha256']==PINS['c'] and cs['runs']==520,'Input linkage mismatch')
    eps=a.load_episodes(root);traces=defaultdict(list)
    for r in rows(cd/'new_acquisition_trace.csv'):traces[(r['episode'],float(r['rho']),r['method'])].append(r)
    out=[];max_error=0.;mismatch=0;ref_checks=0
    for e in eps:
        for rho in RHOS:
            for method in c.NEW:
                tt=sorted(traces[(e['ep'],rho,method)],key=lambda r:int(r['acquisition_step']));seen=e['cal'].copy();L=np.where(seen,e['L'],0.);H=np.where(seen,e['H'],1.);N=int((~seen).sum());req(len(tt)==N,'Incomplete locked trace')
                for step,r in enumerate(tt):
                    final=method==c.NEW[1];t=time.perf_counter();cell,value,stats,_=expected(L,H,e['p'],rho,e['ends'],e['w'],~seen,e['prior'],d,final);sec=time.perf_counter()-t
                    ref=(e['A'].index(r['allocation']),e['Q'].index(r['probe']));error=abs(value-float(r['predicted_next_objective']));max_error=max(max_error,error);mismatch+=int(cell!=ref);req(cell==ref and error<EPS,'Archived acquisition mismatch '+str((e['ep'],rho,method,step,cell,ref,value,r['predicted_next_objective'])))
                    # Independently recompute the original H11c search on the same machine at first step of every trace.
                    ref_sec=None
                    if step==0:
                        t=time.perf_counter();ref_cell,ref_value=c.expected(L,H,e['p'],rho,e['ends'],e['w'],~seen,e['prior'],final);ref_sec=time.perf_counter()-t;req(ref_cell==cell and abs(ref_value-value)<EPS,'Fresh dense comparison mismatch');ref_checks+=1
                    req(int(r['acquisition_step'])==step+1 and not seen[cell] and float(r['observed_lower'])==e['L'][cell] and float(r['observed_upper'])==e['H'][cell],'Observation trace mismatch')
                    out.append(dict(episode=e['ep'],rho=rho,method=method,step=step,allocation=e['A'][cell[0]],probe=e['Q'][cell[1]],predicted_next_objective=value,archived_error=error,decision_match=1,seconds=sec,dense_seconds=ref_sec,**stats));seen[cell]=True;L[cell]=e['L'][cell];H[cell]=e['H'][cell]
                req(seen.all(),'Replay incomplete')
        print(e['ep']+' exact acquisition trace verified',flush=True)
    req(len(out)==912 and len(traces)==40,'Trace cohort mismatch')
    return out,dict(trace_runs=len(traces),acquisition_steps=len(out),fresh_dense_checks=ref_checks,decision_mismatches=mismatch,max_abs_objective_error=max_error,naive_kernel_evaluations=sum(r['naive_kernel_evaluations'] for r in out),kernel_calls=sum(r['kernel_calls'] for r in out),candidates=sum(r['candidates'] for r in out),pruned=sum(r['pruned'] for r in out),selection_seconds=sum(r['seconds'] for r in out))

def synthetic(c,d):
    rng=np.random.default_rng(20261204);out=[]
    # Exact scaling of one acquisition step, not a full large-episode replay.
    # All-unknown at m=2..8. Sparse discrete only up to m=5: transition diversity matters.
    # Distinct byte costs are a deliberately challenging budget-grid size.
    cases=[(m,'unknown') for m in range(2,9)]+[(m,'sparse_discrete') for m in range(2,6)]+[(m,'heterogeneous') for m in (2,3)]
    for m,regime in cases:
        n=3**m;q=2*m;L=np.zeros((n,q));H=np.ones_like(L);unknown=np.ones_like(L,bool);p=np.full(q,1/q);ends=np.arange(1,n+1);w=np.r_[np.full(n-1,1/(n-1)),0.];prior=np.full_like(L,.5)
        if regime=='sparse_discrete':
            ix=rng.choice(n,size=max(1,int(.05*n)),replace=False);jj=rng.integers(q,size=len(ix));L[ix,jj]=H[ix,jj]=rng.choice([0.,.5,1.],size=len(ix));unknown[ix,jj]=False;prior=rng.choice([0.,.5,1.],size=L.shape)
        if regime=='heterogeneous':
            mask=rng.random(L.shape)<.5;L[mask]=rng.random(mask.sum());H[mask]=L[mask]+(1-L[mask])*rng.random(mask.sum());unknown[mask]=False;prior=rng.choice([0.,.5,1.],size=L.shape)
        t=time.perf_counter();cell,val,st,_=expected(L,H,p,.5,ends,w,unknown,prior,d);sec=time.perf_counter()-t;ref_sec=None;err=None
        if m<=3:
            t=time.perf_counter();i,v=c.expected(L,H,p,.5,ends,w,unknown,prior);ref_sec=time.perf_counter()-t;err=abs(v-val);req(i==cell and err<EPS,'Synthetic dense mismatch')
        out.append(dict(images=m,actions=n,tasks=q,regime=regime,selected_row=cell[0],selected_task=cell[1],objective=val,seconds=sec,dense_seconds=ref_sec,max_abs_dense_error=err,**st));print(f'{regime} m={m} segments={st["segments"]} kernel_calls={st["kernel_calls"]} seconds={sec:.4f}',flush=True)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--helper-dir',type=Path,default=Path(__file__).parent);ap.add_argument('--output',type=Path,default=Path('results/memgallery/h11d_cross_budget_acquisition_v1'));args=ap.parse_args()
    c=load(args.helper_dir/'replay_h11c_coupled_acquisition.py',PINS['c']);d=load(args.helper_dir/'benchmark_h11d_scalable_certificate.py',PINS['d'])
    if args.action=='self-test':print(json.dumps(self_test(c,d),indent=2));return
    root=args.root.resolve();out=(root/args.output).resolve();req(not out.exists(),'Output exists; preserve it');a=load(args.helper_dir/'replay_h11_certificate_acquisition.py',PINS['a']);actual_rows,stats=actual(root,a,c,d);syn=synthetic(c,d)
    summary=dict(protocol='bamo-h11d-cross-budget-acquisition-v1',status='exact_acquisition_benchmark_complete',script_sha256=sha(__file__),pins=PINS,actual=stats,synthetic_cases=len(syn),synthetic_dense_checks=sum(r['max_abs_dense_error'] is not None for r in syn),model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,limitations=['Exact one-step objective under original H11c discrete heuristic prior; not optimal multi-step acquisition.', 'Full original action universe and tie order retained; interval classes are symmetry of bounds, not of hidden rewards.', 'Four-count budget segments permit an exact one-cell row-class transition; cache eviction only adds recomputation.', 'Safe pruning is for acquisition actions, not permanent allocation deletion; numerical margin 1e-8, not formal interval arithmetic.', 'H9 trace replay is retrospective, not independent task evaluation; first-step dense timings are same-machine but not repeated latency benchmarks.', 'Synthetic tests evaluate one acquisition step; all-unknown to m=8, sparse discrete to m=5, heterogeneous to m=3; not real large-episode scalability.', 'Naive kernel evaluation count is logical candidate x four outcomes x positive-weight budgets, not actual dense batch invocations or FLOPs.', 'Worst case all rows and transitions differ; no polynomial-in-image-count guarantee. Bounded caches limit entries, not total process RSS.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        z=Path(tmp)/'out';z.mkdir();save(z/'matched_acquisition_steps.csv',actual_rows);save(z/'synthetic_acquisition_scaling.csv',syn);dump(z/'summary.json',summary)
        report=['# H11d.2 — Exact cross-budget acquisition sweep','','| Images | Regime | Budget nodes | Segments | Candidates | Kernel calls | Seconds |','|---:|---|---:|---:|---:|---:|---:|']
        for r in syn:report.append(f"| {r['images']} | {r['regime']} | {r['budget_nodes']} | {r['segments']} | {r['candidates']} | {r['kernel_calls']} | {r['seconds']:.6f} |")
        report+=['','## Limits']+['- '+v for v in summary['limitations']];(z/'REPORT.md').write_text('\n'.join(report)+'\n');dump(z/'manifest.json',{p.name:sha(p) for p in sorted(z.iterdir())});z.rename(out)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
