#!/usr/bin/env python3
"""Step30A.1: matched H9 development replay, continuous/lattice gates crossed
with continuous greedy, lattice greedy and exploration. No inference or QA.
The two-step experiment is intentionally a separate stage, after this factorial.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, itertools, json, math, sys, tempfile, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

PINS = {
 'experiments/step29/probe_step29b_binary_certificate.py':'4aeccac0f21229ca1d7b457c2ae12cbc60b0aa0d1641b02e31c31abb51bb3b4a',
 'experiments/step29/probe_step29b_binary_acquisition.py':'ed4cd1847d7cd45b33531b84594290aa48825d32e87a99c237adb77f0d334863',
 'experiments/step29/audit_step29c_binary_theory.py':'4430bb6d3d99abbdf971706454116fdcba90703b2739a8ba49c541990faff555',
}
LEGACY='3807851df2bd58ce88387e6f1b02ddb4c6c83ddf7811bff08298225a9fb4cd25'
METHODS=('continuous_greedy','lattice_greedy','exploration_only')
POLICIES=('continuous_gate','lattice_gate','ungated','fixed_reference')
METRICS=('excess_mid','improvement_mid','improvement_lower_lattice','certified_weight','fallback_weight','memory_bytes','worse_mid_weight')
EPS=1e-8; TIE=1e-10; RHO=.5

def require(c,msg):
    if not c: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def lattice_certificate(lower,upper,p,rho,b,levels=2):
    """Fixed-reference exact certificate for uniform grid {0,1/k,...,1}."""
    L,U,p=map(lambda x:np.asarray(x,float),(lower,upper,p))
    require(L.ndim==2 and U.shape==L.shape and min(L.shape)>0 and p.shape==(L.shape[1],) and np.isfinite(p).all() and np.all(p>=0) and abs(p.sum()-1)<1e-12 and 0<=rho<=1 and 0<=b<len(L),'Invalid certificate inputs')
    # This implementation supports the exact binary and half-credit grids.
    require(levels in (1,2) and np.isin(L,np.arange(levels+1)/levels).all() and np.isin(U,np.arange(levels+1)/levels).all() and np.all(L<=U),'Off-grid interval')
    n,q=L.shape;p=p/p.sum();alpha=1-rho
    if n==1:return np.zeros(1)
    project=lambda x:alpha*(x@p)[:,None]+rho*x
    A=L-U[b];H=U-U[b]
    witness=project(A).max(axis=1);witness[b]=0.
    top=int(witness.argmax());kb=float(witness[top]);w=witness.copy();w[top]=-np.inf
    K=np.full(n,kb);K[top]=max(0.,float(w.max()))
    corr=np.full((n,q),-np.inf)
    for t in np.arange(-levels,levels+1)/levels:
        feasible=A.max(axis=1)<=t;d=np.minimum(H,t);proj=project(d)
        denominator=np.maximum(K,proj.max(axis=1))
        corr=np.maximum(corr,np.where(feasible[:,None],proj-denominator[:,None],-np.inf))
    corr[b]=-kb;bestid=corr.argmax(axis=0);best=corr.max(axis=0)
    second=np.where(np.arange(n)[:,None]==bestid[None,:],-np.inf,corr).max(axis=0)
    chosen=np.where(np.arange(n)[:,None]==bestid[None,:],second,best)
    out=np.maximum(-kb,(project(U[b]-L)+chosen).max(axis=1));out[b]=0.
    return out

def probabilities(prior):
    # Old mixture: 1/6 each at 0,.5,1 + 1/2 at point prediction.
    # Linear interpolation of off-grid point mass onto adjacent legal levels.
    x=np.asarray(prior,float);require(np.isfinite(x).all() and np.all((0<=x)&(x<=1)),'Invalid point prior')
    return np.stack([1/6+.5*np.maximum(0,1-2*np.abs(x-y)) for y in (0.,.5,1.)],axis=-1)

def lattice_acquisition(L,U,p,rho,pairs,mask,prior):
    from probe_step29b_binary_acquisition import Quotient,select
    from collections import OrderedDict
    class HalfCreditQuotient(Quotient):
        def intern(self,l,u):
            row=np.concatenate((l,u)).astype(float);key=row.tobytes()
            if key not in self.ids:self.ids[key]=len(self.rows);self.rows.append(row)
            return self.ids[key]
        def value(self,a,b,counts):
            ordinary=tuple(sorted(g for g,k in counts.items() if k>0));key=(a,b,ordinary)
            if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
            rows=np.stack([self.rows[g] for g in (a,b,*ordinary)])
            d=float(lattice_certificate(rows[:,:self.q],rows[:,self.q:],self.p,self.rho,1)[0]);self.stats['kernel_calls']+=1
            self.cache[key]=d
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
            return d
    L,U,p,prior=map(lambda x:np.asarray(x,float),(L,U,p,prior));m=np.asarray(mask)
    require(m.dtype.kind=='b' and m.shape==L.shape and not np.any(m & ((L!=0)|(U!=1))),'Invalid eligibility mask')
    prob=probabilities(prior);require(np.allclose(prob.sum(axis=-1),1) and np.allclose(prob@np.array([0.,.5,1.]),.25+.5*prior),'Prior mismatch')
    Q=HalfCreditQuotient(L,U,p,rho,4096);gain=np.zeros_like(L);cert=np.zeros_like(L);eligible=np.zeros_like(m);objective=0.
    for s in pairs:
        f=np.asarray(s.feasible,int);a,b,w=s.proposal,s.reference,s.weight
        if not w or a==b:continue
        ag,bg=map(int,Q.groups[[a,b]]);counts=Counter(map(int,Q.groups[f[(f!=a)&(f!=b)]]))
        d=Q.value(ag,bg,counts);h=max(0.,d+EPS);objective+=w*h
        if d<=-EPS:continue
        eligible[f]|=m[f];groups=defaultdict(list)
        for i in f:
            if m[i].any():groups[(0 if i==a else 1 if i==b else 2,int(Q.groups[i]))].append(int(i))
        for (role,g),members in groups.items():
            members=np.asarray(members,int)
            for j in range(L.shape[1]):
                ix=members[m[members,j]]
                if not len(ix):continue
                ds=np.array([Q.after(ag,bg,counts,role,g,j,y) for y in (0.,.5,1.)]);require(ds.max()<=d+TIE,'Nonmonotone fixed-pair certificate')
                gain[ix,j]+=w*np.maximum(0.,h-prob[ix,j]@np.maximum(0.,ds+EPS));cert[ix,j]+=w*(prob[ix,j]@(ds<=-EPS).astype(float))
    cell=select(gain,cert,eligible,np.ones_like(L));gain[~eligible]=np.nan;cert[~eligible]=np.nan
    return dict(cell=cell,gain=gain,cert_gain=cert,eligible=eligible,objective=objective,stats=dict(Q.stats))

def synthetic_check():
    from probe_step29b_binary_certificate import binary_certificate
    from probe_step29b_binary_acquisition import BudgetPair
    rng=np.random.default_rng(20261210);checks=acq=0;err=0.
    for k in range(120):
        n,q=(2+k%2,2+k%2);x=rng.integers(0,3,size=(n,q))/2;y=rng.integers(0,3,size=(n,q))/2;L=np.minimum(x,y);U=np.maximum(x,y)
        if k%4==0:L[0,0]=0;U[0,0]=1
        p=rng.random(q);p/=p.sum();rho=(0.,.25,.5,.75,1.)[k%5];W=(1-rho)*p[None,:]+rho*np.eye(q)
        possibilities=[np.arange(int(l*2),int(u*2)+1)/2 for l,u in zip(L.flat,U.flat)]
        R=np.array(list(itertools.product(*possibilities))).reshape(-1,n,q);V=R@W.T;reg=(V.max(axis=1,keepdims=True)-V).max(axis=2)
        for b in range(n):
            ex=(reg-reg[:,b,None]).max(axis=0);got=lattice_certificate(L,U,p,rho,b);err=max(err,float(np.max(np.abs(ex-got))));require(np.allclose(ex,got,atol=TIE,rtol=0),'Lattice exhaustive mismatch');checks+=n
        # One budget, independent full-completion filtering for each hypothetical cell.
        b=0;a=1;mask=(L==0)&(U==1);prior=rng.random(L.shape);pr=probabilities(prior);pair=(BudgetPair(tuple(range(n)),a,b,1.),)
        got=lattice_acquisition(L,U,p,rho,pair,mask,prior);diff=reg[:,a]-reg[:,b];d=float(diff.max());h=max(0,d+EPS)
        eligible=mask if d>-EPS else np.zeros_like(mask);require(np.array_equal(eligible,got['eligible']),'Eligibility oracle mismatch')
        gains=np.full(L.shape,np.nan);cert=np.full(L.shape,np.nan)
        for i,j in np.argwhere(eligible):
            ds=np.array([diff[R[:,i,j]==v].max() for v in (0.,.5,1.)]);gains[i,j]=max(0.,h-pr[i,j]@np.maximum(0.,ds+EPS));cert[i,j]=pr[i,j]@(ds<=-EPS).astype(float);acq+=1
        require(np.allclose(gains,got['gain'],atol=TIE,rtol=0,equal_nan=True) and np.allclose(cert,got['cert_gain'],atol=TIE,rtol=0,equal_nan=True),'Lattice acquisition oracle mismatch')
        candidates=list(map(tuple,np.argwhere(eligible)));expected=None
        if candidates:
            best=max(gains[z] for z in candidates);candidates=[z for z in candidates if gains[z]>=best-TIE];best2=max(cert[z] for z in candidates);expected=next(z for z in candidates if cert[z]>=best2-TIE)
        require(expected==got['cell'],'Choice oracle mismatch')
        X=rng.integers(0,2,size=L.shape).astype(float);Y=rng.integers(0,2,size=L.shape).astype(float);l=np.minimum(X,Y);u=np.maximum(X,Y)
        require(np.allclose(lattice_certificate(l,u,p,rho,0,levels=1),binary_certificate(l,u,p,rho,0),atol=TIE,rtol=0),'Binary specialization mismatch')
    return dict(matrices=120,certificate_checks=checks,acquisition_cells=acq,max_certificate_error=err,binary_specialization_checks=120)

def setup(root,legacy):
    for p,h in PINS.items(): require(sha(root/p)==h,'Pinned source mismatch: '+p)
    require(sha(legacy)==LEGACY,'Step27B replay source mismatch')
    old=load(legacy,'step30_legacy_replay'); modules=old.setup(root)
    sys.path.insert(0,str(root/'experiments/step29'))
    from probe_step29b_binary_certificate import binary_certificate
    from probe_step29b_binary_acquisition import BudgetPair
    for e in modules[-1]:
        require(np.isin(e['L'],[0,.5,1]).all() and np.isin(e['H'],[0,.5,1]).all(),'H9 contains off-lattice bounds')
    require(sum(int((e['L']!=e['H']).sum()) for e in modules[-1])==1,'Unexpected full-oracle ambiguity')
    require(sum(int(((e['L']==.5)&(e['H']==.5)).sum()) for e in modules[-1])==6,'Unexpected half-credit count')
    return old,modules,lattice_certificate,lattice_acquisition,BudgetPair

def evaluate(e,v,truth,binary,continuous,reg,meta,step,details):
    # Oracle is evaluation-only. Gate and proposal computed exclusively from v.
    rows={p:[] for p in POLICIES};checks=Counter()
    for d,(r,upper_bin,upper_cont) in zip(v.decisions,truth):
        f=np.asarray(d.feasible);b=d.reference;bi=d.feasible.index(b)
        dl=binary(v.lower[f],v.upper[f],v.p,v.rho,bi)
        dc=continuous(v.lower[f],v.upper[f],v.p,v.rho,bi)
        require(np.all(dl<=dc+EPS),'Lattice inclusion failure')
        cb=dl<=-EPS;cc=dc<=-EPS
        require(np.all(~cc|cb),'Continuous certified row lost')
        checks['candidate_certificate_checks']+=len(f)
        checks['strict_set_superset_checks']+=1
        checks['additional_lattice_certified_rows']+=int((cb&~cc).sum())
        checks['nodes_with_additional_lattice_rows']+=int((cb&~cc).any())
        pred=reg(v.prior[f],v.p,v.rho)
        ids=np.flatnonzero(cb);bs=bi
        if len(ids):
            tied=ids[pred[ids]<=pred[ids].min()+TIE]
            bs=min(tied,key=lambda i:(float(dl[i]),int(v.costs[f[i]]),v.arms[f[i]]))
        a=d.proposal;cs=d.selected;s=int(f[bs]);
        checks['gate_choice_differences']+=int(s!=cs)
        for policy,sel,cert in [('continuous_gate',cs,dc),('lattice_gate',s,dl),('ungated',a,dl),('fixed_reference',b,dl)]:
            si=d.feasible.index(sel);bound=float(cert[si]);diff=float(r[si]-r[bi]); exact_bound=float(upper_bin[si]);
            require(v.costs[sel]<=d.budget,'Budget violation')
            if policy.endswith('_gate') and sel!=b:
                require(bound<=-EPS and exact_bound<=bound+EPS,'Unsafe lattice support deployment')
                if policy=='continuous_gate':require(upper_cont[si]<=bound+EPS,'Unsafe continuous deployment')
            row=dict(meta,step=step,policy=policy,budget=d.budget,weight=d.weight,reference=v.arms[b],proposal=v.arms[a],selected=v.arms[sel],bound=bound,excess_mid=float(r[si]-r.min()),improvement_mid=-diff,improvement_lower_lattice=-exact_bound,certified_weight=float(sel!=b and bound<=-EPS),fallback_weight=float(sel==b),memory_bytes=int(v.costs[sel]),worse_mid_weight=float(diff>EPS))
            rows[policy].append(row);details.append(row)
    return [dict(meta,step=step,policy=p,**{m:float(sum(x['weight']*x[m] for x in rr)) for m in METRICS}) for p,rr in rows.items()],checks

def replay(e,method,modules,short=False):
    old,m,binary,acquire,Pair=modules;A,continuous,reg,*_=m
    al,N,nc=old.make(e,RHO,A)
    if short:N=min(N,2);al.max_calls=nc+N
    truth=[]
    for f,b in zip(al.feasible,al.references):
        f=np.asarray(f);bi=int(np.flatnonzero(f==b)[0]);L,U=e['L'][f],e['H'][f]
        truth.append((reg(e['M'][f],e['p'],RHO),binary(L,U,e['p'],RHO,bi),continuous(L,U,e['p'],RHO,bi)))
    meta=dict(episode=e['ep'],method=method); trace=[];rr=[];detail=[];stats=Counter();elapsed=0.
    def settle(req,reason,gain=None):
        ij=(req.row,req.task);lo,hi=e['L'][ij],e['H'][ij]
        al.observe(req,lo,hi,status='scored')
        trace.append(dict(meta,sequence=req.sequence,phase=req.phase,reason=reason,allocation=req.allocation,probe=e['Q'][req.task],lower=float(lo),upper=float(hi),expected_reduction=gain))
    for _ in range(nc):
        req=al.next_request();require(e['cal'][req.row,req.task],'Anchor mismatch');settle(req,'paid_singleton')
    for k in range(N+1):
        v=al.view();rows,checks=evaluate(e,v,truth,binary,continuous,reg,meta,k,detail);stats.update(checks)
        for row in rows:row.update(total_calls=nc+k,additional_fraction=k/max(1,N),selection_seconds=elapsed)
        rr.extend(rows)
        if k==N:break
        # No oracle data goes into selection. Each acquisition trace is shared by both gates.
        t=time.perf_counter();reason='';gain=None
        if method=='continuous_greedy':
            req=al.next_request();reason=req.reason;gain=req.expected_reduction
        elif method=='exploration_only':
            cell=al._explore(v.eligible);req=al.next_request(lambda _:cell);reason='coverage_exploration'
        else:
            pairs=tuple(Pair(tuple(p.feasible),p.proposal,p.reference,p.weight) for p in v.pairs)
            result=acquire(v.lower,v.upper,v.p,v.rho,pairs,v.eligible,v.prior)
            cell=result['cell'];stats['lattice_kernel_calls']+=result['stats'].get('kernel_calls',0)
            if cell is None:cell=al._explore(v.eligible);reason='coverage_exploration'
            else:gain=float(result['gain'][cell]);reason='lattice_directed';stats['lattice_directed_calls']+=1;stats['lattice_zero_gain_calls']+=int(gain<=TIE)
            req=al.next_request(lambda _:cell)
        elapsed+=time.perf_counter()-t
        require(req is not None and v.eligible[req.row,req.task],'Ineligible request')
        settle(req,reason,gain)
    require(al.calls_used==nc+N and len({(x['allocation'],x['probe']) for x in trace})==nc+N,'Call accounting failure')
    require(al.next_request() is None,'Call cap violation')
    return rr,trace,detail,stats,N,nc

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--legacy-replay',type=Path,default=Path('experiments/step27/replay_step27b_allocator.py'));ap.add_argument('--output',type=Path,default=Path('results/step30/lattice_factorial_replay_v1'));ap.add_argument('--archive',type=Path);args=ap.parse_args();root=args.root.resolve();out=(root/args.output).resolve()
    legacy=(root/args.legacy_replay).resolve();modules=setup(root,legacy);old,m,*_=modules
    synthetic=synthetic_check()
    rr=[];tt=[];dd=[];auc=[];stats=Counter();inventory=[]
    for e in m[-1]:
        for method in METHODS:
            r,t,d,s,N,nc=replay(e,method,modules,short=args.action=='self-test');rr+=r;tt+=t;dd+=d;stats.update(s)
            inventory.append(dict(episode=e['ep'],method=method,anchors=nc,additional=N,**s))
            for policy in POLICIES:
                z=[x for x in r if x['policy']==policy];auc.append(dict(episode=e['ep'],method=method,policy=policy,**{k:float((sum(x[k] for x in z)-.5*(z[0][k]+z[-1][k]))/N) if N else z[0][k] for k in METRICS}))
        print(json.dumps(dict(episode=e['ep'],status='complete',methods=len(METHODS))),flush=True)
    macro=old.avg(auc,('method','policy'),METRICS)
    # Baseline parity is against the original Step27 replay, not simply expected numbers.
    if args.action=='run':
        for e in m[-1]:
            base,trace,detail,_,_=old.replay(e,RHO,'reference_directed',0,m)
            a=[x for x in tt if x['episode']==e['ep'] and x['method']=='continuous_greedy']
            require([(x['allocation'],x['probe']) for x in a]==[(x['allocation'],x['probe']) for x in trace],'Legacy acquisition trajectory mismatch')
            a=[x for x in dd if x['episode']==e['ep'] and x['method']=='continuous_greedy' and x['policy']=='continuous_gate']
            b=[x for x in detail if x['policy']=='certified']
            require([(x['step'],x['budget'],x['selected']) for x in a]==[(x['step'],x['budget'],x['selected']) for x in b],'Legacy gate decision mismatch')
            stats['legacy_trace_matches']+=len(trace);stats['legacy_gate_matches']+=len(b)
    summary=dict(status='step30a_lattice_factorial_replay_complete' if args.action=='run' else 'step30a_self_test_passed',protocol='bamo-step30a-factorial-v1',script_sha256=sha(__file__),pins=PINS,legacy_replay_sha256=LEGACY,rho=RHO,levels=[0,.5,1],exact_half_credit_cells=6,partial_interval_cells=1,synthetic_validation=synthetic,episodes=5,acquisition_runs=len(inventory),logical_replay_calls=len(tt),budget_policy_rows=len(dd),stats=dict(stats),inventory=inventory,macro_auc=macro,model_calls=0,scope='H9 half-credit rubric (two criteria each weighted 0.5); original labels unchanged. Hypothetical off-grid point mass linearly split onto adjacent legal values, preserves mean not expectation of nonlinear deficit. H9 retrospective development only; no Step28 QA or Step26D access. Same paid anchors, byte-width budget weights, proposal, logical cost and eligibility. Gates crossed with each trace. Midpoint reward regret descriptive; exact lattice full-oracle signed bound for safety. Ungated certificate column uses lattice diagnostic, not a gate. No speed or population claim. Two-step lookahead reserved for separate experiment.')
    if args.action=='run':
        require(not out.exists(),'Output exists; preserve original');out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'out';d.mkdir()
            for name,data in [('trajectories',rr),('acquisition_trace',tt),('budget_decisions',dd),('episode_auc',auc),('macro_auc',macro)]:old.save(d/(name+'.csv'),data)
            (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(d/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');d.rename(out)
        if args.archive:
            arc=args.archive.expanduser().resolve();require(not arc.exists(),'Archive exists');arc.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.iterdir()):z.write(p,p.name)
            with zipfile.ZipFile(arc) as z:require(z.testzip() is None,'Archive CRC failure')
            summary['archive']=str(arc);summary['archive_sha256']=sha(arc)
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
