#!/usr/bin/env python3
"""Step30A.3: H9 development-only portfolio acquisition; no inference.
Reuses the pinned factorial replay and unchanged proposal/deployment logic.
"""
from __future__ import annotations
import argparse,csv,itertools,json,tempfile,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import replay_step30a_lattice_allocator as f
PIN='b993d7e219d38bc13932c6f9813e135649c95c5455b64159e06560b13339a59d'
TWO='39d9e1523688488e5dfce9aea3d09164681bdb1a31206547ab3eb31ca811eed8'
METHODS=('lattice_greedy','portfolio_deficit','portfolio_signed')
def require(c,m):
    if not c:raise ValueError(m)
def envelope(d,b,signed):
    if len(d)==1:return 0.
    v=float(np.min(np.delete(d,b)))
    return v if signed else max(0.,v+f.EPS)
def scores(L,U,p,rho,pairs,mask,prior,signed):
    """All challengers; fixed reference/prior; dense exact one-step lookahead."""
    L,U,p,prior=map(lambda x:np.asarray(x,float),(L,U,p,prior));mask=np.asarray(mask)
    require(mask.dtype.kind=='b' and mask.shape==L.shape and not np.any(mask&((L!=0)|(U!=1))),'Invalid eligibility')
    prob=f.probabilities(prior);g=np.zeros_like(L);stats=Counter();base=0.
    for s in pairs:
        ix=np.asarray(s.feasible,int);b=s.feasible.index(s.reference);w=s.weight
        if w==0 or len(ix)==1:continue
        l=L[ix].copy();u=U[ix].copy();d=f.lattice_certificate(l,u,p,rho,b);h=envelope(d,b,signed);base+=w*h;stats['base_kernels']+=1
        if not signed and h<=0:continue
        for i,j in np.argwhere(mask[ix]):
            hs=[]
            for y in (0.,.5,1.):
                l[i,j]=u[i,j]=y;dd=f.lattice_certificate(l,u,p,rho,b);hs.append(envelope(dd,b,signed));stats['hypothetical_kernels']+=1
                require(np.all(dd<=d+f.TIE),'Nonmonotone certificate')
            l[i,j]=L[ix[i],j];u[i,j]=U[ix[i],j]
            g[ix[i],j]+=w*max(0.,h-prob[ix[i],j]@hs)
    g[~mask]=np.nan
    return g,base,stats

def selector(method,original,diagnostics,stats):
    def acquire(L,U,p,rho,pairs,mask,prior):
        active=ref_prop=cert_prop=0
        for s in pairs:
            if s.weight==0 or len(s.feasible)==1:continue
            if s.proposal==s.reference:ref_prop+=1;continue
            ix=np.asarray(s.feasible);dd=f.lattice_certificate(L[ix],U[ix],p,rho,s.feasible.index(s.reference))
            if dd[s.feasible.index(s.proposal)]<=-f.EPS:cert_prop+=1
            elif mask[ix].any():active+=1
        if method=='lattice_greedy':
            res=original(L,U,p,rho,pairs,mask,prior);cell=res['cell'];g=res['gain'];h=res['objective']
        else:
            g,h,st=scores(L,U,p,rho,pairs,mask,prior,method=='portfolio_signed');stats.update(st)
            best=float(np.nanmax(g)) if mask.any() else 0.
            cell=None if best<=f.TIE else tuple(map(int,np.argwhere(mask&(g>=best-f.TIE))[0]))
            res=dict(cell=cell,gain=g,stats={})
        stats['no_active_pair_steps']+=int(active==0);stats['directed_without_active_pair']+=int(active==0 and cell is not None);stats['directed_calls']+=int(cell is not None);stats['exploration_calls']+=int(cell is None)
        diagnostics.append(dict(step=len(diagnostics),active_nodes=active,reference_proposal_nodes=ref_prop,certified_proposal_nodes=cert_prop,selection='directed' if cell is not None else 'exploration',gain=None if cell is None else float(g[cell]),objective=h))
        return res
    return acquire

def selftest(Pair):
    rng=np.random.default_rng(20261212);checks=0;err=0.
    for k in range(40):
        n,q=3,2;X=rng.integers(0,3,(n,q))/2;Y=rng.integers(0,3,(n,q))/2;L=np.minimum(X,Y);U=np.maximum(X,Y);L[0,0]=0;U[0,0]=1
        mask=(L==0)&(U==1);p=rng.random(q);p/=p.sum();rho=(0.,.25,.5,.75,1.)[k%5];prior=rng.random(L.shape);pr=f.probabilities(prior)
        R=np.array(list(itertools.product(*[np.arange(int(l*2),int(u*2)+1)/2 for l,u in zip(L.flat,U.flat)]))).reshape(-1,n,q)
        W=(1-rho)*p[None,:]+rho*np.eye(q);pairs=(Pair((0,1),0,1,.4),Pair((0,1,2),1,0,.6));diffs=[]
        for s in pairs:
            V=R[:,s.feasible]@W.T;reg=(V.max(axis=1,keepdims=True)-V).max(axis=2);b=s.feasible.index(s.reference);diffs.append(reg-reg[:,b,None])
        for signed in (False,True):
            def obj(keep):return sum(s.weight*envelope(d[keep].max(axis=0),s.feasible.index(s.reference),signed) for s,d in zip(pairs,diffs))
            h=obj(np.ones(len(R),bool));g,base,_=scores(L,U,p,rho,pairs,mask,prior,signed);require(abs(h-base)<f.TIE,'Objective mismatch')
            for i,j in np.argwhere(mask):
                ex=h-sum(pr[i,j,y]*obj(R[:,i,j]==y/2) for y in range(3));err=max(err,abs(ex-g[i,j]));require(abs(ex-g[i,j])<f.TIE,'Gain mismatch');checks+=1
    return dict(matrices=40,multi_budget_gain_checks=checks,max_gain_error=err)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,default=Path('results/step30/proposal_portfolio_v1'));ap.add_argument('--archive',type=Path);args=ap.parse_args();root=args.root.resolve();out=(root/args.output).resolve()
    require(f.sha(f.__file__)==PIN,'Factorial source mismatch');require(f.sha(root/'experiments/step30/replay_step30a_two_step.py')==TWO,'Two-step source mismatch')
    baseline=root/'results/step30/two_step_replay_v1';manifest=json.loads((baseline/'manifest.json').read_text());require(len(manifest)==6 and all(f.sha(baseline/k)==v for k,v in manifest.items()),'Baseline manifest mismatch')
    mods=f.setup(root,root/'experiments/step27/replay_step27b_allocator.py');old,m,cert,original,Pair=mods;synthetic=selftest(Pair);rr=[];tt=[];dd=[];dg=[];auc=[];stats={};short=args.action=='self-test'
    for e in m[-1]:
        for method in METHODS:
            diag=[];extra=Counter();acq=selector(method,original,diag,extra)
            r,t,d,s,N,nc=f.replay(e,'lattice_greedy',(old,m,cert,acq,Pair),short=short)
            for row in r+t+d:row['method']=method
            for row in t:
                if method!='lattice_greedy' and row['reason']=='lattice_directed':row['reason']=method
            for row in diag:row.update(episode=e['ep'],method=method)
            rr+=r;tt+=t;dd+=d;dg+=diag;stats.setdefault(method,Counter()).update(s);stats[method].update(extra)
            for policy in f.POLICIES:
                z=[x for x in r if x['policy']==policy];auc.append(dict(episode=e['ep'],method=method,policy=policy,**{k:float((sum(x[k] for x in z)-.5*(z[0][k]+z[-1][k]))/N) if N else z[0][k] for k in f.METRICS}))
        print(json.dumps(dict(episode=e['ep'],status='complete')),flush=True)
    parity={}
    if not short:
        for name,rows,keys in [('acquisition_trace',tt,('episode','sequence','allocation','probe','lower','upper')),('budget_decisions',dd,('episode','step','budget','policy','selected'))]:
            with (baseline/(name+'.csv')).open() as fp:oldrows=[r for r in csv.DictReader(fp) if r['method']=='lattice_greedy']
            newrows=[r for r in rows if r['method']=='lattice_greedy'];require([tuple(str(r[k]) for k in keys) for r in newrows]==[tuple(r[k] for k in keys) for r in oldrows],'Baseline replay mismatch '+name);parity[name]=len(newrows)
    macro=old.avg(auc,('method','policy'),f.METRICS);summary=dict(status='step30a_portfolio_self_test_passed' if short else 'step30a_portfolio_replay_complete',script_sha256=f.sha(__file__),factorial_sha256=PIN,two_step_sha256=TWO,baseline_manifest_sha256=f.sha(baseline/'manifest.json'),synthetic=synthetic,episodes=len(m[-1]),acquisition_runs=len(m[-1])*len(METHODS),logical_replay_calls=len(tt),budget_policy_rows=len(dd),stats=stats,baseline_parity=parity,macro_auc=macro,model_calls=0,scope='H9 retrospective development. Portfolio minimum of individual signed certificates over all nonreference feasible rows; clipped variant uses positive deficit. Same prior, anchors, logical cap, eligibility, proposal and deployment. Dense one-step exact score conditional on resolved ternary observation; fallback on zero gain; row-major ties. Baseline retains original tie rules. No claim of global optimality, downstream transfer or speed. No Step28 or Step26D access.')
    if not short:
        require(not out.exists(),'Output exists');out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'out';d.mkdir()
            for name,data in [('trajectories',rr),('acquisition_trace',tt),('budget_decisions',dd),('diagnostics',dg),('episode_auc',auc),('macro_auc',macro)]:old.save(d/(name+'.csv'),data)
            (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(d/'manifest.json').write_text(json.dumps({p.name:f.sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');d.rename(out)
        if args.archive:
            arc=args.archive.expanduser().resolve();require(not arc.exists(),'Archive exists');arc.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.iterdir()):z.write(p,p.name)
            with zipfile.ZipFile(arc) as z:require(z.testzip() is None,'Archive CRC failure')
            summary.update(archive=str(arc),archive_sha256=f.sha(arc))
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
