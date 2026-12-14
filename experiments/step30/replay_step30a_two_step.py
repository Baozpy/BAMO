#!/usr/bin/env python3
"""Step30A.2: exact two-step adaptive fixed-pair lattice lookahead on H9.
Only the first action is reserved, then replan on actual revealed evidence.
No oracle access in selector; no model calls; no Step28 or Step26D access.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, sys, tempfile, time, zipfile
from collections import Counter
from pathlib import Path
import numpy as np

PIN='b993d7e219d38bc13932c6f9813e135649c95c5455b64159e06560b13339a59d'
LEVELS=np.array([0.,.5,1.]); EPS=1e-8; TIE=1e-10
METHODS=('lattice_greedy','lattice_two_step')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(c,m):
    if not c:raise ValueError(m)

def load_base(root):
    path=root/'experiments/step30/replay_step30a_lattice_allocator.py'
    require(sha(path)==PIN,'Step30A.1 source hash mismatch')
    sys.path.insert(0,str(path.parent));import replay_step30a_lattice_allocator as base
    require(Path(base.__file__).resolve()==path.resolve(),'Unexpected base module')
    return base

def batch_bound(L,U,p,rho,a,b):
    # Fixed-pair specialization of the pinned lattice certificate, batched over states.
    if a==b:return np.zeros(len(L))
    n,q=L.shape[1:];alpha=1-rho
    A=L-U[:,b:b+1,:];H=U-U[:,b:b+1,:]
    def project(x):return alpha*(x@p)[...,None]+rho*x
    witness=project(A).max(axis=-1);witness[:,b]=0.
    top=witness.argmax(axis=1);kb=witness.max(axis=1);other=witness.copy();other[np.arange(len(L)),top]=-np.inf
    K=np.broadcast_to(kb[:,None],witness.shape).copy();K[np.arange(len(L)),top]=np.maximum(0.,other.max(axis=1))
    corr=np.full_like(L,-np.inf);amin=A.max(axis=-1)
    for t in (-1.,-.5,0.,.5,1.):
        proj=project(np.minimum(H,t));den=np.maximum(K,proj.max(axis=-1))
        corr=np.maximum(corr,np.where((amin<=t)[...,None],proj-den[...,None],-np.inf))
    corr[:,b,:]=-kb[:,None];corr[:,a,:]=-np.inf
    return np.maximum(-kb,(project(U[:,b,:]-L[:,a,:])+corr.max(axis=1)).max(axis=1))

def active_pairs(L,U,p,rho,pairs,mask,base):
    active=[];eligible=np.zeros_like(mask);J=0.
    for s in pairs:
        f=np.asarray(s.feasible,int);a,b=s.feasible.index(s.proposal),s.feasible.index(s.reference)
        if s.weight<=0 or a==b:continue
        d=float(base.lattice_certificate(L[f],U[f],p,rho,b)[a]);J+=s.weight*max(0.,d+EPS)
        if d<=-EPS:continue
        active.append((f,a,b,s.weight));eligible[f]|=mask[f]
    return active,eligible,J

def objectives(L,U,p,rho,active,states):
    # Each state is a tuple of at most two (row,task,value) updates.
    out=np.zeros(len(states));kernels=0;local_states=0
    for f,a,b,w in active:
        ix={int(i):j for j,i in enumerate(f)};groups={};inverse=[]
        for st in states:
            local=tuple((ix[i],j,y) for i,j,y in st if i in ix)
            if local not in groups:groups[local]=len(groups)
            inverse.append(groups[local])
        unique=list(groups);values=np.empty(len(unique));local_states+=len(unique)
        for start in range(0,len(unique),256):
            chunk=unique[start:start+256];l=np.repeat(L[f][None,:,:],len(chunk),axis=0);u=np.repeat(U[f][None,:,:],len(chunk),axis=0)
            for k,st in enumerate(chunk):
                for i,j,y in st:l[k,i,j]=u[k,i,j]=y
            values[start:start+len(chunk)]=np.maximum(0.,batch_bound(l,u,p,rho,a,b)+EPS);kernels+=1
        out+=w*values[np.asarray(inverse)]
    return out,dict(batched_kernel_calls=kernels,local_state_evaluations=local_states)

def choose(L,U,p,rho,pairs,mask,prior,remaining,base):
    # Hypothetical outcomes are independent under the fixed mean-preserving prior.
    # Proposal, reference, feasible sets, weights and prior remain frozen for both steps.
    one=base.lattice_acquisition(L,U,p,rho,pairs,mask,prior)
    cell=one['cell'];active,eligible,J=active_pairs(L,U,p,rho,pairs,mask,base)
    require(np.array_equal(eligible,one['eligible']) and abs(J-one['objective'])<=TIE,'Active objective mismatch')
    cells=list(map(tuple,np.argwhere(eligible)));m=len(cells)
    result=dict(cell=cell,greedy_cell=cell,first_gain=None,greedy_first_gain=None,horizon_gain=None,greedy_horizon_gain=None,horizon=0,eligible_count=m,stats={})
    if cell is None:return result
    first=np.array([one['gain'][c] for c in cells]);cert=np.array([one['cert_gain'][c] for c in cells]);gi=cells.index(cell)
    result.update(first_gain=float(first[gi]),greedy_first_gain=float(first[gi]),horizon_gain=float(first[gi]),greedy_horizon_gain=float(first[gi]),horizon=1)
    if remaining<2 or m<2:return result
    prob=np.array([base.probabilities(prior)[c] for c in cells]);single=[((i,j,float(y)),) for i,j in cells for y in LEVELS]
    states=list(single);indices=[]
    for x,z in itertools.combinations(range(m),2):
        start=len(states);indices.append((x,z,start));states.extend((sx+sz) for sx in single[3*x:3*x+3] for sz in single[3*z:3*z+3])
    values,stats=objectives(L,U,p,rho,active,states);j1=values[:3*m].reshape(m,3)
    require(np.allclose(J-(j1*prob).sum(axis=1),first,rtol=0,atol=TIE),'One-step objective mismatch')
    # conditional optimal second query for each first outcome; second is distinct.
    second=np.full((m,3),np.inf)
    for x,z,start in indices:
        j2=values[start:start+9].reshape(3,3)
        require(np.all(j2<=j1[x,:,None]+TIE) and np.all(j2<=j1[z,None,:]+TIE),'Nonmonotone hypothetical objective')
        second[x]=np.minimum(second[x],j2@prob[z]);second[z]=np.minimum(second[z],prob[x]@j2)
    gains=J-(second*prob).sum(axis=1)
    require(np.all(gains>=first-TIE),'Two-step gain below one-step gain')
    ids=np.flatnonzero(gains>=gains.max()-TIE);ids=ids[first[ids]>=first[ids].max()-TIE];ids=ids[cert[ids]>=cert[ids].max()-TIE];idx=int(ids[0])
    result.update(cell=cells[idx],first_gain=float(first[idx]),horizon_gain=float(gains[idx]),greedy_horizon_gain=float(gains[gi]),horizon=2,stats=dict(stats,global_hypothetical_states=len(states)))
    return result

def synthetic(base,Pair):
    rng=np.random.default_rng(20261211);checks=0;maxerr=0.;horizon_checks=0
    for k in range(60):
        n=3;q=2+k%2;X=rng.integers(0,3,size=(n,q))/2;Y=rng.integers(0,3,size=(n,q))/2;L=np.minimum(X,Y);U=np.maximum(X,Y)
        L.flat[:2]=0;U.flat[:2]=1;mask=(L==0)&(U==1);p=rng.random(q);p/=p.sum();rho=(0.,.25,.5,.75,1.)[k%5];prior=rng.random(L.shape)
        W=(1-rho)*p[None,:]+rho*np.eye(q)
        R=np.array(list(itertools.product(*[np.arange(int(l*2),int(u*2)+1)/2 for l,u in zip(L.flat,U.flat)]))).reshape(-1,n,q)
        vals=R@W.T;reg=(vals.max(axis=1,keepdims=True)-vals).max(axis=-1)
        for a,b in itertools.permutations(range(n),2):
            d=batch_bound(L[None],U[None],p,rho,a,b)[0];ex=(reg[:,a]-reg[:,b]).max();maxerr=max(maxerr,abs(d-ex));require(abs(d-ex)<=TIE,'Batch certificate oracle mismatch');checks+=1
        pairs=(Pair(tuple(range(n)),0,1,1.),);g=choose(L,U,p,rho,pairs,mask,prior,2,base)
        if g['horizon']!=2:continue
        diff=reg[:,0]-reg[:,1];J=max(0.,diff.max()+EPS);cells=list(map(tuple,np.argwhere(mask)));prob={c:base.probabilities(prior)[c] for c in cells}
        def obj(m):return max(0.,float(diff[m].max())+EPS)
        expected={}
        for x in cells:
            future=0.
            for i,y in enumerate(LEVELS):
                m=R[:,x[0],x[1]]==y
                future+=prob[x][i]*min(sum(prob[z][j]*obj(m&(R[:,z[0],z[1]]==v)) for j,v in enumerate(LEVELS)) for z in cells if z!=x)
            expected[x]=J-future
        require(abs(g['horizon_gain']-max(expected.values()))<=TIE and abs(expected[g['cell']]-max(expected.values()))<=TIE and abs(g['greedy_horizon_gain']-expected[g['greedy_cell']])<=TIE,'Two-step full-completion oracle mismatch');horizon_checks+=1
    return dict(matrices=60,certificate_checks=checks,exact_two_step_oracle_checks=horizon_checks,max_certificate_error=maxerr)

def replay(e,method,modules,base,short=False):
    old,m,cert,acquire,Pair=modules;A,continuous,reg,*_=m;al,N,nc=old.make(e,base.RHO,A)
    if short:N=min(N,2);al.max_calls=nc+N
    truth=[]
    for f,b in zip(al.feasible,al.references):
        f=np.asarray(f);bi=int(np.flatnonzero(f==b)[0]);L,U=e['L'][f],e['H'][f];truth.append((reg(e['M'][f],e['p'],base.RHO),cert(L,U,e['p'],base.RHO,bi),continuous(L,U,e['p'],base.RHO,bi)))
    meta=dict(episode=e['ep'],method=method);trace=[];rr=[];detail=[];stats=Counter();elapsed=0.
    def settle(req,reason,g=None):
        ij=(req.row,req.task);lo,hi=e['L'][ij],e['H'][ij];al.observe(req,lo,hi,status='scored');g=g or {}
        trace.append(dict(meta,sequence=req.sequence,phase=req.phase,reason=reason,allocation=req.allocation,probe=e['Q'][req.task],lower=float(lo),upper=float(hi),expected_reduction=g.get('greedy_first_gain') if method=='lattice_greedy' else g.get('first_gain'),horizon_optimal_gain=g.get('horizon_gain'),greedy_horizon_gain=g.get('greedy_horizon_gain'),horizon=g.get('horizon',0),eligible_count=g.get('eligible_count',0),horizon_choice_differs=g.get('cell')!=g.get('greedy_cell')))
    for _ in range(nc):
        req=al.next_request();require(e['cal'][req.row,req.task],'Anchor mismatch');settle(req,'paid_singleton')
    for k in range(N+1):
        v=al.view();rows,checks=base.evaluate(e,v,truth,cert,continuous,reg,meta,k,detail);stats.update(checks)
        for row in rows:row.update(total_calls=nc+k,additional_fraction=k/max(1,N),selection_seconds=elapsed)
        rr.extend(rows)
        if k==N:break
        t=time.perf_counter();pairs=tuple(Pair(tuple(p.feasible),p.proposal,p.reference,p.weight) for p in v.pairs)
        # For baseline also audit its counterfactual horizon choice, but reserve only greedy.
        g=choose(v.lower,v.upper,v.p,v.rho,pairs,v.eligible,v.prior,v.calls_remaining,base)
        stats.update(g['stats']);stats['two_step_checkpoints']+=int(g['horizon']==2);stats['strict_horizon_advantage']+=int(g['horizon']==2 and g['horizon_gain']>g['greedy_horizon_gain']+TIE);stats['horizon_choice_differs']+=int(g['cell']!=g['greedy_cell'])
        cell=g['greedy_cell'] if method=='lattice_greedy' else g['cell']
        if cell is None:cell=al._explore(v.eligible);reason='coverage_exploration';stats['fallback_calls']+=1
        else:reason=method;stats['directed_calls']+=1
        req=al.next_request(lambda _:cell);elapsed+=time.perf_counter()-t;require(req is not None and v.eligible[req.row,req.task],'Ineligible request')
        settle(req,reason,g)
    require(al.calls_used==nc+N and len({(x['allocation'],x['probe']) for x in trace})==nc+N and al.next_request() is None,'Call accounting failure')
    return rr,trace,detail,stats,N,nc

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--legacy-replay',type=Path,default=Path('experiments/step27/replay_step27b_allocator.py'));ap.add_argument('--baseline',type=Path,default=Path('results/step30/lattice_factorial_replay_v1'));ap.add_argument('--output',type=Path,default=Path('results/step30/two_step_replay_v1'));ap.add_argument('--archive',type=Path);args=ap.parse_args();root=args.root.resolve();base=load_base(root);modules=base.setup(root,(root/args.legacy_replay).resolve());old,m,*_=modules
    synthetic_result=synthetic(base,modules[-1]);rr=[];tt=[];dd=[];auc=[];inventory=[];stats=Counter()
    for e in m[-1]:
        for method in METHODS:
            r,t,d,s,N,nc=replay(e,method,modules,base,short=args.action=='self-test');rr+=r;tt+=t;dd+=d;stats.update(s);inventory.append(dict(episode=e['ep'],method=method,anchors=nc,additional=N,**s))
            for policy in base.POLICIES:
                z=[x for x in r if x['policy']==policy];auc.append(dict(episode=e['ep'],method=method,policy=policy,**{k:float((sum(x[k] for x in z)-.5*(z[0][k]+z[-1][k]))/N) if N else z[0][k] for k in base.METRICS}))
        print(json.dumps(dict(episode=e['ep'],status='complete',methods=len(METHODS))),flush=True)
    if args.action=='run':
        b=root/args.baseline;manifest=json.loads((b/'manifest.json').read_text());require(all(sha(b/k)==v for k,v in manifest.items()),'Baseline manifest mismatch');require(json.loads((b/'summary.json').read_text())['script_sha256']==PIN,'Baseline source mismatch')
        for name,data,keys in [('acquisition_trace',tt,('episode','sequence','allocation','probe','lower','upper')),('budget_decisions',dd,('episode','step','policy','budget','selected'))]:
            with (b/(name+'.csv')).open() as f:prev=[tuple(x[k] for k in keys) for x in csv.DictReader(f) if x['method']=='lattice_greedy']
            cur=[tuple(str(x[k]) for k in keys) for x in data if x['method']=='lattice_greedy'];require(cur==prev,'Greedy baseline mismatch: '+name);stats['baseline_'+name+'_matches']=len(cur)
    macro=old.avg(auc,('method','policy'),base.METRICS);summary=dict(status='step30a_two_step_replay_complete' if args.action=='run' else 'step30a_two_step_self_test_passed',protocol='bamo-step30a-two-step-v1',script_sha256=sha(__file__),factorial_source_sha256=PIN,synthetic=synthetic_result,episodes=len(m[-1]),acquisition_runs=len(inventory),logical_replay_calls=len(tt),budget_policy_rows=len(dd),stats=dict(stats),inventory=inventory,macro_auc=macro,model_calls=0,scope='H9 retrospective development. Exact adaptive two-step fixed-pair objective under independent ternary hypothetical outcomes, frozen prior/proposal/reference; reserve first only, replan after actual observation. Same active-pair eligibility and coverage fallback as lattice greedy. Conditional on resolved observation; partial real labels retained. Baseline timing includes horizon diagnostic, not a speed comparison. No claim of global optimality, downstream safety or population gain.')
    if args.action=='run':
        out=(root/args.output).resolve();require(not out.exists(),'Output exists; preserve original');out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'out';d.mkdir()
            for name,data in [('trajectories',rr),('acquisition_trace',tt),('budget_decisions',dd),('episode_auc',auc),('macro_auc',macro)]:old.save(d/(name+'.csv'),data)
            (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(d/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');d.rename(out)
        if args.archive:
            arc=args.archive.expanduser().resolve();require(not arc.exists(),'Archive exists');arc.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.iterdir()):z.write(p,p.name)
            with zipfile.ZipFile(arc) as z:require(z.testzip() is None,'Archive CRC failure')
            summary.update(archive=str(arc),archive_sha256=sha(arc))
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
