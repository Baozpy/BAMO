#!/usr/bin/env python3
"""H9 development-only deployment comparison on locked common evidence traces."""
import argparse,csv,hashlib,importlib.util,json,sys,tempfile,zipfile,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
PIN='3807851df2bd58ce88387e6f1b02ddb4c6c83ddf7811bff08298225a9fb4cd25'
RHO=.5; EPS=1e-8; TIE=1e-10
METRICS=('excess_mid','improvement_mid','improvement_lower','memory_bytes','certified_weight','worse_mid_weight','byte_delta_to_bamo','exact_byte_match','evidence_calls')
STATIC=('fixed_reference','max_bytes','max_coverage_quality')
MATCHED=('max_bytes','max_coverage_quality','singleton_nominal','singleton_robust','updated_nominal','updated_robust','context_ridge_robust','minimax_box')
def require(c,m):
    if not c:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    s=importlib.util.spec_from_file_location('step30b_legacy',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def features(A,t):
    return [np.array([[float(a[j]==s and a[i]==u) for i in range(len(a)) if i!=j for s in 'DLM' for u in 'LM'] for a in A]) for j in t]
def ridge(anchor,L,U,seen,X,cal):
    P=anchor.copy()
    for j,x in enumerate(X):
        use=seen[:,j]&~cal[:,j];xx=x[use];y=((L+U)/2-anchor)[use,j]
        if len(y) and x.shape[1]:P[:,j]+=x@np.linalg.solve(xx.T@xx+np.eye(x.shape[1]),xx.T@y)
    return np.clip(P,L,U)
def upper_regret(L,U,p,rho):
    d=U[None,:,:]-L[:,None,:];i=np.arange(len(L));d[i,i,:]=0
    return ((1-rho)*(d@p)+rho*d.max(axis=2)).max(axis=1)
def synthetic():
    rng=np.random.default_rng(20261209);err=0
    for _ in range(80):
        L=rng.integers(0,2,(3,3)).astype(float);U=np.maximum(L,rng.integers(0,2,(3,3)));p=rng.random(3);p/=p.sum();rho=rng.random();z=np.argwhere(L<U);R=[];W=(1-rho)*p[None,:]+rho*np.eye(3)
        for y in itertools.product((0.,1.),repeat=len(z)):
            r=L.copy();r[tuple(z.T)]=y;V=r@W.T;R.append((V.max(axis=0)-V).max(axis=1))
        a=np.max(R,axis=0);b=upper_regret(L,U,p,rho);err=max(err,float(np.max(abs(a-b))));require(np.allclose(a,b,rtol=0,atol=TIE),'Box regret oracle mismatch')
    A=['DD','DL','DM','LD','LL','LM','MD','ML','MM'];X=features(A,[0,1]);P=np.full((9,2),.5);L=np.zeros_like(P);U=np.ones_like(P);seen=np.zeros_like(P,bool);cal=seen.copy();require(np.array_equal(ridge(P,L,U,seen,X,cal),P),'No-data ridge mismatch');L[4,0]=U[4,0]=1;seen[4,0]=True;z=ridge(P,L,U,seen,X,cal);require(z[4,0]==1 and np.array_equal(z[:,1],P[:,1]),'Ridge override/task isolation')
    return dict(box_oracle_checks=240,max_error=err,context_predict_checks=2)
def choose(v,d,anchor,P,ref,reg,cap):
    f=np.array(d.feasible);b=d.reference;bi=d.feasible.index(b);c=v.costs;A=v.arms;allowed=np.flatnonzero(c[f]<=cap);require(len(allowed)>0,'Empty budget')
    ra=reg(anchor[f],v.p,v.rho);rp=reg(v.prior[f],v.p,v.rho);rr=reg(P[f],v.p,v.rho);u=upper_regret(v.lower[f],v.upper[f],v.p,v.rho);cert=ref(v.lower[f],v.upper[f],v.p,v.rho,bi)
    def pick(score):
        t=allowed[score[allowed]<=score[allowed].min()+TIE];return int(f[bi if bi in t else min(t,key=lambda i:(int(c[f[i]]),A[f[i]]))])
    fill=int(min(f[allowed],key=lambda i:(-int(c[i]),-sum(s!='D' for s in A[i]),-A[i].count('M'),A[i])))
    cov=int(min(f[allowed],key=lambda i:(-sum(s!='D' for s in A[i]),-A[i].count('M'),int(c[i]),A[i])))
    valid=allowed[cert[allowed]<=-EPS];gated=b
    if len(valid):
        tied=valid[rr[valid]<=rr[valid].min()+TIE];gated=int(f[min(tied,key=lambda i:(float(cert[i]),int(c[f[i]]),A[f[i]]))])
    return dict(fixed_reference=b,max_bytes=fill,max_coverage_quality=cov,singleton_nominal=pick(-anchor[f]@v.p),singleton_robust=pick(ra),updated_nominal=pick(-v.prior[f]@v.p),updated_robust=pick(rp),context_ridge_robust=pick(rr),context_ridge_gate=gated,minimax_box=pick(u),bamo_gate=d.selected),cert

def replay(e,m,old,trace,logged,decisions,short):
    A,ref,reg,*_=m;al,N,nc=old.make(e,RHO,A)
    if short:N=min(N,2);al.max_calls=nc+N
    X=features(e['A'],e['target_ids']);actual=[];rows=[];cursor=0;parity=0
    truth=[(reg(e['M'][list(f)],e['p'],RHO),ref(e['L'][list(f)],e['H'][list(f)],e['p'],RHO,f.index(b))) for f,b in zip(al.feasible,al.references)]
    def settle(req):
        nonlocal cursor
        x=logged[cursor];i,j=req.row,req.task;lo,hi=e['L'][i,j],e['H'][i,j];require((req.sequence,req.phase,req.allocation,e['Q'][j],lo,hi)==(int(x['sequence']),x['phase'],x['allocation'],x['probe'],float(x['lower']),float(x['upper'])),'Trace mismatch');al.observe(req,lo,hi);actual.append(dict(episode=e['ep'],trace=trace,sequence=req.sequence,phase=req.phase,allocation=req.allocation,probe=e['Q'][j],lower=float(lo),upper=float(hi)));cursor+=1
    for _ in range(nc):settle(al.next_request())
    anchor=al.view().prior.copy()
    for step in range(N+1):
        v=al.view();P=ridge(anchor,v.lower,v.upper,v.attempted,X,e['cal'])
        for d,(r,up) in zip(v.decisions,truth):
            f=list(d.feasible);b=d.reference;bi=f.index(b);bc=int(v.costs[d.selected]);base,cert=choose(v,d,anchor,P,ref,reg,d.budget);matched,_=choose(v,d,anchor,P,ref,reg,bc)
            require(base['updated_robust']==d.proposal,'Original ungated parity');require(v.arms[d.selected]==decisions[(step,d.budget)],'Original gate parity');parity+=1
            for setting,opts,cap in [('same_cap',base,d.budget),('bamo_realized_cap',{k:matched[k] for k in MATCHED},bc)]:
                for name,s in opts.items():
                    si=f.index(s);cost=int(v.costs[s]);require(cost<=cap,'Budget violation');bound=float(cert[si]);diff=float(r[si]-r[bi]);
                    if name in ('bamo_gate','context_ridge_gate') and s!=b:require(bound<=-EPS and up[si]<=bound+EPS,'Gate violation')
                    calls=0 if name in STATIC else nc if name.startswith('singleton_') else nc+step
                    rows.append(dict(episode=e['ep'],trace=trace,step=step,additional_fraction=step/max(1,N),budget=d.budget,weight=d.weight,setting=setting,policy=name,selected=v.arms[s],reference=v.arms[b],cap=cap,bamo_bytes=bc,bound=bound,excess_mid=float(r[si]-r.min()),improvement_mid=-diff,improvement_lower=float(-up[si]),memory_bytes=cost,certified_weight=float(s!=b and bound<=-EPS),worse_mid_weight=float(diff>EPS),byte_delta_to_bamo=cost-bc,exact_byte_match=float(cost==bc),evidence_calls=calls))
        if step==N:break
        x=logged[cursor];cell=(e['A'].index(x['allocation']),e['Q'].index(x['probe']));require(v.eligible[cell],'Ineligible logged cell');settle(al.next_request(lambda _:cell))
    require(al.calls_used==nc+N and len({(r['allocation'],r['probe']) for r in actual})==nc+N,'Accounting mismatch');return rows,actual,parity

def aggregate(rows):
    g=defaultdict(list)
    for r in rows:g[(r['episode'],r['trace'],r['setting'],r['policy'],r['step'])].append(r)
    step=[dict(zip(('episode','trace','setting','policy','step'),k),**{m:sum(r['weight']*r[m] for r in a) for m in METRICS}) for k,a in sorted(g.items())];g=defaultdict(list)
    for r in step:g[tuple(r[k] for k in ('episode','trace','setting','policy'))].append(r)
    auc=[]
    for k,a in sorted(g.items()):
        N=len(a)-1;auc.append(dict(zip(('episode','trace','setting','policy'),k),**{m:(sum(r[m] for r in a)-.5*(a[0][m]+a[-1][m]))/N if N else a[0][m] for m in METRICS}))
    g=defaultdict(list)
    for r in auc:g[tuple(r[k] for k in ('trace','setting','policy'))].append(r)
    return step,auc,[dict(zip(('trace','setting','policy'),k),**{m:float(np.mean([r[m] for r in a])) for m in METRICS}) for k,a in sorted(g.items())]
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--legacy-replay',type=Path,default=Path('experiments/step27/replay_step27b_allocator.py'));ap.add_argument('--output',type=Path,default=Path('results/step30/strong_baselines_v1'));ap.add_argument('--archive',type=Path);args=ap.parse_args();root=args.root.resolve();legacy=root/args.legacy_replay;require(sha(legacy)==PIN,'Legacy pin mismatch');old=load(legacy);m=old.setup(root);syn=synthetic();rows=[];tt=[];parity=0;short=args.action=='self-test'
    d=root/'results/step30/lattice_factorial_replay_v1';manifest=json.loads((d/'manifest.json').read_text());require(set(manifest)=={'acquisition_trace.csv','budget_decisions.csv','episode_auc.csv','macro_auc.csv','summary.json','trajectories.csv'},'Unexpected baseline manifest');require(all(sha(d/k)==v for k,v in manifest.items()),'Baseline manifest failure');s=json.loads((d/'summary.json').read_text());require(s['status']=='step30a_lattice_factorial_replay_complete' and s['script_sha256']=='b993d7e219d38bc13932c6f9813e135649c95c5455b64159e06560b13339a59d','Baseline pin mismatch');logs=list(csv.DictReader((d/'acquisition_trace.csv').open()));dec=list(csv.DictReader((d/'budget_decisions.csv').open()))
    for e in m[-1]:
        for t in ('continuous_greedy','exploration_only'):
            lg=[x for x in logs if x['episode']==e['ep'] and x['method']==t];ds={(int(x['step']),int(x['budget'])):x['selected'] for x in dec if x['episode']==e['ep'] and x['method']==t and x['policy']=='continuous_gate'};r,trace,n=replay(e,m,old,t,lg,ds,short);rows+=r;tt+=trace;parity+=n
        print(json.dumps(dict(episode=e['ep'],status='complete')),flush=True)
    step,auc,macro=aggregate(rows);summary=dict(status='step30b_self_test_passed' if short else 'step30b_strong_baselines_complete',script_sha256=sha(__file__),legacy_sha256=PIN,baseline_manifest_sha256=sha(d/'manifest.json'),synthetic=syn,episodes=len(m[-1]),traces=10,logical_replay_calls=len(tt),budget_policy_rows=len(rows),baseline_gate_matches=parity,macro_auc=macro,model_calls=0,scope='H9 retrospective development; replay locked revealed traces, not new independent acquisition policies. Static baselines use zero evidence; singleton baselines use paid anchors only; adaptive baselines share revealed evidence. Context ridge per-task, lambda=1, fixed anchor offset, target-quality x non-target quality features, revealed midpoint targets only. Same-cap primary; BAMO-realized cap diagnostic conditions on BAMO action, same original comparator set, not independently deployable and not necessarily exact equal bytes. Gate labels for ungated baselines are diagnostics only. No inference, no Step28 or Step26D access, no downstream or speed claims.')
    if not short:
        out=root/args.output;require(not out.exists(),'Output exists');out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'out';d.mkdir()
            for n,data in [('budget_decisions',rows),('acquisition_trace',tt),('trajectories',step),('episode_auc',auc),('macro_auc',macro)]:old.save(d/(n+'.csv'),data)
            (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(d/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');d.rename(out)
        if args.archive:
            arc=args.archive.expanduser();require(not arc.exists(),'Archive exists');arc.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.iterdir()):z.write(p,p.name)
            with zipfile.ZipFile(arc) as z:require(z.testzip() is None,'CRC failure')
            summary.update(archive=str(arc),archive_sha256=sha(arc))
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
