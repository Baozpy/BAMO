#!/usr/bin/env python3
"""Step27B: H9 development-only matched logical-call replay. No inference.
Run from repo root with PYTHONPATH=. ; self-test exercises real pinned H9 inputs.
Full oracle is used only by evaluator and to reveal a reserved cell.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys, tempfile, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

PINS = {
 'bamo/policies/budget_allocator.py':'82d0f4d93163f1ac3955d5a8ca20159bb4697ea6fd9c1b5eaea35585f165d39d',
 'bamo/policies/utility_proposal.py':'c3a3ed6a63cfcff9242468778cf3481ff36ae4cce3130de86acb2bc2f0166871',
 'bamo/policies/counterfactual_acquisition.py':'252e19b3faf7ed21af354e14aff8ce35ab3e201ff6f15f6a7619786ca30b99bb',
 'bamo/policies/reference_certificate.py':'f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4',
 'experiments/memgallery/h11/replay_h11_certificate_acquisition.py':'49f3cf23391cf2353d1f266df3b6e8c8b9305f55710ef94386f02b47d74c7d27',
 'experiments/memgallery/h11/replay_h11c_coupled_acquisition.py':'33308b94408e5318d4e23749ad7f9a8cc09353227b27c4663086546b2ef2d203',
 'experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py':'881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31',
}
METHODS=('random','active_witness','coupled_expected_shared','reference_directed')
METRICS=('regret_mid','excess_mid','improvement_mid','improvement_lower','certified_weight','fallback_weight','memory_bytes','excess_upper','worse_mid_weight')
EPS=1e-8

def require(c,msg):
    if not c: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    s=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def setup(root):
    for p,h in PINS.items(): require(sha(root/p)==h,'Pinned source mismatch: '+p)
    sys.path.insert(0,str(root))
    from bamo.policies.budget_allocator import BudgetAllocator
    from bamo.policies.reference_certificate import reference_relative_certificate
    from bamo.policies.utility_proposal import predicted_robust_regret
    a,c,s=[load(root/p) for p in list(PINS)[4:]]
    eps=a.load_episodes(root)
    meta=defaultdict(dict)
    with (root/'results/memgallery/h9_full_allocation_matrix_audit_v1/all_cells.csv').open() as f:
        for r in csv.DictReader(f):
            d=meta[r['episode_alias']];d[r['allocation']]=int(r['memory_bytes'])
    for e in eps:
        e['cost']=np.array([meta[e['ep']][arm] for arm in e['A']],dtype=int)
        e['budgets']=np.unique(e['cost']);e['target_ids']=np.array([int(z.split('__')[-2][1:])-1 for z in e['Q']],dtype=int)
        require(np.array_equal(np.searchsorted(e['cost'],e['budgets'],side='right'),e['ends']),'Budget mismatch')
    return BudgetAllocator,reference_relative_certificate,predicted_robust_regret,a,c,s,eps

def make(e,rho,A):
    eligible=np.arange(len(e['A']))<max(k for k,w in zip(e['ends'],e['w']) if w>0)
    N=int((~e['cal'] & eligible[:,None]).sum()); nc=int(e['cal'].sum())
    al=A(e['A'],e['cost'],e['budgets'],e['target_ids'],nc+N,weights=e['w'],p=e['p'],rho=rho)
    require(set(al.anchors)==set(map(tuple,np.argwhere(e['cal']))),'Anchor mismatch')
    return al,N,nc

def selector(method,a,c,ends,w,prior,rng):
    # Closure contains only metadata and the paid anchor prior; never full oracle.
    if method=='random':
        def pick(v):
            ij=np.argwhere(v.eligible);return tuple(ij[rng.integers(len(ij))])
    elif method=='active_witness':
        def pick(v): return a.witness(v.lower,v.upper,v.p,v.rho,ends,w,v.eligible)
    elif method=='coupled_expected_shared':
        def pick(v): return c.expected(v.lower,v.upper,v.p,v.rho,ends,w,v.eligible,prior)[0]
    else: return None
    return pick

def oracle(e,rho,refs,ref,reg,solver):
    out=[]
    for k,b in zip(e['ends'],refs):
        L,U=e['L'][:k],e['H'][:k];r=reg(e['M'][:k],e['p'],rho)
        d=ref(L,U,e['p'],rho,b)
        lower=np.array([-ref(L,U,e['p'],rho,i)[b] for i in range(k)])
        C,_=solver.solve(L,U,e['p'],rho)
        require(np.all(lower<=r-r[b]+EPS) and np.all(r-r[b]<=d+EPS),'Full interval contrast failure')
        out.append((r,d,lower,C))
    return out

def evaluation(e,v,truth,meta,step,details):
    # Does not feed back any result to allocator or selector.
    rows=[]
    for policy in ('certified','ungated','fixed_reference'):
        vals=[]
        for i,(d,(r,upper,lower,C)) in enumerate(zip(v.decisions,truth)):
            b=d.reference; s={'certified':d.selected,'ungated':d.proposal,'fixed_reference':b}[policy]
            diff=float(r[s]-r[b]); iscert=s!=b and policy=='certified'
            if iscert:
                require(upper[s]<=d.selected_bound+EPS and d.selected_bound<=-1e-8 and diff<=EPS,'Support safety violation')
            bound=d.selected_bound if policy=='certified' else d.proposal_bound if policy=='ungated' else 0.
            # Report certified coverage only when chosen challenger satisfies the actual gate.
            cert=float(s!=b and bound<=-1e-8)
            row=dict(meta,step=step,policy=policy,budget=d.budget,weight=d.weight,reference=e['A'][b],proposal=e['A'][d.proposal],selected=e['A'][s],selected_bound=bound,regret_mid=float(r[s]),excess_mid=float(r[s]-r.min()),improvement_mid=-diff,improvement_lower=float(-upper[s]),certified_weight=cert,fallback_weight=float(s==b),memory_bytes=int(e['cost'][s]),excess_upper=float(C[s]),worse_mid_weight=float(diff>EPS))
            vals.append(row)
            if details is not None:details.append(row)
        rows.append(dict(meta,step=step,policy=policy,**{m:float(sum(x['weight']*x[m] for x in vals)) for m in METRICS},terminal_regret_mid=vals[-1]['regret_mid'],terminal_certified=vals[-1]['certified_weight'],terminal_selected=vals[-1]['selected']))
    return rows

def replay(e,rho,method,seed,modules,short=False):
    A,ref,reg,a,c,s,_=modules;al,N,nc=make(e,rho,A)
    if short: N=min(2,N);al.max_calls=nc+N
    rr=[];trace=[];detail=[];policy_sec=0.;select_sec=0.
    meta=dict(episode=e['ep'],rho=rho,method=method,seed=seed)
    for _ in range(nc):
        req=al.next_request();ij=(req.row,req.task);require(e['cal'][ij],'Nonanchor in calibration')
        al.observe(req,e['L'][ij],e['H'][ij]);trace.append(dict(meta,sequence=req.sequence,phase=req.phase,reason=req.reason,allocation=req.allocation,probe=e['Q'][req.task],lower=float(e['L'][ij]),upper=float(e['H'][ij]),expected_reduction=req.expected_reduction))
    L,U,seen=al.evidence();require(np.array_equal(seen,e['cal']),'Calibration coverage mismatch')
    from bamo.policies.utility_proposal import singleton_anchor_bounds,anchor_predictions
    l,u=singleton_anchor_bounds(al.arms,al.targets,L,U);prior=anchor_predictions(al.arms,al.targets,L,U,l,u)
    require(np.array_equal(prior,e['prior']),'Historical prior mismatch')
    pick=selector(method,a,c,e['ends'].copy(),e['w'].copy(),prior.copy(),np.random.default_rng(seed))
    truth=oracle(e,rho,al.references,ref,reg,s)
    for step in range(N+1):
        t=time.perf_counter();v=al.view();policy_sec+=time.perf_counter()-t
        rows=evaluation(e,v,truth,meta,step,detail)
        for r in rows:r.update(total_calls=nc+step,additional_fraction=step/max(1,N),policy_view_seconds=policy_sec,selection_seconds=select_sec)
        rr.extend(rows)
        if step==N:break
        t=time.perf_counter();req=al.next_request(pick);select_sec+=time.perf_counter()-t
        require(req is not None and req.phase=='adaptive' and v.eligible[req.row,req.task],'Invalid reserved cell')
        ij=(req.row,req.task);al.observe(req,e['L'][ij],e['H'][ij]);trace.append(dict(meta,sequence=req.sequence,phase=req.phase,reason=req.reason,allocation=req.allocation,probe=e['Q'][req.task],lower=float(e['L'][ij]),upper=float(e['H'][ij]),expected_reduction=req.expected_reduction))
    require(al.calls_used==nc+N and len({(x['allocation'],x['probe']) for x in trace})==nc+N,'Call accounting failure')
    if not short:require(al.next_request(pick) is None,'Cap not enforced')
    return rr,trace,detail,N,nc

def avg(rows,keys,metrics):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{m:float(np.mean([r[m] for r in v])) for m in metrics}) for k,v in sorted(g.items())]
def save(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(root,out,modules,rhos):
    require(not out.exists(),'Output exists; preserve archive')
    rr=[];tt=[];dd=[];auc=[];cp=[];inventory=[]
    for rho in rhos:
        for e in modules[-1]:
            al,N,nc=make(e,rho,modules[0]);inventory.append(dict(rho=rho,episode=e['ep'],anchors=nc,eligible_extra=N,excluded_zero_weight_extra=int(e['L'].size-nc-N),budget_nodes=len(e['budgets'])))
            for method in METHODS:
                for seed in range(20 if method=='random' else 1):
                    rows,tr,detail,_,_=replay(e,rho,method,seed,modules);rr.extend(rows);tt.extend(tr);dd.extend(detail)
                    for policy in ('certified','ungated','fixed_reference'):
                        r=[x for x in rows if x['policy']==policy];m={k:r[0][k] for k in ('episode','rho','method','seed','policy')}
                        auc.append(dict(m,**{k:float((sum(x[k] for x in r)-.5*(r[0][k]+r[-1][k]))/N) if N else r[0][k] for k in METRICS},selection_seconds=r[-1]['selection_seconds'],policy_view_seconds=r[-1]['policy_view_seconds']))
                        for f in (0.,.25,.5,.75,1.):cp.append(dict(r[math.ceil(f*N)],checkpoint=f))
            print(e['ep'],rho,'complete',flush=True)
    am=(*METRICS,'selection_seconds','policy_view_seconds'); ep=avg(auc,('episode','rho','method','policy'),am);macro=avg(ep,('rho','method','policy'),am)
    ec=avg(cp,('episode','rho','method','policy','checkpoint'),am);mc=avg(ec,('rho','method','policy','checkpoint'),am)
    primary=[r for r in macro if r['rho']==.5 and r['policy']=='certified'];final=[r for r in mc if r['rho']==.5 and r['policy']=='certified' and r['checkpoint']==1.]
    summary=dict(status='step27b_development_replay_complete',protocol='bamo-step27b-v1',pins=PINS,script_sha256=sha(__file__),rhos=list(rhos),random_seeds=20,episodes=5,acquisition_runs=len(auc)//3,trajectory_rows=len(rr),budget_rows=len(dd),logical_replay_calls=len(tt),model_calls=0,inventory=inventory,primary_auc=primary,primary_final=final,scope='H9 retrospective finite support only; no H12 or 26D reads; no population guarantee.',limits=['Full reward intervals are evaluation-only except reserved cells. Midpoint regret is a descriptive point estimate; improvement_lower and excess_upper use full observed interval box.','Same certified and ungated policies evaluated on each acquisition trace; fixed reference has no acquisition requirement, timing/calls shown for its paired trace only.','Acquisition excludes unobserved cells feasible only at the zero-weight terminal budget. Terminal decisions reported, not included in byte-weighted AUC.','H11 selectors rerun on matched eligible sets, not copied historical traces; fixed anchor prior for coupled baseline.','AUC integrates additional-call fraction with paid anchors reported separately; equal episode macro after averaging random seeds; 5 development episodes, no inferential claim.','Policy view and request timings separated; evaluator time excluded, historical baseline implementation not optimized to same extent; no speedup claim.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir()
        for n,r in [('trajectories',rr),('acquisition_trace',tt),('budget_decisions',dd),('run_auc',auc),('episode_auc',ep),('macro_auc',macro),('macro_checkpoints',mc)]:save(d/(n+'.csv'),r)
        (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        (d/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');d.rename(out)
    print(json.dumps(summary,indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','run']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,default=Path('results/memgallery/step27b_controlled_replay_v1'));ap.add_argument('--sensitivity',action='store_true');args=ap.parse_args();root=args.root.resolve();m=setup(root)
    if args.action=='self-test':
        checked=0
        for e in m[-1]:
            for method in METHODS:
                rows,tr,detail,N,nc=replay(e,.5,method,0,m,short=True);checked+=len(detail)
        print(json.dumps(dict(status='self_test_passed',h9_episodes=5,short_runs=20,budget_policy_checks=checked,model_calls=0)))
    else:run(root,root/args.output,m,(.5,0.,.25,1.) if args.sensitivity else (.5,))
if __name__=='__main__':main()
