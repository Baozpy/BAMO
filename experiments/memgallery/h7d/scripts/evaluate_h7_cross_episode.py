#!/usr/bin/env python3
"""H7d locked cross-episode replay. No VLM calls, no target QA.
Run with the three unchanged H6 modules in this directory. The observed
oracle is read only after the acquisition policy has selected a batch.
"""
import argparse, csv, json, zipfile, time, hashlib, collections, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evaluate_history_oracle_replay as base
import evaluate_history_dual_objective as dual
import evaluate_history_joint_batch as joint

ARCHIVE_SHA='7bde7623335a44088c3ae362eada0a3f54972cd848f6ff741caf04a9a8966bc4'
MATRIX_SHA='83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da'
DEPS={'evaluate_history_oracle_replay.py':'b838e46322ce5d7eaafd53fde666632ac257381de060c238c6f95900166d3768','evaluate_history_dual_objective.py':'28f26b4ac7b48c83a8bc6a1a7e4b5f60ccb9a9ccbb10a036e7b71d876247ee3b','evaluate_history_joint_batch.py':'ef6ff3a5d35c6cfdaa12b517f85410d1b4fb98d5b0088459120b869836335fc1'}
METHODS=[('random',5,100),('balanced',5,100),('weighted',5,1),('weighted_then_max',5,1),('weighted_then_max',1,1),('additive_mc',5,10),('joint_mc',5,10)]
SCENARIOS=('answer','gate_hidden','gate_known')
EPS=base.EPS
require=base.require

def load_archive(path):
    require(base.sha(path.read_bytes())==ARCHIVE_SHA,'Archive SHA mismatch')
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))['files']; names=z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(m)|{'manifest.json'},'Archive inventory mismatch')
        require(z.testzip() is None and all(base.sha(z.read(n))==h for n,h in m.items()),'Archive manifest mismatch')
        def j(n): return json.loads(z.read(n))
        a=j('audit/summary.json'); mat=j('audit/observed_matrices.json'); ps=j('pool/summary.json')
        require(base.sha(base.canon(mat))==a['observed_matrix_sha256']==MATRIX_SHA,'Matrix mismatch')
        require(a['complete_exact_oracle'] and a['score_count']==760 and not a['context']['flagged_cells'],'Audit incomplete or flagged')
        require(ps['cohort_sha256']=='7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd','Cohort mismatch')
        out=[]
        for meta in ps['episodes']:
            ep=meta['episode_alias']; pref=f'pool/{ep}/'; cfg=j(pref+'config.json')
            require(base.sha(z.read(pref+'config.json'))==meta['config_sha256']==a['config_hashes'][ep],'Config mismatch')
            require(all(base.sha(z.read(pref+n))==h for n,h in cfg['files'].items()),'Pool file mismatch')
            arms=j(pref+'allocations.json'); probes=j(pref+'probes.json'); cells=j(pref+'cells.json')
            ids=[x['arm_id'] for x in arms]; qs=[x['probe_id'] for x in probes]; cost=np.array([x['memory_bytes'] for x in arms]); shape=(len(arms),len(probes))
            require(ids==[f'A{i:02d}' for i in range(len(ids))] and qs==[f'Q{i+1:02d}' for i in range(len(qs))],'Arm/probe order')
            require(cost[0]==0 and np.all(cost[1:]>cost[:-1]),'Non-prefix budget domain')
            R=np.full(shape,np.nan); T=R.copy(); S=R.copy(); A=np.zeros(shape,dtype=bool); sources=collections.Counter()
            require(len(cells)==R.size==len(mat[ep]),'Cell count')
            for c in cells:
                i,q=ids.index(c['arm_id']),qs.index(c['probe_id']); cid=c['cell_id']; r=mat[ep][cid]
                require(cid==f'{ids[i]}_{qs[q]}' and np.isnan(R[i,q]) and r['reward'] in (0,.5,1),'Cell mismatch')
                require(c['memory_bytes']==cost[i] and type(c['declared_evidence_available']) is bool,'Invalid cost/gate')
                R[i,q]=r['reward']; T[i,q]=r['prompt_tokens']+r['generated_tokens']; S[i,q]=r['seconds']; A[i,q]=c['declared_evidence_available']; sources[r['source']]+=1
            require(np.isfinite(R).all() and np.isfinite(T).all() and np.isfinite(S).all() and (T>0).all() and (S>0).all(),'Invalid reward/cost')
            out.append(dict(episode=ep,scenario=meta['episode_id'].split('::')[0],episode_id=meta['episode_id'],R=R,T=T,S=S,A=A,cost=cost,sources=dict(sources)))
    require(sum(e['R'].size for e in out)==760 and len(out)==6 and len({e['scenario'] for e in out})==5,'Cohort dimensions')
    require(sum(int(e['A'].sum()) for e in out)==340,'Gate count')
    require(sum(e['R'].sum() for e in out)==319,'Reward sum')
    return out

# Equivalent to H6f's vectorized objective, exploiting the locked pool's
# increasing byte-cost order. Every feasible set is a prefix. This is a
# computational optimization only; same fantasies, ties and shortlist.
def prefix_objective(L,H,dom):
    def minmax(A,B):
        d=B[:,None,:,:]-A[:,:,None,:]; i=np.arange(A.shape[1]); d[:,i,i,:]=0
        c=(1-base.RHO)*d.mean(-1)+base.RHO*d.max(-1)
        u=np.maximum.accumulate(c,axis=-1)
        u=np.where(i[:,None]<=i[None,:],u,np.inf)
        return u.min(1)[:,[len(f)-1 for _,f,_,_ in dom]]
    g=np.maximum(0,minmax(L,H)-minmax(H,L))
    return .5*(g@np.array([x[2] for x in dom])+g.max(1))

REFERENCE_OBJECTIVE=joint.objective

def parity_tests(episodes):
    joint.test(); dual.test_weights(); rng=np.random.default_rng(2026)
    for e in episodes:
        dom=base.domain(e['cost']); shape=e['R'].shape
        for _ in range(8):
            L=rng.integers(0,3,size=(12,*shape))/2.; H=np.maximum(L,rng.integers(0,3,size=L.shape)/2.)
            require(np.allclose(prefix_objective(L,H,dom),REFERENCE_OBJECTIVE(L,H,dom),rtol=0,atol=1e-12),'Prefix objective parity')
        for method in ('additive_mc','joint_mc'):
            L=np.zeros(shape); H=np.ones(shape); mask=np.zeros(shape,dtype=bool)
            joint.objective=REFERENCE_OBJECTIVE
            a,ia=joint.select(L,H,dom,mask,np.random.default_rng(17),method)
            joint.objective=prefix_objective
            b,ib=joint.select(L,H,dom,mask,np.random.default_rng(17),method)
            require(a==b and all((v is None and ib[k] is None) or np.isclose(v,ib[k],atol=1e-12,rtol=0) for k,v in ia.items()),'Selection parity')
    joint.objective=REFERENCE_OBJECTIVE

def replay(e,reward_variant,method,k,seed):
    R=e['R'].copy(); known=np.zeros_like(R,dtype=bool)
    if reward_variant!='answer': R[~e['A']]=0
    if reward_variant=='gate_known': known=~e['A']
    T,S=e['T'],e['S']; dom=base.domain(e['cost']); N=R.size
    L=np.zeros_like(R); H=np.ones_like(R); H[known]=0; mask=known.copy()
    require(np.all(R[known]==0),'Known zero mismatch')
    exact=base.state(R,R,dom)[0]; rng=np.random.default_rng(seed)
    calls=tokens=0; seconds=planning=0.; ident=dict(episode=e['episode'],scenario=e['scenario'],reward_variant=reward_variant,method=method,batch_size=k,seed=seed)
    trace=[dict(**ident,calls=0,tokens=0,seconds=0.,resolved=int(mask.sum()),**base.metrics(base.state(L,H,dom)[0],exact))]; selections=[]
    # Stop at exact certificate: all gap/excess tails are provably zero.
    while trace[-1]['max_gap']>EPS:
        t=time.perf_counter(); n=min(k,int((~mask).sum())); require(n>0,'No unresolved cells but positive gap')
        info=None
        if method in ('joint_mc','additive_mc'): sel,info=joint.select(L,H,dom,mask,rng,method)
        else: sel=dual.select(L,H,dom,mask,n,method,rng)
        planning+=time.perf_counter()-t
        require(len(sel)==n and len(set(sel))==n and all(not mask[ij] for ij in sel),'Invalid acquisition')
        for ij in sel:
            L[ij]=H[ij]=R[ij]; mask[ij]=True; tokens+=int(T[ij]); seconds+=float(S[ij])
        calls+=n; m=base.metrics(base.state(L,H,dom)[0],exact)
        require(m['gap']<=trace[-1]['gap']+EPS and m['max_gap']<=trace[-1]['max_gap']+EPS,'Nonmonotone certificate')
        trace.append(dict(**ident,calls=calls,tokens=tokens,seconds=seconds,resolved=int(mask.sum()),**m))
        row=dict(**ident,calls=calls,cells=';'.join(f'A{i:02d}_Q{q+1:02d}' for i,q in sel),objective_before=None,predicted_joint_gain=None,predicted_additive_sum=None,joint_vs_additive_predicted_advantage=None,realized_gain=None)
        if info is not None: row.update(info,realized_gain=info['objective_before']-.5*(m['gap']+m['max_gap']))
        selections.append(row)
    require(trace[-1]['max_excess']<=EPS,'Certificate did not imply exact decision')
    d=dict(**ident,full_cells=N,known_zero_cells=int(known.sum()),cert_calls=calls,cert_fraction=calls/N,cert_tokens=tokens,cert_seconds=seconds,planning_seconds=planning,first_exact_calls=base.first(trace,'max_excess')['calls'],weighted_zero_calls=base.first(trace,'gap')['calls'])
    for f in ('gap','max_gap','excess','max_excess'):
        d[f+'_auc']=sum((b['calls']-a['calls'])*a[f] for a,b in zip(trace,trace[1:]))/N
    for eps,tag in [(0.05,'005'),(0.10,'010')]:
        d['cert_eps_'+tag]=next(r['calls'] for r in trace if r['max_gap']<=eps+EPS)
        d['cert_eps_'+tag+'_fraction']=d['cert_eps_'+tag]/N
    return d,trace,selections

def task(pair):
    e,variant=pair; joint.objective=prefix_objective; runs=[]; traces=[]; sels=[]
    for m,k,ns in METHODS:
        for seed in range(ns):
            d,t,s=replay(e,variant,m,k,seed); runs.append(d); traces.extend(t); sels.extend(s)
    print(e['episode'],variant,'complete',len(runs),'runs',flush=True)
    return runs,traces,sels

def aggregate(runs):
    fields=[k for k in runs[0] if k not in ('episode','scenario','reward_variant','method','batch_size','seed','full_cells','known_zero_cells')]
    eg=[]; sg=[]; mg=[]
    for v in SCENARIOS:
        for m,k,ns in METHODS:
            rr=[r for r in runs if (r['reward_variant'],r['method'],r['batch_size'])==(v,m,k)]
            group=[]
            for ep in sorted({r['episode'] for r in rr}):
                q=[r for r in rr if r['episode']==ep]; require(len(q)==ns,'Seed count')
                g=dict(episode=ep,scenario=q[0]['scenario'],reward_variant=v,method=m,batch_size=k,n_seeds=ns,full_cells=q[0]['full_cells'],known_zero_cells=q[0]['known_zero_cells'])
                for f in fields: g[f+'_mean']=float(np.mean([r[f] for r in q])); g[f+'_sd']=float(np.std([r[f] for r in q],ddof=1)) if ns>1 else None
                eg.append(g); group.append(g)
            sub=[]
            for scenario in sorted({g['scenario'] for g in group}):
                q=[g for g in group if g['scenario']==scenario]; g=dict(scenario=scenario,reward_variant=v,method=m,batch_size=k,n_episodes=len(q))
                for f in fields: g[f+'_mean']=float(np.mean([r[f+'_mean'] for r in q]))
                sg.append(g); sub.append(g)
            g=dict(reward_variant=v,method=m,batch_size=k,n_scenarios=len(sub),n_episodes=len(group),seeds_per_episode=ns)
            for f in fields: g[f+'_mean']=float(np.mean([r[f+'_mean'] for r in sub]))
            mg.append(g)
    return eg,sg,mg

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--output',type=Path); p.add_argument('--workers',type=int,default=1); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    for n,h in DEPS.items(): require(base.sha((Path(__file__).parent/n).read_bytes())==h,'H6 dependency changed '+n)
    require(base.RHO==.5 and EPS==1e-10 and (joint.K,joint.SHORTLIST,joint.FANTASIES)==(5,8,12),'Protocol parameters changed')
    ep=load_archive(a.archive); parity_tests(ep)
    if a.self_test:
        for v in SCENARIOS:
            for m,k,_ in METHODS: replay(ep[-1],v,m,k,0)
        print('H7d self-test passed: archive, locked parameters, objective/selection parity and all seven policies across three reward variants; no inference.'); return
    require(a.output is not None and not a.output.exists(),'Fresh output required'); require(a.workers>=1,'workers must be positive')
    tasks=list(itertools.product(ep,SCENARIOS)); runs=[]; traces=[]; sels=[]
    if a.workers==1: results=map(task,tasks)
    else: executor=ProcessPoolExecutor(max_workers=a.workers); results=executor.map(task,tasks)
    for r,t,s in results: runs.extend(r); traces.extend(t); sels.extend(s)
    if a.workers!=1: executor.shutdown()
    require(len(runs)==6*3*223,'Replay run count')
    eg,sg,mg=aggregate(runs)
    audit=[]; oracles=[]
    for e in ep:
        R,A=e['R'],e['A']; audit.append(dict(episode=e['episode'],scenario=e['scenario'],cells=R.size,available=int(A.sum()),absent_nonzero=int(((R>0)&~A).sum()),answer_mean=float(R.mean()),gate_mean=float((R*A).mean()),recorded_tokens=int(e['T'].sum()),recorded_seconds=float(e['S'].sum()),**e['sources']))
        for v in SCENARIOS[:2]:
            exact=base.state(R if v=='answer' else R*A,R if v=='answer' else R*A,base.domain(e['cost']))[0]
            for b,f,w,_,idx,U,*_ in exact: oracles.append(dict(episode=e['episode'],reward_variant=v,budget_bytes=b,weight=w,selected_arm=f'A{idx:02d}',optimal_robust_regret=U))
    a.output.mkdir(parents=True)
    for n,rows in [('runs',runs),('trajectories',traces),('selections',sels),('episode_means',eg),('scenario_means',sg),('macro_means',mg),('gate_diagnostics',audit),('oracle_by_budget',oracles)]: base.writecsv(a.output/(n+'.csv'),rows)
    summary=dict(protocol='bamo-h7d-cross-episode-replay-v1',scope='Exploratory original-train cohort; fixed observed rubric rewards; no new model calls or target QA. Costs are successful recorded cell costs reused counterfactually; historical transport failure overhead excluded from policy costs and retained in collection audit.',archive_sha256=ARCHIVE_SHA,matrix_sha256=MATRIX_SHA,script_sha256=base.sha(Path(__file__).read_bytes()),dependencies=DEPS,rho=.5,epsilon_numeric=EPS,batch_size=5,shortlist=8,fantasies=12,methods=[dict(method=m,batch_size=k,seeds=list(range(ns))) for m,k,ns in METHODS],reward_variants=list(SCENARIOS),runs=len(runs),episodes=6,scenarios=5,full_cells=760,model_calls=0,aggregation='mean seeds within episode, mean episodes within scenario, equal scenario macro; no seed-level inference',auc='left-held until completed batch, divide by full episode matrix size including known zeros, zero tail after exact certification',context='reported counters not certified',probe_yield=dict(requested=144,structural_accepted=139,semantic_pass=74,unique=50,unusable_episodes=0,all_retained_singleton=True),gate_diagnostics=audit,macro=mg)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n'); print('Saved:',a.output,flush=True)

if __name__=='__main__': main()
