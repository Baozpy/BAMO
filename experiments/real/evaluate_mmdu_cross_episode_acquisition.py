"""Leave-one-episode-out development replay; target rewards are evaluation-only."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import evaluate_mmdu_budget_acquisition as base
import train_mmdu_contextual_utility as ctx

METHODS=('prior_only','random','variance','pool_kg','target_variance_reduction','target_kg')
SCALES=(.15,.18,.10,.10,.05)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(a,scenario):
    bank=base.load_bank(a.audit_zip,scenario)
    with zipfile.ZipFile(a.metadata_zip) as z:
        raw=base.read(z,'observations.json'); plan=json.loads(base.read(z,'split_plan.json'))
    assert hashlib.sha256(raw).hexdigest()==plan['source']['observations.json']
    obs={str(o['episode_id']):o for o in json.loads(raw)}
    manifest={str(m['episode_id']):m for split in ('validation','test') for m in plan['manifest'][split]}
    names=['text','fraction','visual_pair','text_visual','unary_mentions','unary_recency','unary_position','unary_cost','text_x_size','text_x_mentions']
    for e in bank:
        o=obs[e['eid']]; m=manifest[e['eid']]; assert all(r['turn']<=o['cutoff_turn'] for r in o['history'])
        ee=dict(m=m,o=o,states=e['states']); assert np.array_equal(ctx.costs(ee),e['cost'])
        e['phi']=ctx.matrix(ee,names)
    return bank

def kernel(bank):
    x=np.concatenate([e['phi'] for e in bank]); group=np.repeat(np.arange(len(bank)),16)
    g=2*x[:,:4]-1; h=x[:,4:]*np.array([2,2,2,2,1,2]); a,b,c,d,r=SCALES
    return a*a*np.ones((len(x),len(x)))+b*b*(g@g.T)/4+c*c*(h@h.T)/6+d*d*(group[:,None]==group[None,:])+r*r*np.eye(len(x))

def scores(mu,K,cand,groups,method):
    diag=K[cand,cand]; assert np.min(diag)>1e-12
    if method=='variance': return diag
    slopes=K[:,cand]/np.sqrt(diag)[None,:]
    if method=='target_variance_reduction': return np.mean(slopes[groups[0][0],:]**2,axis=0)
    out=np.zeros(len(cand))
    for idx,feasible in groups:
        old=mu[idx]; hyp=old[None,:,None]+base.NODES[:,None,None]*slopes[idx,:][None,:,:]
        out+=sum(base.WEIGHTS@hyp[:,f,:].max(axis=1)-old[f].max() for f in feasible)/len(feasible)
    return np.maximum(out/len(groups),0)

def collect(pool,target,method,seed):
    assert 'y' not in target
    bank=[*pool,target]; m=16*len(pool); cost=np.concatenate([e['cost'] for e in bank]); mu=np.concatenate([e['mu'] for e in bank]); K=kernel(bank)
    groups=[(np.arange(16*j,16*(j+1)),e['feas']) for j,e in enumerate(pool)]; tg=[(np.arange(m,m+16),target['feas'])]
    cand=np.arange(m); rng=np.random.default_rng(seed); pred=[mu[m:].copy()]; trace=[]
    for step in range(1,m+1):
        if method=='prior_only': pred.append(pred[-1].copy()); continue
        if method=='random': i=int(rng.choice(cand)); score=None
        else:
            sc=scores(mu,K,cand,tg if method.startswith('target_') else groups,method)
            j=min(range(len(cand)),key=lambda k:(-round(float(sc[k]),12),int(cost[cand[k]]),int(cand[k])))
            i=int(cand[j]); score=float(sc[j])
        assert i<m
        e=pool[i//16]; t,a=e['states'][i%16]; y=float(e['y'][i%16]); mu,K=base.update(mu,K,i,y); cand=cand[cand!=i]
        pred.append(mu[m:].copy()); trace.append(dict(step=step,source_episode=e['eid'],state=f'{t}:{a}',score='' if score is None else score,revealed_utility=y))
    return np.array(pred),trace

def evaluate(target,pred):
    y=target['y']; cost=target['cost']; out=[]
    for mu in pred:
        u=[]; r=[]; inf=[]
        for f in target['feas']:
            i=base.choose(mu,cost,f); oracle=float(y[f].max()); u.append(float(y[i])); r.append(oracle-y[i]); inf.append(np.ptp(y[f])>1e-12)
        out.append([np.mean(r),np.mean(u),np.mean((np.clip(mu,0,1)-y)**2),np.mean(np.array(r)[inf]) if any(inf) else np.nan])
    return np.array(out)

def self_test(bank):
    assert np.linalg.eigvalsh(kernel(bank)).min()>0
    pool=bank[:1]; target={k:v for k,v in bank[-1].items() if k!='y'}
    p,t=collect(pool,target,'target_kg',2026); assert len(t)==16 and len({r['state'] for r in t})==16 and all(r['source_episode']!=target['eid'] for r in t)
    assert p.shape==(17,16)
    alt=dict(target,phi=np.zeros_like(target['phi']),mu=np.zeros_like(target['mu'])); _,x=collect(pool,target,'pool_kg',2026); _,z=collect(pool,alt,'pool_kg',2026)
    assert [r['state'] for r in x]==[r['state'] for r in z]
    print('Self-test passed: positive definite kernel, no target rewards, unique acquisitions, inductive invariance.')

def run(a,scenario):
    bank=load(a,scenario); traces=[]; episodes=[]; trials=[]; summary=[]; areas=[]
    for target in bank:
        pool=[e for e in bank if e['eid']!=target['eid']]; public={k:v for k,v in target.items() if k!='y'}
        sal=np.mean([target['y'][f].max()-target['y'][i] for f,i in zip(target['feas'],target['sal'])])
        for method in METHODS:
            runs=[]
            for seed in range(a.seed,a.seed+(a.random_repeats if method=='random' else 1)):
                pred,tr=collect(pool,public,method,seed); vals=evaluate(target,pred); runs.append(vals)
                traces.extend(dict(target_episode=target['eid'],method=method,seed=seed,**r) for r in tr)
                for L,row in enumerate(vals): trials.append(dict(target_episode=target['eid'],method=method,seed=seed,labels=L,regret=row[0],utility=row[1],mse=row[2],informative_regret=row[3]))
            mean=np.mean(runs,axis=0)
            for L,row in enumerate(mean): episodes.append(dict(target_episode=target['eid'],method=method,labels=L,regret=row[0],utility=row[1],mse=row[2],informative_regret=row[3],salience_regret=sal))
        print(f'{scenario} target={target["eid"]} complete',flush=True)
    for method in METHODS:
        maxL=16*(len(bank)-1); curve=[]
        for L in range(maxL+1):
            q=[r for r in episodes if r['method']==method and r['labels']==L]; row=dict(method=method,labels=L,episodes=len(q),**{k:float(np.mean([r[k] for r in q])) for k in ('regret','utility','mse','salience_regret')},informative_regret=float(np.nanmean([r['informative_regret'] for r in q])))
            summary.append(row); curve.append(row['regret'])
        for L in (8,16,32,64,80):
            if L<=maxL: areas.append(dict(method=method,through_labels=L,aurc=(curve[0]/2+sum(curve[1:L])+curve[L]/2)/L,final_regret=curve[L]))
    out=a.output/scenario; out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('summary',summary),('episode_summary',episodes),('aurc',areas),('acquisition_trace',traces),('trial_curves',trials)]: base.write(out/(name+'.csv'),rows)
    for L in (0,1,2,4,8,12,16,24,32,48,64,80):
        q=[r for r in summary if r['labels']==L]
        if q: print(f'L={L:2d} '+' '.join(f'{r["method"]}={r["regret"]:.6f}' for r in q),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--audit-zip',type=Path,required=True); p.add_argument('--metadata-zip',type=Path,required=True); p.add_argument('--output',type=Path); p.add_argument('--random-repeats',type=int,default=64); p.add_argument('--seed',type=int,default=2026); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); assert a.random_repeats>0
    if a.self_test: self_test(load(a,'all')); return
    assert a.output is not None; a.output.mkdir(parents=True,exist_ok=True)
    config=dict(protocol='cross-episode-acquisition-loeo-v1',audit_sha256=sha(a.audit_zip),metadata_sha256=sha(a.metadata_zip),script_sha256=sha(__file__),base_sha256=sha(base.__file__),contextual_sha256=sha(ctx.__file__),scales=SCALES,seed=a.seed,random_repeats=a.random_repeats,primary='pool_kg (inductive)',secondary='target_kg (target metadata allowed, transductive)',prior='global_pairwise from original 12 training episodes',caveat='Previously inspected development episodes; target rewards never acquired; equal cost per allocation; deterministic cached labels; prior_only is a zero-label reference at every checkpoint.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for scenario in ('all','exclude_flagged_queries'): run(a,scenario)
    print('Saved:',a.output)
if __name__=='__main__': main()
