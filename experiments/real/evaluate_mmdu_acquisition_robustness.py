"""Step 25D.2: controlled, development-only budget acquisition sensitivity."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import zipfile
import numpy as np
import evaluate_mmdu_budget_acquisition as base

METHODS = ('random', 'endpoint', 'singleton', 'variance', 'budget_kg')
CHECKPOINTS = (0, 1, 2, 4, 6, 8, 12, 16)
# One-factor-at-a-time design; no selecting a winner on these development episodes.
DEFAULT = dict(prior='global_pairwise', scales=(.15,.18,.10,.05), budget_grid='original', noise=0., nodes=31)
VARIANTS = {
    'reference': {}, 'flat_prior': {'prior':'flat'},
    'additive_prior': {'prior':'global_additive'},
    'dense_prior': {'prior':'dense_high_order'},
    'additive_kernel': {'scales':(.15,.18,0.,.05)},
    'independent_kernel': {'scales':(0.,0.,0.,.18)},
    'weak_correlation': {'scales':(.15,.18,.10,.15)},
    'small_scale': {'scales':(.075,.09,.05,.025)},
    'large_scale': {'scales':(.30,.36,.20,.10)},
    'cost_breakpoints': {'budget_grid':'breakpoints'},
    'quadrature_61': {'nodes':61},
    'noise_010': {'noise':.10}, 'noise_020': {'noise':.20},
}

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def priors(path, scenario, bank):
    with zipfile.ZipFile(path) as z:
        for split in ('validation','test'):
            rows = base.rows(z,split+'_predictions.csv')
            for e in [x for x in bank if x['split']==split]:
                e['priors']={'global_pairwise':e['mu'].copy(),'flat':np.full(16,.5)}
                for method in ('global_additive','dense_high_order'):
                    p=[r for r in rows if r['scenario']==scenario and r['episode_id']==e['eid'] and r['method']==method]
                    p.sort(key=lambda r:(int(r['text']),r['allocation']))
                    base.require([(int(r['text']),r['allocation']) for r in p]==e['states'],'Prior state mismatch')
                    e['priors'][method]=np.array([float(r['prediction']) for r in p])
                    base.require(np.isfinite(e['priors'][method]).all(),'Invalid prior')
    return bank

def kernel(states, scales):
    x=np.array([[2*t-1]+[1 if c=='L' else -1 for c in a] for t,a in states],float)
    pair=np.column_stack([x[:,i]*x[:,j] for i,j in itertools.combinations(range(4),2)])
    a,b,c,d=scales
    K=a*a*np.ones((len(x),len(x)))+b*b*(x@x.T)/4+c*c*(pair@pair.T)/6+d*d*np.eye(len(x))
    base.require(np.linalg.eigvalsh(K).min()>0,'Kernel not PD')
    return K

def grid(e,kind):
    if kind=='original': return e['budgets'],e['feas']
    # All distinct non-singleton feasible sets, based only on known costs.
    budgets=np.unique(e['cost']); feas=[np.flatnonzero(e['cost']<=b) for b in budgets]
    pairs=[(int(b),f) for b,f in zip(budgets,feas) if len(f)>1]
    return np.array([b for b,f in pairs]),[f for b,f in pairs]

def posterior(mu,K,i,y,noise):
    if noise==0: return base.update(mu,K,i,y)
    col=K[:,i].copy(); v=K[i,i]+noise**2
    base.require(v>0,'Invalid predictive variance')
    mu=mu+col*(y-mu[i])/v; K=K-np.outer(col,col)/v
    return mu,(K+K.T)/2

def scores_kg(mu,K,candidates,feas,noise,nodes,weights):
    slope=K[:,candidates].T/np.sqrt(np.diag(K)[candidates,None]+noise**2)
    after=mu[None,None,:]+nodes[None,:,None]*slope[:,None,:]
    values=np.mean([after[:,:,f].max(axis=2)@weights-mu[f].max() for f in feas],axis=0)
    return np.maximum(values,0.)

def replay(e,method,seed,cfg):
    mu=e['priors'][cfg['prior']].copy(); K=kernel(e['states'],cfg['scales'])
    cost=e['cost']; y=e['y']; budgets,feas=grid(e,cfg['budget_grid']); noise=cfg['noise']
    nodes,weights=np.polynomial.hermite.hermgauss(cfg['nodes']); nodes*=np.sqrt(2); weights/=np.sqrt(np.pi)
    # Separate streams; same observation noise per action/episode/seed across policies.
    rng=np.random.default_rng(seed); noise_rng=np.random.default_rng(np.random.SeedSequence([seed,int(e['eid']),731]))
    errors=noise_rng.normal(0,noise,len(y)); seen=[]; curves=[]; traces=[]
    oracle=np.array([y[f].max() for f in feas]); informative=np.array([np.ptp(y[f])>1e-12 for f in feas])
    for L in range(17):
        choices=np.array([base.choose(mu,cost,f) for f in feas]); regret=oracle-y[choices]
        curves.append(dict(labels=L,regret=float(regret.mean()),informative_regret=float(regret[informative].mean()) if informative.any() else '',utility=float(y[choices].mean()),mse=float(np.mean((np.clip(mu,0,1)-y)**2)),optimal_rate=float(np.mean(regret<1e-10)),observed_selection_rate=float(np.mean(np.isin(choices,seen))),budget_count=len(feas),informative_count=int(informative.sum())))
        if L==16: break
        cand=[i for i in range(16) if i not in seen]; score=None
        if L==0: i=e['states'].index((0,'DDD'))
        elif method=='budget_kg':
            val=scores_kg(mu,K,cand,feas,noise,nodes,weights)
            j=min(range(len(cand)),key=lambda j:(-round(float(val[j]),12),int(cost[cand[j]]),cand[j])); i=cand[j]; score=float(val[j])
        else: i,score=base.acquire(method,mu,K,seen,e['states'],cost,feas,rng)
        base.require(i not in seen,'Duplicate observation')
        # Noise is deliberately unbounded additive Gaussian to match the assumed likelihood.
        obs=float(y[i]+errors[i]); mu,K=posterior(mu,K,i,obs,noise); seen.append(i)
        base.require(np.min(np.diag(K))>=-1e-9 and np.isfinite(mu).all(),'Posterior invariant')
        if noise==0: base.require(np.allclose(mu[seen],y[seen],atol=1e-9),'Exact reveal mismatch')
        traces.append(dict(step=L+1,selected=f'{e["states"][i][0]}:{e["states"][i][1]}',score='' if score is None else score,observed_utility=obs,reference_utility=float(y[i])))
    if noise==0: base.require(curves[-1]['regret']<1e-10,'Full oracle mismatch')
    return curves,traces

def mean(rows,k):
    v=[float(r[k]) for r in rows if r[k]!='']; return float(np.mean(v)) if v else ''

def summarize(rows):
    out=[]
    for method in METHODS:
        for L in range(17):
            r=[x for x in rows if x['method']==method and x['labels']==L]
            # Equal episode weights, then equal trial weights within episode.
            per=[[x for x in r if x['episode_id']==eid] for eid in sorted({x['episode_id'] for x in r})]
            d={k:mean([ {k:mean(p,k)} for p in per],k) for k in ('regret','informative_regret','utility','mse','optimal_rate','observed_selection_rate')}
            out.append(dict(method=method,labels=L,episodes=len(per),trials_per_episode=len(per[0]),**d))
    return out

def self_test():
    base.self_test()
    states=list(itertools.product((0,1),map(''.join,itertools.product('DL',repeat=3))))
    K=kernel(states,DEFAULT['scales']); base.require(np.allclose(K,base.covariance(states)),'Reference kernel mismatch')
    mu=np.linspace(.1,.9,16); f=[np.arange(4),np.arange(16)]; nodes,weights=base.NODES,base.WEIGHTS
    actual=scores_kg(mu,K,list(range(16)),f,0,nodes,weights)
    base.require(np.allclose(actual,[base.kg(mu,K,i,f) for i in range(16)]),'Vector KG mismatch')
    m,c=posterior(mu,K,3,.6,.1); v=K[3,3]+.01
    base.require(np.allclose(m,mu+K[:,3]*(.6-mu[3])/v) and np.linalg.eigvalsh(c).min()>0,'Noisy posterior mismatch')
    print('Robustness self-test passed: reference kernel, vector KG, noisy update.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--audit-zip',type=Path); p.add_argument('--output',type=Path); p.add_argument('--random-repeats',type=int,default=64); p.add_argument('--noise-repeats',type=int,default=16); p.add_argument('--seed',type=int,default=2026); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    base.require(a.audit_zip and a.output and a.random_repeats>0 and a.noise_repeats>0,'Required arguments missing')
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(protocol='budget-kg-robustness-v1',input_sha256=digest(a.audit_zip),script_sha256=digest(Path(__file__)),base_sha256=digest(Path(base.__file__)),seed=a.seed,random_repeats=a.random_repeats,noise_repeats=a.noise_repeats,variants={n:dict(DEFAULT,**v) for n,v in VARIANTS.items()},caveat='Post-hoc development replay. Noise scenarios simulate additive Gaussian measurement error, not actual annotation uncertainty. Exact labels are not assumed under noise; full-label oracle is not guaranteed. Breakpoint grid changes the evaluation estimand. No model selection.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    all_summary=[]; compact=[]; episode_rows=[]
    for scenario in ('all','exclude_flagged_queries'):
        bank=priors(a.audit_zip,scenario,base.load_bank(a.audit_zip,scenario))
        for name,over in VARIANTS.items():
            cfg=dict(DEFAULT,**over); curves=[]; traces=[]
            for e in bank:
                for method in METHODS:
                    repeats=a.noise_repeats if cfg['noise'] else a.random_repeats if method=='random' else 1
                    for seed in range(a.seed,a.seed+repeats):
                        c,t=replay(e,method,seed,cfg); meta=dict(episode_id=e['eid'],split=e['split'],method=method,seed=seed)
                        curves.extend([dict(meta,**r) for r in c]); traces.extend([dict(meta,**r) for r in t])
            out=a.output/scenario/name; out.mkdir(parents=True,exist_ok=True)
            s=summarize(curves); base.write(out/'curves.csv',curves); base.write(out/'acquisition_trace.csv',traces); base.write(out/'summary.csv',s)
            all_summary.extend([dict(scenario=scenario,variant=name,**r) for r in s])
            for method in METHODS:
                rr=[r for r in s if r['method']==method]; r={x['labels']:x for x in rr}; auc=float(np.trapz([r[L]['regret'] for L in range(13)],dx=1)/12)
                compact.append(dict(scenario=scenario,variant=name,method=method,aurc_0_12=auc,regret_L4=r[4]['regret'],regret_L8=r[8]['regret'],regret_L12=r[12]['regret'],regret_L16=r[16]['regret']))
                for e in bank:
                    per=[x for x in curves if x['method']==method and x['episode_id']==e['eid']]
                    ep=[mean([x for x in per if x['labels']==L],'regret') for L in range(13)]
                    episode_rows.append(dict(scenario=scenario,variant=name,method=method,episode_id=e['eid'],aurc_0_12=float(np.trapz(ep,dx=1)/12),regret_L8=ep[8]))
            q={r['method']:r for r in compact if r['scenario']==scenario and r['variant']==name}
            print(f'{scenario:23s} {name:20s} '+ ' '.join(f'{m}={q[m]["aurc_0_12"]:.6f}' for m in ('random','variance','budget_kg')),flush=True)
    base.write(a.output/'all_summary.csv',all_summary); base.write(a.output/'robustness_summary.csv',compact); base.write(a.output/'episode_summary.csv',episode_rows)
    print('Saved:',a.output)

if __name__=='__main__': main()
