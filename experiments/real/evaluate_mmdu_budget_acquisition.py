"""Development-only replay of budget-aware knowledge gradient on complete MMDU tables."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile
import numpy as np

METHODS = ('random', 'endpoint', 'singleton', 'variance', 'budget_kg')
CHECKPOINTS = (1, 2, 4, 6, 8, 12, 16)
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(31)
NODES = NODES * np.sqrt(2)
WEIGHTS = WEIGHTS / np.sqrt(np.pi)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(z, basename):
    paths = [p for p in z.namelist() if p.rsplit('/', 1)[-1] == basename]
    require(len(paths) == 1, f'Expected one {basename}')
    return z.read(paths[0])

def rows(z, name):
    return list(csv.DictReader(io.StringIO(read(z, name).decode('utf-8-sig'))))

def load_bank(path, scenario):
    bank = []
    with zipfile.ZipFile(path) as z:
        lock = read(z, 'model_lock.json')
        provenance = json.loads(read(z, 'test_provenance.json'))
        require(hashlib.sha256(lock).hexdigest() == provenance['lock_sha256'], 'Lock hash mismatch')
        for split in ('validation', 'test'):
            pred = [r for r in rows(z, split+'_predictions.csv') if r['scenario'] == scenario]
            dec = [r for r in rows(z, split+'_decisions.csv') if r['scenario'] == scenario and r['method'] == 'mention_salience']
            for eid in sorted({r['episode_id'] for r in pred}, key=int):
                # Use only the fixed low-dimensional global pairwise prior, not test-selected weights.
                p = [r for r in pred if r['episode_id'] == eid and r['method'] == 'global_pairwise']
                p.sort(key=lambda r: (int(r['text']), r['allocation']))
                states = [(int(r['text']), r['allocation']) for r in p]
                require(set(states) == set(itertools.product((0,1), map(''.join,itertools.product('DL',repeat=3)))) and len(states)==16, 'Incomplete cube')
                cost = np.array([int(r['cost']) for r in p]); y = np.array([float(r['utility']) for r in p]); mu = np.array([float(r['prediction']) for r in p])
                require(np.all(np.isfinite(y)) and np.all((y>=0)&(y<=1)) and np.all(np.isfinite(mu)), 'Invalid rewards or prior')
                # Cross-check duplicated ground truth fields in the other learned methods.
                for r in pred:
                    if r['episode_id'] != eid: continue
                    i = states.index((int(r['text']),r['allocation']))
                    require(int(r['cost'])==cost[i] and abs(float(r['utility'])-y[i])<1e-12, 'Inconsistent reward table')
                d = sorted([r for r in dec if r['episode_id']==eid],key=lambda r:float(r['budget_fraction']))
                require(len(d)==4 and [float(r['budget_fraction']) for r in d]==[.1,.25,.5,.75], 'Unexpected budgets')
                budgets = np.array([int(r['budget']) for r in d]); feas=[np.flatnonzero(cost<=b) for b in budgets]
                sal=[]
                for r,f in zip(d,feas):
                    t,a=r['selected'].split(':'); i=states.index((int(t),a)); sal.append(i)
                    require(i in f and abs(y[i]-float(r['utility']))<1e-12 and abs(max(y[f])-float(r['oracle_utility']))<1e-12,'Decision mismatch')
                bank.append(dict(split=split,eid=eid,states=states,cost=cost,y=y,mu=mu,budgets=budgets,feas=feas,sal=sal))
    require(len(bank)==(6 if scenario=='all' else 2), 'Unexpected episode count')
    return bank

def covariance(states):
    x = np.array([[2*t-1]+[1 if c=='L' else -1 for c in a] for t,a in states],float)
    pair = np.column_stack([x[:,i]*x[:,j] for i,j in itertools.combinations(range(4),2)])
    # Fixed heuristic scales; not fitted to the replay labels. State residual makes K positive definite.
    return .15**2*np.ones((len(x),len(x))) + .18**2*(x@x.T)/4 + .10**2*(pair@pair.T)/6 + .05**2*np.eye(len(x))

def update(mu,K,i,y):
    v=K[i,i]; require(v>1e-12,'Repeated or degenerate observation')
    col=K[:,i].copy(); mu=mu+col*(y-mu[i])/v; K=K-np.outer(col,col)/v
    K=(K+K.T)/2; K[i,:]=0; K[:,i]=0; mu[i]=y
    return mu,K

def choose(mu,cost,f):
    return min(f,key=lambda i:(-round(float(mu[i]),12),int(cost[i]),int(i)))

def kg(mu,K,i,feas):
    slope=K[:,i]/np.sqrt(K[i,i]); after=mu[None,:]+NODES[:,None]*slope[None,:]
    return max(0.,float(np.mean([WEIGHTS@after[:,f].max(1)-mu[f].max() for f in feas])))

def acquire(method,mu,K,seen,states,cost,feas,rng):
    # This function never receives the true reward table.
    cand=[i for i in range(len(states)) if i not in seen]
    if method=='random': return int(rng.choice(cand)),None
    if method=='endpoint':
        rank=lambda i:(states[i][1] not in ('DDD','LLL'),sum(c=='L' for c in states[i][1]) not in (0,3),cost[i],i)
        return min(cand,key=rank),None
    if method=='singleton':
        rank=lambda i:(int(states[i][0])+states[i][1].count('L'),cost[i],i)
        return min(cand,key=rank),None
    score={i:float(K[i,i]) if method=='variance' else kg(mu,K,i,feas) for i in cand}
    # Information gain with a fixed Gaussian observation-noise scale is monotone in variance.
    i=min(cand,key=lambda i:(-round(score[i],12),cost[i],i)); return i,score[i]

def replay(e,method,seed):
    mu=e['mu'].copy(); K=covariance(e['states']); cost=e['cost']; y=e['y']; f=e['feas']; seen=[]; rng=np.random.default_rng(seed)
    decisions=[]; trace=[]; metrics=[]
    for L in range(17):
        if L in (0,)+CHECKPOINTS:
            for j,feasible in enumerate(f):
                i=choose(mu,cost,feasible); oracle=float(y[feasible].max()); u=float(y[i]); sal=float(y[e['sal'][j]])
                decisions.append(dict(split=e['split'],episode_id=e['eid'],method=method,seed=seed,labels=L,budget=int(e['budgets'][j]),budget_fraction=(.1,.25,.5,.75)[j],selected=f'{e["states"][i][0]}:{e["states"][i][1]}',observed_selected=int(i in seen),utility=u,regret=oracle-u,salience_regret=oracle-sal,informative=int(np.ptp(y[feasible])>1e-12),feasible_count=len(feasible)))
            metrics.append(dict(split=e['split'],episode_id=e['eid'],method=method,seed=seed,labels=L,mse=float(np.mean((np.clip(mu,0,1)-y)**2))))
        if L==16: break
        i,score=(e['states'].index((0,'DDD')),None) if L==0 else acquire(method,mu,K,seen,e['states'],cost,f,rng)
        require(i not in seen,'Duplicate acquisition')
        # Only now is the chosen table entry revealed to the posterior.
        mu,K=update(mu,K,i,y[i]); seen.append(i)
        require(np.allclose(mu[seen],y[seen],atol=1e-9) and np.min(np.diag(K))>=-1e-9,'Posterior invariant failed')
        trace.append(dict(split=e['split'],episode_id=e['eid'],method=method,seed=seed,step=L+1,selected=f'{e["states"][i][0]}:{e["states"][i][1]}',acquisition_score='' if score is None else score,revealed_utility=float(y[i])))
    require(all(r['regret']<1e-10 for r in decisions if r['labels']==16),'Full observation must recover oracle')
    return decisions,trace,metrics

def write(path,data):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

def summarize(d,m):
    out=[]
    for method in METHODS:
        for L in (0,)+CHECKPOINTS:
            q=[r for r in d if r['method']==method and r['labels']==L]; p=[r for r in m if r['method']==method and r['labels']==L]
            inf=[r for r in q if r['informative']]; mean=lambda rs,k:float(np.mean([r[k] for r in rs])) if rs else ''
            out.append(dict(method=method,labels=L,episodes=len({r['episode_id'] for r in q}),trials_per_episode=len({r['seed'] for r in q}),regret=mean(q,'regret'),informative_regret=mean(inf,'regret'),salience_regret=mean(q,'salience_regret'),utility=mean(q,'utility'),mse=mean(p,'mse'),observed_selection_rate=mean(q,'observed_selected')))
    return out

def self_test():
    states=list(itertools.product((0,1),map(''.join,itertools.product('DL',repeat=3))))
    K=covariance(states); require(np.linalg.eigvalsh(K).min()>0,'Non-PD covariance')
    mu=np.zeros(16); m,c=update(mu,K,0,.5); require(m[0]==.5 and np.all(c[0]==0),'Bad update')
    require(kg(m,c,1,[np.array([0])])<1e-12,'Singleton KG should vanish')
    # An unobserved label cannot affect the acquisition given identical posterior state.
    y=np.linspace(0,1,16); cost=np.arange(16); f=[np.arange(1),np.arange(5),np.arange(10),np.arange(16)]
    e=dict(split='mock',eid='0',states=states,cost=cost,y=y,mu=mu,budgets=[0,4,9,15],feas=f,sal=[0,0,0,0])
    for method in METHODS: replay(e,method,2026)
    print('Self-test passed: covariance, update, singleton KG, full-label oracle.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--audit-zip',type=Path); p.add_argument('--output',type=Path); p.add_argument('--random-repeats',type=int,default=64); p.add_argument('--seed',type=int,default=2026); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    require(a.audit_zip is not None and a.output is not None and a.random_repeats>0,'Need audit ZIP, output and positive repeats')
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(protocol='budget-kg-replay-v1',input_sha256=hashlib.sha256(a.audit_zip.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prior='global_pairwise (fixed post-hoc simplicity choice)',kernel_scales=[.15,.18,.10,.05],quadrature_nodes=31,seed=a.seed,random_repeats=a.random_repeats,checkpoints=[0,*CHECKPOINTS],caveat='Previously inspected episodes; within-episode retrospective label reveal, not deployment or independent test. Equal cost per state, no model fitting or future query text. D-optimal one-step information gain is monotone in predictive variance under fixed noise; represented by variance.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for scenario in ('all','exclude_flagged_queries'):
        bank=load_bank(a.audit_zip,scenario); d=[]; t=[]; m=[]
        for e in bank:
            for method in METHODS:
                for seed in range(a.seed,a.seed+(a.random_repeats if method=='random' else 1)):
                    dd,tt,mm=replay(e,method,seed); d.extend(dd); t.extend(tt); m.extend(mm)
        out=a.output/scenario; out.mkdir(exist_ok=True); s=summarize(d,m)
        for name,data in [('decisions',d),('acquisition_trace',t),('prediction_metrics',m),('summary',s)]: write(out/(name+'.csv'),data)
        print(f'DEVELOPMENT REPLAY | {scenario} | episodes={len(bank)}')
        for L in CHECKPOINTS:
            print(f'L={L:2d} '+ ' '.join(f'{r["method"]}={r["regret"]:.6f}' for r in s if r['labels']==L))
    print('Saved:',a.output)
if __name__=='__main__': main()
