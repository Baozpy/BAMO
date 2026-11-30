"""Step 26C.1: offline, source-only, joint cell acquisition replay.
Uses the locked Step 26B.3 train bank. No validation/test input.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import train_memgallery_task_distribution as base

FRACTIONS = (0, .10, .25, .50, .75, 1.)
N_RANDOM = 20
SEED = 2601
NOISE = .20
SHARED_SD = np.array([.15,.25,.20,.15,.15,.15,.15,.15,.15,.15])
TASK_SD = .12
QUERY_SD = .18
EPISODE_SD = .10
METHODS = ('random_cell','uniform_allocation','variance_cell','allocation_kg','joint_cell_kg')
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(9)
NODES = NODES * np.sqrt(2)
WEIGHTS = WEIGHTS / np.sqrt(np.pi)


def features(x, p, d):
    z = np.zeros(d)
    z[:10] = x
    z[10:20] = x * p
    return z


def design(source):
    """Only source metadata and an isolated reward lookup enter acquisition."""
    queries = [(e,r['q']) for e,ep in source.items() for r in next(iter(ep['reward'].values()))]
    qindex = {q:20+i for i,q in enumerate(queries)}
    eindex = {e:20+len(queries)+i for i,e in enumerate(source)}
    d = 20+len(queries)+len(source)
    prior = np.diag(np.r_[SHARED_SD**2,np.full(10,TASK_SD**2),np.full(len(queries),QUERY_SD**2),np.full(len(source),EPISODE_SD**2)])
    m = np.zeros(d); m[0] = .5
    X=[]; y=[]; keys=[]; groups=[]; mixes=[]
    for e,ep in source.items():
        rr=ep['reward']; mixes.append(np.mean([r['kind']=='VS' for r in next(iter(rr.values()))]))
        for a in sorted(rr):
            group=[]
            for r in sorted(rr[a],key=lambda r:r['q']):
                x=features(ep['meta'][a]['x'],float(r['kind']=='VS'),d)
                x[qindex[e,r['q']]]=1; x[eindex[e]]=1
                group.append(len(X)); X.append(x); y.append(r['score']); keys.append((e,a,r['q']))
            groups.append(np.array(group,int))
    return np.array(X),np.array(y),keys,groups,m,prior,float(np.mean(mixes))


def decision_design(ep,p,d):
    names=sorted(ep['meta'],key=lambda a:(ep['meta'][a]['cost'],a))
    costs=np.array([ep['meta'][a]['cost'] for a in names])
    X=np.array([features(ep['meta'][a]['x'],p,d) for a in names])
    ends=np.flatnonzero(np.r_[costs[1:]!=costs[:-1],True]); ends=ends[ends>0]
    return names,X,ends,costs


def objective_design(source,p,d):
    # Transfer-oriented source objective: shared parameters only, not memorized query effects.
    return [(X,ends) for _,X,ends,_ in (decision_design(ep,p,d) for ep in source.values())]


def kg(m,C,Z,noise,objectives):
    """Gaussian rank-one knowledge gradient with 9-point Gauss-Hermite integration.
    Z is a candidate cell or a block-average observation design. Values are per action.
    The all-label block update is exact; its acquisition score uses the block mean proxy.
    """
    CZ=C@Z.T
    sd=np.sqrt(np.einsum('ij,ji->i',Z,CZ)+noise)
    shifts=CZ/sd
    out=np.zeros(len(Z))
    for D,ends in objectives:
        mu=D@m; delta=(D@shifts).T
        draws=mu[None,None,:]+delta[:,None,:]*NODES[None,:,None]
        expected=np.einsum('j,ij->i',WEIGHTS,np.maximum.accumulate(draws,axis=2)[:,:,ends].mean(axis=2))
        current=np.maximum.accumulate(mu)[ends].mean()
        out+=expected-current
    return np.maximum(out/len(objectives),0.)


def update(m,C,x,y):
    v=C@x; den=float(x@v+NOISE**2)
    m=m+v*((y-x@m)/den); C=C-np.outer(v,v)/den
    return m,(C+C.T)/2


def evaluate(m,target,p):
    # Only after constructing choices, access held-out scores for evaluation.
    names,X,ends,costs=decision_design(target,p,len(m)); pred=X@m
    chosen=[int(np.argmax(pred[:i+1])) for i in ends]
    truth=np.array([np.mean([r['score'] for r in target['reward'][a]]) for a in names])
    oracle=np.maximum.accumulate(truth)[ends]; u=truth[chosen]
    return float(np.mean(oracle-u)),float(np.mean(u)),float(np.mean((np.clip(pred,0,1)-truth)**2)),float(np.mean(oracle))


def baseline(target,method):
    names,X,ends,costs=decision_design(target,0,20)
    selected=[base.pick(method,names[:i+1],target['meta'],{}) for i in ends]
    u={a:np.mean([r['score'] for r in rs]) for a,rs in target['reward'].items()}
    return float(np.mean([max(u[a] for a in names[:i+1])-u[b] for i,b in zip(ends,selected)])),float(np.mean([u[a] for a in selected]))


def trajectory(method,seed,source,target,fold):
    X,y,keys,groups,m,C,p=design(source); N=len(X); acquired=np.zeros(N,bool)
    objectives=objective_design(source,p,len(m)); rng=np.random.default_rng(seed)
    order=rng.permutation(N); gorder=rng.permutation(len(groups)); gmeans=np.array([X[g].mean(axis=0) for g in groups]); gsizes=np.array([len(g) for g in groups])
    active_groups=set(range(len(groups))); cursor=0; count=0; checkpoints=[int(np.floor(N*f+1e-9)) for f in FRACTIONS]
    rows=[]; trace=[]
    # Keep one continuous path. Block methods carry forward at checkpoints if the next whole block exceeds the budget.
    pending=None
    for frac,cap in zip(FRACTIONS,checkpoints):
        while count<cap:
            if pending is None:
                remaining=np.flatnonzero(~acquired)
                if method=='random_cell':
                    pending=np.array([order[cursor]]);cursor+=1; value=None
                elif method=='uniform_allocation':
                    g=int(gorder[cursor]);cursor+=1;pending=groups[g];value=None
                elif method=='variance_cell':
                    z=X[remaining]; v=np.einsum('ij,ij->i',z@C,z);j=int(np.argmax(v));pending=np.array([remaining[j]]);value=float(v[j])
                elif method=='joint_cell_kg':
                    v=kg(m,C,X[remaining],NOISE**2,objectives);j=int(np.argmax(v));pending=np.array([remaining[j]]);value=float(v[j])
                elif method=='allocation_kg':
                    ids=np.array(sorted(active_groups));v=kg(m,C,gmeans[ids],NOISE**2/gsizes[ids],objectives)/gsizes[ids];j=int(np.argmax(v));g=int(ids[j]);pending=groups[g];value=float(v[j]);active_groups.remove(g)
                else: raise ValueError(method)
            if count+len(pending)>cap:break
            assert not acquired[pending].any()
            for i in pending:
                # The only reward lookup used to update the posterior.
                m,C=update(m,C,X[i],y[i]); acquired[i]=True;count+=1
                trace.append(dict(fold=fold,method=method,seed=seed,step=count,episode_id=keys[i][0],allocation=keys[i][1],query_id=keys[i][2],observed_score=y[i],acquisition_value='' if value is None else value))
            pending=None
        r,u,mse,oracle=evaluate(m,target,p)
        rows.append(dict(fold=fold,method=method,seed=seed,fraction=frac,cap=cap,labels=count,pool=N,regret=r,utility=u,mse=mse,oracle=oracle))
    # All policies must recover the same full posterior regardless of acquisition order.
    assert count==N and acquired.all()
    _,_,_,_,m0,C0,_=design(source)
    precision=np.linalg.inv(C0)+X.T@X/NOISE**2
    exact=np.linalg.solve(precision,np.linalg.solve(C0,m0)+X.T@y/NOISE**2)
    assert np.allclose(m,exact,atol=1e-9,rtol=0)
    return rows,trace


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-zip',type=Path,required=True);p.add_argument('--prepared-zip',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results/memgallery/joint_acquisition_development'));a=p.parse_args()
    bank=base.load(a); rows=[];traces=[];baselines=[]
    for fold,target in bank.items():
        source={e:ep for e,ep in bank.items() if ep['scenario']!=target['scenario']}
        assert len(source)==4 and fold not in source
        for method in ('text_only','text_first_cost','text_first_recency','text_first_occurrence','visual_first'):
            r,u=baseline(target,method);baselines.append(dict(fold=fold,method=method,regret=r,utility=u))
        full=base.fit(list(source.values()),False); pred,_,_,choices=base.plan(full,target['context'],target['meta']);truth={a:np.mean([r['score'] for r in rs]) for a,rs in target['reward'].items()}
        rr=[(max(truth[s] for s in feasible)-truth[choice],truth[choice]) for _,method,choice,feasible in choices if method=='direct_ridge' and len(feasible)>1]
        baselines.append(dict(fold=fold,method='full_direct_ridge',regret=np.mean([v[0] for v in rr]),utility=np.mean([v[1] for v in rr])))
        for method in METHODS:
            for seed in range(SEED,SEED+(N_RANDOM if method in ('random_cell','uniform_allocation') else 1)):
                r,t=trajectory(method,seed,source,target,fold); rows.extend(r);traces.extend(t)
            print(f'{fold} | {method} complete',flush=True)
    summary=[];foldrows=[]
    for method in METHODS:
        for frac in FRACTIONS:
            fs=[]
            for fold in bank:
                rs=[r for r in rows if r['fold']==fold and r['method']==method and r['fraction']==frac]
                f=dict(fold=fold,method=method,fraction=frac,**{k:float(np.mean([r[k] for r in rs])) for k in ('cap','labels','regret','utility','mse','oracle')});fs.append(f);foldrows.append(f)
            summary.append(dict(method=method,fraction=frac,**{k:float(np.mean([r[k] for r in fs])) for k in ('cap','labels','regret','utility','mse','oracle')}))
    a.output.mkdir(parents=True,exist_ok=True)
    for fn,data in [('replay.csv',rows),('acquisition_trace.csv',traces),('fold_summary.csv',foldrows),('summary.csv',summary),('baselines.csv',baselines)]:write(a.output/fn,data)
    aurc=[]
    for method in METHODS:
        rs=[r for r in summary if r['method']==method]; val=float(sum((b-a)*(r['regret']+s['regret'])/2 for a,b,r,s in zip(FRACTIONS,FRACTIONS[1:],rs,rs[1:])));aurc.append(dict(method=method,aurc=val));print(method,'AURC',f'{val:.6f}', 'regret', ' '.join(f"{r['regret']:.6f}" for r in rs))
    write(a.output/'aurc.csv',aurc)
    for method in sorted({r['method'] for r in baselines}):print(method,'baseline regret',f"{np.mean([r['regret'] for r in baselines if r['method']==method]):.6f}")
    cfg=dict(protocol='Development LOSO. Source-only KG, count budget, sparse observed allocations, no target metadata in acquisition, known source query kinds, no validation/test data',fractions=FRACTIONS,random_seeds=list(range(SEED,SEED+N_RANDOM)),noise=NOISE,shared_sd=SHARED_SD.tolist(),task_sd=TASK_SD,query_sd=QUERY_SD,episode_sd=EPISODE_SD,quadrature_nodes=9,score_sha256=base.SCORED_SHA,observation_sha256=base.OBS_SHA,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),caveat='Offline replay on cached AI-assisted scores. Gaussian working model, fixed hyperparameters, group KG uses mean proxy. Block methods can underspend. AURC over six nominal budget checkpoints; no independent test.')
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('Saved:',a.output)

if __name__=='__main__':main()
