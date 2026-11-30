"""Development-only leave-one-scenario-out utility learning on the fixed sparse bank.
No target query labels, counts, task mix or rewards are used for allocation decisions.
"""
import argparse, csv, hashlib, io, json, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np

RIDGE = 0.1
METHODS = ['text_only','text_first_cost','text_first_recency','text_first_occurrence','visual_first','uniform_feasible','direct_ridge','conditional_global_mix','distribution_aware']

def sha(b): return hashlib.sha256(b).hexdigest()
def read_rows(b): return list(csv.DictReader(io.StringIO(b.decode())))
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ridge(x,y,w,alpha=RIDGE):
    x=np.array(x,float);y=np.array(y,float);w=np.array(w,float);w=w/w.sum()
    reg=np.eye(x.shape[1])*alpha;reg[0,0]=0
    return np.linalg.solve(x.T@(w[:,None]*x)+reg,x.T@(w*y))
def build_features(o,allocs):
    h=o['history']; n=len(o['memories']);T=len(h); cutoff=T-(T+1)//2
    idx={r['round']:i for i,r in enumerate(h)}
    loc=np.array([max(idx[r] for r in m['rounds']) for m in o['memories']]); age=loc/max(T-1,1)
    early=(loc<cutoff).astype(float);occ=np.array([len(m['rounds']) for m in o['memories']],float)
    d='D'*n; costs={a:rs[0]['cost'] for a,rs in allocs.items()}; full=costs['F:'+d];recent=costs['R:'+d]; allv=costs['F:'+'L'*n]-full
    single=np.array([costs['F:'+d[:i]+'L'+d[i+1:]]-full for i in range(n)])
    assert allv==single.sum() and allv>0
    # Fixed scaling; no statistics estimated from held-out rewards or queries.
    context=np.array([1,n/5,T/25,full/10000,early.mean(),recent/full])
    meta={}
    for a in sorted(allocs):
        mode,mask=a.split(':'); f=float(mode=='F'); keep=np.array([v=='L' for v in mask]); count=int(keep.sum()); frac=count/n
        rec=float(age[keep].sum()/n); old=float(early[keep].sum()/n); vc=float(single[keep].sum()/allv); occurrence=float(occ[keep].sum())
        # A compact, signed model: no monotonicity assumption and no target task information.
        features=np.array([1,f,frac,f*frac,float(count==n),f*float(count==n),old,f*old,rec,vc])
        meta[a]={'x':features,'cost':costs[a],'f':f,'count':count,'recency':rec,'occurrence':occurrence}
    return context,meta

def load(a):
    with zipfile.ZipFile(a.audit_zip) as z:
        b=z.read('scored_predictions.csv'); assert sha(b)==SCORED_SHA, 'Unexpected scored bank'
        rows=read_rows(b)
    with zipfile.ZipFile(a.prepared_zip) as z:
        b=z.read(next(n for n in z.namelist() if n.endswith('/observations.json')));assert sha(b)==OBS_SHA
        obs={r['episode_id']:r for r in json.loads(b)}
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r['episode_id']][r['allocation']].append(dict(q=r['query_id'],kind='VS' if r['point']=='VS' else 'other',score=float(r['score']),flag=r['flagged']=='True',cost=int(r['memory_bytes'])))
    bank={}
    for e,allocs in sorted(groups.items()):
        o=obs[e];n=len(o['memories']); assert len(allocs)==2*(n+2)
        qsets=[{(r['q'],r['kind'],r['flag']) for r in rs} for rs in allocs.values()];assert all(s==qsets[0] for s in qsets)
        context,meta=build_features(o,allocs)
        bank[e]={'scenario':o['scenario'],'context':context,'meta':meta,'reward':allocs}
    assert len(bank)==len({v['scenario'] for v in bank.values()})==5
    return bank

def truth(ep,exclude=False):
    return {a:[r for r in rs if not (exclude and r['flag'])] for a,rs in ep['reward'].items()}
def fit(source,exclude):
    x=[];y=[];w=[];task={k:([],[],[]) for k in ('VS','other')};cx=[];mix=[]
    for ep in source:
        rr=truth(ep,exclude); one=next(iter(rr.values())); cx.append(ep['context']);mix.append(np.mean([r['kind']=='VS' for r in one]))
        for a,rs in rr.items():
            v=ep['meta'][a]['x'];x.append(v);y.append(np.mean([r['score'] for r in rs]));w.append(1/len(rr))
            for k,(tx,ty,tw) in task.items():
                s=[r['score'] for r in rs if r['kind']==k]
                if s:tx.append(v);ty.append(np.mean(s));tw.append(1/len(rr))
    direct=ridge(x,y,w);heads={k:ridge(*v) for k,v in task.items()};mix_beta=ridge(cx,mix,[1]*len(cx))
    return direct,heads,float(np.mean(mix)),mix_beta

def scores(model,context,meta):
    direct,heads,pglobal,beta=model; pcontext=float(np.clip(context@beta,0,1)); X=np.array([v['x'] for v in meta.values()]); u=np.clip(X@direct,0,1);uv=np.clip(X@heads['VS'],0,1);ut=np.clip(X@heads['other'],0,1)
    return dict(direct_ridge=dict(zip(meta,u)),conditional_global_mix=dict(zip(meta,pglobal*uv+(1-pglobal)*ut)),distribution_aware=dict(zip(meta,pcontext*uv+(1-pcontext)*ut))),pglobal,pcontext

def pick(method,feasible,meta,pred):
    def key(a):
        m=meta[a];cost=m['cost'];f=m['f'];count=m['count'];rec=m['recency'];occ=m['occurrence']
        if method=='text_only':return (-f,count,cost,a)
        if method=='text_first_cost':return (-f,-count,cost,a)
        if method=='text_first_recency':return (-f,-count,-rec,cost,a)
        if method=='text_first_occurrence':return (-f,-count,-occ,-rec,cost,a)
        if method=='visual_first':return (-count,-f,cost,a)
        return (-float(pred[method][a]),cost,a)
    return min(feasible,key=key)
def plan(model,context,meta):
    pred,pg,pc=scores(model,context,meta); budgets=sorted({m['cost'] for m in meta.values()});choices=[]
    for b in budgets:
        feasible=[a for a,m in meta.items() if m['cost']<=b]
        for method in METHODS:
            a='UNIFORM_EXPECTATION' if method=='uniform_feasible' else pick(method,feasible,meta,pred)
            choices.append((b,method,a,tuple(feasible)))
    return pred,pg,pc,choices

def run(bank,exclude):
    decisions=[];predictions=[];mixrows=[]
    for e,ep in bank.items():
        source=[v for k,v in bank.items() if v['scenario']!=ep['scenario']];assert len(source)==4
        model=fit(source,exclude)
        # Plan receives only metadata and trained weights, before target rewards are read.
        pred,pg,pc,choices=plan(model,ep['context'],ep['meta']); assert choices==plan(model,ep['context'].copy(),ep['meta'])[3]
        rr=truth(ep,exclude);actual={a:np.mean([r['score'] for r in rs]) for a,rs in rr.items()}; observed_mix=np.mean([r['kind']=='VS' for r in next(iter(rr.values()))])
        mixrows.append(dict(episode_id=e,global_mix=pg,predicted_mix=pc,observed_mix=observed_mix))
        for method,ps in pred.items():
            for a,v in ps.items():predictions.append(dict(episode_id=e,method=method,allocation=a,predicted_utility=v,actual_utility=actual[a],squared_error=(v-actual[a])**2))
        for b,method,a,feasible in choices:
            oracle=max(actual[s] for s in feasible);u=np.mean([actual[s] for s in feasible]) if a=='UNIFORM_EXPECTATION' else actual[a];c=np.mean([ep['meta'][s]['cost'] for s in feasible]) if a=='UNIFORM_EXPECTATION' else ep['meta'][a]['cost']
            decisions.append(dict(episode_id=e,method=method,budget_bytes=b,feasible_count=len(feasible),allocation=a,cost_bytes=c,utility=u,oracle=oracle,regret=oracle-u))
    summ=[];episode=[]
    for method in METHODS:
        for name,subset in [('all_breakpoints',decisions),('nontrivial_breakpoints',[r for r in decisions if r['feasible_count']>1])]:
            means=[]
            for e in bank:
                rows=[r for r in subset if r['method']==method and r['episode_id']==e];means.append(dict(episode_id=e,method=method,budget_set=name,regret=np.mean([r['regret'] for r in rows]),utility=np.mean([r['utility'] for r in rows]),n=len(rows)))
            episode.extend(means);mse=[r['squared_error'] for r in predictions if r['method']==method]; macro_mse=np.mean([np.mean([r['squared_error'] for r in predictions if r['method']==method and r['episode_id']==e]) for e in bank]) if mse else ''
            summ.append(dict(method=method,budget_set=name,regret=np.mean([r['regret'] for r in means]),utility=np.mean([r['utility'] for r in means]),mse=macro_mse))
    return decisions,predictions,mixrows,summ,episode

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-zip',type=Path,required=True);p.add_argument('--prepared-zip',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results/memgallery/task_distribution_development'));a=p.parse_args();bank=load(a)
    for name,exclude in [('all',False),('exclude_flagged',True)]:
        path=a.output/name;path.mkdir(parents=True,exist_ok=True);data=run(bank,exclude)
        for fn,rs in zip(['decisions','predictions','task_mix','summary','episode_summary'],data):write(path/(fn+'.csv'),rs)
        print(name)
        for r in data[3]:
            if r['budget_set']=='nontrivial_breakpoints': print(f"{r['method']:25s} regret={r['regret']:.6f} utility={r['utility']:.6f}")
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'config.json').write_text(json.dumps(dict(protocol='development LOSO, five disjoint scenarios, sparse observed allocations only',ridge=RIDGE,score_sha256=SCORED_SHA,observation_sha256=OBS_SHA,task_types=['VS','other'],budgets='all unique observed costs, macro over scenarios; nontrivial excludes singleton feasible sets',methods=METHODS,caveat='No independent test; no refit or selection on held-out rewards within folds; hyperparameters chosen in development; no query metadata used for prediction'),indent=2)+'\n')

SCORED_SHA='aa2313dd31a92a2ac87992b4dcd7748efcba340708cee1addcf56fd0e0f4ab50'
OBS_SHA='b0161836402901ed560de7afef63ff5a6a5841265bee19a584bf6d0981ac993c'
if __name__=='__main__':main()
