"""BAMO contextual utility: metadata-only development pilot.
Run with train/validation only. No image files, VLM calls, or test rewards needed.
Fixed regularization and model definitions, selection by validation regret.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

VERSION = 'mmdu-contextual-utility-metadata-v1'
PROTOCOL = 'mmdu-contextual-bank-v1'
BUDGETS = (0.10, 0.25, 0.50, 0.75)
RIDGE = 0.03
HIGH_L1 = 0.01
# Each tuple: name, feature set, link, centered-loss weight, high-order L1.
METHODS = (
    ('global_additive', 'global_additive', 'clip', 0., 0.),
    ('global_pairwise', 'global_pairwise', 'clip', 0., 0.),
    ('bounded_global_additive', 'global_additive', 'sigmoid', 0., 0.),
    ('bounded_global_pairwise', 'global_pairwise', 'sigmoid', 0., 0.),
    ('contextual_additive', 'contextual_additive', 'clip', 0., 0.),
    ('contextual_pairwise', 'contextual_pairwise', 'clip', 0., 0.),
    ('bounded_contextual_pairwise', 'contextual_pairwise', 'sigmoid', 0., 0.),
    ('centered_contextual_pairwise', 'contextual_pairwise', 'clip', 0.5, 0.),
    ('dense_high_order', 'high', 'clip', 0., 0.),
    ('sparse_high_residual', 'high', 'clip', 0., HIGH_L1),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def history_text(o, full=True):
    return '\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}" +
                      (f"\nAssistant: {r['answer']}" if full else '') for r in o['history'])


def all_states(n):
    return [(t, ''.join(a)) for a in itertools.product('DL', repeat=n) for t in (0, 1)]


def state_key(condition, allocation):
    require(condition in ('full', 'question_only'), 'Invalid text condition')
    return (int(condition == 'full'), allocation)


def verify_plan(bank, observations):
    path = bank/'split_plan.json'
    plan = load(path)
    require(plan['protocol'] == PROTOCOL, 'Unexpected plan protocol')
    require(sha(observations.read_bytes()) == plan['source']['observations.json'], 'Observation hash mismatch')
    obs = {str(o['episode_id']): o for o in load(observations)}
    seen_ids, seen_groups, seen_hashes = set(), set(), set()
    require(set(plan['manifest']) == {'train','validation','test'}, 'Unexpected splits')
    for split, count in [('train',12),('validation',2),('test',4)]:
        entries = plan['manifest'][split]
        require(len(entries) == count, f'Wrong episode count: {split}')
        for m in entries:
            eid = m['episode_id']; o = obs[eid]; n = m['n']
            hashes = {im['sha256'] for im in m['images']}
            require(eid not in seen_ids and eid not in plan['excluded_development_ids'], 'Episode overlap')
            require(m['path_group'] not in seen_groups and not hashes & seen_hashes and len(hashes)==n, 'Group/image overlap')
            require(o['path_group']==m['path_group'] and o['cutoff_turn']==m['cutoff_turn'], 'Observation mismatch')
            require(len(o['memories'])==n==len(m['images']), 'Image cardinality mismatch')
            require([im['image_id'] for im in o['memories']]==[im['image_id'] for im in m['images']], 'Image order mismatch')
            require([im['path'] for im in o['memories']]==[im['source_path'] for im in m['images']], 'Image path mismatch')
            require(all(r['turn']<=o['cutoff_turn'] for r in o['history']), 'Future history leak')
            require(len(m['query_turns'])==len(set(m['query_turns']))==2 and min(m['query_turns'])>o['cutoff_turn'], 'Invalid query turns')
            require(len(history_text(o).encode())-len(history_text(o,False).encode())==m['text_increment_bytes'], 'Text cost mismatch')
            require(len(history_text(o,False).encode())==m['question_only_bytes'], 'Base text cost mismatch')
            require(m['low_bytes']==[im['representations']['L']['bytes'] for im in m['images']] and min(m['low_bytes'])>0, 'Image cost mismatch')
            states = [state_key(*a) for a in m['states']]
            require(len(states)==len(set(states)) and set(states)<=set(all_states(n)), 'Bad states')
            if split=='train':
                require(len(states)==8 and n in (3,4,5), 'Bad training states')
                vis = sorted({a for _,a in states})
                require(len(vis)==4 and vis[0]=='D'*n and vis[-1]=='L'*n and all(x!=y for x,y in zip(vis[1],vis[2])), 'Bad complementary masks')
            else:
                require(n==3 and set(states)==set(all_states(n)), 'Incomplete evaluation cube')
            seen_ids.add(eid); seen_groups.add(m['path_group']); seen_hashes.update(hashes)
    return plan, obs, sha(path.read_bytes())


def load_split(bank, plan, obs, plan_hash, split):
    """Read only the requested split's labels. Exclude whole queries, never cells."""
    entries = plan['manifest'][split]; batch_size = 3 if split=='train' else 1
    result, provenance = [], {}
    for b in range(math.ceil(len(entries)/batch_size)):
        d = bank/split/f'batch_{b:02d}'
        chosen = entries[b*batch_size:(b+1)*batch_size]
        cp = d/'config.json'; mp = d/'review_mapping.csv'; op = d/'review_blind.csv'
        rp = d/f'review_blind_contextual_{split}_batch_{b:02d}_scored.csv'
        cfg = load(cp)
        require(cfg['protocol']==PROTOCOL and cfg['split']==split and cfg['batch']==b and cfg['plan_sha256']==plan_hash and cfg['manifest']==chosen, f'Config mismatch {d}')
        maps, original, reviews = map(read_csv,(mp,op,rp))
        mm = {r['review_id']:r for r in maps}; oo = {r['review_id']:r for r in original}; rr = {r['review_id']:r for r in reviews}
        require(len(mm)==len(maps)==len(oo)==len(original)==len(rr)==len(reviews) and set(mm)==set(oo)==set(rr), f'Review join mismatch {d}')
        require(set(cfg['order'])=={r['case_id'] for r in maps}==set(cfg['prompt_hashes']) and len(cfg['order'])==len(maps), f'Case join mismatch {d}')
        for rid,r in rr.items():
            require(set(r)==set(oo[rid]) and all(r[k]==oo[rid][k] for k in r if k not in ('score','query_eligible','notes')), 'Original review content changed')
        expected = {(m['episode_id'],int(q),t,a) for m in chosen for q in m['query_turns'] for t,a in [state_key(*s) for s in m['states']]}
        actual = set()
        for m in chosen:
            eid=m['episode_id']; o=obs[eid]; cells={}; flags=set(); eligibility=defaultdict(set)
            questions=defaultdict(set)
            for rid, row in mm.items():
                if row['episode_id']!=eid: continue
                r=rr[rid]; turn=int(row['turn']); t,a=state_key(row['condition'],row['allocation'])
                key=(eid,turn,t,a)
                require(key in expected and key not in actual, 'Duplicate or unexpected cell'); actual.add(key)
                require(r['episode_id']==eid and int(r['turn'])==turn and r['history']==history_text(o), 'Review observation mismatch')
                cid=sha(json.dumps([PROTOCOL,eid,turn,row['condition'],a]).encode())[:24]
                require(row['case_id']==cid and rid==sha(f"{PROTOCOL}:review:{plan['selection_seed']}:{cid}".encode())[:24], 'Review ID hash mismatch')
                require(int(row['memory_bytes'])==sum(c for x,c in zip(a,m['low_bytes']) if x=='L'), 'Mapping cost mismatch')
                questions[turn].add((r['question'],r['reference_answer']))
                require(r['query_eligible'] in ('0','1'), 'Invalid eligibility')
                eligible=int(r['query_eligible']); eligibility[turn].add(eligible)
                if eligible:
                    score=float(r['score']); require(score in (0.,0.5,1.), 'Invalid score'); cells[(turn,t,a)]=score
                if 'REVIEW:' in r['notes'].upper(): flags.add(turn)
            require(all(len(v)==1 for v in eligibility.values()) and all(len(v)==1 for v in questions.values()), 'Inconsistent query metadata')
            turns=[q for q in m['query_turns'] if eligibility[q]=={1}]
            require(turns, f'No eligible queries {eid}')
            result.append(dict(m=m,o=o,states=[state_key(*s) for s in m['states']],cells=cells,turns=turns,flags=flags))
        require(actual==expected, 'Incomplete batch')
        for p in (cp,mp,op,rp): provenance[str(p.relative_to(bank))]=sha(p.read_bytes())
    return result, provenance


def labels(e, exclude=False):
    turns=[q for q in e['turns'] if not (exclude and q in e['flags'])]
    if not turns: return None
    return np.array([np.mean([e['cells'][q,t,a] for q in turns]) for t,a in e['states']])


def context(e):
    """All features are computed before the memory decision; no target text."""
    m,o=e['m'],e['o']; n=m['n']; cutoff=max(1,o['cutoff_turn'])
    refs=np.zeros(n); last=np.array([im['introduced_turn'] for im in o['memories']],float)
    for r in o['history']:
        for k in re.findall(r'\bimage\s*#?\s*(\d+)\b',r['answer'],flags=re.I):
            i=int(k)-1
            if 0<=i<n: refs[i]+=1; last[i]=max(last[i],r['turn'])
        for k in re.findall(r'\bimage\s*#?\s*(\d+)\b',r['question'],flags=re.I):
            i=int(k)-1
            if 0<=i<n: last[i]=max(last[i],r['turn'])
    coverage=refs/(1+refs) # explicit mentions, not semantic coverage
    recent=last/cutoff
    pos=np.arange(n)/max(1,n-1)
    cost=np.array(m['low_bytes'],float); cost=cost/cost.max()
    v=np.stack([coverage,recent,pos,cost],axis=1)
    return v-v.mean(axis=0), math.log1p(m['text_increment_bytes'])/math.log1p(65536), n/5, float(coverage.mean())


def features(e, state):
    t,a=state; n=e['m']['n']; x=np.array([s=='L' for s in a],float); k=int(x.sum())
    f=k/n; p=math.comb(k,2)/math.comb(n,2); h=math.comb(k,3)/math.comb(n,3)
    v,tl,ns,coverage=context(e)
    c=x@v/n
    ps=list(itertools.combinations(range(n),2)); pp=sum(x[i]*x[j]*abs(v[i,0]-v[j,0]) for i,j in ps)/len(ps)
    # Low-dimensional shared, normalized sums instead of separate image-position coefficients.
    out={'text':t,'fraction':f,'visual_pair':p,'text_visual':t*f,
         'text_size':tl,'memory_count':ns,'mean_answer_mentions':coverage,
         'text_x_size':t*tl,'fraction_x_count':f*ns,
         'unary_mentions':c[0],'unary_recency':c[1],'unary_position':c[2],'unary_cost':c[3],
         'text_x_mentions':t*c[0],'text_x_recency':t*c[1],'text_visual_x_size':t*f*tl,'pair_mention_gap':pp,
         'high_text_pair':t*p,'high_visual_triple':h,'high_text_triple':t*h,'high_text_pair_gap':t*pp}
    return out


SETS={
    'global_additive':['text','fraction'],
    'global_pairwise':['text','fraction','visual_pair','text_visual'],
}
SETS['contextual_additive']=SETS['global_additive']+['text_size','memory_count','mean_answer_mentions','text_x_size','fraction_x_count','unary_mentions','unary_recency','unary_position','unary_cost']
SETS['contextual_pairwise']=SETS['contextual_additive']+['visual_pair','text_visual','text_x_mentions','text_x_recency','text_visual_x_size','pair_mention_gap']
SETS['high']=SETS['contextual_pairwise']+['high_text_pair','high_visual_triple','high_text_triple','high_text_pair_gap']


def matrix(e, names):
    return np.array([[features(e,s)[k] for k in names] for s in e['states']],float)


def rank_row(scope, X):
    s=np.linalg.svd(X,compute_uv=False); rank=int(np.linalg.matrix_rank(X)); cols=X.shape[1]
    return dict(scope=scope,rows=X.shape[0],columns=cols,rank=rank,nullity=cols-rank,
                effective_condition=float(s[0]/s[rank-1]) if rank else '',
                singular_values=';'.join(f'{v:.8g}' for v in s))


def audit(episodes):
    rows=[]; correlations=[]
    for e in episodes:
        n=e['m']['n']; x=np.array([[t]+[int(c=='L') for c in a] for t,a in e['states']])
        for order in (1,2,n+1):
            X=np.stack([np.prod(x[:,s],axis=1) for k in range(order+1) for s in itertools.combinations(range(n+1),k)],axis=1)
            rows.append(rank_row(f"episode_{e['m']['episode_id']}_order_{order}",X))
    for name,names in SETS.items():
        X=np.concatenate([matrix(e,names) for e in episodes]); mu=X.mean(0); sd=np.maximum(X.std(0),.1)
        Z=(X-mu)/sd
        rows.append(rank_row('shared_raw_'+name,np.column_stack([np.ones(len(X)),X])))
        rows.append(rank_row('shared_scaled_'+name,np.column_stack([np.ones(len(Z)),Z])))
        for i,j in itertools.combinations(range(len(names)),2):
            if X[:,i].std()>1e-10 and X[:,j].std()>1e-10:
                r=float(np.corrcoef(X[:,i],X[:,j])[0,1])
                if abs(r)>=.90: correlations.append(dict(model=name,feature_a=names[i],feature_b=names[j],correlation=r))
    return rows, correlations


def fit(episodes, spec, exclude=False):
    name,kind,link,center,l1=spec; names=SETS[kind]; blocks=[(matrix(e,names),labels(e,exclude)) for e in episodes if labels(e,exclude) is not None]
    require(blocks, 'No usable training episodes')
    raw=np.concatenate([x for x,y in blocks]); y=np.concatenate([y for x,y in blocks]); mu=raw.mean(0); sd=np.maximum(raw.std(0),.1)
    X=np.column_stack([np.ones(len(raw)),(raw-mu)/sd]); sizes=[len(y) for x,y in blocks]; starts=np.cumsum([0]+sizes)
    weights=np.concatenate([np.full(n,1/(len(sizes)*n)) for n in sizes]); penalty=np.r_[0.,np.ones(len(names))]*RIDGE
    lasso=np.r_[0.,[l1 if k.startswith('high_') else 0. for k in names]]
    def centered(v):
        out=v.copy()
        for a,b in zip(starts[:-1],starts[1:]): out[a:b]-=out[a:b].mean(axis=0)
        return out
    if link=='sigmoid':
        def fun(w):
            p=expit(X@w); r=p-y
            return .5*np.dot(weights,r*r)+.5*np.dot(penalty,w*w), X.T@(weights*r*p*(1-p))+penalty*w
        opt=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-13,'gtol':1e-9})
        require(opt.success, f'Optimizer failed {name}: {opt.message}'); w=opt.x
    else:
        Xc=centered(X); yc=centered(y)
        H=(1-center)*(X.T@(weights[:,None]*X))+center*(Xc.T@(weights[:,None]*Xc))+np.diag(penalty)
        b=(1-center)*(X.T@(weights*y))+center*(Xc.T@(weights*yc))
        if not l1: w=np.linalg.solve(H,b)
        else:
            step=1/np.linalg.eigvalsh(H)[-1]; w=np.zeros(len(b)); z=w.copy(); q=1.
            for _ in range(20000):
                v=z-step*(H@z-b); new=np.sign(v)*np.maximum(np.abs(v)-step*lasso,0); q2=(1+math.sqrt(1+4*q*q))/2
                z=new+(q-1)/q2*(new-w); w=new; q=q2
                v=w-step*(H@w-b); prox=np.sign(v)*np.maximum(np.abs(v)-step*lasso,0)
                if np.max(np.abs(w-prox))/step<1e-8: break
            else: raise RuntimeError('FISTA failed to converge')
    return dict(method=name,feature_set=kind,link=link,center_weight=center,l1=l1,ridge=RIDGE,names=names,mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist())


def predict(e,model):
    X=matrix(e,model['names']); w=np.array(model['weights']); z=w[0]+((X-np.array(model['mean']))/np.array(model['scale']))@w[1:]
    return expit(z) if model['link']=='sigmoid' else np.clip(z,0,1)


def costs(e):
    m=e['m']; return np.array([t*m['text_increment_bytes']+sum(c for a,c in zip(s,m['low_bytes']) if a=='L') for t,s in e['states']])


def choose(p,c,feasible):
    return min(feasible,key=lambda i:(-round(float(p[i]),12),int(c[i]),i))


def evaluate(episodes,models,scenario='all'):
    cases=[]; predrows=[]; epmetrics=[]
    for e in episodes:
        y=labels(e,scenario!='all')
        if y is None: continue
        eid=e['m']['episode_id']; c=costs(e); require(len(y)==2**(e['m']['n']+1),'Evaluation requires full cube')
        preds={m['method']:predict(e,m) for m in models}
        for name,p in preds.items():
            epmetrics.append(dict(scenario=scenario,episode_id=eid,method=name,mse=float(np.mean((p-y)**2)),centered_mse=float(np.mean(((p-p.mean())-(y-y.mean()))**2))))
            for (t,a),u,pr,co in zip(e['states'],y,p,c):
                predrows.append(dict(scenario=scenario,episode_id=eid,method=name,text=t,allocation=a,cost=int(co),utility=float(u),prediction=float(pr)))
        t=np.array([s[0] for s in e['states']]); n=e['m']['n']; x=np.array([[a=='L' for a in s[1]] for s in e['states']],float); k=x.sum(1)
        v,_,_,_=context(e); recent=x@(v[:,1]+1)/n; mention=x@(v[:,0]+1)/n
        baseline={'max_count':t+k,'text_first':t*(n+1)+k,'visual_first':k*(2)+t,'recency':t+recent,'mention_salience':t+mention,'no_optional_memory':-(t+k)}
        for frac in BUDGETS:
            budget=int(math.floor(c.max()*frac)); feasible=np.flatnonzero(c<=budget); oracle=choose(y,c,feasible); maxc=choose(baseline['max_count'],c,feasible)
            headroom=float(y[oracle]-y[maxc]); informative=bool(np.ptp(y[feasible])>1e-12)
            for name,p in {**baseline,**preds,'uniform_feasible':None}.items():
                if p is None:
                    u=float(y[feasible].mean()); used=float(c[feasible].mean()); selection='expected_uniform'
                else:
                    i=choose(p,c,feasible); u=float(y[i]); used=float(c[i]); selection=f'{e["states"][i][0]}:{e["states"][i][1]}'
                cases.append(dict(scenario=scenario,episode_id=eid,budget_fraction=frac,budget=budget,method=name,selected=selection,used_bytes=used,utility=u,oracle_utility=float(y[oracle]),regret=float(y[oracle]-u),feasible=len(feasible),informative=int(informative),max_count_headroom=headroom))
    summaries=[]
    for name in sorted({r['method'] for r in cases}):
        d=[r for r in cases if r['method']==name]; em=[r for r in epmetrics if r['method']==name]; inf=[r for r in d if r['informative']]; head=[r for r in d if r['max_count_headroom']>1e-12]
        avg=lambda rows,k:float(np.mean([r[k] for r in rows])) if rows else ''
        summaries.append(dict(scenario=scenario,method=name,episodes=len({r['episode_id'] for r in d}),decisions=len(d),informative=len(inf),max_count_headroom_cases=len(head),mse=avg(em,'mse'),centered_mse=avg(em,'centered_mse'),utility=avg(d,'utility'),regret=avg(d,'regret'),informative_regret=avg(inf,'regret'),headroom_regret=avg(head,'regret'),mean_budget_utilization=float(np.mean([r['used_bytes']/r['budget'] if r['budget'] else 0 for r in d]))))
    return cases,summaries,predrows


def endpoint_rows(episodes):
    out=[]
    for e in episodes:
        y=labels(e); d=dict(zip(e['states'],y)); n=e['m']['n']; D='D'*n; L='L'*n
        out.append(dict(episode_id=e['m']['episode_id'],n=n,question_D=d[0,D],full_D=d[1,D],question_L=d[0,L],full_L=d[1,L],interaction=d[1,L]-d[1,D]-d[0,L]+d[0,D],utility_range=float(np.ptp(y)),flagged_queries=';'.join(map(str,sorted(e['flags'])))))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,required=True); parser.add_argument('--observations',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evaluate-test', action='store_true', help='Evaluate frozen models; never refit or select on test')
    parser.add_argument('--lock',type=Path,help='Existing model_lock.json for test-only evaluation')
    args=parser.parse_args(); plan,obs,ph=verify_plan(args.bank,args.observations)
    if args.evaluate_test:
        require(args.lock is not None, '--evaluate-test requires --lock')
        artifact=load(args.lock)
        require(artifact['protocol']==VERSION and artifact['plan_sha256']==ph and artifact['observation_sha256']==plan['source']['observations.json'] and artifact['script_sha256']==sha(Path(__file__).read_bytes()) and artifact['budgets']==list(BUDGETS), 'Model lock provenance mismatch')
        for rel,digest in artifact['source_hashes'].items():
            require(sha((args.bank/rel).read_bytes())==digest, f'Locked source changed: {rel}')
        require(not (args.output/'model_lock.json').exists(), 'Use a separate test output directory')
        test,pt=load_split(args.bank,plan,obs,ph,'test')
        cases,summary,pred=evaluate(test,artifact['models'])
        ac,asum,ap=evaluate(test,artifact['sensitivity_models'],'exclude_flagged_queries')
        args.output.mkdir(parents=True,exist_ok=True)
        write_csv(args.output/'test_decisions.csv',cases+ac); write_csv(args.output/'test_summary.csv',summary+asum); write_csv(args.output/'test_predictions.csv',pred+ap)
        write_json(args.output/'test_provenance.json',dict(lock_sha256=sha(args.lock.read_bytes()),source_hashes=pt,selected_learned_method=artifact['selected_learned_method']))
        print('FROZEN TEST EVALUATION | no refitting, no test selection; selected:',artifact['selected_learned_method'])
        for r in summary: print(f"{r['method']:30s} MSE={r['mse'] if r['mse']=='' else format(r['mse'],'.6f')} regret={r['regret']:.6f} utility={r['utility']:.6f}")
        print('Saved:',args.output)
        return
    require(args.lock is None, '--lock is only for test evaluation')
    require(not (args.output/'model_lock.json').exists(), 'Existing model lock; use a new output directory to avoid replacing a frozen experiment')
    train,pr=load_split(args.bank,plan,obs,ph,'train'); val,pv=load_split(args.bank,plan,obs,ph,'validation')
    print(f'BANK VERIFIED | train={len(train)} episodes/{sum(len(e["states"]) for e in train)} allocations; validation={len(val)} episodes/{sum(len(e["states"]) for e in val)} allocations')
    print('TEST REWARDS NOT READ; metadata-only features; fixed regularization')
    ranks,corr=audit(train)
    for r in ranks:
        if r['scope'].startswith('shared_scaled'): print(f"{r['scope']:35s} rank={r['rank']}/{r['columns']} effective_condition={r['effective_condition']:.3f}")
    models=[fit(train,s) for s in METHODS]; cases,summary,pred=evaluate(val,models)
    # No validation hyperparameter search; select among the fixed learned methods only.
    learned=[r for r in summary if r['mse']!='']; winner=min(learned,key=lambda r:(round(r['regret'],12),r['centered_mse'],len(next(m['names'] for m in models if m['method']==r['method'])),r['method']))
    print('VALIDATION (all labels, 2 episodes, descriptive)')
    for r in summary:
        print(f"{r['method']:30s} MSE={r['mse'] if r['mse']=='' else format(r['mse'],'.6f')} regret={r['regret']:.6f} utility={r['utility']:.6f} informative={r['informative']}/{r['decisions']}")
    print('Selected learned method:',winner['method'])
    # Sensitivity: exclude entire flagged queries, refit on remaining train queries.
    alt=[fit(train,s,exclude=True) for s in METHODS]; ac,asum,ap=evaluate(val,alt,'exclude_flagged_queries')
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'design_ranks.csv',ranks); write_csv(out/'feature_correlations.csv',corr)
    write_csv(out/'train_endpoints.csv',endpoint_rows(train)); write_csv(out/'validation_endpoints.csv',endpoint_rows(val))
    write_csv(out/'validation_decisions.csv',cases+ac); write_csv(out/'validation_summary.csv',summary+asum); write_csv(out/'validation_predictions.csv',pred+ap)
    artifact=dict(protocol=VERSION,plan_sha256=ph,observation_sha256=plan['source']['observations.json'],source_hashes={**pr,**pv},budgets=list(BUDGETS),selected_learned_method=winner['method'],models=models,sensitivity_models=alt,feature_scope='history text references, recency, position and storage metadata only',selection_rule='minimum validation regret, then centered MSE, feature count, name',script_sha256=sha(Path(__file__).read_bytes()))
    write_json(out/'model_lock.json',artifact)
    print('Sensitivity validation episodes:',len({r['episode_id'] for r in ac}))
    print('Saved:',out)


if __name__=='__main__':
    main()
