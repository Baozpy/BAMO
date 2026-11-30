#!/usr/bin/env python3
"""Finite-probe multi-budget regret certification and acquisition replay.
Uses anonymous cached development probe indices; not a history-only policy.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import zipfile
import numpy as np

EPS = 1e-10
FRACTIONS = (0., .1, .25, .5, .75, 1.)
RADII = (0., .25, .5, 1.)
RHO = .5
SEEDS = tuple(range(2026, 2046))
METHODS = ('random_cell', 'balanced_cell', 'budget_exposure_cell', 'single_budget_witness', 'shared_upper_witness', 'shared_budget_witness')
STATIC = ('random_cell', 'balanced_cell', 'budget_exposure_cell')
INPUTS = {
    'train': ('results/scored_predictions.csv', 'results/all/decisions.csv', 552, 92, 'cdef8abd298112fe9be9133cfd17a6a129f3591a9d79cece97840eb700bc3c13'),
    'validation': ('scored_predictions.csv', 'all/decisions.csv', 378, 86, 'adc3e0c2f057c28d632fb4a974b4afe0dce54b38042b346b6faa09b85be40659'),
}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def readcsv(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))

def writecsv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def load(split, path):
    score_path, decision_path, count, n_alloc, sha = INPUTS[split]
    check(digest(path) == sha, f'Unexpected {split} audit SHA-256')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None, 'Corrupt audit ZIP')
        rows, decisions = readcsv(z, score_path), readcsv(z, decision_path)
    check(len(rows) == count, 'Unexpected reward count')
    groups = defaultdict(list)
    for r in rows:
        groups[r['episode_id']].append(r)
    baselines = {(r['episode_id'], int(r['budget'])): r['allocation'] for r in decisions
                 if r['method'] == 'text_first_lexical_coverage'}
    episodes = []
    for episode, records in sorted(groups.items()):
        costs, cells = {}, {}
        queries = sorted({r['query_id'] for r in records})
        for r in records:
            a, c, y = r['allocation'], int(r['memory_bytes']), float(r['score'])
            check(a not in costs or costs[a] == c, 'Inconsistent cost')
            costs[a] = c
            key = a, r['query_id']
            check(key not in cells and y in (0., .5, 1.), 'Invalid reward cell')
            cells[key] = y
        arms = sorted(costs, key=lambda a: (costs[a], a))
        c = np.array([costs[a] for a in arms])
        R = np.array([[cells[a,q] for q in queries] for a in arms])
        check(R.size == len(records), 'Nonrectangular reward table')
        budgets = sorted(set(c.tolist()))
        check(budgets[0] == 0 and budgets[-1] > 0, 'Invalid budget domain')
        domain = []
        for i,b in enumerate(budgets):
            f = np.flatnonzero(c <= b)
            w = (budgets[i+1]-b)/budgets[-1] if i+1 < len(budgets) else 0.
            base = arms.index(baselines[episode,b])
            check(base in f, 'Infeasible baseline')
            domain.append((b,f,w,base))
        check(abs(sum(d[2] for d in domain)-1.) < EPS, 'Invalid weights')
        episodes.append(dict(split=split, episode=episode, scenario=episode.split('::')[0], arms=arms, domain=domain, R=R))
    check(sum(len(e['arms']) for e in episodes)==n_alloc, 'Unexpected allocation count')
    return episodes

def contrast(L,H,rho):
    # Upper pairwise reward contrast; diagonal cancels exactly.
    d = H[None,:,:] - L[:,None,:]
    ix = np.arange(L.shape[0]); d[ix,ix,:] = 0.
    return (1-rho)*d.mean(axis=2)+rho*d.max(axis=2), d

def choose(v,f,base):
    ties = f[v <= v.min()+EPS]
    return int(base if base in ties else ties[0])

def state(L,H,domain,rho):
    upper,ud = contrast(L,H,rho)
    lower,ld = contrast(H,L,rho)
    states=[]
    for b,f,w,base in domain:
        ix=np.ix_(f,f)
        u,l=upper[ix].max(axis=1),lower[ix].max(axis=1)
        a=choose(u,f,base)
        U,V=float(u.min()),float(l.min())
        check(U+EPS>=V,'Inverted certificate')
        states.append((b,f,w,base,a,U,V,u,l))
    return states,upper,lower,ud,ld

def witness_row(score,matrix,diffs,i,f,rho,w):
    vals=matrix[i,f]
    ties=f[vals>=vals.max()-EPS]
    for j in ties:
        if i==j:
            continue
        d=diffs[i,j]; qs=d>=d.max()-EPS
        weight=((1-rho)/len(qs)+rho*qs.astype(float)/qs.sum())*w/len(ties)
        score[i]+=weight; score[j]+=weight

def select(L,H,domain,rho,method):
    states,upper,lower,ud,ld=state(L,H,domain,rho)
    score=np.zeros_like(L)
    target=max(range(len(states)),key=lambda k:(states[k][2],-k)) if method=='single_budget_witness' else None
    for k,s in enumerate(states):
        b,f,w,base,a,U,V,u,l=s
        if len(f)<2 or U-V<=EPS or w<=0 or (target is not None and k!=target):
            continue
        witness_row(score,upper,ud,a,f,rho,w)
        if method != 'shared_upper_witness':
            optimistic=f[l<=V+EPS]
            for i in optimistic:
                witness_row(score,lower,ld,int(i),f,rho,w/len(optimistic))
    score*=H-L
    mask=H>L+EPS
    check(mask.any(),'No unobserved cell remains')
    if score.max()<=EPS:
        seen=~mask
        return min(map(tuple,np.argwhere(mask)),key=lambda ij:(int(seen[ij[0]].sum()),int(seen[:,ij[1]].sum()),ij))
    return tuple(np.argwhere(mask & (score>=score.max()-EPS))[0])

def exact(ep,rho):
    R=ep['R']; C,_=contrast(R,R,rho); mu=R.mean(axis=1)
    rows=[]
    for b,f,w,base in ep['domain']:
        v=C[np.ix_(f,f)].max(axis=1)
        a=choose(v,f,base); nominal=choose(-mu[f],f,base)
        r=lambda a:float(C[a,f].max())
        rows.append(dict(split=ep['split'],episode=ep['episode'],scenario=ep['scenario'],rho=rho,budget=b,weight=w,n_feasible=len(f),
            nominal_oracle=float(mu[f].max()),query_aware_oracle=float(R[f].max(axis=0).mean()),
            query_information_gap=float(R[f].max(axis=0).mean()-mu[f].max()),robust_oracle_regret=float(v.min()),
            nominal_oracle_robust_regret=r(nominal),lexical_robust_regret=r(base),
            robust_oracle_nominal_regret=float(mu[f].max()-mu[a]),lexical_nominal_regret=float(mu[f].max()-mu[base]),
            nominal_oracle_arm=ep['arms'][nominal],robust_oracle_arm=ep['arms'][a]))
    return rows

def checkpoint(ep,method,seed,fraction,n,L,H,C):
    states,*_=state(L,H,ep['domain'],RHO); mu=ep['R'].mean(axis=1)
    vals=[]
    for b,f,w,base,a,U,V,u,l in states:
        opt=float(C[np.ix_(f,f)].max(axis=1).min()); actual=float(C[a,f].max())
        gap=max(0.,U-V); excess=max(0.,actual-opt)
        check(V<=opt+EPS and actual<=U+EPS and excess<=gap+EPS,'Certificate violation')
        vals.append(dict(weight=w,gap=gap,actual=actual,excess=excess,robust_oracle=opt,upper=U,lower=V,
                         nominal=float(mu[f].max()-mu[a]),lexical=float(C[base,f].max()),certified_005=float(gap<=.05+EPS)))
    row=dict(split=ep['split'],episode=ep['episode'],scenario=ep['scenario'],method=method,seed=seed,fraction=fraction,observed=n,available=L.size)
    for key in ('gap','actual','excess','robust_oracle','upper','lower','nominal','lexical','certified_005'):
        row[key]=sum(x['weight']*x[key] for x in vals)
    return row

def replay(ep,method,seed,trace):
    R=ep['R']; n,q=R.shape; rng=np.random.default_rng(seed)
    L,H=np.zeros_like(R),np.ones_like(R); C,_=contrast(R,R,RHO)
    random_order=[np.unravel_index(k,R.shape) for k in rng.permutation(R.size)]
    per_row=[rng.permutation(q) for _ in range(n)]
    balanced_order=[(i,per_row[i][j]) for j in range(q) for i in rng.permutation(n)]
    exposure=np.zeros(n)
    for _,f,w,_ in ep['domain']:
        if len(f)>1:
            exposure[f]+=w
    exposure_order=sorted(random_order,key=lambda ij:-round(float(exposure[ij[0]]),12))
    out=[]; observed=0
    for frac in FRACTIONS:
        target=min(R.size,math.ceil(R.size*frac-EPS))
        while observed<target:
            if method=='random_cell': i,j=random_order[observed]
            elif method=='balanced_cell': i,j=balanced_order[observed]
            elif method=='budget_exposure_cell': i,j=exposure_order[observed]
            else: i,j=select(L,H,ep['domain'],RHO,method)
            check(H[i,j]>L[i,j]+EPS,'Duplicate acquisition')
            # Reveal the selected cell only after its index has been chosen.
            y=float(R[i,j]); L[i,j]=H[i,j]=y; observed+=1
            if method.endswith('witness'):
                trace.append(dict(split=ep['split'],episode=ep['episode'],method=method,step=observed,allocation=ep['arms'][i],probe_index=int(j),reward=y))
        row=checkpoint(ep,method,seed,frac,observed,L,H,C)
        check(not out or row['gap']<=out[-1]['gap']+EPS,'Nonmonotone certificate')
        out.append(row)
    check(out[-1]['gap']<EPS and out[-1]['excess']<EPS,'Full-label convergence failed')
    return out

def aggregate(rows,keys,metrics):
    nested=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows: nested[tuple(r[k] for k in keys)][r['scenario']][r['episode']].append(r)
    out=[]
    for group,scenarios in sorted(nested.items()):
        row=dict(zip(keys,group))
        for key in metrics:
            row[key]=float(np.mean([np.mean([np.mean([x[key] for x in rr]) for rr in eps.values()]) for eps in scenarios.values()]))
        row['scenarios']=len(scenarios); row['episodes']=sum(len(eps) for eps in scenarios.values()); out.append(row)
    return out

def selftest():
    count=0
    domain=[(1,np.array([0,1]),1.,0)]
    for partial in itertools.product((-1.,0.,1.),repeat=4):
        X=np.array(partial).reshape(2,2); L,H=np.maximum(0.,X),np.where(X<0.,1.,X)
        missing=np.flatnonzero(X.ravel()<0.); completions=[]
        for vals in itertools.product((0.,1.),repeat=len(missing)):
            y=X.copy().ravel(); y[missing]=vals; completions.append(y.reshape(2,2))
        for rho in RADII:
            s,u,l,*_=state(L,H,domain,rho)
            rr=np.array([contrast(y,y,rho)[0].max(axis=1) for y in completions])
            check(np.allclose(u.max(axis=1),rr.max(axis=0)) and np.allclose(l.max(axis=1),rr.min(axis=0)),'Tight arm-wise bounds failed')
            a=s[0][4]; check(np.all(rr[:,a]-rr.min(axis=1)<=s[0][5]-s[0][6]+EPS),'Certificate failed')
            count+=len(completions)
    check(state(np.zeros((3,4)),np.ones((3,4)),[(2,np.arange(3),1.,2)],.5)[0][0][4]==2,'Baseline fallback failed')
    print(f'Self-test: {count} exhaustive binary completion/radius cases; tight bounds and certificates passed.',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--train-audit',type=Path); p.add_argument('--validation-audit',type=Path); p.add_argument('--output',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    selftest()
    if a.self_test: return
    check(a.train_audit and a.validation_audit and a.output,'Both development audits and output are required')
    check(not a.output.exists(),'Refusing to overwrite existing output directory')
    episodes=load('train',a.train_audit)+load('validation',a.validation_audit)
    check(len(episodes)==10 and len({e['scenario'] for e in episodes})==9,'Unexpected episode inventory')
    check(not ({e['scenario'] for e in episodes if e['split']=='train'} & {e['scenario'] for e in episodes if e['split']=='validation'}),'Scenario overlap')
    a.output.mkdir(parents=True)
    config=dict(protocol='finite anonymous probe replay; NOT history-only generalization',train_sha256=digest(a.train_audit),validation_sha256=digest(a.validation_audit),rho=RHO,diagnostic_radii=RADII,fractions=FRACTIONS,random_seeds=SEEDS,budget_weights='exact byte-interval lengths; scenario macro',acquisition_cost='one label per cell; no new model calls',test_accessed=False, additional_controls='budget exposure and upper-only ablations added after preliminary development replay')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    diagnostics,dep,trace,replays=[],[],[],[]
    dm=('nominal_oracle','query_aware_oracle','query_information_gap','robust_oracle_regret','nominal_oracle_robust_regret','lexical_robust_regret','robust_oracle_nominal_regret','lexical_nominal_regret')
    for e in episodes:
        for rho in RADII:
            rows=exact(e,rho); diagnostics+=rows; dep.append(dict(split=e['split'],episode=e['episode'],scenario=e['scenario'],rho=rho,**{k:sum(r['weight']*r[k] for r in rows) for k in dm}))
        for m in METHODS:
            for seed in SEEDS if m in STATIC else SEEDS[:1]: replays+=replay(e,m,seed,trace)
        print(e['split'],e['episode'],e['R'].shape,'complete',flush=True)
    summary=aggregate(replays,('split','method','fraction'),('gap','actual','excess','robust_oracle','upper','lower','nominal','lexical','certified_005','observed','available'))
    for name,rows in [('oracle_diagnostics.csv',diagnostics),('oracle_episode_summary.csv',dep),('oracle_summary.csv',aggregate(dep,('split','rho'),dm)),('replay.csv',replays),('replay_summary.csv',summary),('witness_trace.csv',trace)]: writecsv(a.output/name,rows)
    for split in ('train','validation'):
        print(split)
        for m in METHODS:
            rows=[r for r in summary if r['split']==split and r['method']==m]
            print(m,'gap:',' '.join(f"{v['gap']:.6f}" for v in rows),'excess:',' '.join(f"{v['excess']:.6f}" for v in rows))
    print('Saved:',a.output)

if __name__=='__main__': main()
