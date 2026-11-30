"""Audit saved multi-query predictions without retraining or new VLM calls."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

MODES = ('D', 'L', 'M')
ACTIONS = [f'{a},{b}' for a in MODES for b in MODES]


def choose(scores, costs, feasible):
    return min(feasible, key=lambda j: (-float(scores[j]), int(costs[j]), int(j)))


def audit(ids, y, costs, splits, budgets, predictions):
    prior = predictions['multi_prior_-1']
    rows, summary = [], []
    for split in ('val', 'test'):
        for key, scores in predictions.items():
            method, seed = key.rsplit('_', 1)
            reference = predictions.get(method.split('_')[0] + '_prior_-1', prior)
            if method.startswith('single_q1'):
                reference = predictions['single_q1_prior_-1']
            elif method.startswith('single_q2'):
                reference = predictions['single_q2_prior_-1']
            for i in splits[split]:
                c, u = costs[i], y[i]
                for b in budgets:
                    limit = math.floor(int(c[-1]) * b)
                    f = np.flatnonzero(c <= limit)
                    a = choose(scores[i], c, f)
                    p = choose(reference[i], c, f)
                    m = choose(prior[i], c, f)
                    o = choose(u, c, f)
                    uniform = choose(prior[i], c, [j for j in f if j in (0, 4, 8)])
                    high = min(f, key=lambda j: (-(j//3+j%3), c[j], j))
                    rest = [j for j in f if j != p]
                    margin = float(reference[i,p]-max(reference[i,j] for j in rest)) if rest else None
                    improvement = float(u[a]-u[p])
                    rows.append(dict(split=split, method=method, seed=int(seed), sample_id=ids[i],
                                     budget_fraction=b, feasible_count=len(f), informative=int(np.ptp(u[f])>0),
                                     allocation=ACTIONS[a], own_prior=ACTIONS[p], multi_prior=ACTIONS[m],
                                     oracle=ACTIONS[o], reward=float(u[a]), regret=float(u[o]-u[a]),
                                     prior_reward=float(u[p]), multi_prior_reward=float(u[m]), oracle_reward=float(u[o]),
                                     uniform_prior_reward=float(u[uniform]), max_fidelity_reward=float(u[high]),
                                     switch_own=int(a!=p), switch_multi=int(a!=m), gain=improvement,
                                     cost_bytes=int(c[a]), prior_cost_bytes=int(c[p]), oracle_cost_bytes=int(c[o]),
                                     prior_margin=margin, chosen_score=float(scores[i,a]), own_prior_action_score=float(scores[i,p])))
            group = [r for r in rows if r['split']==split and r['method']==method and r['seed']==int(seed)]
            for b in ('all', *budgets):
                g = group if b=='all' else [r for r in group if r['budget_fraction']==b]
                avg = lambda k: float(np.mean([r[k] for r in g]))
                summary.append(dict(split=split, method=method, seed=int(seed), budget=b, decisions=len(g),
                                    switches=sum(r['switch_own'] for r in g), switches_multi=sum(r['switch_multi'] for r in g),
                                    better=sum(r['gain']>0 for r in g), worse=sum(r['gain']<0 for r in g),
                                    equal_reward=sum(r['gain']==0 for r in g),
                                    regret=avg('regret'), own_prior_regret=avg('oracle_reward')-avg('prior_reward'),
                                    multi_prior_regret=avg('oracle_reward')-avg('multi_prior_reward'),
                                    uniform_regret=avg('oracle_reward')-avg('uniform_prior_reward'),
                                    max_fidelity_regret=avg('oracle_reward')-avg('max_fidelity_reward'),
                                    mean_cost=avg('cost_bytes'), prior_mean_cost=avg('prior_cost_bytes')))
    return rows, summary


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('results/real_utility/multiquery_decision'))
    p.add_argument('--output', type=Path, default=Path('results/real_utility/multiquery_audit'))
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        c = np.array([[0,10,30,12,22,42,35,45,65]]*2)
        y = np.array([[0,0,0,1,1,1,1,1,1]]*2, dtype=float)
        prior = np.array([[.1,.9,.5,.8,.8,.8,.8,.8,.8]]*2)
        new = prior.copy(); new[:,3]=.95
        pred = {'multi_prior_-1':prior, 'multi_decision_2026':new}
        r,s = audit(['a','b'],y,c,{'val':[0],'test':[1]},[0,.2],pred)
        t = next(z for z in s if z['split']=='test' and z['method']=='multi_decision' and z['budget']==.2)
        assert t['switches']==1 and t['better']==1 and t['regret']==0 and t['own_prior_regret']==1
        assert all(z['switch_own']==0 for z in r if z['budget_fraction']==0)
        print('Self-test passed: switches, gains, budget feasibility.')
        return
    cfg = json.loads((args.input/'config.json').read_text())
    with np.load(args.input/'predictions.npz', allow_pickle=False) as data:
        ids = data['sample_ids'].astype(str).tolist()
        y, c = data['expected_reward'], data['costs']
        predictions = {k:data[k] for k in data.files if k.endswith('_prior_-1') or '_bce_' in k or '_decision_' in k}
    if len(set(ids))!=len(ids) or y.shape!=c.shape or y.shape!=(len(ids),9) or not np.isin(y,[0,.5,1]).all():
        raise ValueError('Invalid episode IDs or reward/cost tables')
    if not np.isfinite(c).all() or (c<0).any() or (c[:,0]!=0).any():
        raise ValueError('Invalid costs')
    if any(a.shape!=y.shape or not np.isfinite(a).all() or (a<0).any() or (a>1).any() for a in predictions.values()):
        raise ValueError('Invalid saved predictions')
    lookup = {sid:i for i,sid in enumerate(ids)}
    splits = {k:[lookup[s] for s in v] for k,v in cfg['split'].items()}
    all_ix = [i for v in splits.values() for i in v]
    if sorted(all_ix)!=list(range(len(ids))) or not all(splits.values()):
        raise ValueError('Invalid saved split')
    rows, summary = audit(ids,y,c,splits,cfg['budgets'],predictions)
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'decision_audit.csv', rows)
    write_csv(args.output/'summary.csv', summary)
    print('DECISION SWITCH AUDIT (test; means across seeds; development only)')
    print('method                    switch/own    better    worse   regret   mean bytes')
    methods = sorted({r['method'] for r in summary})
    for method in methods:
        g = [r for r in summary if r['split']=='test' and r['method']==method and r['budget']=='all']
        avg = lambda k: float(np.mean([r[k] for r in g]))
        print(f'{method:25s} {avg("switches"):7.2f}/{g[0]["decisions"]:<3d} {avg("better"):8.2f} {avg("worse"):8.2f} {avg("regret"):8.4f} {avg("mean_cost"):12.1f}')
    print('\nBASELINE AND ORACLE BY BUDGET (test)')
    print('budget    feasible    informative   prior U   uniform U   max-level U   oracle U')
    for b in cfg['budgets']:
        g = [r for r in rows if r['split']=='test' and r['method']=='multi_prior' and r['budget_fraction']==b]
        avg = lambda k: float(np.mean([r[k] for r in g]))
        print(f'{b:6.0%} {avg("feasible_count"):11.2f} {sum(r["informative"] for r in g):6d}/{len(g):<3d} {avg("reward"):10.4f} {avg("uniform_prior_reward"):11.4f} {avg("max_fidelity_reward"):13.4f} {avg("oracle_reward"):10.4f}')
    print('Saved:',args.output)


if __name__ == '__main__':
    main()
