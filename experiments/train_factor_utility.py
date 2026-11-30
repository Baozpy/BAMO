"""BAMO: learn a contextual mixture of candidate query factors from sparse rewards.
Synthetic controlled experiment; candidate catalog is observable by construction.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from evaluate_factor_search import Factor, Problem, additive_dp, exhaustive, BASE_COST
from evaluate_anytime_factor_search import milp_reference

SCALE = 10000
BUDGETS = (.15, .30, .50)
# [arity one-hot(4), type one-hot(3), mean cost, mean salience,
# minimum salience, mean recency, topic agreement, mean distractor risk]
BETA = np.array([0., .2, .45, .1, .3, -.15, -.3, -.25, 1.6, 1.2, .9, 1.2, -.8])


@dataclass
class Episode:
    costs: np.ndarray
    scopes: list
    tables: list
    features: np.ndarray
    true_p: np.ndarray
    observed: np.ndarray
    targets: np.ndarray
    future_p: np.ndarray


def generate_episode(n, seed, labels, queries):
    rng = np.random.default_rng(seed)
    k = len(BASE_COST)
    costs = rng.integers(1, 4, size=(n, 1)) * BASE_COST[None, :]
    salience, recency, risk = rng.random((3, n))
    topics = rng.integers(0, 3, n)
    scopes, tables, features = [], [], []
    # A catalog of possible requirements, not a list of realized future queries.
    for _ in range(3*n):
        d = int(rng.choice([1, 2, 3, 4], p=[.25, .4, .25, .1]))
        d = min(n, d)
        s = tuple(sorted(rng.choice(n, d, replace=False).tolist()))
        ix = np.array(s)
        kind = 0 if d == 1 else int(rng.choice(3, p=[.55, .2, .25]))
        req = rng.integers(1, k, size=d)
        grid = np.indices((k,)*d)
        hits = grid >= req.reshape((d,) + (1,)*d)
        if kind == 0:
            table = hits.all(axis=0)
        elif kind == 1:
            table = hits.any(axis=0)
        else:
            table = hits[:-1].all(axis=0) & ~hits[-1]
        same = np.mean(topics[ix, None] == topics[None, ix]) if d > 1 else 0.
        features.append(np.r_[np.eye(4)[d-1], np.eye(3)[kind],
                              costs[ix, -1].mean()/30, salience[ix].mean(),
                              salience[ix].min(), recency[ix].mean(), same, risk[ix].mean()])
        scopes.append(s); tables.append(table.astype(np.int64))
    features = np.asarray(features, dtype=np.float32)
    # Hidden demand model: contextual signal plus irreducible episode-specific noise.
    logits = features @ BETA + rng.normal(0, .35, len(scopes))
    p = np.exp(logits-logits.max()); p /= p.sum()
    # Common independent draws across allocations, avoiding per-action query noise.
    observed_p = rng.multinomial(queries, p)/queries
    future_p = rng.multinomial(256, p)/256
    # Sparse, unique allocations; no oracle-based selection.
    actions = {(0,)*n, (k-1,)*n}
    while len(actions) < labels:
        keep = rng.uniform(.05, .95)
        a = rng.integers(1, k, size=n) * (rng.random(n) < keep)
        actions.add(tuple(a.tolist()))
    a = np.asarray(sorted(actions))
    observed = np.stack([t[tuple(a[:, i] for i in s)] for s,t in zip(scopes,tables)], axis=1)
    return Episode(costs, scopes, tables, features, p, observed.astype(np.float32),
                   (observed @ observed_p).astype(np.float32), future_p)


def weights(features, coef):
    return (features @ coef).softmax(dim=-1)


def tensor_data(episodes, dim):
    return (torch.tensor(np.stack([e.features[:, :dim] for e in episodes])),
            torch.tensor(np.stack([e.observed for e in episodes])),
            torch.tensor(np.stack([e.targets for e in episodes])))


def fit(train, val, dim, epochs):
    x, a, y = tensor_data(train, dim)
    xv, av, yv = tensor_data(val, dim)
    coef = nn.Parameter(torch.zeros(dim))
    opt = torch.optim.Adam([coef], lr=.03)
    best = (float('inf'), 0, None)
    for epoch in range(epochs+1):
        with torch.no_grad():
            pred = (av * weights(xv, coef)[:, None, :]).sum(-1)
            err = F.mse_loss(pred, yv).item()
            if err < best[0]:
                best = (err, epoch, coef.detach().clone())
        if epoch == epochs:
            break
        pred = (a * weights(x, coef)[:, None, :]).sum(-1)
        loss = F.mse_loss(pred, y) + .0001*coef.square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return best


def predict(e, coef):
    if coef is None:
        return np.full(len(e.scopes), 1/len(e.scopes))
    with torch.no_grad():
        return weights(torch.tensor(e.features[:, :len(coef)]), coef).numpy().astype(float)


def quantize(p):
    p = np.asarray(p, dtype=float); p = p / p.sum()
    scaled = SCALE*p
    q = np.floor(scaled).astype(np.int64)
    q[np.argsort(-(scaled-q), kind='stable')[:SCALE-int(q.sum())]] += 1
    assert q.sum() == SCALE and (q >= 0).all()
    return q


def problem(e, p):
    q = quantize(p)
    return Problem(e.costs, [Factor(s, t*w, int(w)) for s,t,w in zip(e.scopes,e.tables,q)])


def utility(e, a, p):
    return float(sum(w*t[tuple(a[i] for i in s)] for s,t,w in zip(e.scopes,e.tables,p)))


def additive_projection(p):
    # First-order projection under independent uniform fidelity choices.
    # Per-memory constants do not affect the knapsack argmax.
    values = np.zeros((p.n, p.k), dtype=float)
    for f in p.factors:
        for axis, i in enumerate(f.scope):
            other = tuple(j for j in range(len(f.scope)) if j != axis)
            values[i] += f.table.mean(axis=other)
    return np.rint(values * 100).astype(np.int64)


def solve(p, budget, seconds):
    result = milp_reference(p, budget, seconds)
    a = tuple(map(int, result['allocation'].split()))
    assert p.cost(a) <= budget
    return a, result


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def self_test():
    torch.set_num_threads(2)
    e = generate_episode(4, 1, 16, 32)
    assert e.features.shape == (12, 13) and e.observed.shape == (16, 12)
    p = problem(e, e.true_p)
    assert p.total_weight == SCALE
    budget = int(e.costs[:, -1].sum()*.3)
    a, r = solve(p, budget, 5.)
    assert r['solver_optimal'] and p.score(a) == p.score(exhaustive(p, budget))
    assert abs(utility(e, a, e.true_p)-p.score(a)/SCALE) <= len(e.scopes)/SCALE
    train = [generate_episode(4, i, 16, 32) for i in range(10, 18)]
    val = [generate_episode(4, i, 16, 32) for i in range(20, 23)]
    _, _, coef = fit(train, val, 13, 10)
    before = predict(e, coef)
    e.targets[:] = 0; e.true_p[:] = 0; e.future_p[:] = 0
    assert np.array_equal(before, predict(e, coef)) and abs(before.sum()-1)<1e-6
    print('Self-test passed: factor weights, sparse labels, test-label isolation, quantization, MILP agreement.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=int, default=128)
    ap.add_argument('--val', type=int, default=32)
    ap.add_argument('--test', type=int, default=12, help='episodes per test size')
    ap.add_argument('--train-size', type=int, default=8)
    ap.add_argument('--test-sizes', type=int, nargs='+', default=[8,12])
    ap.add_argument('--labels', type=int, default=64)
    ap.add_argument('--queries', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--milp-seconds', type=float, default=3.)
    ap.add_argument('--seed', type=int, default=4026)
    ap.add_argument('--output', type=Path, default=Path('results/factor_search/learned'))
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if (min(args.train,args.val,args.test,args.queries,args.epochs)<1 or
        min(args.train_size,*args.test_sizes)<2 or not 2<=args.labels<=min(5**args.train_size, *(5**n for n in args.test_sizes)) or
        max(args.train,args.val,args.test)>=100000 or args.milp_seconds<=0 or len(set(args.test_sizes))!=len(args.test_sizes)):
        ap.error('Invalid parameters')
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = vars(args).copy(); cfg['output'] = str(args.output)
    cfg.update(scale=SCALE, budgets=BUDGETS, purpose='synthetic controlled catalog', future_queries=256)
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2))
    def batch(n, count, offset):
        return [generate_episode(n, args.seed+offset+i, args.labels,args.queries) for i in range(count)]
    tr = batch(args.train_size,args.train,0); va = batch(args.train_size,args.val,100000)
    models = {'uniform_factor': None}
    for name, dim in [('structural_prior',7),('cost_factor',8),('context_factor',13)]:
        err, epoch, coef = fit(tr,va,dim,args.epochs)
        models[name] = coef
        print(f'{name:18s} val_MSE={err:.6f} epoch={epoch} parameters={dim}', flush=True)
    (args.output/'coefficients.json').write_text(json.dumps({m:c.tolist() for m,c in models.items() if c is not None},indent=2))
    rows, pred_rows = [], []
    for n in args.test_sizes:
        for j,e in enumerate(batch(n,args.test,200000+n*100000)):
            ps = {m:predict(e,c) for m,c in models.items()}
            projected = additive_projection(problem(e,ps['context_factor']))
            true = problem(e,e.true_p)
            probs = dict(ps, demand_oracle=e.true_p)
            # Test utility prediction against population truth, not noisy training labels.
            for m,p in ps.items():
                err = e.observed @ (p-e.true_p)
                pred_rows.append(dict(n=n,episode=j,method=m,mse=float(np.mean(err**2)),
                                      centered_mse=float(np.var(err)),weight_l1=float(np.abs(p-e.true_p).sum())))
            for f in BUDGETS:
                budget = int(e.costs[:,-1].sum()*f)
                opt, ref = solve(true,budget,args.milp_seconds)
                ref_u = utility(e,opt,e.true_p)
                # The quantized objective differs from population utility by at most Q/SCALE.
                for m,p in probs.items():
                    if m=='demand_oracle':
                        a,r = opt,ref
                    else:
                        a,r = solve(problem(e,p),budget,args.milp_seconds)
                    u = utility(e,a,e.true_p)
                    rows.append(dict(n=n,episode=j,budget=f,method=m,utility=u,
                                     future_reward=utility(e,a,e.future_p),oracle_utility=ref_u,
                                     regret_vs_reference=ref_u-u,cost=true.cost(a),
                                     solver_optimal=r['solver_optimal'],valid_incumbent=r['valid_incumbent'],
                                     reference_optimal=ref['solver_optimal'],seconds=r['total_seconds']))
                for m, values in [('max_fidelity',np.tile(np.arange(true.k),(true.n,1))),
                                  ('context_additive',projected)]:
                    t=time.perf_counter()
                    a=additive_dp(true,budget,values)
                    u=utility(e,a,e.true_p)
                    rows.append(dict(n=n,episode=j,budget=f,method=m,utility=u,
                                     future_reward=utility(e,a,e.future_p),oracle_utility=ref_u,
                                     regret_vs_reference=ref_u-u,cost=true.cost(a),
                                     solver_optimal=1,valid_incumbent=1,reference_optimal=ref['solver_optimal'],seconds=time.perf_counter()-t))
            print(f'n={n} episode={j+1}/{args.test}',flush=True)
            write_csv(args.output/'cases.csv',rows); write_csv(args.output/'prediction_cases.csv',pred_rows)
    print('\nLEARNED FACTOR UTILITY (synthetic; unseen episodes)')
    summary=[]
    for n in args.test_sizes:
        for m in sorted({r['method'] for r in rows}):
            g=[r for r in rows if r['n']==n and r['method']==m]
            s=dict(n=n,method=m,**{key:float(np.mean([r[key] for r in g])) for key in ('utility','future_reward','regret_vs_reference','solver_optimal','reference_optimal','seconds')})
            summary.append(s)
            print(f"n={n:2d} {m:18s} U={s['utility']:.4f} Future={s['future_reward']:.4f} RefRegret={s['regret_vs_reference']:.4f} Optimal={s['solver_optimal']:.2%} RefOptimal={s['reference_optimal']:.2%}")
    write_csv(args.output/'summary.csv',summary)
    print('\nPREDICTION ON POPULATION UTILITY')
    for n in args.test_sizes:
        for m in models:
            g=[r for r in pred_rows if r['n']==n and r['method']==m]
            print(f"n={n:2d} {m:18s} MSE={np.mean([r['mse'] for r in g]):.6f} CenteredMSE={np.mean([r['centered_mse'] for r in g]):.6f}")
    print('Saved:',args.output)


if __name__=='__main__':
    main()
