"""BAMO: matched anytime factor search and an independent MILP reference."""
import argparse
import heapq
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from evaluate_factor_search import (
    FactorBound, LAMBDAS, additive_dp, beam_search, exhaustive, generate,
    greedy, local_search, singleton_values, write_csv,
)


def warm_start(p, budget, width):
    t = time.perf_counter()
    f = additive_dp(p, budget, np.tile(np.arange(p.k), (p.n, 1)))
    d = additive_dp(p, budget, singleton_values(p))
    g = greedy(p, budget)
    local = local_search(p, budget, [f, d, g])
    beam, _ = beam_search(p, budget, width)
    return max((local, beam), key=p.key), time.perf_counter() - t


def anytime(p, budget, warm, caps, seconds, lambdas):
    """One trajectory; time checkpoints use last completed state, not overshoots."""
    caps = sorted(set(caps))
    seconds = sorted(set(seconds))
    clock = time.perf_counter
    start = clock()
    best = warm
    best_r, best_nc = p.key(best)
    nodes = 0
    records = []
    # Before setup finishes, the trivial upper bound is valid for this generator.
    previous = (best_r, -best_nc, p.total_weight, 0, 0., best, False)
    ci = ti = 0

    def emit(kind, limit, state):
        r, c, upper, count, elapsed, a, done = state
        assert r <= upper and c <= budget
        records.append(dict(checkpoint=kind, limit=limit, score=r, cost=c,
                            upper=upper, nodes=count, search_seconds=elapsed,
                            exhausted=int(done), allocation=' '.join(map(str, a))))

    bound = FactorBound(p, budget, lambdas)
    queue = [(-bound.upper(bound.root), 0, (), bound.root)]

    def update():
        nonlocal previous, ci, ti
        elapsed = clock() - start
        upper = max(best_r, -queue[0][0] if queue else best_r)
        state = (best_r, -best_nc, upper, nodes, elapsed, best, not queue)
        while ti < len(seconds) and seconds[ti] < elapsed:
            emit('seconds', seconds[ti], previous)
            ti += 1
        previous = state
        while ci < len(caps) and caps[ci] <= nodes:
            emit('nodes', caps[ci], state)
            ci += 1

    update()
    while queue and nodes < caps[-1]:
        negub, c, prefix, vector = heapq.heappop(queue)
        ub = -negub
        if ub >= best_r and not (ub == best_r and c >= -best_nc):
            nodes += 1
            i = len(prefix)
            if i == p.n:
                key = p.key(prefix)
                if key > (best_r, best_nc):
                    best, (best_r, best_nc) = prefix, key
            else:
                for v in range(p.k):
                    nc = c + int(p.costs[i, v])
                    if nc > budget:
                        continue
                    new = bound.extend(prefix, vector, v)
                    u = bound.upper(new)
                    if u < best_r or (u == best_r and nc >= -best_nc):
                        continue
                    heapq.heappush(queue, (-u, nc, prefix + (v,), new))
        update()
    for limit in caps[ci:]:
        emit('nodes', limit, previous)
    for limit in seconds[ti:]:
        emit('seconds', limit, previous)
    return records


def milp_reference(p, budget, time_limit):
    """Exact local-configuration formulation; HiGHS bounds are numerical."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    t = time.perf_counter()
    n_x = p.n * p.k
    configs = [np.array(list(itertools.product(range(p.k), repeat=len(f.scope))),
                        dtype=np.int64) for f in p.factors]
    offsets = np.cumsum([n_x] + [len(a) for a in configs])
    n_var = int(offsets[-1])
    obj = np.zeros(n_var)
    integrality = np.zeros(n_var, dtype=np.int32)
    integrality[:n_x] = 1
    rr, cc, vv, lo, hi = [], [], [], [], []

    def row(indices, values, lower, upper):
        rr.extend([len(lo)] * len(indices)); cc.extend(indices); vv.extend(values)
        lo.append(lower); hi.append(upper)

    for i in range(p.n):
        row(list(range(i*p.k, (i+1)*p.k)), [1.]*p.k, 1., 1.)
    row(list(range(n_x)), p.costs.ravel().astype(float).tolist(), -np.inf, budget)
    for j, (f, a) in enumerate(zip(p.factors, configs)):
        ids = np.arange(offsets[j], offsets[j+1])
        obj[ids] = -f.table[tuple(a.T)]
        # Marginal consistency implies sum of local configuration weights = 1.
        for axis, i in enumerate(f.scope):
            for level in range(p.k):
                selected = ids[a[:, axis] == level].tolist()
                row(selected + [i*p.k+level], [1.]*len(selected) + [-1.], 0., 0.)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lo), n_var)).tocsc()
    build_seconds = time.perf_counter() - t
    result = milp(obj, integrality=integrality, bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, lo, hi),
                  options={'time_limit': time_limit, 'mip_rel_gap': 0.0})
    elapsed = time.perf_counter() - t
    a = (0,) * p.n
    valid = False
    if result.x is not None:
        x = result.x[:n_x].reshape(p.n, p.k)
        candidate = tuple(np.argmax(x, axis=1).tolist())
        onehot = np.eye(p.k)[list(candidate)]
        if np.max(np.abs(x-onehot)) <= 1e-5 and p.cost(candidate) <= budget:
            if result.fun is not None and abs(-result.fun-p.score(candidate)) <= 1e-4:
                valid = True
                if p.key(candidate) > p.key(a):
                    a = candidate
    dual = getattr(result, 'mip_dual_bound', None)
    upper = float(-dual) if dual is not None and np.isfinite(dual) else float('nan')
    if np.isfinite(upper) and upper < p.score(a)-1e-4:
        raise RuntimeError('MILP numerical upper bound below feasible reward')
    return dict(score=p.score(a), cost=p.cost(a), numeric_upper=upper,
                status=int(result.status), solver_optimal=int(result.status == 0 and valid),
                valid_incumbent=int(valid), build_seconds=build_seconds,
                total_seconds=elapsed, variables=n_var, constraints=len(lo),
                allocation=' '.join(map(str, a)))


def self_test():
    for regime in ('conjunctive', 'mixed'):
        for seed in range(3):
            p = generate(5, seed, regime)
            budget = int(p.costs[:, -1].sum() * .3)
            opt = exhaustive(p, budget)
            warm, _ = warm_start(p, budget, 8)
            for lam in ((0,), LAMBDAS):
                records = anytime(p, budget, warm, [0, 3, 100000], [.00001, .01], lam)
                for r in records:
                    assert r['score'] <= p.score(opt) <= r['upper']
                    assert r['cost'] <= budget
                    if r['checkpoint'] == 'seconds':
                        assert r['search_seconds'] <= r['limit']
                nr = [r for r in records if r['checkpoint'] == 'nodes']
                assert nr[-1]['score'] == nr[-1]['upper'] == p.score(opt)
                assert all(a['score'] <= b['score'] and a['upper'] >= b['upper']
                           for a, b in zip(nr, nr[1:]))
            m = milp_reference(p, budget, 5.)
            assert m['solver_optimal'] and m['score'] == p.score(opt), m
    print('Self-test passed: anytime checkpoints, exact certificates, MILP agreement, time limits.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sizes', nargs='+', type=int, default=[8,12,16,24])
    ap.add_argument('--trials', type=int, default=5)
    ap.add_argument('--budgets', nargs='+', type=float, default=[.15,.30,.50])
    ap.add_argument('--node-caps', nargs='+', type=int, default=[0,100,500,2000,10000])
    ap.add_argument('--time-caps', nargs='+', type=float, default=[.05,.2,.5])
    ap.add_argument('--beam-width', type=int, default=32)
    ap.add_argument('--milp-seconds', type=float, default=2.)
    ap.add_argument('--seed', type=int, default=3026)
    ap.add_argument('--output', type=Path, default=Path('results/factor_search/anytime'))
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if (min(args.sizes)<2 or args.trials<1 or min(args.node_caps)<0 or max(args.node_caps)<1
            or min(args.time_caps)<=0 or args.beam_width<1 or args.milp_seconds<=0
            or not all(0<=b<=1 for b in args.budgets)):
        ap.error('Invalid benchmark parameters')
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = vars(args).copy(); cfg['output'] = str(args.output); cfg['lambdas'] = LAMBDAS
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2))
    rows, milps = [], []
    for regime in ('conjunctive','mixed'):
        for n in args.sizes:
            for trial in range(args.trials):
                seed = args.seed+n*10000+trial
                p = generate(n, seed, regime)
                for fraction in args.budgets:
                    budget = math.floor(int(p.costs[:, -1].sum()) * fraction)
                    meta = dict(regime=regime, n=n, seed=seed, budget_fraction=fraction, budget=budget)
                    warm, warm_seconds = warm_start(p, budget, args.beam_width)
                    trajectories = []
                    # Alternate order to reduce systematic timing order bias.
                    methods = [('plain',(0,)), ('lagrangian',LAMBDAS)]
                    for method, lam in methods[::1 if trial%2 == 0 else -1]:
                        for r in anytime(p, budget, warm, args.node_caps, args.time_caps, lam):
                            trajectories.append(dict(method=method, **r))
                    m = milp_reference(p, budget, args.milp_seconds)
                    exact = p.score(exhaustive(p,budget)) if n<=8 else None
                    lower = max([p.score(warm), m['score']] + [r['score'] for r in trajectories])
                    upper = min(r['upper'] for r in trajectories)
                    if exact is not None:
                        assert lower <= exact <= upper
                        lower = upper = exact
                    assert lower <= upper, (lower, upper)
                    w = p.total_weight
                    for r in trajectories:
                        rows.append(dict(**meta, **r, reward=r['score']/w,
                                         own_gap=(r['upper']-r['score'])/w,
                                         own_cert=int(r['upper']==r['score']),
                                         warm_reward=p.score(warm)/w, warm_seconds=warm_seconds,
                                         total_seconds=warm_seconds+r['search_seconds'],
                                         reference_lower=lower/w, reference_upper=upper/w,
                                         gap_lo=(lower-r['score'])/w, gap_hi=(upper-r['score'])/w))
                    milps.append(dict(**meta, **m, reward=m['score']/w,
                                      numeric_gap=(m['numeric_upper']-m['score'])/w,
                                      reference_lower=lower/w, reference_upper=upper/w,
                                      gap_lo=(lower-m['score'])/w, gap_hi=(upper-m['score'])/w))
                print(f'{regime:11s} n={n:2d} trial={trial+1}/{args.trials}', flush=True)
                write_csv(args.output/'trajectories.csv', rows)
                write_csv(args.output/'milp_cases.csv', milps)
    summary = []
    print('\nANYTIME FACTOR SEARCH (shared warm start; search seconds exclude warm start)')
    print('regime       n checkpoint    cap method       reward own_gap cert% search_s total_s')
    for key in sorted({(r['regime'],r['n'],r['checkpoint'],r['limit'],r['method']) for r in rows}):
        group = [r for r in rows if (r['regime'],r['n'],r['checkpoint'],r['limit'],r['method'])==key]
        s = dict(zip(('regime','n','checkpoint','limit','method'),key))
        s.update({k:float(np.mean([r[k] for r in group])) for k in
                  ('reward','own_gap','own_cert','search_seconds','total_seconds','nodes','warm_reward','gap_lo','gap_hi')})
        summary.append(s)
        print(f"{key[0]:11s} {key[1]:2d} {key[2]:10s} {key[3]:6g} {key[4]:11s} {s['reward']:.4f} {s['own_gap']:.4f} {100*s['own_cert']:5.1f} {s['search_seconds']:.4f} {s['total_seconds']:.4f}")
    write_csv(args.output/'summary.csv', summary)
    print('\nMILP REFERENCE (numerical solver bounds; independent solve)')
    ms = []
    for regime,n in sorted({(r['regime'],r['n']) for r in milps}):
        group = [r for r in milps if (r['regime'],r['n'])==(regime,n)]
        g = [r['numeric_gap'] for r in group if np.isfinite(r['numeric_gap'])]
        s = dict(regime=regime,n=n,cases=len(group),reward=float(np.mean([r['reward'] for r in group])),
                 optimal_pct=100*float(np.mean([r['solver_optimal'] for r in group])),
                 valid_pct=100*float(np.mean([r['valid_incumbent'] for r in group])),
                 numeric_gap=float(np.mean(g)) if g else float('nan'), bounds=len(g),
                 total_seconds=float(np.mean([r['total_seconds'] for r in group])))
        ms.append(s)
        print(f"{regime:11s} n={n:2d} reward={s['reward']:.4f} optimal={s['optimal_pct']:.1f}% valid={s['valid_pct']:.1f}% numerical_gap={s['numeric_gap']:.4f} bounds={s['bounds']}/{s['cases']} total_s={s['total_seconds']:.4f}")
    write_csv(args.output/'milp_summary.csv',ms)
    print('Saved:',args.output)


if __name__ == '__main__':
    main()
