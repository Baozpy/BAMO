"""BAMO controlled static factor-graph optimization benchmark (NumPy only)."""
import argparse
import csv
import heapq
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LEVELS = 5
SCALE = 1024
LAMBDAS = (0, 1, 2, 4, 8, 16)
BASE_COST = np.array([0, 1, 3, 6, 10], dtype=np.int64)


@dataclass
class Factor:
    scope: tuple
    table: np.ndarray
    weight: int


class Problem:
    def __init__(self, costs, factors):
        self.costs = np.asarray(costs, dtype=np.int64)
        self.factors = factors
        self.n, self.k = self.costs.shape
        self.total_weight = sum(f.weight for f in factors)
        self.incident = [[j for j, f in enumerate(factors) if i in f.scope]
                         for i in range(self.n)]

    def score(self, a):
        return sum(int(f.table[tuple(a[i] for i in f.scope)]) for f in self.factors)

    def cost(self, a):
        return sum(int(self.costs[i, v]) for i, v in enumerate(a))

    def key(self, a):
        return self.score(a), -self.cost(a)


def generate(n, seed, regime):
    rng = np.random.default_rng(seed)
    costs = rng.integers(1, 4, size=(n, 1)) * BASE_COST[None, :]
    factors = []
    for _ in range(3 * n):
        arity = int(rng.choice([1, 2, 3, 4], p=[.25, .4, .25, .1]))
        scope = tuple(sorted(rng.choice(n, min(n, arity), replace=False).tolist()))
        d = len(scope)
        grid = np.indices((LEVELS,) * d)
        req = rng.integers(1, LEVELS, size=d)
        hits = grid >= req.reshape((d,) + (1,) * d)
        mode = 'and' if regime == 'conjunctive' or d == 1 else rng.choice(
            ['and', 'or', 'interference'], p=[.55, .20, .25])
        if mode == 'and':
            ok = hits.all(axis=0)
        elif mode == 'or':
            ok = hits.any(axis=0)
        else:
            # Last variable is a distractor: high fidelity may hurt a valid answer.
            ok = hits[:-1].all(axis=0) & (grid[-1] < req[-1])
        w = int(rng.integers(1, 5))
        factors.append(Factor(scope, ok.astype(np.int64) * w, w))
    # Fixed branching order, shared by every solver; independent of budget.
    degree = [sum(f.weight for f in factors if i in f.scope) for i in range(n)]
    order = sorted(range(n), key=lambda i: (-degree[i], i))
    inverse = {old: new for new, old in enumerate(order)}
    reordered = []
    for f in factors:
        ix = sorted(range(len(f.scope)), key=lambda j: inverse[f.scope[j]])
        scope = tuple(inverse[f.scope[j]] for j in ix)
        reordered.append(Factor(scope, f.table.transpose(ix), f.weight))
    return Problem(costs[order], reordered)


def additive_dp(p, budget, values):
    # States keyed by exact integer cost. Ties use lower cost at the end.
    states = {0: (0, ())}
    for i in range(p.n):
        nxt = {}
        for c, (v, a) in states.items():
            for level in range(p.k):
                nc = c + int(p.costs[i, level])
                nv = v + int(values[i, level])
                if nc <= budget and (nc not in nxt or nv > nxt[nc][0]):
                    nxt[nc] = (nv, a + (level,))
        states = nxt
    return max(states.items(), key=lambda z: (z[1][0], -z[0]))[1][1]


def singleton_values(p):
    zero = (0,) * p.n
    base = p.score(zero)
    return np.array([[p.score(zero[:i] + (v,) + zero[i+1:]) - base
                      for v in range(p.k)] for i in range(p.n)])


def greedy(p, budget):
    a = (0,) * p.n
    while True:
        r, c = p.score(a), p.cost(a)
        best, best_key = a, (0., 0, 0)
        for i in range(p.n):
            for v in range(a[i]+1, p.k):
                b = a[:i] + (v,) + a[i+1:]
                bc = p.cost(b)
                if bc > budget:
                    continue
                gain = p.score(b) - r
                key = (gain / (bc-c), gain, -bc)
                if gain > 0 and key > best_key:
                    best, best_key = b, key
        if best == a:
            return a
        a = best


def local_search(p, budget, starts, steps=30):
    a = max(starts, key=p.key)
    for _ in range(steps):
        best, key = a, p.key(a)
        for i in range(p.n):
            for v in range(p.k):
                if v == a[i]:
                    continue
                b = a[:i] + (v,) + a[i+1:]
                if p.cost(b) <= budget and p.key(b) > key:
                    best, key = b, p.key(b)
        for i, j in itertools.combinations(range(p.n), 2):
            if a[i] == a[j]:
                continue
            b = list(a); b[i], b[j] = b[j], b[i]; b = tuple(b)
            if p.cost(b) <= budget and p.key(b) > key:
                best, key = b, p.key(b)
        if best == a:
            break
        a = best
    return a


class FactorBound:
    """Integer Lagrangian upper bound with cost splitting across factors."""
    def __init__(self, p, budget, lambdas):
        self.p, self.budget = p, budget
        self.lam = np.asarray(lambdas, dtype=np.int64)
        # Allocate scaled costs exactly among incident factors, including remainders.
        shares = {}
        for i, incident in enumerate(p.incident):
            if not incident:
                continue
            for pos, j in enumerate(incident):
                q, rem = np.divmod(p.costs[i] * SCALE, len(incident))
                shares[i, j] = q + (pos < rem)
        self.tables = []
        for j, f in enumerate(p.factors):
            d = len(f.scope)
            penalty = np.zeros_like(f.table)
            for t, i in enumerate(f.scope):
                shape = [1] * d; shape[t] = p.k
                penalty += shares[i, j].reshape(shape)
            full = f.table[..., None] * SCALE - penalty[..., None] * self.lam
            levels = [full]
            for _ in range(d):
                levels.append(levels[-1].max(axis=-2))
            self.tables.append(levels[::-1])
        self.root = sum((t[0] for t in self.tables), np.zeros_like(self.lam))

    def upper(self, vector):
        return int(np.min(vector + self.lam * self.budget * SCALE) // SCALE)

    def extend(self, prefix, vector, v):
        i = len(prefix)
        child = vector.copy()
        for j in self.p.incident[i]:
            scope = self.p.factors[j].scope
            old = tuple(prefix[t] for t in scope if t < i)
            table = self.tables[j]
            child += table[len(old)+1][old + (v,)] - table[len(old)][old]
        return child


def branch_bound(p, budget, start, cap, lambdas):
    bound = FactorBound(p, budget, lambdas)
    best = start
    best_r, best_negcost = p.key(best)
    queue = [(-bound.upper(bound.root), 0, (), bound.root)]
    nodes = 0
    while queue and nodes < cap:
        negub, c, prefix, vector = heapq.heappop(queue)
        ub = -negub
        if ub < best_r or (ub == best_r and c >= -best_negcost):
            continue
        nodes += 1
        i = len(prefix)
        if i == p.n:
            key = p.key(prefix)
            if key > (best_r, best_negcost):
                best, (best_r, best_negcost) = prefix, key
            continue
        for v in range(p.k):
            nc = c + int(p.costs[i, v])
            if nc > budget:
                continue
            a = prefix + (v,)
            new = bound.extend(prefix, vector, v)
            u = bound.upper(new)
            if u < best_r or (u == best_r and nc >= -best_negcost):
                continue
            heapq.heappush(queue, (-u, nc, a, new))
    upper = max(best_r, -queue[0][0] if queue else best_r)
    return best, upper, nodes


def beam_search(p, budget, width):
    bound = FactorBound(p, budget, (0,))
    beam = [(0, (), bound.root)]
    nodes = 0
    for i in range(p.n):
        children = []
        for c, a, vector in beam:
            nodes += 1
            for v in range(p.k):
                nc = c + int(p.costs[i, v])
                if nc <= budget:
                    new = bound.extend(a, vector, v)
                    children.append((nc, a + (v,), new))
        beam = sorted(children, key=lambda z: (-bound.upper(z[2]), z[0], z[1]))[:width]
    return max((a for _, a, _ in beam), key=p.key), nodes


def exhaustive(p, budget, chunk=32768):
    best, best_key = (0,) * p.n, p.key((0,) * p.n)
    for lo in range(0, p.k ** p.n, chunk):
        idx = np.arange(lo, min(lo+chunk, p.k ** p.n), dtype=np.int64)
        a = np.stack(np.unravel_index(idx, (p.k,) * p.n), axis=1)
        c = p.costs[np.arange(p.n)[None, :], a].sum(axis=1)
        a, c = a[c <= budget], c[c <= budget]
        if not len(a):
            continue
        r = np.zeros(len(a), dtype=np.int64)
        for f in p.factors:
            r += f.table[tuple(a[:, i] for i in f.scope)]
        top = np.flatnonzero(r == r.max())
        j = top[np.argmin(c[top])]
        key = int(r[j]), -int(c[j])
        if key > best_key:
            best, best_key = tuple(a[j].tolist()), key
    return best


def run_case(p, budget, cap, width, exact_max):
    results = {}
    def measure(name, fn, inherited=0.):
        start = time.perf_counter()
        a, upper, nodes = fn()
        elapsed = time.perf_counter() - start + inherited
        assert p.cost(a) <= budget
        results[name] = dict(a=a, score=p.score(a), cost=p.cost(a), upper=upper,
                             nodes=nodes, seconds=elapsed)
        return a
    f = measure('max_fidelity', lambda: (additive_dp(p, budget, np.tile(np.arange(p.k), (p.n, 1))), None, 0))
    d = measure('additive_dp', lambda: (additive_dp(p, budget, singleton_values(p)), None, 0))
    g = measure('greedy', lambda: (greedy(p, budget), None, 0))
    warm_time = sum(results[k]['seconds'] for k in ('max_fidelity', 'additive_dp', 'greedy'))
    local = measure('local_search', lambda: (local_search(p, budget, [f, d, g]), None, 0), warm_time)
    def beam():
        a, nodes = beam_search(p, budget, width)
        return a, None, nodes
    b = measure('beam', beam)
    warm = max((local, b), key=p.key)
    inherited = results['local_search']['seconds'] + results['beam']['seconds']
    measure('bnb_plain', lambda: branch_bound(p, budget, warm, cap, (0,)), inherited)
    measure('bnb_lagrangian', lambda: branch_bound(p, budget, warm, cap, LAMBDAS), inherited)
    if p.n <= exact_max:
        def exact():
            a = exhaustive(p, budget)
            return a, p.score(a), p.k ** p.n
        measure('exhaustive', exact)
    lower = max(r['score'] for r in results.values())
    upper = min(r['upper'] for r in results.values() if r['upper'] is not None)
    assert lower <= upper, (lower, upper)
    rows = []
    for name, r in results.items():
        rows.append(dict(method=name, reward=r['score']/p.total_weight, cost=r['cost'],
                         best_known=lower/p.total_weight, certified_upper=upper/p.total_weight,
                         regret_lower=(lower-r['score'])/p.total_weight,
                         regret_upper=(upper-r['score'])/p.total_weight,
                         reference_exact=int(lower==upper),
                         own_upper='' if r['upper'] is None else r['upper']/p.total_weight,
                         own_gap='' if r['upper'] is None else (r['upper']-r['score'])/p.total_weight,
                         own_reward_certified=int(r['upper']==r['score']) if r['upper'] is not None else '',
                         nodes=r['nodes'], seconds=r['seconds'], allocation=' '.join(map(str,r['a']))))
    return rows


def self_test():
    for regime in ('conjunctive','mixed'):
        for seed in range(3):
            p = generate(5, seed, regime)
            budget = int(p.costs[:, -1].sum()*.35)
            opt = exhaustive(p, budget)
            warm = (0,)*p.n
            for lam in ((0,), LAMBDAS):
                b = FactorBound(p, budget, lam)
                assert b.upper(b.root) >= p.score(opt)
                for cap in (0, 5, 100000):
                    a, upper, _ = branch_bound(p, budget, warm, cap, lam)
                    assert p.cost(a)<=budget and p.score(a)<=p.score(opt)<=upper
                    if cap==100000:
                        assert p.key(a)==p.key(opt) and upper==p.score(opt)
            for r in run_case(p,budget,10,8,5):
                assert r['reference_exact']==1 and r['regret_lower']>=0
    # Negative interaction and complementarity, including exact cost tie.
    p = Problem(np.array([[0,1],[0,1]]), [Factor((0,1),np.array([[0,1],[1,0]]),1)])
    a, u, _ = branch_bound(p, 2, (0,0), 100, LAMBDAS)
    assert p.score(a)==u==1 and p.cost(a)==1
    print('Self-test passed: exhaustive agreement, capped certificates, nonmonotone factors, budget feasibility.')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[8,12,16,24])
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--budgets', type=float, nargs='+', default=[.15,.30,.50])
    parser.add_argument('--regimes', nargs='+', choices=['conjunctive','mixed'], default=['conjunctive','mixed'])
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--node-cap', type=int, default=2000)
    parser.add_argument('--beam-width', type=int, default=32)
    parser.add_argument('--exact-max', type=int, default=8)
    parser.add_argument('--output', type=Path, default=Path('results/factor_search/pilot'))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if min(args.sizes)<2 or args.trials<1 or args.node_cap<1 or args.beam_width<1 or not 0<=args.exact_max<=9 or not all(0<=b<=1 for b in args.budgets):
        parser.error('Invalid sizes, trials, budgets or search limits (exact-max <= 9).')
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = vars(args).copy(); cfg['output']=str(args.output); cfg['lambdas']=LAMBDAS
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2))
    rows = []
    for regime in args.regimes:
        for n in args.sizes:
            for trial in range(args.trials):
                seed = args.seed + n*10000 + trial
                p = generate(n, seed, regime)
                for fraction in args.budgets:
                    budget = math.floor(int(p.costs[:,-1].sum())*fraction)
                    group = run_case(p,budget,args.node_cap,args.beam_width,args.exact_max)
                    rows.extend(dict(regime=regime,n=n,seed=seed,budget_fraction=fraction,budget=budget,**r) for r in group)
                print(f'{regime:11s} n={n:2d} trial={trial+1}/{args.trials}',flush=True)
                write_csv(args.output/'cases.csv',rows)
    summary = []
    print('\nFACTOR SEARCH (reward gaps are certified intervals; synthetic only)')
    print('regime       n method             reward    gap_lo    gap_hi    seconds  exact_ref%  own_cert%  own_gap')
    for regime,n,method in sorted({(r['regime'],r['n'],r['method']) for r in rows}):
        g = [r for r in rows if (r['regime'],r['n'],r['method'])==(regime,n,method)]
        avg=lambda k: float(np.mean([r[k] for r in g]))
        cert=[r['own_reward_certified'] for r in g if r['own_reward_certified']!='']
        own_gaps=[r['own_gap'] for r in g if r['own_gap']!='']
        s=dict(regime=regime,n=n,method=method,cases=len(g),reward=avg('reward'),gap_lo=avg('regret_lower'),gap_hi=avg('regret_upper'),seconds=avg('seconds'),exact_ref_pct=100*avg('reference_exact'),own_cert_pct=100*float(np.mean(cert)) if cert else '',mean_nodes=avg('nodes'),mean_cost=avg('cost'),own_gap=float(np.mean(own_gaps)) if own_gaps else '')
        summary.append(s)
        cs=f"{s['own_cert_pct']:9.1f}" if cert else '        -'
        og=f"{s['own_gap']:8.4f}" if own_gaps else '       -'
        print(f"{regime:11s} {n:2d} {method:18s} {s['reward']:7.4f} {s['gap_lo']:9.4f} {s['gap_hi']:9.4f} {s['seconds']:10.4f} {s['exact_ref_pct']:10.1f} {cs} {og}")
    write_csv(args.output/'summary.csv',summary)
    print('Saved:',args.output)


if __name__ == '__main__':
    main()
