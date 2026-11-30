"""Offline replay of adaptive counterfactual sampling on complete reward tables.

Audit labels and unqueried rewards never enter the acquisition or surrogate.
No VLM calls. Within-task development study, not a deployable online policy.
"""
import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FRACTIONS = (0.01, 0.015, 0.02, 0.03, 0.05, 0.10, 0.25, 0.50, 1.0)
RIDGE = 0.1
BETA = 1.0


def load_tasks(path):
    config = json.loads((path / 'config.json').read_text())
    modes = config['modes']
    if modes[0] != 'discard':
        raise ValueError('Expected discard reference.')
    groups = defaultdict(dict)
    for line in (path / 'predictions.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['valid_response'] != 1 or row['reward'] not in (0, 1):
            raise ValueError('Invalid reward label; do not silently replace it.')
        a = tuple(modes.index(m) for m in row['allocation'])
        group = groups[row['sample_id']]
        if a in group:
            raise ValueError('Duplicate allocation.')
        group[a] = (row['reward'], row['memory_bytes'])
    if set(groups) != set(config['sample_ids']):
        raise ValueError('Incomplete task collection.')
    tasks = []
    for sid, group in groups.items():
        n = len(next(iter(group)))
        alloc = list(itertools.product(range(len(modes)), repeat=n))
        if set(alloc) != set(group):
            raise ValueError(f'Incomplete enumeration for {sid}.')
        y = np.array([group[a][0] for a in alloc], dtype=float)
        costs = np.array([group[a][1] for a in alloc], dtype=int)
        tasks.append((sid, np.array(alloc), y, costs))
    return tasks


def anchored_scores(a, observed, order):
    lookup = {tuple(a[i]): r for i, r in observed.items()}
    base = (0,) * a.shape[1]
    r0 = lookup[base]
    scores = []
    for row in a:
        active = np.flatnonzero(row)
        singles = {}
        for i in active:
            key = list(base)
            key[i] = row[i]
            singles[i] = lookup[tuple(key)]
        value = r0 + sum(r - r0 for r in singles.values())
        if order == 2:
            for i, j in itertools.combinations(active, 2):
                key = list(base)
                key[i], key[j] = row[i], row[j]
                value += lookup[tuple(key)] - singles[i] - singles[j] + r0
        scores.append(value)
    return np.asarray(scores)


def kernel_matrix(a):
    distance = np.count_nonzero(a[:, None, :] != a[None, :, :], axis=-1)
    return np.exp(-distance.astype(float))


def residual_posterior(kernel, prior, observed):
    """Kernel ridge residual mean and kernel-based uncertainty proxy."""
    idx = np.array(sorted(observed), dtype=int)
    targets = np.array([observed[i] for i in idx])
    system = kernel[np.ix_(idx, idx)] + RIDGE * np.eye(len(idx))
    cross = kernel[:, idx]
    mean = prior + cross @ np.linalg.solve(system, targets - prior[idx])
    variance = np.maximum(0, np.diag(kernel) - np.sum(cross * np.linalg.solve(system, cross.T).T, axis=1))
    mean = np.clip(mean, 0, 1)
    mean[idx] = targets
    variance[idx] = 0
    return mean, np.sqrt(variance)


def pick(scores, costs, budget, allowed=None):
    feasible = np.flatnonzero(costs <= budget)
    if allowed is not None:
        feasible = feasible[allowed[feasible]]
    return min(feasible, key=lambda i: (-round(float(scores[i]), 12), costs[i], i))


def acquire(mean, std, costs, budgets, observed, candidates):
    """Optimism and cost-sensitive decision relevance, with exploration floor."""
    upper = np.clip(mean + BETA * std, 0, 1)
    lower = np.clip(mean - BETA * std, 0, 1)
    relevance = np.zeros(len(mean))
    for budget in budgets:
        feasible = costs <= budget
        incumbent = pick(mean, costs, budget)
        reference_lower = np.max(lower[feasible])
        # A candidate may improve reward, or match the incumbent more cheaply.
        gain = np.maximum(0, upper - reference_lower)
        cheaper = (costs < costs[incumbent]) & (upper >= mean[incumbent] - 1e-12)
        relevance += feasible * (gain + 0.25 * cheaper)
    score = std * (0.1 + relevance / len(budgets))
    return max(candidates, key=lambda i: (score[i], -costs[i], -i))


def replay(a, costs, kernel, prior, initial, pool, budgets, query, extra, rng, adaptive):
    observed = dict(initial)
    history = []
    for step in range(extra + 1):
        mean, std = residual_posterior(kernel, prior, observed)
        history.append((mean, dict(observed)))
        if step == extra:
            break
        candidates = sorted(set(pool) - observed.keys())
        if not candidates:
            raise ValueError('Query budget exceeds available pool.')
        idx = acquire(mean, std, costs, budgets, observed, candidates) if adaptive else int(rng.choice(candidates))
        observed[idx] = query(idx)
    return history


def evaluate_task(sid, a, y, costs, seed, extra_counts):
    rng = np.random.default_rng(seed)
    degree = np.count_nonzero(a, axis=1)
    support = np.flatnonzero(degree <= 2)
    high = np.flatnonzero(degree > 2)
    # Reserve the same randomly selected high-order audit set for all methods.
    audit = np.sort(rng.choice(high, size=max(1, len(high) // 4), replace=False))
    pool = sorted(set(range(len(a))) - set(audit))
    extra_counts = sorted(set(min(x, len(high) - len(audit)) for x in extra_counts))
    max_extra = max(extra_counts)
    budgets = [int(costs[-1] * f) for f in FRACTIONS]
    kernel = kernel_matrix(a)
    query = lambda i: float(y[i])  # Only explicit simulated queries reveal labels.
    initial = {int(i): query(i) for i in support}
    singles = {i: r for i, r in initial.items() if degree[i] <= 1}
    additive = anchored_scores(a, singles, 1)
    pairwise = anchored_scores(a, initial, 2)
    bounded = np.clip(pairwise, 0, 1)
    adaptive = replay(a, costs, kernel, bounded, initial, pool, budgets, query, max_extra, rng, True)
    random_extra = replay(a, costs, kernel, bounded, initial, pool, budgets, query, max_extra, rng, False)
    # Same total labels, but randomly chosen globally (always observe discard).
    global_order = rng.permutation([i for i in pool if i != 0])
    metrics, decisions = [], []
    for extra in extra_counts:
        total = len(support) + extra
        global_obs = {0: query(0)}
        global_obs.update({int(i): query(int(i)) for i in global_order[:total - 1]})
        global_mean, _ = residual_posterior(kernel, np.full(len(a), 0.5), global_obs)
        methods = {
            'additive': (additive, singles), 'pairwise': (pairwise, initial),
            'bounded_pairwise': (bounded, initial), 'random_global': (global_mean, global_obs),
            'random_extra': random_extra[extra], 'adaptive_extra': adaptive[extra],
        }
        for name, (scores, obs) in methods.items():
            assert not set(audit) & obs.keys()
            if name in ('random_global', 'random_extra', 'adaptive_extra'):
                assert len(obs) == total
            error = scores[audit] - y[audit]  # Evaluation only, after selection.
            metrics.append(dict(sample_id=sid, seed=seed, extra=extra, method=name,
                                labels=len(obs), full_labels=len(a), audit_count=len(audit),
                                audit_indices="|".join(map(str, audit)),
                                observed_indices="|".join(map(str, sorted(obs))),
                                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2)))))
            for f, budget in zip(FRACTIONS, budgets):
                selected = pick(scores, costs, budget)
                oracle = pick(y, costs, budget)
                regret = y[oracle] - y[selected]
                # Compare bytes only if the achieved reward is oracle-optimal.
                excess = int(costs[selected] - costs[oracle]) if regret == 0 else None
                decisions.append(dict(sample_id=sid, seed=seed, extra=extra, method=name,
                                      fraction=f, budget=budget, labels=len(obs), allocation='|'.join(map(str, a[selected])),
                                      reward=y[selected], regret=regret, cost=int(costs[selected]),
                                      oracle_cost=int(costs[oracle]), excess_bytes=excess,
                                      oracle_reward=y[oracle], selected_observed=int(selected in obs),
                                      excess_ratio=(excess / costs[oracle] if excess is not None and costs[oracle] > 0 else None)))
    return metrics, decisions


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    a = np.array(list(itertools.product(range(3), repeat=3)))
    y = (np.count_nonzero(a, axis=1) >= 2).astype(float)
    costs = (a * [100, 110, 120]).sum(axis=1)
    metrics, decisions = evaluate_task('threshold', a, y, costs, 2026, [0, 2, 4])
    bounded = [r for r in metrics if r['method'] == 'bounded_pairwise']
    assert all(r['mae'] == 0 for r in bounded)
    assert all(r['regret'] == 0 and r['excess_bytes'] == 0 for r in decisions if r['method'] == 'bounded_pairwise')
    for r in decisions:
        assert r['cost'] <= r['budget'] and r['regret'] >= 0
    # Check that observed outcomes are reproduced exactly.
    k = kernel_matrix(a)
    obs = {0: 0., 1: 1.}
    m, s = residual_posterior(k, np.zeros(len(a)), obs)
    assert m[0] == 0 and m[1] == 1 and s[0] == s[1] == 0
    # Alter only audit labels: acquisitions and selected allocations must not change.
    high = np.flatnonzero(np.count_nonzero(a, axis=1) > 2)
    audit = np.random.default_rng(2026).choice(high, size=max(1, len(high) // 4), replace=False)
    changed = y.copy()
    changed[audit] = 1 - changed[audit]
    m2, d2 = evaluate_task('threshold', a, changed, costs, 2026, [0, 2, 4])
    assert [r['observed_indices'] for r in metrics] == [r['observed_indices'] for r in m2]
    assert [r['allocation'] for r in decisions] == [r['allocation'] for r in d2]
    print('Self-test passed: bounded threshold recovery, budget feasibility, query counts and audit isolation.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'results/sparse_counterfactual/20261124_194847')
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--extra', nargs='+', type=int, default=[0, 2, 4, 6])
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.seeds < 1 or min(args.extra) < 0:
        parser.error('Use positive seed count and nonnegative extra queries.')
    tasks = load_tasks(args.input)
    metrics, decisions = [], []
    for sid, a, y, costs in tasks:
        for seed in range(2026, 2026 + args.seeds):
            m, d = evaluate_task(sid, a, y, costs, seed, args.extra)
            metrics.extend(m)
            decisions.extend(d)
    out = args.input / 'adaptive_replay'
    out.mkdir(exist_ok=True)
    write_csv(out / 'audit_metrics.csv', metrics)
    write_csv(out / 'budget_decisions.csv', decisions)
    summary = []
    print('\nMATCHED-QUERY OFFLINE REPLAY (task/seed averaged)')
    print(f'{"Extra":>5} {"Method":>18} {"Labels":>8} {"Audit MAE":>10} {"Regret":>9} {"Excess B":>10} {"Optimal%":>9}')
    for extra in sorted({r['extra'] for r in metrics}):
        for method in ('additive', 'pairwise', 'bounded_pairwise', 'random_global', 'random_extra', 'adaptive_extra'):
            m = [r for r in metrics if r['extra'] == extra and r['method'] == method]
            d = [r for r in decisions if r['extra'] == extra and r['method'] == method]
            if not m:
                continue
            e = [r['excess_bytes'] for r in d if r['excess_bytes'] is not None]
            row = dict(extra=extra, method=method, mean_labels=float(np.mean([r['labels'] for r in m])),
                       audit_mae=float(np.mean([r['mae'] for r in m])), mean_regret=float(np.mean([r['regret'] for r in d])),
                       excess_bytes=float(np.mean(e)) if e else None, oracle_reward_rate=len(e)/len(d),
                       mean_cost=float(np.mean([r['cost'] for r in d])),
                       joint_optimal_rate=float(np.mean([r['regret'] == 0 and r['excess_bytes'] == 0 for r in d])),
                       success_excess_bytes=(float(np.mean([r['excess_bytes'] for r in d if r['reward'] == 1 and r['excess_bytes'] is not None]))
                                             if any(r['reward'] == 1 and r['excess_bytes'] is not None for r in d) else None))
            summary.append(row)
            ex = f'{row["excess_bytes"]:10.1f}' if e else '       N/A'
            print(f'{extra:5d} {method:>18} {row["mean_labels"]:8.2f} {row["audit_mae"]:10.4f} {row["mean_regret"]:9.4f} {ex} {row["oracle_reward_rate"]:9.2%}')
    write_csv(out / 'summary.csv', summary)
    (out / 'replay_config.json').write_text(json.dumps(dict(seeds=list(range(2026, 2026 + args.seeds)), extra=args.extra, ridge=RIDGE, beta=BETA, audit='random quarter of high-order allocations, fixed within task/seed', budget_fractions=FRACTIONS), indent=2))
    print('Saved:', out)


if __name__ == '__main__':
    main()
