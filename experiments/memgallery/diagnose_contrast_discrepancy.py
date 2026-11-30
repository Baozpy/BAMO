#!/usr/bin/env python3
"""Development-only full-acquisition LOQO contrast diagnostics.

Uses target rewards ONLY for retrospective evaluation and oracle diagnostics.
No deployment calibration, model calls, or test data access.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

RADII = (0.0, 0.25, 0.5, 1.0)
TOL = 1e-8
EXPECTED_HASHES = {
    'train': 'cdef8abd298112fe9be9133cfd17a6a129f3591a9d79cece97840eb700bc3c13',
    'validation': 'adc3e0c2f057c28d632fb4a974b4afe0dce54b38042b346b6faa09b85be40659',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def contrast_distance(support, target, rho):
    """min_p range(support @ p - target), p in contamination simplex.

    range(residual) equals max_{a,b} |residual[b]-residual[a]|.
    LP variables are p[0:q], lower residual endpoint, residual width.
    """
    support = np.asarray(support, dtype=float)
    target = np.asarray(target, dtype=float)
    n, q = support.shape
    require(n > 0 and q > 0 and target.shape == (n,), 'Invalid reward shape')
    require(0 <= rho <= 1, 'Invalid radius')
    ones = np.ones((n, 1))
    zeros = np.zeros((n, 1))
    A = np.vstack([np.hstack([support, -ones, -ones]),
                   np.hstack([-support, ones, zeros])])
    b = np.concatenate([target, -target])
    c = np.r_[np.zeros(q + 1), 1.0]
    result = linprog(c, A_ub=A, b_ub=b,
                     A_eq=np.r_[np.ones(q), 0., 0.][None, :], b_eq=[1.],
                     bounds=[((1-rho)/q, 1.)]*q + [(-1., 1.), (0., 2.)],
                     method='highs')
    require(result.success, f'Contrast LP failed: {result.message}')
    p = result.x[:q]
    residual = support @ p - target
    distance = float(np.ptp(residual))
    require(abs(distance-result.fun) <= TOL, 'LP objective mismatch')
    require(abs(p.sum()-1.) <= TOL and p.min() >= (1-rho)/q-TOL,
            'Infeasible contamination distribution')
    return distance


def selftest():
    S = np.array([[0., 1.], [1., 0.]])
    y = np.array([1., 0.])
    for rho in RADII:
        require(abs(contrast_distance(S, y, rho)-(1-rho)) < TOL,
                'Two-arm LP self-test failed')
    require(contrast_distance(np.ones((1, 2)), np.zeros(1), .5) < TOL,
            'Single-arm LP self-test failed')
    require(contrast_distance(S, S.mean(axis=1), .5) < TOL,
            'Uniform target LP self-test failed')
    print('Contrast LP self-tests passed.', flush=True)


def rows_for_episode(core, ep):
    R = np.asarray(ep['R'], dtype=float)
    require(R.ndim == 2 and R.shape[1] >= 2 and np.isfinite(R).all(), 'Invalid rewards')
    require(R.min() >= -TOL and R.max() <= 1+TOL, 'Reward outside [0,1]')
    for held in range(R.shape[1]):
        S, y = np.delete(R, held, axis=1), R[:, held]
        mean = S.mean(axis=1)
        # All choices come from fully observed support only.
        nominal_states = core.state(S, S, ep['domain'], 0.)[0]
        for rho in RADII:
            C = core.contrast(S, S, rho)[0]
            states = core.state(S, S, ep['domain'], rho)[0]
            require(len(states) == len(nominal_states), 'Budget domain mismatch')
            for st, st0 in zip(states, nominal_states):
                b, f, w, base, a, U, V, _, _ = st
                b0, f0, w0, base0, a0, _, _, _, _ = st0
                f = np.asarray(f, dtype=int)
                require(b == b0 and np.array_equal(f, f0) and abs(w-w0) < TOL and base == base0,
                        'Budget or baseline changed across radii')
                robust = C[np.ix_(f, f)].max(axis=1)
                best = float(robust.min())
                ties = f[np.isclose(robust, best, atol=TOL, rtol=0)]
                require(a in ties and abs(float(U)-best) < TOL and abs(float(U)-float(V)) < TOL,
                        'Full-acquisition certificate mismatch')
                require(abs(float(mean[a0])-float(mean[f].max())) < TOL,
                        'Nominal choice is not support-optimal')
                oracle = float(y[f].max())
                held_regret = oracle-float(y[a])
                nominal_choice_regret = oracle-float(y[a0])
                baseline = oracle-float(y[base])
                tie_regrets = oracle-y[ties]
                delta = contrast_distance(S[f], y[f], rho)
                uniform_delta = float(np.ptp(mean[f]-y[f]))
                violation = max(0., held_regret-float(U))
                require(delta <= uniform_delta+TOL, 'Uniform discrepancy bound failed')
                require(held_regret <= float(U)+delta+TOL, 'Contrast transfer inequality failed')
                yield dict(split=ep['split'], scenario=ep['scenario'], episode=ep['episode'],
                           heldout_index=held, rho=rho, budget=b, weight=float(w),
                           feasible_allocations=len(f), selected=int(a), nominal_selected=int(a0),
                           baseline_selected=int(base), robust_optimal_ties=len(ties),
                           support_robust_regret=float(U), support_nominal_regret=float(mean[f].max()-mean[a]),
                           heldout_regret=held_regret, baseline_regret=baseline,
                           excess_over_baseline=held_regret-baseline,
                           nominal_choice_heldout_regret=nominal_choice_regret,
                           robust_minus_nominal=held_regret-nominal_choice_regret,
                           selection_differs_from_nominal=float(a!=a0),
                           tie_best_heldout_regret=float(tie_regrets.min()),
                           tie_worst_heldout_regret=float(tie_regrets.max()),
                           tie_headroom=float(held_regret-tie_regrets.min()),
                           tie_best_excess_over_baseline=float(tie_regrets.min()-baseline),
                           any_robust_tie_beats_baseline=float(tie_regrets.min()<baseline-TOL),
                           contrast_delta=delta, uniform_contrast_delta=uniform_delta,
                           required_additive_slack=violation,
                           below_target=float(held_regret>float(U)+core.EPS),
                           transfer_bound_slack=float(U)+delta-held_regret)


METRICS = ['support_robust_regret', 'support_nominal_regret', 'heldout_regret',
           'baseline_regret', 'excess_over_baseline', 'nominal_choice_heldout_regret',
           'robust_minus_nominal', 'selection_differs_from_nominal',
           'tie_best_heldout_regret', 'tie_worst_heldout_regret', 'tie_headroom',
           'tie_best_excess_over_baseline', 'any_robust_tie_beats_baseline',
           'contrast_delta', 'uniform_contrast_delta', 'required_additive_slack',
           'below_target', 'transfer_bound_slack']


def summarize(df):
    keys = ['split', 'scenario', 'episode', 'heldout_index', 'rho']
    weights = df.groupby(keys)['weight'].sum()
    require(np.allclose(weights, 1., atol=TOL, rtol=0), 'Budget weights do not sum to one')
    weighted = df[keys].copy()
    for m in METRICS:
        weighted[m] = df[m] * df['weight']
    query = weighted.groupby(keys, as_index=False)[METRICS].sum()
    episode = query.groupby(['split', 'scenario', 'episode', 'rho'], as_index=False)[METRICS].mean()
    scenario = episode.groupby(['split', 'scenario', 'rho'], as_index=False)[METRICS].mean()
    summary = scenario.groupby(['split', 'rho'], as_index=False)[METRICS].mean()
    return query, episode, scenario, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-audit', type=Path)
    p.add_argument('--validation-audit', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--reference-summary', type=Path, default=Path('results/memgallery/certified_heldout_development/heldout_summary.csv'))
    p.add_argument('--core-dir', type=Path, default=Path('results/memgallery/certified_replay_design'))
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    selftest()
    if args.self_test:
        return
    require(args.train_audit and args.validation_audit and args.output, 'Both development audits and output are required')
    require(not args.output.exists(), 'Refusing to overwrite existing output directory')
    # Reject anything except the exact two previously used development archives.
    hashes = {}
    for split, path in [('train', args.train_audit), ('validation', args.validation_audit)]:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        require(h == EXPECTED_HASHES[split], f'{split} archive hash does not match the recorded development protocol')
        hashes[split] = h
    sys.path.insert(0, str(args.core_dir.resolve()))
    import evaluate_bamo_certified_replay as core
    require(abs(core.RHO-.5)<TOL, 'Unexpected reference radius')
    episodes = core.load('train', args.train_audit)+core.load('validation', args.validation_audit)
    require(len(episodes)==10 and len({e['scenario'] for e in episodes})==9, 'Unexpected development inventory')
    require(not ({e['scenario'] for e in episodes if e['split']=='train'} &
                 {e['scenario'] for e in episodes if e['split']=='validation'}), 'Scenario overlap')
    rows = []
    for ep in episodes:
        rows.extend(rows_for_episode(core, ep))
        print(ep['split'], ep['episode'], 'complete', flush=True)
    budget = pd.DataFrame(rows)
    query, episode, scenario, summary = summarize(budget)
    require(len(query)==52*len(RADII), 'Unexpected query inventory')
    # Reproduce the original full-acquisition LOQO summary at rho=.5.
    ref = pd.read_csv(args.reference_summary)
    ref = ref[(ref['method']=='shared_budget_witness') & (ref['fraction']==1.)].set_index('split')
    current = summary[summary['rho']==.5].set_index('split')
    require(set(ref.index)==set(current.index)=={'train','validation'}, 'Reference split mismatch')
    for old, new in [('heldout_regret','heldout_regret'), ('baseline_regret','baseline_regret'),
                     ('proxy_regret','support_robust_regret'), ('nominal','support_nominal_regret'),
                     ('support_cert_below_target','below_target')]:
        require(np.allclose(ref.loc[current.index,old], current[new], atol=TOL,rtol=0), f'Reference mismatch: {old}')
    args.output.mkdir(parents=True)
    for name, df in [('budget_diagnostics',budget), ('query_diagnostics',query),
                     ('episode_diagnostics',episode), ('scenario_diagnostics',scenario), ('contrast_summary',summary)]:
        df.to_csv(args.output / (name+'.csv'), index=False)
    config = dict(protocol='development LOQO; target-informed oracle diagnostics only', hashes=hashes,
                  radii=list(RADII), reference_summary=str(args.reference_summary),
                  tie_tolerance=TOL, reference_reproduced=True, test_accessed=False)
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('\n=== REFERENCE FULL-ACQUISITION REPRODUCED ===')
    print('\n=== RADIUS AND CONTRAST SUMMARY ===')
    print(summary[['split','rho','heldout_regret','baseline_regret','robust_minus_nominal',
                   'contrast_delta','uniform_contrast_delta','required_additive_slack','below_target',
                   'tie_headroom','tie_best_excess_over_baseline']].to_string(index=False))
    print('\n=== VALIDATION EPISODES AT ORIGINAL RADIUS ===')
    print(episode[(episode['split']=='validation') & (episode['rho']==.5)][
        ['episode','heldout_regret','baseline_regret','robust_minus_nominal','contrast_delta',
         'required_additive_slack','tie_headroom','tie_best_excess_over_baseline']].to_string(index=False))
    print('\nSaved:',args.output)


if __name__ == '__main__':
    main()
