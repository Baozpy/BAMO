"""Pilot: anchored first/second-order reward reconstruction vs full enumeration."""
import argparse
import csv
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_IDS = ('xh_11', 'xh_42', 'xh_28', 'wc_43')
FRACTIONS = (0.01, 0.015, 0.02, 0.03, 0.05, 0.10, 0.25, 0.50, 1.0)


def support_size(n, k, order):
    return sum(math.comb(n, j) * (k - 1) ** j for j in range(order + 1))


def anchored_predict(a, rewards, order):
    """Reference action is index zero (discard); no higher-order labels accessed."""
    n = len(a)
    base = (0,) * n
    r0 = rewards[base]
    active = [i for i, action in enumerate(a) if action != 0]
    singles = {}
    for i in active:
        key = list(base)
        key[i] = a[i]
        singles[i] = rewards[tuple(key)]
    value = r0 + sum(r - r0 for r in singles.values())
    if order == 2:
        for i, j in itertools.combinations(active, 2):
            key = list(base)
            key[i], key[j] = a[i], a[j]
            value += rewards[tuple(key)] - singles[i] - singles[j] + r0
    return float(value)


def pick(allocations, scores, costs, budget):
    feasible = [a for a in allocations if costs[a] <= budget]
    return min(feasible, key=lambda a: (-scores[a], costs[a], a))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    n, k = 3, 3
    allocations = list(itertools.product(range(k), repeat=n))
    exact = {a: 0.2 + 0.1 * sum(a) + 0.03 * a[0] * a[2] for a in allocations}
    labels = {a: r for a, r in exact.items() if sum(x != 0 for x in a) <= 2}
    assert len(labels) == support_size(n, k, 2) == 19
    assert max(abs(anchored_predict(a, labels, 2) - exact[a]) for a in allocations) < 1e-12
    # A pure three-way effect cannot be recovered from one/two-item interventions.
    triple = {a: float(all(x != 0 for x in a)) for a in allocations}
    low_order = {a: r for a, r in triple.items() if sum(x != 0 for x in a) <= 2}
    assert anchored_predict((1, 1, 1), low_order, 2) == 0
    assert triple[(1, 1, 1)] == 1
    print('Self-test passed: exact quadratic recovery and higher-order counterexample.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen3.5:27b')
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--samples', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--modes', nargs='+', default=['discard', 'low', 'medium'])
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    from datasets import load_dataset
    from evaluate_visual_fidelity import (
        DATASET_NAME, FIDELITY_MODES, check_ollama, encode_image,
        call_vlm, normalize_answer,
    )
    from build_real_counterfactual_dataset import build_allocation_prompt

    modes = tuple(args.modes)
    if (len(modes) < 2 or modes[0] != 'discard' or len(set(modes)) != len(modes)
            or any(m not in FIDELITY_MODES for m in modes)):
        parser.error('Use distinct known modes starting with discard.')

    model_info = check_ollama(args.model)
    dataset = load_dataset(DATASET_NAME, 'mantis_eval', split='test')
    indices = {sid: i for i, sid in enumerate(dataset['id'])}
    ids = SAMPLE_IDS[:args.samples]
    selected = dataset.select([indices[sid] for sid in ids])
    out = ROOT / 'results' / 'sparse_counterfactual' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    config = {
        'model': args.model, 'digest': model_info.get('digest'), 'context': args.context,
        'dataset': DATASET_NAME, 'sample_ids': list(ids), 'modes': list(modes),
        'max_sides': {m: FIDELITY_MODES[m] for m in modes}, 'seed': args.seed,
        'purpose': 'within-task reconstruction pilot; not a learned online policy',
        'reference': 'discard', 'decision_score': 'raw, tie-break by lower bytes',
        'budget_reference': 'cost of highest included resolution for all images',
    }
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print('Output:', out, flush=True)
    rng = np.random.default_rng(args.seed)
    summaries, decisions, reconstructed = [], [], []
    with (out / 'predictions.jsonl').open('w', encoding='utf-8') as log:
        for sample in selected:
            sid = sample['id']
            n, k = len(sample['images']), len(modes)
            assert n >= 3
            allocations = list(itertools.product(range(k), repeat=n))
            degree = {a: sum(x != 0 for x in a) for a in allocations}
            train = [a for a in allocations if degree[a] <= 2]
            test = [a for a in allocations if degree[a] > 2]
            assert len(train) == support_size(n, k, 2)
            assert test
            representations = [{m: encode_image(im, FIDELITY_MODES[m])
                                for m in modes if m != 'discard'} for im in sample['images']]
            costs = {a: sum(representations[i][modes[x]]['bytes']
                            for i, x in enumerate(a) if x) for a in allocations}
            letters = 'ABCDE'[:len(sample['options'])]
            truth = normalize_answer(sample['answer'])
            assert truth in letters
            rewards = {}
            print(f'\n{sid}: N={n}, K={k}, support={len(train)}, full={len(allocations)}', flush=True)
            # Observe low-order interventions first; remaining calls are audit labels only.
            order = [train[i] for i in rng.permutation(len(train))] + [test[i] for i in rng.permutation(len(test))]
            for t, a in enumerate(order, 1):
                names = tuple(modes[x] for x in a)
                retained = [representations[i][modes[x]]['base64'] for i, x in enumerate(a) if x]
                result = call_vlm(args.model, build_allocation_prompt(sample, names), retained,
                                  args.context, valid_letters=letters)
                pred = normalize_answer(result['answer'])
                valid = pred is not None and pred in letters
                row = {'sample_id': sid, 'allocation': list(names), 'degree': degree[a],
                       'role': 'support' if degree[a] <= 2 else 'audit', 'memory_bytes': costs[a],
                       'ground_truth': truth, 'prediction': pred, 'raw_answer': result['answer'],
                       'valid_response': int(valid), 'reward': int(pred == truth) if valid else None,
                       'prompt_tokens': result.get('prompt_tokens'), 'generated_tokens': result.get('generated_tokens'),
                       'done_reason': result.get('done_reason'), 'elapsed_seconds': result.get('elapsed_seconds')}
                log.write(json.dumps(row) + '\n')
                log.flush()
                if not valid:
                    raise RuntimeError(f'Invalid label for {sid} {names}; raw output saved. Do not treat as utility zero.')
                rewards[a] = row['reward']
                print(f'{t:3d}/{len(order)} {names} reward={rewards[a]} cost={costs[a]}', flush=True)

            # Restrict model input to queried interventions even though audit labels now exist.
            single_labels = {a: rewards[a] for a in train if degree[a] <= 1}
            pair_labels = {a: rewards[a] for a in train}
            methods = {'additive': {a: anchored_predict(a, single_labels, 1) for a in allocations},
                       'pairwise': {a: anchored_predict(a, pair_labels, 2) for a in allocations}}
            for name, scores in methods.items():
                error = np.array([scores[a] - rewards[a] for a in test])
                clipped_error = np.array([np.clip(scores[a], 0, 1) - rewards[a] for a in test])
                num_labels = len(single_labels) if name == 'additive' else len(pair_labels)
                record = {'sample_id': sid, 'method': name, 'n': n, 'k': k, 'labels_used': num_labels,
                          'full_labels': len(allocations), 'heldout_count': len(test),
                          'label_saving': 1 - num_labels / len(allocations),
                          'heldout_mae': float(np.abs(error).mean()), 'heldout_rmse': float(np.sqrt(np.mean(error ** 2))),
                          'heldout_clipped_mse': float(np.mean(clipped_error ** 2)),
                          'heldout_max_abs_error': float(np.abs(error).max())}
                summaries.append(record)
                print(f'{name:8s} labels={num_labels} heldout MAE={record["heldout_mae"]:.4f} '
                      f'RMSE={record["heldout_rmse"]:.4f}', flush=True)
            for a in allocations:
                reconstructed.append({'sample_id': sid, 'allocation': '|'.join(modes[x] for x in a),
                                      'degree': degree[a], 'memory_bytes': costs[a], 'reward': rewards[a],
                                      'additive_score': methods['additive'][a], 'pairwise_score': methods['pairwise'][a]})
            # Use cost of the highest included resolution on all images as budget scale.
            reference_cost = costs[(k - 1,) * n]
            uniform = [a for a in allocations if len(set(a)) == 1]
            for fraction in FRACTIONS:
                budget = int(reference_cost * fraction)
                oracle = pick(allocations, rewards, costs, budget)
                choices = {'uniform_oracle': pick(uniform, rewards, costs, budget), 'full_oracle': oracle}
                choices.update({name: pick(allocations, scores, costs, budget) for name, scores in methods.items()})
                print(f'Budget={fraction:.1%}: ' + ' | '.join(f'{name}={rewards[a]}' for name, a in choices.items()))
                for name, a in choices.items():
                    decisions.append({'sample_id': sid, 'method': name, 'budget_fraction': fraction,
                                      'budget_bytes': budget, 'allocation': '|'.join(modes[x] for x in a),
                                      'cost': costs[a], 'reward': rewards[a], 'oracle_reward': rewards[oracle],
                                      'regret': rewards[oracle] - rewards[a]})
            # Persist completed tasks even if a later task fails.
            write_csv(out / 'reconstruction_summary.csv', summaries)
            write_csv(out / 'reconstructed_rewards.csv', reconstructed)
            write_csv(out / 'budget_decisions.csv', decisions)

    print('\nMACRO-AVERAGED HELDOUT ERRORS (equal task weights)')
    for name in ('additive', 'pairwise'):
        group = [r for r in summaries if r['method'] == name]
        print(f'{name}: MAE={np.mean([r["heldout_mae"] for r in group]):.4f}, '
              f'label saving={np.mean([r["label_saving"] for r in group]):.2%}')
    print('\nMEAN DECISION REGRET (equal task weights)')
    for f in FRACTIONS:
        print(f'{f:.1%}: ' + ' | '.join(f'{name}={np.mean([r["regret"] for r in decisions if r["method"] == name and r["budget_fraction"] == f]):.4f}'
                                     for name in ('uniform_oracle', 'additive', 'pairwise', 'full_oracle')))
    print('Saved:', out)


if __name__ == '__main__':
    main()
