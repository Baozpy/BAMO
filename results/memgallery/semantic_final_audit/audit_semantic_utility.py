"""Verify recorded semantic experiment and replay policies, without model calls."""
import argparse
import csv
import importlib
import io
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, where='root'):
    if isinstance(a, dict) and isinstance(b, dict):
        require(set(a) == set(b), 'Key mismatch: ' + where)
        for k in a:
            equal(a[k], b[k], where + '/' + str(k))
    elif isinstance(a, list) and isinstance(b, list):
        require(len(a) == len(b), 'Length mismatch: ' + where)
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, where + '/' + str(i))
    elif isinstance(a, float) or isinstance(b, float):
        require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), 'Float mismatch: ' + where)
    else:
        require(a == b, 'Value mismatch: ' + where)


def compare_csv(z, name, actual):
    rows = list(csv.DictReader(io.StringIO(z.read(name).decode())))
    require(len(rows) == len(actual), 'CSV row count: ' + name)
    for i, (got, expected) in enumerate(zip(rows, actual)):
        require(set(got) == set(expected), 'CSV schema: ' + name)
        for k, v in expected.items():
            if isinstance(v, float):
                equal(float(got[k]), v, name + ':' + str(i) + ':' + k)
            else:
                require(got[k] == str(v), 'CSV mismatch: ' + name + ':' + str(i) + ':' + k)
    return len(rows)


def run(args):
    sys.path.insert(0, str(args.design_dir.resolve()))
    m = importlib.import_module('evaluate_memgallery_semantic_utility')
    d = m.load_design(args.design_dir / 'history_only_design.json')
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.reward_zip) as z, tempfile.TemporaryDirectory() as temp:
        require(z.testzip() is None, 'Corrupt input ZIP')
        names = z.namelist()
        require(len(names) == len(set(names)), 'Duplicate ZIP member')
        cfg_names = [n for n in names if n.endswith('/extraction_config.json')]
        require(len(cfg_names) == 1, 'Expected one extraction configuration')
        root = cfg_names[0].removesuffix('extraction_config.json')
        out = Path(temp)
        (out / 'extraction_config.json').write_bytes(z.read(cfg_names[0]))
        (out / 'evidence_cache').mkdir()
        for n in names:
            if n.startswith(root + 'evidence_cache/') and n.endswith('.json'):
                require(n == root + 'evidence_cache/' + Path(n).name, 'Unexpected cache path')
                (out / 'evidence_cache' / Path(n).name).write_bytes(z.read(n))
        units = m.load_units(d, out, False)
        training = m.load_rewards(d, args.input_dir, 'train')
        plans = m.plan_policies(d, units, training)
        locked = json.loads(z.read(root + 'semantic_policy_plan.json'))
        equal(locked, {'design_sha256': m.DESIGN_SHA, 'evidence_sha256': m.sha(m.canon(units)), 'policies': plans, 'mock': False})
        validation = m.load_rewards(d, args.input_dir, 'validation')
        evidence_stats = []
        totals = Counter()
        for e, us in sorted(units.items()):
            cache = m.read_json(out / 'evidence_cache' / (m.sha(e.encode())[:20] + '.json'))
            counts = Counter(tuple(u['required_blocks']) for u in us)
            stats = dict(episode_id=e, split=d['episodes'][e]['split'], units=len(us), early_only=counts[(0,)], middle_only=counts[(1,)], recent_only=counts[(2,)], multi_block=sum(v for k, v in counts.items() if len(k)>1), quotes=sum(len(u['evidence']) for u in us), attempts=len(cache['attempts']), seconds=cache['seconds'], input_tokens=sum(r['raw_response']['prompt_eval_count'] for r in cache['attempts']), output_tokens=sum(r['raw_response']['eval_count'] for r in cache['attempts']))
            evidence_stats.append(stats)
            totals.update({k:v for k,v in stats.items() if k not in ('episode_id','split')})
        changed = []
        pairs = []
        report = []
        verified_rows = 0
        for split, bank in [('train',training),('validation',validation)]:
            for name, exclude, plan in [('all',False,plans['all']),('exclude_flagged',True,plans['exclude_flagged']),('fixed_primary_exclude_flagged',True,plans['all'])]:
                summary, eps, dec = m.metrics(d, plan, bank, split, exclude)
                for file, rows in [('summary.csv',summary),('episode_summary.csv',eps),('decisions.csv',dec)]:
                    verified_rows += compare_csv(z, root + f'evaluation/{split}/{name}/{file}', rows)
                report.extend(dict(split=split,scoring=name,**r) for r in summary)
                index = {(r['episode_id'],r['budget'],r['method']):r for r in dec}
                for method, baseline in [('semantic_coverage_low',m.BASE),('semantic_unary_low','adaptive_unary_low')]:
                    rows = [r for r in dec if r['method']==method and r['n_feasible']>1]
                    cnt = Counter()
                    for r in rows:
                        b = index[r['episode_id'],r['budget'],baseline]
                        delta = r['utility']-b['utility']
                        cnt['changed'] += r['allocation']!=b['allocation']
                        cnt['win'] += delta>1e-12
                        cnt['loss'] += delta< -1e-12
                        cnt['tie'] += abs(delta)<=1e-12
                        if r['allocation']!=b['allocation']:
                            changed.append(dict(split=split,scoring=name,method=method,baseline=baseline,episode_id=r['episode_id'],budget=r['budget'],baseline_allocation=b['allocation'],allocation=r['allocation'],baseline_utility=b['utility'],utility=r['utility'],delta=delta))
                    pairs.append(dict(split=split,scoring=name,method=method,baseline=baseline,budgets=len(rows),**{k:cnt[k] for k in ('changed','win','tie','loss')}))
        verified_rows += compare_csv(z,root+'evaluation/combined_summary.csv',report)
        evidence = []
        for e, us in sorted(units.items()):
            for i,u in enumerate(us):
                evidence.append(dict(episode_id=e,unit=i+1,claim=u['claim'],required_blocks=json.dumps(u['required_blocks']),evidence=json.dumps(u['evidence'],ensure_ascii=False)))
        verified_rows += compare_csv(z,root+'evidence_review.csv',evidence)
    m.save_csv(args.output/'evidence_inventory.csv',evidence_stats)
    m.save_csv(args.output/'paired_summary.csv',pairs)
    m.save_csv(args.output/'changed_decisions.csv',changed)
    m.save_csv(args.output/'combined_summary.csv',report)
    verification = dict(archive_sha256=m.sha(args.reward_zip.read_bytes()),design_sha256=m.DESIGN_SHA,verified_csv_rows=verified_rows,episodes=len(units),train_reward_cells=sum(len(qs) for aa in training.values() for qs in aa.values()),validation_reward_cells=sum(len(qs) for aa in validation.values() for qs in aa.values()),**dict(totals),model_calls=0,policy_match=True,quote_validation=True)
    (args.output/'verification.json').write_text(json.dumps(verification,indent=2,sort_keys=True)+'\n')
    print(json.dumps(verification,indent=2))
    for r in pairs:
        if r['scoring']=='all':print(r)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reward-zip',type=Path,required=True)
    p.add_argument('--design-dir',type=Path,required=True)
    p.add_argument('--input-dir',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
