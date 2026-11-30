"""Match original NLVR2 annotations to existing image pairs; aggregate matched rewards."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from collections import Counter, defaultdict

MODES = ('discard', 'low', 'medium')
ALLOCATIONS = list(itertools.product(MODES, repeat=2))


def pair_id(identifier):
    parts = identifier.split('-')
    if len(parts) != 4 or parts[-1] not in ('0', '1'):
        raise ValueError(f'Unexpected identifier: {identifier}')
    return '-'.join(parts[:-1])


def norm(text):
    return ' '.join(str(text).casefold().split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=False) + '\n'
    if path.exists() and path.read_text(encoding='utf-8') != payload:
        raise ValueError(f'Existing file differs: {path}; use a new output directory')
    path.write_text(payload, encoding='utf-8')


def match(records, annotations):
    local = {r['identifier']: r for r in records}
    if len(local) != len(records):
        raise ValueError('Duplicate local IDs')
    wanted = {pair_id(i) for i in local}
    official = {}
    for row in annotations:
        sid = row['identifier']
        if pair_id(sid) not in wanted:
            continue
        if sid in official:
            raise ValueError(f'Duplicate annotation: {sid}')
        official[sid] = row
    for sid, row in local.items():
        ref = official.get(sid)
        if ref is None or any(norm(row[k]) != norm(ref[k]) for k in ('sentence', 'label')):
            raise ValueError(f'Original annotation mismatch: {sid}')
    groups = defaultdict(list)
    for sid in local:
        groups[pair_id(sid)].append(sid)
    pairs, extra = [], []
    for pid, ids in groups.items():
        first = ids[0]
        second = pid + '-' + ('1' if first.endswith('-0') else '0')
        if second not in official or norm(official[second]['sentence']) == norm(local[first]['sentence']):
            continue
        # Reuse the exact same image files. Never substitute image URLs.
        record = local[first]
        if second in local:
            for field in ('image0', 'image1'):
                if sha(Path(record[field])) != sha(Path(local[second][field])):
                    raise ValueError(f'Different local image bytes for {pid}')
        else:
            extra.append(dict(identifier=second, sentence=official[second]['sentence'],
                              label=official[second]['label'], image0=record['image0'], image1=record['image1']))
        pairs.append(dict(pair_id=pid, source_group='-'.join(pid.split('-')[:2]),
                          query_ids=[first, second], labels=[norm(official[i]['label']) for i in (first, second)]))
    return pairs, extra


def prepare(args):
    records = json.loads(args.samples.read_text(encoding='utf-8'))
    with args.annotations.open(encoding='utf-8') as f:
        pairs, extra = match(records, (json.loads(line) for line in f if line.strip()))
    save(args.output/'companions.json', extra)
    save(args.output/'pairs.json', pairs)
    save(args.output/'source.json', dict(annotation_sha256=sha(args.annotations), samples_sha256=sha(args.samples)))
    print(f'Original rows: {len(records)} | Unique image pairs: {len(set(pair_id(r["identifier"]) for r in records))}')
    print(f'Matched distinct two-query pairs: {len(pairs)} | New queries: {len(extra)} | Additional VLM calls: {9*len(extra)}')
    print('Pairs with opposite labels:', sum(p['labels'][0] != p['labels'][1] for p in pairs))
    print('Saved:', args.output)


def read_run(path):
    cfg = json.loads((path/'config.json').read_text())
    manifest = {r['sample_id']: r for r in json.loads((path/'memory_manifest.json').read_text())}
    rows = defaultdict(dict)
    for line in (path/'predictions.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = (r['action_1'], r['action_2'])
        if a in rows[r['sample_id']] or not r['valid_response'] or r['reward'] not in (0, 1):
            raise ValueError('Duplicate or invalid reward')
        rows[r['sample_id']][a] = r
    return cfg, manifest, rows


def aggregate(args):
    pairs = json.loads((args.output/'pairs.json').read_text())
    cfg, manifest, rows = read_run(args.original)
    if args.companion:
        cfg2, manifest2, rows2 = read_run(args.companion)
        ignored = {'source', 'source_sha256', 'source_image_sha256'}
        if {k:v for k,v in cfg.items() if k not in ignored} != {k:v for k,v in cfg2.items() if k not in ignored}:
            raise ValueError('Incompatible VLM inference protocols')
        if set(rows) & set(rows2):
            raise ValueError('Duplicate query between original and companion runs')
        manifest.update(manifest2)
        rows.update(rows2)
    output, completed, changes = [], 0, 0
    for p in pairs:
        q1, q2 = p['query_ids']
        if any(set(rows.get(q, {})) != set(ALLOCATIONS) for q in (q1, q2)):
            continue
        if [im['sha256'] for im in manifest[q1]['images']] != [im['sha256'] for im in manifest[q2]['images']]:
            raise ValueError(f'Image identity mismatch: {p["pair_id"]}')
        completed += 1
        for a in ALLOCATIONS:
            r1, r2 = rows[q1][a], rows[q2][a]
            if r1['memory_bytes'] != r2['memory_bytes']:
                raise ValueError('Cost mismatch')
            if [norm(r1['ground_truth']), norm(r2['ground_truth'])] != p['labels']:
                raise ValueError('Ground truth mismatch')
            u1, u2 = r1['reward'], r2['reward']
            changes += u1 != u2
            output.append(dict(pair_id=p['pair_id'], source_group=p['source_group'], query_1=q1, query_2=q2,
                               action_1=a[0], action_2=a[1], memory_bytes=r1['memory_bytes'],
                               reward_1=u1, reward_2=u2, expected_reward=(u1+u2)/2))
    if not output:
        raise ValueError('No complete matched pairs; generate companion rewards first')
    path = args.output/'expected_utility.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    print(f'Complete two-query pairs: {completed}/{len(pairs)} | Expected utility labels: {len(output)}')
    print('Expected utility counts:', dict(sorted(Counter(r['expected_reward'] for r in output).items())))
    print(f'Query reward disagreement: {changes}/{len(output)} ({changes/len(output):.2%})')
    print('Saved:', path)


def self_test():
    local = [dict(identifier='train-1-0-0', sentence='First', label='True', image0='left.jpg', image1='right.jpg'),
             dict(identifier='train-2-0-0', sentence='Only', label='False', image0='a.jpg', image1='b.jpg')]
    annotations = local + [dict(identifier='train-1-0-1', sentence='Second', label='False')]
    pairs, extra = match(local, annotations)
    assert len(pairs) == len(extra) == 1 and extra[0]['image0'] == 'left.jpg'
    assert pairs[0]['labels'] == ['true', 'false']
    try:
        match(local, annotations[1:])
    except ValueError:
        pass
    else:
        raise AssertionError('Missing original annotation accepted')
    print('Self-test passed: pair matching, image reuse, missing annotation rejection.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('prepare', 'aggregate'), default='prepare')
    p.add_argument('--samples', type=Path, default=Path('data/nlvr2/expanded/samples.json'))
    p.add_argument('--annotations', type=Path, default=Path('data/nlvr2/train_annotations.json'))
    p.add_argument('--output', type=Path, default=Path('data/nlvr2/multiquery'))
    p.add_argument('--original', type=Path, default=Path('results/nlvr2_counterfactual/expanded'))
    p.add_argument('--companion', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.mode == 'prepare':
        prepare(args)
    else:
        aggregate(args)


if __name__ == '__main__':
    main()
