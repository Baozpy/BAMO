#!/usr/bin/env python3
"""Structural feasibility audit of Mem-Gallery. No model or reward evaluation."""
import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

REPO = 'Ethan-Bei/Mem-Gallery'
SEED = 2601


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def string_list(value, name):
    require(isinstance(value, list) and all(isinstance(x, str) and x for x in value), name)
    return value


def audit_file(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    sessions = doc['multi_session_dialogues']
    qas = doc['human-annotated QAs']
    require(isinstance(sessions, list) and isinstance(qas, list), f'{path.name}: invalid root arrays')
    rows, rounds, images = {}, set(), {}
    for s in sessions:
        sid = s['session_id']
        require(isinstance(sid, str) and sid and sid not in rows, f'{path.name}: duplicate session {sid}')
        local_rounds, local_ids, text_bytes, answer_bytes = set(), set(), 0, 0
        for r in s['dialogues']:
            rid = r['round']
            require(isinstance(rid, str) and rid not in rounds, f'{path.name}: duplicate round {rid}')
            rounds.add(rid)
            local_rounds.add(rid)
            u, a = r['user'], r['assistant']
            require(isinstance(u, str) and isinstance(a, str), f'{path.name}: invalid dialogue text')
            text_bytes += len(u.encode('utf-8')) + len(a.encode('utf-8'))
            answer_bytes += len(a.encode('utf-8'))
            ids = string_list(r.get('image_id', []), 'image_id')
            paths = string_list(r.get('input_image', []), 'input_image')
            require(len(ids) == len(paths), f'{path.name}: image count mismatch at {rid}')
            for iid, ip in zip(ids, paths):
                require(iid not in images or images[iid] == ip, f'{path.name}: inconsistent image path {iid}')
                images[iid] = ip
                local_ids.add(iid)
        rows[sid] = dict(scenario=path.stem, session_id=sid, rounds=len(local_rounds), images=len(local_ids),
                         text_bytes=text_bytes, answer_bytes=answer_bytes, scoped_qa=0, scoped_no_query_image=0,
                         scoped_with_query_image=0, scoped_visual_type=0, scoped_closed_candidate=0,
                         types=Counter(), _rounds=local_rounds)
    stats = Counter(total_qa=len(qas), sessions=len(rows), rounds=len(rounds), unique_history_image_ids=len(images))
    types = Counter()
    for q in qas:
        # Reference answer, question text, and caption payload are deliberately not inspected.
        point = q['point']
        require(isinstance(point, str), f'{path.name}: invalid QA type')
        types[point] += 1
        scope = string_list(q['session_id'], 'QA session_id')
        clues = string_list(q['clue'], 'QA clue')
        require(len(scope) == len(set(scope)), f'{path.name}: repeated QA session ID')
        if not scope or not set(scope).issubset(rows):
            stats['unknown_scope'] += 1
            continue
        if not set(clues).issubset(rounds):
            stats['unknown_clue'] += 1
            continue
        if len(scope) != 1:
            stats['multi_session_qa'] += 1
            continue
        row = rows[scope[0]]
        if not clues:
            stats['no_clue_qa'] += 1
            continue
        if not set(clues).issubset(row['_rounds']):
            stats['clue_outside_scope'] += 1
            continue
        if point in {'AR', 'KR', 'CD'}:
            stats['global_scope_risk_type'] += 1
            continue
        has_query_image = bool(q.get('question_image'))
        row['scoped_qa'] += 1
        row['scoped_with_query_image' if has_query_image else 'scoped_no_query_image'] += 1
        row['scoped_visual_type'] += int(point in {'VS', 'VR', 'TTL'})
        row['scoped_closed_candidate'] += int(point in {'VS', 'TR'})
        row['types'][point] += 1
        stats['scoped_qa'] += 1
    result = []
    for row in rows.values():
        row.pop('_rounds')
        row['types'] = json.dumps(dict(sorted(row['types'].items())), sort_keys=True)
        # Candidate windows, not verified answerable tasks. No clipping of history or image set.
        row['candidate'] = int(3 <= row['images'] <= 5 and row['scoped_qa'] >= 4)
        row['candidate_text_query_only'] = int(3 <= row['images'] <= 5 and row['scoped_no_query_image'] >= 4)
        result.append(row)
    return result, stats, types


def run(root, out, revision=None, expected=20):
    files = sorted(root.glob('*.json'))
    require(len(files) == expected, f'Expected {expected} scenario JSON files, found {len(files)} in {root}')
    names = [p.stem for p in files]
    random.Random(SEED).shuffle(names)
    # Fix membership before processing QA metadata or checking eligibility.
    n = len(names)
    split = {x: ('train' if i < n//2 else 'validation' if i < n//2+n//4 else 'test') for i,x in enumerate(names)}
    rows, by_split, types, counts = [], {}, Counter(), Counter()
    for p in files:
        r, s, t = audit_file(p)
        for row in r:
            row['split'] = split[p.stem]
        rows.extend(r)
        types.update(t)
        counts.update(s)
    for key in ('train', 'validation', 'test'):
        r = [x for x in rows if x['split'] == key]
        c = [x for x in r if x['candidate']]
        by_split[key] = dict(scenarios=sum(x == key for x in split.values()), sessions=len(r),
                             candidate_sessions=len(c), candidate_scenarios=len({x['scenario'] for x in c}),
                             candidate_queries=sum(x['scoped_qa'] for x in c),
                             candidate_query_images=sum(x['scoped_with_query_image'] for x in c),
                             candidate_text_query_only_sessions=sum(x['candidate_text_query_only'] for x in r),
                             candidate_n_histogram=dict(sorted(Counter(x['images'] for x in c).items())))
    summary = dict(repo=REPO, revision=revision, seed=SEED, input_hashes={p.name:digest(p) for p in files},
                   counts=dict(counts), qa_types=dict(sorted(types.items())), by_split=by_split,
                   candidate_rule='3-5 unique historical image IDs, >=4 scoped QA, nonempty local clues; exclude AR/KR/CD',
                   caveat='Structural candidates only. Session scope may be insufficient. No reference answer or question text inspected; no image or token verification. QA counts are for dataset construction, not policy inputs. Scenario-grouped split is proposed and must be preserved for any subsequent study.')
    out.mkdir(parents=True, exist_ok=True)
    split_path = out/'scenario_split.json'
    split_doc = dict(seed=SEED, revision=revision, membership=split, hashes=summary['input_hashes'])
    if split_path.exists():
        require(json.loads(split_path.read_text()) == split_doc, 'Existing split lock differs; use original source revision or a new explicitly versioned output directory')
    else:
        split_path.write_text(json.dumps(split_doc, indent=2, sort_keys=True)+'\n')
    with (out/'session_inventory.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print('MEM-GALLERY | STRUCTURAL AUDIT | no inference or reward access')
    print(json.dumps({'counts':dict(counts), 'by_split':by_split}, indent=2))
    print(f'Saved: {out}')
    return summary


def self_test():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)/'dialog'; root.mkdir()
        doc = {'multi_session_dialogues':[{'session_id':'D1','dialogues':[
            {'round':'D1:1','user':'u','assistant':'a','image_id':['a','b','c'],'input_image':['a.jpg','b.jpg','c.jpg']},
            {'round':'D1:2','user':'u','assistant':'a'}]}, {'session_id':'D2','dialogues':[{'round':'D2:1','user':'u','assistant':'a'}]}],
            'human-annotated QAs':[{'point':'VS','session_id':['D1'],'clue':['D1:1']} for _ in range(4)] +
            [{'point':'VR','session_id':['D1','D2'],'clue':['D1:1','D2:1']},
             {'point':'AR','session_id':['D1'],'clue':[]}, {'point':'KR','session_id':['D1'],'clue':['D1:1']},
             {'point':'VS','session_id':['D1'],'clue':['D2:1']}]}
        for i in range(4): (root/f's{i}.json').write_text(json.dumps(doc))
        s=run(root, Path(d)/'out', revision='fixture', expected=4)
        assert s['counts']['scoped_qa']==16 and s['counts']['multi_session_qa']==4
        assert s['counts']['clue_outside_scope']==4 and s['counts']['global_scope_risk_type']==4
        assert sum(x['candidate_sessions'] for x in s['by_split'].values())==4
        assert s['by_split']['test']['scenarios']==1
    print('Self-test passed: schema, scope isolation, scenario split, candidate counts.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--download', action='store_true', help='Download only dialogue JSON files from the public dataset')
    p.add_argument('--data', type=Path, default=Path('data/memgallery'))
    p.add_argument('--output', type=Path, default=Path('results/memgallery/structural_audit'))
    p.add_argument('--revision', default=None, help='Optional exact Hugging Face dataset commit')
    args=p.parse_args()
    if args.self_test: self_test(); return
    rev=args.revision
    if args.download:
        from huggingface_hub import HfApi, snapshot_download
        lock=args.output/'scenario_split.json'
        if rev is None and lock.exists(): rev=json.loads(lock.read_text())['revision']
        rev=HfApi().dataset_info(REPO, revision=rev).sha
        print(f'Dataset revision: {rev}', flush=True)
        snapshot_download(REPO, repo_type='dataset', revision=rev, allow_patterns=['data/dialog/*.json'], local_dir=str(args.data))
    run(args.data/'data'/'dialog', args.output, revision=rev)


if __name__=='__main__': main()
