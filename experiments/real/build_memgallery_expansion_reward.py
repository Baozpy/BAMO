"""Locked train-only expansion: paired text/visual endpoints and fixed singleton pool."""
import argparse
import csv
import io
import json
import random
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import requests
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint
import prepare_memgallery_expansion as ex

PROTOCOL = 'memgallery-expansion-reward-v1'
APPROVAL_SHA = 'a380eda6ffed56a539de304e50f37012232dc9946c3a5f9d3b02157c88cb9935'
DEPENDENCIES = {
    base: '256fde8b8495b65b54722d101832bac65f0cf0e589e00da3ecbd192a47f8a70d',
    joint: 'd58251c554bba3db80b0c56f305849c7821c624eb05fad2409921278ba4e98b9',
    ex: '1c24431851aa12162039169b50e849c71552579158e6a945548a03032d2732c1',
}


def prepare(args):
    for module, digest in DEPENDENCIES.items():
        base.check(base.sha(Path(module.__file__).read_bytes()) == digest, f'Dependency changed: {module.__name__}')
    ab = args.approval.read_bytes()
    base.check(base.sha(ab) == APPROVAL_SHA, 'Approval changed')
    approval = json.loads(ab)
    base.check(approval['protocol'] == PROTOCOL and approval['split'] == 'train', 'Wrong approval')
    base.check(base.sha(args.approval.with_name('visual_scope_review.csv').read_bytes()) == approval['visual_review_sha256'], 'Visual review changed')
    plan = ex.plan(args.prepared, args.audit)
    base.check(base.sha(ex.canonical(plan)) == approval['plan_sha256'], 'Plan changed')
    base.check(plan['prepared_hashes'] == approval['prepared_hashes'], 'Prepared lock mismatch')
    obs = {o['episode_id']: o for o in json.loads((args.prepared / 'observations.json').read_bytes())}
    queries = {q['query_id']: q for q in json.loads((args.prepared / 'evaluation_queries.json').read_bytes())}
    reps = {}
    with zipfile.ZipFile(args.images) as z:
        names = z.namelist()
        base.check(len(names) == len(set(names)) == 54 and z.testzip() is None, 'Invalid archive')
        base.check(z.read('expansion_plan.json') == ex.canonical(plan), 'Image plan differs')
        mb = z.read('manifest.json')
        base.check(base.sha(mb) == approval['image_manifest_sha256'], 'Image manifest changed')
        m = json.loads(mb)
        base.check(m['revision'] == approval['revision'] and m['plan_sha256'] == approval['plan_sha256'], 'Provenance mismatch')
        for r in m['images']:
            key = (r['episode_id'], r['image_id'])
            base.check(key not in reps, 'Duplicate image key')
            for kind in ('low', 'preview'):
                b = z.read(r[kind + '_archive_path'])
                base.check(base.sha(b) == r[kind + '_sha256'] and len(b) == r[kind + '_bytes'], 'Image bytes changed')
                if kind == 'low': reps[key] = (r['source_path'], b)
        base.check(set(reps) == {(r['episode_id'], r['image_id']) for r in plan['images']}, 'Image coverage mismatch')
    cases = []
    for qid in approval['query_ids']:
        q = queries[qid]; e = q['episode_id']; o = obs[e]; n = len(o['memories'])
        base.check(e in approval['episode_ids'] and 3 <= n <= 5, 'Unexpected episode')
        base.check(set(q['clue_rounds']) <= {r['round'] for r in o['history']}, 'Clue outside session')
        for m in o['memories']:
            base.check(reps[(e, m['image_id'])][0] == m['path'], 'Source path mismatch')
        masks = ['D' * n, 'L' * n] + ['D' * i + 'L' + 'D' * (n - i - 1) for i in range(n)]
        for mode in ('R', 'F'):
            text, kept = joint.retained_history(o, mode)
            history = base.history(o, 1)
            u = sum(len(r['user'].encode()) for r in kept)
            v = sum(len(r['assistant'].encode()) for r in kept)
            for mask in masks:
                alloc = mode + ':' + mask
                p = base.make_prompt(o, q['question'], '1:' + mask)
                boundary = 'Historical conversation:\n' + history + '\n\nEvaluation question:'
                base.check(p.count(boundary) == 1, 'Prompt boundary mismatch')
                p = p.replace(boundary, 'Historical conversation:\n' + text + '\n\nEvaluation question:', 1)
                images = [reps[(e, m['image_id'])][1] for m, k in zip(o['memories'], mask) if k == 'L']
                ib = sum(map(len, images))
                cases.append(dict(case_id=base.sha(base.canonical([PROTOCOL, qid, alloc]))[:24], episode_id=e, query_id=qid,
                                  allocation=alloc, point=q['point'], question=q['question'], reference_answer=q['reference_answer'],
                                  history_full=history, prompt=p, prompt_sha256=base.sha(p.encode()), images=images,
                                  image_hashes=[base.sha(b) for b in images], user_bytes=u, answer_bytes=v, image_bytes=ib,
                                  memory_bytes=u+v+ib, retained_rounds=len(kept), total_rounds=len(o['history'])))
    base.check(len(cases) == len({c['case_id'] for c in cases}) == 372, 'Case inventory mismatch')
    base.check(len(approval['query_ids']) == 30 and len(approval['episode_ids']) == 5, 'Approval inventory mismatch')
    random.Random(2610).shuffle(cases)
    config = dict(protocol=PROTOCOL, split='train', model=base.MODEL, model_digest=base.DIGEST,
                  context=8192, max_tokens=512, temperature=0, seed=2026, think=False,
                  approval_sha256=APPROVAL_SHA, script_sha256=base.sha(Path(__file__).read_bytes()),
                  dependency_sha256={m.__name__: d for m, d in DEPENDENCIES.items()},
                  case_hashes={c['case_id']: c['prompt_sha256'] for c in cases},
                  image_hashes={c['case_id']: c['image_hashes'] for c in cases},
                  cost='Retained UTF-8 user and assistant content plus exact L JPEG bytes; fixed IDs and overhead excluded',
                  scoring=approval['scoring'], flagged_query_ids=approval['flagged_query_ids'])
    return cases, config


def endpoint(c):
    mask = c['allocation'].split(':')[1]
    return len(set(mask)) == 1


def run(args, cases, config, simulate=False):
    url = args.url.rstrip('/')
    args.output.mkdir(parents=True, exist_ok=True)
    base.lock_file(args.output / 'config.json', dict(config, simulation=simulate, url=url))
    cache = args.output / 'cache'; cache.mkdir(exist_ok=True)
    failed = args.output / 'failed'; failed.mkdir(exist_ok=True)
    by_id = {c['case_id']: c for c in cases}
    existing = {}
    for f in cache.glob('*.json'):
        base.check(f.stem in by_id, f'Unexpected cache entry: {f}')
        r = json.loads(f.read_bytes()); c = by_id[f.stem]
        base.check(r['meta'] == joint.meta(c) and r['answer'] == base.validate_response(r['raw_response']), f'Cache mismatch: {f}')
        existing[f.stem] = r
    selected = [c for c in cases if args.stage == 'singletons' or endpoint(c)]
    session = None
    if not simulate:
        session = requests.Session()
        tags = session.get(url + '/api/tags', timeout=30); tags.raise_for_status()
        base.check(any(m.get('name') == base.MODEL and m.get('digest') == base.DIGEST for m in tags.json()['models']), 'Local model digest differs')
    fresh = 0
    for i, c in enumerate(selected, 1):
        key = c['case_id']; status = 'cached'
        if key not in existing:
            if simulate:
                raw, seconds = {'message': {'content': 'Mock response'}, 'done_reason': 'stop', 'prompt_eval_count': 100, 'eval_count': 4}, 0.0
            else:
                raw, seconds = base.call(session, url, c)
            try:
                answer = base.validate_response(raw)
            except ValueError:
                base.save(failed / (key + '_' + str(time.time_ns()) + '.json'), raw)
                raise
            r = dict(meta=joint.meta(c), answer=answer, seconds=seconds, raw_response=raw)
            base.save(cache / (key + '.json'), r); existing[key] = r; fresh += 1; status = 'new'
        print(f'{i}/{len(selected)} {c["query_id"]} {c["allocation"]} {status}', flush=True)
    stage = args.output / args.stage; stage.mkdir(exist_ok=True)
    review = []; pred = []
    for c in selected:
        r = existing[c['case_id']]
        review.append(dict(review_id=c['case_id'], episode_id=c['episode_id'], query_id=c['query_id'], point=c['point'], question=c['question'], reference_answer=c['reference_answer'], history_full=c['history_full'], candidate_answer=r['answer'], score='', notes=''))
        pred.append({**r['meta'], 'image_hashes': json.dumps(r['meta']['image_hashes']), 'answer': r['answer'], 'seconds': r['seconds'], 'prompt_tokens': r['raw_response']['prompt_eval_count'], 'generated_tokens': r['raw_response']['eval_count']})
    random.Random(2611).shuffle(review)
    base.csv_file(stage / 'review_blind.csv', review, preserve=True)
    base.csv_file(stage / 'predictions.csv', pred)
    base.save(stage / 'summary.json', dict(stage=args.stage, cases=len(selected), new_calls=fresh, cached_calls=len(selected)-fresh, seconds=sum(r['seconds'] for r in pred), simulation=simulate, scoring='pending auxiliary review; no rewards assigned'))
    print(f'Completed {args.stage}: {len(selected)} cases; new={fresh}; cached={len(selected)-fresh}; saved {stage}')
    return fresh


def self_test(cases, cfg):
    assert sum(endpoint(c) for c in cases) == 120
    for c in cases:
        mask = c['allocation'].split(':')[1]
        assert len(base.payload(c)['messages'][0].get('images', [])) == mask.count('L')
        assert c['memory_bytes'] == c['user_bytes'] + c['answer_bytes'] + sum(map(len, c['images']))
        assert c['prompt'].count('\nUser: ') == c['retained_rounds']
        assert c['prompt'].count('\nAssistant: ') == c['retained_rounds']
    with tempfile.TemporaryDirectory() as d:
        a = SimpleNamespace(output=Path(d), url='http://mock', stage='endpoints')
        assert run(a, cases, cfg, True) == 120
        a.stage = 'singletons'; assert run(a, cases, cfg, True) == 252
        assert run(a, cases, cfg, True) == 0
        a.stage = 'endpoints'; assert run(a, cases, cfg, True) == 0
    print('Self-test passed: locked inputs, paired-turn isolation, exact image payloads, 120+252 mock calls, full cache reuse.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit', type=Path, default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval', type=Path, default=Path('results/memgallery/expansion_reward_design/expansion_approval.json'))
    p.add_argument('--images', type=Path, default=Path.home() / 'Downloads/bamo_memgallery_expansion_images.zip')
    p.add_argument('--output', type=Path, default=Path('results/memgallery/expansion_reward'))
    p.add_argument('--url', default='http://127.0.0.1:11434')
    p.add_argument('--stage', choices=('endpoints', 'singletons'), default='endpoints')
    p.add_argument('--plan', action='store_true'); p.add_argument('--self-test', action='store_true')
    a = p.parse_args(); cases, cfg = prepare(a)
    if a.self_test: self_test(cases, cfg); return
    if a.plan:
        print('TRAIN ONLY | five approved sessions | fixed sparse candidate pool')
        for e in sorted({c['episode_id'] for c in cases}):
            ec = [c for c in cases if c['episode_id'] == e]
            print(e, 'queries='+str(len({c['query_id'] for c in ec})), 'endpoints='+str(sum(endpoint(c) for c in ec)), 'total='+str(len(ec)))
            for alloc in sorted({c['allocation'] for c in ec if endpoint(c)}):
                c = next(c for c in ec if c['allocation'] == alloc)
                print(f'  {alloc} total_bytes={c["memory_bytes"]}')
        print('Endpoints=120; singleton expansion=252; total=372; no inference.'); return
    run(a, cases, cfg)


if __name__ == '__main__':
    main()
