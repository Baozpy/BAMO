"""Generate a small, blinded MMDU answer-quality pilot with a fixed history."""
import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import random
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

MODES = {'D': None, 'L': 128, 'M': 384}
PROTOCOL = 'mmdu-fixed-prefix-independent-query-concise-v2'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tiff', '.tif'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows to export')
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def index_images(root):
    index = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            index.setdefault(path.name, []).append(path)
    return index


def prepare_images(obs, index):
    reps, meta = [], []
    for i, m in enumerate(obs['memories'], 1):
        if m['image_id'] != i:
            raise ValueError('Nonsequential memory IDs')
        matches = index.get(Path(m['path']).name, [])
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous image: {m['path']}")
        path = matches[0]
        raw = path.read_bytes()
        candidates = {'D': None}
        with Image.open(io.BytesIO(raw)) as original:
            rgb = ImageOps.exif_transpose(original).convert('RGB')
            width, height = rgb.size
            for mode, side in MODES.items():
                if side is None:
                    continue
                image = rgb.copy()
                image.thumbnail((side, side), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=90)
                candidates[mode] = buffer.getvalue()
        reps.append(candidates)
        meta.append(dict(image_id=i, source_path=m['path'], resolved_path=str(path.resolve()),
                         sha256=sha(raw), width=width, height=height,
                         representations={k: dict(bytes=len(v or b''), sha256=sha(v or b''))
                                          for k, v in candidates.items()}))
    return reps, meta


def history_text(obs):
    return '\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}\nAssistant: {r['answer']}" for r in obs['history'])


def prompt(obs, question, allocation):
    ids = [i+1 for i, a in enumerate(allocation) if a != 'D']
    dropped = [str(i+1) for i, a in enumerate(allocation) if a == 'D']
    mapping = '; '.join(f'attachment {k} = Image{i}' for k, i in enumerate(ids, 1)) or 'none'
    return (
        'Answer the current question using the historical dialogue and available visual evidence. '
        'Original image identifiers remain fixed. Never renumber retained images. '
        'Some visual memories may be unavailable; use the history when relevant, '
        'and state when evidence is insufficient. Answer directly in at most 80 words. '
        'Include all essential requested facts; avoid introductions, repeated descriptions, '
        'speculation, and concluding summaries. Use short bullets only if helpful.\n'
        f'Available image attachments in order: {mapping}.\n'
        f"Unavailable original images: {', '.join(dropped) or 'none'}.\n\n"
        f'Historical dialogue (ends at the memory decision point):\n{history_text(obs)}\n\n'
        f'Current question: {question}\nAnswer:'
    )


def prepare(args):
    obs_file = args.audit / 'observations.json'
    future_file = args.audit / 'future_queries.json'
    observations = load(obs_file)
    targets = load(future_file)
    by_id = {r['episode_id']: r for r in targets}
    if len(by_id) != len(targets) or len({r['episode_id'] for r in observations}) != len(observations):
        raise ValueError('Duplicate episode IDs')
    if set(by_id) != {r['episode_id'] for r in observations}:
        raise ValueError('Observation and target IDs differ')
    index = index_images(args.images)
    eligible = sorted((o for o in observations if len(o['memories']) == 3), key=lambda o: o['episode_id'])
    random.Random(args.selection_seed).shuffle(eligible)
    selected, groups, hashes = [], set(), set()
    for o in eligible:
        if o['path_group'] in groups:
            continue
        reps, meta = prepare_images(o, index)
        these_hashes = {m['sha256'] for m in meta}
        if len(these_hashes) != 3 or hashes & these_hashes:
            continue
        queries = by_id[o['episode_id']]['queries']
        if len(queries) < args.queries:
            continue
        queries = sorted(queries, key=lambda q: q['turn'])[:args.queries]
        if len({q['turn'] for q in queries}) != len(queries) or any(q['turn'] <= o['cutoff_turn'] for q in queries):
            raise ValueError('Invalid future turn order')
        selected.append((o, queries, reps, meta))
        groups.add(o['path_group'])
        hashes.update(these_hashes)
        if len(selected) == args.episodes:
            break
    if len(selected) != args.episodes:
        raise ValueError('Not enough disjoint three-image episodes')
    cases, manifest = [], []
    allocations = list(itertools.product('DL', repeat=3)) + [('M',)*3]
    for o, queries, reps, meta in selected:
        manifest.append(dict(episode_id=o['episode_id'], path_group=o['path_group'],
                             cutoff_turn=o['cutoff_turn'], images=meta,
                             query_turns=[q['turn'] for q in queries]))
        for q in queries:
            for a in allocations:
                p = prompt(o, q['question'], a)
                identity = json.dumps([o['episode_id'], q['turn'], a], ensure_ascii=False)
                case_id = sha(identity.encode())[:24]
                images = [reps[i][k] for i, k in enumerate(a) if k != 'D']
                cases.append(dict(case_id=case_id, episode_id=o['episode_id'], turn=q['turn'],
                                  allocation=''.join(a), memory_bytes=sum(map(len, images)),
                                  prompt=p, prompt_sha256=sha(p.encode()), images=images,
                                  question=q['question'], reference=q['answer'], history=history_text(o)))
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Case ID collision')
    random.Random(args.selection_seed+1).shuffle(cases)
    return cases, manifest, {p.name: sha(p.read_bytes()) for p in (obs_file, future_file)}


def get_model(session, args):
    response = session.get(args.url.rstrip('/') + '/api/tags', timeout=30)
    response.raise_for_status()
    matches = [m for m in response.json()['models'] if m['name'] == args.model]
    if len(matches) != 1 or not matches[0].get('digest'):
        raise ValueError(f'Model not found locally: {args.model}')
    return matches[0]['digest']


def request_payload(case, args):
    message = dict(role='user', content=case['prompt'])
    if case['images']:
        message['images'] = [base64.b64encode(x).decode('ascii') for x in case['images']]
    return dict(model=args.model, messages=[message], stream=False, think=False,
                keep_alive='10m', options=dict(temperature=0, seed=args.seed,
                num_ctx=args.context, num_predict=args.max_tokens))


def usable_answer(answer, reason):
    return bool(answer.strip()) and reason in ('stop', 'length')


def call(session, args, case):
    start = time.perf_counter()
    response = session.post(args.url.rstrip('/') + '/api/chat',
                            json=request_payload(case, args), timeout=(10, 600))
    response.raise_for_status()
    result = response.json()
    answer = result['message']['content'].strip()
    row = dict(case_id=case['case_id'], episode_id=case['episode_id'], turn=case['turn'],
               allocation=case['allocation'], memory_bytes=case['memory_bytes'],
               prompt_sha256=case['prompt_sha256'], answer=answer,
               done_reason=result.get('done_reason'), prompt_tokens=result.get('prompt_eval_count'),
               generated_tokens=result.get('eval_count'), truncated=result.get('done_reason') == 'length',
               load_seconds=(result.get('load_duration') or 0)/1e9,
               prefill_seconds=(result.get('prompt_eval_duration') or 0)/1e9,
               decode_seconds=(result.get('eval_duration') or 0)/1e9,
               seconds=time.perf_counter()-start)
    if not usable_answer(answer, row['done_reason']):
        raise ValueError(f'Empty answer or unexpected stop reason: {row}')
    return row


def read_journal(path, cases):
    by_id = {c['case_id']: c for c in cases}
    completed = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            key = r['case_id']
            if key in completed or key not in by_id or not usable_answer(r['answer'], r['done_reason']):
                raise ValueError('Invalid prediction journal')
            if r.get('truncated') != (r['done_reason'] == 'length'):
                raise ValueError('Invalid truncation flag')
            for field in ('episode_id', 'turn', 'allocation', 'memory_bytes', 'prompt_sha256'):
                if r[field] != by_id[key][field]:
                    raise ValueError(f'Journal mismatch: {field}')
            completed[key] = r
    return completed


def export_review(output, cases, completed, seed):
    review = []
    for c in cases:
        r = completed[c['case_id']]
        review.append(dict(review_id=c['case_id'], episode_id=c['episode_id'], turn=c['turn'],
                           question=c['question'], history=c['history'], reference_answer=c['reference'],
                           candidate_answer=r['answer'], score='', query_eligible='', notes=''))
    random.Random(seed+2).shuffle(review)
    path = output / 'review_blind.csv'
    if not path.exists():
        write_csv(path, review)
    # Existing manual review must never be overwritten on resume.
    write_csv(output / 'predictions.csv', [completed[c['case_id']] for c in cases])


def summarize(args):
    config = load(args.output / 'config.json')
    rows = list(csv.DictReader((args.output / 'predictions.csv').open(encoding='utf-8')))
    by_id = {r['case_id']: r for r in rows}
    review = list(csv.DictReader((args.review or args.output / 'review_blind.csv').open(encoding='utf-8')))
    if len(by_id) != len(rows) or len(review) != len(by_id) or {r['review_id'] for r in review} != set(by_id):
        raise ValueError('Review IDs must match all predictions exactly once')
    groups = {}
    for r in review:
        p = by_id[r['review_id']]
        if r['candidate_answer'] != p['answer'] or r['episode_id'] != p['episode_id'] or r['turn'] != p['turn']:
            raise ValueError('Review content mismatch')
        flag = r['query_eligible'].strip()
        if flag not in ('0','1'):
            raise ValueError('Set query_eligible to 0 or 1 for every row')
        key = (p['episode_id'], p['turn'])
        group = groups.setdefault(key, dict(eligible=flag, scores={}))
        if group['eligible'] != flag:
            raise ValueError('Eligibility must be identical for all allocations of a query')
        if flag == '1':
            score = float(r['score'])
            if score not in (0., .5, 1.):
                raise ValueError('Scores must be 0, 0.5 or 1')
            group['scores'][p['allocation']] = score
    output = []
    for (eid, turn), g in sorted(groups.items()):
        if g['eligible'] == '0':
            continue
        s = g['scores']
        required = {''.join(a) for a in itertools.product('DL', repeat=3)} | {'MMM'}
        if set(s) != required:
            raise ValueError('Incomplete factorial table')
        third = sum((-1)**(3-a.count('L'))*s[a] for a in required if a != 'MMM')
        output.append(dict(episode_id=eid, turn=turn, DDD=s['DDD'], LLL=s['LLL'], MMM=s['MMM'],
                           interaction_12=s['LLD']-s['LDD']-s['DLD']+s['DDD'],
                           interaction_13=s['LDL']-s['LDD']-s['DDL']+s['DDD'],
                           interaction_23=s['DLL']-s['DLD']-s['DDL']+s['DDD'],
                           interaction_123=third))
    if not output:
        raise ValueError('No eligible reviewed queries')
    write_csv(args.output / 'review_summary.csv', output)
    print(f"Reviewed eligible queries: {len(output)}/{len(groups)}")
    for name in ('DDD','LLL','MMM','interaction_12','interaction_13','interaction_23','interaction_123'):
        print(f'{name}: mean={sum(r[name] for r in output)/len(output):.4f} nonzero={sum(r[name]!=0 for r in output)}/{len(output)}')
    print('Descriptive manual scores; not a validated automatic reward.')


def self_test():
    import tempfile
    from types import SimpleNamespace
    assert usable_answer('short answer', 'stop')
    assert usable_answer('partial answer', 'length')
    assert not usable_answer('', 'length')
    assert not usable_answer('answer', None)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); audit = root/'audit'; audit.mkdir(); imgs = root/'images'; imgs.mkdir()
        for i in range(3):
            Image.new('RGB', (400, 300), (20*i, 100, 40)).save(imgs/f'{i}.png')
        o = dict(episode_id='e', path_group='e', cutoff_turn=2,
                 memories=[dict(image_id=i+1,path=f'dir/{i}.png') for i in range(3)],
                 history=[dict(turn=1,question='Old question',answer='Old answer')])
        q = dict(episode_id='e',queries=[dict(turn=i+3,question=f'Future question {i}',answer=f'SECRET_REFERENCE_{i}') for i in range(3)])
        write_json(audit/'observations.json',[o]); write_json(audit/'future_queries.json',[q])
        args = SimpleNamespace(audit=audit,images=imgs,episodes=1,queries=3,selection_seed=2026,
                               model='test',seed=2026,context=8192,max_tokens=512)
        cases, manifest, _ = prepare(args)
        assert len(cases)==27 and len(manifest)==1
        for c in cases:
            payload=request_payload(c,args)
            assert 'SECRET_REFERENCE' not in json.dumps(payload)
            assert len(c['images'])==3-c['allocation'].count('D')
            assert c['memory_bytes']==sum(map(len,c['images']))
            assert 'Old answer' in c['prompt']
        c=next(c for c in cases if c['allocation']=='DLD')
        assert 'attachment 1 = Image2' in c['prompt']
        completed={c['case_id']:dict(case_id=c['case_id'],episode_id=c['episode_id'],turn=c['turn'],allocation=c['allocation'],memory_bytes=c['memory_bytes'],prompt_sha256=c['prompt_sha256'],answer='candidate',done_reason='stop',truncated=False) for c in cases}
        first = cases[0]['case_id']
        completed[first].update(done_reason='length', truncated=True)
        journal = root/'predictions.jsonl'
        journal.write_text(''.join(json.dumps(r)+'\n' for r in completed.values()), encoding='utf-8')
        assert read_journal(journal,cases) == completed
        export_review(root,cases,completed,2026)
        assert 'allocation' not in next(csv.DictReader((root/'review_blind.csv').open()))
        write_json(root/'config.json',{})
        review=list(csv.DictReader((root/'review_blind.csv').open()))
        for r in review:
            r['query_eligible']='1'; r['score']=str(int(completed[r['review_id']]['allocation']=='LLL'))
        write_csv(root/'review_blind.csv',review)
        summarize(SimpleNamespace(output=root,review=None))
        assert all(float(r['interaction_123'])==1 for r in csv.DictReader((root/'review_summary.csv').open()))
    print('Self-test passed: image mapping, future-reference isolation, blinded export, factorial contrasts, truncation-aware resume.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=Path('data/mmdu/audit'))
    parser.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    parser.add_argument('--output',type=Path,default=Path('results/mmdu_reward/pilot_concise'))
    parser.add_argument('--episodes',type=int,default=2)
    parser.add_argument('--queries',type=int,default=3)
    parser.add_argument('--selection-seed',type=int,default=2026)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--model',default='qwen3.5:27b')
    parser.add_argument('--url',default='http://localhost:11434')
    parser.add_argument('--context',type=int,default=8192)
    parser.add_argument('--max-tokens',type=int,default=512)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--review',type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.summarize:
        summarize(args); return
    if min(args.episodes,args.queries,args.context,args.max_tokens)<1:
        parser.error('Positive counts required')
    cases, manifest, source=prepare(args)
    print(f'MMDU REWARD PILOT | episodes={len(manifest)} queries={args.queries*len(manifest)} allocations=9 calls={len(cases)}')
    for m in manifest:
        print(f"Episode {m['episode_id']} | cutoff={m['cutoff_turn']} | future turns={m['query_turns']} | images={[x['source_path'] for x in m['images']]}")
    if args.plan:
        print('Plan only: no Ollama calls and no output directory created.'); return
    with requests.Session() as session:
        model_digest=get_model(session,args)
        config=dict(protocol=PROTOCOL,source=source,manifest=manifest,model=args.model,model_digest=model_digest,
                    seed=args.seed,selection_seed=args.selection_seed,context=args.context,max_tokens=args.max_tokens,
                    temperature=0,think=False,modes=MODES,jpeg_quality=90,prompt_hashes={c['case_id']:c['prompt_sha256'] for c in cases})
        args.output.mkdir(parents=True,exist_ok=True)
        config_path=args.output/'config.json'
        if config_path.exists():
            if load(config_path)!=config:
                raise ValueError('Config changed; use a new output directory')
        else:
            if any(args.output.iterdir()):
                raise ValueError('Nonempty output directory without config')
            write_json(config_path,config)
        journal=args.output/'predictions.jsonl'
        completed=read_journal(journal,cases)
        print(f'Model digest: {model_digest} | resumed={len(completed)}')
        for i,c in enumerate(cases,1):
            if c['case_id'] in completed:
                continue
            try:
                r=call(session,args,c)
            except Exception as exc:
                raise RuntimeError(f"Case {c['case_id']} failed; completed answers preserved: {exc}") from exc
            with journal.open('a',encoding='utf-8') as f:
                f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
            completed[c['case_id']]=r
            print(f"{i}/{len(cases)} episode={r['episode_id']} turn={r['turn']} allocation={r['allocation']} bytes={r['memory_bytes']} tokens={r['generated_tokens']} stop={r['done_reason']} seconds={r['seconds']:.2f}",flush=True)
        export_review(args.output,cases,completed,args.selection_seed)
        print(f"Recorded answers: {len(completed)}/{len(cases)} | truncated: {sum(r['truncated'] for r in completed.values())}")
        print(f"Blinded manual review: {args.output/'review_blind.csv'}")


if __name__=='__main__':
    main()
