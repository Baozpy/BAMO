"""Stage a disjoint, prospective MMDU development reward bank.

Training uses eight binary joint states per episode. Validation and test
use complete three-image cubes. Split assignment and state selection do
not use future questions' content or rewards. No model call is made by
--plan or --self-test.
"""
import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import requests
import build_mmdu_reward_pilot_v2 as base
import evaluate_mmdu_crossmodal_replication as rep

PROTOCOL = 'mmdu-contextual-bank-v1'
KEYS = ('model', 'model_digest', 'seed', 'context', 'max_tokens', 'temperature', 'think', 'modes', 'jpeg_quality')
SPLITS = ('train', 'validation', 'test')
BATCH_SIZE = {'train': 3, 'validation': 1, 'test': 1}


def stable_rng(seed, *parts):
    return random.Random(int(base.sha(json.dumps([seed, *parts]).encode())[:16], 16))


def states(n, split, seed, eid):
    visuals = [''.join(a) for a in itertools.product('DL', repeat=n)]
    if split == 'train':
        # Two paired, complementary interior masks, selected without labels.
        a = stable_rng(seed, 'masks', eid).choice(visuals[1:-1])
        b = ''.join('D' if x == 'L' else 'L' for x in a)
        visuals = sorted({visuals[0], visuals[-1], a, b})
    return [[condition, a] for a in visuals for condition in ('question_only', 'full')]


def make_plan(args):
    pilot_path = args.baseline / 'config.json'
    replication_path = args.replication / 'config.json'
    pilot, replication = map(base.load, (pilot_path, replication_path))
    if pilot['protocol'] != base.PROTOCOL or replication['protocol'] != rep.PROTOCOL:
        raise ValueError('Unexpected prior protocol')
    if replication['baseline_sha256'] != base.sha(pilot_path.read_bytes()):
        raise ValueError('Prior baseline provenance mismatch')
    if any(pilot[k] != replication[k] for k in KEYS):
        raise ValueError('Prior decoding configurations differ')
    if pilot['modes'] != base.MODES or pilot['jpeg_quality'] != 90 or pilot['temperature'] != 0 or pilot['think'] is not False:
        raise ValueError('Unsupported prior generation settings')
    files = [args.audit / name for name in ('observations.json', 'future_queries.json')]
    source = {p.name: base.sha(p.read_bytes()) for p in files}
    if source != pilot['source'] or source != replication['source']:
        raise ValueError('Audit source has changed')
    obs, future = map(base.load, files)
    by_id = {o['episode_id']: o for o in obs}
    targets = {f['episode_id']: f['queries'] for f in future}
    if len(by_id) != len(obs) or len(targets) != len(future) or set(by_id) != set(targets):
        raise ValueError('Invalid audit episode IDs')
    old = pilot['manifest'] + replication['manifest']
    ids = {m['episode_id'] for m in old}
    groups = {m['path_group'] for m in old}
    hashes = {i['sha256'] for m in old for i in m['images']}
    excluded = sorted(ids)
    index = base.index_images(args.images)
    manifest = {s: [] for s in SPLITS}
    available = Counter()
    candidates = {}
    # Check raw hashes before allocating the fixed quotas. Reserve test and
    # validation first, then fill training strata in round-robin order.
    for n in (3, 4, 5):
        pool = []
        for o in sorted(obs, key=lambda o: o['episode_id']):
            eid = o['episode_id']
            if len(o['memories']) != n or eid in ids or o['path_group'] in groups:
                continue
            qs = targets[eid]
            if len(qs) < 2:
                continue
            if len({q['turn'] for q in qs}) != len(qs) or any(q['turn'] <= o['cutoff_turn'] for q in qs):
                raise ValueError(f'Invalid target turns: {eid}')
            _, meta = base.prepare_images(o, index)
            hh = {m['sha256'] for m in meta}
            if len(hh) != n or hh & hashes:
                continue
            pool.append((o, meta, hh))
        stable_rng(args.seed, 'split', n).shuffle(pool)
        available[n] = len(pool)
        candidates[n] = pool

    def take(split, n):
        for o, meta, hh in candidates[n]:
            eid = o['episode_id']
            if eid in ids or o['path_group'] in groups or hashes & hh:
                continue
            qs = sorted(targets[eid], key=lambda q: q['turn'])
            turns = sorted(q['turn'] for q in stable_rng(args.seed, 'turns', eid).sample(qs, 2))
            full = base.history_text(o)
            short = question_history(o)
            manifest[split].append(dict(episode_id=eid, path_group=o['path_group'], cutoff_turn=o['cutoff_turn'],
                n=n, images=meta, query_turns=turns, states=states(n, split, args.seed, eid),
                text_increment_bytes=len(full.encode('utf-8'))-len(short.encode('utf-8')),
                question_only_bytes=len(short.encode('utf-8')), low_bytes=[m['representations']['L']['bytes'] for m in meta]))
            ids.add(eid); groups.add(o['path_group']); hashes.update(hh)
            return
        raise ValueError(f'Insufficient disjoint n={n} candidates for {split}; initial eligible counts={dict(available)}')

    for _ in range(4): take('test', 3)
    for _ in range(2): take('validation', 3)
    for _ in range(4):
        for n in (3, 4, 5): take('train', n)
    return dict(protocol=PROTOCOL, source=source, selection_seed=args.seed, excluded_development_ids=excluded,
        baseline_sha256=base.sha(pilot_path.read_bytes()), replication_sha256=base.sha(replication_path.read_bytes()),
        manifest=manifest, **{k:pilot[k] for k in KEYS})


def question_history(o):
    return '\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}" for r in o['history'])


def show_plan(plan):
    print('MMDU CONTEXTUAL BANK | development split; not an independent benchmark')
    print('Excluded prior development episodes:', ', '.join(plan['excluded_development_ids']))
    total = 0
    for split, entries in plan['manifest'].items():
        calls = sum(len(m['query_turns'])*len(m['states']) for m in entries)
        total += calls
        print(f'{split}: episodes={len(entries)} calls={calls} sizes={dict(Counter(m["n"] for m in entries))}')
        for i, m in enumerate(entries):
            print(f"  batch={i//BATCH_SIZE[split]:02d} episode={m['episode_id']} n={m['n']} turns={m['query_turns']} states={len(m['states'])} text_bytes={m['text_increment_bytes']}")
    print(f'Total planned calls={total}')


def build_batch(args, plan, split, batch):
    entries = plan['manifest'][split]
    start = batch*BATCH_SIZE[split]
    chosen = entries[start:start+BATCH_SIZE[split]]
    if batch < 0 or not chosen:
        raise ValueError('Invalid batch index')
    obs = {o['episode_id']:o for o in base.load(args.audit/'observations.json')}
    targets = {f['episode_id']:{q['turn']:q for q in f['queries']} for f in base.load(args.audit/'future_queries.json')}
    index = base.index_images(args.images)
    blocks = []
    for m in chosen:
        eid = m['episode_id']; o = obs[eid]
        reps, meta = base.prepare_images(o, index)
        if meta != m['images']:
            raise ValueError(f'Image representation changed: {eid}')
        full, short = base.history_text(o), question_history(o)
        before = f'Historical dialogue (ends at the memory decision point):\n{full}\n\nCurrent question:'
        after = f'Historical dialogue (ends at the memory decision point):\n{short}\n\nCurrent question:'
        for turn in m['query_turns']:
            q = targets[eid][turn]; block = []
            for condition, a in m['states']:
                prompt = base.prompt(o, q['question'], a)
                if prompt.count(before) != 1:
                    raise ValueError('History boundary is not unique')
                if condition == 'question_only':
                    prompt = prompt.replace(before, after, 1)
                images = [r[x] for r, x in zip(reps, a) if x != 'D']
                cid = base.sha(json.dumps([PROTOCOL, eid, turn, condition, a]).encode())[:24]
                block.append(dict(case_id=cid, episode_id=eid, turn=turn, condition=condition, allocation=a,
                    memory_bytes=sum(map(len, images)), prompt=prompt, prompt_sha256=base.sha(prompt.encode('utf-8')),
                    images=images, question=q['question'], reference=q['answer'], history=full))
            stable_rng(plan['selection_seed'], 'condition_order', eid, turn).shuffle(block)
            blocks.append(block)
    stable_rng(plan['selection_seed'], 'query_order', split, batch).shuffle(blocks)
    cases = [c for block in blocks for c in block]
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case IDs')
    return chosen, cases


def export(output, cases, done, seed):
    review, mapping = [], []
    for c in cases:
        rid = base.sha(f"{PROTOCOL}:review:{seed}:{c['case_id']}".encode())[:24]
        review.append(dict(review_id=rid, episode_id=c['episode_id'], turn=c['turn'], question=c['question'],
            history=c['history'], reference_answer=c['reference'], candidate_answer=done[c['case_id']]['answer'],
            score='', query_eligible='', notes=''))
        mapping.append(dict(review_id=rid, **{k:c[k] for k in ('case_id','episode_id','turn','condition','allocation','memory_bytes')}))
    stable_rng(seed, 'review').shuffle(review)
    path = output/'review_blind.csv'
    if path.exists():
        fields = [k for k in review[0] if k not in ('score','query_eligible','notes')]
        core = lambda rows: {r['review_id']:tuple(str(r[k]) for k in fields) for r in rows}
        old = rep.read_csv(path)
        if len(old) != len(review) or core(old) != core(review):
            raise ValueError('Existing review has changed')
    else:
        base.write_csv(path, review)
    base.write_csv(output/'review_mapping.csv', mapping)
    base.write_csv(output/'predictions.csv', [dict(done[c['case_id']], condition=c['condition']) for c in cases])


def ensure_config(path, cfg):
    if path.exists():
        if base.load(path) != cfg:
            raise ValueError(f'Immutable configuration mismatch: {path}')
    else:
        base.write_json(path, cfg)


def run_batch(args, plan):
    chosen, cases = build_batch(args, plan, args.split, args.batch)
    run = SimpleNamespace(url=args.url, **{k:plan[k] for k in ('model','seed','context','max_tokens')})
    with requests.Session() as session:
        if base.get_model(session, run) != plan['model_digest']:
            raise ValueError('Model digest changed')
        args.output.mkdir(parents=True, exist_ok=True)
        pp = args.output/'split_plan.json'
        if not pp.exists() and any(args.output.iterdir()):
            raise ValueError('Nonempty output without split plan')
        ensure_config(pp, plan)
        output = args.output/args.split/f'batch_{args.batch:02d}'
        output.mkdir(parents=True, exist_ok=True)
        cp = output/'config.json'
        if not cp.exists() and any(output.iterdir()):
            raise ValueError('Nonempty batch without config')
        cfg = dict(protocol=PROTOCOL, split=args.split, batch=args.batch, plan_sha256=base.sha(pp.read_bytes()),
            manifest=chosen, order=[c['case_id'] for c in cases], prompt_hashes={c['case_id']:c['prompt_sha256'] for c in cases})
        ensure_config(cp, cfg)
        journal = output/'predictions.jsonl'
        done = base.read_journal(journal, cases)
        print(f'BATCH {args.split}/{args.batch:02d} | calls={len(cases)} resumed={len(done)}', flush=True)
        for i, c in enumerate(cases, 1):
            if c['case_id'] in done: continue
            row = base.call(session, run, c)
            with journal.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
            done[c['case_id']] = row
            print(f"{i}/{len(cases)} episode={c['episode_id']} turn={c['turn']} {c['condition']} {c['allocation']} input={row['prompt_tokens']} output={row['generated_tokens']} stop={row['done_reason']} seconds={row['seconds']:.2f}", flush=True)
        export(output, cases, done, plan['selection_seed'])
        near = sum((r.get('prompt_tokens') or 0)+(r.get('generated_tokens') or 0)>=.9*plan['context'] for r in done.values())
        missing = sum(r.get('prompt_tokens') is None for r in done.values())
        print(f"Completed={len(done)}/{len(cases)} truncated={sum(r['truncated'] for r in done.values())} near_context={near} missing_prompt_tokens={missing}")
        print('Context flag is diagnostic only; it cannot rule out input truncation.')
        print(f'Blind review: {output}/review_blind.csv')


def self_test():
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        p = Path(d); audit=p/'audit'; images=p/'images'; pilot=p/'pilot'; replication=p/'rep'
        for folder in (audit,images,pilot,replication): folder.mkdir()
        obs=[]; future=[]
        sizes=[3]*14+[4]*6+[5]*6
        for j,n in enumerate(sizes):
            eid=f'e{j:02d}'; memories=[]
            for i in range(n):
                name=f'{eid}_{i}.png'
                Image.new('RGB',(20+i,20),(j*8,i*40,30)).save(images/name)
                memories.append(dict(image_id=i+1,path=name))
            obs.append(dict(episode_id=eid,path_group=eid,cutoff_turn=1,memories=memories,
                history=[dict(turn=1,question='Past question',answer='PAST ANSWER')]))
            future.append(dict(episode_id=eid,queries=[dict(turn=k,question=f'Future {k}',answer=f'SECRET TARGET {k}') for k in (2,3,4)]))
        for name, data in [('observations.json',obs),('future_queries.json',future)]: base.write_json(audit/name,data)
        source={name:base.sha((audit/name).read_bytes()) for name in ('observations.json','future_queries.json')}
        index=base.index_images(images)
        def old(j):
            o=obs[j]; _,meta=base.prepare_images(o,index)
            return dict(episode_id=o['episode_id'],path_group=o['path_group'],images=meta)
        cfg=dict(protocol=base.PROTOCOL, source=source, manifest=[old(0),old(1)], model='test',model_digest='digest',seed=2026,
            context=8192,max_tokens=512,temperature=0,think=False,modes=base.MODES,jpeg_quality=90)
        base.write_json(pilot/'config.json',cfg)
        rcfg=dict(cfg,protocol=rep.PROTOCOL,manifest=[old(j) for j in (2,3,14,15,20,21)],baseline_sha256=base.sha((pilot/'config.json').read_bytes()))
        base.write_json(replication/'config.json',rcfg)
        args=SimpleNamespace(audit=audit,images=images,baseline=pilot,replication=replication,seed=9026)
        plan=make_plan(args)
        assert plan==make_plan(args)
        mm=plan['manifest']; assert list(map(len,(mm[s] for s in SPLITS)))==[12,2,4]
        allm=[m for s in SPLITS for m in mm[s]]
        assert len({m['episode_id'] for m in allm})==18 and not set(plan['excluded_development_ids']) & {m['episode_id'] for m in allm}
        assert len({m['path_group'] for m in allm})==18
        hh=[i['sha256'] for m in allm for i in m['images']]; assert len(hh)==len(set(hh))
        assert sum(len(m['states'])*len(m['query_turns']) for m in allm)==384
        for split in SPLITS:
            chosen,cases=build_batch(args,plan,split,0)
            assert len(cases)==(48 if split=='train' else 32)
            for c in cases:
                assert 'SECRET TARGET' not in c['prompt']
                assert ('PAST ANSWER' in c['prompt'])==(c['condition']=='full')
            for m in chosen:
                assert len(m['states'])==(8 if split=='train' else 16)
            output=p/split; output.mkdir()
            done={c['case_id']:dict(case_id=c['case_id'],answer='Example answer') for c in cases}
            export(output,cases,done,9026); export(output,cases,done,9026)
            rows=rep.read_csv(output/'review_blind.csv')
            assert len(rows)==len(cases) and 'condition' not in rows[0] and 'allocation' not in rows[0]
        print('Self-test passed: deterministic disjoint split, 384 planned calls, matched conditions, future isolation, blind export.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path('data/mmdu/audit'))
    p.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    p.add_argument('--baseline',type=Path,default=Path('results/mmdu_reward/pilot_concise'))
    p.add_argument('--replication',type=Path,default=Path('results/mmdu_reward/crossmodal_replication'))
    p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/contextual_bank'))
    p.add_argument('--seed',type=int,default=9026)
    p.add_argument('--split',choices=SPLITS); p.add_argument('--batch',type=int,default=0)
    p.add_argument('--url',default='http://localhost:11434')
    p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return
    plan=make_plan(args); show_plan(plan)
    if args.plan:
        print('Plan only: no Ollama calls or output files.'); return
    if args.split is None: p.error('--split is required for generation')
    run_batch(args,plan)


if __name__=='__main__': main()
