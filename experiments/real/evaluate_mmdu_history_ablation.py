"""Paired MMDU history ablation with a shared blinded answer-quality review."""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import requests
import build_mmdu_reward_pilot_v2 as base

PROTOCOL = 'mmdu-history-answer-ablation-v1'
ALLOCATIONS = [''.join(a) for a in itertools.product('DL', repeat=3)] + ['MMM']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def baseline_config(args, cases, manifest, source, digest):
    return dict(protocol=base.PROTOCOL, source=source, manifest=manifest,
                model=args.model, model_digest=digest, seed=args.seed,
                selection_seed=args.selection_seed, context=args.context,
                max_tokens=args.max_tokens, temperature=0, think=False,
                modes=base.MODES, jpeg_quality=90,
                prompt_hashes={c['case_id']: c['prompt_sha256'] for c in cases})


def prepare(args):
    cfg = base.load(args.baseline / 'config.json')
    if cfg['protocol'] != base.PROTOCOL:
        raise ValueError('Expected the completed concise-v2 baseline')
    run = SimpleNamespace(audit=args.audit, images=args.images, url=args.url,
                          episodes=len(cfg['manifest']),
                          queries=len(cfg['manifest'][0]['query_turns']),
                          **{k: cfg[k] for k in ('model', 'seed', 'selection_seed', 'context', 'max_tokens')})
    full, manifest, source = base.prepare(run)
    if baseline_config(run, full, manifest, source, cfg['model_digest']) != cfg:
        raise ValueError('Baseline reconstruction differs: check source, images and v2 script')
    journal = args.baseline / 'predictions.jsonl'
    completed = base.read_journal(journal, full)
    if len(completed) != len(full):
        raise ValueError('Baseline must be complete')
    obs = {o['episode_id']: o for o in base.load(args.audit / 'observations.json')}
    reduced = []
    for c in full:
        o = obs[c['episode_id']]
        history = '\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}" for r in o['history'])
        before = f"Historical dialogue (ends at the memory decision point):\n{c['history']}\n\nCurrent question:"
        after = f"Historical dialogue (ends at the memory decision point):\n{history}\n\nCurrent question:"
        if c['prompt'].count(before) != 1:
            raise ValueError('Cannot identify exact history boundary')
        p = c['prompt'].replace(before, after, 1)
        reduced.append(dict(c, case_id=base.sha(('question_only:'+c['case_id']).encode())[:24],
                            prompt=p, prompt_sha256=base.sha(p.encode()), history=history,
                            full_case_id=c['case_id']))
    config = dict(protocol=PROTOCOL, baseline_config_sha256=base.sha((args.baseline/'config.json').read_bytes()),
                  baseline_journal_sha256=base.sha(journal.read_bytes()), source=source, manifest=manifest,
                  model=run.model, model_digest=cfg['model_digest'], seed=run.seed,
                  selection_seed=run.selection_seed, context=run.context, max_tokens=run.max_tokens,
                  prompt_hashes={c['case_id']:c['prompt_sha256'] for c in reduced})
    return run, full, reduced, completed, config


def combined_rows(full, reduced, full_done, reduced_done, seed):
    rows, mapping = [], []
    for f, q in zip(full, reduced):
        if q['full_case_id'] != f['case_id']:
            raise ValueError('Pair mismatch')
        for condition, c, done in [('full',f,full_done), ('question_only',q,reduced_done)]:
            r = done[c['case_id']]
            rid = base.sha(f'ablation-review:{seed}:{condition}:{c["case_id"]}'.encode())[:24]
            # Identical evaluator context across treatments; not the actual generation prompt.
            rows.append(dict(review_id=rid, episode_id=f['episode_id'], turn=f['turn'],
                             question=f['question'], history=f['history'], reference_answer=f['reference'],
                             candidate_answer=r['answer'], score='', query_eligible='', notes=''))
            mapping.append(dict(review_id=rid, condition=condition, case_id=c['case_id'],
                                episode_id=c['episode_id'], turn=c['turn'], allocation=c['allocation'],
                                memory_bytes=c['memory_bytes'], prompt_tokens=r.get('prompt_tokens'),
                                generated_tokens=r.get('generated_tokens'), seconds=r.get('seconds'),
                                truncated=r['truncated']))
    if len({r['review_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate blinded IDs')
    random.Random(seed+812).shuffle(rows)
    return rows, mapping


def export(output, full, reduced, full_done, reduced_done, seed):
    rows, mapping = combined_rows(full,reduced,full_done,reduced_done,seed)
    review = output/'review_blind_combined.csv'
    if not review.exists():
        base.write_csv(review, rows)
    else:
        old = read_csv(review)
        fields = [k for k in rows[0] if k not in ('score','query_eligible','notes')]
        def core(rs):
            return {r['review_id']:tuple(str(r[k]) for k in fields) for r in rs}
        if len(old)!=len(rows) or core(old)!=core(rows):
            raise ValueError('Existing review does not match generated answers')
    base.write_csv(output/'review_mapping.csv', mapping)
    base.write_csv(output/'predictions.csv', [reduced_done[c['case_id']] for c in reduced])


def third(s):
    return sum((-1)**(3-a.count('L'))*s[a] for a in ALLOCATIONS if a!='MMM')


def summarize(output, review_path):
    blind = read_csv(output/'review_blind_combined.csv')
    review = read_csv(review_path)
    mapping = read_csv(output/'review_mapping.csv')
    def indexed(rows):
        d = {r['review_id']:r for r in rows}
        if len(d)!=len(rows):
            raise ValueError('Duplicate review IDs')
        return d
    b,r,m = map(indexed,(blind,review,mapping))
    if not set(b)==set(r)==set(m):
        raise ValueError('Review ID mismatch')
    groups = {}
    for rid, row in r.items():
        if any(row[k]!=b[rid][k] for k in ('episode_id','turn','question','history','reference_answer','candidate_answer')):
            raise ValueError('Review content changed')
        p=m[rid]; key=(p['episode_id'],p['turn'])
        if (row['episode_id'],row['turn'])!=key:
            raise ValueError('Mapping mismatch')
        flag=row['query_eligible'].strip()
        if flag not in ('0','1'):
            raise ValueError('Set query_eligible to 0 or 1 for all rows')
        g=groups.setdefault(key,dict(eligible=flag,full={},question_only={}))
        if flag!=g['eligible']:
            raise ValueError('Eligibility must be identical across both history conditions and all allocations')
        s=g[p['condition']]; a=p['allocation']
        if a in s:
            raise ValueError('Duplicate allocation')
        value=float(row['score']) if flag=='1' else None
        if flag=='1' and value not in (0.,.5,1.):
            raise ValueError('Scores must be 0, 0.5 or 1')
        s[a]=value
    results=[]; contrasts=[]
    for (eid,turn),g in sorted(groups.items()):
        f,q=g['full'],g['question_only']
        if set(f)!=set(ALLOCATIONS) or set(q)!=set(ALLOCATIONS):
            raise ValueError('Incomplete paired factorial table')
        if g['eligible']=='0':
            continue
        for a in ALLOCATIONS:
            results.append(dict(episode_id=eid,turn=turn,allocation=a,full=f[a],question_only=q[a],
                                text_gain=f[a]-q[a],visual_gain_full=f[a]-f['DDD'],
                                visual_gain_question_only=q[a]-q['DDD'],
                                cross_modal=(f[a]-f['DDD'])-(q[a]-q['DDD'])))
        contrasts.append(dict(episode_id=eid,turn=turn,third_full=third(f),third_question_only=third(q),
                              text_third_interaction=third(f)-third(q)))
    if not results:
        raise ValueError('No eligible queries')
    base.write_csv(output/'paired_utility.csv',results)
    base.write_csv(output/'paired_third_order.csv',contrasts)
    print(f'Eligible paired queries: {len(contrasts)}/{len(groups)}')
    print('CROSS-MODAL UTILITY (descriptive, query-weighted)')
    for a in ALLOCATIONS:
        rr=[r for r in results if r['allocation']==a]
        print(a+' '+ ' '.join(f'{k}={sum(r[k] for r in rr)/len(rr):+.4f}' for k in
                              ('full','question_only','text_gain','visual_gain_full','visual_gain_question_only','cross_modal')))
    print('THIRD-ORDER CONTRASTS')
    for r in contrasts:
        print(r)
    print('Auxiliary scores only; repeated queries and allocations are not independent.')


def self_test():
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); audit=root/'audit'; audit.mkdir(); imgs=root/'images'; imgs.mkdir(); baseline=root/'baseline'; baseline.mkdir()
        for i in range(3):
            Image.new('RGB',(400,300),(20*i,100,40)).save(imgs/f'{i}.png')
        o=dict(episode_id='e',path_group='e',cutoff_turn=1,memories=[dict(image_id=i+1,path=f'dir/{i}.png') for i in range(3)],history=[dict(turn=1,question='PAST_QUESTION',answer='PAST_ANSWER')])
        t=dict(episode_id='e',queries=[dict(turn=2,question='FUTURE_QUESTION',answer='SECRET_REFERENCE')])
        base.write_json(audit/'observations.json',[o]); base.write_json(audit/'future_queries.json',[t])
        args=SimpleNamespace(audit=audit,images=imgs,url='http://localhost:11434',baseline=baseline,episodes=1,queries=1,selection_seed=2026,seed=2026,model='test',context=8192,max_tokens=512)
        full,manifest,source=base.prepare(args)
        base.write_json(baseline/'config.json',baseline_config(args,full,manifest,source,'test-digest'))
        def fake(cases):
            return {c['case_id']:dict(**{k:c[k] for k in ('case_id','episode_id','turn','allocation','memory_bytes','prompt_sha256')},answer='candidate',done_reason='stop',truncated=False) for c in cases}
        (baseline/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fake(full).values()))
        run,f,q,fd,config=prepare(args)
        assert len(q)==9 and len(f)==9
        for fc,qc in zip(f,q):
            assert 'PAST_ANSWER' in fc['prompt'] and 'PAST_ANSWER' not in qc['prompt']
            assert 'PAST_QUESTION' in qc['prompt'] and 'SECRET_REFERENCE' not in qc['prompt']
            assert fc['images']==qc['images'] and fc['memory_bytes']==qc['memory_bytes']
            assert fc['case_id']!=qc['case_id']
        output=root/'out'; output.mkdir(); qd=fake(q)
        export(output,f,q,fd,qd,run.seed); export(output,f,q,fd,qd,run.seed)
        rows=read_csv(output/'review_blind_combined.csv'); mapping={r['review_id']:r for r in read_csv(output/'review_mapping.csv')}
        assert len(rows)==18 and not {'condition','allocation'} & rows[0].keys()
        for r in rows:
            p=mapping[r['review_id']]; r['query_eligible']='1'; r['score']=str(float(p['condition']=='full' or p['allocation']=='LLL'))
        scored=output/'scored.csv'; base.write_csv(scored,rows); summarize(output,scored)
        lll=next(r for r in read_csv(output/'paired_utility.csv') if r['allocation']=='LLL')
        assert float(lll['cross_modal'])==-1.
        assert float(read_csv(output/'paired_third_order.csv')[0]['text_third_interaction'])==-1.
    print('Self-test passed: baseline reconstruction, answer removal, future isolation, identical images, blinded pairing, cross-modal contrasts.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path('data/mmdu/audit'))
    p.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    p.add_argument('--baseline',type=Path,default=Path('results/mmdu_reward/pilot_concise'))
    p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/history_ablation'))
    p.add_argument('--url',default='http://localhost:11434')
    p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true')
    p.add_argument('--summarize',action='store_true'); p.add_argument('--review',type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.summarize:
        if not args.review: p.error('--summarize requires --review')
        summarize(args.output,args.review); return
    run,full,reduced,fd,config=prepare(args)
    print(f'MMDU HISTORY ABLATION | baseline={len(full)} | new calls={len(reduced)} | combined review={len(full)+len(reduced)}')
    for m in config['manifest']:
        f=next(c for c in full if c['episode_id']==m['episode_id']); q=next(c for c in reduced if c['episode_id']==m['episode_id'])
        print(f"Episode {m['episode_id']} | turns={m['query_turns']} | history chars full={len(f['history'])} question_only={len(q['history'])}")
    if args.plan:
        print('Plan only: baseline validated; no Ollama calls and no output created.'); return
    if args.output.resolve()==args.baseline.resolve():
        raise ValueError('Use a separate output directory')
    with requests.Session() as session:
        if base.get_model(session,run)!=config['model_digest']:
            raise ValueError('Model digest differs from baseline')
        args.output.mkdir(parents=True,exist_ok=True); cp=args.output/'config.json'
        if cp.exists():
            if base.load(cp)!=config: raise ValueError('Config changed; use a new output directory')
        else:
            if any(args.output.iterdir()): raise ValueError('Nonempty output without config')
            base.write_json(cp,config)
        journal=args.output/'predictions.jsonl'; done=base.read_journal(journal,reduced)
        print(f'Resumed={len(done)}')
        for i,c in enumerate(reduced,1):
            if c['case_id'] in done: continue
            r=base.call(session,run,c)
            with journal.open('a',encoding='utf-8') as file:
                file.write(json.dumps(r,ensure_ascii=False)+'\n'); file.flush()
            done[c['case_id']]=r
            print(f"{i}/{len(reduced)} episode={r['episode_id']} turn={r['turn']} allocation={r['allocation']} tokens={r['generated_tokens']} stop={r['done_reason']} seconds={r['seconds']:.2f}",flush=True)
        export(args.output,full,reduced,fd,done,run.seed)
        print(f'New answers: {len(done)}/{len(reduced)} | truncated={sum(r["truncated"] for r in done.values())}')
        print(f'Combined blind review: {args.output / "review_blind_combined.csv"}')


if __name__=='__main__':
    main()
