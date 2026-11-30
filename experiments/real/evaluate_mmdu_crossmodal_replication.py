"""Stratified, paired MMDU endpoint replication using the concise pilot protocol."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import requests
import build_mmdu_reward_pilot_v2 as base

PROTOCOL = 'mmdu-crossmodal-endpoint-replication-v1'
CONDITIONS = ('full', 'question_only')
LEVELS = ('D', 'L', 'M')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def prepare(args, cfg):
    if cfg['protocol'] != base.PROTOCOL:
        raise ValueError('Expected concise pilot configuration')
    if cfg.get('temperature') != 0 or cfg.get('think') is not False or cfg['modes'] != base.MODES or cfg['jpeg_quality'] != 90:
        raise ValueError('Pilot encoding or decoding protocol differs')
    paths = [args.audit / f for f in ('observations.json', 'future_queries.json')]
    source = {p.name: base.sha(p.read_bytes()) for p in paths}
    if cfg['source'] != source:
        raise ValueError('Audit inputs differ from pilot')
    obs, future = map(base.load, paths)
    targets = {r['episode_id']: r['queries'] for r in future}
    if len(targets) != len(future) or len({o['episode_id'] for o in obs}) != len(obs) or set(targets) != {o['episode_id'] for o in obs}:
        raise ValueError('Invalid audit episode IDs')
    used_ids = {m['episode_id'] for m in cfg['manifest']}
    used_groups = {m['path_group'] for m in cfg['manifest']}
    used_hashes = {i['sha256'] for m in cfg['manifest'] for i in m['images']}
    index = base.index_images(args.images)
    rng = random.Random(args.selection_seed)
    manifest, blocks = [], []
    for n in args.sizes:
        candidates = sorted((o for o in obs if len(o['memories']) == n), key=lambda o: o['episode_id'])
        rng.shuffle(candidates)
        count = 0
        for o in candidates:
            eid = o['episode_id']
            if eid in used_ids or o['path_group'] in used_groups or len(targets[eid]) < args.queries:
                continue
            reps, meta = base.prepare_images(o, index)
            hashes = {m['sha256'] for m in meta}
            if len(hashes) != n or used_hashes & hashes:
                continue
            queries = sorted(targets[eid], key=lambda q: q['turn'])
            if len({q['turn'] for q in queries}) != len(queries) or any(q['turn'] <= o['cutoff_turn'] for q in queries):
                raise ValueError('Invalid future turn order')
            queries = sorted(rng.sample(queries, args.queries), key=lambda q: q['turn'])
            full_history = base.history_text(o)
            short_history = '\n\n'.join(f"Turn {r['turn']}\nUser: {r['question']}" for r in o['history'])
            manifest.append(dict(episode_id=eid, path_group=o['path_group'], cutoff_turn=o['cutoff_turn'], images=meta, query_turns=[q['turn'] for q in queries]))
            for q in queries:
                block = []
                for level in LEVELS:
                    allocation = level * n
                    p = base.prompt(o, q['question'], allocation)
                    before = f'Historical dialogue (ends at the memory decision point):\n{full_history}\n\nCurrent question:'
                    after = f'Historical dialogue (ends at the memory decision point):\n{short_history}\n\nCurrent question:'
                    if p.count(before) != 1:
                        raise ValueError('Invalid history boundary')
                    images = [rep[level] for rep in reps if level != 'D']
                    for condition in CONDITIONS:
                        prompt = p if condition == 'full' else p.replace(before, after, 1)
                        cid = base.sha(json.dumps([PROTOCOL, eid, q['turn'], allocation, condition]).encode())[:24]
                        block.append(dict(case_id=cid, episode_id=eid, turn=q['turn'], allocation=allocation, condition=condition,
                                          memory_bytes=sum(map(len, images)), prompt=prompt, prompt_sha256=base.sha(prompt.encode()),
                                          images=images, question=q['question'], reference=q['answer'], history=full_history))
                rng.shuffle(block)
                blocks.append(block)
            used_ids.add(eid); used_groups.add(o['path_group']); used_hashes.update(hashes)
            count += 1
            if count == args.per_size:
                break
        if count != args.per_size:
            raise ValueError(f'Not enough disjoint episodes at size {n}: {count}/{args.per_size}')
    rng.shuffle(blocks)
    cases = [c for block in blocks for c in block]
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case IDs')
    return cases, manifest, source


def export(output, cases, done, seed):
    review, mapping = [], []
    for c in cases:
        r = done[c['case_id']]
        rid = base.sha(f"{PROTOCOL}:review:{seed}:{c['case_id']}".encode())[:24]
        review.append(dict(review_id=rid, episode_id=c['episode_id'], turn=c['turn'], question=c['question'], history=c['history'], reference_answer=c['reference'], candidate_answer=r['answer'], score='', query_eligible='', notes=''))
        mapping.append(dict(review_id=rid, condition=c['condition'], allocation=c['allocation'], episode_id=c['episode_id'], turn=c['turn'], case_id=c['case_id'], memory_bytes=c['memory_bytes']))
    random.Random(seed+81).shuffle(review)
    path = output/'review_blind.csv'
    if path.exists():
        core = lambda rs: {r['review_id']:tuple(str(r[k]) for k in review[0] if k not in ('score','query_eligible','notes')) for r in rs}
        old = read_csv(path)
        if len(old) != len(review) or core(old) != core(review):
            raise ValueError('Existing review differs')
    else:
        base.write_csv(path, review)
    base.write_csv(output/'review_mapping.csv', mapping)
    base.write_csv(output/'predictions.csv', [dict(done[c['case_id']],condition=c['condition']) for c in cases])


def summarize(output, review_path):
    def index(rows):
        d = {r['review_id']:r for r in rows}
        if len(d)!=len(rows): raise ValueError('Duplicate review IDs')
        return d
    b,r,m = [index(read_csv(p)) for p in (output/'review_blind.csv',review_path,output/'review_mapping.csv')]
    if not set(b)==set(r)==set(m): raise ValueError('Review ID mismatch')
    groups = {}
    for rid,row in r.items():
        if any(row[k]!=b[rid][k] for k in ('episode_id','turn','question','history','reference_answer','candidate_answer')):
            raise ValueError('Review content changed')
        p=m[rid]; key=(p['episode_id'],p['turn']); flag=row['query_eligible'].strip()
        if key!=(row['episode_id'],row['turn']) or flag not in ('0','1'): raise ValueError('Invalid mapping or eligibility')
        a=p['allocation']; n=len(a); level=a[0]
        if level not in LEVELS or a!=level*n or p['condition'] not in CONDITIONS: raise ValueError('Invalid endpoint')
        g=groups.setdefault(key,dict(flag=flag,n=n,scores={}))
        k=(p['condition'],level)
        if flag!=g['flag'] or n!=g['n'] or k in g['scores']: raise ValueError('Inconsistent paired review')
        score=float(row['score']) if flag=='1' else None
        if flag=='1' and score not in (0,.5,1): raise ValueError('Invalid score')
        g['scores'][k]=score
    query_rows=[]; ep=defaultdict(list)
    for (eid,turn),g in sorted(groups.items()):
        s=g['scores']
        if set(s)!={(c,l) for c in CONDITIONS for l in LEVELS}: raise ValueError('Incomplete endpoint table')
        if g['flag']=='0': continue
        row=dict(episode_id=eid,turn=turn,n=g['n'])
        for l in LEVELS:
            f,q=s['full',l],s['question_only',l]
            row.update({f'full_{l}':f,f'question_{l}':q,f'text_gain_{l}':f-q,f'interaction_{l}':(f-s['full','D'])-(q-s['question_only','D'])})
        query_rows.append(row); ep[eid].append(row)
    if not query_rows: raise ValueError('No eligible paired queries')
    cols=[k for k in query_rows[0] if k not in ('episode_id','turn','n')]
    ep_rows=[dict(episode_id=eid,n=rs[0]['n'],queries=len(rs),**{k:mean(r[k] for r in rs) for k in cols}) for eid,rs in sorted(ep.items())]
    base.write_csv(output/'paired_query_endpoints.csv',query_rows); base.write_csv(output/'paired_episode_endpoints.csv',ep_rows)
    print(f'Eligible paired queries: {len(query_rows)}/{len(groups)}; episodes: {len(ep_rows)}/{len({e for e,t in groups})}')
    print('CROSS-MODAL ENDPOINTS (episode-weighted; descriptive)')
    for l in LEVELS:
        print(l+' '+ ' '.join(f'{k}={mean(r[k] for r in ep_rows):+.4f}' for k in (f'full_{l}',f'question_{l}',f'text_gain_{l}',f'interaction_{l}')))
    for r in ep_rows:
        print(f"episode={r['episode_id']} n={r['n']} queries={r['queries']} I_L={r['interaction_L']:+.4f} I_M={r['interaction_M']:+.4f}")
    print('Auxiliary scores; endpoints only, no high-order identification.')


def self_test():
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); audit=p/'audit'; audit.mkdir(); images=p/'images'; images.mkdir(); output=p/'output'; output.mkdir()
        obs=[]; future=[]
        for eid,n in [('pilot',3),('new3',3),('new4',4),('new5',5)]:
            memories=[]
            for j in range(n):
                name=f'{eid}_{j}.png'; Image.new('RGB',(24,24),(len(obs)*40,j*30,12)).save(images/name)
                memories.append(dict(image_id=j+1,path=name))
            obs.append(dict(episode_id=eid,path_group=eid,cutoff_turn=1,memories=memories,history=[dict(turn=1,question='Past question',answer='PAST ANSWER')]))
            future.append(dict(episode_id=eid,queries=[dict(turn=2,question='Future question',answer='SECRET TARGET')]))
        for name,data in [('observations.json',obs),('future_queries.json',future)]: base.write_json(audit/name,data)
        _,meta=base.prepare_images(obs[0],base.index_images(images))
        cfg=dict(protocol=base.PROTOCOL,temperature=0,think=False,modes=base.MODES,jpeg_quality=90,source={f:base.sha((audit/f).read_bytes()) for f in ('observations.json','future_queries.json')},manifest=[dict(episode_id='pilot',path_group='pilot',images=meta)])
        args=SimpleNamespace(audit=audit,images=images,sizes=[3,4,5],per_size=1,queries=1,selection_seed=17)
        cases,manifest,_=prepare(args,cfg)
        assert len(cases)==18 and len(manifest)==3 and all(c['episode_id']!='pilot' for c in cases)
        assert all('SECRET TARGET' not in c['prompt'] and ('PAST ANSWER' in c['prompt'])==(c['condition']=='full') for c in cases)
        for k in range(0,len(cases),6):
            block=cases[k:k+6]; assert len({(c['episode_id'],c['turn']) for c in block})==1
            for l in LEVELS:
                pair=[c for c in block if c['allocation'][0]==l]; assert pair[0]['images']==pair[1]['images']
        done={c['case_id']:dict(case_id=c['case_id'],answer='test') for c in cases}
        export(output,cases,done,17)
        rows=read_csv(output/'review_blind.csv'); mapping={r['review_id']:r for r in read_csv(output/'review_mapping.csv')}
        for r in rows:
            m=mapping[r['review_id']]; r.update(query_eligible='1',score=str(int(m['condition']=='full' or m['allocation'][0]!='D')))
        path=output/'scored.csv'; base.write_csv(path,rows); summarize(output,path)
        assert all(float(r['interaction_M'])==-1 for r in read_csv(output/'paired_episode_endpoints.csv'))
    print('Self-test passed: disjoint selection, paired images, future isolation, blinded export, endpoint contrasts.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path('data/mmdu/audit')); p.add_argument('--images',type=Path,default=Path('data/mmdu/mmdu_pics'))
    p.add_argument('--baseline',type=Path,default=Path('results/mmdu_reward/pilot_concise')); p.add_argument('--output',type=Path,default=Path('results/mmdu_reward/crossmodal_replication'))
    p.add_argument('--sizes',type=int,nargs='+',default=[3,4,5]); p.add_argument('--per-size',type=int,default=2); p.add_argument('--queries',type=int,default=2); p.add_argument('--selection-seed',type=int,default=7026)
    p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--plan',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--summarize',action='store_true'); p.add_argument('--review',type=Path)
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.summarize:
        if args.review is None: p.error('--review is required for summarization')
        summarize(args.output,args.review); return
    if min(args.per_size,args.queries,*args.sizes)<1 or len(set(args.sizes))!=len(args.sizes): p.error('Invalid counts or duplicate sizes')
    cfg=base.load(args.baseline/'config.json'); cases,manifest,source=prepare(args,cfg)
    print(f'MMDU CROSS-MODAL REPLICATION | episodes={len(manifest)} | queries={len(manifest)*args.queries} | calls={len(cases)}')
    for m in manifest: print(f"episode={m['episode_id']} n={len(m['images'])} turns={m['query_turns']}")
    if args.plan: print('Plan only: no Ollama calls or output files.'); return
    run=SimpleNamespace(url=args.url,**{k:cfg[k] for k in ('model','seed','context','max_tokens')})
    config=dict(protocol=PROTOCOL,baseline_sha256=base.sha((args.baseline/'config.json').read_bytes()),source=source,manifest=manifest,selection_seed=args.selection_seed,**{k:cfg[k] for k in ('model','model_digest','seed','context','max_tokens','temperature','think','modes','jpeg_quality')},order=[c['case_id'] for c in cases],prompt_hashes={c['case_id']:c['prompt_sha256'] for c in cases})
    with requests.Session() as session:
        if base.get_model(session,run)!=cfg['model_digest']: raise ValueError('Model digest differs from pilot')
        args.output.mkdir(parents=True,exist_ok=True); cp=args.output/'config.json'
        if cp.exists():
            if base.load(cp)!=config: raise ValueError('Config changed; use a new output directory')
        else:
            if any(args.output.iterdir()): raise ValueError('Nonempty output without config')
            base.write_json(cp,config)
        journal=args.output/'predictions.jsonl'; done=base.read_journal(journal,cases)
        print(f'Resumed={len(done)}')
        for i,c in enumerate(cases,1):
            if c['case_id'] in done: continue
            r=base.call(session,run,c)
            with journal.open('a',encoding='utf-8') as f: f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
            done[c['case_id']]=r
            print(f"{i}/{len(cases)} episode={c['episode_id']} turn={c['turn']} {c['condition']} {c['allocation']} tokens={r['generated_tokens']} seconds={r['seconds']:.2f}",flush=True)
        export(args.output,cases,done,args.selection_seed)
        print(f"Recorded answers: {len(done)}/{len(cases)} | truncated={sum(r['truncated'] for r in done.values())}")
        print(f"Blind review: {args.output/'review_blind.csv'}")


if __name__=='__main__': main()
