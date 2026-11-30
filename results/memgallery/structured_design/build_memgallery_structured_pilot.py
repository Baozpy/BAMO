"""Train-only structured pilot. Reuse exact R/F payloads; lock decisions before calls."""
import argparse
import csv
import json
import random
import re
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
import requests
import build_memgallery_expansion_reward as expansion
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint

PROTOCOL = 'memgallery-structured-pilot-v1'
ROOT = 'results/memgallery/expansion_reward/'


def blocks(o):
    n = len(o['history']); cutoff = n // 2; mid = cutoff // 2
    return (o['history'][:mid], o['history'][mid:cutoff], o['history'][cutoff:])


def make_history(o, kept):
    ids = {r['round'] for r in kept}; lines = []
    for r in o['history']:
        line = f"Round {r['round']}"
        if r['round'] in ids: line += '\nUser: ' + r['user']
        lines.append(line)
        if r['image_ids']: lines.append('Historical image IDs: ' + ', '.join(r['image_ids']))
        if r['round'] in ids: lines.append('Assistant: ' + r['assistant'])
    return '\n\n'.join(lines)


def prepare(args):
    old, old_cfg = expansion.prepare(args)
    obs = {o['episode_id']: o for o in json.loads((args.prepared / 'observations.json').read_bytes())}
    approved = sorted({c['episode_id'] for c in old})
    def size(e): return sum(len(r['user'].encode()) + len(r['assistant'].encode()) for r in obs[e]['history'])
    selected = sorted(approved, key=lambda e: (-size(e), e))[:2]
    old_index = {(c['episode_id'], c['query_id'], c['allocation']): c for c in old}
    source = {}; reps = {}
    with zipfile.ZipFile(args.source_zip) as z:
        base.check(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), 'Bad source archive')
        cfg = json.loads(z.read(ROOT + 'config.json'))
        base.check(cfg == dict(old_cfg, simulation=False, url=cfg['url']), 'Source config changed')
        names = {p for p in z.namelist() if p.startswith(ROOT+'cache/') and p.endswith('.json')}
        base.check(names == {ROOT+'cache/'+c['case_id']+'.json' for c in old}, 'Source cache inventory differs')
        for c in old:
            r = json.loads(z.read(ROOT+'cache/'+c['case_id']+'.json'))
            base.check(r['meta'] == joint.meta(c) and r['answer'] == base.validate_response(r['raw_response']), 'Source record mismatch')
            if c['episode_id'] in selected: source[c['case_id']] = r
            if c['allocation'].startswith('F:') and c['allocation'].count('L') == 1:
                reps[(c['episode_id'], c['allocation'].split(':')[1])] = c['images']
    cases = []; reused = {}; plan = []
    for e in selected:
        o = obs[e]; bs = blocks(o); n = len(o['memories']); zero = 'D'*n
        single = ['D'*i+'L'+'D'*(n-i-1) for i in range(n)]
        old_masks = [zero, 'L'*n] + single
        # All eight text masks without images; exact old R/F controls;
        # every singleton with empty text and each older singleton block.
        allocs = {(f'{i:03b}', zero) for i in range(8)} | {(t,v) for t in ('001','111') for v in old_masks} | {(t,v) for t in ('000','100','010') for v in single}
        qs = sorted({c['query_id'] for c in old if c['episode_id'] == e})
        inventory = []
        for t,v in sorted(allocs):
            kept = [r for k,b in zip(t,bs) if k=='1' for r in b]
            text = make_history(o, kept); history = base.history(o,1)
            images = [] if v == zero else ([reps[(e,s)][0] for s in single] if v == 'L'*n else reps[(e,v)])
            u = sum(len(r['user'].encode()) for r in kept); a = sum(len(r['assistant'].encode()) for r in kept); ib = sum(map(len,images))
            phase = 'text' if v==zero or t in ('001','111') else 'joint'
            allocation = t+':'+v
            inv = dict(allocation=allocation, phase=phase, memory_bytes=u+a+ib, text_bytes=u+a, image_bytes=ib, text_mask=t, visual_mask=v, retained_rounds=len(kept), lexical_coverage=len(set(re.findall(r'\b\w+\b', ' '.join(r['user']+' '+r['assistant'] for r in kept).lower()))))
            inventory.append(inv)
            for qid in qs:
                ref = old_index[(e,qid,'F:'+zero)]
                p = base.make_prompt(o,ref['question'],'1:'+v)
                boundary = 'Historical conversation:\n'+history+'\n\nEvaluation question:'
                base.check(p.count(boundary)==1,'History boundary mismatch')
                p = p.replace(boundary,'Historical conversation:\n'+text+'\n\nEvaluation question:',1)
                c = dict(ref,case_id=base.sha(base.canonical([PROTOCOL,e,qid,allocation]))[:24],allocation=allocation,prompt=p,prompt_sha256=base.sha(p.encode()),images=images,image_hashes=[base.sha(b) for b in images],user_bytes=u,answer_bytes=a,image_bytes=ib,memory_bytes=u+a+ib,retained_rounds=len(kept),total_rounds=len(o['history']),phase=phase)
                if t in ('001','111'):
                    prior = old_index[(e,qid,('R' if t=='001' else 'F')+':'+v)]
                    base.check(base.payload(c)==base.payload(prior) and c['memory_bytes']==prior['memory_bytes'],'Cannot reuse nonidentical payload')
                    reused[c['case_id']] = prior['case_id']
                cases.append(c)
        plan.append(dict(episode_id=e,queries=qs,block_rounds=[[r['round'] for r in b] for b in bs],block_bytes=[sum(len(r['user'].encode())+len(r['assistant'].encode()) for r in b) for b in bs],allocations=inventory))
    base.check(len(cases)==500 and len(reused)==200 and sum(c['phase']=='text' for c in cases)==296,'Structured inventory differs')
    random.Random(2630).shuffle(cases)
    config = dict(protocol=PROTOCOL,split='train',model=base.MODEL,model_digest=base.DIGEST,context=8192,max_tokens=512,temperature=0,seed=2026,think=False,script_sha256=base.sha(Path(__file__).read_bytes()),source_config_sha256=base.sha(base.canonical(cfg)),source_zip_sha256=base.sha(args.source_zip.read_bytes()),case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},image_hashes={c['case_id']:c['image_hashes'] for c in cases},reused_source_ids=reused,selection='Two largest full text byte counts among five approved train episodes; no reward-based selection',cost='Retained UTF-8 content plus exact L JPEG bytes; fixed round/image IDs and prompt overhead excluded',scoring=old_cfg['scoring'],flagged_query_ids=[q for q in old_cfg['flagged_query_ids'] if any(c['query_id']==q for c in cases)],plan=plan)
    return cases,config,source


def decision_plan(config):
    out=[]
    for ep in config['plan']:
        for phase in ('text','joint'):
            rows=[r for r in ep['allocations'] if phase=='joint' or r['phase']=='text']
            for budget in sorted({r['memory_bytes'] for r in rows}):
                feasible=[r for r in rows if r['memory_bytes']<=budget]
                def visual(r): return (r['visual_mask'].count('L'),r['visual_mask'][::-1])
                def recent(r): return r['text_mask'][::-1]
                def finish(r): return (-r['memory_bytes'],r['allocation'])
                # Scores use only the history and costs; no evaluation question/reward features.
                methods={
                    'text_only_recency':max((r for r in feasible if r['image_bytes']==0),key=lambda r:(recent(r),finish(r))),
                    'text_first_recency':max(feasible,key=lambda r:(recent(r),visual(r),finish(r))),
                    'text_first_cost':max(feasible,key=lambda r:(recent(r),r['visual_mask'].count('L'),-r['image_bytes'],finish(r))),
                    'text_first_max_bytes':max(feasible,key=lambda r:(r['text_bytes'],recent(r),visual(r),finish(r))),
                    'text_first_lexical_coverage':max(feasible,key=lambda r:(r['lexical_coverage'],recent(r),visual(r),finish(r))),
                    'visual_first':max(feasible,key=lambda r:(visual(r),recent(r),finish(r))),
                }
                # Legacy R/F pool includes no-retained-content fallback for low budgets.
                legacy=[r for r in feasible if r['text_mask'] in ('001','111') or r['allocation']== '000:'+ 'D'*len(r['visual_mask'])]
                methods['legacy_text_first_recency']=max(legacy,key=lambda r:(recent(r),visual(r),finish(r)))
                out.append(dict(episode_id=ep['episode_id'],phase=phase,budget=budget,feasible=sorted(r['allocation'] for r in feasible),choices={k:r['allocation'] for k,r in methods.items()}))
    return out


def run(args,cases,cfg,source,simulate=False):
    args.output.mkdir(parents=True,exist_ok=True); url=args.url.rstrip('/')
    base.lock_file(args.output/'config.json',dict(cfg,simulation=simulate,url=url))
    base.lock_file(args.output/'decision_plan.json',decision_plan(cfg))
    cache=args.output/'cache'; cache.mkdir(exist_ok=True); failed=args.output/'failed'; failed.mkdir(exist_ok=True)
    by_id={c['case_id']:c for c in cases}; existing={}
    for f in cache.glob('*.json'):
        base.check(f.stem in by_id,'Unknown cached case'); c=by_id[f.stem]; r=json.loads(f.read_bytes())
        base.check(r['meta']==joint.meta(c) and r['answer']==base.validate_response(r['raw_response']) and r['source_case_id']==cfg['reused_source_ids'].get(f.stem),'Cache mismatch')
        if r['source_case_id']:
            prior=source[r['source_case_id']]; base.check(r['raw_response']==prior['raw_response'] and r['seconds']==prior['seconds'],'Reused record changed')
        existing[f.stem]=r
    session=None
    if not simulate:
        session=requests.Session(); tags=session.get(url+'/api/tags',timeout=30); tags.raise_for_status()
        base.check(any(m.get('name')==base.MODEL and m.get('digest')==base.DIGEST for m in tags.json()['models']),'Model digest differs')
    selected=[c for c in cases if args.stage=='joint' or c['phase']=='text']; fresh=0; imported=0
    for i,c in enumerate(selected,1):
        key=c['case_id']; source_id=cfg['reused_source_ids'].get(key); status='cached'
        if key not in existing:
            if source_id:
                prior=source[source_id]; raw,seconds=prior['raw_response'],prior['seconds']; imported+=1; status='imported'
            elif simulate:
                raw,seconds={'message':{'content':'Mock response'},'done_reason':'stop','prompt_eval_count':100,'eval_count':4},0.0; fresh+=1; status='new'
            else:
                raw,seconds=base.call(session,url,c); fresh+=1; status='new'
            try: answer=base.validate_response(raw)
            except ValueError:
                base.save(failed/(key+'_'+str(time.time_ns())+'.json'),raw); raise
            r=dict(meta=joint.meta(c),answer=answer,seconds=seconds,raw_response=raw,source_case_id=source_id)
            base.save(cache/(key+'.json'),r); existing[key]=r
        print(f'{i}/{len(selected)} {c["query_id"]} {c["allocation"]} {status}',flush=True)
    stage=args.output/args.stage;stage.mkdir(exist_ok=True); review=[]; pred=[]
    for c in selected:
        r=existing[c['case_id']]; review.append(dict(review_id=c['case_id'],episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],question=c['question'],reference_answer=c['reference_answer'],history_full=c['history_full'],candidate_answer=r['answer'],score='',notes=''))
        pred.append({**r['meta'],'image_hashes':json.dumps(r['meta']['image_hashes']),'answer':r['answer'],'source_case_id':r['source_case_id'] or '', 'seconds':r['seconds'],'prompt_tokens':r['raw_response']['prompt_eval_count'],'generated_tokens':r['raw_response']['eval_count']})
    random.Random(2631).shuffle(review);base.csv_file(stage/'review_blind.csv',review,preserve=True);base.csv_file(stage/'predictions.csv',pred)
    base.save(stage/'summary.json',dict(stage=args.stage,cases=len(selected),new_calls=fresh,imported_calls=imported,cached_calls=len(selected)-fresh-imported,simulation=simulate))
    print(f'Completed {args.stage}: {len(selected)} cases; new={fresh}; imported={imported}; cached={len(selected)-fresh-imported}')
    return fresh,imported


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/expansion_reward_design/expansion_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_expansion_images.zip')
    p.add_argument('--source-zip',type=Path,default=Path.home()/'Downloads/bamo_memgallery_expansion_singletons.zip')
    p.add_argument('--output',type=Path,default=Path('results/memgallery/structured_pilot'))
    p.add_argument('--url',default='http://127.0.0.1:11434');p.add_argument('--stage',choices=('text','joint'),default='text')
    p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();cases,cfg,source=prepare(a)
    for ep in cfg['plan']:
        print(ep['episode_id'], 'queries',len(ep['queries']),'block rounds',ep['block_rounds'],'block bytes',ep['block_bytes'],'allocations',len(ep['allocations']))
    print('Text stage: 296 cells = 200 exact imports + 96 new; joint stage: 204 additional new; total 500.')
    if a.plan:return
    if a.self_test:
        assert len({c['case_id'] for c in cases})==500
        for c in cases:
            assert c['memory_bytes']==c['user_bytes']+c['answer_bytes']+sum(map(len,c['images']))
            assert len(c['images'])==c['allocation'].count('L')
        with tempfile.TemporaryDirectory() as d:
            b=SimpleNamespace(output=Path(d),url='http://mock',stage='text')
            assert run(b,cases,cfg,source,True)==(96,200)
            assert run(b,cases,cfg,source,True)==(0,0)
            b.stage='joint';assert run(b,cases,cfg,source,True)==(204,0)
            assert run(b,cases,cfg,source,True)==(0,0)
        print('Self-test passed: 200 exact imports, 96+204 mock calls, fixed decisions, full cache reuse.');return
    run(a,cases,cfg,source)

if __name__=='__main__':main()
