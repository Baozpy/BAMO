"""Locked, train-only joint text/image budget pilot with resumable inference."""
import argparse
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import requests
import build_memgallery_endpoint_pilot as base

PROTOCOL = 'memgallery-joint-text-visual-v1'
BASE_SHA = '256fde8b8495b65b54722d101832bac65f0cf0e589e00da3ecbd192a47f8a70d'
ALLOCATIONS = ('R:DDD', 'R:LLL', 'F:DDD', 'F:LLL')


def retained_history(o, mode):
    rounds = o['history']
    keep = len(rounds) if mode == 'F' else (len(rounds) + 1) // 2
    cutoff = len(rounds) - keep
    lines = []
    for i, r in enumerate(rounds):
        line = f"Round {r['round']}"
        if i >= cutoff:
            line += '\nUser: ' + r['user']
        lines.append(line)
        if r['image_ids']:
            lines.append('Historical image IDs: ' + ', '.join(r['image_ids']))
        if i >= cutoff:
            lines.append('Assistant: ' + r['assistant'])
    return '\n\n'.join(lines), rounds[cutoff:]


def prepare(args):
    base.check(base.sha(Path(base.__file__).read_bytes()) == BASE_SHA, 'Original endpoint script changed')
    original, old_config = base.prepare(args)
    obs = {r['episode_id']: r for r in json.loads((args.prepared / 'observations.json').read_bytes())}
    cases = []
    for c in original:
        old_t, image_mode = c['allocation'].split(':')
        mode = 'F' if old_t == '1' else 'R'
        o = obs[c['episode_id']]
        text, kept = retained_history(o, mode)
        original_text = base.history(o, int(old_t))
        # Replace only the historical conversation section, not the query or instructions.
        head = 'Historical conversation:\n' + original_text + '\n\nEvaluation question:'
        base.check(c['prompt'].count(head) == 1, 'Prompt history boundary mismatch')
        p = c['prompt'].replace(head, 'Historical conversation:\n' + text + '\n\nEvaluation question:', 1)
        a = mode + ':' + image_mode
        u = sum(len(r['user'].encode('utf-8')) for r in kept)
        v = sum(len(r['assistant'].encode('utf-8')) for r in kept)
        case = dict(c, case_id=base.sha(base.canonical([PROTOCOL, c['query_id'], a]))[:24], allocation=a,
                    prompt=p, prompt_sha256=base.sha(p.encode()), user_bytes=u, answer_bytes=v,
                    memory_bytes=u+v+c['image_bytes'], retained_rounds=len(kept), total_rounds=len(o['history']))
        if mode == 'F':
            base.check(p == c['prompt'], 'Full history prompt changed')
        cases.append(case)
    base.check(len(cases)==72 and len({c['case_id'] for c in cases})==72, 'Unexpected case inventory')
    random.Random(2605).shuffle(cases)
    config = dict(old_config, protocol=PROTOCOL, script_sha256=base.sha(Path(__file__).read_bytes()),
                  dependency_sha256=BASE_SHA, case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},
                  allocations=list(ALLOCATIONS), text_rule='R: retain last ceil(n/2) complete turns; F: retain all complete turns; all round and image IDs fixed',
                  cost='UTF-8 retained user and assistant content plus exact L JPEG bytes; excludes fixed round/image IDs, formatting and inference overhead')
    return cases,config


def meta(c):
    return {**base.case_meta(c), **{k:c[k] for k in ('user_bytes','retained_rounds','total_rounds')}}


def run(args,cases,config,simulate=False):
    args.output.mkdir(parents=True,exist_ok=True)
    url=args.url.rstrip('/')
    base.lock_file(args.output/'config.json',dict(config,simulation=simulate,url=url))
    cache=args.output/'cache'; cache.mkdir(exist_ok=True)
    failed=args.output/'failed'; failed.mkdir(exist_ok=True)
    selected=[c for c in cases if args.stage=='full' or c['allocation'].startswith('R:')]
    existing={}
    for c in cases:
        f=cache/(c['case_id']+'.json')
        if f.exists():
            r=json.loads(f.read_bytes())
            base.check(r['meta']==meta(c) and r['answer']==base.validate_response(r['raw_response']), f'Cache mismatch: {f}')
            existing[c['case_id']]=r
    base.check({p.stem for p in cache.glob('*.json')}==set(existing),'Unexpected cache entry')
    session=None
    if not simulate:
        session=requests.Session()
        tags=session.get(url+'/api/tags',timeout=30);tags.raise_for_status()
        base.check(any(m.get('name')==base.MODEL and m.get('digest')==base.DIGEST for m in tags.json()['models']), 'Local model digest differs')
    fresh=0
    for i,c in enumerate(selected,1):
        key=c['case_id']
        status='cached'
        if key not in existing:
            if simulate:
                raw,seconds={'message':{'content':'Mock response'},'done_reason':'stop','prompt_eval_count':100,'eval_count':4},0.0
            else:
                raw,seconds=base.call(session,url,c)
            try:
                answer=base.validate_response(raw)
            except ValueError:
                base.save(failed/(key+'_'+str(time.time_ns())+'.json'),raw)
                raise
            r=dict(meta=meta(c),answer=answer,seconds=seconds,raw_response=raw)
            base.save(cache/(key+'.json'),r);existing[key]=r;fresh+=1;status='new'
        print(f'{i}/{len(selected)} {c["query_id"]} {c["allocation"]} {status}',flush=True)
    stage=args.output/args.stage;stage.mkdir(exist_ok=True)
    review=[];pred=[]
    for c in selected:
        r=existing[c['case_id']]
        review.append(dict(review_id=c['case_id'],episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],question=c['question'],reference_answer=c['reference_answer'],history_full=c['history_full'],candidate_answer=r['answer'],score='',notes=''))
        pred.append({**r['meta'],'image_hashes':json.dumps(r['meta']['image_hashes']),'answer':r['answer'],'seconds':r['seconds'],'prompt_tokens':r['raw_response']['prompt_eval_count'],'generated_tokens':r['raw_response']['eval_count']})
    random.Random(2606).shuffle(review)
    base.csv_file(stage/'review_blind.csv',review,preserve=True)
    base.csv_file(stage/'predictions.csv',pred)
    base.save(stage/'summary.json',dict(stage=args.stage,cases=len(selected),new_calls=fresh,cached_calls=len(selected)-fresh,seconds=sum(r['seconds'] for r in pred),simulation=simulate,scoring='pending auxiliary review; no rewards assigned'))
    print(f'Completed {args.stage}: {len(selected)} cases; new={fresh}; cached={len(selected)-fresh}; saved {stage}')
    return fresh


def self_test(args,cases,config):
    obs={r['episode_id']:r for r in json.loads((args.prepared/'observations.json').read_bytes())}
    for c in cases:
        o=obs[c['episode_id']];mode,im=c['allocation'].split(':')
        text,kept=retained_history(o,mode)
        assert c['retained_rounds']==(len(o['history']) if mode=='F' else (len(o['history'])+1)//2)
        assert c['user_bytes']==sum(len(r['user'].encode()) for r in kept)
        assert c['answer_bytes']==sum(len(r['assistant'].encode()) for r in kept)
        assert c['memory_bytes']==c['user_bytes']+c['answer_bytes']+sum(map(len,c['images']))
        assert text.count('\nUser: ')==len(kept) and text.count('\nAssistant: ')==len(kept)
        for m in o['memories']:
            assert m['image_id'] in text
        assert len(base.payload(c)['messages'][0].get('images',[]))==im.count('L')
    # Test exact stage expansion and full cache validation without Ollama.
    with tempfile.TemporaryDirectory() as d:
        a=SimpleNamespace(output=Path(d),url='http://mock',stage='screen')
        assert run(a,cases,config,True)==36
        a.stage='full';assert run(a,cases,config,True)==36
        assert run(a,cases,config,True)==0
    print('Self-test passed: locked inputs, paired-turn isolation, fixed image IDs, joint byte costs, 36+36 mock calls, full cache reuse.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/visual_scope_audit/train/endpoint_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--output',type=Path,default=Path('results/memgallery/joint_budget_pilot'))
    p.add_argument('--stage',choices=('screen','full'),default='screen')
    p.add_argument('--url',default='http://127.0.0.1:11434')
    p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true')
    args=p.parse_args();cases,config=prepare(args)
    if args.self_test:
        self_test(args,cases,config);return
    if args.plan:
        print('JOINT TEXT/IMAGE BUDGET | TRAIN ONLY | same 18 approved queries')
        for e in sorted({c['episode_id'] for c in cases}):
            print(e)
            for a in ALLOCATIONS:
                c=next(c for c in cases if c['episode_id']==e and c['allocation']==a)
                print(f'  {a} rounds={c["retained_rounds"]}/{c["total_rounds"]} user={c["user_bytes"]} assistant={c["answer_bytes"]} images={c["image_bytes"]} total={c["memory_bytes"]}')
        print('Screen=36; full=72; no inference.');return
    run(args,cases,config)

if __name__=='__main__':main()
