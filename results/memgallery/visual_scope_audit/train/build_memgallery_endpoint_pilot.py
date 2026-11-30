"""Train-only endpoint replay with immutable, pre-reviewed image bytes."""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import random
import tempfile
import time
import zipfile
from pathlib import Path

import requests

MODEL = 'qwen3.5:27b'
DIGEST = '7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
ALLOCATIONS = ('0:DDD', '0:LLL', '1:DDD', '1:LLL')
PROTOCOL = 'memgallery-train-endpoint-v1'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(canonical(data))
    tmp.replace(path)


def lock_file(path, data):
    if path.exists():
        check(json.loads(path.read_bytes()) == data, f'Immutable file mismatch: {path}')
    else:
        save(path, data)


def csv_file(path, rows, preserve=False):
    if preserve and path.exists():
        return
    check(bool(rows), f'No rows: {path}')
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def history(o, t):
    lines = []
    for r in o['history']:
        lines.append(f"Round {r['round']}\nUser: {r['user']}")
        if r['image_ids']:
            lines.append('Historical image IDs: ' + ', '.join(r['image_ids']))
        if t:
            lines.append('Assistant: ' + r['assistant'])
    return '\n\n'.join(lines)


def make_prompt(o, question, allocation):
    t, mode = allocation.split(':')
    ids = [m['image_id'] for m in o['memories']]
    kept = [i for i, k in zip(ids, mode) if k == 'L']
    mapping = '; '.join(f'attachment {i} = {k}' for i,k in enumerate(kept,1)) or 'none'
    return ('Answer the evaluation question using the provided historical conversation and available images. '
            'Treat historical image IDs as fixed identifiers, not as proof that an image is available. '
            'Use historical text when sufficient. If evidence is insufficient, say so. '
            'Do not invent facts. Answer directly in at most 80 words. '
            'For a question asking which image, return the exact historical image ID or IDs only.\n'
            f'Available image attachments in order: {mapping}.\n\n'
            f'Historical conversation:\n{history(o, int(t))}\n\n'
            f'Evaluation question: {question}\nAnswer:')


def prepare(args):
    approval = json.loads(args.approval.read_bytes())
    check(approval['protocol'] == PROTOCOL and approval['split'] == 'train', 'Approval protocol/split mismatch')
    check(approval['model_digest'] == DIGEST, 'Approval model mismatch')
    data = {}
    for name, expected in approval['prepared_hashes'].items():
        b = (args.prepared / name).read_bytes()
        check(sha(b) == expected, f'Prepared input changed: {name}')
        data[name] = b
    check(json.loads(data['config.json'])['split'] == 'train', 'Not train data')
    check(sha((args.audit / 'pilot_plan.json').read_bytes()) == approval['pilot_plan_sha256'], 'Pilot plan changed')
    check(sha((args.audit / 'scope_review_audited.csv').read_bytes()) == approval['review_sha256'], 'Scope audit changed')
    plan = json.loads((args.audit / 'pilot_plan.json').read_bytes())
    check(plan['episode_ids'] == approval['episode_ids'] and plan['provisional_query_ids'] == approval['query_ids'], 'Approval IDs differ from plan')
    obs = {o['episode_id']:o for o in json.loads(data['observations.json'])}
    queries = {q['query_id']:q for q in json.loads(data['evaluation_queries.json'])}
    check(len(obs) == 12 and len(queries) == 68, 'Unexpected train inventory')
    reps = {}
    with zipfile.ZipFile(args.images) as z:
        check(len(z.namelist()) == len(set(z.namelist())) == 19, 'Unexpected image archive entries')
        mb = z.read('manifest.json')
        check(sha(mb) == approval['image_manifest_sha256'], 'Image manifest changed')
        manifest = json.loads(mb)
        check(manifest['prepared_hashes'] == approval['prepared_hashes'] and manifest['revision'] == approval['revision'], 'Image provenance mismatch')
        for m in manifest['images']:
            key = (m['episode_id'], m['image_id'])
            check(key not in reps, 'Duplicate image key')
            for kind in ('original','low'):
                b = z.read(m[f'{kind}_archive_path'])
                check(sha(b) == m[f'{kind}_sha256'] and len(b) == m[f'{kind}_bytes'], f'Image mismatch: {key} {kind}')
                if kind == 'low':
                    reps[key] = (m['source_path'], b)
    check(len(reps)==9, 'Expected nine images')
    cases = []
    for qid in approval['query_ids']:
        q = queries[qid]; e = q['episode_id']; o = obs[e]
        check(e in approval['episode_ids'] and len(o['memories']) == 3, 'Unexpected episode')
        check(set(q['clue_rounds']) <= {r['round'] for r in o['history']}, 'Clue outside session')
        for m in o['memories']:
            check(reps[(e,m['image_id'])][0] == m['path'], 'Source image mismatch')
        for alloc in ALLOCATIONS:
            t, mode = alloc.split(':')
            images = [reps[(e,m['image_id'])][1] for m,k in zip(o['memories'], mode) if k == 'L']
            text_bytes = sum(len(r['assistant'].encode()) for r in o['history']) if t=='1' else 0
            p = make_prompt(o,q['question'],alloc)
            cid = sha(canonical([qid,alloc]))[:24]
            cases.append(dict(case_id=cid,episode_id=e,query_id=qid,allocation=alloc,point=q['point'],question=q['question'],reference_answer=q['reference_answer'],history_full=history(o,1),prompt=p,prompt_sha256=sha(p.encode()),image_hashes=[sha(b) for b in images],images=images,answer_bytes=text_bytes,image_bytes=sum(map(len,images)),memory_bytes=text_bytes+sum(map(len,images))))
    check(len(cases)==72 and len({c['case_id'] for c in cases})==72,'Unexpected cases')
    random.Random(2026).shuffle(cases)
    config = dict(protocol=PROTOCOL,split='train',approval_sha256=sha(args.approval.read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),model=MODEL,model_digest=DIGEST,context=8192,max_tokens=512,seed=2026,temperature=0,think=False,case_count=72,case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},cost='UTF-8 assistant message content plus exact L JPEG bytes; excludes fixed user text, IDs, formatting and inference overhead')
    return cases,config


def payload(c):
    m = dict(role='user',content=c['prompt'])
    if c['images']:
        m['images'] = [base64.b64encode(b).decode('ascii') for b in c['images']]
    return dict(model=MODEL,messages=[m],stream=False,think=False,keep_alive='10m',options=dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512))


def call(session,url,c):
    start=time.perf_counter()
    r=session.post(url+'/api/chat',json=payload(c),timeout=(10,600));r.raise_for_status()
    return r.json(),time.perf_counter()-start


def validate_response(r):
    answer=r.get('message',{}).get('content')
    check(isinstance(answer,str) and answer.strip(),'Empty response')
    check(r.get('done_reason')=='stop','Non-stop generation; inspect failed response')
    p=r.get('prompt_eval_count');g=r.get('eval_count')
    check(isinstance(p,int) and isinstance(g,int) and p>0 and g>0 and p+g<8192,'Missing token counts or context limit')
    return answer.strip()


def case_meta(c):
    return {k:c[k] for k in ('case_id','episode_id','query_id','allocation','point','prompt_sha256','image_hashes','answer_bytes','image_bytes','memory_bytes')}


def run(args,cases,config,session=None,simulate=False):
    url=args.url.rstrip('/')
    args.output.mkdir(parents=True,exist_ok=True)
    config={**config,'simulation':simulate,'url':url}
    lock_file(args.output/'config.json',config)
    cache=args.output/'cache';cache.mkdir(exist_ok=True)
    failed=args.output/'failed';failed.mkdir(exist_ok=True)
    selected=[c for c in cases if args.stage=='full' or c['allocation']=='0:DDD']
    existing={}
    for c in cases:
        f=cache/(c['case_id']+'.json')
        if f.exists():
            row=json.loads(f.read_bytes())
            check(row['meta']==case_meta(c) and row['answer']==validate_response(row['raw_response']),f'Cache mismatch {f}')
            existing[c['case_id']]=row
    check({p.stem for p in cache.glob('*.json')}==set(existing),'Unexpected cache entry')
    if not simulate:
        session=requests.Session() if session is None else session
        tags=session.get(url+'/api/tags',timeout=30);tags.raise_for_status()
        check(any(m.get('name')==MODEL and m.get('digest')==DIGEST for m in tags.json()['models']),'Local model digest differs; do not continue')
    fresh=0
    for i,c in enumerate(selected,1):
        key=c['case_id']
        if key not in existing:
            if simulate:
                r,seconds={'message':{'content':'Mock response'},'done_reason':'stop','prompt_eval_count':100,'eval_count':4},0.0
            else:
                r,seconds=call(session,url,c)
            try:
                answer=validate_response(r)
            except ValueError:
                save(failed/(key+'_'+str(time.time_ns())+'.json'),r)
                raise
            row=dict(meta=case_meta(c),answer=answer,seconds=seconds,raw_response=r)
            save(cache/(key+'.json'),row);existing[key]=row;fresh+=1
            print(f'{i}/{len(selected)} {c["query_id"]} {c["allocation"]} new',flush=True)
        else:
            print(f'{i}/{len(selected)} {c["query_id"]} {c["allocation"]} cached',flush=True)
    stage=args.output/args.stage;stage.mkdir(exist_ok=True)
    review=[];pred=[]
    for c in selected:
        r=existing[c['case_id']]
        review.append(dict(review_id=c['case_id'],episode_id=c['episode_id'],query_id=c['query_id'],point=c['point'],question=c['question'],reference_answer=c['reference_answer'],history_full=c['history_full'],candidate_answer=r['answer'],score='',notes=''))
        pred.append({**r['meta'],'image_hashes':json.dumps(r['meta']['image_hashes']),'answer':r['answer'],'seconds':r['seconds'],'prompt_tokens':r['raw_response']['prompt_eval_count'],'generated_tokens':r['raw_response']['eval_count']})
    random.Random(2604).shuffle(review)
    csv_file(stage/'review_blind.csv',review,preserve=True)
    csv_file(stage/'predictions.csv',pred)
    save(stage/'summary.json',dict(stage=args.stage,cases=len(selected),new_calls=fresh,cached_calls=len(selected)-fresh,seconds=sum(r['seconds'] for r in pred),scoring='pending blinded review; no rewards assigned',simulation=simulate))
    print(f'Completed {args.stage}: {len(selected)} cases; new={fresh}; cached={len(selected)-fresh}; saved {stage}')
    return fresh


def self_test(args):
    cases,config=prepare(args)
    for c in cases:
        p=payload(c);t,mode=c['allocation'].split(':')
        check(len(p['messages'][0].get('images',[]))==mode.count('L'),'Image payload mismatch')
        check((c['answer_bytes']==0)==(t=='0'),'Text cost mismatch')
        check(('\nAssistant: ' in c['prompt'])==(t=='1'),'History isolation failed')
        check(set(p['messages'][0]) == ({'role','content','images'} if c['images'] else {'role','content'}),'Unexpected payload fields')
    # References can naturally occur in history. Only the current question is used to construct the prompt.
    with tempfile.TemporaryDirectory() as d:
        from types import SimpleNamespace
        a=SimpleNamespace(output=Path(d),stage='baseline',url='http://mock')
        check(run(a,cases,config,simulate=True)==18,'Baseline failed')
        a.stage='full';check(run(a,cases,config,simulate=True)==54,'Resume failed')
        check(run(a,cases,config,simulate=True)==0,'Cache reuse failed')
    print('Self-test passed: real input hashes, history isolation, exact image payloads, 18+54 mock calls, full cache reuse.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/visual_scope_audit/train/endpoint_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--output',type=Path,default=Path('results/memgallery/endpoint_pilot'))
    p.add_argument('--stage',choices=('baseline','full'),default='baseline')
    p.add_argument('--url',default='http://127.0.0.1:11434')
    p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test(a);return
    cases,config=prepare(a)
    if a.plan:
        print('TRAIN ONLY | 3 episodes | 18 queries | 72 endpoint cases')
        for e in sorted({c['episode_id'] for c in cases}):
            cs=[c for c in cases if c['episode_id']==e];print(e, 'queries=',len(cs)//4,'costs=',{x:next(c['memory_bytes'] for c in cs if c['allocation']==x) for x in ALLOCATIONS})
        print('Baseline=18; full=72; no inference.');return
    run(a,cases,config)


if __name__=='__main__':
    main()
