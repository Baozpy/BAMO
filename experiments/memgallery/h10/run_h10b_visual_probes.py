#!/usr/bin/env python3
"""H10b-B2.3a: execute the 28 locked visual-probe jobs, at most once each.

This runner is a generator/custodian tool, NOT an allocation-policy input.
No reward calls, raw dialogue access, or validation/test access. Structural
acceptance is not semantic validation. A reserved job interrupted before its
terminal record is never retried. The review packet contains only opaque IDs,
original images and structurally accepted candidates, not role/seed labels.
"""
from __future__ import annotations
import argparse, base64, collections, fcntl, hashlib, importlib.util, json, os, re, secrets, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path
from datetime import datetime, timezone

PROTOCOL='bamo-h10b-visual-probe-generation-v1'
POOL_REL=Path('results/memgallery/h10b_quality_pool_v1')
OUT_REL=Path('results/memgallery/h10b_visual_probes_v1')
POOL_SCRIPT_SHA='063dbe4262dfa86d161c2a9a13225b73da8addbcaab92132afc6bd8cc4446079'
POOL_MANIFEST_SHA='1d956f6d4662bf29c234060f0f039cf0a6c593ce64097f431ec62bc5e9f124ba'
CONTRACT_SHA='334db713c341d0848e48b5e3b4fd7ff799fee5ef68d6d35ecb9523ff56f45745'
REQUESTS_SHA='94d881ee96991d86777540f6ef809d2f8dacc468457a2b53f23b9b31942bc073'
MODEL='qwen3.5:27b'
MODEL_DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
COHORT_LINK={'summary_sha256':'6de6be48949a7f2025ddf8514d8982c9fbc2b7c9c42035fa8b860ba6fabedcd7','manifest_sha256':'1d2891119eaa0b9e627460927a8381ae5ffa853163f4547ada577522149b57ce'}
SLOTS=('p01','p02')
SLOT_FIELDS={'status','question','reference_answer','scoring_key','visual_detail'}
TERMINAL={'completed','transport_failed','response_rejected','interrupted_unknown'}
BASE_URL='http://127.0.0.1:11434'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def now(): return datetime.now(timezone.utc).isoformat()
def load(p,expected=None):
    b=Path(p).read_bytes(); require(expected is None or sha(b)==expected,f'Hash mismatch: {p}'); return json.loads(b)

def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd, tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write((json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
        dfd=os.open(p.parent,os.O_RDONLY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def safe(root,rel):
    p=(root/rel).resolve(); require(not Path(rel).is_absolute() and p.is_relative_to(root.resolve()),f'Unsafe path: {rel}');return p

def load_module(path):
    require(digest(path)==POOL_SCRIPT_SHA,'B2.2 script hash mismatch')
    spec=importlib.util.spec_from_file_location('bamo_h10b_pool_locked',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def inputs(root):
    pool=root/POOL_REL; m=load_module(root/'experiments/memgallery/h10/prepare_h10b_quality_pool.py')
    s=load(pool/'summary.json');require(s['status']=='quality_pool_and_generation_requests_locked' and s['protocol']==m.PROTOCOL,'Pool not locked')
    require(s['script_sha256']==POOL_SCRIPT_SHA and s['cohort_link']==COHORT_LINK,'Pool provenance mismatch')
    require(s['manifest_sha256']==POOL_MANIFEST_SHA and s['generation_contract_sha256']==CONTRACT_SHA and s['generation_requests_sha256']==REQUESTS_SHA,'Pool hash checkpoint changed')
    require(s['manifest_files']==154 and s['exact_duplicate_original_content_groups']==[],'Pool inventory or duplicate flags changed')
    require(all(s[k]==0 for k in ('generation_calls_authorized','reward_calls_authorized','model_calls','target_qa_fields_used','validation_test_dialogue_files_opened')) and s['context_certified'] is False,'Pool isolation mismatch')
    require(s['totals']==dict(rounds=106,images=14,allocations=63,requested_probes=56,requested_support_probes=28,requested_heldout_probes=28,max_reward_cells=504,max_support_reward_cells=252,max_heldout_reward_cells=252,max_common_calibration_cells=84,equal_payload_quality_pairs=0),'Pool totals changed')
    manifest=load(pool/'manifest.json',POOL_MANIFEST_SHA);require(len(manifest)==154,'Manifest count mismatch')
    actual={p.relative_to(pool).as_posix():digest(p) for p in pool.rglob('*') if p.is_file() and p.relative_to(pool).as_posix() not in ('summary.json','manifest.json')}
    require(actual==manifest,'Pool manifest mismatch')
    c=load(pool/'generation_contract.json',CONTRACT_SHA);jobs=load(pool/'generation_requests.json',REQUESTS_SHA)
    require(c['model']==MODEL and c['model_digest']==MODEL_DIGEST and c['sampling']==m.SAMPLING and c['attempts_per_job']==1 and c['semantic_retries']==0 and c['replacement']==0,'Generation contract changed')
    require(len(jobs)==28 and len({j['seed'] for j in jobs})==28 and len({j['job_id'] for j in jobs})==28,'Job inventory mismatch')
    require(collections.Counter(j['role'] for j in jobs)=={'support':14,'heldout':14},'Role inventory mismatch')
    require({(j['episode_alias'],j['image_id'],j['role']) for j in jobs}=={(f'h10bep{i:02d}',im,r) for i in range(1,8) for im in ('i001','i002') for r in ('support','heldout')},'Target-role mismatch')
    for r in ('support','heldout'):
        require(load(pool/f'{r}_generation_requests.json')==[j for j in jobs if j['role']==r],'Role partition mismatch')
    for j in jobs:
        require(j['job_id']==f"{j['episode_alias']}__{j['image_id']}__{j['role']}" and j['slots']==list(SLOTS),'Job identity mismatch')
        raw=safe(pool,j['asset']).read_bytes();require(sha(raw)==j['original_sha256'] and len(raw)==j['original_bytes'],'Original bytes changed')
        require(sha(canon(m.request_body(raw,j,c)))==j['request_body_sha256'],'Locked request body changed')
    require(len({j['original_sha256'] for j in jobs})==14,'Duplicate original image hash')
    link=dict(pool_summary_sha256=digest(pool/'summary.json'),pool_manifest_sha256=POOL_MANIFEST_SHA,contract_sha256=CONTRACT_SHA,requests_sha256=REQUESTS_SHA,script_sha256=digest(Path(__file__)))
    return pool,m,c,jobs,link

def parse_json_strict(text):
    def pairs(xs):
        obj={}
        for k,v in xs:
            if k in obj: raise ValueError('duplicate JSON key')
            obj[k]=v
        return obj
    def constant(x): raise ValueError('nonfinite JSON value')
    return json.loads(text,object_pairs_hook=pairs,parse_constant=constant)

def reject(slot,reason): return dict(slot=slot,status='structural_reject',reason=reason)

def inspect_content(content):
    try: obj=parse_json_strict(content)
    except (ValueError,TypeError): return [reject(k,'invalid_json') for k in SLOTS]
    if not isinstance(obj,dict) or set(obj)!=set(SLOTS): return [reject(k,'invalid_top_level_schema') for k in SLOTS]
    rows=[]
    for k in SLOTS:
        v=obj[k]
        if not isinstance(v,dict) or set(v)!=SLOT_FIELDS:
            rows.append(reject(k,'invalid_slot_schema'));continue
        if not all(isinstance(v[x],str) for x in ('status','question','reference_answer','visual_detail')) or not isinstance(v['scoring_key'],list) or not all(isinstance(x,str) for x in v['scoring_key']):
            rows.append(reject(k,'invalid_slot_types'));continue
        texts=[v[x] for x in ('question','reference_answer','visual_detail')]
        keys=v['scoring_key']
        if v['status']=='ABSTAIN':
            rows.append(dict(slot=k,status='abstain',reason='model_abstained') if not any(texts) and not keys else reject(k,'malformed_abstention'));continue
        if v['status']!='OK' or not all(x.strip() for x in texts) or not 1<=len(keys)<=4 or not all(x.strip() and x in v['reference_answer'] for x in keys) or len(set(keys))!=len(keys):
            rows.append(reject(k,'empty_field_or_invalid_verbatim_scoring_key'));continue
        rows.append(dict(slot=k,status='structural_accept',candidate=v))
    return rows

def process_response(response):
    require(isinstance(response,dict),'Response not an object')
    flags=[]
    if response.get('done') is not True: flags.append('not_done')
    if response.get('done_reason')!='stop': flags.append('non_stop_completion')
    pc=response.get('prompt_eval_count');gc=response.get('eval_count')
    if type(pc) is not int or pc<=0: flags.append('missing_prompt_token_count')
    if type(gc) is not int or gc<0: flags.append('missing_generated_token_count')
    if type(pc) is int and pc>=16384: flags.append('prompt_at_or_above_context_limit')
    if type(gc) is int and gc>=4096: flags.append('generation_at_or_above_token_limit')
    if type(pc) is int and type(gc) is int and pc+gc>=16384: flags.append('reported_tokens_at_or_above_context_limit')
    msg=response.get('message');content=msg.get('content') if isinstance(msg,dict) else None
    if not isinstance(content,str): flags.append('missing_content')
    # Token metadata is not a proof of absence of silent truncation.
    if flags: return 'response_rejected',flags,[reject(k,'response_guardrail') for k in SLOTS]
    return 'completed',[],inspect_content(content)

def http(path,body=None,timeout=1200):
    raw=canon(body) if body is not None else None
    req=urllib.request.Request(BASE_URL+path,data=raw,headers={'Content-Type':'application/json'},method='POST' if raw is not None else 'GET')
    # No redirect, proxy, or retry. A timeout is a consumed/uncertain attempt.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs): return None
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(req,timeout=timeout) as f: return parse_json_strict(f.read().decode('utf-8'))

def health():
    tags=http('/api/tags',timeout=30);matches=[x for x in tags['models'] if x.get('name')==MODEL or x.get('model')==MODEL]
    require(len(matches)==1,'Required local model not present or ambiguous; no inference attempted')
    require(matches[0].get('digest','').removeprefix('sha256:')==MODEL_DIGEST,'Local model digest mismatch; stop without pulling or changing model')
    version=http('/api/version',timeout=30)
    return dict(model=MODEL,digest=MODEL_DIGEST,ollama_version=version.get('version'))

def state_init(out,link):
    lock=out/'plan.json';plan=dict(protocol=PROTOCOL,inputs=link,authorized_generation_attempts=28,authorized_reward_calls=0,attempt_policy='one reservation per job; no retry or replacement',role_isolation='generator/custodian only; never use this directory as policy input',context_certified=False)
    if lock.exists(): require(load(lock)==plan,'Run plan changed; refusing to resume')
    else:
        require(not list(out.glob('records/*/*.json')),'Records without a locked plan');save(lock,plan)
    return plan

def record_path(out,j): return out/'records'/j['role']/(j['job_id']+'.json')

def records(out,jobs):
    expected={record_path(out,j):j for j in jobs}; actual=set(out.glob('records/*/*.json'))
    require(actual<=set(expected),'Unexpected generation ledger file')
    rs=[]
    for p,j in expected.items():
        if p.exists():
            r=load(p);require(r['job']==j and r['status'] in TERMINAL|{'reserved'},'Record identity/state mismatch');rs.append(r)
    return rs

def summarize(out,jobs,link):
    rs=records(out,jobs); counts=collections.Counter(r['status'] for r in rs); statuses=collections.Counter(x['status'] for r in rs for x in r.get('slots',[]))
    by_role={};by_ep={}
    for role in ('support','heldout'):
        subset=[r for r in rs if r['job']['role']==role];by_role[role]=dict(requests_planned=14,reserved_or_terminal=len(subset),job_statuses=dict(collections.Counter(r['status'] for r in subset)),slot_statuses=dict(collections.Counter(x['status'] for r in subset for x in r.get('slots',[]))))
    for ep in sorted({j['episode_alias'] for j in jobs}):
        subset=[r for r in rs if r['job']['episode_alias']==ep];by_ep[ep]=dict(requests_planned=4,reserved_or_terminal=len(subset),slot_statuses=dict(collections.Counter(x['status'] for r in subset for x in r.get('slots',[]))))
    complete=len(rs)==28 and not counts['reserved'];groups=sum(any(x['status']=='structural_accept' for x in r.get('slots',[])) for r in rs)
    full=sum(all(any(x['status']=='structural_accept' for x in r.get('slots',[])) for r in subset) and len(subset)==4 for ep in by_ep for subset in [[r for r in rs if r['job']['episode_alias']==ep]])
    cost={}
    for key in ('prompt_eval_count','eval_count','wall_seconds'):
        vals=[r.get('cost',{}).get(key) for r in rs];known=[v for v in vals if type(v) in (int,float)];cost[key]={'known_sum':sum(known),'missing_or_unknown':len(vals)-len(known)}
    summary=dict(protocol=PROTOCOL,status='generation_complete_review_pending' if complete else 'generation_in_progress',inputs=link,planned_requests=28,reserved_or_attempted=len(rs),terminal_requests=sum(counts[s] for s in TERMINAL),unstarted_requests=28-len(rs),job_statuses=dict(counts),requested_slots=56,slot_statuses=dict(statuses),structural_covered_target_role_groups=groups,structural_fully_covered_episodes=full,semantic_coverage_gate_evaluated=False,structural_gate_possible=(groups>=23 and full>=5) if complete else None,by_role=by_role,by_episode=by_ep,cost=cost,reward_calls=0,target_qa_fields_used=0,raw_dialogue_files_opened=0,validation_test_dialogue_files_opened=0,context_certified=False,scope='separate synthetic draws, not independent future-task distribution; structural only; role-private ledger; no reward authorization')
    save(out/'summary.json',summary)
    if complete:
        paths=[out/'plan.json',out/'summary.json']+[record_path(out,r['job']) for r in rs]
        manifest={p.relative_to(out).as_posix():digest(p) for p in paths}
        if (out/'generation_manifest.json').exists():
            require(load(out/'generation_manifest.json')==manifest,'Terminal generation ledger changed')
        else: save(out/'generation_manifest.json',manifest)
    return summary

def run_job(out,pool,m,c,j,metadata):
    p=record_path(out,j); require(not p.exists(),'Job already reserved; never retry')
    raw=safe(pool,j['asset']).read_bytes(); body=m.request_body(raw,j,c);require(sha(canon(body))==j['request_body_sha256'],'Body hash mismatch immediately before reservation')
    r=dict(job=j,status='reserved',reserved_at=now(),runtime=metadata)
    save(p,r); start=time.monotonic()
    try:
        response=http('/api/chat',body)
        r['response']=response
        if isinstance(response,dict):
            r['cost']={k:response.get(k) for k in ('prompt_eval_count','eval_count','total_duration','load_duration','prompt_eval_duration','eval_duration')}
        else:r['cost']={}
        try: r['status'],r['response_flags'],r['slots']=process_response(response)
        except Exception as exc:r.update(status='response_rejected',response_flags=[type(exc).__name__],slots=[reject(k,'malformed_response') for k in SLOTS])
    except Exception as exc:
        r.update(status='transport_failed',error_type=type(exc).__name__,error=str(exc),slots=[reject(k,'transport_failed') for k in SLOTS],cost={})
    r['cost']['wall_seconds']=time.monotonic()-start;r['finished_at']=now();save(p,r)
    return r

def recover(out,jobs):
    for r in records(out,jobs):
        if r['status']=='reserved':
            r.update(status='interrupted_unknown',finished_at=now(),slots=[reject(k,'interrupted_unknown') for k in SLOTS],cost={});save(record_path(out,r['job']),r)

def make_packet(out,pool,jobs,link):
    rs=records(out,jobs);require(len(rs)==28 and all(r['status'] in TERMINAL for r in rs),'Generation not terminal')
    dest=out/'blind_review_packet.zip';mapping_path=out/'custodian_review_map.json'
    require(not dest.exists() and not mapping_path.exists(),'Review packet already exists; preserve it')
    # Random opaque candidate IDs are assigned once; the private role mapping
    # is kept outside the packet. Review blinding never changes candidate selection.
    items=[];mapping={};images={}
    for r in rs:
        j=r['job']; imid='im_'+sha(('image|'+j['original_sha256']).encode())[:20]
        ext=Path(j['asset']).suffix.lower(); image_name='images/'+imid+ext
        for x in r['slots']:
            if x['status']!='structural_accept':continue
            bid='p_'+secrets.token_hex(16)
            require(bid not in mapping,'Opaque ID collision')
            mapping[bid]=dict(job_id=j['job_id'],episode_alias=j['episode_alias'],image_id=j['image_id'],role=j['role'],slot=x['slot'],candidate_sha256=sha(canon(x['candidate'])))
            items.append(dict(review_id=bid,image_id=imid,image_asset=image_name,**{k:x['candidate'][k] for k in ('question','reference_answer','scoring_key','visual_detail')}));images[image_name]=safe(pool,j['asset']).read_bytes()
    items.sort(key=lambda x:(x['image_id'],x['review_id']))
    payload=dict(protocol='bamo-h10b-blind-semantic-review-v1',instruction='Review each candidate using only its original image; mark answerability, reference correctness, essential scoring-key validity, referent clarity, and distinct visible factual proposition. Identify semantic duplicate groups among all candidates for the same image. Do not infer roles. No rewards or history. Semantic review decisions must be locked before any reward acquisition.',items=items)
    manifest={'review_items.json':sha(canon(payload)),**{name:sha(raw) for name,raw in images.items()}}
    fd,tmp=tempfile.mkstemp(prefix='.review.',dir=out);os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('review_items.json',canon(payload));z.writestr('manifest.json',canon(manifest))
            for name,raw in sorted(images.items()):z.writestr(name,raw)
        # Private role mapping first; no public packet without mapping.
        save(mapping_path,dict(protocol=payload['protocol'],packet_sha256=digest(tmp),mapping=mapping,record_hashes={r['job']['job_id']:digest(record_path(out,r['job'])) for r in rs}))
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return dict(status='blind_review_packet_ready',structural_candidates=len(items),images_in_packet=len(images),packet=str(dest),packet_sha256=digest(dest),reward_calls=0)

def self_test():
    good=dict(status='OK',question='What color is the object?',reference_answer='It is red.',scoring_key=['red'],visual_detail='Central object')
    abstain=dict(status='ABSTAIN',question='',reference_answer='',scoring_key=[],visual_detail='')
    obj=dict(p01=good,p02=abstain);r=inspect_content(json.dumps(obj));require([x['status'] for x in r]==['structural_accept','abstain'],'valid output failed')
    require(inspect_content('{"p01":{},"p01":{},"p02":{}}')[0]['status']=='structural_reject','duplicate key accepted')
    bad=dict(good,scoring_key=['blue']);require(inspect_content(json.dumps(dict(p01=bad,p02=abstain)))[0]['status']=='structural_reject','invalid key accepted')
    response=dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=50,message=dict(content=json.dumps(obj)))
    require(process_response(response)[0]=='completed','valid response failed');require(process_response(dict(response,done_reason='length'))[0]=='response_rejected','truncation accepted')
    require(process_response(dict(response,prompt_eval_count=16380))[0]=='response_rejected','context flag ignored')
    # Synthetic at-most-once reservation, recovery and blinded review artifact.
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/'run';out.mkdir();pool=Path(d)/'pool';pool.mkdir();raw=b'synthetic-test-image';(pool/'test.png').write_bytes(raw)
        j=dict(job_id='test__i001__support',episode_alias='test',image_id='i001',role='support',asset='test.png',original_sha256=sha(raw),request_body_sha256='0'*64)
        save(record_path(out,j),dict(job=j,status='reserved'));recover(out,[j]);require(records(out,[j])[0]['status']=='interrupted_unknown','Recovery failed')
        try: run_job(out,pool,None,None,j,{})
        except ValueError:pass
        else:raise AssertionError('Retry was accepted')
        # Mock complete 28-job ledger, test packet does not contain role or job IDs.
        jobs=[]
        for i in range(7):
            for image in ('i001','i002'):
                for role in ('support','heldout'):
                    j=dict(job_id=f'e{i}__{image}__{role}',episode_alias=f'e{i}',image_id=image,role=role,asset='test.png',original_sha256=sha(raw),request_body_sha256='0'*64);jobs.append(j)
                    save(record_path(out,j),dict(job=j,status='completed',slots=r))
        record_path(out,dict(job_id='test__i001__support',role='support')).unlink()
        p=make_packet(out,pool,jobs,dict(requests_sha256='a'*64));require(p['structural_candidates']==28,'Packet candidate count mismatch')
        with zipfile.ZipFile(p['packet']) as z:
            b=z.read('review_items.json');require(b'"role"' not in b and b'"job_id"' not in b and b'__support' not in b and b'__heldout' not in b,'Role leak in review packet')
    print('H10b-B2.3 self-test passed: strict schema, verbatim scoring keys, abstentions, response/context flags, interrupted reservation recovery, no repeated attempt, role-blind packet. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','plan','run','status','recover','packet']);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--limit',type=int,default=28,help='Maximum new requests in this invocation (run only)');a=p.parse_args()
    if a.command=='self-test':self_test();return
    root=a.root.resolve();pool,m,c,jobs,link=inputs(root);out=root/OUT_REL
    if a.command=='plan':print(json.dumps(dict(status='ready',inputs=link,planned_generation_requests=len(jobs),model=MODEL,reward_calls_authorized=0,model_calls=0),indent=2));return
    require(1<=a.limit<=28,'Invalid limit');out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);state_init(out,link)
        if (out/'generation_manifest.json').exists():
            terminal_manifest=load(out/'generation_manifest.json')
            require(set(terminal_manifest)=={'plan.json','summary.json'}|{record_path(out,j).relative_to(out).as_posix() for j in jobs},'Terminal manifest inventory changed')
            require(all(digest(safe(out,name))==h for name,h in terminal_manifest.items()),'Terminal generation file hash mismatch')
        if a.command=='run':
            existing=records(out,jobs);require(not any(r['status']=='reserved' for r in existing),'Interrupted job is reserved; run recover explicitly; never retry')
            pending=[j for j in jobs if not record_path(out,j).exists()][:a.limit]
            for j in pending:
                metadata=health();r=run_job(out,pool,m,c,j,metadata)
                print(f"{j['job_id']}: {r['status']}; {dict(collections.Counter(x['status'] for x in r['slots']))}",flush=True)
                summarize(out,jobs,link)
        elif a.command=='recover':recover(out,jobs)
        elif a.command=='packet':
            summarize(out,jobs,link)
            print(json.dumps(make_packet(out,pool,jobs,link),indent=2));return
        print(json.dumps(summarize(out,jobs,link),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
