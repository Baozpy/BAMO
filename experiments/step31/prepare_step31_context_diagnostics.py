#!/usr/bin/env python3
"""Step31B.3: lock nonreward diagnostic requests, then explicitly authorize a local run.
No official QA, raw prompt exports, model upgrades, or reward acquisition.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, os, tempfile, time, urllib.error, urllib.request
from pathlib import Path

BASE=Path('results/step31')
PLAN=BASE/'worldmemarena_context_plan_v1'
PLAN_PIN='736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd'
PLAN_SCRIPT='00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'
IDENT_SCRIPT='d94960482d26b8c84f1c45ddfe124beea88ffcb627d172371bf81308affdd55e'
LOCK=BASE/'worldmemarena_context_diagnostic_lock_v1'
RUN=BASE/'worldmemarena_context_diagnostic_run_v1'
N=164; CTX=32768; RESERVE=512; VERSION='0.40.18'
FLAGS={'truncate':False,'shift':False}
ZERO=dict(reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0,context_fit_audited=False)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_bytes())
def dump(p,x):Path(p).write_bytes(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
def emit(x):print(json.dumps(x,ensure_ascii=False,indent=2),flush=True)
def module(name,p,pin):
    req(p.is_file() and not p.is_symlink() and digest(p)==pin,'Script pin mismatch: '+str(p))
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def guarded(body):
    req(set(body)=={'model','messages','stream','think','options','keep_alive'},'Unexpected original request fields')
    req(body['options']==dict(num_ctx=CTX,num_predict=RESERVE,temperature=0,seed=2026) and body['think'] is False and body['stream'] is False,'Original options changed')
    req(len(body['messages'])==1 and body['messages'][0]['role']=='user' and 2<=len(body['messages'][0]['images'])<=5,'Unexpected diagnostic shape')
    return dict(body,**FLAGS)

def request_key(r):return (r['sample_id'],r['checkpoint_id'],r['model'])
def prepare(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    scripts=root/'experiments/step31'
    p=module('bamo_context_plan',scripts/'prepare_step31_context_plan_v3.py',PLAN_SCRIPT)
    i=module('bamo_identity',scripts/'prepare_step31_model_identity_v2.py',IDENT_SCRIPT)
    for d,h in {**p.PINS,PLAN:PLAN_PIN}.items():p.verify(root/d,h)
    req(digest(root/p.DESIGN/'protocol.json')==p.PROTOCOL,'Design protocol changed')
    for f,h in read(root/p.DESIGN/'protocol.json')['algorithms']['implementation_pins'].items():req(digest(root/f)==h,'Algorithm pin mismatch: '+f)
    s=read(root/PLAN/'summary.json');prop=read(root/PLAN/'diagnostic_protocol_proposal.json')
    req(s['status']=='worldmemarena_context_plan_ready_authorization_pending' and s['script_sha256']==PLAN_SCRIPT and s['planned_requests']==N and s['candidate_checkpoints']==82 and s['candidate_components']==52,'Plan receipt mismatch')
    req(all(s[k]==0 for k in ('model_calls','reward_calls_authorized','context_diagnostic_calls_authorized','checkpoints_with_non_distinct_or_non_increasing_caps','checkpoints_with_nonmonotone_quality_cost','checkpoints_with_equal_L_M_payload')),'Plan gates not clear')
    req(prop['status']=='proposal_only_not_authorized' and prop['options']==p.OPTIONS and prop['question']==p.QUESTION and prop['proposed_max_diagnostic_calls']==N,'Proposal changed')
    req(s['pillow_version']==p.PILLOW_VERSION=='13.0.0','Pillow version changed')
    ident=read(root/p.IDENT/'summary.json');req(ident['ollama_version']==VERSION and {r['tag']:r['digest'] for r in ident['models']}==p.MODELS,'Model identity changed')
    rows=read(root/p.ELIG/'candidate_checkpoints_private.json');plans=read(root/PLAN/'requests_private.json')
    key=lambda r:(r['sample_id'],r['checkpoint_id'])
    lookup={key(r):r for r in plans};req(len(rows)==len(plans)==len(lookup)==82 and set(lookup)=={key(r) for r in rows},'Checkpoint coverage mismatch')
    source={r['path']:r for r in read(root/p.INV/'source_files.json')};media=read(root/p.MEDIA/'media_hashes_private.json')
    from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/p.REV
    docs={};levels={};jobs=[];bodies={}
    for r in sorted(rows,key=key):
        old=lookup[key(r)];path=r['source_path'];e=source[path]
        if path not in docs:docs[path]=json.loads(p.cached(snap,path,dict(bytes=e['bytes'],raw_sha256=e['sha256']),source_json=True))
        hist,aliases=p.materialize_history(docs[path],r)
        req(old['component_id']==r['component_id'] and old['history_sha256']==r['history_sha256'] and old['serialized_history_sha256']==sha(canon(hist)),'History receipt mismatch')
        for x in aliases:
            if x not in levels:levels[x]=p.encode(p.cached(snap,x,media[x]),media[x])
        req(p.budget(hist,aliases,levels)==old['costs'],'Budget changed')
        expected={q['model']:q for q in old['diagnostic_requests']};req(set(expected)==set(p.MODELS),'Request model coverage mismatch')
        for tag in p.MODELS:
            body=p.body(tag,hist,aliases,levels,'M'*len(aliases));before=canon(body)
            req(sha(before)==expected[tag]['request_sha256'] and len(before)==expected[tag]['request_bytes'],'Original request hash mismatch')
            new=guarded(body);b=canon(new)
            j=dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],component_id=r['component_id'],model=tag,original_request_sha256=sha(before),request_sha256=sha(b),request_bytes=len(b),image_attachments=len(body['messages'][0]['images']))
            k=request_key(j);req(k not in bodies,'Duplicate request key');bodies[k]=b;jobs.append(j)
    # Model-major order minimizes model switching; checkpoint order is fixed.
    jobs.sort(key=lambda j:(list(p.MODELS).index(j['model']),j['sample_id'],j['checkpoint_id']))
    req(len(jobs)==len(bodies)==N and len(levels)==200 and len(docs)==53,'Reconstruction coverage mismatch')
    return p,i,ident,jobs,bodies

def protocol():
    return dict(status='locked_proposal_not_authorized',context_plan_manifest_sha256=PLAN_PIN,original_plan_script_sha256=PLAN_SCRIPT,identity_script_sha256=IDENT_SCRIPT,script_sha256=digest(__file__),max_diagnostic_calls=N,context_diagnostic_calls_authorized=0,model_calls=0,**ZERO,flags=FLAGS,options=dict(num_ctx=CTX,num_predict=RESERVE,temperature=0,seed=2026),endpoint='http://127.0.0.1:11434/api/chat',request_amendment='Only add top-level truncate=false and shift=false; original body hash independently reconstructed before deriving new hash. Use the same guards in scored request runner, subject to later lock.',api_source=['https://github.com/ollama/ollama/blob/v0.40.18/api/types.go','https://github.com/ollama/ollama/blob/v0.40.18/server/routes.go'],order='model-major, then sample_id and checkpoint_id; one request each; no retries',operational_rule='HTTP success, valid final response with stop or length, positive reported prompt count with conservative cached-count upper bound <=32256, valid eval count <=512, and /api/ps matching pinned model digest and context_length exactly 32768. Marker not a pass criterion. Missing telemetry is unresolved, not success. No absolute proof of truncation absence, image understanding, or future QA fit.',failure_rule='Any request attempt consumes a slot; write intent before network. Transport/server/API errors stop this run for review. Incomplete intent never retried. Non-error telemetry incompatibility recorded and run may continue. No changing context or request body.',scope='Nonreward diagnostic only; do not select a cohort from this output automatically.')

def lock(root):
    out=root/LOCK;req(not out.exists(),'Preserve existing diagnostic lock')
    p,i,ident,jobs,bodies=prepare(root);pr=protocol()
    summary=dict(status='worldmemarena_context_diagnostic_protocol_locked_authorization_pending',context_plan_manifest_sha256=PLAN_PIN,script_sha256=digest(__file__),candidate_checkpoints=82,candidate_components=52,planned_requests=N,original_hashes_verified=N,guarded_request_hashes=len({r['request_sha256'] for r in jobs}),request_flags=FLAGS,model_calls=0,context_diagnostic_calls_authorized=0,**ZERO)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        d=Path(td)/'receipt';d.mkdir()
        for k,v in {'summary.json':summary,'diagnostic_protocol.json':pr,'requests_private.json':jobs,'self_test.json':self_test()}.items():dump(d/k,v)
        dump(d/'manifest.json',{f.name:digest(f) for f in sorted(d.iterdir())});req(not out.exists(),'Lock exists');d.rename(out)
    return dict(summary,diagnostic_lock_manifest_sha256=digest(out/'manifest.json'))

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def local_api(path,body=None):
    req((path in ('/api/ps','/api/tags','/api/version') and body is None) or (path=='/api/chat' and isinstance(body,bytes)),'Forbidden endpoint')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    r=urllib.request.Request('http://127.0.0.1:11434'+path,data=body,headers={'Content-Type':'application/json'})
    with opener.open(r,timeout=1800 if body is not None else 60) as f:return f.read()

def matches_ps(ps,tag,digest_value):
    rows=[r for r in ps.get('models',[]) if r.get('name')==tag or r.get('model')==tag]
    if len(rows)!=1:return None
    r=rows[0];return dict(digest=r.get('digest'),context_length=r.get('context_length'),identity_matches=r.get('digest')==digest_value)

def classify(response,ps,tag,digest_value):
    msg=response.get('message') if isinstance(response.get('message'),dict) else {}
    content=msg.get('content');pc=response.get('prompt_eval_count');cached=response.get('prompt_eval_cached_count',0);ec=response.get('eval_count');reason=response.get('done_reason')
    good=lambda x:type(x) is int and x>=0
    upper=pc+cached if good(pc) and good(cached) else None
    reported=matches_ps(ps,tag,digest_value)
    checks=dict(response_model_matches=response.get('model')==tag,done=response.get('done') is True,valid_finish=reason in ('stop','length'),valid_prompt_count=good(pc) and pc>0,output_reserve_ok=upper is not None and 0<upper<=CTX-RESERVE,valid_eval_count=good(ec) and 0<ec<=RESERVE,reported_context_matches=bool(reported and reported['identity_matches'] and reported['context_length']==CTX),response_content_field=isinstance(content,str),no_error='error' not in response)
    return dict(operational_compatible=all(checks.values()),checks=checks,reported_model=reported,prompt_eval_count=pc,prompt_eval_cached_count=response.get('prompt_eval_cached_count'),conservative_prompt_count_upper=upper,eval_count=ec,done_reason=reason,marker_exact=isinstance(content,str) and content.strip()=='BAMO_CONTEXT_OK',output_sha256=sha(content.encode()) if isinstance(content,str) else None,output_bytes=len(content.encode()) if isinstance(content,str) else None,total_duration_ns=response.get('total_duration'),context_truncation_certified=False)

def exclusive_json(path,doc):
    # Creation is exclusive, and intent is fsynced before any POST. A partial
    # receipt after interruption is deliberately not treated as a retry permit.
    with path.open('xb') as f:f.write(canon(doc)+b'\n');f.flush();os.fsync(f.fileno())

def check_live(i,ident):
    req(i.api('/api/version').get('version')==VERSION,'Ollama version changed')
    live=i.get_models(i.api);old={r['tag']:r for r in ident['models']}
    for r in live:
        a={k:v for k,v in r.items() if k!='metadata_response_sha256'};b={k:v for k,v in old[r['tag']].items() if k!='metadata_response_sha256'}
        req(a==b,'Live model identity/configuration differs: '+r['tag'])
    return live

def run(root,pin,authorized):
    req(authorized==N,'Explicit --authorize-nonreward-calls 164 required')
    out=root/RUN;req(not out.exists(),'Run already exists; preserve journal and do not replay requests')
    p,i,ident,jobs,bodies=prepare(root);p.verify(root/LOCK,pin)
    req(read(root/LOCK/'diagnostic_protocol.json')==protocol(),'Diagnostic protocol or script changed')
    req(read(root/LOCK/'requests_private.json')==jobs,'Guarded request manifest mismatch')
    live=check_live(i,ident)
    out.mkdir();(out/'intents').mkdir();(out/'receipts').mkdir()
    exclusive_json(out/'authorization.json',dict(context_diagnostic_calls_authorized=N,reward_calls_authorized=0,diagnostic_lock_manifest_sha256=pin,script_sha256=digest(__file__),model_identity_manifest_sha256=p.PINS[p.IDENT],live_model_metadata=live,authorized_at_unix=time.time(),authorization='Explicit local CLI acknowledgement; one attempt per request.'))
    results=[];last=None;attempts=0;halt=None
    for n,j in enumerate(jobs,1):
        tag=j['model'];b=bodies[request_key(j)]
        if tag!=last:check_live(i,ident);last=tag
        # Recheck the tag before each actual POST; no redirects/proxies.
        tags=json.loads(local_api('/api/tags'))['models'];req(len([r for r in tags if (r.get('name')==tag or r.get('model')==tag) and r.get('digest')==p.MODELS[tag]])==1,'Model digest changed')
        req(sha(b)==j['request_sha256'],'Guarded bytes changed')
        stem=f'{n:04d}.json';exclusive_json(out/'intents'/stem,dict(index=n,**j));attempts+=1;start=time.monotonic()
        try:
            raw=local_api('/api/chat',b);response=json.loads(raw);req(isinstance(response,dict),'Invalid response')
            if 'error' in response:raise ValueError('API returned error')
            ps=json.loads(local_api('/api/ps'));result=classify(response,ps,tag,p.MODELS[tag]);result['response_sha256']=sha(raw)
        except Exception as exc:
            # Never include response body, model-generated text or exception message in exported journal.
            result=dict(operational_compatible=False,error_type=type(exc).__name__,http_status=getattr(exc,'code',None),context_truncation_certified=False)
            halt='request_or_telemetry_error_no_retry'
        rec=dict(index=n,**j,**result,elapsed_seconds=round(time.monotonic()-start,3));exclusive_json(out/'receipts'/stem,rec);results.append(rec)
        print(json.dumps(dict(completed=len(results),attempted=attempts,total=N,model=tag,operational_compatible=result['operational_compatible'],marker_exact=result.get('marker_exact'),prompt_eval_count=result.get('prompt_eval_count'),reported_context=result.get('reported_model'),error_type=result.get('error_type'))),flush=True)
        if halt:break
    if not halt:check_live(i,ident)
    by_model={tag:dict(attempted=sum(r['model']==tag for r in results),operational_compatible=sum(r['model']==tag and r['operational_compatible'] for r in results),marker_exact=sum(r['model']==tag and r.get('marker_exact') is True for r in results)) for tag in p.MODELS}
    pairs=collections.defaultdict(list);components={}
    for r in results:
        k=(r['sample_id'],r['checkpoint_id']);pairs[k].append(r);components[k]=r['component_id']
    ok=[k for k,rs in pairs.items() if len(rs)==2 and all(r['operational_compatible'] for r in rs)]
    summary=dict(status='worldmemarena_context_diagnostics_complete_review_pending' if not halt and len(results)==N else 'worldmemarena_context_diagnostics_halted_review_required',diagnostic_lock_manifest_sha256=pin,script_sha256=digest(__file__),context_diagnostic_calls_authorized=N,model_calls=attempts,diagnostic_attempts=attempts,receipts=len(results),unattempted=N-attempts,halt_reason=halt,by_model=by_model,both_models_operational_checkpoints=len(ok),both_models_operational_components=len({components[k] for k in ok}),context_truncation_certified=False,**ZERO)
    exclusive_json(out/'summary.json',summary)
    exclusive_json(out/'manifest.json',{f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='manifest.json'})
    return dict(summary,diagnostic_run_manifest_sha256=digest(out/'manifest.json'))

def self_test():
    b=dict(model='m',messages=[dict(role='user',images=['a','b'],content='fixture')],stream=False,think=False,options=dict(num_ctx=CTX,num_predict=RESERVE,temperature=0,seed=2026),keep_alive='5m')
    g=guarded(b);req({k:v for k,v in g.items() if k not in FLAGS}==b and sha(canon(g))!=sha(canon(b)),'Guard amendment mismatch')
    tag='m';h='a'*64;ps=dict(models=[dict(name=tag,digest=h,context_length=CTX)])
    r=dict(model=tag,done=True,done_reason='stop',prompt_eval_count=1500,eval_count=5,message=dict(content='BAMO_CONTEXT_OK'))
    req(classify(r,ps,tag,h)['operational_compatible'],'Valid response rejected')
    req(classify(dict(r,message=dict(content='other')),ps,tag,h)['operational_compatible'],'Marker improperly used for exclusion')
    req(not classify(dict(r,prompt_eval_count=32257),ps,tag,h)['operational_compatible'],'Reserve ignored')
    req(not classify(dict(r,prompt_eval_cached_count=32000),ps,tag,h)['operational_compatible'],'Cache count ignored')
    req(not classify(r,{'models':[]},tag,h)['operational_compatible'],'Missing telemetry accepted')
    req(not classify(r,dict(models=[dict(name=tag,digest=h,context_length=4096)]),tag,h)['operational_compatible'],'Wrong runtime context accepted')
    req(not classify(r,dict(models=[dict(name=tag,digest='b'*64,context_length=CTX)]),tag,h)['operational_compatible'],'Wrong runtime identity accepted')
    req(not classify(dict(r,done=False),ps,tag,h)['operational_compatible'],'Incomplete response accepted')
    req(not classify(dict(r,error='bad'),ps,tag,h)['operational_compatible'],'Error accepted')
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'intent.json';exclusive_json(f,{'attempt':1})
        try:exclusive_json(f,{'attempt':2})
        except FileExistsError:pass
        else:raise AssertionError('Attempt overwritten')
        req(read(f)=={'attempt':1},'Intent mutated')
    try:local_api('/api/generate',b'x')
    except ValueError:pass
    else:raise AssertionError('Forbidden endpoint accepted')
    return dict(status='worldmemarena_context_diagnostic_self_test_passed',guarded_request_hash_changes=True,marker_not_selection_gate=True,reserved_context_guard=True,cached_count_guard=True,runtime_context_identity_guard=True,missing_telemetry_rejected=True,completion_guard=True,exclusive_attempt_journal=True,forbidden_endpoint_blocked=True,model_calls=0,context_diagnostic_calls_authorized=0,**ZERO)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('action',choices=['self-test','lock','run']);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--diagnostic-manifest');a.add_argument('--authorize-nonreward-calls',type=int,default=0);x=a.parse_args();t=self_test()
    if x.action=='self-test':emit(t)
    elif x.action=='lock':req(x.authorize_nonreward_calls==0,'Lock does not authorize inference');emit(lock(x.root.resolve()))
    else:req(isinstance(x.diagnostic_manifest,str) and len(x.diagnostic_manifest)==64,'Provide exact diagnostic lock manifest hash');emit(run(x.root.resolve(),x.diagnostic_manifest,x.authorize_nonreward_calls))
if __name__=='__main__':main()
