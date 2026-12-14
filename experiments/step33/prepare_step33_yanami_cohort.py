#!/usr/bin/env python3
"""Step33B.6: one bounded, query-blind preflight and random component split.
New DSU adaptation, not official evaluation reproduction. No QA leaf values.
Lock -> explicitly authorized preflight/resume -> seal 20/40/40 if 100 fit.
Never repeat an intent, never pull a model, never substitute a model.
"""
from __future__ import annotations
import argparse, base64, collections, hashlib, importlib.util, json, os, random, re, sys, time, urllib.error, urllib.request
from pathlib import Path

BASE=Path('results/step33')
PLAN=BASE/'yanami_context_plan_v1'; INV=BASE/'yanami_history_inventory_v1'; INTAKE=BASE/'fresh_source_intake_v1'
PINS={PLAN:'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',INV:'77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91',INTAKE:'f5713a5741ffc52fc89f903e201c4aaafd04f4861c08ce0ba66d11ddb2300bee'}
LOCK=BASE/'yanami_context_preflight_lock_v1'; RUN=BASE/'yanami_context_preflight_run_v1'; COHORT=BASE/'yanami_cohort_lock_v1'
MODS={'context':('experiments/step33/prepare_step33_yanami_context.py','6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55'), 'history':('experiments/step33/prepare_step33_yanami_history.py','5c33b0b6a0b826d3dd266e95c2f333cdb391ffa2b184f10c6489a19778312338'), 'renderer':('experiments/step31/prepare_step31_context_plan_v3.py','00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'), 'identity':('experiments/step31/prepare_step31_model_identity_v2.py','d94960482d26b8c84f1c45ddfe124beea88ffcb627d172371bf81308affdd55e'), 'diag':('experiments/step31/prepare_step31_context_diagnostics.py','b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006')}
REPO='wsy-w1k/YANAMI_Bench'; REV='7ebf2b96517472bc16da0ad255b060873d21514c'
TAG='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
CTX=32768; RESERVE=512; MAX=120; TARGET=100; ORDER_SEED=2026121301; SPLIT_SEED=2026121302
EXTRA_HASH='6b1dbfc36e4b55333113fc90e60d9d05af4e472840d35d39e53125ce168096fe'; EXTRA_NAME='reference_image'
ZERO={'qa_question_values_read':0,'qa_answer_values_read':0,'reference_image_values_read':0,'reward_model_calls':0,'network_downloads':0,'context_truncation_certified':False,'official_qa_cutoff_verified':False,'official_qa_schema_bound':False,'calibration_test_exchangeability_established':False}

def req(c,m):
    if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(Path(p).read_bytes())
def emit(v):print(json.dumps(v,ensure_ascii=False,indent=2),flush=True)
def mod(root,k,fixture=False):
    rel,pin=MODS[k];p=root/rel
    if fixture and not p.is_file():p=Path(__file__).resolve().parent/Path(rel).name
    req(p.is_file() and not p.is_symlink() and digest(p)==pin,'script pin mismatch '+str(p))
    spec=importlib.util.spec_from_file_location('bamo33_'+k,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def schema_contract(schemas):
    # Inspect the sealed *shape report*, never any source QA values.
    req(sha(EXTRA_NAME.encode())==EXTRA_HASH,'extra field hash mismatch')
    n=extra=items=0;counts={}
    for sc,rows in schemas.items():
        c=e=0
        for r in rows:
            h=r['shape'];k=r['dialogues'];req(type(k) is int and k>0 and h['list_length']==4,'unexpected DSU shape')
            cc=ee=0
            for v in h['element_shapes']:
                d=v['shape']['dict'];x=v['count'];req(type(x) is int and x>0,'shape count')
                allowed={'question':'str','answer':'str','capability':'str'}
                if 'unknown_key_sha256:'+EXTRA_HASH in d:
                    allowed['unknown_key_sha256:'+EXTRA_HASH]='str';ee+=x
                req(d==allowed,'new QA shape requires review');cc+=x
            req(cc==4 and ee in (0,1),'unexpected additional field frequency');c+=k;e+=ee*k;items+=cc*k
        counts[sc]={'dialogues':c,'extra_reference_image_items':e};n+=c;extra+=e
    req(n==400 and items==1600 and extra==197 and len(counts)==4,'sealed schema population mismatch')
    return dict(dialogues=n,items=items,extra_field=EXTRA_NAME,extra_field_sha256=EXTRA_HASH,extra_field_items=extra,by_scenario=counts,interpretation='Unresolved: inspect DEVELOPMENT QA only after split. Do not treat as a query attachment or answer evidence until semantics are locked. Never use for allocation or sample selection.',schema_values_read=0)

def sample_order(rows,n=MAX,seed=ORDER_SEED):
    groups=collections.defaultdict(list);seen=set()
    for r in rows:
        g=(r['scenario'],r['sample_id']);req(g not in seen,'duplicate history row');seen.add(g)
        if r['offline_cost_eligible']:groups[r['component_id']].append(r)
    # Representative choice independent of evaluation outcomes and scenario weights.
    rank=lambda r: (sha(canon(['BAMO-STEP33-REP-v1',r['scenario'],r['sample_id']])),r['scenario'],r['sample_id'])
    reps=[min(groups[k],key=rank) for k in sorted(groups)]
    req(len(reps)>=n,'too few components');random.Random(seed).shuffle(reps)
    return reps[:n]

def split(accepted,seed=SPLIT_SEED):
    req(len(accepted)==TARGET and len({r['component_id'] for r in accepted})==TARGET,'split requires 100 distinct operational components')
    rs=sorted(accepted,key=lambda r:r['component_id']);random.Random(seed).shuffle(rs)
    return {s:[dict(x,split=s) for x in rs[a:b]] for s,a,b in [('development',0,20),('calibration',20,60),('test',60,100)]}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):return None

def api(path,body=None):
    req((path in ('/api/tags','/api/version','/api/ps') and body is None) or (path=='/api/show' and isinstance(body,bytes) and json.loads(body)=={'model':TAG}) or (path=='/api/chat' and isinstance(body,bytes) and json.loads(body).get('model')==TAG),'forbidden local endpoint/model')
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect());r=urllib.request.Request('http://127.0.0.1:11434'+path,data=body,headers={'Content-Type':'application/json'})
    with op.open(r,timeout=1800 if path=='/api/chat' else 60) as f:return f.read()

def tag_row():
    rows=[r for r in json.loads(api('/api/tags'))['models'] if r.get('name')==TAG or r.get('model')==TAG];req(len(rows)==1 and rows[0].get('digest')==DIGEST,'original Qwen3.5 digest missing/changed; no pull or substitution');return rows[0]

def params_normal(s):
    # Ollama may enumerate map keys in different orders; preserve every
    # value and the order within each repeated key (e.g. stop sequences).
    req(isinstance(s,str),'missing model parameters string');g=collections.defaultdict(list)
    for line in s.splitlines():
        if not line.strip():continue
        m=re.fullmatch(r'\s*([A-Za-z0-9_]+)\s+(.+?)\s*',line);req(m is not None,'unrecognized parameter line; do not normalize')
        g[m.group(1)].append(m.group(2))
    return dict(g)

def identity(i):
    version=json.loads(api('/api/version'))['version'];req(isinstance(version,str) and bool(version),'missing Ollama version')
    row=tag_row();show=json.loads(api('/api/show',canon({'model':TAG})));r=i.classify(TAG,row,show);tag_row()
    req(isinstance(show.get('template'),str),'missing template');req(isinstance(show.get('parameters'),str),'missing parameters');normal=params_normal(show['parameters']);r['normalized_parameters_sha256']=sha(canon(normal));r['ollama_version']=version
    # Preserve raw hashes as evidence, but equality ignores metadata JSON
    # ordering and raw parameter ordering after validated key grouping.
    return r

def stable_identity(r):return {k:v for k,v in r.items() if k not in ('metadata_response_sha256','parameters_sha256')}

def live_check(i,old):
    new=identity(i);req(stable_identity(new)==stable_identity(old),'locked runtime/model identity changed');return new

def guard_version_tag(old):
    req(json.loads(api('/api/version'))['version']==old['ollama_version'],'Ollama version changed');tag_row()

def exclusive(p,doc):
    with p.open('xb') as f:f.write(canon(doc));f.flush();os.fsync(f.fileno())

def seal(d):
    req(not (d/'manifest.json').exists(),'preserve sealed result');exclusive(d/'manifest.json',{p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file()});return digest(d/'manifest.json')

def inputs(root,ms):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');h=ms['history']
    for d,p in PINS.items():h.verify(root/d,p)
    s=read(root/PLAN/'summary.json');req(s['status']=='step33_yanami_offline_context_plan_complete_schema_review_pending' and s['offline_cost_eligible_histories']==374 and s['offline_cost_eligible_components']==370 and s['revision']==REV,'unexpected context plan')
    rows=read(root/PLAN/'context_plans_private.json');req(len(rows)==377 and sum(r['offline_cost_eligible'] for r in rows)==374 and len({r['component_id'] for r in rows if r['offline_cost_eligible']})==370,'plan coverage mismatch')
    return rows,schema_contract(read(root/PLAN/'qa_schema_shapes.json'))

def bodies(root,ms,reps):
    from huggingface_hub import hf_hub_download
    import PIL
    s=read(root/INV/'summary.json');req(PIL.__version__==s['pillow_version']=='13.0.0','Pillow version mismatch')
    c=ms['context'];r=ms['renderer'];fps=read(root/INV/'media_fingerprints_private.json');hs={(x['scenario'],x['sample_id']):x for x in read(root/INV/'histories_private.json')};cache={};out=[]
    for i,x in enumerate(reps,1):
        h=hs[(x['scenario'],x['sample_id'])];req(sha(canon(h['turns']))==h['history_sha256']==x['source_history_sha256'],'history mismatch')
        for p in x['history_image_paths']:
            if p not in cache:
                raw=Path(hf_hub_download(REPO,p,repo_type='dataset',revision=REV,local_files_only=True)).read_bytes();cache[p]=r.encode(raw,fps[p])
        req(c.plan_row(h|{'component_id':x['component_id']},cache,r)==x,'exact context plan reconstruction mismatch')
        hist,aliases=c.materialize(h);prompt,im=c.render(hist,aliases,cache,'M'*x['q'],c.DIAGNOSTIC)
        req(sha(prompt.encode())==x['diagnostic_prompt_sha256'] and [sha(b) for b in im]==x['diagnostic_attachment_hashes'],'diagnostic hash mismatch')
        b=canon(dict(model=TAG,messages=[dict(role='user',content=prompt,images=[base64.b64encode(v).decode('ascii') for v in im])],stream=False,think=False,truncate=False,shift=False,options=dict(num_ctx=CTX,num_predict=RESERVE,temperature=0,seed=2026),keep_alive='5m'))
        j={k:x[k] for k in ('scenario','sample_id','component_id','q','C_M','diagnostic_prompt_sha256','diagnostic_attachment_hashes')};j.update(index=i,request_sha256=sha(b));out.append((j,b))
    return out

def protocol(schema):return dict(protocol='BAMO-STEP33B6-YANAMI-v1',source_revision=REV,input_manifest_pins={str(k):v for k,v in PINS.items()},script_sha256=digest(__file__),primary_model=TAG,primary_digest=DIGEST,num_ctx=CTX,output_reserve=RESERVE,maximum_nonreward_calls=MAX,target_components=TARGET,order_seed=ORDER_SEED,split_seed=SPLIT_SEED,split_sizes={'development':20,'calibration':40,'test':40},selection='One fixed representative per exact-overlap component, random permutation of component reps, first 120 planned; first 100 operational successes in that order. No stratification, no QA fields, no marker/answer criterion. Random split of accepted 100 with separate fixed seed. No replacement after split.',schema=schema,context_rule='Reuse Step31 runtime classification (positive token counts, reserve, matching model digest and actual context 32768, stop/length); marker diagnostic only. All-M preflight does not certify every future allocation or QA input. Transport failure consumes its slot and halts current invocation; resume continues with next slot. Interrupted intent becomes failure, never retried.',scope='End-of-record GT dialogue DSU adaptation pending development-only QA semantic review; not multi-session or official evaluator reproduction. One generator initially. No reward authorization. Exchangeability conditional on design and later frozen predictor/proposals; not empirically established.',**ZERO)

def lock(root,ms):
    rows,schema=inputs(root,ms);d=root/LOCK;req(not d.exists(),'existing lock; do not overwrite');reps=sample_order(rows);bs=bodies(root,ms,reps);live=identity(ms['identity']);d.mkdir(parents=True)
    exclusive(d/'protocol.json',protocol(schema));exclusive(d/'identity.json',live);exclusive(d/'requests_private.json',[j for j,_ in bs]);exclusive(d/'self_test.json',self_test(ms));s=dict(status='step33_yanami_preflight_locked_authorization_pending',planned_requests=MAX,target_components=TARGET,pool_components=370,model=TAG,ollama_version=live['ollama_version'],qa_schema= schema,model_calls=0,cohort_selected=0,**ZERO);exclusive(d/'summary.json',s);pin=seal(d);emit(s|{'preflight_lock_manifest_sha256':pin})

def settled(d,j):
    k=f"{j['index']:04d}.json";a=d/'intents'/k;b=d/'receipts'/k
    if not a.exists():req(not b.exists(),'receipt without intent');return None
    req(read(a)==j,'intent mismatch')
    if not b.exists():
        # Prior attempt may have completed remotely: fail closed, no replay.
        exclusive(b,dict(**j,operational_compatible=False,error_type='interrupted_intent_no_retry',context_truncation_certified=False))
    v=read(b);req(all(v.get(k)==x for k,x in j.items()) and type(v.get('operational_compatible')) is bool,'receipt mismatch');return v

def run(root,ms,pin,authorized,resume):
    req(authorized==MAX,'explicit --authorize-nonreward-calls 120 required');rows,schema=inputs(root,ms);ms['history'].verify(root/LOCK,pin);req(read(root/LOCK/'protocol.json')==protocol(schema),'locked protocol changed');old=read(root/LOCK/'identity.json');bs=bodies(root,ms,sample_order(rows));jobs=[j for j,_ in bs];req(jobs==read(root/LOCK/'requests_private.json'),'request plan changed');live=live_check(ms['identity'],old);d=root/RUN
    auth=dict(script_sha256=digest(__file__),lock_manifest_sha256=pin,authorized_nonreward_calls=MAX,reward_calls_authorized=0,model=TAG,initial_identity=old)
    if resume:
        req(d.is_dir() and not (d/'manifest.json').exists() and read(d/'authorization.json')==auth,'resume requires matching unsealed run')
    else:
        req(not d.exists(),'run exists; use resume, never rerun');d.mkdir();(d/'intents').mkdir();(d/'receipts').mkdir();exclusive(d/'authorization.json',auth)
    rec=[];halt=None
    # Only a contiguous prefix of intended jobs can exist; refuse unknown members.
    valid={f"{j['index']:04d}.json" for j in jobs};ints={p.name for p in (d/'intents').iterdir()};receipts={p.name for p in (d/'receipts').iterdir()};req(ints<=valid and receipts<=ints and ints=={f'{i:04d}.json' for i in range(1,len(ints)+1)},'journal prefix invalid')
    for j,b in bs:
        v=settled(d,j)
        if v is not None:rec.append(v);continue
        if sum(x['operational_compatible'] for x in rec)>=TARGET:break
        guard_version_tag(old);req(sha(b)==j['request_sha256'],'request bytes changed');k=f"{j['index']:04d}.json";exclusive(d/'intents'/k,j);start=time.monotonic()
        try:
            raw=api('/api/chat',b);resp=json.loads(raw);req(isinstance(resp,dict) and 'error' not in resp,'API response error');ps=json.loads(api('/api/ps'));v=ms['diag'].classify(resp,ps,TAG,DIGEST);v['response_sha256']=sha(raw)
        except Exception as e:
            v=dict(operational_compatible=False,error_type=type(e).__name__,http_status=getattr(e,'code',None),context_truncation_certified=False);halt='request_or_telemetry_error_consumed_slot_resume_next'
        v=dict(**j,**v,elapsed_seconds=round(time.monotonic()-start,3));exclusive(d/'receipts'/k,v);rec.append(v)
        print(json.dumps(dict(attempts=len(rec),compatible=sum(x['operational_compatible'] for x in rec),target=TARGET,max_calls=MAX,prompt_eval_count=v.get('prompt_eval_count'),marker_exact=v.get('marker_exact'),error_type=v.get('error_type'))),flush=True)
        if halt:break
    ok=[x for x in rec if x['operational_compatible']];req(len(ok)<=TARGET,'more accepted than planned');s=dict(status='step33_yanami_preflight_interrupted_resume_pending' if halt else 'step33_yanami_preflight_complete_split_pending' if len(ok)==TARGET else 'step33_yanami_preflight_insufficient_compatible_components',preflight_lock_manifest_sha256=pin,script_sha256=digest(__file__),attempted=len(rec),compatible=len(ok),operational_failures=len(rec)-len(ok),unattempted=MAX-len(rec),marker_exact=sum(x.get('marker_exact') is True for x in rec),model_calls=len(rec),halt_reason=halt,cohort_selected=0,**ZERO)
    if halt:emit(s);return
    live_check(ms['identity'],old);exclusive(d/'summary.json',s);rp=seal(d);emit(s|{'preflight_run_manifest_sha256':rp})

def finalize(root,ms,pin,run_pin):
    rows,schema=inputs(root,ms);h=ms['history'];h.verify(root/LOCK,pin);h.verify(root/RUN,run_pin);req(read(root/LOCK/'protocol.json')==protocol(schema),'protocol mismatch');r=read(root/RUN/'summary.json');req(r['status']=='step33_yanami_preflight_complete_split_pending' and r['compatible']==TARGET and r['preflight_lock_manifest_sha256']==pin and r['script_sha256']==digest(__file__),'preflight not completed')
    jobs=read(root/LOCK/'requests_private.json');d=root/RUN;auth=read(d/'authorization.json');req(auth['lock_manifest_sha256']==pin and auth['authorized_nonreward_calls']==MAX,'authorization mismatch');rec=[]
    for j in jobs[:r['attempted']]:
        k=f"{j['index']:04d}.json";req((d/'intents'/k).is_file() and (d/'receipts'/k).is_file() and read(d/'intents'/k)==j,'missing/mismatched attempt');v=read(d/'receipts'/k);req(all(v.get(k)==x for k,x in j.items()) and type(v['operational_compatible']) is bool,'bad receipt');rec.append(v)
    req(len(list((d/'intents').iterdir()))==len(rec)==len(list((d/'receipts').iterdir())) and rec[-1]['operational_compatible'],'attempt count mismatch');ok=[x for x in rec if x['operational_compatible']];req(len(ok)==TARGET,'not enough compatible components')
    selected=split([{k:x[k] for k in ('scenario','sample_id','component_id','q','index','request_sha256')} for x in ok]);c=root/COHORT;req(not c.exists(),'preserve original split');c.mkdir();exclusive(c/'splits_private.json',selected);exclusive(c/'protocol.json',dict(preflight_lock_manifest_sha256=pin,preflight_run_manifest_sha256=run_pin,split_seed=SPLIT_SEED,rule='No post-split replacement. Development questions may be inspected after this lock to settle reference_image, cutoff, task binding and score protocol. Calibration/test question/answer contents must remain outside development/selection; all four planned questions, invalid/ambiguous slots retained as unknown, no outcome-based removal. Final algorithm and predictor frozen before calibration. No test access before calibration lock.',**ZERO));s=dict(status='step33_yanami_cohort_locked_development_protocol_pending',cohort_selected=100,split_sizes={k:len(v) for k,v in selected.items()},split_scenarios={k:dict(collections.Counter(x['scenario'] for x in v)) for k,v in selected.items()},split_image_counts={k:dict(collections.Counter(str(x['q']) for x in v)) for k,v in selected.items()},preflight_attempts=r['attempted'],preflight_lock_manifest_sha256=pin,preflight_run_manifest_sha256=run_pin,model_calls=0,**ZERO);exclusive(c/'summary.json',s);emit(s|{'cohort_manifest_sha256':seal(c)})

def self_test(ms):
    # Synthetic tests exercise the actual schema contract, ordering/split,
    # normalization, prior renderer's diagnostic classifier, and journal.
    import tempfile
    base={'question':'str','answer':'str','capability':'str'};a={'shape':{'dict':base},'count':4};b={'shape':{'dict':base},'count':3};e={'shape':{'dict':base|{'unknown_key_sha256:'+EXTRA_HASH:'str'}},'count':1}
    f=lambda n,z:{'shape':{'list_length':4,'element_shapes':z},'dialogues':n}
    sc={'Image Editing':[f(97,[b,e]),f(3,[a])],'Multi-Image Fusion':[f(100,[b,e])],'Visual Reasoning':[f(100,[a])],'World Modeling':[f(100,[a])]};req(schema_contract(sc)['extra_field_items']==197,'extra field schema failed')
    rows=[dict(scenario='fixture',sample_id=str(i),component_id=str(i//2),offline_cost_eligible=True) for i in range(300)];r=sample_order(rows);req(len(r)==MAX==len({x['component_id'] for x in r}) and r==sample_order(list(reversed(rows))),'non-deterministic component order');sp=split(r[:TARGET]);req([len(v) for v in sp.values()]==[20,40,40] and len({x['component_id'] for v in sp.values() for x in v})==100,'split overlap')
    req(params_normal('stop a\nseed 2\nstop b')==params_normal('seed 2\nstop a\nstop b') and params_normal('stop a\nstop b')!=params_normal('stop b\nstop a'),'parameter ordering guard')
    p=dict(model=TAG,done=True,done_reason='stop',prompt_eval_count=1200,eval_count=4,message={'content':'different marker'});ps={'models':[{'name':TAG,'digest':DIGEST,'context_length':CTX}]};req(ms['diag'].classify(p,ps,TAG,DIGEST)['operational_compatible'] and not ms['diag'].classify(p|{'prompt_eval_count':CTX},ps,TAG,DIGEST)['operational_compatible'],'context classifier mismatch')
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);(d/'intents').mkdir();(d/'receipts').mkdir();j={'index':1,'request_sha256':'x'};req(settled(d,j) is None,'unattempted mistaken');exclusive(d/'intents'/'0001.json',j);v=settled(d,j);req(v['error_type']=='interrupted_intent_no_retry' and settled(d,j)==v,'interrupted intent replayed')
    return dict(status='step33_yanami_cohort_self_test_passed',reference_image_key_hash_verified=True,schema_only_counts_verified=True,component_order_invariant=True,disjoint_20_40_40_split=True,parameter_order_normalization=True,runtime_context_guard=True,marker_not_selection_gate=True,interrupted_intent_no_retry=True,model_calls=0,**ZERO)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('action',choices=['self-test','lock','run','resume','finalize']);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--preflight-manifest');a.add_argument('--run-manifest');a.add_argument('--authorize-nonreward-calls',type=int,default=0);x=a.parse_args();root=x.root.resolve();ms={k:mod(root,k,x.action=='self-test') for k in MODS};t=self_test(ms)
    if x.action=='self-test':emit(t);return
    if x.action=='lock':req(x.authorize_nonreward_calls==0,'lock must not authorize inference');lock(root,ms);return
    req(isinstance(x.preflight_manifest,str) and re.fullmatch('[a-f0-9]{64}',x.preflight_manifest),'exact preflight manifest required')
    if x.action=='finalize':req(x.authorize_nonreward_calls==0 and isinstance(x.run_manifest,str) and re.fullmatch('[a-f0-9]{64}',x.run_manifest),'exact run manifest required, no inference authorization');finalize(root,ms,x.preflight_manifest,x.run_manifest)
    else:run(root,ms,x.preflight_manifest,x.authorize_nonreward_calls,x.action=='resume')
if __name__=='__main__':main()
