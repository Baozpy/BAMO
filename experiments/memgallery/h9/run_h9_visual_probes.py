#!/usr/bin/env python3
"""H9c: execute locked original-image-only generation and export semantic review.
No reward calls, target QA reads, substitutions, or retries.
"""
import argparse, collections, hashlib, importlib.util, io, json, re, tempfile, time, zipfile
from pathlib import Path
from PIL import Image

PROTOCOL='bamo-h9-visual-probes-v1'
POOL_SHA='bb95aa36981eb8150645cda55a20abf69abbc02c5c8bcd471bef2956d4ce6766'
MANIFEST_SHA='684bff546b862e4c44c8886cb156f2263a3486868bb35acad3242ecaca494842'
POOL_SCRIPT_SHA='fa0cd5323ea3c4d1ba8032dd709f1e9b3d23d820b4270dc25a468efdd5c445b4'
RUNNER_SHA='f8033f9701d40e96cc34c87d948ef113446e49efbe0f13c3c01a3c07f3e90245'
CONTRACT_SHA='759e28eaa6ef63c37fdf1f446a4f669979c3bcd1dd1ad2a443b73748335fa004'
REQUESTS_SHA='d51701316c7847f107640a72dc5777399de40a13d6bb83b766806a683f22d2af'
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
OPTIONS=dict(temperature=0,seed=2026,num_ctx=16384,num_predict=4096)
ORDER=[f'h9ep{e:02d}__i{i:03d}' for e,m in enumerate((2,3,2,2,2),1) for i in range(1,m+1)]
SLOTS=['p01','p02']; FIELDS={'status','question','reference_answer','scoring_key','visual_detail'}
TERMINAL={'completed','invalid_response','context_flagged','transport_error','interrupted'}
CRITERIA=['question_valid','answer_correct','scoring_key_valid','image_sufficient','distinct_proposition']
DIAGNOSTICS=['text_alone_sufficient','other_images_plus_text_sufficient']
REVIEW_RULES={
 'question_valid':'Standalone, clear referent, no answer or synonym leakage, no external knowledge required.',
 'answer_correct':'Reference answer is correct and adequately supported by the designated original image.',
 'scoring_key_valid':'Keys are essential, nonredundant where possible, and consistent with the answer; no unsupported specificity.',
 'image_sufficient':'Designated original image alone is sufficient to answer the question.',
 'distinct_proposition':'Compare all accepted candidates within the episode. For duplicate propositions retain at most one independently valid representative (lowest review_id); mark other duplicates no. Different wording is not a new proposition.',
 'text_alone_sufficient':'Diagnostic only: full historical user/assistant text without pixels supplies the answer, not merely a generic clue.',
 'other_images_plus_text_sufficient':'Diagnostic only: full historical text and all other original images, excluding the designated image, supply the answer.',
 'primary_gate':'All five semantic criteria yes, both redundancy diagnostics no. Uncertain is not accepted. No replacement. Report all rejects and zero-probe episodes. Do not use L/M images, allocation rewards, or target QAs for this decision.',
 'rubric':'For passing probes propose two fixed binary criteria (core identification and precision/detail when supported; nested precision implies core). If no meaningful separate detail, both may test the same atomic fact. Each contributes 0.5. Record rubric_type atomic or content; no added ungrounded facts.'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(p.read_bytes())
def loadmod(name,path,expected):
    require(digest(path)==expected,f'Script hash mismatch: {path}')
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def setup(helper=None):
    global P,H
    here=Path(__file__).resolve().parent
    P=loadmod('h9pool',here/'prepare_h9_quality_pool.py',POOL_SCRIPT_SHA)
    H=loadmod('h8runner',(helper or here.parent/'h8')/'run_h8_probe_generation.py',RUNNER_SHA)
    require(P.MODEL==H.MODEL==MODEL and P.DIGEST==H.DIGEST==DIGEST and P.GEN_OPTIONS==H.OPTIONS==OPTIONS,'Model contract mismatch')

def load_pool(pool):
    s,m=H.locked_tree(pool,POOL_SHA,MANIFEST_SHA,130)
    require(s['protocol']==P.PROTOCOL and s['status']=='h9_quality_pool_and_generation_inputs_locked','Pool status')
    require(s['script_sha256']==POOL_SCRIPT_SHA and s['model_calls']==s['target_qa_fields_used']==s['validation_test_dialogue_files_opened']==0,'Source scope mismatch')
    require(s['totals']==dict(allocations=63,equal_payload_quality_pairs=0,images=11,max_common_calibration_cells=66,max_reward_cells=306,requested_probes=22,rounds=64),'Pool totals mismatch')
    require(m['generation_requests.json']==s['generation_requests_sha256']==REQUESTS_SHA and m['generation_contract.json']==s['generation_contract_sha256']==CONTRACT_SHA,'Generation locks mismatch')
    contract=H.load(pool/'generation_contract.json')
    require(contract['model']==MODEL and contract['model_digest']==DIGEST and contract['options']==OPTIONS and contract['prompt']==P.PROMPT and contract['schema']==P.schema() and contract['attempts_per_image']==1 and contract['retries']==contract['replacement']==0,'Generation contract changed')
    requests=H.load(pool/'generation_requests.json');require([r['request_id'] for r in requests]==ORDER,'Request inventory/order mismatch')
    for r in requests:
        ep,iid=r['request_id'].split('__');require(r['episode_alias']==ep and r['image_id']==iid and r['slots']==SLOTS,'Request identity mismatch')
        history=H.load(pool/ep/'history.json'); im=next(i for i in history['images'] if i['image_id']==iid)
        require(r['asset']==ep+'/'+im['asset'] and r['original_sha256']==im['sha256']==m[r['asset']],'Original asset mismatch')
        payload(pool,r)
    return requests

def payload(pool,r):
    raw=(pool/r['asset']).read_bytes();require(sha(raw)==r['original_sha256'],'Original image changed')
    body=P.generation_body(raw);require(sha(H.canonical(body))==r['request_body_sha256'],'Request body hash mismatch')
    return body

def norm(s):return ' '.join(s.casefold().split())
def contains_phrase(text,key):
    return re.search(r'(?<!\w)'+re.escape(norm(key))+r'(?!\w)',norm(text)) is not None

def missing(reason):return [dict(slot=k,status='unavailable',reason=reason) for k in SLOTS]
def inspect(text):
    try:
        p=H.parse(text);require(isinstance(p,dict) and set(p)==set(SLOTS),'Expected p01/p02 exactly')
    except (ValueError,TypeError):return missing('invalid JSON or slot inventory'),False
    rows=[];seen=set()
    for slot in SLOTS:
        x=p[slot];row=dict(slot=slot,status='structural_reject',proposal=x)
        try:
            require(isinstance(x,dict) and set(x)==FIELDS,'wrong slot fields')
            require(all(isinstance(x[k],str) for k in ('status','question','reference_answer','visual_detail')),'wrong string fields')
            keys=x['scoring_key'];require(isinstance(keys,list) and all(isinstance(k,str) for k in keys),'wrong key type')
            q,ref,detail=(x[k] for k in ('question','reference_answer','visual_detail'))
            if x['status']=='ABSTAIN':
                require(not q and not ref and not detail and not keys,'nonempty abstention');row['status']='abstain'
            else:
                require(x['status']=='OK','unknown slot status')
                require(all(v.strip() for v in (q,ref,detail)),'empty required text')
                require(1<=len(keys)<=4 and all(k.strip() for k in keys),'invalid key count')
                require(len(set(map(norm,keys)))==len(keys),'duplicate scoring keys')
                require(all(norm(k) in norm(ref) for k in keys),'key not present in reference')
                require(not any(contains_phrase(q,k) for k in keys),'key leaked in question')
                require(norm(q) not in seen,'exact duplicate question in call');seen.add(norm(q))
                row['status']='structural_accept'
        except ValueError as exc:row['reason']=str(exc)
        rows.append(row)
    return rows,True

def response(raw):
    try:
        z=H.parse(raw);require(z['model']==MODEL and z['done'] is True and isinstance(z['message']['content'],str),'server response contract')
        p,g=z.get('prompt_eval_count'),z.get('eval_count');reason=z.get('done_reason');flags=[]
        if type(p) is not int or p<=0:flags.append('invalid_prompt_count')
        if type(g) is not int or g<=0:flags.append('invalid_generation_count')
        if type(p) is int and p>=12288:flags.append('prompt_near_reserved_context')
        if type(g) is int and g>=4096:flags.append('generation_at_limit')
        if type(p) is int and type(g) is int and p+g>=16384:flags.append('reported_context_at_limit')
        if reason!='stop':flags.append('non_stop_done_reason')
        rows,ok=inspect(z['message']['content'])
        if flags:
            for r in rows:r.update(pre_context_status=r['status'],status='context_flagged',reason=';'.join(flags))
        return dict(status='context_flagged' if flags else 'completed' if ok else 'invalid_response',slots=rows,flags=flags,prompt_tokens=p if type(p) is int and p>=0 else None,generated_tokens=g if type(g) is int and g>=0 else None,done_reason=reason)
    except (ValueError,TypeError,KeyError,AttributeError) as exc:return dict(status='invalid_response',slots=missing(str(exc)),error=str(exc))

def fresh(requests):
    return dict(protocol=PROTOCOL,script_sha256=digest(Path(__file__)),pool_summary_sha256=POOL_SHA,requests_sha256=REQUESTS_SHA,order=[r['request_id'] for r in requests],calls={r['request_id']:dict(status='queued') for r in requests})

def state(out,requests,create=False):
    p=out/'state.json';base=fresh(requests)
    if not p.exists():
        require(create,'No generation state; run infer first')
        require(not any(f.name!='.lock' for f in out.iterdir()),'Nonempty output without state; preserve it');H.dump(p,base);return base
    s=H.load(p);require({k:v for k,v in s.items() if k!='calls'}=={k:v for k,v in base.items() if k!='calls'} and set(s['calls'])==set(base['calls']),'State lock mismatch')
    for r in requests:
        key=r['request_id'];x=s['calls'][key];f=out/'raw'/(key+'.json');st=x['status'];require(st in TERMINAL|{'queued','started'},'Unknown state')
        if st=='queued':require(x=={'status':'queued'} and not f.exists(),'Unexpected queued state');continue
        require(x['request_body_sha256']==r['request_body_sha256'] and x['model_digest']==DIGEST,'Attempt lock mismatch')
        if st in TERMINAL:require([z['slot'] for z in x['slots']]==SLOTS,'Slot ledger mismatch')
        if x.get('raw_sha256'):
            require(digest(f)==x['raw_sha256'],'Raw hash mismatch')
            if st!='interrupted':require(all(x.get(k)==v for k,v in response(f.read_bytes()).items()),'Parsed response/state mismatch')
        elif st in {'completed','invalid_response','context_flagged'}:raise ValueError('Missing raw response')
        elif st!='started':require(not f.exists(),'Untracked raw response')
    expected_raw={k+'.json' for k,x in s['calls'].items() if x.get('raw_sha256') or x['status']=='started' and (out/'raw'/(k+'.json')).exists()}
    actual_raw={p.name for p in (out/'raw').glob('*.json')};require(actual_raw==expected_raw,'Raw inventory mismatch')
    return s

def report(out,s):
    slots=[]
    for key in s['order']:
        ep,iid=key.split('__')
        for x in s['calls'][key].get('slots',[]):slots.append(dict(request_id=key,episode_alias=ep,image_id=iid,probe_id=key+'__'+x['slot'],**x))
    accepted=[x for x in slots if x['status']=='structural_accept'];calls=list(s['calls'].values());done=all(x['status'] in TERMINAL for x in calls)
    H.dump(out/'slot_records.json',slots);H.dump(out/'probes.json',accepted)
    by={ep:dict(requested=2*sum(k.startswith(ep+'__') for k in s['order']),status=dict(collections.Counter(x['status'] for x in slots if x['episode_alias']==ep))) for ep in sorted({k.split('__')[0] for k in s['order']})}
    attempted=[x for x in calls if x['status']!='queued'];cost={k:dict(known_sum=sum(x[k] for x in attempted if x.get(k) is not None),missing=sum(x.get(k) is None for x in attempted)) for k in ('prompt_tokens','generated_tokens','seconds')}
    summary=dict(protocol=PROTOCOL,status='generation_finished_semantic_review_pending' if done else 'generation_incomplete',pool_summary_sha256=POOL_SHA,requests_sha256=REQUESTS_SHA,script_sha256=s['script_sha256'],planned_calls=len(calls),attempted_calls=len(attempted),requested_slots=2*len(calls),recorded_slots=len(slots),structural_accepted=len(accepted),call_status=dict(collections.Counter(x['status'] for x in calls)),slot_status=dict(collections.Counter(x['status'] for x in slots)),by_episode=by,cost=cost,context_flagged_calls=sum(bool(x.get('flags')) for x in calls),context_certified=False,semantic_review_complete=False,reward_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,output_hashes={k:digest(out/k) for k in ('state.json','slot_records.json','probes.json')})
    H.dump(out/'summary.json',summary);return summary

def run(out,pool,requests,limit,url,resume=False,model_check=None,request=None):
    model_check=model_check or H.check_model;request=request or H.http
    with H.mutex(out):
        s=state(out,requests,True);interrupted=False
        for key,x in s['calls'].items():
            if x['status']=='started':
                f=out/'raw'/(key+'.json');x.update(status='interrupted',slots=missing('durable start survived; no retry'),seconds=None)
                if f.exists():x['raw_sha256']=digest(f)
                interrupted=True;H.dump(out/'state.json',s)
        report(out,s)
        if (interrupted or any(x['status'] in TERMINAL-{'completed'} for x in s['calls'].values())) and not resume:
            print('Prior anomaly: inspect state; use --resume-after-anomaly to run queued requests only.');return report(out,s)
        n=0
        for r in requests:
            key=r['request_id'];x=s['calls'][key]
            if x['status']!='queued':continue
            if n>=limit:break
            body=payload(pool,r);model_check(url)
            x.update(status='started',request_body_sha256=r['request_body_sha256'],model_digest=DIGEST);H.dump(out/'state.json',s);n+=1;t=time.monotonic()
            try:raw=request(url,'/api/chat',body,900)
            except Exception as exc:x.update(status='transport_error',error=repr(exc),slots=missing('transport failure; no retry'))
            else:
                H.atomic_bytes(out/'raw'/(key+'.json'),raw);x['raw_sha256']=sha(raw);x.update(response(raw))
            x['seconds']=round(time.monotonic()-t,6);H.dump(out/'state.json',s);report(out,s)
            print(f'{key}: {x["status"]}, {sum(z["status"]=="structural_accept" for z in x["slots"])}/2 accepted',flush=True)
            if x['status']!='completed':break
        return report(out,s)

def export(out,pool,requests,dest):
    with H.mutex(out):
        s=state(out,requests);summary=report(out,s);require(summary['status']=='generation_finished_semantic_review_pending','Generation not terminal')
        accepted=H.load(out/'probes.json');ordered=sorted(accepted,key=lambda x:sha(('BAMO-H9-blind-v1|'+x['probe_id']).encode()))
        rows=[];mapping={};assets={};histories=[]
        for ep in sorted({r['episode_alias'] for r in requests}):
            h=H.load(pool/ep/'history.json');ims=[]
            for im in h['images']:
                name=f'images/{ep}/{Path(im["asset"]).name}';raw=(pool/ep/im['asset']).read_bytes();require(sha(raw)==im['sha256'],'Image hash mismatch');assets[name]=raw
                ims.append(dict(image_id=im['image_id'],asset=name,sha256=im['sha256'],round_ids=im['round_ids']))
            histories.append(dict(episode_alias=ep,rounds=h['rounds'],images=ims))
        for j,x in enumerate(ordered,1):
            rid=f'B{j:03d}';p=x['proposal'];mapping[rid]=x['probe_id'];rows.append(dict(review_id=rid,episode_alias=x['episode_alias'],image_id=x['image_id'],question=p['question'],reference_answer=p['reference_answer'],scoring_key=p['scoring_key'],visual_detail=p['visual_detail']))
        packet=dict(protocol=PROTOCOL,review_protocol='bamo-h9-visual-semantic-review-v1',criteria=CRITERIA,diagnostics=DIAGNOSTICS,rules=REVIEW_RULES,episodes=histories,candidates=rows,requested_slots=summary['requested_slots'],structural_accepted=len(rows))
        packet['packet_id']=sha(H.canonical(packet));H.dump(out/'review_packet.json',packet);H.dump(out/'review_mapping_private.json',dict(packet_id=packet['packet_id'],generation_state_sha256=digest(out/'state.json'),mapping=mapping))
        files={'review_packet.json':(out/'review_packet.json').read_bytes(),**assets};files['manifest.json']=(json.dumps({k:sha(v) for k,v in sorted(files.items())},sort_keys=True,indent=2)+'\n').encode()
        dest.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name,raw in sorted(files.items()):z.writestr(name,raw)
        return dict(packet_id=packet['packet_id'],review_candidates=len(rows),images=len(assets),archive=str(dest),archive_sha256=digest(dest),model_calls=0)

def self_test():
    with tempfile.TemporaryDirectory() as d:
        pool=Path(d)/'pool';pool.mkdir();out=Path(d)/'out';requests=[]
        for key in ORDER:
            ep,iid=key.split('__');folder=pool/ep;folder.mkdir(exist_ok=True);f=folder/(iid+'.png');b=io.BytesIO();Image.new('RGB',(640,480),(20,40,60)).save(b,format='PNG');raw=b.getvalue();f.write_bytes(raw)
            requests.append(dict(request_id=key,episode_alias=ep,image_id=iid,asset=f.relative_to(pool).as_posix(),original_sha256=sha(raw),request_body_sha256=sha(H.canonical(P.generation_body(raw))),slots=SLOTS))
        for ep in sorted({r['episode_alias'] for r in requests}):
            H.dump(pool/ep/'history.json',dict(rounds=[dict(round_id='r001',user='synthetic user',assistant='synthetic answer',image_ids=[])],images=[dict(image_id=r['image_id'],asset=Path(r['asset']).name,sha256=r['original_sha256'],round_ids=['r001']) for r in requests if r['episode_alias']==ep]))
        good=dict(status='OK',question='What is the dominant color?',reference_answer='blue',scoring_key=['blue'],visual_detail='center')
        abstain=dict(status='ABSTAIN',question='',reference_answer='',scoring_key=[],visual_detail='')
        result=dict(model=MODEL,done=True,done_reason='stop',prompt_eval_count=1000,eval_count=200,message=dict(content=json.dumps(dict(p01=good,p02=abstain))))
        assert inspect(result['message']['content'])[0][0]['status']=='structural_accept'
        assert inspect(json.dumps(dict(p01={**good,'question':'Is it blue?'},p02=abstain)))[0][0]['status']=='structural_reject'
        assert response(H.canonical({**result,'done_reason':'length'}))['status']=='context_flagged'
        calls=[]
        def mock(url,path,body,timeout):
            calls.append(sha(H.canonical(body)));return H.canonical(result)
        run(out,pool,requests,4,'mock',model_check=lambda _:None,request=mock)
        run(out,pool,requests,11,'mock',model_check=lambda _:None,request=mock)
        summary=run(out,pool,requests,11,'mock',model_check=lambda _:None,request=mock)
        assert len(calls)==11 and summary['structural_accepted']==11 and summary['slot_status']=={'structural_accept':11,'abstain':11}
        dest=Path(d)/'review.zip';e=export(out,pool,requests,dest);assert e['review_candidates']==11 and e['images']==11
        with zipfile.ZipFile(dest) as z:
            m=json.loads(z.read('manifest.json'));assert set(m)==set(z.namelist())-{'manifest.json'} and all(sha(z.read(k))==v for k,v in m.items());p=json.loads(z.read('review_packet.json'));pid=p.pop('packet_id');assert sha(H.canonical(p))==pid
        raw=out/'raw'/(ORDER[0]+'.json');raw.write_bytes(b'tamper')
        try:state(out,requests)
        except ValueError:pass
        else:raise AssertionError('Tamper accepted')
        failout=Path(d)/'fail';failed=[]
        def fail(*args):failed.append(1);raise OSError('mock failure')
        run(failout,pool,requests,11,'mock',model_check=lambda _:None,request=fail);run(failout,pool,requests,11,'mock',model_check=lambda _:None,request=fail);assert len(failed)==1
        s=run(failout,pool,requests,11,'mock',resume=True,model_check=lambda _:None,request=mock);assert s['call_status']=={'transport_error':1,'completed':10} and len(calls)==21
    print('H9c self-test passed: 11 mock calls, restart/no repeats, abstain/leak/context guards, review ZIP/hash, tamper detection, fail-stop/queued-only resume. No real inference.')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['self-test','plan','check','infer','status','export']);a.add_argument('--root',type=Path,default=Path('.'));a.add_argument('--helper-dir',type=Path);a.add_argument('--limit',type=int,default=11);a.add_argument('--resume-after-anomaly',action='store_true');a.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h9_visual_semantic_review_v1.zip');args=a.parse_args();setup(args.helper_dir)
    if args.command=='self-test':self_test();return
    pool=args.root/'results/memgallery/h9_quality_pool_v1';out=args.root/'results/memgallery/h9_visual_probes_v1';requests=load_pool(pool);url='http://127.0.0.1:11434';require(1<=args.limit<=11,'Invalid limit')
    if args.command=='plan':r=dict(pool_summary_sha256=POOL_SHA,requests_sha256=REQUESTS_SHA,requests=[{k:x[k] for k in ('request_id','request_body_sha256')} for x in requests],planned_calls=11,requested_slots=22,model_calls=0)
    elif args.command=='check':H.check_model(url);r=dict(model=MODEL,digest=DIGEST,health='ok',model_calls=0)
    elif args.command=='infer':r=run(out,pool,requests,args.limit,url,args.resume_after_anomaly)
    elif args.command=='status':
        with H.mutex(out):r=report(out,state(out,requests))
    else:r=export(out,pool,requests,args.archive)
    print(json.dumps(r,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
