#!/usr/bin/env python3
"""H8d: execute exactly the H8c locked generation requests; durable, no retries.
No semantic judging, target QA access, or reward inference.
"""
import argparse, base64, collections, contextlib, fcntl, hashlib, json, os, tempfile, time, urllib.request
from pathlib import Path

PROTOCOL='bamo-h8-controlled-probe-generation-v1'
H8B_SHA='d27b894506609d96c377eb53eb81aae606c159d310351677674a39baf2c9b001'
H8C_SHA='56dedfaff3f967f438a04bc9010e2d56d5a3f4f121f00983025722add26958fd'
H8B_MANIFEST='9a4296d9244bb3fc42f732c0dadd0b70c041d553b27c615eda93032e57c0c268'
H8C_MANIFEST='2a42e67d5016f781401f025ab0e19ae03e64bda40b1a44456cdb22e42ced3944'
H8C_SCRIPT='a9d6895ab0b5c774abfd1462a75e502e8c0a83749c165154750f4cfea34cd967'
COMPARISON='99a00b24efbcae034d9f1a9327dbd3e763c669161c4dd74c2e991405585bd409'
REQUESTS='175807573b198db6339cb20ff1faf12f926d8f693905ef1bed50da84a933c5d3'
SCHEDULES='915baa0af66593c115b6d7d6abaea42f306954bbd6758f5b8ccbae0b23a52413'
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
OPTIONS=dict(num_ctx=16384,num_predict=4096,temperature=0,seed=2026)
METHODS=['direct_generation','uniform_evidence','structured_evidence','allocation_discriminative']
KINDS=['text_singleton']*3+['image_singleton']*2+['text_image_AND']
SLOTS=[f'p{i:02d}' for i in range(1,7)]
ORDER=[f'h8ep{i:02d}__{m}' for i in range(1,6) for m in METHODS]
TERMINAL={'completed','invalid_response','transport_error','interrupted','context_flagged'}
FIELDS={'candidate_id','question','reference_answer','scoring_key','visual_details'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(p.read_bytes())
def unique(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,'Duplicate JSON key: '+k);d[k]=v
    return d
def invalid_constant(x): raise ValueError('Nonfinite JSON: '+x)
def parse(b): return json.loads(b,object_pairs_hook=unique,parse_constant=invalid_constant)
def load(p): return parse(p.read_bytes())
def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sync_dir(p):
    fd=os.open(p,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def atomic_bytes(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.tmp-')
    try:
        with os.fdopen(fd,'wb') as f: f.write(b);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p);sync_dir(p.parent)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def dump(p,x): atomic_bytes(p,(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def inventory(root):
    require(root.is_dir() and not root.is_symlink(),'Missing/unsafe root '+str(root))
    require(not any(p.is_symlink() for p in root.rglob('*')),'Symlink in input tree')
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*')) if p.is_file()}
def locked_tree(root,summary_hash,manifest_hash,n):
    require(digest(root/'summary.json')==summary_hash,'Summary lock mismatch: '+str(root))
    s=load(root/'summary.json');require(digest(root/'manifest.json')==manifest_hash==s['manifest_sha256'],'Manifest lock mismatch')
    m=load(root/'manifest.json');a=inventory(root);a.pop('summary.json');a.pop('manifest.json')
    require(a==m and len(m)==n==s['manifest_files'],'Locked file set/hash mismatch')
    return s,m

def validate(pool,selection):
    b,bm=locked_tree(pool,H8B_SHA,H8B_MANIFEST,136);s,sm=locked_tree(selection,H8C_SHA,H8C_MANIFEST,43)
    require(b['status']=='h8_allocation_evidence_locked' and s['status']=='h8_evidence_schedules_and_generation_requests_locked','Wrong stage')
    require(s['script_sha256']==H8C_SCRIPT and s['input_summary_sha256']==H8B_SHA and s['input_manifest_sha256']==H8B_MANIFEST,'Stage linkage mismatch')
    require(bm['comparison_protocol.json']==b['comparison_protocol_sha256']==s['comparison_protocol_sha256']==COMPARISON,'Comparison lock mismatch')
    require(sm['requests.json']==s['requests_sha256']==REQUESTS and sm['schedules.json']==s['schedules_sha256']==SCHEDULES,'Request/schedule lock mismatch')
    require(all(x['model_calls']==x['target_qa_fields_used']==x['validation_test_dialogue_files_opened']==0 for x in (b,s)),'Scope violation')
    require(s['planned_generation_calls']==20 and s['requested_slots']==120,'Quota mismatch')
    records=load(selection/'requests.json'); schedules=load(selection/'schedules.json')
    require([r['request_id'] for r in records]==[r['request_id'] for r in schedules]==ORDER,'Order mismatch')
    result=[]
    for r,z in zip(records,schedules):
        ep,method=r['request_id'].split('__');h=load(pool/ep/'history.json');C=load(pool/ep/'candidate_evidence.json');by={c['candidate_id']:c for c in C}
        require(r['episode']==z['episode']==ep and r['method']==z['method']==method,'Request identity mismatch')
        require(r['model']==MODEL and r['model_digest']==DIGEST and r['options']==OPTIONS and r['think'] is False and r['stream'] is False,'Inference config mismatch')
        require(r['prompt']==f'requests/{r["request_id"]}.txt' and r['schema']==f'requests/{r["request_id"]}.schema.json','Request path mismatch')
        prompt=(selection/r['prompt']).read_bytes();schema=load(selection/r['schema'])
        require(sha(prompt)==r['prompt_sha256'] and len(prompt)==r['prompt_bytes'] and digest(selection/r['schema'])==r['schema_sha256'],'Request payload mismatch')
        expected=[dict(image_id=i['image_id'],path=ep+'/'+i['asset'],sha256=i['sha256'],bytes=i['bytes']) for i in h['images']]
        require(r['original_images']==expected,'Image order/identity mismatch')
        require(list(sorted(z['slots']))==SLOTS and set(schema['properties'])==set(SLOTS),'Slot schema mismatch')
        for k,kind in zip(SLOTS,KINDS):
            sl=z['slots'][k];require(sl['kind']==kind,'Wrong slot kind')
            allowed=[c['candidate_id'] for c in C if c['kind']==kind] if method==METHODS[0] else [sl['anchor']]
            require(sl['anchor']=='FREE_WITHIN_KIND' if method==METHODS[0] else sl['anchor'] in by and by[sl['anchor']]['kind']==kind,'Anchor mismatch')
            require(schema['properties'][k]['properties']['candidate_id']['enum']==['ABSTAIN']+allowed,'Schema anchor mismatch')
        for i in expected:
            p=pool/i['path'];require(digest(p)==i['sha256'] and p.stat().st_size==i['bytes'],'Original image mismatch')
        result.append(dict(record=r,schedule=z['slots'],schema=schema,candidates=by))
    return result

def body(pool,selection,item):
    r=item['record'];p=(selection/r['prompt']).read_bytes();require(sha(p)==r['prompt_sha256'],'Prompt changed')
    schema_bytes=(selection/r['schema']).read_bytes();require(sha(schema_bytes)==r['schema_sha256'],'Schema changed')
    imgs=[]
    for i in r['original_images']:
        raw=(pool/i['path']).read_bytes();require(sha(raw)==i['sha256'] and len(raw)==i['bytes'],'Image changed');imgs.append(base64.b64encode(raw).decode('ascii'))
    return dict(model=r['model'],messages=[dict(role='user',content=p.decode('utf-8'),images=imgs)],format=parse(schema_bytes),stream=False,think=False,options=r['options'])

def norm(x):return ' '.join(x.casefold().split())
def slots_failed(item,reason):
    return [dict(slot=k,kind=kind,status='unavailable',reason=reason) for k,kind in zip(SLOTS,KINDS)]
def inspect_slots(item,text):
    try: data=parse(text);require(isinstance(data,dict) and set(data)==set(SLOTS),'Expected exactly p01 through p06')
    except (ValueError,TypeError,UnicodeError) as e: return slots_failed(item,'invalid JSON/object: '+str(e)),False
    rows=[]
    for k,kind in zip(SLOTS,KINDS):
        raw=data[k]; row=dict(slot=k,kind=kind,status='structural_reject',proposal=raw)
        try:
            require(isinstance(raw,dict) and set(raw)==FIELDS,'Wrong fields')
            cid=raw['candidate_id'];q=raw['question'];ref=raw['reference_answer'];keys=raw['scoring_key'];vis=raw['visual_details']
            require(all(isinstance(v,str) for v in (cid,q,ref)) and isinstance(keys,list) and isinstance(vis,list),'Wrong field types')
            if cid=='ABSTAIN':
                require(q==ref=='' and keys==vis==[],'Malformed abstention');row.update(status='abstain',reason='Explicit abstention')
            else:
                allowed=item['schema']['properties'][k]['properties']['candidate_id']['enum'];require(cid in allowed and cid in item['candidates'],'Anchor not allowed')
                c=item['candidates'][cid];require(c['kind']==kind,'Wrong candidate kind')
                require(bool(q.strip() and ref.strip()),'Empty question/reference')
                require(1<=len(keys)<=4 and all(isinstance(v,str) and v.strip() for v in keys),'Invalid scoring key')
                require(len({norm(v) for v in keys})==len(keys),'Duplicate key phrases')
                require(all(norm(v) in norm(ref) and norm(v) not in norm(q) for v in keys),'Key not in reference or leaked in question')
                im=[v for v in c['units'] if v.startswith('i')];require(len(vis)==len(im),'Wrong visual detail count')
                for v,i in zip(vis,im):require(isinstance(v,dict) and set(v)=={'image_id','detail'} and v['image_id']==i and isinstance(v['detail'],str) and v['detail'].strip(),'Wrong visual detail')
                row.update(status='structural_accept',reason='Mechanical checks only',candidate_id=cid,units=c['units'])
        except (ValueError,TypeError,KeyError) as e:row['reason']=str(e)
        rows.append(row)
    # Reject all structurally accepted repetitions of the same candidate, without replacement.
    counts=collections.Counter(r['candidate_id'] for r in rows if r['status']=='structural_accept')
    for r in rows:
        if r['status']=='structural_accept' and counts[r['candidate_id']]>1:r.update(status='structural_reject',reason='Repeated candidate within call')
    return rows,True

def response(item,raw):
    data=parse(raw);require(isinstance(data,dict) and data.get('model')==MODEL and data.get('done') is True,'Unexpected response model or incomplete response')
    msg=data.get('message');require(isinstance(msg,dict) and isinstance(msg.get('content'),str),'Missing content')
    flags=[];p=data.get('prompt_eval_count');g=data.get('eval_count');stop=data.get('done_reason')
    for k,v in [('prompt_eval_count',p),('eval_count',g)]:
        if type(v) is not int or v<0:flags.append('missing_or_invalid_'+k)
    if type(p) is int and p>=OPTIONS['num_ctx']-OPTIONS['num_predict']:flags.append('reported_prompt_near_reserved_context')
    if type(g) is int and g>=OPTIONS['num_predict']:flags.append('generation_at_limit')
    if type(p) is int and type(g) is int and p+g>=OPTIONS['num_ctx']:flags.append('reported_context_at_limit')
    if stop!='stop':flags.append('non_stop_done_reason')
    rows,ok=inspect_slots(item,msg['content'])
    # Do not use flagged calls for the primary mechanically valid set; retain all proposals.
    if flags:
        for r in rows:
            r['pre_context_status']=r['status'];r['status']='context_flagged';r['reason']=';'.join(flags)
    return dict(status='context_flagged' if flags else 'completed' if ok else 'invalid_response',slots=rows,flags=flags,prompt_tokens=p if type(p) is int and p>=0 else None,generated_tokens=g if type(g) is int and g>=0 else None,done_reason=stop)

def http(url,path,payload=None,timeout=900):
    req=urllib.request.Request(url+path,data=None if payload is None else canonical(payload),headers={'Content-Type':'application/json'},method='GET' if payload is None else 'POST')
    with urllib.request.urlopen(req,timeout=timeout) as r:return r.read()
def check_model(url):
    data=parse(http(url,'/api/tags',timeout=30));matches=[m for m in data['models'] if MODEL in (m.get('name'),m.get('model'))]
    require(len(matches)==1 and matches[0].get('digest')==DIGEST,'Model digest mismatch; do not pull or replace model')

@contextlib.contextmanager
def mutex(out):
    out.mkdir(parents=True,exist_ok=True)
    require(not out.is_symlink(),'Unsafe output directory')
    with (out/'.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Generation process already running')
        yield

def new_state(items):
    return dict(protocol=PROTOCOL,script_sha256=digest(Path(__file__)),input_summary_sha256=H8B_SHA,selection_summary_sha256=H8C_SHA,requests_sha256=REQUESTS,order=ORDER,calls={i['record']['request_id']:dict(status='queued') for i in items})
def read_state(out,items):
    p=out/'state.json'
    if not p.exists():
        require(not any(q.name!='.lock' for q in out.iterdir()),'Nonempty output without state; preserve it');s=new_state(items);dump(p,s);return s
    s=load(p);base=new_state(items);require({k:v for k,v in s.items() if k!='calls'}=={k:v for k,v in base.items() if k!='calls'} and set(s['calls'])==set(ORDER),'State lock mismatch')
    for key,row in s['calls'].items():
        require(row['status'] in TERMINAL|{'queued','started'},'Unknown status')
        f=out/'raw'/(key+'.json')
        if row.get('raw_sha256'):require(f.is_file() and digest(f)==row['raw_sha256'],'Raw response changed')
        elif row['status']=='queued':require(not f.exists(),'Unexpected raw file for queued request')
        if row['status'] in TERMINAL:require([r['slot'] for r in row['slots']]==SLOTS,'Slot ledger mismatch')
    return s

def report(out,s):
    ledger=[];slots=[];probes=[]
    for key in ORDER:
        r=s['calls'][key];ep,m=key.split('__');ledger.append(dict(request_id=key,episode=ep,method=m,**{k:v for k,v in r.items() if k!='slots'}))
        for sl in r.get('slots',[]):
            row=dict(request_id=key,episode=ep,method=m,probe_id=key+'__'+sl['slot'],**sl);slots.append(row)
            if sl['status']=='structural_accept':probes.append(row)
    status=collections.Counter(r['status'] for r in ledger);by={}
    for m in METHODS:
        l=[r for r in ledger if r['method']==m];v=[r for r in slots if r['method']==m];by[m]=dict(requested=30,attempted=sum(r['status']!='queued' for r in l),call_status=dict(collections.Counter(r['status'] for r in l)),slot_status=dict(collections.Counter(r['status'] for r in v)),structural_accepted=sum(r['status']=='structural_accept' for r in v))
    attempted=[r for r in ledger if r['status']!='queued'];cost={k:dict(known_sum=sum(r[k] for r in attempted if r.get(k) is not None),missing=sum(r.get(k) is None for r in attempted)) for k in ('prompt_tokens','generated_tokens','seconds')}
    dump(out/'call_ledger.json',ledger);dump(out/'slot_records.json',slots);dump(out/'probes.json',probes)
    summary=dict(protocol=PROTOCOL,status='generation_finished_semantic_audit_pending' if all(r['status'] in TERMINAL for r in ledger) else 'generation_incomplete',scope='locked H8 requests; structural screening only; no target QA; no semantic judgments or reward inference; reported context not certified',script_sha256=s['script_sha256'],input_summary_sha256=H8B_SHA,selection_summary_sha256=H8C_SHA,requests_sha256=REQUESTS,planned_calls=20,attempted_calls=len(attempted),requested_slots=120,recorded_slots=len(slots),structural_accepted=len(probes),call_status=dict(status),slot_status=dict(collections.Counter(r['status'] for r in slots)),by_method=by,cost=cost,context_flagged_calls=sum(bool(r.get('flags')) for r in ledger),semantic_audit_complete=False,reward_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,output_hashes={k:digest(out/k) for k in ('state.json','call_ledger.json','slot_records.json','probes.json')})
    dump(out/'summary.json',summary);return summary

def run(out,pool,selection,items,limit,url,model_check=check_model,request=http):
    with mutex(out):
        s=read_state(out,items)
        # Never retry a request whose started marker survived interruption.
        for item in items:
            key=item['record']['request_id'];r=s['calls'][key]
            if r['status']=='started':
                f=out/'raw'/(key+'.json')
                r.update(status='interrupted',slots=slots_failed(item,'Interrupted after durable start; no retry'),seconds=None)
                if f.exists():r['raw_sha256']=digest(f)
                dump(out/'state.json',s)
        report(out,s);n=0
        for item in items:
            key=item['record']['request_id'];r=s['calls'][key]
            if r['status']!='queued':continue
            if n>=limit:break
            # No chat attempt charged if preflight or model check fails.
            payload=body(pool,selection,item);model_check(url)
            rawpath=out/'raw'/(key+'.json');require(not rawpath.exists(),'Raw file already exists')
            r.update(status='started',request_body_sha256=sha(canonical(payload)),model_digest=DIGEST);dump(out/'state.json',s);n+=1;t=time.monotonic()
            try:
                raw=request(url,'/api/chat',payload,900)
            except Exception as e:
                r.update(status='transport_error',error=repr(e),slots=slots_failed(item,'Transport failure; no retry'))
            else:
                # A local disk failure must leave the durable started marker, not be
                # misclassified as a transport failure or trigger another request.
                atomic_bytes(rawpath,raw);r['raw_sha256']=sha(raw)
                try:r.update(response(item,raw))
                except (ValueError,TypeError,KeyError,UnicodeError) as e:r.update(status='invalid_response',error=str(e),slots=slots_failed(item,'Invalid server response'))
            r['seconds']=round(time.monotonic()-t,6);dump(out/'state.json',s);report(out,s)
            print(f'{key}: {r["status"]}; structural_accept={sum(v["status"]=="structural_accept" for v in r["slots"])} / 6',flush=True)
            if r['status'] in {'transport_error','context_flagged','invalid_response'}:
                print('Stopped after anomalous call. Preserve state; resume only queued requests after inspection.',flush=True);break
        return report(out,s)

def self_test():
    # Exercise the actual H8c schema/prompt function on a synthetic history.
    import importlib.util
    path=Path(__file__).with_name('lock_h8_evidence_selection.py')
    require(digest(path)==H8C_SCRIPT,'H8c script mismatch for self-test')
    spec=importlib.util.spec_from_file_location('h8c_test',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);pool=root/'pool';sel=root/'sel';pool.mkdir();(sel/'requests').mkdir(parents=True);items=[]
        for key in ORDER:
            ep,m=key.split('__');dir=pool/ep;dir.mkdir(exist_ok=True);im=dir/'i.png';im.write_bytes(b'mock original bytes')
            h=dict(rounds=[dict(round_id=f'r{i:03d}',user='Alpha',assistant='Beta',image_ids=['i001'] if i==1 else []) for i in range(1,4)],images=[dict(image_id='i001',round_ids=['r001']),dict(image_id='i002',round_ids=['r002'])]);C=[dict(candidate_id=k,kind=kind,units=k.split('+')) for k,kind in zip(['r001','r002','r003','i001','i002','r001+i001'],KINDS)]
            schema,prompt,slots=mod.schema_prompt(h,C,None if m==METHODS[0] else [c['candidate_id'] for c in C]);p=sel/'requests'/(key+'.txt');p.write_text(prompt);sc=sel/'requests'/(key+'.json');dump(sc,schema)
            r=dict(request_id=key,prompt=str(p.relative_to(sel)),prompt_sha256=digest(p),schema=str(sc.relative_to(sel)),schema_sha256=digest(sc),original_images=[dict(path=str(im.relative_to(pool)),sha256=digest(im),bytes=im.stat().st_size)],model=MODEL,options=OPTIONS)
            items.append(dict(record=r,schema=schema,schedule=slots,candidates={c['candidate_id']:c for c in C}))
        def answer(item):
            v={}
            for k,c in zip(SLOTS,item['candidates'].values()):v[k]=dict(candidate_id=c['candidate_id'],question='What fact is recalled?',reference_answer='Alpha',scoring_key=['Alpha'],visual_details=[dict(image_id=i,detail='A blue shape') for i in c['units'] if i.startswith('i')])
            return v
        a=answer(items[0]);rows,ok=inspect_slots(items[0],json.dumps(a));require(ok and all(r['status']=='structural_accept' for r in rows),'Valid slots rejected')
        a['p01']['question']='Is it Alpha?';a['p02']['candidate_id']='r003';rows,_=inspect_slots(items[0],json.dumps(a));require(all(r['status']=='structural_reject' for r in rows[:3]),'Leak/duplicate not rejected')
        a=answer(items[1]);a['p01']['candidate_id']='r002';require(inspect_slots(items[1],json.dumps(a))[0][0]['status']=='structural_reject','Fixed anchor violation accepted')
        a=answer(items[0]);a['p01']=dict(candidate_id='ABSTAIN',question='',reference_answer='',scoring_key=[],visual_details=[]);require(inspect_slots(items[0],json.dumps(a))[0][0]['status']=='abstain','Abstention failed')
        require(not inspect_slots(items[0],'{"p01":1,"p01":2}')[1],'Duplicate JSON accepted')
        calls=[]
        def fake(url,path,payload,timeout):
            idx=len(calls);calls.append(idx)
            if idx==2:raise OSError('mock connection refused')
            return canonical(dict(model=MODEL,done=True,done_reason='stop',prompt_eval_count=1000,eval_count=200,message=dict(content=json.dumps(answer(items[idx])))))
        out=root/'out';s=run(out,pool,sel,items,20,'mock',lambda u:None,fake);require(s['attempted_calls']==3 and s['structural_accepted']==12,'Fail-stop failed')
        s=run(out,pool,sel,items,20,'mock',lambda u:None,fake);require(s['attempted_calls']==20 and s['structural_accepted']==114 and len(calls)==20 and s['recorded_slots']==120,'Resume/no-retry failed')
        s=run(out,pool,sel,items,20,'mock',lambda u:None,fake);require(len(calls)==20,'Repeated call')
        flagged=response(items[0],canonical(dict(model=MODEL,done=True,done_reason='length',prompt_eval_count=15000,eval_count=4096,message=dict(content=json.dumps(answer(items[0]))))));require(flagged['status']=='context_flagged' and not any(r['status']=='structural_accept' for r in flagged['slots']),'Context guard failed')
        f=out/'raw'/(ORDER[0]+'.json');f.write_bytes(b'changed')
        try:read_state(out,items)
        except ValueError:pass
        else:raise AssertionError('Raw tamper not rejected')
        out2=root/'interrupted';out2.mkdir();s=new_state(items);s['calls'][ORDER[0]]['status']='started';dump(out2/'state.json',s);s=run(out2,pool,sel,items,0,'mock',lambda u:None,fake);require(s['call_status']['interrupted']==1 and len(calls)==20,'Interrupted request retried')
    print('H8d self-test passed: actual H8c schema, 20 mock attempts, fail-stop/resume, anchor and leak guards, abstention, interruption, context and raw integrity. No real inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','plan','check','generate','status']);p.add_argument('--pool',type=Path,default=Path('results/memgallery/h8_allocation_evidence_v1'));p.add_argument('--selection',type=Path,default=Path('results/memgallery/h8_evidence_selection_v1'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_probe_generation_v1'));p.add_argument('--max-calls',type=int,default=20);a=p.parse_args()
    if a.action=='self-test':self_test();return
    items=validate(a.pool,a.selection);url='http://127.0.0.1:11434'
    if a.action=='plan':
        print(json.dumps(dict(protocol=PROTOCOL,planned_calls=20,requested_slots=120,order=ORDER,model=MODEL,options=OPTIONS,no_model_calls=True,requests_sha256=REQUESTS),indent=2));return
    if a.action=='check':check_model(url);print('Locked Ollama model digest verified; no chat inference.');return
    if a.action=='status':
        with mutex(a.output):s=read_state(a.output,items);result=report(a.output,s)
    else:
        require(1<=a.max_calls<=20,'max-calls must be 1..20');result=run(a.output,a.pool,a.selection,items,a.max_calls,url)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
