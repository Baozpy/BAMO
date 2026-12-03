#!/usr/bin/env python3
"""H8e.5: matched image-resolution diagnostic, no target QA, 15 new calls.
Source archives read-only; no automatic retries; failed/uncertain outcomes remain unknown.
"""
import argparse, base64, collections, copy, fcntl, hashlib, io, json, math, os, random, tempfile, time, urllib.request, zipfile
from pathlib import Path
from PIL import Image, ImageOps, __version__ as PIL_VERSION, features
P='bamo-h8-visual-quality-v1'
AUDIT='5735aece318b80ce35985532864934c395a0b69974e8024736b817ce3b6b9293'
BLIND='9994f318219b88761f0f6e4155e49841ce717816f849907ccde1bd6cb31580fc'
RULE='Judge answer content only using the fixed rubric and reference. Each criterion: yes, no, or uncertain. Credit semantic paraphrases; missing content is no; genuinely ambiguous judgments are uncertain. Do not infer the allocation or reward evidence availability. Nested atomic precision implies core identification. Each criterion contributes 0.5.'
URL='http://127.0.0.1:11434'
LEVELS=(128,512,1024)
def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def load(p):return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write((json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno());n=f.name
    os.replace(n,p)
def request(endpoint,body=None,timeout=600):
    r=urllib.request.Request(URL+endpoint,data=None if body is None else canon(body),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(r,timeout=timeout) as f:return json.load(f)
def verify_file(p,h):req(sha(p.read_bytes())==h,'Source archive changed: '+str(p))
def interval(j):
    req(set(j)=={'criterion_1','criterion_2'} and set(j.values())<={'yes','no','uncertain'},'Invalid judgments')
    lo=sum(v=='yes' for v in j.values())/2;return [lo,lo+sum(v=='uncertain' for v in j.values())/2]
def make_plan(audit,blind):
    verify_file(audit,AUDIT);verify_file(blind,BLIND)
    bodies={}; rows=[]; prior={}; imgdata={}; probe_groups=[]
    with zipfile.ZipFile(audit) as z,zipfile.ZipFile(blind) as b:
        j=lambda n:json.loads(z.read(n)); m=j('manifest.json')['files'];req(len(m)==303 and len(z.namelist())==304 and set(z.namelist())==set(m)|{'manifest.json'} and z.testzip() is None,'Audit manifest inventory')
        for n,h in m.items():req(sha(z.read(n))==h,'Archive member changed: '+n)
        root='inputs/h8ep01/';arms=j(root+'allocations.json'); ims=j(root+'image_manifest.json'); groups=j('semantic/exact_query_groups.json'); by={r['review_id']:r for r in j('semantic/locked_probes.json')};phys=j('audit/physical_rewards.json'); old={(r['query_key'],r['arm_id']):r for r in phys}; lock=j('collection/request_plan_private.json')['lock']
        req(lock['options']==dict(num_ctx=8192,num_predict=512,seed=2026,temperature=0) and lock['model']=='qwen3.5:27b' and lock['think'] is False,'Model config')
        for im in ims:
            i=im['image_id']; raw=b.read('images/h8ep01/'+i+'.jpg');req(sha(raw)==im['original_sha256'] and len(raw)==im['original_bytes'],'Original image lock')
            low=z.read(root+'images/'+im['low_sha256']+'.jpg');req(sha(low)==im['low_sha256'],'Low image lock')
            for size in LEVELS:
                if size==128: data=low
                else:
                    with Image.open(io.BytesIO(raw)) as src: rgb=ImageOps.exif_transpose(src).convert('RGB')
                    rgb.thumbnail((size,size),Image.Resampling.LANCZOS); f=io.BytesIO();rgb.save(f,format='JPEG',quality=90);data=f.getvalue()
                with Image.open(io.BytesIO(data)) as f: dims=list(f.size)
                imgdata[i,size]=(data,dict(image_id=i,max_side=size,dimensions=dims,bytes=len(data),sha256=sha(data)))
        for g in groups:
            qs=[by[i] for i in g['review_ids']];q=qs[0]
            if q['episode_alias']!='h8ep01' or q['kind']!='image_singleton':continue
            fields={k:q[k] for k in ('question','reference_answer','rubric','rubric_type')};req(all(all(r[k]==v for k,v in fields.items()) and r['candidate_id']==q['candidate_id'] for r in qs),'Group mismatch')
            i=q['candidate_id']; ar=[r for r in arms if r['retained_rounds']==22 and r['image_ids']==[i]];req(len(ar)==1,'Expected full-text singleton');ar=ar[0];a=ar['arm_id'];key=g['query_key']; baseline=old[key,a]; absent=old[key,'A07'];
            prefix=z.read(root+'prefixes/'+a+'.txt');req(prefix.endswith(b'\n\nEvaluation question: '),'Prefix suffix');content=(prefix+q['question'].encode()+b'\nAnswer:').decode()
            probe_groups.append(dict(query_key=key,review_ids=g['review_ids'],image_id=i,arm_id=a,**fields,old_low_reward=baseline['reward'],old_no_image_reward=absent['reward']))
            for size in LEVELS:
                data,meta=imgdata[i,size];body=dict(model=lock['model'],stream=False,think=False,messages=[dict(role='user',content=content,images=[base64.b64encode(data).decode()])],options=lock['options']);h=sha(canon(body));cell=key+'_'+str(size)
                if size==128:req(h==baseline['request_sha256'],'Original matched low request not identical')
                bodies[cell]=body; rows.append(dict(cell=cell,query_key=key,arm_id=a,**meta,request_sha256=h,memory_bytes=ar['user_bytes']+ar['answer_bytes']+len(data)))
    req(len(probe_groups)==5 and len(rows)==15 and len(bodies)==15,'Visual inventory');req(sorted(q['old_low_reward'] for q in probe_groups)==[0,0,0,0,1],'Prior baseline inventory');req(all(q['old_no_image_reward']==0 for q in probe_groups),'Prior absent baseline')
    order=sorted(bodies,key=lambda k:sha(('BAMO-H8-QUALITY-v1|'+k).encode()));plan=dict(protocol=P,source_audit_sha256=AUDIT,source_blind_sha256=BLIND,script_sha256=sha(Path(__file__).read_bytes()),model=lock['model'],digest=lock['digest'],options=lock['options'],encoder=dict(pillow=PIL_VERSION,jpeg=features.version_codec('jpg'),resize='EXIF transpose, RGB, LANCZOS, JPEG quality 90; 128 exact original payload'),scope='posthoc full-text single-target-image matched diagnostic; not equal byte budget; no target transfer',groups=sorted(probe_groups,key=lambda x:x['query_key']),cells=sorted(rows,key=lambda x:x['cell']),order=order,new_calls=15)
    return plan,bodies

def state(out,plan):
    h=sha(canon(plan)); p=out/'state.json'
    s=load(p) if p.exists() else dict(plan_sha256=h,records={})
    req(s['plan_sha256']==h and set(s['records'])<=set(plan['order']),'State mismatch');return s

def check_raw(out,s,plan):
    by={r['cell']:r for r in plan['cells']}
    for k,r in s['records'].items():
        req(r['status'] in ('started','failed','answered','context_flagged'),'Invalid state')
        if r['status'] in ('answered','context_flagged'):
            raw=(out/'raw'/(k+'.json')).read_bytes(); req(sha(raw)==r['raw_sha256'] and r['request_sha256']==by[k]['request_sha256'],'Raw or request changed');v=json.loads(raw);req(v['message']['content']==r['answer'] and v['prompt_eval_count']==r['prompt_tokens'] and v['eval_count']==r['generated_tokens'],'Raw/state mismatch')

def health(plan,ask=request):
    ms=ask('/api/tags',timeout=30)['models'];matches=[m for m in ms if plan['model'] in (m.get('name'),m.get('model'))];req(len(matches)==1 and matches[0]['digest']==plan['digest'],'Model digest mismatch')
def infer(out,plan,bodies,s,ask=request):
    health(plan,ask);by={r['cell']:r for r in plan['cells']};check_raw(out,s,plan)
    req(not any(r['status']=='started' for r in s['records'].values()),'Interrupted request recorded as started; do not retry automatically')
    for k in plan['order']:
        if k in s['records']:continue
        r=dict(status='started',request_sha256=by[k]['request_sha256']);s['records'][k]=r;save(out/'state.json',s);t=time.monotonic()
        try:
            req(sha(canon(bodies[k]))==r['request_sha256'],'Body changed');v=ask('/api/chat',bodies[k],timeout=600);save(out/'raw'/(k+'.json'),v)
            pt,gt=v['prompt_eval_count'],v['eval_count'];req(type(pt) is int and type(gt) is int and pt>=0 and gt>=0,'Invalid counts');req(v['model']==plan['model'] and v['done'] is True and isinstance(v['message']['content'],str),'Response contract')
            flags=[]
            if pt==0 or pt>=7680 or pt+gt>=8192 or gt>=512 or v.get('done_reason')!='stop':flags.append('reported_context_or_completion_flag')
            r.update(status='context_flagged' if flags else 'answered',answer=v['message']['content'],raw_sha256=sha((out/'raw'/(k+'.json')).read_bytes()),prompt_tokens=pt,generated_tokens=gt,seconds=time.monotonic()-t,flags=flags)
        except Exception as e:
            r.update(status='failed',error=str(e),seconds=time.monotonic()-t);save(out/'state.json',s);print('Paused after failure; no retry:',k,str(e),flush=True);return
        save(out/'state.json',s);print(k[:12],by[k]['max_side'],r['status'],flush=True)
        if flags:print('Paused after context flag; no retry.',flush=True);return

def packet(plan,s):
    ids=[k for k in plan['order'] if s['records'].get(k,{}).get('status')=='answered'];random.Random(20261202).shuffle(ids);mp={f'R{i:03d}':k for i,k in enumerate(ids,1)};by={r['query_key']:r for r in plan['groups']};cells={r['cell']:r for r in plan['cells']};rows=[]
    for rid,k in mp.items():
        q=by[cells[k]['query_key']];rows.append(dict(response_id=rid,answer=s['records'][k]['answer'],**{f:q[f] for f in ('question','reference_answer','rubric','rubric_type')}))
    p=dict(protocol=P,batch=1,scoring_rule=RULE,answers=rows);p['packet_id']=sha(canon(p));return p,mp

def export(out,plan,s):
    req(len(s['records'])==15 and not any(r['status']=='started' for r in s['records'].values()),'Finish all requests first');p,mp=packet(plan,s);save(out/'scoring_packet.json',p);save(out/'scoring_mapping_private.json',mp);return p,mp

def ingest(out,plan,s,dec):
    p,mp=packet(plan,s);req(p==load(out/'scoring_packet.json') and mp==load(out/'scoring_mapping_private.json'),'Packet/mapping changed');d=load(dec);req(d['protocol']==P and d['packet_id']==p['packet_id'] and d['reviewer'].strip(),'Decision contract');rr={r['response_id']:r for r in d['rows']};req(len(rr)==len(d['rows'])==len(mp) and set(rr)==set(mp),'Score inventory');sc={};seen={}
    for a in p['answers']:
        rid=a['response_id'];r=rr[rid];j=r['judgments'];req(r['notes'].strip(),'Empty note');iv=interval(j);req(a['rubric_type']!='atomic' or j['criterion_2']!='yes' or j['criterion_1']=='yes','Atomic rule');key=canon({k:v for k,v in a.items() if k!='response_id'});req(key not in seen or seen[key]==j,'Duplicate score disagreement');seen[key]=j;sc[mp[rid]]=iv
    target=out/'score_decisions.json';req(not target.exists() or load(target)==d,'Scores already locked');save(target,d);return sc

def report(out,plan,s,sc=None):
    rows=[];sc=sc or {};by={r['cell']:r for r in plan['cells']}
    for q in plan['groups']:
        r=dict(query_key=q['query_key'],image_id=q['image_id'],reference_answer=q['reference_answer'],old_low_reward=q['old_low_reward'],old_no_image_reward=q['old_no_image_reward'],levels=[])
        for sz in LEVELS:
            k=q['query_key']+'_'+str(sz);a=s['records'].get(k,{});r['levels'].append(dict(max_side=sz,dimensions=by[k]['dimensions'],memory_bytes=by[k]['memory_bytes'],status=a.get('status','unattempted'),reward_interval=sc.get(k,[0,1]),prompt_tokens=a.get('prompt_tokens'),generated_tokens=a.get('generated_tokens'),seconds=a.get('seconds')))
        rows.append(r)
    stats={str(sz):dict(mean_lower=sum(q['levels'][i]['reward_interval'][0] for q in rows)/5,mean_upper=sum(q['levels'][i]['reward_interval'][1] for q in rows)/5,exact=sum(q['levels'][i]['reward_interval'][0]==q['levels'][i]['reward_interval'][1] for q in rows)) for i,sz in enumerate(LEVELS)}
    result=dict(protocol=P,plan_sha256=sha(canon(plan)),attempted=len(s['records']),statuses=dict(collections.Counter(r['status'] for r in s['records'].values())),scored=len(sc),old_low_mean=sum(q['old_low_reward'] for q in rows)/5,levels=stats,queries=rows,scope=plan['scope'],context_certified=False);save(out/'summary.json',result);print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','check','infer','ingest','status','self-test']);p.add_argument('--audit',type=Path,default=Path.home()/'Downloads/bamo_h8_reward_pilot_audit_v1.zip');p.add_argument('--blind',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_visual_quality_v1'));p.add_argument('--decisions',type=Path);a=p.parse_args();plan,bodies=make_plan(a.audit,a.blind)
    if a.action=='self-test':
        other,_=make_plan(a.audit,a.blind);req(plan==other,'Non-deterministic plan');calls=[]
        def mock(ep,body=None,timeout=600):
            if ep=='/api/tags':return {'models':[dict(name=plan['model'],digest=plan['digest'])]}
            calls.append(sha(canon(body)));return dict(model=plan['model'],done=True,done_reason='stop',message={'content':'Mock only'},prompt_eval_count=100,eval_count=5)
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);s=state(out,plan);infer(out,plan,bodies,s,mock);check_raw(out,s,plan);p,mp=export(out,plan,s);req(len(mp)==15 and len(calls)==15 and len(set(calls))==15,'Mock counts');req(all(set(r)=={'response_id','question','reference_answer','rubric','rubric_type','answer'} for r in p['answers']),'Blind packet schema');d=dict(protocol=P,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp]);f=out/'mock.json';save(f,d);req(len(ingest(out,plan,s,f))==15,'Mock score');infer(out,plan,bodies,s,mock);req(len(calls)==15,'Unexpected repeat')
        print('H8 visual quality self-test passed: actual archives, 5 matched 128-byte payloads, 15 mock calls, deterministic plan, blinded score ingestion, no repeats. No real inference.');return
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);pf=out/'plan_private.json'
        if a.action=='plan':
            req(not pf.exists() or load(pf)==plan,'Existing plan differs');save(pf,plan);print(json.dumps(dict(protocol=P,new_calls=15,groups=5,levels=list(LEVELS),plan_sha256=sha(canon(plan)),image_costs=[{k:r[k] for k in ('image_id','max_side','dimensions','bytes')} for r in plan['cells']]),indent=2));return
        req(pf.exists() and load(pf)==plan,'Run plan first or locked plan changed');s=state(out,plan);check_raw(out,s,plan)
        if a.action=='check':health(plan);print('Model digest verified. No chat requests.');return
        if a.action=='infer':
            req(not (out/'score_decisions.json').exists(),'Scoring already locked');infer(out,plan,bodies,s);s=state(out,plan);check_raw(out,s,plan)
            if len(s['records'])==15 and all(r['status']!='started' for r in s['records'].values()):export(out,plan,s);print('Upload only:',out/'scoring_packet.json')
        if a.action=='ingest':req(a.decisions is not None,'Provide --decisions');ingest(out,plan,s,a.decisions)
        sc=ingest(out,plan,s,out/'score_decisions.json') if (out/'score_decisions.json').exists() else None;report(out,plan,s,sc)
if __name__=='__main__':main()
