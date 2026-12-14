#!/usr/bin/env python3
"""Step28D: locked-decision downstream QA. No allocation optimization or retries.
Run from BAMO root. prepare reserves the full evaluation before reading QA strings.
"""
from __future__ import annotations
import argparse, base64, collections, contextlib, hashlib, importlib.util, json, os, sys, tempfile, time, zipfile
from pathlib import Path

P='bamo-step28-official-qa-v1'
AUDIT='070a97ab284675b256b7b859b72f016b4e0aeccef93f8f77a3b987043f8cdad8'
DECISION='3522213d350f64f8a47bc7f115027ee12e784c87eb8279ee8b8a8a3d45630068'
INV_PIN='369103d92d0aa44b804b5c6724b1706c829a7e7f264e322c0c16469de7d38338'
INV_SCRIPT='bec77a844112bba2c88ef7a891444ddcfe9643faa30a6655484875e6f60ee04b'
PRE_PIN='b2c7d588411f451ed2f4af6076b7c106b776e2678755a0bcbf19fdf41022f355'
BASE='results/step28/'
SUP=BASE+'support_acquisition_recovery_v1/'
LOCK=SUP+'decision_lock/'
MEDIA=BASE+'history_preflight_v1/'
INV=BASE+'source_inventory_v1/'
COHORT=BASE+'support_annotation_lock_v1/cohort.json'
PRE='experiments/step28/prepare_step28_history_preflight.py'
ISCRIPT='experiments/step28/prepare_step28_source_inventory.py'
OUT=BASE+'official_qa_v1'
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
METHODS=('random','active_witness','coupled_expected_shared','exploration_only','reference_directed')
POLICIES={(m,p) for m in METHODS for p in ('certified','ungated')}|{('fixed_reference','fixed_reference')}
RUBRIC='Judge semantic correctness against the official reference, not verbosity or image attribution. All essential requested facts must be correct; accept equivalent wording. Missing, incorrect, contradictory or explicitly insufficient answers are no; genuinely ambiguous reference/answer matches are uncertain. Do not infer correctness from incidental keywords. No external evidence or method/allocation information. No independent review claim.'
INTERVAL={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}
FINAL={'scored','uncertain','failed','interrupted','context_flagged'}

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).encode()+b'\n');f.flush();os.fsync(f.fileno());t=f.name
    os.replace(t,p)
def mod(p,pin):
    req(digest(p)==pin,'Helper changed: '+str(p));s=importlib.util.spec_from_file_location('qa_'+p.stem,p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
@contextlib.contextmanager
def exclusive(out):
    p=out/'execution.lock';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:yield
    finally:p.unlink()

def setup(root,archive):
    req(digest(archive)==AUDIT,'Audit archive mismatch')
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read('audit/archive_manifest.json'));req(len(m)==1479 and len(z.namelist())==1480 and set(m)==set(z.namelist())-{'audit/archive_manifest.json'},'Archive coverage')
        req(all(sha(z.read(k))==v for k,v in m.items()),'Archive member mismatch')
        report=json.loads(z.read('audit/audit_report.json'));req(report['status']=='support_decision_replay_audit_passed' and report['decision_manifest_sha256']==DECISION and report['final_decisions_recomputed']==957 and report['unsafe_certified_deployments']==report['budget_violations']==report['official_qa_fields_used']==0,'Audit report mismatch')
        def local(k):
            b=(root/k).read_bytes();req(k in m and sha(b)==m[k],'Local archive binding mismatch: '+k);return b
        req(sha(local(LOCK+'manifest.json'))==DECISION,'Decision lock mismatch');dm=json.loads(local(LOCK+'manifest.json'))
        for k,v in dm.items():req(sha(local(LOCK+k))==v,'Decision file mismatch')
        req(sha(local(SUP+'state.json'))==report['state_file_sha256'],'Support state changed')
        cohort=json.loads(local(COHORT));ds=json.loads(local(LOCK+'final_decisions.json'))
        req(len(cohort)==29 and len(ds)==957,'Cohort/decision count')
        req(digest(root/(INV+'manifest.json'))==INV_PIN,'Source inventory pin')
        for k,v in read(root/(INV+'manifest.json')).items():req(digest(root/(INV+k))==v,'Inventory member mismatch')
        inventory=read(root/(INV+'summary.json')); imap={(v['task'],v['trajectory_id']):v for v in read(root/(INV+'source_inventory.json'))}
        req(inventory['revision']=='b9ec71b0a22dc36f08c28b51e4cdaf9979213a68' and inventory['qa_text_fields_used']==0,'Source revision mismatch')
        histories={};epi={};costs={};assets=set()
        for e in cohort:
            a=e['alias'];meta=imap[e['task'],e['trajectory_id']];req(meta['history_sha256']==e['history_sha256'] and meta['questions_count']==meta['eligible_question_metadata_count']==1,'QA structural inventory mismatch')
            h=json.loads(local(MEDIA+'histories/'+a+'.json'));histories[a]=h
            costs[a]={v['allocation']:v['memory_bytes'] for v in json.loads(local(MEDIA+'histories/'+a+'_allocations.json'))}
            epi[a]=dict(task=e['task'],trajectory_id=e['trajectory_id'],history_sha256=e['history_sha256'],budgets=e['budgets'],question_index=0)
        seen=set();pairs=collections.defaultdict(list)
        for i,r in enumerate(ds):
            a=r['episode'];arm=r['selected'];e=epi[a];k=(a,r['budget'],r['method'],r['policy']);req(k not in seen and r['budget'] in e['budgets'] and (r['method'],r['policy']) in POLICIES,'Decision key mismatch');seen.add(k)
            h=histories[a];req(arm in costs[a] and len(arm)==len(h['images']) and set(arm)<=set('DLM'),'Invalid allocation')
            cost=len(canon(h['sessions']))+sum(im['levels'][s]['bytes'] for im,s in zip(h['images'],arm));req(cost==costs[a][arm]==r['memory_bytes']<=r['budget'],'Decision memory mismatch')
            pairs[a,arm].append(i)
            for im,s in zip(h['images'],arm):
                if s=='D':continue
                lev=im['levels'][s];k=MEDIA+lev['asset']
                if k not in assets:
                    b=local(k);req(len(b)==lev['bytes'] and sha(b)==lev['sha256'],'Asset mismatch');assets.add(k)
        req(seen=={(a,b,m,p) for a,e in epi.items() for b in e['budgets'] for m,p in POLICIES},'Incomplete deployment matrix')
        req(len(pairs)==report['distinct_episode_allocation_pairs']==82,'Physical plan mismatch')
        cells={sha(canon([a,arm])):dict(episode=a,allocation=arm,decision_indices=ix) for (a,arm),ix in sorted(pairs.items())}
        pre=mod(root/PRE,PRE_PIN); inv=mod(root/ISCRIPT,INV_SCRIPT)
        plan=dict(protocol=P,script_sha256=digest(__file__),audit_archive_sha256=AUDIT,decision_manifest_sha256=DECISION,source_inventory_manifest_sha256=INV_PIN,source_repo=inventory['repo'],source_revision=inventory['revision'],source_file_sha256=inventory['source_file_sha256'],model=MODEL,model_digest=DIGEST,options=dict(temperature=0,seed=2026,num_ctx=32768,num_predict=512),think=False,episode_metadata=epi,cells=cells,logical_decisions=957,physical_call_cap=82,scoring_rule=RUBRIC,primary='Episode-equal mean of three equally weighted budget-wise correctness differences: reference_directed certified minus fixed_reference. Same episode-allocation shares one outcome; identical pairs cancel exactly even if unknown. Unknown outcomes [0,1], aggregate sharp interval by coefficients of each unique outcome. No independent budget-node samples.',secondary='Paired contrasts vs four matched certified acquisition baselines, ungated policies, memory costs; exploratory descriptive. Episode-level differences and uncertainty; no population or transfer certificate. No conditioning primary estimate on successful calls or certified subset.',failure_rule='Any attempted failure/interruption/length cap/near-context flagged consumes its slot and remains [0,1]; no retry or replacement. Same 32768/512 settings and render as support. One locked source QA per episode, no oracle allocation, no extra model judge.',protocol_deviation=report['protocol_deviation'],context_certified=False,independent_semantic_review=False,official_qa_fields_used_at_prepare=0)
    return plan,histories,pre,inv

def load_qa(plan,inv,fetch):
    # Only after plan/state written. Validate all source files and selected records before any model call.
    data={}
    for task in sorted({e['task'] for e in plan['episode_metadata'].values()}):
        b=fetch(task);req(sha(b)==plan['source_file_sha256'][task],'Official source bytes changed');v=json.loads(b);req(isinstance(v,list),'Source schema');ids=[str(x['id']) for x in v];req(len(ids)==len(set(ids)),'Duplicate trajectory ID');data[task]=dict(zip(ids,v))
    qa={}
    for a,e in plan['episode_metadata'].items():
        record=data[e['task']][e['trajectory_id']];meta=inv.inspect(e['task'],record);req(meta['history_sha256']==e['history_sha256'] and meta['questions_count']==meta['eligible_question_metadata_count']==1,'Official history/QA mismatch')
        q=record['questions'][e['question_index']];req(q.get('timestamp') is None and not inv.media_paths(q.get('media')),'Ineligible QA')
        text=q['question'];gold=q['answer'];req(isinstance(text,str) and text.strip() and isinstance(gold,str) and gold.strip(),'Unexpected question/answer format; stop before inference')
        qa[a]=dict(question=text,reference_answer=gold)
    return qa

def body(root,plan,histories,pre,key,qa):
    c=plan['cells'][key];a=c['episode'];arm=c['allocation'];h=histories[a];imgs=[]
    for im,s in zip(h['images'],arm):
        if s=='D':continue
        lev=im['levels'][s];b=(root/(MEDIA+lev['asset'])).read_bytes();req(sha(b)==lev['sha256'] and len(b)==lev['bytes'],'Payload mismatch');imgs.append(base64.b64encode(b).decode())
    return dict(model=plan['model'],messages=[dict(role='user',content=pre.render(h,arm,qa[a]['question'],a),images=imgs)],stream=False,think=False,options=plan['options'],keep_alive='5m')

def classify(raw):
    pt=raw.get('prompt_eval_count');gt=raw.get('eval_count');ans=raw.get('message',{}).get('content');req(raw.get('model')==MODEL and raw.get('done') is True and type(pt) is int and pt>0 and type(gt) is int and 0<=gt<=512 and isinstance(ans,str),'Unexpected model response')
    flag=raw.get('done_reason')!='stop' or gt>=512 or pt+gt>=32768-1536
    return dict(status='context_flagged' if flag else 'awaiting_score',prompt_tokens=pt,generated_tokens=gt,done_reason=raw.get('done_reason'),answer_sha256=sha(ans.encode()),**({'interval':[0,1]} if flag else {}))
def summarize(plan,s):
    c=collections.Counter(x['status'] for x in s['cells'].values());return dict(status='official_qa_settled' if all(x['status'] in FINAL for x in s['cells'].values()) and s['active_batch'] is None else 'official_qa_in_progress',logical_decisions=957,physical_reserved=82,physical_attempts=82-c['queued'],statuses=dict(c),batches=len(s['batches']),active_batch=s['active_batch']['batch'] if s['active_batch'] else None,official_qa_records_loaded=0 if s['qa_sha256'] is None else 29,official_qa_fields_used=0 if s['qa_sha256'] is None else 58,known_prompt_tokens=sum(x.get('prompt_tokens',0) for x in s['cells'].values()),known_generated_tokens=sum(x.get('generated_tokens',0) for x in s['cells'].values()),known_inference_seconds=sum(x.get('seconds',0) for x in s['cells'].values()),context_certified=False)

def validate(out,plan,s):
    req(s['plan_sha256']==digest(out/'plan.json') and set(s['cells'])==set(plan['cells']),'State plan mismatch')
    seen=set()
    for b in s['batches']:
        i=b["batch"]
        req(not (seen & set(b['keys'])) and len(set(b['keys']))==len(b['keys']),'Duplicate batch cell');seen.update(b['keys'])
        req(digest(out/f'packets/packet_{i:03d}.json')==b['packet_sha256'] and digest(out/f'scores/scores_{i:03d}.json')==b['scores_sha256'],'Closed batch hash mismatch')
        p=read(out/f'packets/packet_{i:03d}.json');sc=read(out/f'scores/scores_{i:03d}.json');items={v['item_id']:v for v in p['items']};rows={v['item_id']:v for v in sc['rows']};req(len(items)==len(p['items'])==len(rows)==len(sc['rows']) and set(items)==set(rows),'Score coverage')
        req(set(items)=={k for k in b['keys'] if s['cells'][k]['status'] in ('scored','uncertain')},'Closed batch coverage')
        for k,v in rows.items():
            x=s['cells'][k];req(v['verdict']==x['verdict'] and v['answer_sha256']==x['answer_sha256']==items[k]['answer_sha256']==sha(items[k]['answer'].encode()) and x['interval']==INTERVAL[v['verdict']],'Score binding')
    req([b['batch'] for b in s['batches']]==list(range(len(s['batches']))),'Batch order')
    active=s['active_batch'];ak=set(active['keys']) if active else set();req(not (seen & ak) and (not active or active['batch']==len(s['batches'])),'Active batch overlap')
    for k,x in s['cells'].items():
        req(x['status'] in FINAL|{'queued','started','awaiting_score'},'Unknown status');req(k in seen|ak or x['status']=='queued','Unreserved attempt');req(k not in seen or x['status'] in FINAL,'Unsettled closed batch')
        if 'raw_sha256' in x:req(digest(out/f'raw/{k}.json')==x['raw_sha256'],'Raw hash mismatch')
        if x['status'] in FINAL-{'scored','uncertain'}:req(x['interval']==[0,1],'Invalid anomaly interval')
    if s['qa_sha256'] is not None:req(digest(out/'qa_private.json')==s['qa_sha256'],'QA hash mismatch')

def close(out,s,sc):
    b=s['active_batch'];req(b is not None,'No active batch');n=b['batch'];p=out/f'packets/packet_{n:03d}.json';packet=read(p);req(packet['protocol']==P and packet['batch']==n and packet['plan_sha256']==s['plan_sha256'] and packet['rubric']==RUBRIC,'Packet provenance');req(sc['protocol']==P and sc['batch']==n and sc['packet_sha256']==digest(p) and sc['independent_review'] is False and isinstance(sc['reviewer'],str) and sc['reviewer'].strip(),'Score provenance')
    rows={v['item_id']:v for v in sc['rows']};items={v['item_id']:v for v in packet['items']};req(len(items)==len(packet['items']) and len(rows)==len(sc['rows']) and set(rows)==set(items)=={k for k in b['keys'] if s['cells'][k]['status']=='awaiting_score'},'Score rows mismatch')
    plan=read(out/'plan.json');qa=read(out/'qa_private.json')
    for k,i in items.items():
        q=qa[plan['cells'][k]['episode']];req(i['question']==q['question'] and i['reference_answer']==q['reference_answer'] and sha(i['answer'].encode())==i['answer_sha256'],'Packet QA/answer binding')
    prior={}
    # Same question/reference/answer must be scored consistently, including across batches.
    for old in s['batches']:
        pp=read(out/f"packets/packet_{old['batch']:03d}.json")
        for v in pp['items']:prior[(v['question'],v['reference_answer'],v['answer_sha256'])]=s['cells'][v['item_id']]['verdict']
    for k,v in rows.items():
        i=items[k];x=s['cells'][k];label=v['verdict'];req(label in INTERVAL and v['answer_sha256']==i['answer_sha256']==x['answer_sha256']==sha(read(out/f'raw/{k}.json')['message']['content'].encode()) and isinstance(v['reason'],str) and v['reason'].strip(),'Invalid score row');t=(i['question'],i['reference_answer'],i['answer_sha256']);req(t not in prior or prior[t]==label,'Identical QA/answer score conflict');prior[t]=label
    for k,v in rows.items():
        label=v['verdict'];s['cells'][k].update(status='uncertain' if label=='uncertain' else 'scored',verdict=label,interval=INTERVAL[label])
    f=out/f'scores/scores_{n:03d}.json';save(f,sc);s['batches'].append(dict(batch=n,keys=b['keys'],packet_sha256=digest(p),scores_sha256=digest(f)));s['active_batch']=None;save(out/'state.json',s)

def infer(root,out,plan,s,histories,pre,qa,limit,call):
    req(1<=limit<=24,'Batch limit must be 1..24')
    if s['active_batch'] is None:
        keys=sorted(k for k,x in s['cells'].items() if x['status']=='queued')[:limit];req(keys,'No queued QA');s['active_batch']=dict(batch=len(s['batches']),keys=keys);save(out/'state.json',s)
    b=s['active_batch'];n=b['batch'];p=out/f'packets/packet_{n:03d}.json'
    if p.exists():
        if not read(p)['items']:close(out,s,dict(protocol=P,batch=n,packet_sha256=digest(p),reviewer='no scoreable outputs',independent_review=False,rows=[]))
        else:print('Existing score packet:',p)
        return
    pre.model_check(call)
    for k in b['keys']:
        x=s['cells'][k]
        if x['status']=='started':
            x.update(status='interrupted',interval=[0,1]);f=out/f'raw/{k}.json'
            if f.exists():x['raw_sha256']=digest(f)
            save(out/'state.json',s)
        if x['status']!='queued':continue
        reqbody=body(root,plan,histories,pre,k,qa);x.update(status='started',request_sha256=sha(canon(reqbody)));save(out/'state.json',s);t=time.monotonic()
        try:
            raw=call('/api/chat',reqbody);f=out/f'raw/{k}.json';save(f,raw);x['raw_sha256']=digest(f);x.update(classify(raw));x['seconds']=time.monotonic()-t;save(out/'state.json',s);print(k[:12],x['status'],flush=True)
        except Exception as exc:
            x.update(status='failed',interval=[0,1],seconds=time.monotonic()-t,error_type=type(exc).__name__);save(out/'state.json',s);print('Call failed; reservation consumed. Run infer again to continue without retry.',flush=True);return
    pre.model_check(call);items=[]
    for k in b['keys']:
        x=s['cells'][k]
        if x['status']!='awaiting_score':continue
        q=qa[plan['cells'][k]['episode']];ans=read(out/f'raw/{k}.json')['message']['content'];req(sha(ans.encode())==x['answer_sha256'],'Answer hash mismatch');items.append(dict(item_id=k,**q,answer=ans,answer_sha256=x['answer_sha256']))
    save(p,dict(protocol=P,batch=n,plan_sha256=s['plan_sha256'],rubric=RUBRIC,items=items));print(json.dumps(dict(status='score_packet_ready',batch=n,items=len(items),packet=str(p),packet_sha256=digest(p)),indent=2))
    if not items:close(out,s,dict(protocol=P,batch=n,packet_sha256=digest(p),reviewer='no scoreable outputs',independent_review=False,rows=[]))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','infer','import-scores','status']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--audit',type=Path,default=Path.home()/'Downloads/step28_decision_audit_v1.zip');ap.add_argument('--limit',type=int,default=24);ap.add_argument('--scores',type=Path);args=ap.parse_args();root=args.root.resolve();out=root/OUT;plan,h,pre,inv=setup(root,args.audit)
    if args.action=='prepare':
        req(not out.exists(),'Output already exists; preserve it');out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'lock';d.mkdir();save(d/'plan.json',plan);save(d/'state.json',dict(plan_sha256=digest(d/'plan.json'),qa_sha256=None,cells={k:dict(status='queued') for k in plan['cells']},batches=[],active_batch=None));d.rename(out)
        print(json.dumps(dict(status='official_qa_plan_locked',plan_sha256=digest(out/'plan.json'),decision_manifest_sha256=DECISION,episodes=29,logical_decisions=957,physical_reserved=82,model_calls=0,official_qa_fields_used=0,output=str(out)),indent=2));return
    req(read(out/'plan.json')==plan,'Locked plan changed; stop')
    with exclusive(out):
        s=read(out/'state.json');validate(out,plan,s)
        if args.action=='infer':
            if s['qa_sha256'] is None:
                from huggingface_hub import hf_hub_download
                def fetch(task):return Path(hf_hub_download(plan['source_repo'],task,repo_type='dataset',revision=plan['source_revision'])).read_bytes()
                qa=load_qa(plan,inv,fetch);save(out/'qa_private.json',qa);s['qa_sha256']=digest(out/'qa_private.json');save(out/'state.json',s)
            else:qa=read(out/'qa_private.json')
            infer(root,out,plan,s,h,pre,qa,args.limit,pre.api)
        elif args.action=='import-scores':req(args.scores is not None,'--scores required');close(out,s,read(args.scores))
        validate(out,plan,s);print(json.dumps(summarize(plan,s),indent=2))
if __name__=='__main__':main()
