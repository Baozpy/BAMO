#!/usr/bin/env python3
"""H8e.2: lock all 898 prospective reward requests, collect only h8ep01 (240).
No target QA, no model calls in plan/self-test, no retry, no changes to prior outputs.
Uses unchanged H7/H7e acquisition and scoring functions.
"""
import argparse, base64, collections, json, sys, tempfile
from pathlib import Path
import run_h8_probe_generation as gen
import lock_h8_semantic_review as sem

HERE=Path(__file__).resolve().parent
# Normal repository layout; second path permits isolated verification here.
sys.path.insert(0,str(HERE.parent/'h7e'))
import acquire_h7e_target_rewards as runner
base=runner.base
PROTOCOL='bamo-h8-proxy-reward-pilot-v1'
PILOT='h8ep01'; TOTAL=240
ROOT=Path('results/memgallery')
SOURCE_LOCK='bac403b3bbd8c432406d6746eddbdd5a388b83a5e33bbcc7ea0418e709cf7631'
SOURCE_MANIFEST='4cbf5c193785f921f122ba349f1b54231ea919d452ea8081be484a46ad23ebc0'
DIAG_SHA='b694cb194dad7a555155a50bcce676ceacc4299b9723fd9cc8cc3466acfb76f7'
RUNNER_SHA='4700c6ae8cf3943d78a0f81ad92fc419c431615cac92c618fc6293536cc5eee3'
SEM_SHA='4c716a9d8f9da41483b8a24abf958f7fe39f51a7bf4bb10043ad143a9f9ff1f5'
require,sha,digest,load,dump=gen.require,gen.sha,gen.digest,gen.load,gen.dump

def setup():
    require(digest(Path(runner.__file__))==RUNNER_SHA,'H7e runner changed')
    require(digest(Path(sem.__file__))==SEM_SHA,'Semantic lock script changed')
    require(digest(Path(gen.__file__))==sem.ex.GEN_SHA,'H8d runner changed')
    runner.verify_base(); base.PROTOCOL=PROTOCOL; runner.PROTOCOL=PROTOCOL; runner.TOTAL=TOTAL
    require(base.OPTIONS==dict(num_ctx=8192,num_predict=512,seed=2026,temperature=0),'Unexpected answer-model options')

def render(root,ep,arm,q):
    d=root/ep
    b=(d/'prefixes'/f'{arm["arm_id"]}.txt').read_bytes()
    require(b.endswith(b'\n\nEvaluation question: '),'Unexpected prefix suffix')
    content=(b+q['question'].encode()+b'\nAnswer:').decode()
    images=[]
    for h in arm['image_hashes']:
        raw=(d/'images'/f'{h}.jpg').read_bytes();require(sha(raw)==h,'Image hash changed')
        images.append(base64.b64encode(raw).decode())
    msg=dict(role='user',content=content)
    if images: msg['images']=images
    return dict(model=base.MODEL,stream=False,think=False,messages=[msg],options=base.OPTIONS)

class Pool:
    def __init__(self,root,locked,groups,arms,source_hashes):
        self.root=root; self.cells={};self.probes={};self.arms=arms;self.by={r['review_id']:r for r in locked}
        require(len(self.by)==len(locked)==70,'Probe inventory')
        require(groups==sem.exact_groups(locked) and len(groups)==62,'Exact group inventory')
        self.all_cells={}; self.full_rows=[]
        for g in groups:
            rs=[self.by[i] for i in g['review_ids']]; q=rs[0]; ep=q['episode_alias']
            require(all(r['episode_alias']==ep for r in rs),'Cross-episode group')
            for arm in arms[ep]:
                k=ep+'/'+arm['arm_id']+'_'+g['query_key'];require(k not in self.all_cells,'Duplicate cell')
                b=base.canon(render(root,ep,arm,q))
                for r in rs:
                    require(base.canon(render(root,ep,arm,r))==b,'Nonidentical shared request')
                    require(all(r[f]==q[f] for f in ('question','reference_answer','rubric','rubric_type')),'Nonidentical scoring')
                x=dict(episode=ep,arm_id=arm['arm_id'],query_key=g['query_key'],review_ids=g['review_ids'],request_sha256=sha(b),memory_bytes=arm['memory_bytes'])
                self.all_cells[k]=x
                if ep==PILOT: self.cells[k]=x;self.probes[k]=q
        require(len(self.all_cells)==898 and len(self.cells)==TOTAL,'Physical cell count mismatch')
        require(sum(len(x['review_ids']) for x in self.all_cells.values())==1014,'Logical count mismatch')
        require(sum(len(x['review_ids']) for x in self.cells.values())==272,'Pilot logical count mismatch')
        self.order=sorted(self.cells,key=lambda k:(sha(('BAMO-H8-REWARD-PILOT-v1|'+k).encode()),k))
        self.full_rows=[dict(cell_key=k,**v) for k,v in sorted(self.all_cells.items())]
        self.lock=dict(protocol=PROTOCOL,source_hashes=source_hashes,model=base.MODEL,digest=base.DIGEST,options=base.OPTIONS,think=False,pilot_episode=PILOT,order_sha256=sha(base.canon(self.order)),full_plan_sha256=sha(base.canon(self.full_rows)),script_sha256=digest(Path(__file__)),h7e_runner_sha256=RUNNER_SHA,h7_runner_sha256=runner.RUNNER_SHA)
    def body(self,k):
        x=self.cells[k]; arm=next(a for a in self.arms[x['episode']] if a['arm_id']==x['arm_id'])
        b=render(self.root,x['episode'],arm,self.probes[k]);require(sha(base.canon(b))==x['request_sha256'],'Request bytes changed')
        return b
    def verify_protocol(self):
        # Recheck lock files before each request, (the full private plan is checked at each process start).
        for p,h in self.lock['source_hashes'].items(): require(digest(Path(p))==h,'Input lock changed: '+p)
    def plan(self): return dict(lock=self.lock,all_cells=self.full_rows,pilot_order=self.order)

def actual_pool(a):
    gen.validate(a.pool,a.selection)
    s,_=gen.locked_tree(a.semantic,SOURCE_LOCK,SOURCE_MANIFEST,6)
    require(s['status']=='semantic_review_locked_reward_plan_pending','Wrong semantic state')
    require(digest(a.diagnosis/'summary.json')==DIAG_SHA,'Diagnosis summary mismatch')
    ds=load(a.diagnosis/'summary.json');require(ds['source_summary_sha256']==SOURCE_LOCK and ds['model_calls']==0,'Diagnosis linkage mismatch')
    p,d=sem.review_inputs(a.archive,a.decisions);by,rr,ru,cl=sem.verify_decisions(p,d)
    locked=load(a.semantic/'locked_probes.json');groups=load(a.semantic/'exact_query_groups.json')
    require({r['review_id'] for r in locked}==set(ru),'Passed inventory mismatch')
    for r in locked:
        i=r['review_id'];require(all(r[k]==v for k,v in by[i].items()) and all(r[k]==v for k,v in ru[i].items()) and r['semantic_cluster']==cl[i] and r['semantic_pass'] is True,'Locked QA/rubric mismatch')
    arms={e:load(a.pool/e/'allocations.json') for e in sem.EPISODES}
    for x in ds['reward_sizing']:
        e=x['episode'];require(len(arms[e])==x['arms'] and {m:sum(r['episode_alias']==e and r['method']==m for r in locked) for m in gen.METHODS}==x['valid_by_method'],'Method/arm inventory mismatch')
    paths=[a.pool/'summary.json',a.pool/'manifest.json',a.selection/'summary.json',a.selection/'manifest.json',a.semantic/'summary.json',a.semantic/'manifest.json',a.semantic/'locked_probes.json',a.semantic/'exact_query_groups.json',a.diagnosis/'summary.json',a.archive,a.decisions]
    # Store absolute paths to protect against accidental cwd changes; no paths in scoring packets.
    source={str(p.resolve()):digest(p) for p in paths}
    pool=Pool(a.pool,locked,groups,arms,source)
    require(collections.Counter(x['episode'] for x in pool.all_cells.values())=={'h8ep01':240,'h8ep02':196,'h8ep03':154,'h8ep04':70,'h8ep05':238},'Episode call count mismatch')
    return pool

def report(pool,s,out):
    rr=[]; logical=[]
    for k in pool.order:
        x=pool.cells[k];r=s['cells'].get(k,{});lo,hi=r.get('interval',[0.,1.]);st=r.get('status','unattempted')
        row=dict(cell_key=k,**x,status=st,lower=lo,upper=hi,prompt_tokens=r.get('prompt_tokens'),generated_tokens=r.get('generated_tokens'),seconds=r.get('seconds'),context_flags=runner.flags(r))
        rr.append(row)
        for i in x['review_ids']: logical.append(dict(review_id=i,method=pool.by[i].get('method'),arm_id=x['arm_id'],source_cell_key=k,lower=lo,upper=hi,status=st))
    cnt=collections.Counter(r['status'] for r in rr);att=[r for r in rr if r['status'] not in ('queued','unattempted')];b=base.pending(s)
    res=dict(protocol=PROTOCOL,scope='posthoc h8ep01 feasibility pilot only; not representative of all five episodes; reported context not certified',counts={k:cnt[k] for k in ('unattempted','queued','started','failed','answered','scored')},attempted=len(att),physical_cells=TOTAL,logical_cells=len(logical),full_prospective_calls=898,exact=sum(r['lower']==r['upper'] for r in rr),logical_exact=sum(r['lower']==r['upper'] for r in logical),context_flagged=sum(bool(r['context_flags']) for r in rr),pending_batch=None if b is None else dict(number=b['number'],status=b['status'],reserved=len(b['selected'])),cost={k:dict(known_sum=sum(r[k] for r in att if r[k] is not None),missing=sum(r[k] is None for r in att)) for k in ('prompt_tokens','generated_tokens','seconds')},order_sha256=pool.lock['order_sha256'],full_plan_sha256=pool.lock['full_plan_sha256'],model_calls=len(att))
    dump(out/'reward_intervals.json',rr);dump(out/'logical_reward_intervals.json',logical);dump(out/'summary.json',res);print(json.dumps(res,indent=2),flush=True);return res

def test(a):
    p,d=sem.review_inputs(a.archive,a.decisions);by,rr,ru,cl=sem.verify_decisions(p,d)
    locked=[{**by[i],**ru[i], 'semantic_cluster':cl[i]} for i in sorted(ru)]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)/'pool';arms={}
        for ep,n in zip(sem.EPISODES,(16,14,14,14,14)):
            t=root/ep/'prefixes';t.mkdir(parents=True);arms[ep]=[]
            for j in range(n):
                aid=f'A{j:02d}';(t/f'{aid}.txt').write_text(f'Mock allocation {aid}\n\nEvaluation question: ');arms[ep].append(dict(arm_id=aid,image_hashes=[],memory_bytes=j))
        pool=Pool(root,locked,sem.exact_groups(locked),arms,{})
        calls=[];out=Path(td)/'run'
        def mock(endpoint,body=None,timeout=1):
            if endpoint=='/api/tags':return {'models':[dict(name=base.MODEL,digest=base.DIGEST)]}
            calls.append(sha(base.canon(body)))
            if len(calls)==2:raise OSError('Mock transport failure')
            return dict(model=base.MODEL,done=True,done_reason='stop',message={'content':'Mock answer'},prompt_eval_count=100,eval_count=4)
        s=runner.checked_state(pool,out)
        runner.run(pool,s,out,TOTAL,80,1,requester=mock)
        s=runner.checked_state(pool,out);require(len(calls)==2 and sum(r['status']=='queued' for r in s['cells'].values())==78,'Fail-stop test')
        for j in range(3):
            runner.run(pool,s,out,TOTAL,80,1,requester=mock);s=runner.checked_state(pool,out)
            b=base.pending(s);pkt,mp=base.packet(pool,s,b)
            require(all(set(x)=={'response_id','question','reference_answer','rubric','rubric_type','answer'} for x in pkt['answers']),'Scoring packet leaked private data')
            dec=dict(protocol=PROTOCOL,packet_id=pkt['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp]);f=Path(td)/'decision.json';dump(f,dec);base.ingest(pool,s,out,f);s=runner.checked_state(pool,out)
        res=report(pool,s,out);require(len(calls)==240 and res['exact']==239 and res['counts']['failed']==1,'Mock final counts')
        require(calls==[pool.cells[k]['request_sha256'] for k in pool.order] and len(set(calls))==224,'Mock request order or body sharing inventory mismatch')
    print('H8 pilot self-test passed: actual 70 QA/rubrics, 898 prospective cells, synthetic prefixes, 240 mock attempts, 239 exact, failure/resume, blind scoring. No real inference.')

def main():
    setup();p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','self-test','check','infer','ingest','status']);p.add_argument('--decisions',type=Path);p.add_argument('--batch-size',type=int,default=80);p.add_argument('--timeout',type=int,default=600);p.add_argument('--ack-context-flags',action='store_true')
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/bamo_h8_blind_semantic_review_v1.zip');p.add_argument('--semantic-decisions',dest='review_decisions',type=Path,default=Path.home()/'Downloads/h8_semantic_review_decisions_v1.json')
    a=p.parse_args();score=a.decisions;a.decisions=a.review_decisions
    if a.action=='self-test':test(a);return
    a.pool=ROOT/'h8_allocation_evidence_v1';a.selection=ROOT/'h8_evidence_selection_v1';a.semantic=ROOT/'h8_semantic_lock_v1';a.diagnosis=ROOT/'h8_probe_failure_diagnosis_v1';out=ROOT/'h8_reward_pilot_v1'
    pool=actual_pool(a);planfile=out/'request_plan_private.json'
    with base.locked(out):
        if a.action=='plan':
            if planfile.exists():require(load(planfile)==pool.plan(),'Existing plan differs')
            else:require(not (out/'state.json').exists(),'State without plan');dump(planfile,pool.plan())
            print(json.dumps(dict(protocol=PROTOCOL,full_prospective_calls=898,full_logical_cells=1014,pilot_episode=PILOT,pilot_calls=240,pilot_logical_cells=272,pilot_distinct_request_bodies=len({x['request_sha256'] for x in pool.cells.values()}),full_distinct_request_bodies=len({x['request_sha256'] for x in pool.all_cells.values()}),request_plan_sha256=digest(planfile),order_sha256=pool.lock['order_sha256'],model_calls=0),indent=2));return
        require(planfile.exists() and load(planfile)==pool.plan(),'Run plan first or plan changed')
        if a.action=='check':runner.health();print('Ollama model digest verified; no chat calls.');return
        s=runner.checked_state(pool,out)
        if a.action=='infer':runner.run(pool,s,out,TOTAL,a.batch_size,a.timeout,ack_context=a.ack_context_flags)
        elif a.action=='ingest':require(score is not None,'Provide --decisions score file');base.ingest(pool,s,out,score)
        s=runner.checked_state(pool,out);report(pool,s,out)

if __name__=='__main__':main()
