#!/usr/bin/env python3
"""Collect locked H7e target rewards once per cell, with fail-stop and blind scoring.
This wrapper uses the unchanged H7 acquisition runner's serialization and scoring
validation. It never writes to the H7c collection, target input lock, or proxy policy.
"""
import argparse
import base64
import json
import sys
import tempfile
import time
import urllib.error
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import acquire_h7_rewards as base

PROTOCOL = 'bamo-h7e-target-reward-collection-v1'
RUNNER_SHA = 'ec442da0ada9fb294ca1c11781626502a18b94327006d3210baf2c92d6cba373'
MANIFEST_SHA = 'e67c5aaf5319b5cdfd047548e222b47d62d4080c6e2e95794514d7681601d733'
SUMMARY_SHA = 'c61d65ebba521e81158de0f31302ed5ef96a344632b42109098a1dfa58e2848d'
TARGETS_SHA = '6982d9fd01631f18a5f5cc79f0dd3785f330208c4f6c19e50333103a3a4afdda'
CELLS_SHA = 'c6d775cd1960ad6cac7dfb7ff827544c31540d2c1f4f616dd8dfbac546f9dc5b'
PROTOCOL_SHA = 'a5db21a07832ef4254fbda13ff5aa6c7845c4a78672dec762c0867e4db2ab632'
DECISION_SHA = '1c4abc5956bd7412a5a3d3b1bd137797f201d31904851bf8c9adb31407cb52ff'
INPUT = Path('results/memgallery/h7e_target_inputs_v1')
OUT = Path('results/memgallery/h7e_target_rewards_v1')
TOTAL = 164
BATCH_LIMIT = 100

check, sha, canon, load, save = base.check, base.sha, base.canon, base.load, base.save


def verify_base():
    check(sha(Path(base.__file__).read_bytes()) == RUNNER_SHA, 'Original runner hash differs; do not edit H7c runner')
    # The imported helpers use their module's protocol constant for packet and score
    # envelopes. Set it in this process only, not in the original file.
    base.PROTOCOL = PROTOCOL


class TargetPool:
    def __init__(self, root, protocol_dir):
        self.root = root.resolve()
        self.protocol_dir = protocol_dir.resolve()
        check(sha((self.root/'manifest.json').read_bytes()) == MANIFEST_SHA, 'Target input manifest differs')
        manifest = load(self.root/'manifest.json')
        check(len(manifest) == 184, 'Unexpected manifest size')
        actual = {str(f.relative_to(self.root)) for f in self.root.rglob('*') if f.is_file()}
        check(actual == set(manifest) | {'manifest.json'}, 'Unexpected/missing input file')
        for name, h in manifest.items():
            check(sha((self.root/name).read_bytes()) == h, 'Changed input: '+name)
        for name, h in [('summary.json', SUMMARY_SHA), ('locked_targets.json', TARGETS_SHA), ('cells.json', CELLS_SHA)]:
            check(manifest[name] == h, 'Input lock mismatch: '+name)
        self.verify_protocol()
        s = load(self.root/'summary.json')
        check(s['status']=='target_rubrics_and_inputs_locked' and s['planned_cells']==TOTAL and s['cells_by_subset']=={'novel':94,'overlap':70}, 'Wrong target summary')
        self.configs = {f'ep{i:02d}': h for i,h in enumerate(base.LOCKS,1)}
        check(s['config_hashes']==self.configs and s['decision_lock_sha256']==DECISION_SHA and s['protocol_sha256']==PROTOCOL_SHA, 'Source locks changed')
        self.arms = load(self.root/'allocations.json')
        targets = load(self.root/'locked_targets.json')
        by_target = {t['target_id']:t for t in targets}
        check(len(by_target)==len(targets)==11 and set(by_target)=={f'T{i:03d}' for i in range(1,13) if i!=4}, 'Target inventory changed')
        check(Counter(t['subset'] for t in targets)=={'novel':6,'overlap':5}, 'Subset mismatch')
        for t in targets:
            check(set(t['rubric'])=={'criterion_1','criterion_2'} and t['rubric_type'] in ('atomic','content'), 'Rubric mismatch')
        check(set(self.arms)==set(self.configs), 'Episode inventory mismatch')
        arm_map={ep:{a['arm_id']:a for a in aa} for ep,aa in self.arms.items()}
        for ep, (na,_) in zip(self.configs,base.DIMS):
            check(len(self.arms[ep])==len(arm_map[ep])==na, 'Arm count mismatch')
        self.cells={}; self.probes={}; self.prompts={}
        for x in load(self.root/'cells.json'):
            ep=x['episode_alias']; tid=x['target_id']; aid=x['arm_id']; cid=x['cell_id']; k=ep+'/'+cid
            t=by_target[tid]; a=arm_map[ep][aid]
            check(k not in self.cells and cid==aid+'_'+tid and t['episode_alias']==ep and t['subset']==x['subset'], 'Cell identity mismatch')
            check(x['memory_bytes']==a['memory_bytes'] and x['image_hashes']==a['image_hashes'], 'Arm cost or image mismatch')
            check(x['prompt_path']==f'prompts/{ep}/{cid}.txt', 'Prompt path mismatch')
            b=(self.root/x['prompt_path']).read_bytes()
            check(sha(b)==x['prompt_sha256'] and len(b)==x['prompt_bytes'] and b.endswith(('\n\nEvaluation question: '+t['question']+'\nAnswer:').encode()), 'Prompt mismatch')
            self.cells[k]=x; self.probes[k]=t
            for h in x['image_hashes']:
                check(manifest['images/'+h+'.jpg']==h, 'Image lock mismatch')
        expected={t['episode_alias']+'/'+a['arm_id']+'_'+t['target_id'] for t in targets for a in self.arms[t['episode_alias']]}
        check(set(self.cells)==expected and len(expected)==TOTAL, 'Incomplete Cartesian target matrix')
        check(Counter(x['subset'] for x in self.cells.values())=={'novel':94,'overlap':70}, 'Cell subset mismatch')
        # Lock a reward-independent hash order before any target inference.
        self.order=sorted(self.cells,key=lambda k:(sha(('BAMO-H7E-TARGET-v1|'+k).encode()),k))
        self.lock=dict(protocol=PROTOCOL,manifest_sha256=MANIFEST_SHA,targets_sha256=TARGETS_SHA,cells_sha256=CELLS_SHA,protocol_sha256=PROTOCOL_SHA,prequery_decision_sha256=DECISION_SHA,configs=self.configs,model=base.MODEL,digest=base.DIGEST,options=base.OPTIONS,think=False,runner_sha256=RUNNER_SHA,order_sha256=sha(canon(self.order)),script_sha256=sha(Path(__file__).read_bytes()))

    def verify_protocol(self):
        check(sha((self.protocol_dir/'h7e_target_protocol.json').read_bytes())==PROTOCOL_SHA,'Target protocol changed')
        check(sha((self.protocol_dir/'h7e_prequery_decisions.json').read_bytes())==DECISION_SHA,'Pre-query decisions changed')
        p=load(self.protocol_dir/'h7e_target_protocol.json')['answer_model']
        check(p==dict(name=base.MODEL,digest=base.DIGEST,think=False,**base.OPTIONS),'Model contract mismatch')

    def body(self,k):
        x=self.cells[k]; b=(self.root/x['prompt_path']).read_bytes()
        check(sha(b)==x['prompt_sha256'] and len(b)==x['prompt_bytes'],'Prompt changed before request')
        msg=dict(role='user',content=b.decode())
        images=[]
        for h in x['image_hashes']:
            b=(self.root/'images'/f'{h}.jpg').read_bytes()
            check(sha(b)==h,'Image changed before request'); images.append(base64.b64encode(b).decode())
        if images: msg['images']=images
        return dict(model=base.MODEL,stream=False,think=False,messages=[msg],options=base.OPTIONS)


def health(requester=base.request):
    z=requester('/api/tags',timeout=30)
    models=[m for m in z['models'] if base.MODEL in (m.get('name'),m.get('model'))]
    check(len(models)==1 and models[0].get('digest')==base.DIGEST,'Installed model digest mismatch')


def checked_state(pool,out):
    s=base.state(pool,out)
    valid={'queued','started','failed','answered','scored'}
    check(all(r['status'] in valid for r in s['cells'].values()),'Invalid cell status')
    check(sum(b['status']!='closed' for b in s['batches'])<=1 and all(b['status']=='closed' for b in s['batches'][:-1]),'Invalid pending batches')
    for b in s['batches']:
        check(b['status'] in ('running','awaiting_scores','closed') and 1<=len(b['selected'])<=BATCH_LIMIT,'Invalid batch')
        if b['status']=='closed':
            check(all(s['cells'][k]['status'] in ('failed','scored') for k in b['selected']),'Closed batch incomplete')
            if 'packet_id' in b:
                p,mp=base.packet(pool,s,b); d=load(out/f"batch_{b['number']:03d}"/'score_decisions.json')
                check(d['protocol']==PROTOCOL and len(d['rows'])==len(mp) and {r['response_id'] for r in d['rows']}==set(mp),'Closed score inventory changed')
            else: check(all(s['cells'][k]['status']=='failed' for k in b['selected']),'Missing closed score packet')
        if b['status']=='awaiting_scores':
            check(all(s['cells'][k]['status'] in ('answered','failed') for k in b['selected']),'Pending scoring status mismatch')
            p,mp=base.packet(pool,s,b); bd=out/f"batch_{b['number']:03d}"
            check(p==load(bd/'scoring_packet.json') and mp==load(bd/'scoring_mapping_private.json') and p['packet_id']==b['packet_id'],'Pending packet changed')
    return s


def flags(r):
    p=r.get('prompt_tokens'); g=r.get('generated_tokens'); f=[]
    if type(p) is int and type(g) is int:
        if p==0: f.append('zero_prompt_count')
        if p>=7680: f.append('prompt_boundary')
        if p+g>=8192: f.append('context_boundary')
        if g>=512: f.append('generation_boundary')
    if r.get('done_reason') not in (None,'stop'): f.append('non_stop_termination')
    return f


def run(pool,s,out,cap,batch,timeout,requester=base.request,ack_context=False):
    check(1<=cap<=TOTAL and 1<=batch<=BATCH_LIMIT and len(s['cells'])<=cap,'Invalid cumulative cap or batch size')
    b=base.pending(s)
    if b and b['status']=='awaiting_scores':
        print('Upload only:',out/f"batch_{b['number']:03d}"/'scoring_packet.json'); return
    if not b and len(s['cells'])==cap: print('Cap reached.'); return
    check(ack_context or not any(flags(r) for r in s['cells'].values()),'Reported context/termination flags exist; diagnose before explicit --ack-context-flags')
    # Preflight before reserving any new cells. A failed health check is not a chat attempt.
    if not b or any(s['cells'][k]['status']=='queued' for k in b['selected']): health(requester)
    if b:
        check(b['status']=='running','Invalid pending state')
        for k in b['selected']:
            r=s['cells'][k]
            if r['status']=='started': r.update(status='failed',error='Interrupted request: charged, no retry; actual cost unknown')
    else:
        n=len(s['cells']); sel=pool.order[n:min(cap,n+batch)]
        b=dict(number=len(s['batches'])+1,status='running',selected=sel); s['batches'].append(b)
        for k in sel: s['cells'][k]=dict(status='queued',batch=b['number'])
    save(out/'state.json',s); bd=out/f"batch_{b['number']:03d}"
    for k in b['selected']:
        r=s['cells'][k]
        if r['status']!='queued': continue
        # All checks before setting started; offline/mismatch leaves this cell untouched.
        try: health(requester)
        except Exception as e:
            print('PAUSED before request:',str(e),flush=True); return
        pool.verify_protocol(); body=pool.body(k)
        r.update(status='started',request_sha256=sha(canon(body))); save(out/'state.json',s); t=time.monotonic()
        try:
            z=requester('/api/chat',body,timeout=timeout); path=bd/'raw'/(k.replace('/','__')+'.json'); save(path,z)
            r.update(raw_sha256=sha(path.read_bytes()),prompt_tokens=z.get('prompt_eval_count'),generated_tokens=z.get('eval_count'),done_reason=z.get('done_reason'))
            check(z.get('model')==base.MODEL,'Response model mismatch')
            check(z.get('done') is True and z.get('done_reason')=='stop','Incomplete generation')
            ans=z['message']['content']; check(isinstance(ans,str) and ans.strip(),'Empty answer')
            check(all(type(r[f]) is int and r[f]>=0 for f in ('prompt_tokens','generated_tokens')),'Missing token counts')
            r.update(status='answered',answer=ans)
        except Exception as e: r.update(status='failed',error=str(e))
        r['seconds']=round(time.monotonic()-t,3); save(out/'state.json',s)
        print(k,r['status'],r['seconds'],r.get('error',''),flags(r),flush=True)
        if r['status']=='failed' or flags(r):
            left=sum(s['cells'][j]['status']=='queued' for j in b['selected'])
            if left:
                print(f'PAUSED: {left} queued cells untouched. No retry. Diagnose then resume.',flush=True); return
            break
    base.publish(pool,s,b,out); save(out/'state.json',s)


def report(pool,s,out):
    rows=[]
    for k in pool.order:
        x=pool.cells[k]; r=s['cells'].get(k,{}); lo,hi=r.get('interval',[0.,1.]); rows.append(dict(episode=x['episode_alias'],cell_id=x['cell_id'],arm_id=x['arm_id'],target_id=x['target_id'],subset=x['subset'],status=r.get('status','unattempted'),lower=lo,upper=hi,prompt_tokens=r.get('prompt_tokens'),generated_tokens=r.get('generated_tokens'),seconds=r.get('seconds'),context_flags=flags(r)))
    def metrics(rr):
        return dict(cells=len(rr),exact=sum(r['lower']==r['upper'] for r in rr),failed=sum(r['status']=='failed' for r in rr),mean_reward_bounds=[sum(r[k] for r in rr)/len(rr) for k in ('lower','upper')] if rr else None)
    counts={k:sum(r['status']==k for r in rows) for k in ('unattempted','queued','started','failed','answered','scored')}
    attempted=[r for r in rows if r['status'] not in ('unattempted','queued')]
    cost={k:dict(known_sum=sum(r[k] for r in attempted if r[k] is not None),missing=sum(r[k] is None for r in attempted)) for k in ('prompt_tokens','generated_tokens','seconds')}
    b=base.pending(s)
    result=dict(protocol=PROTOCOL,scope='Exploratory original-train target evaluation; no test data; fixed pre-query decisions; reported context counters not certified',counts=counts,attempted=len(attempted),total_cells=TOTAL,exact=sum(r['lower']==r['upper'] for r in rows),complete_exact_oracle=all(r['lower']==r['upper'] for r in rows),by_subset={k:metrics([r for r in rows if r['subset']==k]) for k in ('novel','overlap')},by_episode={ep:metrics([r for r in rows if r['episode']==ep]) for ep in pool.configs},cost=cost,pending_batch=None if b is None else dict(number=b['number'],status=b['status'],reserved=len(b['selected'])),context_flagged=sum(bool(r['context_flags']) for r in rows),context_flag_counts=dict(Counter(f for r in rows for f in r['context_flags'])),order_sha256=pool.lock['order_sha256'],manifest_sha256=MANIFEST_SHA,locked_targets_sha256=TARGETS_SHA,cells_sha256=CELLS_SHA,prequery_decision_sha256=DECISION_SHA,config_hashes=pool.configs,script_sha256=pool.lock['script_sha256'])
    save(out/'reward_intervals.json',rows); save(out/'summary.json',result); print(json.dumps(result,indent=2),flush=True); return result


def selftest(pool):
    calls=[]
    def mock(endpoint,body=None,timeout=600):
        if endpoint=='/api/tags': return {'models':[dict(name=base.MODEL,digest=base.DIGEST)]}
        calls.append(sha(canon(body)))
        if len(calls)==2: raise urllib.error.URLError(ConnectionRefusedError(61,'Connection refused'))
        return dict(model=base.MODEL,done=True,done_reason='stop',message={'content':'Mock response only.'},prompt_eval_count=123,eval_count=4)
    def offline(*args,**kwargs): raise urllib.error.URLError(ConnectionRefusedError(61,'Connection refused'))
    def score(pool,s,out):
        p,mp=base.packet(pool,s,base.pending(s)); check(p['protocol']==PROTOCOL,'Wrong packet protocol')
        check(all(set(x)=={'response_id','question','reference_answer','rubric','rubric_type','answer'} for x in p['answers']),'Packet leaked metadata')
        d=dict(protocol=PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='no',criterion_2='no'),notes='Mock only') for k in mp]); save(out/'mock.json',d); base.ingest(pool,s,out,out/'mock.json')
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=checked_state(pool,out)
        try: run(pool,s,out,TOTAL,100,1,requester=offline)
        except urllib.error.URLError: pass
        else: raise AssertionError('Offline preflight not rejected')
        check(not (out/'state.json').exists(),'Offline preflight wrote state')
        run(pool,s,out,TOTAL,100,1,requester=mock); s=checked_state(pool,out)
        check(len(calls)==2 and len(s['cells'])==100 and sum(r['status']=='queued' for r in s['cells'].values())==98,'Fail-stop failure')
        before=canon(s['cells'][pool.order[1]])
        run(pool,s,out,TOTAL,100,1,requester=mock); s=checked_state(pool,out); check(len(calls)==100 and base.pending(s)['status']=='awaiting_scores','Resume failure')
        run(pool,s,out,TOTAL,100,1,requester=mock); check(len(calls)==100,'Pending score bypass')
        score(pool,s,out); s=checked_state(pool,out)
        run(pool,s,out,TOTAL,64,1,requester=mock); s=checked_state(pool,out); score(pool,s,out); s=checked_state(pool,out)
        check(len(calls)==TOTAL and len(set(calls))==TOTAL and canon(s['cells'][pool.order[1]])==before,'Repeated/changed request')
        result=report(pool,s,out); check(result['exact']==163 and result['counts']['failed']==1 and result['attempted']==TOTAL and not result['complete_exact_oracle'],'Wrong failure intervals')
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=checked_state(pool,out); k=pool.order[0]
        s['batches']=[dict(number=1,status='running',selected=[k])]; s['cells'][k]=dict(status='started',batch=1,request_sha256=sha(canon(pool.body(k)))); save(out/'state.json',s)
        before=len(calls); run(pool,checked_state(pool,out),out,TOTAL,100,1,requester=mock); s=checked_state(pool,out)
        check(len(calls)==before and s['cells'][k]['status']=='failed','Interrupted request was retried')
    check(flags(dict(prompt_tokens=7800,generated_tokens=512,done_reason='length'))==['prompt_boundary','context_boundary','generation_boundary','non_stop_termination'],'Context flags failed')
    print('H7e acquisition self-test passed: real locked target inputs; 164 mock attempts, 163 exact, fail-stop, offline preflight, resume, blind scoring, no retry, context diagnostics. No real inference.')


def main():
    verify_base()
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['plan','check','infer','ingest','status','self-test']); p.add_argument('--inputs',type=Path,default=INPUT); p.add_argument('--protocol-dir',type=Path,default=HERE); p.add_argument('--output',type=Path,default=OUT); p.add_argument('--max-calls',type=int,default=TOTAL); p.add_argument('--batch-size',type=int,default=100); p.add_argument('--timeout',type=int,default=600); p.add_argument('--decisions',type=Path); p.add_argument('--ack-context-flags',action='store_true'); a=p.parse_args()
    pool=TargetPool(a.inputs,a.protocol_dir); out=a.output.resolve()
    check(out!=pool.root and pool.root not in out.parents and out not in pool.root.parents,'Output overlaps locked input')
    # Avoid accidental writes into original collection or protocol folders.
    check(out not in (base.OUT.resolve(),base.ROOT.resolve()) and all(p not in out.parents for p in (base.OUT.resolve(),base.ROOT.resolve(),pool.protocol_dir)) and out!=pool.protocol_dir,'Output overlaps proxy artifacts')
    if a.action=='plan': print(json.dumps(dict(**pool.lock,total_cells=TOTAL,subset_counts={'novel':94,'overlap':70},episode_counts=dict(Counter(x['episode_alias'] for x in pool.cells.values())),no_model_calls=True),indent=2)); return
    if a.action=='self-test': selftest(pool); return
    if a.action=='check': health(); print('Ollama reachable; locked model digest verified; no chat inference.'); return
    with base.locked(out):
        s=checked_state(pool,out)
        if a.action=='infer': run(pool,s,out,a.max_calls,a.batch_size,a.timeout,ack_context=a.ack_context_flags)
        elif a.action=='ingest': check(a.decisions is not None,'--decisions required'); base.ingest(pool,s,out,a.decisions)
        report(pool,checked_state(pool,out),out)

if __name__=='__main__': main()
