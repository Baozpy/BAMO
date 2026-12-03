#!/usr/bin/env python3
"""Independent, one-attempt recovery overlay for the H7 connection-refused cells.
Original collection is read-only. No target QA, policy selection, or automatic retry.
"""
import argparse
import collections
import json
import tempfile
import time
import urllib.error
from pathlib import Path
import acquire_h7_rewards as base

PROTOCOL = 'bamo-h7-transport-recovery-v1'
OUT = Path('results/memgallery/history_transport_recovery_v1')
ERROR = '<urlopen error [Errno 61] Connection refused>'
RUNNER_SHA = 'ec442da0ada9fb294ca1c11781626502a18b94327006d3210baf2c92d6cba373'
ORDER_SHA = 'a00dcd31a9878c33c419b9ec0ef7359b2f2e0737cea409d9e6433b8a36ca3f49'
SCORE_HASHES = [
 '5cfb6b0a90693efc746727edf3e8f4e3d24ea1b3a0cb6fccf41e16b1955ccaf9',
 '345face120c19ae470f7fbcdfc4806aa19bcb0c24a90c96e6123d6eafa99ba1a',
 '98813532eb893c92636e9d6bc600f6a23799b30dafbdfff0446b9c303c48d164',
 'a3d418c20f98dc9c783bfbaa62e1cebe3d457b9131779952bcbbd2b8603889db',
 'ffa7913c315a3a0562a9cd66058ca90fe7570ae2b8112dac04587f15dd1bdef3',
 'f2e8829fe6d7fb7419e1f42321589a28d681d153b9765b51361206cf80964d72',
 '6d9548ab81ec23e00d3f7398b48d41e02f2bcb8e6daa13d8720b3e4d4c299c29',
 'ca72aed64bc0ec9e98af402bbc07d510f279056885318e9eb12c67769d658940',
 '00dfe736fb13aa531fa941e72861955744390cf6b3880dcee618d08079f1794c',
]
FIELDS = ('prompt_tokens','generated_tokens','seconds')
check = base.check

def verify_runner():
    check(base.sha(Path(base.__file__).read_bytes()) == RUNNER_SHA, 'Original runner changed')

def cost(rows):
    return {f: dict(known_sum=sum(r[f] for r in rows if r.get(f) is not None),
                    missing=sum(r.get(f) is None for r in rows)) for f in FIELDS}

def original(pool, path):
    check((path/'state.json').is_file(), 'Original state missing')
    s = base.state(pool, path)
    check(pool.lock['order_sha256'] == ORDER_SHA, 'Wrong acquisition order')
    check(len(s['cells']) == 760 and not base.pending(s), 'Original collection not closed')
    check([b.get('score_sha256') for b in s['batches']] == SCORE_HASHES, 'Original nine score hashes differ')
    counts = collections.Counter(r['status'] for r in s['cells'].values())
    check(counts == {'scored':709,'failed':51}, 'Original status differs from verified summary')
    check(all(r['interval'][0]==r['interval'][1] for r in s['cells'].values() if r['status']=='scored'), 'Original uncertain score')
    keys = [k for k in pool.order if s['cells'][k]['status']=='failed']
    check(all(s['cells'][k].get('batch')==5 and s['cells'][k].get('error')==ERROR for k in keys), 'Ineligible failure')
    check(collections.Counter(k.split('/')[0] for k in keys)==dict(zip(pool.configs,[13,8,8,4,12,6])), 'Failure distribution changed')
    c=cost(list(s['cells'].values()))
    check(c['prompt_tokens']==dict(known_sum=575783,missing=51) and c['generated_tokens']==dict(known_sum=33422,missing=51), 'Original token totals differ')
    check(c['seconds']['missing']==0 and abs(c['seconds']['known_sum']-10438.074)<1e-6, 'Original timing differs')
    return s, keys, base.sha((path/'state.json').read_bytes())

def lock_for(pool, keys, source_sha):
    return dict(protocol=PROTOCOL, original_state_sha256=source_sha,
                original_pool_lock=pool.lock, selected=keys, max_attempts_per_cell=1,
                eligibility=dict(batch=5,error=ERROR), recovery_script_sha256=base.sha(Path(__file__).read_bytes()))

def new_state(lock):
    keys=lock['selected']
    return dict(lock=lock, cells={k:dict(status='queued',batch=10) for k in keys},
                batches=[dict(number=10,status='running',selected=keys)])

def raw_path(out,k):
    return out/'batch_010'/'raw'/(k.replace('/','__')+'.json')

def validate(pool,s,out,lock):
    check(s['lock']==lock, 'Recovery lock changed')
    keys=lock['selected']; check(set(s['cells'])==set(keys), 'Recovery inventory changed')
    check(len(s['batches'])==1, 'Wrong recovery batch count')
    b=s['batches'][0]
    check(b['number']==10 and b['selected']==keys and b['status'] in ('running','awaiting_scores','closed'), 'Wrong recovery batch')
    for k in keys:
        r=s['cells'][k]; st=r['status']
        check(r['batch']==10 and st in ('queued','started','failed','answered','scored'), 'Invalid recovery row')
        if st!='queued': check(r['request_sha256']==base.sha(base.canon(pool.body(k))), 'Recovery request changed')
        if 'raw_sha256' in r:
            check(base.sha(raw_path(out,k).read_bytes())==r['raw_sha256'], 'Recovery raw changed')
        if st in ('answered','scored'):
            z=base.load(raw_path(out,k))
            check(z['done'] is True and z['done_reason']=='stop' and z['message']['content']==r['answer'], 'Recovery answer mismatch')
            check(z['prompt_eval_count']==r['prompt_tokens'] and z['eval_count']==r['generated_tokens'], 'Recovery token mismatch')
        if st=='scored': check(base.interval(r['judgments'])==r['interval'], 'Recovery score interval changed')
    if b['status']!='running':
        check(all(r['status'] not in ('queued','started') for r in s['cells'].values()), 'Unfinished recovery batch')
        p,mp=base.packet(pool,s,b); bd=out/'batch_010'
        if mp:
            check(p==base.load(bd/'scoring_packet.json') and mp==base.load(bd/'scoring_mapping_private.json') and p['packet_id']==b['packet_id'], 'Recovery packet changed')
            if b['status']=='closed':
                d=base.load(bd/'score_decisions.json')
                check(d['packet_id']==p['packet_id'] and base.sha(base.canon(d))==b['score_sha256'], 'Recovery scores changed')
                check(len(d['rows'])==len(mp) and {r['response_id'] for r in d['rows']}==set(mp), 'Recovery score inventory changed')
                for row in d['rows']:
                    r=s['cells'][mp[row['response_id']]]
                    check(r['status']=='scored' and r['judgments']==row['judgments'] and r['notes']==row['notes'] and r['reviewer']==d['reviewer'], 'Recovery score mismatch')
        else: check(b['status']=='closed', 'Empty pending packet')
    return s

def health(requester):
    models=requester('/api/tags',timeout=30)['models']
    matches=[m for m in models if base.MODEL in (m.get('name'),m.get('model'))]
    check(len(matches)==1 and matches[0].get('digest')==base.DIGEST,'Model digest mismatch')

def run(pool,s,out,timeout=600,requester=base.request):
    b=s['batches'][0]
    if b['status']=='closed': print('Recovery already closed; no calls.'); return
    if b['status']=='awaiting_scores': print('Score pending:',out/'batch_010'/'scoring_packet.json'); return
    for k in b['selected']:
        r=s['cells'][k]
        if r['status']=='started':
            r.update(status='failed',error='Interrupted recovery request; charged, no retry; actual cost unknown')
    base.save(out/'state.json',s)
    for k in b['selected']:
        r=s['cells'][k]
        if r['status']!='queued': continue
        # No request is charged when the health/digest preflight fails.
        health(requester)
        body=pool.body(k)
        r.update(status='started',request_sha256=base.sha(base.canon(body)))
        base.save(out/'state.json',s); t=time.monotonic()
        try:
            z=requester('/api/chat',body,timeout=timeout)
            path=raw_path(out,k); base.save(path,z)
            r.update(raw_sha256=base.sha(path.read_bytes()),prompt_tokens=z.get('prompt_eval_count'),generated_tokens=z.get('eval_count'),done_reason=z.get('done_reason'))
            check(z.get('done') is True and z.get('done_reason')=='stop','Incomplete generation')
            ans=z['message']['content']; check(isinstance(ans,str) and ans.strip(),'Empty answer')
            check(all(type(r[f]) is int and r[f]>=0 for f in ('prompt_tokens','generated_tokens')),'Missing token counts')
            r.update(status='answered',answer=ans)
        except Exception as e:
            r.update(status='failed',error=str(e))
        r['seconds']=round(time.monotonic()-t,3)
        base.save(out/'state.json',s)
        print(k,r['status'],r['seconds'],r.get('error',''),flush=True)
        if r['status']=='failed' and any(v['status']=='queued' for v in s['cells'].values()):
            print('PAUSED; remaining queue untouched. Resume only after diagnosis. Failed recovery cell will not be retried.',flush=True); return
    base.publish(pool,s,b,out); base.save(out/'state.json',s)

def report(pool,orig,s,out):
    rows=[]; original_rows=list(orig['cells'].values()); recovered=s['cells']
    for k in pool.order:
        o=orig['cells'][k]; r=recovered.get(k)
        chosen=r if r is not None and r['status']=='scored' else o
        lo,hi=chosen.get('interval',[0.,1.]); ep,cid=k.split('/')
        rows.append(dict(episode=ep,cell_id=cid,lower=lo,upper=hi,
                         reward_source='recovery' if chosen is r else 'original' if o['status']=='scored' else 'unresolved',
                         original_status=o['status'],recovery_status=r['status'] if r else None,
                         original_cost={f:o.get(f) for f in FIELDS},
                         recovery_cost={f:r.get(f) for f in FIELDS} if r else None,
                         **{f:chosen.get(f) if chosen['status']=='scored' else None for f in FIELDS}))
    attempted=[r for r in recovered.values() if r['status']!='queued']
    exact=sum(r['lower']==r['upper'] for r in rows)
    by={ep:dict(cells=sum(r['episode']==ep for r in rows),exact=sum(r['episode']==ep and r['lower']==r['upper'] for r in rows)) for ep in pool.configs}
    summary=dict(protocol=PROTOCOL,scope='separate transport-recovery overlay; original failures retained; no policy efficiency measured',
                 original_state_sha256=s['lock']['original_state_sha256'], original_attempted=len(original_rows),
                 original_exact=sum(r.get('interval',[0,1])[0]==r.get('interval',[0,1])[1] for r in original_rows),
                 original_failed=sum(r['status']=='failed' for r in original_rows),
                 recovery_eligible=len(recovered),recovery_attempted=len(attempted),
                 recovery_counts=dict(collections.Counter(r['status'] for r in recovered.values())),
                 combined_attempts=len(original_rows)+len(attempted),combined_exact=exact,total_cells=len(rows),
                 complete_exact_oracle=exact==len(rows),by_episode=by,original_cost=cost(original_rows),
                 recovery_cost=cost(attempted),total_recorded_cost=cost(original_rows+attempted),
                 combined_mean_reward_bounds=[sum(r[f] for r in rows)/len(rows) for f in ('lower','upper')],
                 recovery_batch_status=s['batches'][0]['status'],config_hashes=pool.configs,order_sha256=pool.lock['order_sha256'])
    base.save(out/'combined_reward_intervals.json',rows); base.save(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def selftest(pool):
    # Real locked pool; synthetic prior rows only. Never read or modify real run.
    keys=pool.order[367:418]; lock=lock_for(pool,keys,'mock-original')
    orig=dict(cells={k:dict(status='failed',error=ERROR,seconds=.001) if k in keys else dict(status='scored',interval=[.5,.5],prompt_tokens=100,generated_tokens=10,seconds=1.) for k in pool.order})
    before=base.canon(orig); calls=[]; offline=[False]
    def mock(endpoint,body=None,timeout=600):
        if endpoint=='/api/tags':
            if offline[0]: raise urllib.error.URLError('offline')
            return {'models':[dict(name=base.MODEL,digest=base.DIGEST)]}
        calls.append(base.sha(base.canon(body)))
        if len(calls)==2: raise urllib.error.URLError(ConnectionRefusedError(61,'Connection refused'))
        return dict(done=True,done_reason='stop',message={'content':'Mock only'},prompt_eval_count=123,eval_count=4)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=new_state(lock); run(pool,s,out,1,mock)
        s=validate(pool,base.load(out/'state.json'),out,lock)
        assert len(calls)==2 and sum(r['status']=='queued' for r in s['cells'].values())==49
        offline[0]=True
        try: run(pool,s,out,1,mock)
        except urllib.error.URLError: pass
        else: raise AssertionError('Offline health not rejected')
        assert len(calls)==2
        offline[0]=False; run(pool,s,out,1,mock)
        s=validate(pool,base.load(out/'state.json'),out,lock)
        assert len(calls)==51 and len(set(calls))==51
        p,mp=base.packet(pool,s,s['batches'][0]); assert len(mp)==50 and p['batch']==10
        d=dict(protocol=base.PROTOCOL,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgments=dict(criterion_1='yes',criterion_2='no'),notes='Mock only') for k in mp]); base.save(out/'mock.json',d)
        base.ingest(pool,s,out,out/'mock.json'); s=validate(pool,base.load(out/'state.json'),out,lock)
        summary=report(pool,orig,s,out); assert summary['combined_attempts']==811 and summary['combined_exact']==759 and not summary['complete_exact_oracle']
        run(pool,s,out,1,mock); assert len(calls)==51 and base.canon(orig)==before
        # Interrupted request must be charged and not retried.
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); s=new_state(lock); k=keys[0]; s['cells'][k].update(status='started',request_sha256=base.sha(base.canon(pool.body(k))))
        base.save(out/'state.json',s); offline[0]=True
        try: run(pool,s,out,1,mock)
        except urllib.error.URLError: pass
        assert s['cells'][k]['status']=='failed' and len(calls)==51
    print('Recovery self-test passed: real locked pool, 51 mock attempts, fail-stop, offline preflight, resume, no retry, packet/score validation, preserved original rows, 759/760 mock coverage; no real inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['plan','infer','ingest','status','self-test']); p.add_argument('--pool',type=Path,default=base.ROOT); p.add_argument('--original',type=Path,default=base.OUT); p.add_argument('--output',type=Path,default=OUT); p.add_argument('--timeout',type=int,default=600); p.add_argument('--decisions',type=Path); a=p.parse_args()
    verify_runner(); pool=base.Pool(a.pool)
    if a.action=='self-test': selftest(pool); return
    original_path=a.original.resolve(); output_path=a.output.resolve()
    check(original_path!=output_path and original_path not in output_path.parents and output_path not in original_path.parents,'Recovery output must be separate from original directory')
    check((a.original/'state.json').is_file(),'Original state missing')
    with base.locked(a.original):
        orig,keys,h=original(pool,a.original); lock=lock_for(pool,keys,h)
        if a.action=='plan':
            print(json.dumps(dict(protocol=PROTOCOL,original_exact=709,eligible=51,reason=ERROR,original_state_sha256=h,expected_total_attempts=811,model=base.MODEL,model_digest=base.DIGEST,options=base.OPTIONS,no_model_calls=True),indent=2)); return
        with base.locked(a.output):
            sp=a.output/'state.json'; s=validate(pool,base.load(sp),a.output,lock) if sp.exists() else new_state(lock)
            if a.action=='infer': run(pool,s,a.output,a.timeout)
            elif a.action=='ingest': check(a.decisions is not None and sp.exists(),'Existing recovery state and --decisions required'); base.ingest(pool,s,a.output,a.decisions)
            check(base.sha((a.original/'state.json').read_bytes())==h,'Original state changed during recovery')
            if sp.exists(): s=validate(pool,base.load(sp),a.output,lock)
            report(pool,orig,s,a.output)
if __name__=='__main__': main()
