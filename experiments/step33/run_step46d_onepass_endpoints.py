#!/usr/bin/env python3
"""Step46D: exact locked cap2 endpoint execution of Step46 remedial follow-up.
Separate explicit authorization of 592 attempt slots; no retry, judge, writing,
routing change, or policy inference. Sealed receipts and strict A/B/UNKNOWN
scores; Step46E will perform frozen component-level comparison.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
RUN=BASE/'yanami_step46d_onepass_endpoints_run_v1'
PARENT='experiments/step33/prepare_step46c_onepass_route_lock.py'
PARENT_SCRIPT='e83c511edd41fcf648930fa04df95ca2502926324ea576282af836e454e45740'
DECISION_PIN='a6065c036b3ec7b4a7f264c148d2092e5d5d10ba2c7fad0257d292a73787d1a4'
LOCK_PIN='6c98a5c58b6236e7c239844c987d18ac1dd9f1f882d133321007c6438fd137f6'
CAP=592
N=149
QUERY_N=298
ARMS=('D','S','M')
FLAGS=dict(judge_calls=0,new_sketch_writes=0,network_downloads=0,source_qa_values_read=0,test_qa_read=0,
    official_qa_generation_calls=0,official_qa_judge_calls=0,old_endpoint_outcomes_read=0,
    step43_outcome_artifacts_read=0,original_results_changed=False,original_labels_changed=False,
    source_step45_primary_gate_failed=True,source_step45_primary_evaluated=False,
    primary_evaluated=False,primary_positive_evidence=False,followup_evaluated=False,
    followup_positive_evidence=False,policy_analysis_authorized=False,method_frozen_for_followup=True,
    independent_replication=False,independent_human_gold=False,prospective_evidence=False,
    calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False,
    runtime_fit_verified=False,complete_prior_exposure_certified=False)

def need(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def deps(root,full=True):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink(),'Missing Step46C script')
    raw=p.read_bytes();need(sha(raw)==PARENT_SCRIPT,'Pinned Step46C script SHA mismatch')
    ns=dict(__name__='pinned_step46d_route',__file__=str(p));exec(compile(raw,str(p),'exec'),ns)
    c=SimpleNamespace(**ns);m=c.deps(root,full=full)
    need(c.DECISION_PIN==DECISION_PIN and c.ELIGIBLE==N and c.MAX_ENDPOINTS==596,'Frozen source identity')
    if not full:
        # Actual pinned acquisition journal and diagnostic parser. No full
        # live model or data dependencies and no local service during test.
        m.render.a=m.b.module(root,'experiments/step33/run_step33_development_acquisition.py')
        m.render.diag=m.b.module(root,'experiments/step31/prepare_step31_context_diagnostics.py')
    return c,m

def guard(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for pat in ('yanami_step45e*','yanami_step45f*','yanami_step45g*','yanami_step45h*','yanami_step45i*',
                'yanami_step46e*','yanami_step46f*'):
        need(not any((root/BASE).glob(pat)),'Unexpected downstream artifacts; preserve prior stages')
    for pat,allowed in (('yanami_step46c*',BASE/'yanami_step46c_onepass_route_lock_v1'),('yanami_step46d*',RUN)):
        for p in (root/BASE).glob(pat):
            need(p==root/allowed and p.is_dir() and not p.is_symlink(),'Unexpected stage directory')

def check_shape(m,x):
    routes=x.routes;jobs=x.jobs;physical=x.physical
    qids={r['query_id'] for r in routes}
    need(len(qids)==len(routes) and set(x.keys)==qids and all(v in ('A','B') for v in x.keys.values()),'Exact private key coverage')
    byid={j['logical_id']:j for j in jobs}
    pids={p['request_sha256']:p for p in physical}
    need(len(byid)==len(jobs) and len(pids)==len(physical) and set(pids)==set(x.bodies),'Exact schedule coverage')
    linked=[]
    for p in physical:
        k=p['request_sha256'];m.e.verify_body(m.render,p,x.bodies[k])
        need(p['logical_ids'] and all(l in byid for l in p['logical_ids']),'Physical logical link')
        for l in p['logical_ids']:
            j=byid[l];need(j['request_sha256']==k and j['query_id']==p['query_id'] and 'expected' not in j
                and j['memory_bytes']<=j['budget_caps'][2] and j['arm'] in ARMS,'Feasible endpoints and private key isolation')
            linked.append(l)
    need(len(linked)==len(set(linked))==len(jobs) and set(linked)==set(byid),'All jobs exactly once')
    need(len({r['query_id'] for r in routes})==len(routes),'Unique routes')
    for r in routes:
        chosen=r['endpoints']
        need(r['candidate'] in chosen and r['direct'] in chosen,'Candidate and direct available')
        need(set(chosen)==({'S','M'} if r['movable'] else {r['direct']}),'Frozen endpoint schedule')
        for arm,j in chosen.items():
            z=byid[j['logical_id']]
            need(z['query_id']==r['query_id'] and z['arm']==arm
                and all(j[k]==z[k] for k in ('request_sha256','serialized_body_bytes','memory_bytes','prompt_bytes')),
                'Exact route to endpoint join')

def replay_lock(root,c,m,pin,lock_pin):
    guard(root)
    need(pin==DECISION_PIN and lock_pin==LOCK_PIN,'Exact Step46B and Step46C pins required')
    # Parent pre-inference guard disallows Step46D. This in-memory substitution
    # permits the known run directory for no-outcome replay during resume.
    # No parent code or artifact changed. No run receipt read here.
    ns=c.check_lock.__globals__;old=ns['guard']
    try:
        ns['guard']=guard
        x=c.check_lock(root,m,pin,lock_pin)
    finally:ns['guard']=old
    s=x.info
    need(s['status']=='step46c_onepass_routes_and_endpoints_locked_no_inference'
        and s['script_sha256']==PARENT_SCRIPT and s['decision_manifest_sha256']==pin
        and s['complete_verified_pairs']==N and s['eligible_questions']==QUERY_N
        and s['excluded_by_episode']=={'R073':{'B':'ambiguous'}}
        and s['followup_sample_count_gate_met'] is True and s['conditional_draw_gate_met'] is True
        and s['accepted_conditional_draws']==42586 and s['exact_conditional_null_draws']==100000
        and s['conditional_null_seed']==2026121705 and s['movable_queries']==294 and s['fixed_queries']==4
        and s['candidate_routes']=={'S':149,'M':149} and s['direct_routes']=={'S':2,'M':296}
        and s['candidate_voluntary_S']==147 and s['query_body_bytes_candidate']==9784194
        and s['query_body_bytes_direct']==17932408 and s['generation_authorization_required']==CAP
        and s['unique_requests']==s['generation_logical_slots']==CAP and s['judge_authorization_required']==0
        and s['endpoint_inference_authorized'] is False and s['followup_evaluated'] is False
        and s['all_scheduled_requests_fit_cap2'] is True and s['private_answer_key_separate'] is True
        and s['matched_null_locked_before_endpoint_outcomes'] is True
        and s['source_step45_primary_gate_failed'] is True
        and x.null['accepted_draws']==42586 and x.null['mc_allowance']==s['mc_allowance'],
        'Exact actual pre-inference gate')
    check_shape(m,x)
    need(len(x.routes)==QUERY_N and len(x.physical)==len(x.jobs)==CAP
      and Counter(j['arm'] for j in x.jobs)=={'M':296,'S':296}
      and all(len(p['logical_ids'])==1 for p in x.physical),'Actual exact endpoint coverage')
    return x

def authorization(pin,lock_pin,cap):
    return dict(decision_manifest_sha256=pin,route_lock_manifest_sha256=lock_pin,
        script_sha256=own(),route_lock_script_sha256=PARENT_SCRIPT,
        authorized_generation_attempt_slots=cap,authorized_judge_calls=0,new_sketch_writer_calls=0,
        execution_scope='Only the sealed endpoint schedule; no adaptive routing, retry or policy analysis.')

def expected_members(x):
    return {'authorization.json','summary.json','scores_private.json'}|{
        f"generation/{sub}/{j['request_sha256']}.json" for sub in ('intents','receipts') for j in x.physical}

def report(m,x,rs,pin,lock_pin):
    need(set(rs)=={p['request_sha256'] for p in x.physical},'Complete receipt result coverage')
    scores={}
    for j in x.jobs:
        z=rs[j['request_sha256']]
        m.e.validate_result(m.render,z)
        # Only local exact scoring after all attempts complete. No change
        # to the key-free request objects or route/null lock.
        sc=m.e.score({'expected':x.keys[j['query_id']]},z)
        need(sc['interval'] in ([0,0],[1,1],[0,1]),'Binary score identification interval')
        scores[j['logical_id']]=dict(j,**sc)
    for p in x.physical:
        a=[scores[k] for k in p['logical_ids']]
        need(all((v['interval'],v['answer'],v['status'])==(a[0]['interval'],a[0]['answer'],a[0]['status']) for v in a),
            'Same physical score cancellation')
    endpoints={}
    for arm in ARMS:
        a=[j for j in scores.values() if j['arm']==arm]
        if not a:continue
        l,u=(sum(j['interval'][i] for j in a) for i in (0,1))
        endpoints[arm]=dict(questions=len(a),correct_bounds=[l,u],accuracy_bounds=[l/len(a),u/len(a)],
           status_counts=dict(Counter(j['status'] for j in a)),exact_UNKNOWN=sum(j['explicit_unknown'] for j in a),
           logical_serialized_body_bytes=sum(j['serialized_body_bytes'] for j in a))
    summary=dict(status='step46d_onepass_endpoints_complete_followup_analysis_pending',
        script_sha256=own(),route_lock_script_sha256=PARENT_SCRIPT,decision_manifest_sha256=pin,
        route_lock_manifest_sha256=lock_pin,step45_design_manifest_sha256=x.info['step45_design_manifest_sha256'],
        write_run_manifest_sha256=x.info['write_run_manifest_sha256'],
        complete_verified_pairs=len({j['episode'] for j in x.jobs}),eligible_questions=len(x.routes),
        logical_slots=len(x.jobs),physical_requests=len(rs),generation_attempt_slots=len(rs),
        authorized_generation_attempt_slots=len(x.physical),model_calls=len(rs),
        endpoint_result_records_scored=len(rs),scoreable_generation_receipts=sum(z['scoreable'] for z in rs.values()),
        interrupted_without_receipt=sum(z['status']=='interrupted' for z in rs.values()),
        physical_generation_status_counts=dict(Counter(z['status'] for z in rs.values())),
        logical_scoring_status_counts=dict(Counter(j['status'] for j in scores.values())),
        interval_counts={'correct':sum(j['interval']==[1,1] for j in scores.values()),
                         'incorrect':sum(j['interval']==[0,0] for j in scores.values()),
                         'uncertain':sum(j['interval']==[0,1] for j in scores.values())},
        endpoints=endpoints,all_scheduled_requests_fit_cap2=True,private_answer_key_separate=True,
        per_query_routes_locked=True,endpoint_requests_locked=True,matched_null_locked_before_endpoint_outcomes=True,
        accepted_conditional_draws=x.null['accepted_draws'],mc_allowance=x.null['mc_allowance'],
        followup_sample_count_gate_met=x.info['followup_sample_count_gate_met'],
        conditional_draw_gate_met=x.info['conditional_draw_gate_met'],
        inference_authorized=True,endpoint_inference_authorized=True,evaluation_authorized=True,
        endpoint_inference_executed=True,endpoint_outcomes_collected=True,
        scope='Endpoint outcomes for the frozen remedial follow-up only; per-arm accuracy is descriptive on feasible arms, not a matched policy comparison. No evaluation of original Step45 primary. No new model fitting or statistical policy analysis.',
        attempt_count_contract='Durable intents consume authorized attempt slots even if transport failed or delivery is ambiguous. Counts are not necessarily exact successful HTTP POST counts.',
        scoring_contract='Exact stripped A/B against isolated key; exact UNKNOWN incorrect; malformed, interrupted, operationally unscoreable or failed retained as [0,1]. No retry.',
        **FLAGS)
    return summary,scores

def make_run(root,c,m,pin,lock_pin,cap,resume):
    need(pin==DECISION_PIN and lock_pin==LOCK_PIN and cap==CAP,
         'Use pinned Step46C lock and explicitly authorize exactly 592 generation attempt slots')
    guard(root)
    out=root/RUN;g=root/BASE/'.step46d_endpoint_guard'
    need(not g.is_symlink(),'Unsafe run guard')
    with g.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(root)
        need(not out.is_symlink() and not (out/'manifest.json').exists(),'Sealed run exists; preserve it and use replay')
        auth=authorization(pin,lock_pin,cap);a=m.render.a
        if resume:
            need(out.is_dir() and (out/'authorization.json').is_file() and not (out/'authorization.json').is_symlink()
                 and a.read(out/'authorization.json')==auth,'Resume authorization or script identity mismatch')
        else:need(not out.exists(),'An unfinished run exists: use resume, never rerun')
        print(json.dumps({'phase':'offline_lock_replay','expected_attempt_slots':cap}),flush=True)
        x=replay_lock(root,c,m,pin,lock_pin)
        print(json.dumps({'phase':'offline_lock_replayed','unique_requests':len(x.physical),
                         'conditional_draws':x.null['accepted_draws'],'model_calls':0}),flush=True)
        api,verify=m.b.api_for(m.wm)
        # Local /api/version and /api/tags before any generation call.
        verify()
        if not resume:
            out.mkdir();a.journal(out/'authorization.json',auth)
        try:
            rs=m.e.execute(m.render,x,out,api,verify,resume)
        except a.Paused:
            n=len(list((out/'generation/intents').glob('*.json')))
            need(0<n<=cap,'Attempt cap')
            return dict(status='step46d_paused_attempt_consumed',decision_manifest_sha256=pin,
               route_lock_manifest_sha256=lock_pin,attempt_slots_consumed=n,remaining_attempt_slots=cap-n,
               model_calls=n,resume_only=True,inference_authorized=True,endpoint_inference_authorized=True,
               evaluation_authorized=True,**FLAGS)
        verify()
        summary,scores=report(m,x,rs,pin,lock_pin)
        a.save_equal(out/'scores_private.json',scores);a.save_equal(out/'summary.json',summary)
        need(not any(p.is_symlink() for p in out.rglob('*'))
          and {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==expected_members(x),
          'Run member coverage')
        return dict(summary,run_manifest_sha256=a.seal(out))

def replay_run(root,c,m,pin,lock_pin,run_pin):
    x=replay_lock(root,c,m,pin,lock_pin)
    data,r=m.b.tree_reader(root/RUN,run_pin)
    need(set(data)==expected_members(x) and r('authorization.json')==authorization(pin,lock_pin,CAP),
         'Exact sealed authorization and journal coverage')
    rs={}
    for p in x.physical:
        k=p['request_sha256'];m.e.verify_body(m.render,p,x.bodies[k])
        i=r(f'generation/intents/{k}.json');z=r(f'generation/receipts/{k}.json')
        need(i==z['intent']==m.e.intent(m.render,k),'Exact receipt binding')
        m.e.validate_result(m.render,z['result']);rs[k]=z['result']
    s,sc=report(m,x,rs,pin,lock_pin)
    need(s==r('summary.json') and sc==r('scores_private.json'),'Exact endpoint score replay')
    return s,sc,x,rs

def self_test(c,m):
    from PIL import Image
    def reject(f):
        try:f()
        except ValueError:return
        raise AssertionError('Expected rejection')
    panel={};keys={}
    for i in range(3):
        ep=f'Q{i:03d}';paths=[ep+'/a.png',ep+'/b.png']
        raw=dict(history_image_paths=paths,unique_history_images=2,image_occurrences=2,
                 turns=[dict(turn=0,role='user',parts=[dict(type='text',text=f'Mock history {i}.'),
                   *[dict(type='image',path=p,source_image_index=j+5) for j,p in enumerate(paths)]]),
                   dict(turn=0,role='assistant',parts=[dict(type='text',text='Recorded.')])])
        h,al=m.ctx.materialize(raw);hb=len(enc(h));ys={}
        for j,(role,path) in enumerate(zip(('A','B'),paths)):
            buf=io.BytesIO();Image.new('RGB',(32,32),(50*i,160*j,40*i+j)).save(buf,format='JPEG')
            note=None if (i in (1,2) and j==1) else ('red square' if j==0 else 'unspecified')
            ys[role]=dict(display=dict(alias=al[path],question='Which color?',options={'A':'red','B':'blue'}),
                author_id=ep+role,path=path,pixels={'M':buf.getvalue()},note=note,
                note_status='over_byte_cap' if note is None else 'stored')
            keys[f'{ep}/{role}']=role
        caps=[hb+1,hb+100,hb+400] if i==2 else [hb+1,hb+100,hb+10000]
        panel[ep]=dict(plan=dict(history_bytes=hb,budget_caps=caps,component_id=ep,scenario='mock'),
                      history=h,aliases=al,items=ys)
    x=c.schedule(m,panel);x.keys=keys
    x.null=c.conditional_null(x.routes,1000,1)
    x.info=dict(step45_design_manifest_sha256='mock',write_run_manifest_sha256='mock',
         followup_sample_count_gate_met=False,conditional_draw_gate_met=False)
    check_shape(m,x);need(len(x.routes)==6 and len(x.physical)==9,'Fixture topology')
    wrong=SimpleNamespace(**vars(x));wrong.keys=dict(x.keys,extra='A')
    reject(lambda:check_shape(m,wrong))
    seen=[];verify_count=[]
    def verify():verify_count.append(True)
    def api(path,body=None):
        if path=='/api/ps':
            return dict(models=[dict(name=m.b.TAG,digest=m.b.DIGEST,context_length=32768)])
        need(path=='/api/chat' and sha(enc(body)) not in seen,'Mock exact once')
        seen.append(sha(enc(body)));i=len(seen)
        if i==3:raise TimeoutError('synthetic transport')
        answer=[' A ','B','UNKNOWN','I think A'][i%4]
        return dict(model=m.b.TAG,done=True,done_reason='length' if i==5 else 'stop',
           prompt_eval_count=100,eval_count=2,message=dict(content=answer))
    a=m.render.a
    with TemporaryDirectory() as td:
        out=Path(td);auth=authorization('mock','mock',len(x.physical));a.journal(out/'authorization.json',auth)
        try:m.e.execute(m.render,x,out,api,verify,False,False)
        except a.Paused:need(len(seen)==3,'Failed attempt consumed')
        else:raise AssertionError('Missing mock pause')
        k=x.physical[3]['request_sha256']
        a.journal(out/'generation/intents'/f'{k}.json',m.e.intent(m.render,k))
        rs=m.e.execute(m.render,x,out,api,verify,True,False)
        need(len(rs)==9 and len(seen)==8 and rs==m.e.execute(m.render,x,out,api,verify,True,False),'Strict no retry, interrupted preserved')
        s,sc=report(m,x,rs,'mock','mock')
        need(s['interrupted_without_receipt']==1 and s['physical_generation_status_counts']['failed']==1
             and s['physical_generation_status_counts']['context_flagged']==1
             and s['logical_scoring_status_counts']['malformed']>0 and s['logical_scoring_status_counts']['abstain']>0,
             'Exact error, unknown and malformed scoring')
        a.save_equal(out/'scores_private.json',sc);a.save_equal(out/'summary.json',s)
        need({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==expected_members(x),'Journal coverage')
        pin=a.seal(out);data,r=m.b.tree_reader(out,pin)
        need(r('scores_private.json')==sc and r('summary.json')==s and set(data)==expected_members(x),'Receipt seal and replay')
        for p in x.physical:
            k=p['request_sha256'];rp=r(f'generation/receipts/{k}.json');ip=r(f'generation/intents/{k}.json')
            need(ip==rp['intent']==m.e.intent(m.render,k) and rp['result']==rs[k],'Sealed exact attempt')
        reject(lambda:a.seal(out))
        reject(lambda:a.save_equal(out/'summary.json',dict(s,model_calls=10)))
    need(m.e.score({'expected':'A'},dict(scoreable=True,candidate_answer='UNKNOWN'))['interval']==[0,0]
         and m.e.score({'expected':'A'},dict(scoreable=True,candidate_answer='Unknown'))['interval']==[0,1]
         and m.e.score({'expected':'A'},dict(scoreable=True,candidate_answer=' A '))['interval']==[1,1],
         'Frozen exact scoring')
    return dict(status='step46d_onepass_endpoints_self_test_passed',synthetic_components=3,synthetic_queries=6,
       synthetic_endpoint_attempt_slots=9,mocked_http_posts=8,actual_pinned_request_renderer=True,
       actual_pinned_acquisition_journal=True,actual_pinned_context_parser=True,private_key_separation=True,
       strict_unknown_scoring=True,transport_failure_consumed=True,interrupted_intent_no_retry=True,
       completed_replay_without_calls=True,sealed_receipt_binding=True,overwrite_guard=True,
       model_calls=0,endpoint_inference_authorized=False,evaluation_authorized=False,**FLAGS)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('self-test','run','resume','replay'))
    p.add_argument('--decision-manifest');p.add_argument('--route-lock-manifest');p.add_argument('--run-manifest')
    p.add_argument('--authorize-generation-calls',type=int);x=p.parse_args()
    if x.action!='self-test':
        need(x.decision_manifest==DECISION_PIN and x.route_lock_manifest==LOCK_PIN,'Use exact frozen manifest pins')
        if x.action in ('run','resume'):
            need(x.authorize_generation_calls==CAP,'Explicit authorization of 592 generation attempts required')
        else:need(x.run_manifest is not None,'Run manifest required')
    root=Path.cwd();c,m=deps(root,full=x.action!='self-test')
    if x.action=='self-test':r=self_test(c,m)
    elif x.action=='replay':
        s,_,_,_=replay_run(root,c,m,x.decision_manifest,x.route_lock_manifest,x.run_manifest)
        r=dict(s,run_manifest_sha256=x.run_manifest,replay_model_calls=0)
    else:r=make_run(root,c,m,x.decision_manifest,x.route_lock_manifest,x.authorize_generation_calls,x.action=='resume')
    print(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
