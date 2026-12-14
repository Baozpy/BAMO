#!/usr/bin/env python3
"""Complete only the 36 missing Development DSU groups in the sealed compression
preview. Reuse original QA request builders, model identity and attempt ledger.
No re-generation of existing groups, no support re-acquisition, no held-out QA.
Report a separate zero-support Reference -> All-D family, not a prefix of the
adaptive families. No method freeze or calibration authorization.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, json, os, tempfile
from pathlib import Path

BASE=Path('results/step33')
SRC=Path('experiments/step33')
PREVIEW_PIN='43ca33f205c3d2388d7e2fc3b379bd22af79a7245b61d5b3d0600c7cac1170d2'
SOURCES={'risk':('prototype_step34_risk_limited_compression.py','cac987ca45616a0bc341eba289970c822b54631e785f9252c28a2893203a0762'),'qa':('run_step33_development_qa.py','3ace56a6ccd999373263aba2c44f5dce862dbd494d247a1e240255430fc8bb6f')}
LOCK=BASE/'yanami_development_compression_completion_lock_v1'
RUN=BASE/'yanami_development_compression_completion_run_v1'
N=36
FLAGS=dict(network_downloads=0,calibration_qa_values_read=0,test_qa_values_read=0,calibration_authorized=False,calibration_executed=False,method_frozen_for_calibration=False,predictor_frozen_for_calibration=False,context_truncation_certified=False,independent_human_gold=False)

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def equal(a,b,m):req(canon(a)==canon(b),m)
def load(root,fixture=False):
    mods={}
    for key,(name,pin) in SOURCES.items():
        p=root/SRC/name
        if fixture and not p.is_file():p=Path(__file__).parent/name
        req(p.is_file() and digest(p)==pin,'Source pin mismatch '+str(p));s=importlib.util.spec_from_file_location('bamo34complete_'+key,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);mods[key]=m
    q=mods['qa'];a=q.load_acq(root,fixture);ms=a.load(root,fixture)
    return mods['risk'],q,a,ms

def missing_plan(q,a,ms,eps,qa,missing,old):
    req(len(missing)==len(set(tuple(t) for t in missing)),'Duplicate missing group');out=[]
    for e,arm,i in missing:
        req(e in eps and e in qa and i in range(len(qa[e])) and (e,arm,i) not in old,'Missing group scope/overlap violation');p=eps[e]['plan'];r=qa[e][i]
        req(r['qa_index']==i and len(arm)==p['q'] and set(arm)<=set('DLM'),'Invalid group identity');c=p['history_bytes']+sum(p['payload_bytes'][j]['LM'.index(v)] for j,v in enumerate(arm) if v!='D');req(c<=max(p['budget_caps']),'Infeasible missing group')
        out.append(dict(group=q.group_key(e,arm,i),episode=e,allocation=arm,qa_index=i,capability=r['capability'],request_sha256=sha(canon(q.gen_body(a,ms,eps[e],arm,r)))))
    req(len({g['group'] for g in out})==len(out),'Group collision');return sorted(out,key=lambda g:g['group'])

def inputs(root,r,q,a,ms,check_live=True):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');r.verify(root/r.OUT,PREVIEW_PIN)
    plans,tr,ref,old=r.reconstruct(root);rows,stats,missing=r.preview(plans,tr,ref,old)
    prev=read(root/r.OUT/'summary.json');req(prev['status']=='step34_development_risk_compression_preview_complete_method_review_pending' and prev['distinct_missing_generation_groups_all_families']==N,'Unexpected preview status/count')
    equal(rows,read(root/r.OUT/'candidate_decisions_private.json'),'Preview decision replay mismatch');equal(stats,prev['families'],'Preview summary replay mismatch');equal(missing,read(root/r.OUT/'missing_generation_groups_private.json'),'Preview missing list mismatch');req(len(rows)==1080 and len(missing)==N and len(old)==752,'Preview coverage mismatch')
    eps,qa,_,spec,old_groups,old_links,_=q.prepare(root,a,ms,None,replay=False,check_live=check_live)
    equal({e:v['plan'] for e,v in eps.items()},plans,'Development plan mismatch');equal(old_groups,read(root/q.LOCK/'generation_plan_private.json'),'Old generation plan mismatch');equal(old_links,read(root/q.LOCK/'logical_links_private.json'),'Old links mismatch');equal(q.protocol(a,ms,spec,len(old_groups)),read(root/q.LOCK/'protocol.json'),'Original QA protocol changed')
    groups=missing_plan(q,a,ms,eps,qa,missing,old);req(len(groups)==N and not ({g['group'] for g in old_groups}&{g['group'] for g in groups}),'Old generation overlap')
    return plans,tr,ref,old,rows,eps,qa,spec,groups

def protocol(r,q,spec,groups):
    return dict(version='step34_development_compression_completion_v1',script_sha256=digest(__file__),source_scripts={k:list(v) for k,v in SOURCES.items()},preview_manifest_sha256=PREVIEW_PIN,source_manifests=r.PINS,identity=spec['identity'],official_protocol=spec['official_protocol'],smoke_cases=q.smoke_cases(),generation_cap=len(groups),judge_cap=len(groups)+q.SMOKE_N,scope='Only missing Development groups; preserve all prior intervals, including prior unknowns. Same original QA rubric and generation request. Dedup new judge bodies within this supplement, not against original run. No retry.',**FLAGS)

def lock(root,r,q,a,ms):
    out=root/LOCK;req(not out.exists(),'Preserve existing completion lock');*_,spec,groups=inputs(root,r,q,a,ms)
    s=dict(status='step34_development_compression_completion_locked_authorization_pending',preview_manifest_sha256=PREVIEW_PIN,previous_generation_groups=752,missing_generation_groups=len(groups),distinct_missing_allocations=len({(g['episode'],g['allocation']) for g in groups}),generation_authorization_required=len(groups),judge_authorization_required=len(groups)+q.SMOKE_N,model_calls=0,**FLAGS)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'lock';d.mkdir()
        for name,value in [('protocol.json',protocol(r,q,spec,groups)),('generation_plan_private.json',groups),('summary.json',s)]:a.journal(d/name,value)
        pin=a.seal(d);d.rename(out)
    a.emit(s|{'completion_lock_manifest_sha256':pin})

def merge(q,old,groups,results):
    req(len(groups)==len(results) and {g['group'] for g in groups}==set(results),'Supplement result coverage');new=dict(old)
    for g in groups:
        k=(g['episode'],g['allocation'],g['qa_index']);req(k not in new and g['group']==q.group_key(*k),'Existing group overwrite or bad identity');iv=tuple(results[g['group']]['interval']);req(iv in ((0,0),(1,1),(0,1)),'Bad interval');new[k]=iv
    req(all(new[k]==v for k,v in old.items()),'Old score changed');return new

def bound(terms,by):
    counts=collections.Counter()
    for k,c in terms:counts[k]+=c
    lo=hi=0
    for k,c in counts.items():
        req(k in by,'Missing evaluated group');l,u=by[k];lo+=min(c*l,c*u);hi+=max(c*l,c*u)
    return lo,hi

def report(r,q,plans,tr,ref,old,old_rows,groups,results):
    by=merge(q,old,groups,results);rows,stats,missing=r.preview(plans,tr,ref,by);req(not missing,'Missing group after completion')
    # Only QA fields may change: candidate selection and all costs must be exact.
    skip={'qa_loss_quarter_interval','missing_generation_groups','existing_unknown_groups'}
    equal([{k:v for k,v in x.items() if k not in skip} for x in rows],[{k:v for k,v in x.items() if k not in skip} for x in old_rows],'Candidate changed during QA completion')
    for m in r.METHODS:
        for lev in r.LEVELS:
            rr=[x for x in rows if x['method']==m and x['level']==lev];den=len(rr)*4;terms=[((x['episode'],x['allocation'],i),1) for x in rr for i in range(4)];ref_terms=[((x['episode'],x['reference'],i),-1) for x in rr for i in range(4)];Dterms=[((x['episode'],'D'*plans[x['episode']]['q'],i),-1) for x in rr for i in range(4)]
            v=stats[m]['levels'][lev];v['mean_QA_accuracy_bounds']=[x/den for x in bound(terms,by)];v['QA_gap_vs_reference_bounds']=[x/den for x in bound(terms+ref_terms,by)];v['QA_gap_vs_all_D_bounds']=[x/den for x in bound(terms+Dterms,by)]
    # Static two-level baseline has no intermediate policy to pay for. Never
    # inherit the risk envelope of an adaptive family when evaluating All-D alone.
    static={}
    for lev in ('reference','all_D'):
        v=dict(stats[r.METHODS[0]]['levels'][lev]);v['prefix_envelope_loss_count_bounds']=list(v['component_any_budget_loss_count_bounds']);v['prefix_distinct_missing_generation_groups']=0
        req(v['mean_logical_support_calls']==0,'Static policy must not acquire support');static[lev]=v
        for m in r.METHODS[1:]:
            w=stats[m]['levels'][lev];req(w['component_any_budget_loss_count_bounds']==v['component_any_budget_loss_count_bounds'] and w['mean_memory_bytes']==v['mean_memory_bytes'] and w['mean_QA_accuracy_bounds']==v['mean_QA_accuracy_bounds'],'Endpoint differs across families')
    return rows,dict(families=stats,static_reference_all_D_family=dict(levels=static,description='Independent two-level family; zero support acquisition. No adaptive intermediate-level envelope.'),original_generation_groups=len(old),supplement_generation_groups=len(groups),combined_generation_groups=len(by),missing_generation_groups=0,existing_unknown_groups=sum(v==(0,1) for v in old.values()),new_unknown_groups=sum(tuple(v['interval'])==(0,1) for v in results.values()),development_components=len(plans),policy_rows=len(rows),scoring='Original Mistral protocol; not a full blind re-score. Descriptive Development only. Unknown intervals retained.',**FLAGS)

def run(root,r,q,a,ms,pin,ga,ja,resume):
    req(pin and ga==N and ja==N+q.SMOKE_N,'Explicit 36 generation/40 judge authorization required');r.verify(root/LOCK,pin)
    plans,tr,ref,old,old_rows,eps,qa,spec,groups=inputs(root,r,q,a,ms);equal(protocol(r,q,spec,groups),read(root/LOCK/'protocol.json'),'Completion protocol changed');equal(groups,read(root/LOCK/'generation_plan_private.json'),'Completion plan changed')
    d=root/RUN;ident=spec['identity'];auth=dict(completion_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,**FLAGS)
    with (d.parent/'.step34_compression_completion_guard').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:req(d.is_dir() and not (d/'manifest.json').exists(),'Resume requires unsealed completion run');equal(read(d/'authorization.json'),auth,'Authorization changed')
        else:req(not d.exists(),'Run exists; use resume');d.mkdir();a.journal(d/'authorization.json',auth)
        for kind in ('generation','judge','smoke'):
            for sub in ('intents','receipts'):(d/kind/sub).mkdir(parents=True,exist_ok=True)
            req({p.name for p in (d/kind/'receipts').glob('*.json')}<={p.name for p in (d/kind/'intents').glob('*.json')},'Orphan receipt')
        def api(path,body):
            diag=ms['diag'];req((path=='/api/ps' and body is None) or (path=='/api/chat' and body.get('model') in (a.TAG,a.JD)),'Forbidden request')
            if body is not None:
                req(json.loads(diag.local_api('/api/version'))['version']==ident['ollama_version'],'Runtime changed');tag=body['model'];tags=json.loads(diag.local_api('/api/tags'))['models'];req(ms['judge'].get_row(tags,tag)['digest']==(a.GDIG if tag==a.TAG else a.JDIG),'Digest changed');return json.loads(diag.local_api(path,canon(body)))
            return json.loads(diag.local_api(path))
        try:results,gs,js,_=q.execute(a,ms,d,eps,qa,spec,groups,api,resume)
        except a.Paused as e:a.emit(dict(status='step34_compression_completion_paused_resume_pending',reason=str(e),**FLAGS));return
        equal(a.live(root,ms),ident,'Runtime identity changed');rows,s=report(r,q,plans,tr,ref,old,old_rows,groups,results);s.update(status='step34_development_compression_completion_complete_method_decision_pending',completion_lock_manifest_sha256=pin,generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=q.SMOKE_N,model_calls=len(gs)+len(js)+q.SMOKE_N,interval_counts=dict(collections.Counter(v['status'] for v in results.values())))
        a.save_equal(d/'group_results_private.json',results);a.save_equal(d/'candidate_decisions_private.json',rows);a.save_equal(d/'summary.json',s);runpin=a.seal(d);a.emit(s|{'completion_run_manifest_sha256':runpin})

def self_test(r,q,a,ms):
    # Reuse actual pinned QA runner's mock API, judge identity, no-retry and
    # exact dedup tests, without a live Ollama connection.
    s=q.self_test(a,ms);req(s['mocked_smoke_generation_judge_resume'],'QA fixture failed')
    p=dict(q=2,history_bytes=10,payload_bytes=[[2,6],[3,8]],budget_caps=[12,15,19]);plans={'D001':p};tr={('D001',m):{} for m in r.METHODS};ref={('D001',k):{'allocation':'LD'} for k in (1,2,3)}
    old={('D001','LD',i):(1,1) for i in range(4)};old['D001','LD',0]=(0,1)
    rows,_,missing=r.preview(plans,tr,ref,old);req(missing==[('D001','DD',i) for i in range(4)],'Fixture missing coverage')
    h=q.smoke_cases()[0][0]['history'];e=dict(history=h,aliases={'p1':'I1','p2':'I2'},levels={'p1':{'L':b'l','M':b'm'},'p2':{'L':b'L','M':b'M'}},plan=p);qa={'D001':[dict(qa_index=i,capability='fixture',question='Question '+str(i),answer='SECRET',reference_image='SECRET') for i in range(4)]};groups=missing_plan(q,a,ms,{'D001':e},qa,missing,old)
    changed={'D001':[dict(z,answer='CHANGED',reference_image='CHANGED') for z in qa['D001']]};equal(groups,missing_plan(q,a,ms,{'D001':e},changed,missing,old),'Reference leaked into supplement plan')
    try:missing_plan(q,a,ms,{'D001':e},qa,[('D001','LD',0)],old)
    except ValueError:pass
    else:raise AssertionError('Old group accepted')
    results={g['group']:{'interval':[0,0] if g['qa_index']==0 else [1,1]} for g in groups};_,z=report(r,q,plans,tr,ref,old,rows,groups,results);req(z['combined_generation_groups']==8 and z['existing_unknown_groups']==1 and z['static_reference_all_D_family']['levels']['reference']['QA_gap_vs_reference_bounds']==[0,0],'Merge/unknown cancellation')
    req(z['static_reference_all_D_family']['levels']['all_D']['prefix_envelope_loss_count_bounds']==[0,1],'Static risk interval')
    # Demonstrate static endpoints do not inherit intermediate failure even
    # when an adaptive family has a failed intermediate policy.
    p2=dict(p,budget_caps=[15,16,19]);p2s={'D001':p2};r2={('D001',k):{'allocation':'LL'} for k in (1,2,3)};t2={}
    for m in r.METHODS:
        t2['D001',m]={(arm,j):iv for j in r.panel_ids(2,m) for arm,iv in [('LL',(1,1)),('LD',(1,1)),('DD',(0,0))]}
    by2={('D001',arm,i):(0,0) if arm=='LD' and i==0 else (1,1) for arm in ('LL','LD','DD') for i in range(4)}
    rows2,_,miss2=r.preview(p2s,t2,r2,by2);req(not miss2,'Static counterexample fixture')
    _,z2=report(r,q,p2s,t2,r2,by2,rows2,[],{});req(z2['families']['structured']['levels']['all_D']['prefix_envelope_loss_count_bounds']==[1,1] and z2['static_reference_all_D_family']['levels']['all_D']['prefix_envelope_loss_count_bounds']==[0,0],'Static versus prefix distinction')
    a.emit(dict(status='step34_compression_completion_self_test_passed',original_QA_mock_execution=True,original_QA_resume=True,missing_only_plan=True,old_generation_rejected=True,reference_input_isolation=True,old_unknown_preserved=True,candidate_immutability=True,static_two_level_risk=True,shared_unknown_cancellation=True,model_calls=0,**FLAGS))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','lock','run','resume']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--completion-manifest');p.add_argument('--authorize-generation-calls',type=int);p.add_argument('--authorize-judge-calls',type=int);x=p.parse_args();root=x.root.resolve();r,q,a,ms=load(root,x.action=='self-test')
    if x.action=='self-test':self_test(r,q,a,ms)
    elif x.action=='lock':lock(root,r,q,a,ms)
    else:run(root,r,q,a,ms,x.completion_manifest,x.authorize_generation_calls,x.authorize_judge_calls,x.action=='resume')
if __name__=='__main__':main()
