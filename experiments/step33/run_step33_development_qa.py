#!/usr/bin/env python3
"""Development-only DSU QA: replay sealed support decisions, lock exact requests,
execute bounded local calls, report paired intervals and export pre-query features.
No calibration/test QA, no changes to original support labels, no retries.
"""
from __future__ import annotations
import argparse, collections, copy, fcntl, hashlib, importlib.util, json, os, sys, tempfile, zipfile
from pathlib import Path

BASE=Path('results/step33')
LOCK=BASE/'yanami_development_qa_protocol_v1'
RUN=BASE/'yanami_development_qa_run_v1'
REPORT=BASE/'yanami_development_qa_analysis_v1'
SUPPORT_LOCK='34a35a7c546d9a3f02dca0063af0c95339eadd4a9970eed35cd4deed8de56cc4'
SUPPORT_RUN='b39ca1e5d92a76f0eef2f493d51f879b5955bec1578eca5495f7a37ab8162306'
ACQ_SHA='1df7859555175ebd797808d2b1288c23a67ed1a9714f059a97ddcc732fd9bc86'
COMPAT_SHA='010fa01e8501b013bf6f89b4bbb0f5a6bf9288a333b8bff5ed3084eea9d53119'
ACQ_FILE=Path('experiments/step33/run_step33_development_acquisition.py')
COMPAT_FILE=Path('experiments/step33/run_step33_development_acquisition_compat.py')
PROOF=BASE/'yanami_development_acquisition_json_compatibility_v1.json'
SMOKE_N=4
ZERO=dict(calibration_qa_values_read=0,test_qa_values_read=0,network_downloads=0,context_truncation_certified=False,independent_human_gold=False,official_evaluator_reproduced=False)
POLICIES=('fixed_reference','max_bytes','max_coverage_quality','singleton_robust','all_D_text_only','all_M_diagnostic','shared_atomic/gated','shared_atomic/ungated','atomic_control/gated','atomic_control/ungated','structured/gated','structured/ungated')
CANDIDATES=POLICIES[6:]

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def equal(a,b,m):req(canon(a)==canon(b),m)
def load_acq(root,fixture=False):
    p=root/ACQ_FILE
    if fixture and not p.is_file():p=Path(__file__).parent/ACQ_FILE.name
    req(p.is_file() and digest(p)==ACQ_SHA,'Original support runner changed');s=importlib.util.spec_from_file_location('bamo33qa_acq',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def receipt(d,kind,key,body,ident):
    intent=dict(cell=key,model=ident['tag'],digest=ident['digest'],request_sha256=sha(canon(body)))
    ip=d/kind/'intents'/f'{key}.json';rp=d/kind/'receipts'/f'{key}.json'
    req(ip.is_file() and rp.is_file(),'Sealed receipt missing '+kind+'/'+key)
    equal(read(ip),intent,'Intent hash mismatch '+kind+'/'+key);r=read(rp);equal(r['intent'],intent,'Receipt linkage mismatch '+kind+'/'+key);return r['result']

def check_receipts(d,kind,keys):
    for sub in ('intents','receipts'):
        req({p.stem for p in (d/kind/sub).glob('*.json')}==set(keys),'Unexpected '+kind+'/'+sub+' coverage')

def replay_support(root,a,ms,core,eps,spec):
    d=root/a.RUN;ident=spec['identity'];summary=read(d/'summary.json')
    req(summary['status']=='step33_development_support_acquisition_complete_qa_pending' and summary['acquisition_lock_manifest_sha256']==SUPPORT_LOCK,'support status')
    expected=dict(logical_trace_calls=1741,unique_support_cells=1080,support_generation_attempts=1080,support_judge_attempts=1075,synthetic_judge_attempts=4,model_calls=2159,interval_counts={'scored':1071,'context_flagged':5,'uncertain':4},decision_rows=720,**a.ZERO)
    for k,v in expected.items():equal(summary[k],v,'Support summary mismatch '+k)
    equal(read(d/'authorization.json'),dict(lock_manifest_sha256=SUPPORT_LOCK,script_sha256=ACQ_SHA,generation_authorized=1221,judge_authorized=1225,**a.ZERO),'Support authorization changed')
    traces={(eid,m):a.make_trace(e,m,ms,core) for eid,e in eps.items() for m in a.METHODS};anchors=a.anchor_rows(traces)
    equal(anchors,read(root/a.LOCK/'anchor_reservations_private.json'),'Anchor reservations changed')
    jobs=[]
    for k,r in sorted(a.unique_rows(anchors).items()):
        x=r['request'];e=eps[r['episode']];jobs.append(dict(cell=k,episode=r['episode'],allocation=x['allocation'],probe_id=x['probe_id'],request_sha256=sha(canon(a.gen_body(e,x['allocation'],e['probes'][x['probe_id']],ms)))))
    equal(jobs,read(root/a.LOCK/'anchor_requests_private.json'),'Anchor request changed')
    smoke=[]
    for i,(q,r,c,n,y) in enumerate(a.SMOKES,1):
        k=f'{i:02d}';smoke.append(k);v=receipt(d,'smoke',k,a.judge_body(ident['judge'],q,r,c,n,ms),ident['judge']);req(v['operational_compatible'] and v['verdict']==y,'Original smoke failed')
    check_receipts(d,'smoke',smoke);obs={};gkeys=set();jkeys=set();logical=0
    for rnd in range(9):
        rows=a.schedule(rnd,traces);sp=d/'rounds'/f'{rnd:02d}.json';equal(read(sp),dict(round=rnd,reservations=rows),'Support reservation replay mismatch '+str(rnd));new={k:r for k,r in a.unique_rows(rows).items() if k not in obs};links={}
        for k,r in sorted(new.items()):
            x=r['request'];e=eps[r['episode']];p=e['probes'][x['probe_id']];g=receipt(d,'generation',k,a.gen_body(e,x['allocation'],p,ms),ident['generator']);gkeys.add(k);j=None
            if g['scoreable']:
                req(isinstance(g['candidate_answer'],str),'Missing support candidate');j=receipt(d,'judge',k,a.judge_body(ident['judge'],p['question'],p['answer'],g['candidate_answer'],p['scoring_note'],ms),ident['judge']);jkeys.add(k)
            obs[k]=a.observation(g,j)
            for kind in ('generation','judge'):
                for sub in ('intents','receipts'):
                    f=d/kind/sub/f'{k}.json'
                    if f.is_file():links[f.relative_to(d).as_posix()]=digest(f)
        a.settle(rnd,rows,traces,obs);logical+=len(rows)
        equal(read(d/'round_complete'/f'{rnd:02d}.json'),dict(round=rnd,reservation_sha256=digest(sp),journal_sha256=links,logical_calls=logical,physical_cells=len(obs),interval_counts=dict(collections.Counter(v['status'] for v in obs.values()))),'Round settlement mismatch '+str(rnd))
    check_receipts(d,'generation',gkeys);check_receipts(d,'judge',jkeys)
    equal(obs,read(d/'support_observations_private.json'),'Support observations differ')
    dec=a.decision_rows(traces,eps,core,ms);equal(dec,read(d/'budget_decisions_private.json'),'Support decision replay differs')
    req(len(dec)==720 and len(gkeys)==1080 and len(jkeys)==1075 and logical==1741,'Replay coverage mismatch')
    return dec,dict(replayed_support_cells=len(obs),replayed_logical_calls=logical,replayed_decisions=len(dec),reconstructed_support_request_hashes=len(gkeys)+len(jkeys)+len(smoke),support_labels_unchanged=True)

def gen_body(a,ms,e,arm,q):
    # Only question enters original renderer, never answer/reference_image/capability.
    return a.gen_body(e,arm,{'question':q['question']},ms)

def judge_body(a,ms,ident,e,q,candidate):
    j=ms['judge'];b=j.make_request(ident['judge'],'official',q['question'],q['answer'],candidate)
    f=json.loads(b['messages'][1]['content']);f['complete_history_without_image_payloads']=e['history'];f['exact_source_alias_table']=a.identity_table(e['history'])
    if 'reference_image' in q:f['reference_image']=q['reference_image']
    b['messages'][0]['content']=a.official_protocol(ms)['judge_system_prompt'];b['messages'][1]['content']=canon(f).decode();b['keep_alive']='5m'
    return b

def smoke_cases():
    # Synthetic contexts, not drawn from held-out QA. Test exact identity,
    # suffix mismatch, requested completeness, and correction handling.
    h=[dict(round=0,role='user',parts=[dict(type='image',alias='I1',source_image_index='source_image_2'),dict(type='image',alias='I2',source_image_index='source_image_1'),dict(type='text',text='Initially set the color to blue.')]),dict(round=1,role='user',parts=[dict(type='text',text='Correction: the final color must be green.')])]
    e={'history':h};q=dict(question='Which historical image is the target?',answer='source_image_1',reference_image='source_image_1')
    return [(e,q,'I2','yes'),(e,q,'I1','no'),(e,dict(question='Which image is the target and what shape is shown?',answer='source_image_1; a square',reference_image='source_image_1'),'I2','no'),(e,dict(question='What is the final requested color?',answer='Green'),'Blue','no')]

def group_key(eid,arm,qi):return sha(canon(['step33_development_DSU_v1',eid,arm,qi]))

def make_plan(a,ms,eps,qa,dec,full=True):
    by={(r['episode'],r['policy'],r['budget_index']):r for r in dec};req(len(by)==len(dec),'Duplicate decision')
    if full:req(set(by)=={(e,p,b) for e in eps for p in POLICIES for b in (1,2,3)},'Incomplete decision coverage')
    groups={};links=[]
    for (eid,policy,budget),r in sorted(by.items()):
        e=eps[eid];arm=r['allocation'];req(len(arm)==e['plan']['q'] and set(arm)<=set('DLM'),'Invalid allocation')
        p=e['plan'];cost=p['history_bytes']+sum(p['payload_bytes'][i]['LM'.index(v)] for i,v in enumerate(arm) if v!='D')
        req(r['memory_bytes']==cost and r['budget']==p['budget_caps'][budget-1] and (cost<=r['budget'] or policy=='all_M_diagnostic'),'Cost/budget mismatch')
        for q in qa[eid]:
            qi=q['qa_index'];k=group_key(eid,arm,qi);x=dict(group=k,episode=eid,allocation=arm,qa_index=qi,capability=q['capability'],request_sha256=sha(canon(gen_body(a,ms,e,arm,q))))
            equal(groups.setdefault(k,x),x,'Generation group collision');links.append(dict(episode=eid,policy=policy,budget_index=budget,capability=q['capability'],group=k))
    return [groups[k] for k in sorted(groups)],links

def protocol(a,ms,spec,n):
    return dict(version='step33_development_DSU_QA_v1',script_sha256=digest(__file__),original_support_runner_sha256=ACQ_SHA,compatibility_script_sha256=COMPAT_SHA,support_lock_manifest_sha256=SUPPORT_LOCK,support_run_manifest_sha256=SUPPORT_RUN,development_qa_review_manifest_sha256=a.PINS[a.QA],official_protocol=spec['official_protocol'],identity=spec['identity'],generation_cap=n,judge_cap=n+SMOKE_N,synthetic_judge_cap=SMOKE_N,smoke_cases=smoke_cases(),policies=list(POLICIES),question_weight='Equal weight across four capabilities, three budgets, and development components.',reuse='Exact episode/allocation/QA generation group. Judge dedup by exact entire request including context, identity table and reference metadata. Unknown variables remain distinct for different generation groups.',authorization='Development only; no calibration/test access; no retries; preserve original support results.',**ZERO)

def prepare(root,a,ms,core,replay=True,check_live=True):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');h=ms['history'];h.verify(root/a.LOCK,SUPPORT_LOCK);h.verify(root/a.RUN,SUPPORT_RUN)
    req(digest(root/COMPAT_FILE)==COMPAT_SHA,'Compatibility source changed');spec=read(root/a.LOCK/'protocol.json');proof=read(root/PROOF)
    req(proof['original_runner_sha256']==ACQ_SHA and proof['compatibility_script_sha256']==COMPAT_SHA and proof['acquisition_lock_manifest_sha256']==SUPPORT_LOCK and proof['all_protocol_fields_equal'] is True and proof['identity_checks_preserved'] is True and proof['canonical_protocol_sha256']==sha(canon(spec)) and proof['locked_protocol_file_sha256']==digest(root/a.LOCK/'protocol.json'),'Compatibility proof mismatch')
    eps=a.prepare(root,ms);ident=a.live(root,ms) if check_live else spec['identity'];equal(spec,a.protocol(ms,ident),'Actual sealed support protocol changed')
    rows=read(root/a.QA/'development_qa_private.json');equal({r['episode_id']:r['history'] for r in rows},{eid:e['history'] for eid,e in eps.items()},'QA/history mismatch');equal(a.qa_audit(rows),read(root/a.LOCK/'qa_semantic_audit_private.json'),'QA semantic audit changed');qa={r['episode_id']:r['qa'] for r in rows}
    dec,rev=replay_support(root,a,ms,core,eps,spec) if replay else (read(root/a.RUN/'budget_decisions_private.json'),{})
    groups,links=make_plan(a,ms,eps,qa,dec);req(len(links)==2880 and 80<=len(groups)<=2560,'QA plan bounds')
    return eps,qa,dec,spec,groups,links,rev

def lock(root,a,ms,core):
    out=root/LOCK;req(not out.exists(),'Preserve existing QA lock');eps,qa,dec,spec,groups,links,rev=prepare(root,a,ms,core)
    s=dict(status='step33_development_qa_locked_authorization_pending',development_components=20,development_question_values=80,logical_decisions=720,logical_qa_pairs=len(links),unique_generation_groups=len(groups),unique_allocations=len({(g['episode'],g['allocation']) for g in groups}),generation_authorization_required=len(groups),judge_authorization_required=len(groups)+SMOKE_N,synthetic_judge_calls=SMOKE_N,model_calls=0,**rev,**ZERO)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'lock';d.mkdir()
        for name,value in [('protocol.json',protocol(a,ms,spec,len(groups))),('generation_plan_private.json',groups),('logical_links_private.json',links),('summary.json',s)]:a.journal(d/name,value)
        pin=a.seal(d);d.rename(out)
    a.emit(s|{'qa_lock_manifest_sha256':pin})

def execute(a,ms,d,eps,qa,spec,groups,api,resume,verbose=True):
    ident=spec['identity'];n=len(groups)
    for i,(e,q,c,y) in enumerate(smoke_cases(),1):
        v=a.call_once(d,'smoke',f'{i:02d}',judge_body(a,ms,ident,e,q,c),ident['judge'],api,ms['judge'].parse_response,resume,SMOKE_N)
        req(v['operational_compatible'] and v['verdict']==y,'Official context-aware Judge smoke failed; preserve receipts; no QA generation allowed')
    gs={};bodies={};judge_links={}
    for i,g in enumerate(groups,1):
        k=g['group'];e=eps[g['episode']];q=qa[g['episode']][g['qa_index']];b=gen_body(a,ms,e,g['allocation'],q);req(sha(canon(b))==g['request_sha256'],'QA generation body changed')
        v=a.call_once(d,'generation',k,b,ident['generator'],api,lambda x,y,z:a.parse_generation(x,y,z,ms),resume,n);gs[k]=v
        if v['scoreable']:
            jb=judge_body(a,ms,ident,e,q,v['candidate_answer']);jkey=sha(canon(jb));equal(bodies.setdefault(jkey,jb),jb,'Judge hash collision');judge_links[k]=jkey
        if verbose and (i%10==0 or i==n):a.emit(dict(phase='generation',completed=i,total=n,scoreable=sum(x['scoreable'] for x in gs.values())))
    a.save_equal(d/'judge_links_private.json',judge_links)
    js={}
    for i,(k,b) in enumerate(sorted(bodies.items()),1):
        js[k]=a.call_once(d,'judge',k,b,ident['judge'],api,ms['judge'].parse_response,resume,n)
        if verbose and (i%10==0 or i==len(bodies)):a.emit(dict(phase='judge',completed=i,total=len(bodies)))
    check_receipts(d,'smoke',{f'{i:02d}' for i in range(1,SMOKE_N+1)});check_receipts(d,'generation',gs);check_receipts(d,'judge',js)
    result={k:a.observation(g,js[judge_links[k]] if k in judge_links else None) for k,g in gs.items()}
    return result,gs,js,judge_links

def bounds(terms,result,den):
    c=collections.Counter()
    for k,v in terms:c[k]+=v
    lo=hi=0
    for k,v in c.items():
        l,u=result[k]['interval'];lo+=min(v*l,v*u);hi+=max(v*l,v*u)
    return dict(lower=lo/den,upper=hi/den,point=lo/den if lo==hi else None,unknown_nonzero_groups=sum(v!=0 and result[k]['interval']==[0,1] for k,v in c.items()))

def analyses(dec,links,result):
    lookup={(x['episode'],x['policy'],x['budget_index'],x['capability']):x['group'] for x in links};req(len(lookup)==len(links),'logical QA duplicate');dby={(r['episode'],r['policy'],r['budget_index']):r for r in dec};eps=sorted({x['episode'] for x in dec});caps=sorted({x['capability'] for x in links});acc=[];contr=[];training=[]
    for b in ['all',1,2,3]:
        for cap in ['all']+caps:
            axes=[(e,k,c) for e in eps for k in (1,2,3) if b=='all' or b==k for c in caps if cap=='all' or cap==c];den=len(axes)
            for p in POLICIES:
                terms=[(lookup[e,p,k,c],1) for e,k,c in axes];acc.append(dict(policy=p,budget=b,capability=cap,n_components=len(eps),logical_qa=den,**bounds(terms,result,den)))
            for p in POLICIES:
                for ref in ('fixed_reference','shared_atomic/gated','atomic_control/gated','all_D_text_only'):
                    if p==ref:continue
                    terms=[(lookup[e,m,k,c],sign) for e,k,c in axes for m,sign in ((p,1),(ref,-1))];contr.append(dict(policy=p,baseline=ref,budget=b,capability=cap,n_components=len(eps),logical_pairs=den,**bounds(terms,result,den)))
    for e in eps:
        for b in (1,2,3):
            r=dby[e,'fixed_reference',b]
            for p in CANDIDATES:
                a=dby[e,p,b];arm=a['allocation'];ref=r['allocation'];deltas=['DLM'.index(x)-'DLM'.index(y) for x,y in zip(arm,ref)];gap=bounds([(lookup[e,m,b,c],s) for c in caps for m,s in ((p,1),('fixed_reference',-1))],result,len(caps));features={k:a[k] for k in ('support_mean_lower','support_mean_upper','signed_regret_bound','known_candidate_cells','known_reference_cells','probe_count','logical_calls','memory_bytes','budget','certified')}
                features.update(q=len(arm),candidate_D=arm.count('D'),candidate_L=arm.count('L'),candidate_M=arm.count('M'),reference_D=ref.count('D'),reference_L=ref.count('L'),reference_M=ref.count('M'),downgrades=sum(v<0 for v in deltas),upgrades=sum(v>0 for v in deltas),reference_memory_bytes=r['memory_bytes'],same_allocation=arm==ref)
                training.append(dict(component=e,policy=p,budget_index=b,allocation=arm,reference=ref,prequery_features=features,qa_gap=gap,transfer_residual_lower=a['support_mean_lower']-gap['upper'],transfer_residual_upper=a['support_mean_lower']-gap['lower']))
    return acc,contr,training

def report(root,a,dec,links,result,gs,js,jlinks,pin,runpin):
    out=root/REPORT;req(not out.exists(),'Preserve analysis output');acc,contr,training=analyses(dec,links,result);req(len(training)==360,'Development feature coverage')
    policies=[dict(policy=p,mean_memory_bytes=sum(x['memory_bytes'] for x in dec if x['policy']==p)/60,mean_logical_support_calls=sum(x['logical_calls'] for x in dec if x['policy']==p)/60,nonreference_decisions=sum(x['allocation']!=x['reference'] for x in dec if x['policy']==p),certified_decisions=sum(x.get('certified',False) for x in dec if x['policy']==p)) for p in POLICIES]
    key=[x for x in contr if x['budget']=='all' and x['capability']=='all' and (x['baseline']=='fixed_reference' or (x['policy']=='structured/gated' and x['baseline'] in ('atomic_control/gated','shared_atomic/gated')) or (x['policy']=='all_M_diagnostic' and x['baseline']=='all_D_text_only'))]
    s=dict(status='step33_development_qa_analysis_complete_transfer_predictor_pending',qa_lock_manifest_sha256=pin,qa_run_manifest_sha256=runpin,development_components=20,logical_qa=2880,unique_generation_groups=len(gs),unique_judge_requests=len(js),generation_status_counts=dict(collections.Counter(x['status'] for x in gs.values())),group_interval_counts=dict(collections.Counter(x['status'] for x in result.values())),physical_judge_verdict_counts=dict(collections.Counter(x['verdict'] for x in js.values())),synthetic_judge_calls=SMOKE_N,model_calls=len(gs)+len(js)+SMOKE_N,accuracy_rows=len(acc),contrast_rows=len(contr),training_rows=len(training),training_independent_components=20,nonreference_training_rows=sum(not x['prequery_features']['same_allocation'] for x in training),key_contrasts=key,limitations=['Development-only descriptive results, not held-out efficacy or calibration guarantee.','Unknown values retained per physical generation group even if judge request shared.','All-D versus All-M is a diagnostic, not proof of visual necessity; All-M exceeds budget.','Reference-based text-context judge, no visual human gold.','Shared Atomic is an adaptation, not an exact reproduction of Step31.'],**ZERO)
    out.mkdir();public={'summary.json':s,'accuracy.json':acc,'paired_contrasts.json':contr,'policy_costs.json':policies}
    for name,value in public.items():a.journal(out/name,value)
    a.journal(out/'transfer_training_private.json',training);ap=a.seal(out)
    z=out.with_name(out.name+'_aggregate.zip');req(not z.exists(),'Aggregate archive exists')
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
        for name in public:f.write(out/name,name)
        f.writestr('aggregate_manifest.json',canon({name:digest(out/name) for name in public}))
    a.emit(s|{'analysis_manifest_sha256':ap,'aggregate_archive':str(z),'aggregate_archive_sha256':digest(z)})

def run(root,a,ms,core,pin,ga,ja,resume):
    req(pin and ga is not None and ja is not None,'Explicit authorization required');ms['history'].verify(root/LOCK,pin);eps,qa,dec,spec,groups,links,_=prepare(root,a,ms,core,replay=False);n=len(groups)
    req(ga==n and ja==n+SMOKE_N,'Authorization must exactly equal locked call ceilings');equal(read(root/LOCK/'protocol.json'),protocol(a,ms,spec,n),'QA protocol changed');equal(groups,read(root/LOCK/'generation_plan_private.json'),'QA plan changed');equal(links,read(root/LOCK/'logical_links_private.json'),'Logical QA plan changed')
    d=root/RUN;auth=dict(qa_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,**ZERO);ident=spec['identity']
    with (d.parent/'.step33_development_qa_guard').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:req(d.is_dir() and not (d/'manifest.json').exists(),'Resume requires unsealed QA run');equal(read(d/'authorization.json'),auth,'Authorization changed')
        else:req(not d.exists(),'Run exists; use resume');d.mkdir();a.journal(d/'authorization.json',auth)
        for kind in ('generation','judge','smoke'):
            for sub in ('intents','receipts'):(d/kind/sub).mkdir(parents=True,exist_ok=True)
            req({p.name for p in (d/kind/'receipts').glob('*.json')}<={p.name for p in (d/kind/'intents').glob('*.json')},'Orphan receipt')
        def api(path,body):
            diag=ms['diag'];req((path=='/api/ps' and body is None) or (path=='/api/chat' and body.get('model') in (a.TAG,a.JD)),'Forbidden request')
            if body is not None:
                req(json.loads(diag.local_api('/api/version'))['version']==ident['ollama_version'],'Runtime changed');tag=body['model'];tags=json.loads(diag.local_api('/api/tags'))['models'];req(ms['judge'].get_row(tags,tag)['digest']==(a.GDIG if tag==a.TAG else a.JDIG),'Digest changed');return json.loads(diag.local_api(path,canon(body)))
            return json.loads(diag.local_api(path))
        try:result,gs,js,jlinks=execute(a,ms,d,eps,qa,spec,groups,api,resume)
        except a.Paused as e:a.emit(dict(status='step33_development_qa_paused_resume_pending',reason=str(e),**ZERO));return
        equal(a.live(root,ms),ident,'Final runtime identity changed');s=dict(status='step33_development_qa_complete_analysis_pending',qa_lock_manifest_sha256=pin,generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=SMOKE_N,model_calls=len(gs)+len(js)+SMOKE_N,group_status_counts=dict(collections.Counter(x['status'] for x in result.values())),**ZERO)
        a.save_equal(d/'group_results_private.json',result);a.save_equal(d/'summary.json',s);runpin=a.seal(d);a.emit(s|{'qa_run_manifest_sha256':runpin})
        report(root,a,dec,links,result,gs,js,jlinks,pin,runpin)

def analyze(root,a,ms,core,pin,runpin):
    # Recovery if offline analysis was not reached after a sealed QA run.
    req(pin and runpin,'Both manifest pins required');ms['history'].verify(root/LOCK,pin);ms['history'].verify(root/RUN,runpin);eps,qa,dec,spec,groups,links,_=prepare(root,a,ms,core,replay=False,check_live=False);equal(read(root/LOCK/'protocol.json'),protocol(a,ms,spec,len(groups)),'QA protocol changed');equal(groups,read(root/LOCK/'generation_plan_private.json'),'QA plan changed');equal(links,read(root/LOCK/'logical_links_private.json'),'QA links changed')
    # Strictly read existing receipts, never use call_once on a sealed directory.
    d=root/RUN;ident=spec['identity'];gs={};js={};jlinks={}
    for i,(e,q,c,y) in enumerate(smoke_cases(),1):
        v=receipt(d,'smoke',f'{i:02d}',judge_body(a,ms,ident,e,q,c),ident['judge']);req(v['operational_compatible'] and v['verdict']==y,'Smoke mismatch')
    for g in groups:
        k=g['group'];e=eps[g['episode']];q=qa[g['episode']][g['qa_index']];gs[k]=receipt(d,'generation',k,gen_body(a,ms,e,g['allocation'],q),ident['generator'])
        if gs[k]['scoreable']:
            b=judge_body(a,ms,ident,e,q,gs[k]['candidate_answer']);j=sha(canon(b));jlinks[k]=j
            if j not in js:js[j]=receipt(d,'judge',j,b,ident['judge'])
    check_receipts(d,'generation',gs);check_receipts(d,'judge',js);check_receipts(d,'smoke',{f'{i:02d}' for i in range(1,SMOKE_N+1)});equal(jlinks,read(d/'judge_links_private.json'),'Judge links changed');result={k:a.observation(v,js[jlinks[k]] if k in jlinks else None) for k,v in gs.items()};equal(result,read(d/'group_results_private.json'),'Group settlement mismatch');report(root,a,dec,links,result,gs,js,jlinks,pin,runpin)

def self_test(a,ms):
    # Actual source judge and renderer with synthetic inputs. No API connection.
    e=dict(history=smoke_cases()[0][0]['history'],aliases={'p1':'I1','p2':'I2'},levels={'p1':{'L':b'l','M':b'm'},'p2':{'L':b'L','M':b'M'}},plan=dict(q=2,history_bytes=100,payload_bytes=[[10,30],[12,32]],budget_caps=[111,122,142]))
    q=dict(qa_index=0,capability='reference_resolution_grounding',question='Which historical image is the target?',answer='source_image_1',reference_image='source_image_1');ident=dict(generator=dict(tag=a.TAG,digest=a.GDIG),judge=dict(tag=a.JD,digest=a.JDIG,think_setting=None),ollama_version='0.40.18');spec={'identity':ident,'official_protocol':a.official_protocol(ms)}
    b=gen_body(a,ms,e,'LD',q);changed=dict(q,answer='SECRET_REFERENCE',reference_image='SECRET_FIELD',capability='SECRET_CAP');equal(b,gen_body(a,ms,e,'LD',changed),'Answer or metadata leaked to generator');req(len(b['messages'][0]['images'])==1,'attachment count')
    jb=judge_body(a,ms,ident,e,q,'I2');jf=json.loads(jb['messages'][1]['content']);req(jf['exact_source_alias_table'][1]=={'alias':'I2','source_image_index':'source_image_1'} and jf['reference_image']=='source_image_1' and all('images' not in x for x in jb['messages']),'Judge binding mismatch')
    ds=[dict(episode='D001',policy='fixed_reference',budget_index=1,budget=111,allocation='LD',memory_bytes=110),dict(episode='D001',policy='structured/gated',budget_index=1,budget=111,allocation='LD',memory_bytes=110)]
    groups,links=make_plan(a,ms,{'D001':e},{'D001':[q]},ds,False);req(len(groups)==1 and len(links)==2,'Plan deduplication');ds.append(dict(episode='D001',policy='all_D_text_only',budget_index=1,budget=111,allocation='DD',memory_bytes=100));groups,links=make_plan(a,ms,{'D001':e},{'D001':[q]},ds,False);req(len(groups)==2 and len(links)==3,'Distinct allocation group');equal(protocol(a,ms,spec,1),json.loads(canon(protocol(a,ms,spec,1))),'JSON round trip')
    last={};posts=collections.Counter();verdicts=['yes','no','no','no','yes']
    def mock_api(path,body):
        if path=='/api/chat':
            tag=body['model'];last['tag']=tag;posts[tag]+=1;v='I2' if tag==a.TAG else json.dumps({'verdict':verdicts[posts[tag]-1],'reason':'fixture'});return dict(model=tag,done=True,done_reason='stop',prompt_eval_count=100,eval_count=4,message=dict(content=v))
        tag=last['tag'];return dict(models=[dict(name=tag,digest=a.GDIG if tag==a.TAG else a.JDIG,context_length=32768 if tag==a.TAG else 8192)])
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);r,g,j,l=execute(a,ms,d,{'D001':e},{'D001':[q]},spec,groups,mock_api,False,False);req(posts[a.TAG]==2 and posts[a.JD]==5 and len(j)==1 and len(l)==2 and all(v['interval']==[1,1] for v in r.values()),'Mock execution and exact context-aware judge reuse');old=dict(posts);r2,*_=execute(a,ms,d,{'D001':e},{'D001':[q]},spec,groups,mock_api,True,False);equal(r,r2,'Mock replay');req(dict(posts)==old,'Repeated call')
    v={'a':{'interval':[0,1]},'b':{'interval':[0,1]},'c':{'interval':[1,1]}};req(bounds([('a',1),('a',-1)],v,1)['point']==0,'Shared unknown cancellation');req(bounds([('a',1),('b',-1)],v,1)['lower']==-1 and bounds([('a',1),('b',-1)],v,1)['upper']==1,'Distinct unknown variables');req(bounds([('c',1),('a',-1)],v,1)['lower']==0,'Paired bounds')
    # Full-sized synthetic statistics fixture; no real outcome used.
    dec=[];links=[];res={};caps=sorted(a.CAPABILITIES)
    for i in range(20):
        eid=f'D{i+1:03d}'
        for budget in (1,2,3):
            for policy in POLICIES:
                arm='LD' if policy in ('fixed_reference','shared_atomic/gated') else 'DL' if policy in CANDIDATES else 'DD' if policy=='all_D_text_only' else 'MM' if policy=='all_M_diagnostic' else 'LD'
                dec.append(dict(episode=eid,policy=policy,budget_index=budget,budget=150,allocation=arm,reference='LD',memory_bytes=110,logical_calls=10,support_mean_lower=.25,support_mean_upper=.75,signed_regret_bound=-.1,known_candidate_cells=2,known_reference_cells=2,probe_count=6,certified=arm!='LD'))
                for cap in caps:
                    k=sha(canon([eid,arm,cap]));links.append(dict(episode=eid,policy=policy,budget_index=budget,capability=cap,group=k));res[k]={'interval':[0,1] if arm=='LD' else [1,1] if arm=='DL' else [0,0]}
    acc,contr,train=analyses(dec,links,res);req((len(acc),len(contr),len(train))==(240,880,360),'Full-sized statistics coverage')
    z=next(r for r in contr if r['policy']=='shared_atomic/gated' and r['baseline']=='fixed_reference' and r['budget']=='all' and r['capability']=='all');req(z['point']==0,'Cross-budget identical allocation not cancelled')
    req(all('qa_gap' not in t['prequery_features'] for t in train),'Target leaked into features')
    return dict(status='step33_development_qa_self_test_passed',synthetic_accuracy_rows=len(acc),synthetic_contrast_rows=len(contr),synthetic_training_rows=len(train),exact_context_judge_dedup=True,reference_metadata_not_in_generator=True,exact_context_identity_table=True,physical_generation_dedup=True,protocol_json_roundtrip=True,mocked_smoke_generation_judge_resume=True,unknown_group_cancellation=True,distinct_unknown_variables=True,model_calls=0,**ZERO)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','lock','run','resume','analyze']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--qa-manifest');p.add_argument('--qa-run-manifest');p.add_argument('--authorize-generation-calls',type=int);p.add_argument('--authorize-judge-calls',type=int);x=p.parse_args();root=x.root.resolve();a=load_acq(root,x.action=='self-test');ms=a.load(root,x.action=='self-test')
    if x.action=='self-test':a.emit(self_test(a,ms));return
    core=ms['core'].load_core(root)
    if x.action=='lock':lock(root,a,ms,core)
    elif x.action=='analyze':analyze(root,a,ms,core,x.qa_manifest,x.qa_run_manifest)
    else:run(root,a,ms,core,x.qa_manifest,x.authorize_generation_calls,x.authorize_judge_calls,x.action=='resume')
if __name__=='__main__':main()
