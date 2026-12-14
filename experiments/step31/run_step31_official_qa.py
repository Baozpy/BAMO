#!/usr/bin/env python3
"""Step31E: lock and execute prospective official QA on the already locked decisions.
No support acquisition, allocation changes, model substitutions or retries.
Lock is metadata-only. Explicit run/resume authorizes access to selected QA fields.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, json, os, sys, tempfile, time, urllib.request
from pathlib import Path

BASE=Path('results/step31')
REVIEW=BASE/'worldmemarena_support_decision_review_v1'
LOCK=BASE/'worldmemarena_official_qa_protocol_v1'
RUN=BASE/'worldmemarena_official_qa_run_v1'
REVIEW_PIN='ed87907023035859aa750affbdd06825429d0778196c21ee8d6bd272d5fbc1ae'
SUPPORT_PIN='fbbe43a9df19c513032b0e3d2aee562d1b280080a9a5a42bed5b1c2c1d395ed0'
ACQ_PIN='7f97ef2414d2e508e01c040244d665f71736ca76497394f9be250020671061b2'
DEC_PIN='d4c05b2be375ac30f58216409baf015bf72ed75d5ef929821c845ae34f7251d1'
SRC=Path('experiments/step31')
RUNNER_PIN='40bb66d11b22be0fdebbe86127fea44dfc783b33c72edda0d55a27e106938786'
REVIEW_SCRIPT_PIN='1e82751b665682d474670ea6af001dca67bd9b13c82edfc22d9ab603e62cb216'
WRAP_PIN='a21bd2f439a6e6b40b80a3eabf77ecb86563527791004147f3edfb58918b8d8c'
HTTP_PIN='3daf20553c3053d6603cd926baedc28f4e66cd09719560b1de4a79344a7c57ad'
CAP=468
POLICIES=('fixed_reference','max_bytes','max_coverage_quality','singleton_robust','reference_directed/gated','reference_directed/ungated','exploration_only/gated','exploration_only/ungated','coupled_expected_shared/gated','coupled_expected_shared/ungated')
TAGS=('qwen3.5:27b','gemma4:12b')

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def store(r,p,x):
    if p.exists():req(read(p)==x,'Existing receipt differs: '+str(p))
    else:r.journal(p,x)
def group_id(g):return sha(canon(['official_generation_v1',g['model'],g['episode'],g['allocation']]))

def modules(root):
    sys.path.insert(0,str(root))
    p=root/SRC/'run_step31_support_acquisition.py';req(digest(p)==RUNNER_PIN,'Original support runner changed')
    import importlib.util
    s=importlib.util.spec_from_file_location('step31_qa_support_runner',p);r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
    mods=r.algorithms(root)
    for name,pin,key in [('review_step31_support_decisions.py',REVIEW_SCRIPT_PIN,'review'),('resume_step31_parameter_order.py',WRAP_PIN,'wrapper'),('resume_step31_capture_http_error.py',HTTP_PIN,'http')]:
        mods[key]=r.module(root,str(SRC/name),pin)
    return r,mods

def groups_from_decisions(r,cohort,decisions,reviewer):
    eps={e['episode_id']:dict(spec=r.lattice(e['unique_images'],e['costs']['history_bytes'],e['image_payloads'],e['costs']['budget_caps'])) for e in cohort}
    req(len(eps)==len(cohort),'Duplicate episode')
    keys={(t,e['episode_id']) for e in cohort for t in TAGS if t==TAGS[0] or e['cross_model']}
    req({(d['model'],d['episode']) for d in decisions}==keys,'Model/episode coverage changed')
    req(len(decisions)==len(keys)*30,'Decision coverage changed')
    _,groups=reviewer.summarize_decisions(decisions,eps,POLICIES)
    req(len({group_id(g) for g in groups})==len(groups),'Duplicate group')
    return groups

def inputs(root,r,mods):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    j=mods['judge'];p=mods['plan']
    for d,h in {**r.PINS,**p.PINS,REVIEW:REVIEW_PIN,r.RUN:SUPPORT_PIN,r.LOCK:ACQ_PIN}.items():j.verify(root/d,h)
    j.verify_inputs(root)
    report=read(root/REVIEW/'summary.json')
    expected=dict(status='worldmemarena_support_decisions_reviewed_official_qa_protocol_pending',script_sha256=REVIEW_SCRIPT_PIN,support_acquisition_run_manifest_sha256=SUPPORT_PIN,support_acquisition_lock_manifest_sha256=ACQ_PIN,budget_decisions_sha256=DEC_PIN,manifest_members_verified=7757,rounds_replayed=9,decisions_reproduced=2160,support_cells_verified=1940,judge_request_hashes_reconstructed=1921,anchor_request_hashes_matched_to_lock=801,unknown_cells=19,unique_official_allocation_groups=468,unique_official_allocation_groups_by_model={TAGS[0]:335,TAGS[1]:133},model_calls=0,official_qa_calls_authorized=0,qa_text_fields_accessed=0)
    req(all(report[k]==v for k,v in expected.items()),'Decision review differs from completed report')
    cohort=read(root/r.COHORT/'selected_cohort_private.json');req(len(cohort)==48 and len({e['component_id'] for e in cohort})==48 and sum(e['cross_model'] for e in cohort)==24,'Cohort mismatch')
    dp=root/r.RUN/'budget_decisions_private.json';req(digest(dp)==DEC_PIN,'Decision bytes changed')
    decisions=read(dp);groups=groups_from_decisions(r,cohort,decisions,mods['review'])
    req(groups==read(root/REVIEW/'official_allocation_groups_private.json'),'Reviewed group mismatch')
    req(dict(collections.Counter(g['model'] for g in groups))==expected['unique_official_allocation_groups_by_model'],'Group ceiling changed')
    generators=read(root/r.IDENT/'summary.json')['models'];judges=read(root/r.JLOCK/'summary.json')['judges'];req([g['tag'] for g in generators]==list(TAGS) and [g['tag'] for g in judges]==list(j.JUDGES),'Identity coverage')
    req(read(root/r.JLOCK/'judge_protocol.json')==j.protocol(judges),'Judge protocol changed')
    d=read(root/r.DESIGN/'protocol.json');req(tuple(d['algorithms']['policies'])==POLICIES,'Policy list changed')
    spec=dict(protocol='bamo-step31-official-qa-v1',script_sha256=digest(__file__),pins={str(k):v for k,v in {**r.PINS,**p.PINS,REVIEW:REVIEW_PIN,r.RUN:SUPPORT_PIN,r.LOCK:ACQ_PIN}.items()},source_pins={**r.CORE,**r.EXTRA,str(SRC/'run_step31_support_acquisition.py'):RUNNER_PIN,str(SRC/'review_step31_support_decisions.py'):REVIEW_SCRIPT_PIN,str(SRC/'resume_step31_parameter_order.py'):WRAP_PIN,str(SRC/'resume_step31_capture_http_error.py'):HTTP_PIN},budget_decisions_sha256=DEC_PIN,cohort_count=48,cross_model_count=24,logical_decisions=2160,unique_generation_groups=CAP,generation_cap=CAP,primary_judge_cap=CAP,second_judge_cap=CAP,generators=generators,judges=judges,original_metrics=d['metrics'],primary_contrast=['reference_directed/gated','singleton_robust'],primary_model=TAGS[0],primary_budget_weights=[1/3]*3,bootstrap_draws=20000,bootstrap_seed=20261209,secondary_inference='descriptive, no confirmatory multiplicity claims',question_rule='Exact question and answer strings at selected checkpoint/question_index; validate task metadata and nonempty string types before any inference. No question rewrites, no new evidence fields. If schema differs, stop before calls; no silent coercion.',generation_rule='Original pinned context renderer with exact selected official question, no reference answer; same generation options and truncate/shift false. Group by model/episode/allocation, no cross-group outcome substitution.',judge_rule='Original blind official triple rubric; deduplicate exact judge request bytes separately per judge; no new scoring rule. Both judges see all eligible triples regardless of other judge verdict. No adjudication.',unknown_rule='Failed/length/invalid/interrupted generation or judgment remains [0,1]. For paired bounds use each generation group as unknown variable, share across policies within that group, never merge unknown variables across different generation groups solely because answer text matches.',execution_order='All generation in model-major, episode and allocation order, then primary judge, then secondary judge; exact dedup within each judge; no retries.',generation_options=p.OPTIONS,truncate=False,shift=False,judge_protocol_sha256=digest(root/r.JLOCK/'judge_protocol.json'),model_calls=0,official_qa_calls_authorized=0,qa_text_fields_accessed=0,source_history_files_read=0,network_downloads=0,context_truncation_certified=False)
    return spec,groups,cohort

def lock(root,r,mods):
    out=root/LOCK;req(not out.exists(),'Preserve existing official QA lock')
    spec,groups,_=inputs(root,r,mods)
    summary=dict(status='worldmemarena_official_qa_protocol_locked_authorization_pending',unique_generation_groups=CAP,logical_decisions=2160,generation_cap=CAP,primary_judge_cap=CAP,second_judge_cap=CAP,combined_call_cap=3*CAP,decision_review_manifest_sha256=REVIEW_PIN,model_calls=0,official_qa_calls_authorized=0,qa_text_fields_accessed=0,source_history_files_read=0,network_downloads=0,context_truncation_certified=False)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'lock';d.mkdir(mode=0o700)
        for name,obj in [('protocol.json',spec),('groups_private.json',groups),('summary.json',summary)]:r.journal(d/name,obj)
        mods['judge'].write_manifest(d);req(not out.exists(),'Lock exists');d.rename(out)
    return dict(summary,official_qa_protocol_manifest_sha256=digest(out/'manifest.json'))

def select_qa(doc,e):
    req(doc['sample_id']==e['sample_id'],'Official source parent differs')
    cps=[c for c in doc['qa_checkpoints'] if c['checkpoint_id']==e['checkpoint_id']];req(len(cps)==1,'Official checkpoint mismatch')
    i=e['question_index'];qs=cps[0]['questions'];req(type(i) is int and 0<=i<len(qs),'Official question index mismatch')
    row=qs[i];req(row['question_type_abbrev']==e['task'],'Official task metadata differs')
    q=row.get('question');a=row.get('answer')
    req(isinstance(q,str) and bool(q.strip()) and isinstance(a,str) and bool(a.strip()),'Official question/answer schema is not nonempty strings: '+e['episode_id']+' types='+type(q).__name__+'/'+type(a).__name__)
    return q,a

def load_qa(root,r,mods,cohort):
    p=mods['plan'];from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/p.REV
    source={x['path']:x for x in read(root/p.INV/'source_files.json')};docs={};qa={}
    for e in cohort:
        path=e['source_path'];src=source[path]
        if path not in docs:docs[path]=json.loads(p.cached(snap,path,dict(bytes=src['bytes'],raw_sha256=src['sha256']),source_json=True))
        qa[e['episode_id']]=select_qa(docs[path],e)
    return qa

def gen_body(p,g,episodes,qa):
    e=episodes[g['episode']];q,_=qa[g['episode']]
    return dict(p.body(g['model'],e['history'],e['aliases'],e['levels'],g['allocation'],q),truncate=False,shift=False)

def generation_plan(p,groups,episodes,qa):
    return [dict(group_id=group_id(g),model=g['model'],episode=g['episode'],allocation=g['allocation'],request_sha256=sha(canon(gen_body(p,g,episodes,qa)))) for g in groups]

def judgment_plan(j,judge,groups,qa,generated):
    jobs={};links={}
    for g in groups:
        k=group_id(g);v=generated[k]
        if not v['scoreable']:links[k]=None;continue
        q,a=qa[g['episode']];body=j.make_request(judge,'official',q,a,v['candidate_answer']);h=sha(canon(body))
        if h in jobs:req(jobs[h]==body,'Judge hash collision')
        else:jobs[h]=body
        links[k]=h
    return jobs,links

def settle(generated,links,judged):
    rows={}
    for k,g in generated.items():
        h=links[k]
        if not g['scoreable']:
            req(h is None,'Non-scoreable generation linked');iv=[0,1];verdict='uncertain';reason=g['status']
        else:
            j=judged[h];iv=j['interval'];verdict=j['verdict'];req(iv=={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[verdict],'Verdict mismatch');reason=j.get('error') or verdict
            req(j['operational_compatible'] or iv==[0,1],'Incompatible judge resolved')
        rows[k]=dict(interval=iv,verdict=verdict,status=reason,judge_request_sha256=h,unknown_variable_id=k if iv==[0,1] else None)
    return rows

def execute(root,r,mods,pin,auths,resume):
    req(auths==(CAP,CAP,CAP),'Explicit generation and two judge authorizations of 468 each required')
    j=mods['judge'];p=mods['plan'];j.verify(root/LOCK,pin)
    spec,groups,cohort=inputs(root,r,mods);req(spec==read(root/LOCK/'protocol.json') and groups==read(root/LOCK/'groups_private.json'),'Official protocol mismatch')
    # No selected official QA field accessed until after the preceding lock and authorization checks.
    out=root/RUN;auth=dict(protocol_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=CAP,primary_judge_authorized=CAP,second_judge_authorized=CAP,support_calls_authorized=0)
    if resume:req(out.is_dir() and not (out/'manifest.json').exists() and read(out/'authorization.json')==auth,'No matching incomplete QA run')
    else:
        out.mkdir(mode=0o700);r.journal(out/'authorization.json',auth)
    guard=(out/'.run_guard').open('a+b');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original_open=urllib.request.OpenerDirector.open
    try:
        # Reuse the exact original reconstruction including All-M checks and locked JPEG bytes.
        episodes,acq_spec,lattices=r.prepare(root,mods)
        req(acq_spec==read(root/r.LOCK/'protocol.json') and lattices==read(root/r.LOCK/'episode_lattices_private.json'),'Support renderer/lattice differs')
        qa=load_qa(root,r,mods,cohort);req(len(qa)==48,'QA coverage')
        groups=sorted(groups,key=lambda g:(TAGS.index(g['model']),g['episode'],g['allocation']))
        plan=generation_plan(p,groups,episodes,qa)
        store(r,out/'generation_plan_private.json',plan)
        store(r,out/'qa_binding_hashes_private.json',{k:dict(question_sha256=sha(q.encode()),answer_sha256=sha(a.encode())) for k,(q,a) in qa.items()})
        _,proofs=mods['wrapper'].prove_live(mods['identity'],read(root/r.IDENT/'summary.json'))
        req(j.inspect()==spec['judges'],'Judge identity changed')
        r.journal(out/'identity_proofs'/f'{time.time_ns()}.json',dict(ollama_version='0.40.18',proofs=proofs,judges_match=True,protocol_manifest_sha256=pin))
        allowed={x['tag']:x['digest'] for x in spec['generators']+spec['judges']}
        def save_error(row):
            r.journal(out/'http_error_diagnostics_private'/f"{row['captured_at_ns']}.json",row)
            emit(dict(status='official_qa_http_error_captured',http_status=row['http_status'],request_sha256=row['request_sha256']))
        urllib.request.OpenerDirector.open=mods['http'].capture(original_open,save_error)
        def api(path,body):
            if body is None:
                req(path=='/api/ps','Forbidden metadata');return json.loads(mods['diag'].local_api(path))
            tag=body.get('model');req(path=='/api/chat' and tag in allowed,'Forbidden request')
            req(json.loads(mods['diag'].local_api('/api/version'))['version']=='0.40.18','Ollama version changed')
            tags=json.loads(mods['diag'].local_api('/api/tags'))['models'];req(j.get_row(tags,tag)['digest']==allowed[tag],'Model digest changed')
            return json.loads(mods['diag'].local_api(path,canon(body)))
        gen={x['tag']:x for x in spec['generators']};generated={}
        for n,(g,binding) in enumerate(zip(groups,plan),1):
            k=group_id(g);b=gen_body(p,g,episodes,qa);req(sha(canon(b))==binding['request_sha256'],'Generation request changed')
            generated[k]=r.call_once(out,'generation',k,b,gen[g['model']],api,lambda a,b,c:r.parse_generation(a,b,c,mods),resume)
            emit(dict(phase='official_generation',attempt_index=n,total=CAP,model=g['model'],episode=g['episode'],group_id=k,status=generated[k]['status']))
        all_scores={};counts={}
        for kind,judge in zip(('primary_judge','second_judge'),spec['judges']):
            jobs,links=judgment_plan(j,judge,groups,qa,generated);req(len(jobs)<=CAP,'Judge cap exceeded')
            store(r,out/f'{kind}_links_private.json',links)
            results={}
            for n,(h,b) in enumerate(sorted(jobs.items()),1):
                results[h]=r.call_once(out,kind,h,b,judge,api,j.parse_response,resume)
                emit(dict(phase=kind,attempt_index=n,total=len(jobs),verdict=results[h]['verdict']))
            scores=settle(generated,links,results);all_scores[kind]=scores;counts[kind]=len(jobs)
        # Check journal coverage rather than counting pre-existing unrelated files as calls.
        expected={'generation':set(generated)}
        for k in ('primary_judge','second_judge'):expected[k]={v['judge_request_sha256'] for v in all_scores[k].values()}-{None}
        for phase,keys in expected.items():
            for sub in ('intents','receipts'):
                req({f.stem for f in (out/phase/sub).glob('*.json')}==keys,'Journal coverage mismatch '+phase+'/'+sub)
        results=[dict(**g,group_id=group_id(g),generation_status=generated[group_id(g)]['status'],primary=all_scores['primary_judge'][group_id(g)],second=all_scores['second_judge'][group_id(g)]) for g in groups]
        req(sum(len(g['decisions']) for g in results)==2160,'Lost decisions')
        summary=dict(status='worldmemarena_official_qa_complete_statistical_analysis_pending',official_qa_protocol_manifest_sha256=pin,decision_review_manifest_sha256=REVIEW_PIN,generation_attempts=len(generated),primary_judge_attempts=counts['primary_judge'],second_judge_attempts=counts['second_judge'],model_calls=len(generated)+sum(counts.values()),logical_decisions=2160,unique_generation_groups=len(generated),generation_status_counts=dict(collections.Counter(g['status'] for g in generated.values())),primary_group_verdict_counts=dict(collections.Counter(x['primary']['verdict'] for x in results)),second_group_verdict_counts=dict(collections.Counter(x['second']['verdict'] for x in results)),qa_question_fields_accessed=48,qa_answer_fields_accessed=48,support_calls=0,network_downloads=0,context_truncation_certified=False)
        store(r,out/'official_group_results_private.json',results);store(r,out/'summary.json',summary);j.write_manifest(out)
        return dict(summary,official_qa_run_manifest_sha256=digest(out/'manifest.json'))
    finally:
        urllib.request.OpenerDirector.open=original_open;guard.close()

def self_test(r,mods):
    j=mods['judge'];p=mods['plan'];cohort=[dict(episode_id='E1',sample_id='s',checkpoint_id='c',question_index=0,task='VFR')]
    doc=dict(sample_id='s',qa_checkpoints=[dict(checkpoint_id='c',questions=[dict(question='What is shown?',answer='Blue',question_type_abbrev='VFR')])])
    qa={'E1':select_qa(doc,cohort[0])};req(qa['E1']==('What is shown?','Blue'),'QA binding failed')
    def reject(f):
        try:f()
        except (ValueError,KeyError):return
        raise AssertionError('Expected rejection')
    reject(lambda:select_qa(doc,dict(cohort[0],question_index=1)))
    reject(lambda:select_qa(doc,dict(cohort[0],task='VS')))
    doc['qa_checkpoints'][0]['questions'][0]['answer']=['Blue'];reject(lambda:select_qa(doc,cohort[0]))
    groups=[dict(model=TAGS[0],episode='E1',allocation=a,decisions=[]) for a in ('DD','DL','DM')]
    episodes={'E1':dict(history=[[dict(role='user',content='synthetic history',timestamp=None,image_ids=['I1','I2'])]],aliases={'a':'I1','b':'I2'},levels={'a':{'L':b'l','M':b'm'},'b':{'L':b'l2','M':b'm2'}})}
    bodies=[gen_body(p,g,episodes,qa) for g in groups];req(all('Blue' not in canon(b).decode() for b in bodies),'Reference leaked to generator')
    req(len({sha(canon(b)) for b in bodies})==3 and all(b['truncate'] is False and b['shift'] is False for b in bodies),'Generation binding')
    keys=[group_id(g) for g in groups];generated={keys[0]:dict(scoreable=True,status='generated',candidate_answer='Blue'),keys[1]:dict(scoreable=True,status='generated',candidate_answer='Blue'),keys[2]:dict(scoreable=False,status='failed')}
    judge=dict(tag=j.PRIMARY,digest='a'*64,think_setting=None);jobs,links=judgment_plan(j,judge,groups,qa,generated);req(len(jobs)==1 and links[keys[0]]==links[keys[1]] and links[keys[2]] is None,'Dedup mismatch')
    h=next(iter(jobs));req(set(json.loads(jobs[h]['messages'][1]['content']))=={'question','reference_answer','candidate_answer'},'Judge blinding failed')
    resolved=settle(generated,links,{h:dict(verdict='yes',interval=[1,1],operational_compatible=True)});req(resolved[keys[0]]['interval']==resolved[keys[1]]['interval']==[1,1] and resolved[keys[2]]['interval']==[0,1],'Settlement mismatch')
    unknown=settle(generated,links,{h:dict(verdict='uncertain',interval=[0,1],operational_compatible=False)});req(len({x['unknown_variable_id'] for x in unknown.values()})==3,'Cross-group unknown merged')
    calls=[]
    def api(path,b):calls.append(path);return {}
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);ident=dict(tag=TAGS[0],digest='b'*64);body=bodies[0]
        parse=lambda a,b,c:dict(scoreable=True,status='generated',candidate_answer='Blue')
        v=r.call_once(out,'generation',keys[0],body,ident,api,parse,False)
        req(r.call_once(out,'generation',keys[0],body,ident,api,parse,True)==v and len(calls)==2,'Resume repeated request')
        ip=out/'generation'/'intents'/f'{keys[1]}.json';r.journal(ip,dict(cell=keys[1],model=ident['tag'],digest=ident['digest'],request_sha256=sha(canon(bodies[1]))))
        v=r.call_once(out,'generation',keys[1],bodies[1],ident,api,parse,True);req(v['status']=='interrupted' and len(calls)==2,'Interrupted request repeated')
        reject(lambda:r.call_once(out,'generation',keys[0],bodies[2],ident,api,parse,True))
    return dict(status='worldmemarena_official_qa_self_test_passed',synthetic_generation_groups=3,synthetic_unique_judge_requests=1,exact_qa_binding=True,invalid_schema_rejected=True,reference_excluded_from_generation=True,blind_judge_fields=True,exact_triple_dedup=True,unknown_group_variables_preserved=True,resume_no_retry=True,request_tamper_rejected=True,model_calls=0,qa_text_fields_accessed=0,network_downloads=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock','run','resume']);ap.add_argument('--protocol-manifest');ap.add_argument('--authorize-generation-calls',type=int,default=0);ap.add_argument('--authorize-primary-judge-calls',type=int,default=0);ap.add_argument('--authorize-second-judge-calls',type=int,default=0);a=ap.parse_args();root=Path.cwd();r,mods=modules(root)
    if a.action=='self-test':out=self_test(r,mods)
    elif a.action=='lock':out=lock(root,r,mods)
    else:out=execute(root,r,mods,a.protocol_manifest,(a.authorize_generation_calls,a.authorize_primary_judge_calls,a.authorize_second_judge_calls),a.action=='resume')
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
