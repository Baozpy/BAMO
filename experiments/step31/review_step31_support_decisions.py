#!/usr/bin/env python3
"""Step31D.3 offline replay and review of the completed prospective support run.
No model/network calls, source history access, official QA text, or outcome-based
changes to cohort, algorithms, support observations, budgets or allocations.
"""
from __future__ import annotations
import argparse, collections, importlib.util, json, math, os, re, sys, tempfile
from pathlib import Path
import numpy as np

RUN_PIN='fbbe43a9df19c513032b0e3d2aee562d1b280080a9a5a42bed5b1c2c1d395ed0'
LOCK_PIN='7f97ef2414d2e508e01c040244d665f71736ca76497394f9be250020671061b2'
RUNNER_PIN='40bb66d11b22be0fdebbe86127fea44dfc783b33c72edda0d55a27e106938786'
WRAPPER_PIN='a21bd2f439a6e6b40b80a3eabf77ecb86563527791004147f3edfb58918b8d8c'
HTTP_PIN='3daf20553c3053d6603cd926baedc28f4e66cd09719560b1de4a79344a7c57ad'
SCRIPT='experiments/step31/run_step31_support_acquisition.py'
OUT=Path('results/step31/worldmemarena_support_decision_review_v1')
ZERO=dict(model_calls=0,official_qa_calls_authorized=0,qa_text_fields_accessed=0,source_history_files_read=0,network_downloads=0,context_truncation_certified=False)
EXPECTED=dict(support_generation_attempts=1940,primary_support_judge_attempts=1921,model_calls=3861,unique_support_cells=1940,logical_trace_calls=4131,decision_rows=2160,interval_counts=dict(scored=1921,context_flagged=15,failed=3,interrupted=1))

def req(c,m):
    if not c:raise ValueError(m)
def hash_ok(h):return isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h) is not None

def load_runner(root):
    import hashlib
    p=root/SCRIPT;req(hashlib.sha256(p.read_bytes()).hexdigest()==RUNNER_PIN,'Original runner changed')
    spec=importlib.util.spec_from_file_location('step31_original_support_runner_review',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def episode_specs(r,cohort,annotations,locked):
    by=collections.defaultdict(list)
    for a in annotations:by[a['episode_id']].append(a)
    episodes={};specs=[]
    for e in cohort:
        eid=e['episode_id'];rows=sorted(by[eid],key=lambda x:x['image_alias']);q=e['unique_images'];cost=e['costs'];payloads=e['image_payloads']
        req(len(rows)==len(payloads)==q and [a['image_alias'] for a in rows]==[x['alias'] for x in payloads],'Annotation alias mismatch')
        s=r.lattice(q,cost['history_bytes'],payloads,cost['budget_caps']);episodes[eid]=dict(spec=s,cross=e['cross_model'],rows=rows)
        specs.append(dict(episode_id=eid,cross_model=e['cross_model'],serialized_history_sha256=e['serialized_history_sha256'],support_ids=[a['annotation_id'] for a in rows],**s))
    req(specs==locked,'Locked lattice reconstruction mismatch');return episodes

def file_map(out,phase,sub,r):
    d=out/phase/sub;req(d.is_dir(),'Missing journal directory '+str(d));files=list(d.glob('*.json'));req(all(hash_ok(p.stem) for p in files),'Bad cell filename');return {p.stem:r.read(p) for p in files}

def counter_rows(stats):
    return [dict(group=list(k),attempted=sum(c.values()),**dict(c)) for k,c in sorted(stats.items())]

def audit_replay(r,mods,episodes,spec,stages,completes,gi,gr,ji,jr,locked_anchors,stored_obs,stored_dec,manifest,verbose=False):
    """Recompute selection from each trace's own paid evidence, not logged picks."""
    req(set(gi)==set(gr) and set(ji)==set(jr),'Incomplete/orphan journal')
    gen={v['tag']:v for v in spec['generator_identity']};judge=spec['primary_judge'];inst=r.instances(episodes,mods);priors={};observations={};cellmeta={};roundstats=[];unknown=[];support_stats=collections.defaultdict(collections.Counter);reason_counts=collections.Counter();model_counts=collections.defaultdict(collections.Counter)
    req(len(stages)==len(completes)==9,'Require exactly nine completed rounds')
    anchor_hash={a['cell']:a['request_sha256'] for a in locked_anchors};req(len(anchor_hash)==len(locked_anchors),'Duplicate anchor cell')
    for rnd in range(9):
        rows,pending,_=r.schedule(rnd,inst,priors,mods);stage=dict(round=rnd,reservations=rows)
        req(stages[rnd]==stage,f'Selection replay mismatch round {rnd}')
        if rnd==0: req([{k:v for k,v in a.items() if k!='request_sha256'} for a in locked_anchors]==rows,'Anchor reservation differs')
        unique={}
        for row in rows: unique.setdefault(row['cell'],row)
        new=set(unique)-set(observations);links={}
        for cell in sorted(new):
            row=unique[cell];tag=row['model'];eid=row['episode'];a=row['request']['allocation'];task=row['request']['task'];req(cell==r.key(tag,eid,a,task),'Cell identity mismatch')
            intent=gi[cell];rec=gr[cell];req(rec['intent']==intent,'Generation receipt/intent mismatch')
            req(set(intent)=={'cell','model','digest','request_sha256'} and intent['cell']==cell and intent['model']==tag and intent['digest']==gen[tag]['digest'] and hash_ok(intent['request_sha256']),'Generation identity mismatch')
            if rnd==0:req(intent['request_sha256']==anchor_hash[cell],'Anchor request hash differs')
            g=rec['result'];req(type(g['scoreable']) is bool,'Malformed scoreable flag');j=None
            if g['scoreable']:
                req(g['status']=='generated' and g['operational_compatible'] is True and isinstance(g['candidate_answer'],str),'Malformed candidate')
                tele=g['telemetry'];req(tele['operational_compatible'] is True and tele['done_reason']=='stop' and all(tele['checks'].values()),'Scoreable telemetry mismatch')
                req(tele['output_sha256']==r.sha(g['candidate_answer'].encode()),'Candidate text hash differs')
                jintent=ji[cell];jrec=jr[cell];req(jrec['intent']==jintent,'Judge receipt/intent mismatch')
                body=r.judge_body(episodes[eid],row['request'],g['candidate_answer'],judge,mods)
                req(jintent==dict(cell=cell,model=judge['tag'],digest=judge['digest'],request_sha256=r.sha(r.canon(body))),'Blind judge request mismatch')
                j=jrec['result']
                req(j['verdict'] in ('yes','no','uncertain') and type(j['operational_compatible']) is bool,'Malformed judge receipt')
                if j['operational_compatible']:req(j['interval']=={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[j['verdict']],'Judge interval differs')
            else:
                req(g['status'] in ('context_flagged','failed','interrupted') and cell not in ji,'Unexpected failed generation judgment')
            o=r.observation(g,j);req(o['interval'] in ([0,0],[1,1],[0,1]),'Invalid observation interval');observations[cell]=o;cellmeta[cell]=row
            outcome='yes' if o['interval']==[1,1] else 'no' if o['interval']==[0,0] else 'unknown';m=model_counts[tag];m['physical_support_cells']+=1;m['primary_judge_attempts']+=int(j is not None)
            for k in [('model',tag),('model_episode',tag,eid),('model_round',tag,str(rnd)),('model_target_quality',tag,a[task]),('model_allocation',tag,a),('phase_target_quality',tag,'anchor' if rnd==0 else 'adaptive',a[task])]: support_stats[k][outcome]+=1
            if outcome=='unknown':
                tele=g.get('telemetry',{});reasons=[]
                if o['status']=='context_flagged':
                    if tele.get('done_reason')!='stop':reasons.append('done_reason:'+str(tele.get('done_reason')))
                    reasons += ['check:'+k for k,v in tele.get('checks',{}).items() if not v]
                    if not reasons:reasons=['other_generation_validation']
                else:reasons=[str(g.get('error') or (j or {}).get('error') or o['status'])]
                reason_counts.update(reasons);unknown.append(dict(cell=cell,model=tag,episode=eid,round=rnd,allocation=a,target_index=task,target_quality=a[task],status=o['status'],reasons=reasons,prompt_eval_count=tele.get('prompt_eval_count'),eval_count=tele.get('eval_count')))
            for phase in ('generation','judge') if j is not None else ('generation',):
                for sub in ('intents','receipts'):
                    rel=f'{phase}/{sub}/{cell}.json';links[rel]=manifest[rel]
        r.settle_round(rnd,rows,pending,inst,priors,observations,mods)
        logical=sum(a.calls_used for als in inst.values() for a in als.values());statuses=dict(collections.Counter(o['status'] for o in observations.values()))
        complete=dict(round=rnd,reservation_sha256=manifest[f'rounds/{rnd:02d}.json'],journal_sha256=links,unique_observations=len(observations),logical_trace_calls=logical,interval_counts=statuses)
        req(completes[rnd]==complete,f'Round completion mismatch {rnd}')
        roundstats.append(dict(round=rnd,reservations=len(rows),new_physical_cells=len(new),cumulative_physical_cells=len(observations),cumulative_logical_calls=logical))
        if verbose: print(json.dumps(dict(stage='offline_replay',**roundstats[-1])),flush=True)
    req(set(gi)==set(observations) and set(ji)=={k for k,g in gr.items() if g['result']['scoreable']},'Extra or missing attempts')
    req(observations==stored_obs,'Final observations differ')
    dec=r.final_decisions(inst,priors,mods);req(dec==stored_dec,'Final decision replay differs')
    for tag in gen:
        model_counts[tag]['logical_trace_calls']=sum(a.calls_used for (m,_),als in inst.items() if m==tag for a in als.values())
    bymodel={tag:dict(model_counts[tag],interval_counts=dict(collections.Counter(observations[k]['status'] for k,row in cellmeta.items() if row['model']==tag))) for tag in gen}
    return dec,dict(rounds=roundstats,by_model=bymodel,unknown_cells=unknown,unknown_reason_counts=dict(reason_counts),support_groups=counter_rows(support_stats))

def summarize_decisions(dec,episodes,policies):
    seen=set();groups=collections.defaultdict(list);stats=collections.defaultdict(list);lookup={}
    for d in dec:
        tag=d['model'];eid=d['episode'];s=episodes[eid]['spec'];b=d['budget'];a=d['allocation'];pol=d['policy'];req(pol in policies and b in s['budgets'] and a in s['arms'],'Invalid decision')
        k=(tag,eid,b,pol);req(k not in seen,'Duplicate decision');seen.add(k);lookup[k]=d
        i=s['arms'].index(a);req(d['memory_bytes']==s['costs'][i]<=b,'Infeasible decision')
        if pol.endswith('/gated'):req(a==d['reference'] or (d['certified'] is True and d['signed_bound']<=-1e-8),'Gate violation')
        rank=s['budgets'].index(b)+1;stats[(tag,rank,pol)].append(d);groups[(tag,eid,a)].append(dict(policy=pol,budget=b,budget_index=rank))
    for tag,eid,_,_ in seen:
        req(all((tag,eid,b,pol) in seen for b in episodes[eid]['spec']['budgets'] for pol in policies),'Policy coverage mismatch')
    rows=[]
    for (tag,rank,pol),ds in sorted(stats.items()):
        signed=[d['signed_bound'] for d in ds if d['signed_bound'] is not None];certified=[d for d in ds if d['certified'] is True];paired=[lookup[(d['model'],d['episode'],d['budget'],'singleton_robust')] for d in ds]
        rows.append(dict(model=tag,budget_index=rank,policy=pol,decisions=len(ds),certified_nonreference=len(certified) if signed else None,reference_selected=sum(d['allocation']==d['reference'] for d in ds),mean_memory_bytes=sum(d['memory_bytes'] for d in ds)/len(ds),mean_budget_utilization=sum(d['memory_bytes']/d['budget'] for d in ds)/len(ds),mean_logical_calls=sum(d['logical_calls'] for d in ds)/len(ds),mean_signed_bound=sum(signed)/len(signed) if signed else None,mean_certified_regret_gap_lower_bound=sum(-d['signed_bound'] for d in certified)/len(certified) if certified else None,same_allocation_as_singleton=sum(d['allocation']==p['allocation'] for d,p in zip(ds,paired))))
    plan=[dict(model=t,episode=e,allocation=a,decisions=sorted(ds,key=lambda x:(x['budget_index'],x['policy']))) for (t,e,a),ds in sorted(groups.items())]
    return rows,plan

def review_proofs(root,r,run,manifest,gen):
    wrap=r.module(root,'experiments/step31/resume_step31_parameter_order.py',WRAPPER_PIN)
    http_script=root/'experiments/step31/resume_step31_capture_http_error.py'
    if http_script.exists():req(r.digest(http_script)==HTTP_PIN,'HTTP wrapper changed')
    proofs=sorted((run/'identity_resume_proofs').glob('*.json'));req(bool(proofs),'Expected parameter-order resume evidence missing')
    for p in proofs:
        x=r.read(p);req(x['status']=='step31_parameter_order_equivalence_proved_before_resume' and x['original_runner_sha256']==RUNNER_PIN and x['wrapper_sha256']==WRAPPER_PIN and x['original_identity_manifest_sha256']==r.PINS[r.IDENT] and x['acquisition_lock_manifest_sha256']==LOCK_PIN and x['original_authorization_sha256']==r.digest(run/'authorization.json') and x['ollama_version']=='0.40.18','Recovery provenance mismatch')
        req([v['tag'] for v in x['proofs']]==list(r.TAGS),'Recovery model coverage')
        for v in x['proofs']:
            old=gen[v['tag']];req(v['digest']==old['digest'] and v['all_other_original_identity_fields_match'] is True and v['locked_parameters_sha256']==old['parameters_sha256']==v['reconstructed_parameters_sha256']==wrap.sha_text(v['reconstructed_locked_parameters']) and v['current_parameters_sha256']==wrap.sha_text(v['current_parameters']),'Recovery proof hash differs')
            req(wrap.parameter_groups(v['current_parameters'])==wrap.parameter_groups(v['reconstructed_locked_parameters']),'Recovery changed parameter block')
    errors=sorted((run/'http_error_diagnostics_private').glob('*.json'));intents=[r.read(p) for p in (run/'generation'/'intents').glob('*.json')]+[r.read(p) for p in (run/'judge'/'intents').glob('*.json')];hashes={v['request_sha256'] for v in intents}
    if errors:req(http_script.is_file(),'HTTP sidecars require pinned diagnostic wrapper')
    for p in errors:
        x=r.read(p);req(x['request_sha256'] in hashes and x['original_request_unchanged'] is True and x['retry'] is False,'HTTP sidecar unmatched')
    return dict(parameter_order_proof_files=len(proofs),http_error_sidecars=len(errors),note='Historical proof receipts only; no new live-model inspection. Error text intentionally not exported.')

def review(root,r,mods):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');out=root/OUT;req(not out.exists(),'Preserve existing review receipt');run=root/r.RUN;lock=root/r.LOCK;j=mods['judge']
    manifest=j.verify(run,RUN_PIN);j.verify(lock,LOCK_PIN)
    for d,h in {**r.PINS,**mods['plan'].PINS}.items():j.verify(root/d,h)
    j.verify_inputs(root)
    s=r.read(run/'summary.json');req(s['status']=='worldmemarena_support_acquisition_complete_decisions_review_pending' and s['acquisition_lock_manifest_sha256']==LOCK_PIN,'Run status/pin mismatch');req(all(s[k]==v for k,v in EXPECTED.items()),'Actual reported run counts differ');req(s['official_qa_calls_authorized']==s['qa_text_fields_accessed']==0,'Unexpected QA authorization')
    spec=r.read(lock/'protocol.json');req(spec['script_sha256']==RUNNER_PIN and spec['source_pins']=={**r.CORE,**r.EXTRA} and spec['numpy_version']==np.__version__ and spec['generator_identity']==r.read(root/r.IDENT/'summary.json')['models'] and spec['primary_judge']==r.read(root/r.JLOCK/'summary.json')['judges'][0],'Execution configuration differs')
    req(r.read(run/'authorization.json')==dict(acquisition_lock_manifest_sha256=LOCK_PIN,script_sha256=RUNNER_PIN,support_calls_authorized=2529,primary_judge_calls_authorized=2529,**r.ZERO),'Original authorization differs')
    cohort=r.read(root/r.COHORT/'selected_cohort_private.json');annotations=r.read(root/r.ANNOT/'support_annotations_private.json');req(len(cohort)==48 and sum(e['cross_model'] for e in cohort)==24 and len(annotations)==179,'Cohort coverage')
    episodes=episode_specs(r,cohort,annotations,r.read(lock/'episode_lattices_private.json'))
    gen={v['tag']:v for v in spec['generator_identity']};recovery=review_proofs(root,r,run,manifest,gen)
    for d in ('rounds','round_complete'):
        req({p.name for p in (run/d).glob('*.json')}=={f'{i:02d}.json' for i in range(9)},'Round coverage')
    stages=[r.read(run/'rounds'/f'{i:02d}.json') for i in range(9)];completes=[r.read(run/'round_complete'/f'{i:02d}.json') for i in range(9)]
    gi,gr,ji,jr=[file_map(run,p,d,r) for p,d in [('generation','intents'),('generation','receipts'),('judge','intents'),('judge','receipts')]]
    dec,report=audit_replay(r,mods,episodes,spec,stages,completes,gi,gr,ji,jr,r.read(lock/'anchor_requests_private.json'),r.read(run/'support_observations_private.json'),r.read(run/'budget_decisions_private.json'),manifest,True)
    req(report['by_model']==s['by_model'] and len(gi)==1940 and len(ji)==1921 and len(dec)==2160 and len(report['unknown_cells'])==19,'Actual totals mismatch')
    policies=r.read(root/r.DESIGN/'protocol.json')['algorithms']['policies'];stats,plan=summarize_decisions(dec,episodes,policies)
    groups=dict(collections.Counter(x['model'] for x in plan));req(sum(len(x['decisions']) for x in plan)==2160,'Allocation group coverage')
    summary=dict(status='worldmemarena_support_decisions_reviewed_official_qa_protocol_pending',script_sha256=r.digest(__file__),support_acquisition_run_manifest_sha256=RUN_PIN,support_acquisition_lock_manifest_sha256=LOCK_PIN,budget_decisions_sha256=r.digest(run/'budget_decisions_private.json'),manifest_members_verified=len(manifest),rounds_replayed=9,decisions_reproduced=2160,support_cells_verified=1940,judge_request_hashes_reconstructed=1921,anchor_request_hashes_matched_to_lock=len(stages[0]['reservations']),adaptive_generation_request_bytes_reconstructed=False,unknown_cells=19,unknown_reason_counts=report['unknown_reason_counts'],unique_official_allocation_groups=len(plan),unique_official_allocation_groups_by_model=groups,by_model=report['by_model'],recovery=recovery,**ZERO)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'review';d.mkdir()
        for name,obj in [('summary.json',summary),('support_review.json',report),('policy_budget_summary.json',stats),('official_allocation_groups_private.json',plan)]:r.journal(d/name,obj)
        j.write_manifest(d);req(not out.exists(),'Review exists');d.rename(out)
    return dict(summary,decision_review_manifest_sha256=r.digest(out/'manifest.json'))

def self_test(r,mods):
    """Test the actual replay function using synthetic journals and pinned selectors."""
    tag=r.TAGS[0];gid=dict(tag=tag,digest='e'*64);jid=dict(tag='mistral-small3.2:24b',digest='f'*64,think_setting=None)
    episode=dict(spec=r.lattice(2,100,[dict(L_bytes=10,M_bytes=25),dict(L_bytes=12,M_bytes=30)],[111,122,138]),cross=False,rows=[dict(question='What width?',reference_answer='42',scoring_note='Accept 42 pixels.'),dict(question='What color?',reference_answer='blue',scoring_note='Accept blue.')])
    episodes={'SYN':episode};spec=dict(generator_identity=[gid],primary_judge=jid)
    # The original instances always includes both tags only for cross=True.
    inst=r.instances(episodes,mods);priors={};obs={};stages=[];completes=[];gi={};gr={};ji={};jr={};mf={};anchors=[]
    for rnd in range(9):
        rows,pending,_=r.schedule(rnd,inst,priors,mods);stage=dict(round=rnd,reservations=rows);stages.append(stage);rel=f'rounds/{rnd:02d}.json';mf[rel]=r.sha(r.canon(stage));links={}
        for row in rows:
            cell=row['cell'];a=row['request']['allocation'];task=row['request']['task']
            if cell in obs:continue
            v=int(a[task]!='D');candidate='42' if v else 'wrong';intent=dict(cell=cell,model=tag,digest=gid['digest'],request_sha256=r.sha(r.canon(row)));gi[cell]=intent
            if rnd==0:anchors.append(dict(row,request_sha256=intent['request_sha256']))
            if rnd==1 and not any(g['result']['status']=='failed' for g in gr.values()):g=dict(scoreable=False,status='failed',error='Synthetic');j=None
            else:
                g=dict(scoreable=True,status='generated',operational_compatible=True,candidate_answer=candidate,telemetry=dict(operational_compatible=True,done_reason='stop',checks={'x':True},output_sha256=r.sha(candidate.encode())))
                b=r.judge_body(episode,row['request'],candidate,jid,mods);ji[cell]=dict(cell=cell,model=jid['tag'],digest=jid['digest'],request_sha256=r.sha(r.canon(b)));j=dict(operational_compatible=True,verdict='yes' if v else 'no',interval=[v,v]);jr[cell]=dict(intent=ji[cell],result=j)
            gr[cell]=dict(intent=intent,result=g);obs[cell]=r.observation(g,j)
            for phase,sub,data in [('generation','intents',gi),('generation','receipts',gr),('judge','intents',ji),('judge','receipts',jr)]:
                if cell in data:
                    rel=f'{phase}/{sub}/{cell}.json';mf[rel]=r.sha(r.canon(data[cell]));links[rel]=mf[rel]
        r.settle_round(rnd,rows,pending,inst,priors,obs,mods);completes.append(dict(round=rnd,reservation_sha256=mf[f'rounds/{rnd:02d}.json'],journal_sha256=links,unique_observations=len(obs),logical_trace_calls=sum(a.calls_used for als in inst.values() for a in als.values()),interval_counts=dict(collections.Counter(o['status'] for o in obs.values()))))
    decisions=r.final_decisions(inst,priors,mods)
    args=(r,mods,episodes,spec,stages,completes,gi,gr,ji,jr,anchors,obs,decisions,mf)
    d,report=audit_replay(*args);req(d==decisions and len(report['unknown_cells'])==1,'Synthetic review mismatch')
    policies=['fixed_reference','max_bytes','max_coverage_quality','singleton_robust']+[m+'/'+g for m in r.METHODS for g in ('gated','ungated')];stats,plan=summarize_decisions(d,episodes,policies);req(len(stats)==len(d)==30 and sum(len(g['decisions']) for g in plan)==30,'Synthetic grouping mismatch')
    import copy
    def reject(index,transform):
        aa=list(args);aa[index]=copy.deepcopy(aa[index]);transform(aa[index])
        try:audit_replay(*aa)
        except (ValueError,KeyError):return
        raise AssertionError('Tamper not rejected')
    reject(4,lambda x:x[1]['reservations'][0].update(method='wrong'))
    reject(8,lambda x:next(iter(x.values())).update(request_sha256='0'*64))
    reject(11,lambda x:next(iter(x.values())).update(interval=[0,1]))
    reject(12,lambda x:x[0].update(memory_bytes=-1))
    return dict(status='worldmemarena_support_decision_review_self_test_passed',synthetic_rounds=9,synthetic_decisions=len(d),synthetic_support_cells=len(obs),synthetic_unknown_cells=1,selection_tamper_rejected=True,judge_request_tamper_rejected=True,observation_tamper_rejected=True,decision_tamper_rejected=True,**ZERO)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','review']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();root=a.root.resolve();r=load_runner(root);mods=r.algorithms(root)
    result=self_test(r,mods) if a.action=='self-test' else review(root,r,mods)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
