#!/usr/bin/env python3
"""Post-result image-ID diagnostic. No inference and no changes to any locked score.
Exact identity-only sensitivity is a hypothetical endpoint, not human adjudication.
All original QA bytes are reconstructed with the pinned Step31 renderer.
"""
from __future__ import annotations
import argparse, collections as C, hashlib, importlib.util, json, os, re, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath

PACKET=Path('results/step32/worldmemarena_blind_qa_packet_v1')
REVIEW=Path('results/step32/worldmemarena_blind_qa_review_v1')
OUT=Path('results/step32/worldmemarena_image_alias_audit_v1')
PACKET_PIN='72aa95e5eaf5cb04bfdf35162b7acf847a75e6f51ed226dd8700266937482fc3'
REVIEW_PIN='d3028f5dd557254cef2526026e5bb6878248496c92c817a155081e68c66b4451'
BLIND_PIN='15c579d17b447033a656b1490e21c5b52a48b63c95ffcb17a7d4604753939466'
PLAN_PIN='00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'
ALIAS=re.compile(r'(?<![A-Za-z0-9_])I[0-9]+(?![A-Za-z0-9_])')
BARE_ALIAS=re.compile(r'I[1-9][0-9]*')
SCENARIOS=('original','exact_identity_what_if','exact_identity_plus_unresolved_alias_unknown_what_if')
JUDGES=('primary','second','deepseek')

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_bytes(canon(x)+b'\n')
def emit(x):print(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
def mod(p,pin,name):
    req(digest(p)==pin,'Source pin mismatch '+str(p));s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def clean_token(s):
    """Only trim surrounding whitespace, one paired formatting wrapper, final sentence period."""
    s=s.strip()
    if s.endswith('.'):s=s[:-1].rstrip()
    for a,b in [('**','**'),('`','`'),('"','"'),("'","'")]:
        if s.startswith(a) and s.endswith(b) and len(s)>len(a)+len(b):
            s=s[len(a):-len(b)].strip();break
    return s

def source_matches(ref,aliases):
    # Exact, case-sensitive full relative path, basename or final-extension stem.
    # Never infer the original frame from a numeric suffix or from a substring.
    ref=clean_token(ref)
    return sorted(alias for path,alias in aliases.items() if ref in {path,PurePosixPath(path).name,PurePosixPath(path).stem})

def classify(task,ref,candidate,aliases,allocation):
    req(list(aliases.values())==[f'I{i}' for i in range(1,len(aliases)+1)],'Noncanonical alias order')
    req(len(allocation)==len(aliases) and set(allocation)<=set('DLM'),'Invalid allocation')
    qmap=dict(zip(aliases.values(),allocation));matches=source_matches(ref,aliases)
    mentions=sorted(set(ALIAS.findall(candidate)),key=lambda x:(int(x[1:]),x));bare=clean_token(candidate)
    token=bare if BARE_ALIAS.fullmatch(bare) else None
    target=matches[0] if len(matches)==1 else None
    state='no_alias_mention';mapped=None
    if mentions:
        if task!='VFR':state='non_vfr_alias_mention'
        elif not token:state='nonbare_alias_answer'
        elif len(matches)!=1:state='reference_not_unique' if matches else 'reference_not_exactly_resolved'
        elif token not in qmap:state='alias_not_in_history'
        else:
            state='exact_identity_match' if token==target else 'exact_identity_mismatch'
            mapped='yes' if token==target else 'no'
    return dict(state=state,reference_matches=matches,alias_mentions=mentions,bare_candidate_alias=token,reference_alias=target,reference_quality=qmap.get(target),candidate_quality=qmap.get(token),identity_scenario_verdict=mapped)

def scenario(original,row,name):
    if name=='original':return list(original)
    req(name in SCENARIOS,'Invalid scenario')
    v=row['identity_scenario_verdict']
    if v is not None:return [1,1] if v=='yes' else [0,0]
    if name==SCENARIOS[2] and row['task']=='VFR' and row['alias_mentions']:
        return [0,1]
    return list(original)

def load_blind(root):
    b=mod(root/'experiments/step32/prepare_step32_blind_qa_review.py',BLIND_PIN,'step32a_locked_blind')
    a,q,data=b.pinned(root)
    a.verify(root/PACKET,PACKET_PIN);a.verify(root/REVIEW,REVIEW_PIN)
    s=read(root/REVIEW/'summary.json');req(s['status']=='worldmemarena_blind_qa_review_complete_transfer_analysis_pending' and s['packet_manifest_sha256']==PACKET_PIN and s['original_analysis_manifest_sha256']==b.ANALYSIS_PIN and s['primary_original_unchanged'] is True and s['review_label_counts']=={'yes':365,'no':58,'uncertain':11} and s['group_label_counts']=={'yes':389,'no':62,'uncertain':17},'Blind review identity mismatch')
    bs=read(root/PACKET/'private_batches.json');binding=read(root/PACKET/'private_binding.json');labels={};reasons={}
    for batch in bs:
        p=root/REVIEW/'submissions_private'/(batch['batch_id']+'_review.json');sub=read(p)
        req(sub['reviewer']=='DeepSeek' and sub['provenance']=='model_assisted','Unexpected reviewer')
        valid=b.validate_submission(sub,batch);req(not set(labels)&set(valid),'Duplicate label');labels.update(valid)
        reasons.update({x['review_id']:x['reason'] for x in sub['answers']})
    req(labels==read(root/REVIEW/'review_labels_private.json') and len(labels)==434,'Blind label binding mismatch')
    return b,a,q,data,bs,binding,labels,reasons

def analyze(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    out=root/OUT;archive=out.with_name(out.name+'_aggregate.zip');req(not out.exists() and not archive.exists(),'Preserve existing alias audit')
    b,a,q,data,bs,binding,labels,reasons=load_blind(root)
    ep,res,table,iv,flat,gen,jrec,audit=data
    r,mods=q.modules(root);spec,groups,cohort=q.inputs(root,r,mods);req(spec==read(root/q.LOCK/'protocol.json'),'Original protocol mismatch')
    # Use original renderer reconstruction, including original JPEG hashes and all-M diagnostics.
    episodes,acq_spec,lattices=r.prepare(root,mods)
    req(acq_spec==read(root/r.LOCK/'protocol.json') and lattices==read(root/r.LOCK/'episode_lattices_private.json'),'Support renderer/lattice differs')
    qa=q.load_qa(root,r,mods,cohort);req(len(qa)==48 and {k:dict(question_sha256=sha(x.encode()),answer_sha256=sha(y.encode())) for k,(x,y) in qa.items()}==read(root/q.RUN/'qa_binding_hashes_private.json'),'QA strings mismatch')
    groups=sorted(groups,key=lambda g:(q.TAGS.index(g['model']),g['episode'],g['allocation']))
    plan=q.generation_plan(mods['plan'],groups,episodes,qa);req(plan==read(root/q.RUN/'generation_plan_private.json') and len(plan)==468,'Original generation requests differ')
    req(all(gen[x['group_id']][0]['request_sha256']==x['request_sha256'] for x in plan),'Original generation intent mismatch')
    generated={k:v[1] for k,v in gen.items()};links=[]
    for phase,judge in zip(('primary_judge','second_judge'),spec['judges']):
        jobs,ln=q.judgment_plan(mods['judge'],judge,groups,qa,generated)
        req(ln==read(root/q.RUN/(phase+'_links_private.json')) and len(jobs)==434,'Original judge request reconstruction differs');links.append(ln)
    items,reconstructed=b.build_items(res,generated,qa,links)
    req(reconstructed==binding and b.batches(items)==bs,'Original blind triples changed')
    gm=binding['group_to_review_id'];unknown=set(binding['unscoreable_groups']);req(len(gm)==463 and len(unknown)==5 and set(gm)|unknown==set(res) and not set(gm)&unknown,'Group coverage mismatch')
    deep={k:labels[gm[k]] if k in gm else 'uncertain' for k in res}
    req(deep==read(root/REVIEW/'generation_group_labels_private.json'),'DeepSeek group labels changed')
    originals={**iv,'deepseek':{k:a.IV[v] for k,v in deep.items()}};rows={}
    for k,g in sorted(res.items()):
        e=g['episode'];alias=episodes[e]['aliases'];task=ep[e]['task'];question,ref=qa[e];rid=gm.get(k)
        if rid is None:
            c=dict(state='generation_unscoreable',reference_matches=source_matches(ref,alias),alias_mentions=[],bare_candidate_alias=None,reference_alias=None,reference_quality=None,candidate_quality=None,identity_scenario_verdict=None)
        else:c=classify(task,ref,generated[k]['candidate_answer'],alias,g['allocation'])
        rows[k]=dict(group_id=k,episode=e,model=g['model'],task=task,review_id=rid,allocation=g['allocation'],original_labels={j:(deep[k] if j=='deepseek' else g[j]['verdict']) for j in JUDGES},**c)
    # No adjudication or text exports; private mappings remain local.
    by_state=C.Counter(x['state'] for x in rows.values());by_state_model=C.Counter((x['model'],x['state']) for x in rows.values());by_task=C.Counter((x['task'],x['state']) for x in rows.values())
    strict=[x for x in rows.values() if x['identity_scenario_verdict'] is not None]
    conflicts=C.Counter((j,x['original_labels'][j],x['identity_scenario_verdict']) for x in strict for j in JUDGES)
    states_by_review=C.defaultdict(set)
    for x in rows.values():
        if x['review_id']:states_by_review[x['review_id']].add(x['state'])
    # One deduplicated answer can correspond to several episodes; classify per generation group, not per triple.
    mixed=sum(len(v)>1 for v in states_by_review.values())
    map_conflicts=C.Counter((x['review_id'],x['identity_scenario_verdict']) for x in strict)
    strict_review_ids={x['review_id'] for x in strict}
    deep_uncertain_ids={i for i,v in labels.items() if v=='uncertain'}
    numeric_reason_ids={i for i,v in reasons.items() if re.search(r'matching the numeric (?:frame )?identifier',v,re.I)}
    reviews_numeric_groups=[x for x in rows.values() if x['review_id'] in numeric_reason_ids]
    full={t:sorted(e for e in ep if t==a.TAGS[0] or ep[e]['cross_model']) for t in a.TAGS};scopes=[(t,'all_locked',full[t]) for t in a.TAGS]+[(a.TAGS[0],'matched24',full[a.TAGS[1]])]
    effects=[];cert=[];changes=[];accuracy=[]
    for sn in SCENARIOS:
        for j in JUDGES:
            vals={k:scenario(originals[j][k],rows[k],sn) for k in res}
            changes.append(dict(scenario=sn,judge=j,changed_groups=sum(vals[k]!=originals[j][k] for k in res),unknown_groups=sum(v==[0,1] for v in vals.values())))
            for t,scope,es in scopes:
                for budgets in (a.BUDGETS,(1,),(2,),(3,)):
                    bn='all' if len(budgets)==3 else budgets[0]
                    common=dict(scenario=sn,judge=j,model=t,scope=scope,budget=bn)
                    for p in a.POLICIES:accuracy.append(dict(**common,policy=p,**a.measure(table,vals,t,es,budgets,p)))
                    for base in a.POLICIES:
                        if base==a.BAMO:continue
                        boot=t==a.TAGS[0] and scope=='all_locked' and budgets==a.BUDGETS and base==a.SINGLE
                        effects.append(dict(**common,policy=a.BAMO,baseline=base,**a.measure(table,vals,t,es,budgets,a.BAMO,base,bootstrap=boot)))
                    ds=[z for z in flat if z['model']==t and z['episode'] in es and z['budget_index'] in budgets and z['policy']==a.BAMO]
                    for state,subset in [('certified_nonreference',[z for z in ds if z['certified'] is True and z['allocation']!=z['reference']]),('reference_fallback',[z for z in ds if z['allocation']==z['reference']])]:
                        co=C.Counter()
                        for z in subset:co[z['group_id']]+=1;co[table[t,z['episode'],z['budget_index'],'fixed_reference']]-=1
                        lo,hi=a.bounds(co,vals);n=len(subset);cert.append(dict(**common,state=state,n=n,lower=lo/n if n else None,upper=hi/n if n else None))
    # Cross-check original endpoints against the sealed, previously reported values.
    baseline_rows=[x for x in effects if x['scenario']=='original' and x['model']==a.TAGS[0] and x['scope']=='all_locked' and x['budget']=='all' and x['baseline']==a.SINGLE]
    expect={'primary':(5/144,6/144),'second':(0,2/144),'deepseek':(0,1/144)}
    req(len(baseline_rows)==3 and all((x['lower'],x['upper'])==expect[x['judge']] for x in baseline_rows),'Original primary effects changed')
    summary=dict(status='worldmemarena_image_alias_audit_complete_transfer_analysis_pending',post_result_sensitivity=True,script_sha256=digest(__file__),packet_manifest_sha256=PACKET_PIN,blind_review_manifest_sha256=REVIEW_PIN,official_qa_run_manifest_sha256=a.PINS[a.RUN],original_analysis_manifest_sha256=b.ANALYSIS_PIN,episode_alias_maps_reconstructed=len(episodes),generation_request_hashes_reconstructed=len(plan),judge_request_hashes_reconstructed=868,generation_groups=len(rows),review_items=len(labels),logical_decisions=2160,group_state_counts=dict(by_state),group_state_by_model=[dict(model=k[0],state=k[1],n=v) for k,v in sorted(by_state_model.items())],group_state_by_task=[dict(task=k[0],state=k[1],n=v) for k,v in sorted(by_task.items())],exact_identity_groups=len(strict),exact_identity_review_ids=len(strict_review_ids),review_ids_with_mixed_mapping_states=mixed,review_ids_with_both_exact_match_and_mismatch=sum((x,'yes') in map_conflicts and (x,'no') in map_conflicts for x in strict_review_ids),deepseek_uncertain_review_items=len(deep_uncertain_ids),deepseek_uncertain_items_with_exact_identity=len(deep_uncertain_ids&strict_review_ids),deepseek_numeric_identifier_reason_items=len(numeric_reason_ids),numeric_identifier_reason_group_states=dict(C.Counter(x['state'] for x in reviews_numeric_groups)),strict_original_verdict_vs_identity=[dict(judge=k[0],original=k[1],identity_scenario=k[2],n=v) for k,v in sorted(conflicts.items())],scenario_changes=changes,primary_contrasts=[x for x in effects if x['model']==a.TAGS[0] and x['scope']=='all_locked' and x['budget']=='all' and x['baseline'] in (a.SINGLE,'fixed_reference')],certified_nonreference_all_budgets=[x for x in cert if x['scope']=='all_locked' and x['budget']=='all' and x['state']=='certified_nonreference'],original_primary_unchanged=True,original_labels_overwritten=False,model_calls=0,network_downloads=0,context_truncation_certified=False,limitations=['Exact identity-only scenario assumes a VFR question with a unique bare reference asks for one frame identity. It is not a new correctness verdict; no image-grounded semantics reviewed.','Exact full source path, basename or filename stem only; no numeric-suffix inference, no guess about attachment ordinal, no matching references embedded in longer text.','A dropped image retains its historical alias and can still be identified from history; D is not automatically wrong.','Nonbare, invalid, ambiguous or nonexact references require separate review. Broad unknown scenario is conservative sensitivity, not adjudication.','All changes are hypothetical post-result sensitivities. Original labels and protocol remain intact. Distinct generation-group unknowns remain distinct.','No raw questions, candidate answers, source paths or private mappings exported in aggregate archive.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'audit';d.mkdir(mode=0o700)
        ag={'summary.json':summary,'paired_contrasts.json':effects,'accuracy.json':accuracy,'certificate_transfer.json':cert}
        for f,v in ag.items():write(d/f,v)
        write(d/'group_alias_diagnostics_private.json',rows)
        write(d/'episode_alias_maps_private.json',{k:v['aliases'] for k,v in episodes.items()})
        b.manifest(d)
        z=Path(tmp)/'aggregate.zip'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
            for name in sorted(ag):f.write(d/name,name)
            f.writestr('aggregate_manifest.json',canon({name:digest(d/name) for name in sorted(ag)})+b'\n')
        req(not out.exists() and not archive.exists(),'Audit output already exists');d.rename(out);z.rename(archive)
    # Keep terminal output concise; full results in aggregate archive.
    return dict(summary,alias_audit_manifest_sha256=digest(out/'manifest.json'),aggregate_archive=str(archive),aggregate_archive_sha256=digest(archive))

def self_test(root):
    p=mod(root/'experiments/step31/prepare_step31_context_plan_v3.py',PLAN_PIN,'step32_alias_test_plan')
    paths=['agent/gui/demo/frame_004.png','agent/gui/demo/frame_003.png','agent/gui/demo/step_30.png']
    refs=[[paths[0],paths[1]],[paths[2]]];sessions=[];rawhist=[]
    for i,rs in enumerate(refs):
        ts=[];raw=[]
        for j in range(6):
            role='user' if j%2==0 else 'assistant';content=f'synthetic {i} {j}';im=rs if j==0 else []
            ts.append(dict(role=role,timestamp=None,content=content,attachments=[dict(file_path=PurePosixPath(x).name) for x in im]));raw.append([role,None,content,im])
        sessions.append(dict(_v2_session_id=f's{i}',dialogue=ts));rawhist.append(raw)
    doc=dict(sample_id='sample',sessions=sessions,qa_checkpoints=[dict(checkpoint_id='cp',covered_sessions=['s0','s1'])]);row=dict(sample_id='sample',checkpoint_id='cp',covered_session_count=2,source_path='agent/gui/demo/source.json',history_sha256=sha(canon(rawhist)),sessions=2,turns=12,image_occurrences=3,unique_images=3,image_paths=sorted(paths))
    hist,aliases=p.materialize_history(doc,row);req(aliases==dict(zip(paths,('I1','I2','I3'))),'Alias order')
    prompt,imgs=p.render(hist,aliases,{x:{'L':b'l','M':b'm'} for x in paths},'DLM','Which frame?')
    req('attachment 1 = I2; attachment 2 = I3' in prompt and imgs==[b'l',b'm'],'Attachment ordinal distinction')
    cases=[('VFR','frame_003','I2','exact_identity_match','yes'),('VFR','frame_003','I3','exact_identity_mismatch','no'),('VFR','frame_004.png','I1','exact_identity_match','yes'),('VFR','step_30.png','I11','alias_not_in_history',None),('VFR','step_30.png','I3, because ...','nonbare_alias_answer',None),('VFR','step_30.png and other','I3','reference_not_exactly_resolved',None),('VS','frame_003','I2','non_vfr_alias_mention',None),('VFR','step_30.png','I30','alias_not_in_history',None),('VFR','frame_003','`I2`.','exact_identity_match','yes'),('VFR','frame_003','the third screenshot','no_alias_mention',None)]
    for task,ref,answer,st,v in cases:
        x=classify(task,ref,answer,aliases,'DLM');req(x['state']==st and x['identity_scenario_verdict']==v,'Case failed '+str((ref,answer,x)))
        x['task']=task;old=[0,1];req(scenario(old,x,'original')==old and old==[0,1],'Original altered')
    am={'agent/gui/a/frame.png':'I1','agent/gui/b/frame.png':'I2'};req(classify('VFR','frame','I1',am,'MM')['state']=='reference_not_unique','Duplicate basename not rejected');req(classify('VFR','agent/gui/b/frame.png','I2',am,'MM')['identity_scenario_verdict']=='yes','Full path not resolved')
    x=classify('VFR','frame_004','I1',aliases,'DLM');req(x['reference_quality']=='D' and x['identity_scenario_verdict']=='yes','Dropped alias falsely rejected')
    x=classify('VFR','step_30.png','I11',aliases,'DLM');x['task']='VFR';req(scenario([1,1],x,SCENARIOS[1])==[1,1] and scenario([1,1],x,SCENARIOS[2])==[0,1],'Unresolved scenario differs')
    return dict(status='worldmemarena_image_alias_audit_self_test_passed',synthetic_alias_cases=len(cases)+4,pinned_history_renderer=True,first_occurrence_order=True,numeric_suffix_not_used=True,attachment_ordinal_distinct=True,duplicate_basename_rejected=True,dropped_alias_preserved=True,nonbare_not_adjudicated=True,original_intervals_preserved=True,model_calls=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['self-test','audit']);ap.add_argument('--root',type=Path,default=Path.cwd());args=ap.parse_args();root=args.root.resolve()
    emit(self_test(root) if args.action=='self-test' else analyze(root))
if __name__=='__main__':main()
