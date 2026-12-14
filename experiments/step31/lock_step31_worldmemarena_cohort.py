#!/usr/bin/env python3
"""Step31C: review pinned diagnostic receipts and deterministically lock the cohort.
Metadata only: no source QA text, source images, model API, or rewards.
"""
from __future__ import annotations
import argparse, collections, copy, hashlib, json, re, tempfile
from pathlib import Path, PurePosixPath

BASE=Path('results/step31')
DESIGN=Path('results/step30/prospective_protocol_v1')
ELIG=BASE/'worldmemarena_eligibility_lock_v1'
IDENT=BASE/'worldmemarena_model_identity_v2'
PLAN=BASE/'worldmemarena_context_plan_v1'
LOCK=BASE/'worldmemarena_context_diagnostic_lock_v1'
RUN=BASE/'worldmemarena_context_diagnostic_run_v1'
OUT=BASE/'worldmemarena_cohort_lock_v1'
AMEND=BASE/'worldmemarena_source_amendment_v1'
PINS={DESIGN:'1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445',AMEND:'3487a950c73922fa12d1d8739e1d08ad5b5d8d204a330768f80de47f3297c18c',ELIG:'2dcbcb3d7d619e1374c1f04d8adfe8af64f273e5701b549af65ce096f708c29c',IDENT:'af247c0c6c3e800fb15937e841de5b9dd1c36adc49e00697b43528439d02e5c0',PLAN:'736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd',LOCK:'0d70683f5d1b4a080c851e5c2eaa447dd0eb8190cd9709319fa1e7a58da85552',RUN:'c8cf08de8e525e97d27216205fdfca5fed627af41ac62d779e33b043fcefeb8a'}
PROTOCOL='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
DIAG_SCRIPT='b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006'
SEED='BAMO-STEP31-2026-12-09-v1'; N=164; CTX=32768; RESERVE=512
MODELS={'qwen3.5:27b':'7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e','gemma4:12b':'c7597fc90b86aff6965317f37dd5465402284e26382d9b4bf2dfe3ef1491f4b6'}
TASKS={'VFR','VS','VU','CMR'}
CHECKS={'response_model_matches','done','valid_finish','valid_prompt_count','output_reserve_ok','valid_eval_count','reported_context_matches','response_content_field','no_error'}
ZERO=dict(model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(p): return sha(p.read_bytes())
def read(p): return json.loads(p.read_bytes())
def dump(p,x): p.write_bytes(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
def hexhash(x): return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None
def integer(x): return type(x) is int
def key(r): return (r['sample_id'],r['checkpoint_id'])
def jobkey(r): return (*key(r),r['model'])
def verify(d,pin,expected=None):
    req(d.is_dir() and not d.is_symlink() and (d/'manifest.json').is_file() and not (d/'manifest.json').is_symlink(),'Missing manifest: '+str(d))
    req(digest(d/'manifest.json')==pin,'Manifest pin mismatch: '+str(d))
    m=read(d/'manifest.json');req(isinstance(m,dict) and m,'Invalid manifest')
    paths=list(d.rglob('*'));req(not any(p.is_symlink() for p in paths),'Symlink inside receipt directory')
    actual={p.relative_to(d).as_posix() for p in paths if p.is_file()}-{'manifest.json'}
    req(set(m)==actual and (expected is None or actual==expected),'Manifest coverage mismatch: '+str(d))
    for rel,h in m.items():
        p=PurePosixPath(rel);req(not p.is_absolute() and '..' not in p.parts and str(p)==rel and hexhash(h),'Unsafe manifest entry')
        req(digest(d/rel)==h,'Member hash mismatch: '+rel)
    return m

def same_fields(r,s,fields): return all(k in r and k in s and r[k]==s[k] for k in fields)
def review_receipt(job,index,intent,r):
    req(intent==dict(index=index,**job),'Intent does not match locked job')
    req(r.get('index')==index and same_fields(r,job,job),'Receipt does not match intent')
    req(r.get('error_type') is None and r.get('operational_compatible') is True,'Unresolved operational diagnostic')
    c=r['checks'];req(set(c)==CHECKS and all(v is True for v in c.values()),'Recorded operational checks failed')
    pc=r['prompt_eval_count'];cc=r['prompt_eval_cached_count'];ec=r['eval_count']
    if cc is None: cc=0
    req(integer(pc) and pc>0 and integer(cc) and cc>=0 and integer(ec) and 0<ec<=RESERVE,'Invalid token count')
    upper=pc+cc;req(r['conservative_prompt_count_upper']==upper and upper<=CTX-RESERVE,'Prompt budget exceeded or inconsistent')
    req(r['reported_model']==dict(digest=MODELS[job['model']],context_length=CTX,identity_matches=True),'Runtime model/context mismatch')
    req(r['done_reason'] in ('stop','length') and r['context_truncation_certified'] is False,'Invalid termination/scope')
    req(hexhash(r['response_sha256']) and hexhash(r['output_sha256']) and integer(r['output_bytes']) and r['output_bytes']>=0,'Missing output fingerprints')
    req(type(r['marker_exact']) is bool,'Missing diagnostic marker record')
    return upper

def review(rows,plans,jobs,intents,receipts):
    rk={key(r):r for r in rows}; pk={key(r):r for r in plans}
    req(len(rows)==len(rk)==len(plans)==len(pk) and set(rk)==set(pk),'Checkpoint coverage mismatch')
    expected={(a,b,m) for a,b in rk for m in MODELS}
    req(len(jobs)==len(intents)==len(receipts)==len(expected) and {jobkey(j) for j in jobs}==expected,'Two-model job coverage mismatch')
    req(jobs==sorted(jobs,key=lambda j:(list(MODELS).index(j['model']),*key(j))),'Job order changed')
    for r in rows:
        p=pk[key(r)];req(same_fields(r,p,('component_id','history_sha256','image_occurrences','unique_images')),'Context plan history mismatch')
        cost=p['costs'];q=r['unique_images'];payload=p['image_payloads']
        req(len(payload)==q and [x['alias'] for x in payload]==['I'+str(i+1) for i in range(q)],'Payload alias coverage')
        req(all(hexhash(x['raw_sha256']) and hexhash(x['L_sha256']) and hexhash(x['M_sha256']) and x['L_sha256']!=x['M_sha256'] and 0<x['L_bytes']<=x['M_bytes'] for x in payload),'Invalid payload metadata')
        t=cost['history_bytes'];cl=t+sum(x['L_bytes'] for x in payload);cm=t+sum(x['M_bytes'] for x in payload);caps=[t+(cl-t)//2,cl,cl+(cm-cl)//2]
        req(cost['C_D']==t and cost['C_L']==cl and cost['C_M']==cm and cost['budget_caps']==caps and caps[0]<caps[1]<caps[2] and cost['strictly_increasing_caps'] is True and cost['distinct_caps'] is True and cost['equal_L_M_payload_pairs']==cost['nonmonotone_quality_cost_pairs']==0,'Budget check failed')
    by={tag:dict(attempted=0,operational_compatible=0,marker_exact=0) for tag in MODELS}; upper={tag:[] for tag in MODELS}; raw={tag:[] for tag in MODELS};lengths=collections.Counter(); cached_missing=collections.Counter()
    for n,(j,i,r) in enumerate(zip(jobs,intents,receipts),1):
        p=pk[key(j)]; old=[x for x in p['diagnostic_requests'] if x['model']==j['model']];req(len(old)==1,'Original request missing')
        req(j['component_id']==p['component_id'] and j['image_attachments']==p['unique_images'] and j['original_request_sha256']==old[0]['request_sha256'] and hexhash(j['request_sha256']) and j['request_sha256']!=j['original_request_sha256'] and j['request_bytes']>old[0]['request_bytes'],'Guarded job linkage mismatch')
        u=review_receipt(j,n,i,r); tag=j['model']; by[tag]['attempted']+=1;by[tag]['operational_compatible']+=1;by[tag]['marker_exact']+=int(r['marker_exact']);upper[tag].append(u);raw[tag].append(r['prompt_eval_count']);lengths[tag]+=int(r['done_reason']=='length');cached_missing[tag]+=int(r['prompt_eval_cached_count'] is None)
    return dict(by_model=by,both_models_operational_checkpoints=len(rows),both_models_operational_components=len({r['component_id'] for r in rows}),token_diagnostics={tag:dict(prompt_eval_count_min=min(raw[tag]),prompt_eval_count_max=max(raw[tag]),conservative_prompt_upper_min=min(upper[tag]),conservative_prompt_upper_max=max(upper[tag]),minimum_reported_reserve_margin=CTX-RESERVE-max(upper[tag]),length_terminated=lengths[tag],cached_count_field_missing=cached_missing[tag]) for tag in MODELS},receipts_reviewed=len(receipts),context_fit_audited=True,context_truncation_certified=False,scope='Reviewed stored operational receipts, not raw server response bodies or independent runner tokenization. Missing cached count treated as zero by original diagnostic contract; not proof of no truncation. No marker-based filtering or task scoring.')

def question_id(row,q):
    # The source amendment names the stable triple but does not choose a byte encoding.
    return canon([row['sample_id'],row['checkpoint_id'],q['question_index']]).decode('utf-8')
def rank(seed,qid): return sha((seed+'|'+qid).encode('utf-8'))
def select(rows,plans,target=48,minimum=30,cross=24):
    pk={key(p):p for p in plans}; groups=collections.defaultdict(list); seen=set()
    for r in rows:
        req(r['source_path'].startswith('agent/gui/') and r['sessions']>=2 and r['turns']>=12 and 2<=r['unique_images']<=5 and r['unique_images']<=r['image_occurrences']<=8,'Locked eligibility violated')
        for q in r['visual_question_indices']:
            req(set(q)=={'question_index','task'} and integer(q['question_index']) and q['question_index']>=0 and q['task'] in TASKS,'Invalid question metadata')
            qid=question_id(r,q);req(qid not in seen,'Duplicate question ID');seen.add(qid)
            groups[r['component_id']].append(dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],component_id=r['component_id'],question_id=qid,question_index=q['question_index'],task=q['task'],selection_sha256=rank(SEED,qid),cross_model_sha256=rank(SEED+'|cross-model',qid)))
    req(len(groups)>=minimum,'Fewer than minimum compatible components; halt')
    order=lambda x:(x['selection_sha256'],x['question_id'])
    reps=sorted([min(g,key=order) for g in groups.values()],key=order)
    chosen=reps[:target];req(len(chosen)>=cross,'Cross-model subset infeasible')
    crossrows=sorted(chosen,key=lambda x:(x['cross_model_sha256'],x['question_id']))[:cross];crossids={x['question_id'] for x in crossrows}
    lookup={key(r):r for r in rows}; selected=[]
    for n,x in enumerate(chosen,1):
        row=lookup[key(x)]; plan=pk[key(x)];selected.append(dict(**x,episode_id=f'WMA{n:03d}',cross_model=x['question_id'] in crossids,source_path=row['source_path'],covered_session_count=row['covered_session_count'],sessions=row['sessions'],turns=row['turns'],unique_images=row['unique_images'],image_occurrences=row['image_occurrences'],image_paths=row['image_paths'],history_sha256=row['history_sha256'],serialized_history_sha256=plan['serialized_history_sha256'],image_payloads=plan['image_payloads'],costs=plan['costs']))
    return selected,reps,len(seen),[x['question_id'] for x in crossrows]

def inputs(root):
    runfiles={'summary.json','authorization.json'}|{f'{d}/{i:04d}.json' for i in range(1,N+1) for d in ('intents','receipts')}
    for d,pin in PINS.items():verify(root/d,pin,runfiles if d==RUN else None)
    req(digest(root/DESIGN/'protocol.json')==PROTOCOL,'Protocol changed'); protocol=read(root/DESIGN/'protocol.json');s=protocol['selection']
    req(s['seed']==SEED and (s['primary_target_components'],s['primary_min_components'],s['cross_model_target_components'])==(48,30,24),'Selection policy changed')
    req(read(root/ELIG/'amendment.json')['selection_rule']==s,'Eligibility selection rule changed')
    req(digest(root/'experiments/step31/prepare_step31_context_diagnostics.py')==DIAG_SCRIPT,'Diagnostic script changed')
    for p,h in protocol['algorithms']['implementation_pins'].items():req(digest(root/p)==h,'Algorithm pin mismatch: '+p)
    e=read(root/ELIG/'summary.json');req(e['gate_locked'] is True and e['known_scope_prior_exposure_audited'] is True and e['candidate_checkpoints']==82 and e['candidate_components']==52 and e['candidate_visual_question_indices']==320 and e['candidate_checkpoints_by_domain']=={'agent/gui':82},'Eligibility changed')
    a=read(root/RUN/'authorization.json');req(a['context_diagnostic_calls_authorized']==N and a['reward_calls_authorized']==0 and a['diagnostic_lock_manifest_sha256']==PINS[LOCK] and a['model_identity_manifest_sha256']==PINS[IDENT] and a['script_sha256']==DIAG_SCRIPT,'Authorization mismatch')
    ident=read(root/IDENT/'summary.json');old={x['tag']:{k:v for k,v in x.items() if k!='metadata_response_sha256'} for x in ident['models']};live={x['tag']:{k:v for k,v in x.items() if k!='metadata_response_sha256'} for x in a['live_model_metadata']};req(old==live and {t:x['digest'] for t,x in old.items()}==MODELS and ident['ollama_version']=='0.40.18','Authorized model metadata mismatch')
    d=read(root/LOCK/'diagnostic_protocol.json');req(d['flags']=={'truncate':False,'shift':False} and d['max_diagnostic_calls']==N and d['context_plan_manifest_sha256']==PINS[PLAN] and d['script_sha256']==DIAG_SCRIPT and d['options']==dict(num_ctx=CTX,num_predict=RESERVE,temperature=0,seed=2026),'Diagnostic protocol mismatch')
    rs=read(root/RUN/'summary.json');expected=dict(status='worldmemarena_context_diagnostics_complete_review_pending',diagnostic_lock_manifest_sha256=PINS[LOCK],script_sha256=DIAG_SCRIPT,context_diagnostic_calls_authorized=N,model_calls=N,diagnostic_attempts=N,receipts=N,unattempted=0,halt_reason=None,both_models_operational_checkpoints=82,both_models_operational_components=52,context_truncation_certified=False,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0,context_fit_audited=False)
    req(same_fields(rs,expected,expected),'Diagnostic run summary mismatch')
    rows=read(root/ELIG/'candidate_checkpoints_private.json');plans=read(root/PLAN/'requests_private.json');jobs=read(root/LOCK/'requests_private.json');intents=[read(root/RUN/f'intents/{i:04d}.json') for i in range(1,N+1)];receipts=[read(root/RUN/f'receipts/{i:04d}.json') for i in range(1,N+1)]
    report=review(rows,plans,jobs,intents,receipts);req(same_fields(rs,report,('by_model','both_models_operational_checkpoints','both_models_operational_components')),'Recomputed run totals mismatch')
    return rows,plans,report,protocol

def lock(root):
    out=root/OUT;req(not out.exists(),'Preserve existing cohort lock; no replacement')
    rows,plans,report,protocol=inputs(root); chosen,reps,n,cross=select(rows,plans)
    req(n==320 and len(reps)==52 and len(chosen)==48 and len(cross)==24,'Cohort counts mismatch')
    crossrows=[r for r in chosen if r['cross_model']]; slots=sum(r['unique_images'] for r in chosen); crossslots=sum(r['unique_images'] for r in crossrows)
    ceilings=lambda rr:dict(episodes=len(rr),support_slots=sum(r['unique_images'] for r in rr),support_calls_upper=sum(3*r['unique_images']+24 for r in rr),official_qa_triples_upper=30*len(rr),inference_calls_upper=sum(3*r['unique_images']+54 for r in rr))
    primary=ceilings(chosen);secondary=ceilings(crossrows)
    req(primary['inference_calls_upper']<=3312 and secondary['inference_calls_upper']<=1656,'Original resource ceiling exceeded')
    spec=dict(seed=SEED,question_id_encoding='UTF-8 compact JSON array [sample_id,checkpoint_id,zero_based_question_index], ensure_ascii=False; no whitespace',primary_hash='SHA256(UTF-8(seed + "|" + question_id))',cross_model_hash='SHA256(UTF-8(seed + "|cross-model|" + question_id))',tie_break='Lexicographic question_id on hash collision only',selection_rule=protocol['selection']['rule'],scope='Identifier serialization specified before selection; no task text, answer, reward, diagnostic marker, token length, or task balancing used in ranking. One question per component. No post-lock replacement.',context_truncation_certified=False,known_scope_prior_exposure_only=True,**ZERO)
    summary=dict(status='worldmemarena_prospective_cohort_locked_support_annotation_pending',script_sha256=digest(Path(__file__)),pins={str(p):h for p,h in PINS.items()},candidate_checkpoints=82,candidate_components=52,candidate_visual_question_indices=n,cohort_selected=len(chosen),primary_components=len(chosen),cross_model_components=len(cross),unselected_compatible_components=len(reps)-len(chosen),task_counts_primary=dict(collections.Counter(r['task'] for r in chosen)),task_counts_cross_model=dict(collections.Counter(r['task'] for r in crossrows)),primary_image_count_histogram=dict(collections.Counter(str(r['unique_images']) for r in chosen)),cross_model_image_count_histogram=dict(collections.Counter(str(r['unique_images']) for r in crossrows)),domain='agent/gui',primary_support_annotation_slots=slots,cross_model_shared_annotation_slots=crossslots,primary=primary,secondary=secondary,combined_inference_calls_upper=primary['inference_calls_upper']+secondary['inference_calls_upper'],original_inference_ceiling_excluding_preflight=4968,prior_nonreward_diagnostic_calls=N,context_fit_audited=True,context_truncation_certified=False,complete_prior_exposure_certified=False,annotation_gate_passed=False,support_calls_authorized=0,official_qa_calls_authorized=0,**ZERO)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp=Path(td)/'receipt';tmp.mkdir();docs={'summary.json':summary,'context_review.json':report,'selection_protocol.json':spec,'component_representatives_private.json':reps,'selected_cohort_private.json':chosen,'cross_model_question_ids_private.json':cross,'self_test.json':self_test()}
        for name,doc in docs.items():dump(tmp/name,doc)
        dump(tmp/'manifest.json',{p.name:digest(p) for p in sorted(tmp.iterdir())});req(not out.exists(),'Cohort lock exists');tmp.rename(out)
    return dict(summary,cohort_manifest_sha256=digest(out/'manifest.json'),context_review=report)

def self_test():
    rows=[];plans=[];jobs=[];intents=[];receipts=[]
    for i in range(82):
        r=dict(sample_id=f's{i}',checkpoint_id='c',component_id=f'g{i%52}',source_path='agent/gui/a.json',covered_session_count=2,sessions=2,turns=12,unique_images=2,image_occurrences=3,image_paths=['a','b'],history_sha256='a'*64,visual_question_indices=[dict(question_index=k,task='VFR') for k in range(3 if i<8 else 4)])
        rows.append(r);plans.append(dict(sample_id=r['sample_id'],checkpoint_id='c',component_id=r['component_id'],history_sha256=r['history_sha256'],serialized_history_sha256='b'*64,unique_images=2,image_occurrences=3,image_payloads=[dict(alias=f'I{k+1}',raw_sha256='c'*64,L_sha256='d'*64,M_sha256='e'*64,L_bytes=10,M_bytes=20) for k in range(2)],costs=dict(history_bytes=100,C_D=100,C_L=120,C_M=140,budget_caps=[110,120,130],distinct_caps=True,strictly_increasing_caps=True,equal_L_M_payload_pairs=0,nonmonotone_quality_cost_pairs=0),diagnostic_requests=[dict(model=m,request_sha256='f'*64,request_bytes=1000) for m in MODELS]))
    for m in MODELS:
        for r in sorted(rows,key=key):
            j=dict(sample_id=r['sample_id'],checkpoint_id='c',component_id=r['component_id'],model=m,original_request_sha256='f'*64,request_sha256='a'*64,request_bytes=1030,image_attachments=2);jobs.append(j);n=len(jobs);intents.append(dict(index=n,**j));receipts.append(dict(index=n,**j,operational_compatible=True,checks={k:True for k in CHECKS},reported_model=dict(digest=MODELS[m],context_length=CTX,identity_matches=True),prompt_eval_count=1000,prompt_eval_cached_count=20,conservative_prompt_count_upper=1020,eval_count=5,done_reason='stop',marker_exact=n%2==0,output_sha256='b'*64,output_bytes=10,response_sha256='c'*64,context_truncation_certified=False))
    report=review(rows,plans,jobs,intents,receipts);req(report['receipts_reviewed']==164 and report['both_models_operational_components']==52,'Synthetic receipt review')
    a,reps,n,cross=select(rows,plans);req(n==320 and len(a)==48 and len(reps)==52 and len(cross)==24 and len({r['component_id'] for r in a})==48,'Selection counts')
    req(select(list(reversed(rows)),list(reversed(plans)))==(a,reps,n,cross),'Order-dependent selection')
    altered=copy.deepcopy(receipts);altered[0]['marker_exact']=not altered[0]['marker_exact'];review(rows,plans,jobs,intents,altered);req(select(rows,plans)==(a,reps,n,cross),'Marker affected selection')
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected rejection')
    for field,value in [('conservative_prompt_count_upper',32257),('operational_compatible',False),('request_sha256','0'*64)]:
        bad=copy.deepcopy(receipts[0]);bad[field]=value;reject(lambda:review_receipt(jobs[0],1,intents[0],bad))
    reject(lambda:review(rows,plans,jobs,intents,receipts[:-1]));reject(lambda:select(rows[:29],plans))
    reject(lambda:select(rows+rows[:1],plans))
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);dump(p/'receipt.json',{'ok':True});dump(p/'manifest.json',{'receipt.json':digest(p/'receipt.json')});pin=digest(p/'manifest.json');verify(p,pin);dump(p/'receipt.json',{'ok':False});reject(lambda:verify(p,pin))
    return dict(status='worldmemarena_cohort_lock_self_test_passed',synthetic_receipts_reviewed=164,synthetic_questions_ranked=320,synthetic_components=52,deterministic_primary_48_cross_24=True,one_question_per_component=True,input_order_invariance=True,marker_not_selection_gate=True,missing_receipt_rejected=True,receipt_mismatch_rejected=True,token_guard=True,minimum_component_guard=True,duplicate_question_guard=True,manifest_tamper_rejected=True,**ZERO)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();t=self_test();print(json.dumps(t if a.action=='self-test' else lock(a.root.resolve()),indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
