#!/usr/bin/env python3
"""Evaluate the sealed Step36 representation family once on the original test.
No tuning, replacement, support acquisition, or risk calibration. Explicit
call authorization precedes dereferencing the test QA fields. Resume only.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, json, os, tempfile
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
LOCK=BASE/'yanami_prospective_representation_qa_lock_v1'; RUN=BASE/'yanami_prospective_representation_qa_run_v1'
PREP_SHA='e66ce15a47d6901846f6c04319584f6ad651aef679c237338c60f1325fd94bea'
STATIC_SHA='31b8944a7331c2139ce1b447c3f7b46deb84e069a03bfbbb8216e47b197d0566'
LP='6d0f42c2d3a339f811ec616ec5eff18cfd40e2358f0483775b8e701c82eada77'; WP='ae49c4ef738a793ad279042da7ccb671a29286a2b3f0a3b787b9f14105213d8d'; AP='e7e10add6844b2e2a31697d97388c9c433a1c7a5961e7867a324da82d9835a85'
POLICIES=('reference','all_D','all_S','hybrid','same_pixels','matched_bytes_pixels')
SEED=20261215; DRAWS=20000
FLAGS=dict(network_downloads=0,adaptive_support_calls=0,new_sketch_write_calls=0,method_frozen_for_test=True,calibration_authorized=False,risk_guarantee_claimed=False,independent_human_gold=False,official_evaluator_reproduced=False,context_truncation_certified=False)
def req(c,m):
 if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(x,y,m):req(canon(x)==canon(y),m)
def module(root,name,pin,fixture):
 path=root/SRC/name
 if fixture and not path.is_file():path=Path(__file__).parent/name
 req(path.is_file() and digest(path)==pin,'code pin mismatch: '+name);sp=importlib.util.spec_from_file_location('bamo36_'+name[:-3],path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def load(root,fixture=False):
 t=module(root,'prepare_step36_prospective_representation.py',PREP_SHA,fixture);h,p,s,q,a,ms=t.load(root,fixture);v=module(root,'run_step34_static_calibration.py',STATIC_SHA,fixture);return t,h,p,s,q,a,ms,v

def key(e,arm,i):return sha(canon(['step36_prospective_representation_QA_v1',e,arm,i]))
def skeleton(rows):
 return [dict(group=key(e,arm,i),episode=e,allocation=arm,qa_index=i) for e,arm,i in sorted({(r['episode'],arm,i) for r in rows for arm in r['allocations'].values() for i in range(4)})]

def inputs(root,t,h,p,s,q,a,ms):
 eps,ids,spec,jobs=t.locked(root,h,p,s,q,a,ms,LP);ms['history'].verify(root/t.RUN,WP);ms['history'].verify(root/t.ALLOC,AP)
 w=read(root/t.RUN/'summary.json');req(w['prospective_lock_manifest_sha256']==LP and w['write_attempts']==w['stored_sketches']==len(jobs)==187,'write scope');records=read(root/t.RUN/'write_results_private.json');sk=read(root/t.RUN/'sketches_private.json');req(set(records)=={j['group'] for j in jobs},'write group coverage');reb={e:{} for e in eps}
 for j in jobs:
  v=records[j['group']];req(v['status']=='stored' and isinstance(v['text'],str),'stored write missing');reb[j['episode']][j['alias']]=v['text']
 eq(sk,reb,'sketch binding');rows=t.alloc_rows(h,p,s,eps,sk);eq(rows,read(root/t.ALLOC/'decisions_private.json'),'sealed allocations changed');ap=read(root/t.ALLOC/'protocol.json');req(ap['prospective_lock_manifest_sha256']==LP and ap['write_run_manifest_sha256']==WP and ap['script_sha256']==PREP_SHA and ap['allocation_sha256']==sha(canon(rows)),'allocation protocol binding');req(len(rows)==120 and len(ids)==40 and all(set(r['allocations'])==set(POLICIES) for r in rows),'scope');skel=skeleton(rows);req(len(skel)==932 and len(rows)*6*4==2880,'call plan mismatch');return eps,ids,spec,rows,skel

def protocol(root,t,spec,rows,skel):
 frozen=read(root/t.LOCK/'protocol.json');return dict(version='step36_prospective_representation_QA_v1',script_sha256=digest(__file__),prospective_lock=LP,write_run=WP,allocation=AP,preparation_script_sha256=PREP_SHA,qa_binding_script_sha256=STATIC_SHA,frozen_protocol_sha256=sha(canon(frozen)),identity=spec['identity'],official_protocol=spec['official_protocol'],primary_contrast=frozen['primary_contrast'],secondary_contrasts=frozen['secondary_contrasts'],inference=frozen['inference'],risk=frozen['risk'],unknown=frozen['unknown'],rows_sha256=sha(canon(rows)),groups_sha256=sha(canon(skel)),generation_cap=len(skel),judge_cap=len(skel)+4,bootstrap_draws=DRAWS,bootstrap_seed=SEED,**FLAGS)

def lock(root,t,h,p,s,q,a,ms):
 eps,ids,spec,rows,skel=inputs(root,t,h,p,s,q,a,ms);summary=dict(status='step36_prospective_QA_locked_authorization_pending',components=40,logical_QA_requests=2880,unique_generation_groups=len(skel),generation_authorization_required=len(skel),judge_authorization_required=len(skel)+4,maximum_model_calls=2*len(skel)+4,test_qa_values_read=0,test_evaluation_authorized=False,model_calls=0,**FLAGS);pin=p.seal_lock(a,root/LOCK,{'protocol.json':protocol(root,t,spec,rows,skel),'allocation_groups_private.json':skel,'summary.json':summary});a.emit(summary|{'qa_lock_manifest_sha256':pin})

def bind(root,t,a,ms,v,eps,ids):
 from huggingface_hub import hf_hub_download
 d=ms['dev'];expected={(x['scenario'],x['sample_id']):e for e,x in ids.items()};req(len(expected)==40,'test binding');meta=read(root/d.INTAKE/'yanami_source_metadata_private.json');receipts={r['path']:r for r in meta['metadata_receipts']};seen=set();qa={};invalid={}
 for sc in sorted({x[0] for x in expected}):
  rel=f'{sc}/dialogue/data.jsonl';raw=Path(hf_hub_download(d.REPO,rel,repo_type='dataset',revision=d.REV,local_files_only=True)).read_bytes();r=receipts[rel];req(len(raw)==r['bytes'] and sha(raw)==r['sha256'],'metadata receipt mismatch')
  for line in raw.splitlines():
   if not line.strip():continue
   row=json.loads(line);k=sc,row['sample_id']
   if k not in expected:continue
   e=expected[k];req(e not in seen,'duplicate test source');seen.add(e);z=v.valid_questions(row.get('capability_vq'),eps[e]['history'],eps[e]['aliases'],a)
   if z is None:invalid[e]='schema_or_reference_semantics_not_bound'
   else:qa[e]=z
 for e in set(ids)-seen:invalid[e]='missing_source_record'
 req(set(qa)|set(invalid)==set(ids) and not set(qa)&set(invalid),'test binding coverage');return qa,invalid

def make_plan(h,p,q,a,ms,eps,qa,skel):
 groups=[]
 for g in skel:
  e=g['episode'];i=g['qa_index']
  if e not in qa:continue
  z=qa[e][i];b=h.body(p,q,a,ms,eps[e],g['allocation'],z);groups.append(g|dict(capability=z['capability'],request_sha256=sha(canon(b))))
 return groups

def report(q,a,rows,skel,results,qa,invalid,draws=DRAWS):
 import numpy as np
 req(set(results)=={g['group'] for g in skel},'group coverage');eps=sorted({r['episode'] for r in rows});req(len(eps)==40 and len(rows)==120,'denominator');caps=sorted(a.CAPABILITIES);capidx={e:{z['capability']:z['qa_index'] for z in qa[e]} if e in qa else {c:i for i,c in enumerate(caps)} for e in eps};by={(r['episode'],r['budget_index']):r for r in rows};req(len(by)==120,'duplicate rows');rng=np.random.Generator(np.random.PCG64(SEED));idx=rng.integers(0,len(eps),size=(draws,len(eps)))
 def terms(policy,es=eps,bs=(1,2,3),cs=caps,sign=1):return [(key(e,by[e,b]['allocations'][policy],capidx[e][c]),sign) for e in es for b in bs for c in cs]
 def gap(p,r,es=eps,bs=(1,2,3),cs=caps):return q.bounds(terms(p,es,bs,cs)+terms(r,es,bs,cs,-1),results,len(es)*len(bs)*len(cs))
 def acc(p,bs=(1,2,3),cs=caps):return q.bounds(terms(p,eps,bs,cs),results,len(eps)*len(bs)*len(cs))
 detail=[];pol={}
 for p in POLICIES:
  d=[]
  for e in eps:
   v=[gap('reference',p,[e],[b]) for b in (1,2,3)];d.append(dict(episode=e,policy=p,loss_by_budget=v,failure_bounds=[int(any(x['lower']>0 for x in v)),int(any(x['upper']>0 for x in v))]))
  detail+=d;cost=sum(r['memory_bytes'][p] for r in rows);pol[p]=dict(accuracy=acc(p),gap_vs_reference=gap(p,'reference'),mean_memory_bytes=cost/120,relative_memory_saving=1-cost/sum(r['memory_bytes']['reference'] for r in rows),component_failure_count_bounds=[sum(x['failure_bounds'][i] for x in d) for i in (0,1)],over_budget_decisions=sum(r['memory_bytes'][p]>r['budget'] for r in rows),by_budget={str(b):dict(accuracy=acc(p,[b]),gap_vs_reference=gap(p,'reference',eps,[b]),mean_memory_bytes=sum(r['memory_bytes'][p] for r in rows if r['budget_index']==b)/40) for b in (1,2,3)},by_capability={c:dict(accuracy=acc(p,cs=[c]),gap_vs_reference=gap(p,'reference',cs=[c])) for c in caps})
 contrasts={};comp=[]
 for r in ('matched_bytes_pixels','reference','same_pixels','all_S','all_D'):
  v=[gap('hybrid',r,[e]) for e in eps];lo=np.array([x['lower'] for x in v]);hi=np.array([x['upper'] for x in v]);outer=[float(np.quantile(lo[idx].mean(axis=1),.025)),float(np.quantile(hi[idx].mean(axis=1),.975))];obs=gap('hybrid',r);req(abs(obs['lower']-lo.mean())<1e-12 and abs(obs['upper']-hi.mean())<1e-12,'component weighting');contrasts[r]=dict(hybrid_minus_control=obs,bootstrap_outer_95=outer,definite_component_wins=int((lo>0).sum()),definite_component_losses=int((hi<0).sum()),exact_component_ties=int(((lo==0)&(hi==0)).sum()),by_budget={str(b):gap('hybrid',r,eps,[b]) for b in (1,2,3)},by_capability={c:gap('hybrid',r,cs=[c]) for c in caps});comp.extend(dict(episode=e,baseline=r,**x) for e,x in zip(eps,v))
 primary=contrasts['matched_bytes_pixels'];summary=dict(components=40,policy_rows=120,logical_QA_requests=2880,policies=pol,paired_hybrid_contrasts=contrasts,primary_positive_evidence=primary['bootstrap_outer_95'][0]>0,bootstrap_draws=draws,bootstrap_seed=SEED,bootstrap_method='PCG64 component resampling; percentile outer envelope of lower/upper paired gaps; approximate, not exact finite-sample confidence guarantee',invalid_QA_handling='Retained as unknown; capability positions arbitrary for invalid components only (all scores unknown); identical group cancellation preserved.',scoring='Adapted context-aware Mistral protocol; not human gold; unknown identification bounds are not confidence intervals.',risk='Descriptive any strict mean four-question loss versus reference across three budgets; no calibration or risk guarantee.')
 return summary,detail,comp

def run(root,t,h,p,s,q,a,ms,v,pin,ga,ja,resume):
 ms['history'].verify(root/LOCK,pin);eps,ids,spec,rows,skel=inputs(root,t,h,p,s,q,a,ms);req(ga==len(skel) and ja==ga+4,'exact explicit authorization required');eq(protocol(root,t,spec,rows,skel),read(root/LOCK/'protocol.json'),'evaluation protocol changed');eq(skel,read(root/LOCK/'allocation_groups_private.json'),'group skeleton changed');out=root/RUN;auth=dict(qa_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,test_evaluation_authorized=True,**FLAGS)
 with (out.parent/'.step36_QA_guard').open('a+b') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);p.start_run(a,out,auth,resume,('generation','judge','smoke'));qa,invalid=bind(root,t,a,ms,v,eps,ids);groups=make_plan(h,p,q,a,ms,eps,qa,skel)
  for k,x in [('qa_private.json',qa),('invalid_components_private.json',invalid),('bound_generation_plan_private.json',groups)]:a.save_equal(out/k,x)
  try:res,gs,js,_=h.execute(p,q,a,ms,out,eps,qa,spec,groups,p.api_factory(a,ms,spec['identity']),resume)
  except a.Paused as exc:a.emit(dict(status='step36_prospective_QA_paused_resume_pending',reason=str(exc),test_evaluation_authorized=True,**FLAGS));return
  eq(a.live(root,ms),spec['identity'],'identity changed');req(len(gs)==len(groups)<=ga and len(js)+4<=ja and set(res)=={g['group'] for g in groups},'execution coverage')
  for g in skel:
   if g['episode'] in invalid:res[g['group']]=dict(status='invalid_qa_binding',interval=[0,1])
  summary,detail,comp=report(q,a,rows,skel,res,qa,invalid);summary.update(status='step36_prospective_representation_evaluation_complete',qa_lock_manifest_sha256=pin,allocation_manifest_sha256=AP,valid_qa_components=len(qa),invalid_qa_components=len(invalid),test_question_values_bound=4*len(qa),test_answer_values_bound=4*len(qa),test_source_records_inspected=40-sum(x=='missing_source_record' for x in invalid.values()),generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=4,model_calls=len(gs)+len(js)+4,interval_counts=dict(collections.Counter(x['status'] for x in res.values())),test_evaluation_authorized=True,test_evaluation_executed=True,**FLAGS)
  for k,x in [('group_results_private.json',res),('component_risk_private.json',detail),('component_contrasts_private.json',comp),('summary.json',summary)]:a.save_equal(out/k,x)
  final=a.seal(out);a.emit(summary|{'qa_run_manifest_sha256':final})

def self_test(t,h,p,s,q,a,ms,v):
 t.self_test(h,p,s,q,a,ms);rows=[];qa={};caps=sorted(a.CAPABILITIES)
 for i in range(1,41):
  e=f'T{i:03d}';qa[e]=[dict(qa_index=j,capability=c) for j,c in enumerate(caps)]
  for b in (1,2,3):rows.append(dict(episode=e,budget_index=b,budget=100,allocations=dict(reference='LL',all_D='DD',all_S='SS',hybrid='SL',same_pixels='DL',matched_bytes_pixels='DL'),memory_bytes=dict(reference=90,all_D=10,all_S=20,hybrid=50,same_pixels=40,matched_bytes_pixels=40)))
 sk=skeleton(rows);res={g['group']:dict(interval=[1,1] if g['allocation'] in ('SL','LL') else [0,0]) for g in sk};summary,_,_=report(q,a,rows,sk,res,qa,{},draws=DRAWS);req(summary['primary_positive_evidence'] and summary['paired_hybrid_contrasts']['matched_bytes_pixels']['bootstrap_outer_95']==[1.,1.],'bootstrap positive fixture');e='T001';res[key(e,'SL',0)]={'interval':[0,1]};summary,_,_=report(q,a,rows,sk,res,qa,{},draws=DRAWS);req(summary['policies']['hybrid']['component_failure_count_bounds']==[0,1],'unknown risk fixture');req(summary['paired_hybrid_contrasts']['matched_bytes_pixels']['hybrid_minus_control']['lower']==477/480,'unknown repeated weight');req(summary['policies']['reference']['gap_vs_reference']['lower']==0,'reference cancellation');invalid={'T001':'fixture'};qa.pop('T001');
 for g in sk:
  if g['episode']=='T001':res[g['group']]={'interval':[0,1]}
 summary,_,_=report(q,a,rows,sk,res,qa,invalid,draws=DRAWS);req(summary['components']==40 and summary['policies']['reference']['component_failure_count_bounds']==[0,0],'invalid retention');a.emit(dict(status='step36_prospective_QA_self_test_passed',original_mixed_mock_resume=True,component_bootstrap_draws=DRAWS,paired_unknown_cancellation=True,repeated_budget_weight=True,invalid_component_retained=True,model_calls=0,test_qa_values_read=0,test_evaluation_authorized=False,**(FLAGS|{'method_frozen_for_test':False})))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock','run','resume']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--qa-lock-manifest');ap.add_argument('--authorize-generation-calls',type=int);ap.add_argument('--authorize-judge-calls',type=int);x=ap.parse_args();root=x.root.resolve();t,h,p,s,q,a,ms,v=load(root,x.action=='self-test')
 if x.action=='self-test':self_test(t,h,p,s,q,a,ms,v)
 elif x.action=='lock':lock(root,t,h,p,s,q,a,ms)
 else:req(x.qa_lock_manifest and x.authorize_generation_calls is not None and x.authorize_judge_calls is not None,'explicit authorization required');run(root,t,h,p,s,q,a,ms,v,x.qa_lock_manifest,x.authorize_generation_calls,x.authorize_judge_calls,x.action=='resume')
if __name__=='__main__':main()
