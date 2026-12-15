#!/usr/bin/env python3
"""Freeze the Step35 hybrid and controls on the original untouched Test cohort.
Only historical images are read in this stage. No test QA values or evaluation.
The frozen comparison is descriptive held-out efficacy, not risk calibration.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, itertools, json, os
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
LOCK=BASE/'yanami_prospective_representation_lock_v1'; RUN=BASE/'yanami_prospective_representation_write_v1'; ALLOC=BASE/'yanami_prospective_representation_allocation_v1'
HYBRID_SHA='2a8b701f6cb91c9c277c534dd93df83d3a0795bdb76b02474c7f5c9a86e8a153'
CONTROL_SHA='c45ef9d0281d2093eb47bc5f447f038b5f321ccd9947801cee416c619ead81af'
PINS={'yanami_representation_controls_lock_v1':'2202a4f3ef528e6c7c307128253fde63c45d48d61ab656c5c3baf1c796f92f58','yanami_representation_controls_run_v1':'8cd0dfe5745506aee1f68e97fbb41a332d10193ce66bfddca2a6b03e4eb85453','yanami_hybrid_representation_lock_v1':'c8ded9071b883d35cad552352adfde11c3e2db708db1e3306c03a24cf33830cb','yanami_hybrid_representation_run_v1':'79d8db86fd258bd195711660825305461990e0571ac0e752d37650c008314046','yanami_semantic_sketch_eval_run_v1':'e12d29cc177e4ed5ceb77313770e3cda3b4da0bd66a8a7f526f5140ff8e287b6','yanami_cohort_lock_v1':'6a8b3e90eab0d0fb506cc8d18088ebe1f88daaab0c7dd12b31644b8b627a2c7a'}
FLAGS=dict(test_qa_values_read=0,source_qa_values_read=0,network_downloads=0,adaptive_support_calls=0,calibration_authorized=False,risk_guarantee_claimed=False,method_frozen_for_test=True,test_evaluation_authorized=False,independent_human_gold=False,official_evaluator_reproduced=False,context_truncation_certified=False)
POLICIES=('reference','all_D','all_S','hybrid','same_pixels','matched_bytes_pixels')
def req(c,m):
 if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(x,y,m):req(canon(x)==canon(y),m)
def load(root,fixture=False):
 path=root/SRC/'run_step35_hybrid_representation.py'
 if fixture and not path.is_file():path=Path(__file__).parent/path.name
 req(path.is_file() and digest(path)==HYBRID_SHA,'hybrid code pin mismatch');spec=importlib.util.spec_from_file_location('bamo36_hybrid',path);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);p,s,q,a,ms=h.load(root,fixture);return h,p,s,q,a,ms

def inputs(root,h,p,s,q,a,ms):
 req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
 for folder,pin in PINS.items():ms['history'].verify(root/BASE/folder,pin)
 req(digest(root/SRC/'run_step35_representation_controls.py')==CONTROL_SHA,'control script pin mismatch')
 # Existing inputs reads histories and original Development reference decisions only.
 _,_,_,fps,spec=s.inputs(root,q,a,ms)
 d=ms['dev'];sp=read(root/d.COHORT/'splits_private.json');req({k:len(v) for k,v in sp.items()}=={'development':20,'calibration':40,'test':40},'split counts');req(len({x['component_id'] for v in sp.values() for x in v})==100,'component overlap')
 ps={(x['scenario'],x['sample_id']):x for x in read(root/d.PLAN/'context_plans_private.json')};hs={(x['scenario'],x['sample_id']):x for x in read(root/d.INV/'histories_private.json')}
 from huggingface_hub import hf_hub_download
 import PIL
 req(PIL.__version__=='13.0.0','Pillow version changed');eps={};ids={}
 for i,x in enumerate(sp['test'],1):
  e=f'T{i:03d}';k=x['scenario'],x['sample_id'];plan=ps[k];hist=hs[k];req(plan['offline_cost_eligible'] and plan['component_id']==x['component_id'] and plan['q']==x['q'] and sha(canon(hist['turns']))==hist['history_sha256']==plan['source_history_sha256'],'test historical binding')
  history,aliases=ms['context'].materialize(hist);levels={}
  for path in aliases:
   raw=Path(hf_hub_download(d.REPO,path,repo_type='dataset',revision=d.REV,local_files_only=True)).read_bytes();levels[path]=ms['renderer'].encode(raw,fps[path])
  eq(ms['context'].plan_row(hist|{'component_id':x['component_id']},levels,ms['renderer']),plan,'historical context changed');eps[e]=dict(history=history,aliases=aliases,levels=levels,plan=plan);ids[e]=dict(episode=e,scenario=k[0],sample_id=k[1],component_id=x['component_id'])
 req(len(eps)==40,'test coverage');return eps,ids,spec

def protocol(h,p,spec,jobs,ids):
 return dict(version='step36_prospective_representation_v1',script_sha256=digest(__file__),hybrid_script_sha256=HYBRID_SHA,controls_script_sha256=CONTROL_SHA,source_pins=PINS,identity=spec['identity'],official_protocol=spec['official_protocol'],split='original test, all 40 components, no replacements',writer_prompt=p.PROMPT,writer_cap=p.LIMIT,writer_rule='one M image only, no alias/history/QA; one attempt; failed sketch omitted',hybrid_rule=h.RULE,exception_rule='If any sketch missing or all-S exceeds budget, hybrid=reference. All-S policy uses available sketches only, else reference if over budget. No component excluded.',pixel_control_rule='Same-pixel replaces S with D; matched-byte maximizes pixel count then M count then minimizes exact bytes then lexical arm under hybrid actual bytes.',policies=POLICIES,primary_contrast='hybrid minus matched_bytes_pixels, equal weight per component/budget/capability',secondary_contrasts=['hybrid minus reference','hybrid minus same_pixels','hybrid minus all_S','hybrid minus all_D'],risk='any strict mean four-question loss versus reference across three budgets; report observed failure count bounds; no calibration or conditional guarantee',unknown='preserve unknown group interval [0,1], exact cancellation only for identical physical generation groups; invalid QA components retained as unknown',inference='report paired interval bounds and component-resampled 95% percentile bootstrap outer envelope, 20000 draws PCG64 seed 20261215; primary positive evidence requires outer bootstrap lower endpoint >0; report observed identification interval separately; exploratory secondary contrasts no multiplicity-adjusted inference',decision='No tuning, no family selection after test QA. Report all outcomes. No risk calibration claim.',write_cap=len(jobs),jobs_sha256=sha(canon(jobs)),binding_sha256=sha(canon(ids)),**FLAGS)

def lock(root,h,p,s,q,a,ms):
 eps,ids,spec=inputs(root,h,p,s,q,a,ms);jobs=p.write_plan(a,eps);summary=dict(status='step36_prospective_representation_locked_write_pending',components=40,historical_images=len(jobs),write_authorization_required=len(jobs),model_calls=0,**FLAGS);pin=p.seal_lock(a,root/LOCK,{'protocol.json':protocol(h,p,spec,jobs,ids),'binding_private.json':ids,'write_plan_private.json':jobs,'summary.json':summary});a.emit(summary|{'prospective_lock_manifest_sha256':pin})

def locked(root,h,p,s,q,a,ms,pin):
 ms['history'].verify(root/LOCK,pin);eps,ids,spec=inputs(root,h,p,s,q,a,ms);jobs=p.write_plan(a,eps);eq(protocol(h,p,spec,jobs,ids),read(root/LOCK/'protocol.json'),'protocol mismatch');eq(jobs,read(root/LOCK/'write_plan_private.json'),'write plan mismatch');eq(ids,read(root/LOCK/'binding_private.json'),'binding mismatch');return eps,ids,spec,jobs

def write(root,h,p,s,q,a,ms,pin,cap,resume):
 eps,ids,spec,jobs=locked(root,h,p,s,q,a,ms,pin);req(cap==len(jobs),'exact authorization required');out=root/RUN;auth=dict(prospective_lock_manifest_sha256=pin,script_sha256=digest(__file__),write_authorized=cap,**FLAGS)
 with (out.parent/'.step36_write_guard').open('a+b') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);p.start_run(a,out,auth,resume,('write',))
  try:records,sketches=p.execute_write(q,a,ms,out,eps,jobs,spec,p.api_factory(a,ms,spec['identity']),resume)
  except a.Paused as exc:a.emit(dict(status='step36_prospective_write_paused_resume_pending',reason=str(exc),**FLAGS));return
  eq(a.live(root,ms),spec['identity'],'identity changed');summary=dict(status='step36_prospective_write_complete_allocation_pending',prospective_lock_manifest_sha256=pin,components=40,write_attempts=len(records),stored_sketches=sum(map(len,sketches.values())),write_status_counts=dict(collections.Counter(v['status'] for v in records.values())),mean_sketch_block_bytes=sum(len(p.block(v).encode()) for v in sketches.values())/40,model_calls=len(records),**FLAGS)
  for name,v in [('write_results_private.json',records),('sketches_private.json',sketches),('summary.json',summary)]:a.save_equal(out/name,v)
  final=a.seal(out);a.emit(summary|{'write_run_manifest_sha256':final})

def pixel_match(s,plan,cap):
 pool=(x for x in map(''.join,itertools.product('DLM',repeat=plan['q'])) if s.cost(plan,x)<=cap)
 return min(pool,key=lambda x:(-sum(k in 'LM' for k in x),-x.count('M'),s.cost(plan,x),x))

def alloc_rows(h,p,s,eps,sketches):
 p.augment(eps,sketches);rows=[]
 for e,x in sorted(eps.items()):
  plan=x['plan'];aliases=list(x['aliases'].values());full=set(sketches[e])==set(aliases);base=plan['history_bytes'];arm_s=''.join('S' if k in sketches[e] else 'D' for k in aliases);cs=base+len(p.block(sketches[e]).encode());pool=h.candidates(p,x) if full else None
  for bi,b in enumerate(plan['budget_caps'],1):
   ref=s.reference(plan,b);cr=s.cost(plan,ref);d='D'*plan['q'];sarm=arm_s if cs<=b else ref;sb=cs if cs<=b else cr
   if full and cs<=b:
    v=h.select(pool,base,cr,b,cs);ha=v['allocation'];hc=v['hybrid_bytes'];reason=None;raised=v['target_raised']
   else:ha=ref;hc=cr;reason='missing_sketch' if not full else 'all_S_over_budget';raised=False
   same=ha.replace('S','D');matched=pixel_match(s,plan,hc);arms=dict(reference=ref,all_D=d,all_S=sarm,hybrid=ha,same_pixels=same,matched_bytes_pixels=matched);costs=dict(reference=cr,all_D=base,all_S=sb,hybrid=hc,same_pixels=s.cost(plan,same),matched_bytes_pixels=s.cost(plan,matched));req(all(c<=b for c in costs.values()) and costs['matched_bytes_pixels']<=hc and costs['same_pixels']<=hc,'budget violation');rows.append(dict(episode=e,budget_index=bi,budget=b,allocations=arms,memory_bytes=costs,hybrid_fallback_reason=reason,target_raised=raised,sketch_count=len(sketches[e])))
 return rows

def allocate(root,h,p,s,q,a,ms,pin,rpin):
 eps,ids,spec,jobs=locked(root,h,p,s,q,a,ms,pin);ms['history'].verify(root/RUN,rpin);ws=read(root/RUN/'summary.json');req(ws['prospective_lock_manifest_sha256']==pin and ws['write_attempts']==len(jobs),'write scope mismatch');records=read(root/RUN/'write_results_private.json');sk=read(root/RUN/'sketches_private.json');req(set(records)=={j['group'] for j in jobs},'write record scope');reb={e:{} for e in eps}
 for j in jobs:
  v=records[j['group']];req((v['status']=='stored')==(v['text'] is not None),'write record status');
  if v['text'] is not None:reb[j['episode']][j['alias']]=v['text']
 eq(sk,reb,'sketch binding mismatch');rows=alloc_rows(h,p,s,eps,sk);req(len(rows)==120,'allocation coverage');logical=len(rows)*len(POLICIES)*4;upper=4*len({(r['episode'],arm) for r in rows for arm in r['allocations'].values()});summary=dict(status='step36_prospective_allocations_locked_evaluation_pending',components=40,policy_rows=120,logical_QA_requests=logical,unique_episode_allocation_QA_upper=upper,maximum_future_evaluation_calls=2*upper+4,mean_memory_bytes={k:sum(r['memory_bytes'][k] for r in rows)/120 for k in POLICIES},hybrid_fallback_decisions=sum(r['hybrid_fallback_reason'] is not None for r in rows),target_raised_decisions=sum(r['target_raised'] for r in rows),same_pixel_equals_matched=sum(r['allocations']['same_pixels']==r['allocations']['matched_bytes_pixels'] for r in rows),model_calls=0,**FLAGS);final=p.seal_lock(a,root/ALLOC,{'protocol.json':dict(prospective_lock_manifest_sha256=pin,write_run_manifest_sha256=rpin,script_sha256=digest(__file__),allocation_sha256=sha(canon(rows)),**FLAGS),'decisions_private.json':rows,'summary.json':summary});a.emit(summary|{'allocation_manifest_sha256':final})

def self_test(h,p,s,q,a,ms):
 # Pure fixture with exact JPEG-size stand-ins; actual prior hybrid mock test reused.
 h.self_test(p,s,q,a,ms)
 plan=dict(q=2,history_bytes=100,payload_bytes=[[400,1000],[600,1600]],budget_caps=[600,1100,2300]);x=dict(plan=plan,aliases={'p1':'I1','p2':'I2'},levels={'p1':{'L':b'x'*400,'M':b'x'*1000},'p2':{'L':b'x'*600,'M':b'x'*1600}});rows=alloc_rows(h,p,s,{'T001':x},{'T001':{'I1':'bee','I2':'instrument'}});req(len(rows)==3 and all(r['hybrid_fallback_reason'] is None for r in rows),'complete fixture');req(all(r['allocations']['same_pixels']==r['allocations']['hybrid'].replace('S','D') for r in rows),'same pixel');rows=alloc_rows(h,p,s,{'T001':x},{'T001':{'I1':'bee'}});req(all(r['hybrid_fallback_reason']=='missing_sketch' and r['allocations']['hybrid']==r['allocations']['reference'] for r in rows),'missing sketch fallback');a.emit(dict(status='step36_prospective_representation_self_test_passed',hybrid_original_mock=True,exact_cost=True,matched_cap=True,missing_sketch_reference_fallback=True,model_calls=0,**(FLAGS|{'method_frozen_for_test':False})))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock','write','resume-write','allocate']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--prospective-lock-manifest');ap.add_argument('--write-run-manifest');ap.add_argument('--authorize-write-calls',type=int);x=ap.parse_args();root=x.root.resolve();h,p,s,q,a,ms=load(root,x.action=='self-test')
 if x.action=='self-test':self_test(h,p,s,q,a,ms)
 elif x.action=='lock':lock(root,h,p,s,q,a,ms)
 elif x.action=='allocate':req(x.prospective_lock_manifest and x.write_run_manifest,'manifest pins required');allocate(root,h,p,s,q,a,ms,x.prospective_lock_manifest,x.write_run_manifest)
 else:req(x.prospective_lock_manifest and x.authorize_write_calls is not None,'explicit authorization required');write(root,h,p,s,q,a,ms,x.prospective_lock_manifest,x.authorize_write_calls,x.action=='resume-write')
if __name__=='__main__':main()
