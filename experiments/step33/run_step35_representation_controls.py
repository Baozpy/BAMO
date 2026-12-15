#!/usr/bin/env python3
"""Exploratory matched-pixel and matched-byte controls for sealed Step35B.
No new source QA, sketches, support acquisition, calibration or test access.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, itertools, json, tempfile
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
LOCK=BASE/'yanami_representation_controls_lock_v1'; RUN=BASE/'yanami_representation_controls_run_v1'
HYBRID_SHA='2a8b701f6cb91c9c277c534dd93df83d3a0795bdb76b02474c7f5c9a86e8a153'
HL='c8ded9071b883d35cad552352adfde11c3e2db708db1e3306c03a24cf33830cb'; HR='79d8db86fd258bd195711660825305461990e0571ac0e752d37650c008314046'
CONTROLS=('same_pixels','matched_bytes_pixels')
RULE='same_pixels replaces S with D without changing L/M. matched_bytes_pixels enumerates D/L/M under each actual hybrid byte cost; maximize pixel count then M count then minimize bytes then lexical arm. No QA-dependent choices.'
def req(c,m):
 if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(a,b,m):req(canon(a)==canon(b),m)
def load(root,fixture=False):
 p=root/SRC/'run_step35_hybrid_representation.py'
 if fixture and not p.is_file():p=Path(__file__).parent/p.name
 req(p.is_file() and digest(p)==HYBRID_SHA,'hybrid runner pin mismatch');spec=importlib.util.spec_from_file_location('bamo35_controls_hybrid',p);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return (h,*h.load(root,fixture))
def flags():return dict(test_qa_values_read=0,new_source_qa_values_read=0,network_downloads=0,adaptive_support_calls=0,new_sketch_write_calls=0,calibration_authorized=False,method_frozen_for_calibration=False,independent_human_gold=False,context_truncation_certified=False,official_evaluator_reproduced=False)
def pixel_size(e,arm):
 req(len(arm)==e['plan']['q'] and set(arm)<=set('DLM'),'invalid pixel arm');return e['plan']['history_bytes']+sum(len(e['levels'][path][k]) for path,k in zip(e['aliases'],arm) if k in 'LM')
def pixel_pool(e):
 q=e['plan']['q'];req(2<=q<=8,'resource envelope');return [(arm,pixel_size(e,arm),sum(k in 'LM' for k in arm),arm.count('M')) for arm in map(''.join,itertools.product('DLM',repeat=q))]
def select(e,pool,hybrid,cap):
 same=hybrid.replace('S','D');sc=pixel_size(e,same);req(sc<=cap,'same pixels infeasible');best=min((x for x in pool if x[1]<=cap),key=lambda x:(-x[2],-x[3],x[1],x[0]));req(best[2]>=sum(k in 'LM' for k in same),'pixel coverage regression');return {'same_pixels':(same,sc),'matched_bytes_pixels':best[:2]}
def add_map(oldmap,plans):
 for g in plans:
  k=(g['episode'],g['qa_index'],g['request_sha256']);req(k not in oldmap or oldmap[k]==g['group'],'request collision');oldmap[k]=g['group']
def build(h,p,s,q,a,ms,eps,qa,oldmap,hybrid_rows):
 pools={e:pixel_pool(x) for e,x in eps.items()};groups={};rows=[]
 for r in hybrid_rows:
  eid=r['episode'];e=eps[eid];v=select(e,pools[eid],r['allocation'],r['hybrid_bytes']);row=dict(r)
  for name,(arm,c) in v.items():
   links=[]
   for z in qa[eid]:
    i=z['qa_index'];body=q.gen_body(a,ms,e,arm,z);eq(body,h.body(p,q,a,ms,e,arm,z),'pixel-only renderer mismatch');rh=sha(canon(body));k=(eid,i,rh)
    if k in oldmap:links.append(oldmap[k]);continue
    gid=sha(canon(['step35_representation_controls_v1',eid,i,rh]));g=dict(group=gid,episode=eid,qa_index=i,allocation=arm,capability=z['capability'],request_sha256=rh);eq(groups.setdefault(gid,g),g,'new group collision');links.append(gid)
   row.update({name+'_allocation':arm,name+'_bytes':c,name+'_groups':links})
  rows.append(row)
 return sorted(groups.values(),key=lambda g:g['group']),rows

def inputs(root,h,p,s,q,a,ms):
 for d,pin in [(h.LOCK,HL),(h.RUN,HR)]:ms['history'].verify(root/d,pin)
 eps,qa,old,hg,hd,spec=h.inputs(root,p,s,q,a,ms)
 eq(h.protocol(spec,hg,hd),read(root/h.LOCK/'protocol.json'),'sealed hybrid protocol mismatch');eq(hg,read(root/h.LOCK/'generation_plan_private.json'),'hybrid plan mismatch');eq(hd,read(root/h.LOCK/'decisions_private.json'),'hybrid decisions mismatch')
 res=read(root/h.RUN/'group_results_private.json');req(len(old)==640 and len(hg)==208 and set(res)=={g['group'] for g in hg} and not set(old)&set(res),'hybrid group coverage');old=old|res
 report,detail=h.report(p,q,hd,old,qa);sealed=read(root/h.RUN/'summary.json');req(sealed['hybrid_lock_manifest_sha256']==HL and sealed['model_calls']==418,'hybrid run identity');
 for k,v in report.items():eq(v,sealed[k],f'hybrid report mismatch {k}')
 eq(detail,read(root/h.RUN/'component_risk_private.json'),'hybrid component risk mismatch');req(len(hd)==120 and len(eps)==40 and report['allocation_counts']=={'S':370,'L':179},'unexpected source coverage')
 oldmap={}
 for plans in (read(root/s.RUN/'bound_generation_plan_private.json'),read(root/p.EL/'generation_plan_private.json'),hg):add_map(oldmap,plans)
 req(len(oldmap)==848 and set(oldmap.values())==set(old),'prior request map coverage')
 groups,rows=build(h,p,s,q,a,ms,eps,qa,oldmap,hd);req(len(rows)==120 and len(groups)<=960 and not set(old)&{g['group'] for g in groups},'new scope changed');return eps,qa,old,groups,rows,spec

def protocol(spec,groups,rows):return dict(version='step35_representation_controls_v1',script_sha256=digest(__file__),hybrid_script_sha256=HYBRID_SHA,hybrid_lock=HL,hybrid_run=HR,rule=RULE,identity=spec['identity'],official_protocol=spec['official_protocol'],groups_sha256=sha(canon(groups)),rows_sha256=sha(canon(rows)),generation_cap=len(groups),judge_cap=len(groups)+4,**flags())
def counts(rows):
 return {name:dict(mean_memory_bytes=sum(r[name+'_bytes'] for r in rows)/len(rows),allocation_counts=dict(collections.Counter(k for r in rows for k in r[name+'_allocation'])),same_allocation_as_same_pixels=sum(r[name+'_allocation']==r['same_pixels_allocation'] for r in rows),maximum_bytes_over_hybrid=max(r[name+'_bytes']-r['hybrid_bytes'] for r in rows)) for name in CONTROLS}
def lock(root,h,p,s,q,a,ms):
 eps,qa,old,groups,rows,spec=inputs(root,h,p,s,q,a,ms);summary=dict(status='step35_representation_controls_locked_authorization_pending',components=len(eps),rows=len(rows),old_generation_groups=len(old),unique_new_generation_groups=len(groups),generation_authorization_required=len(groups),judge_authorization_required=len(groups)+4,control_costs=counts(rows),model_calls=0,**flags());pin=p.seal_lock(a,root/LOCK,{'protocol.json':protocol(spec,groups,rows),'generation_plan_private.json':groups,'decisions_private.json':rows,'summary.json':summary});a.emit(summary|{'controls_lock_manifest_sha256':pin})

def report(h,p,q,rows,results,qa):
 base,detail=h.report(p,q,rows,results,qa);policies=base['policies'];hybrid_risk={x['episode']:x['failure_bounds'] for x in detail if x['policy']=='hybrid'};contrasts={}
 for name in CONTROLS:
  rr=[r|dict(feasible_groups=r[name+'_groups'],feasible_bytes=r[name+'_bytes'],sketch_feasible=True) for r in rows];ss,dd=p.report(q,rr,results,qa);policies[name]=ss['policies']['budget_feasible_S'];dd=[x|{'policy':name} for x in dd if x['policy']=='budget_feasible_S'];detail.extend(dd);risks={x['episode']:x['failure_bounds'] for x in dd};
  def gap(part):return q.bounds([(k,sign) for r in part for field,sign in [('hybrid_groups',1),(name+'_groups',-1)] for k in r[field]],results,4*len(part))
  capgap={}
  for cap in sorted({z['capability'] for vv in qa.values() for z in vv}):
   terms=[(r[field][i],sign) for r in rows for i,z in enumerate(qa[r['episode']]) if z['capability']==cap for field,sign in [('hybrid_groups',1),(name+'_groups',-1)]];capgap[cap]=q.bounds(terms,results,len(terms)//2)
  contrasts[name]=dict(hybrid_minus_control=gap(rows),by_budget={str(b):gap([r for r in rows if r['budget_index']==b]) for b in (1,2,3)},by_capability=capgap,control_failures_definitely_rescued_by_hybrid=sum(risks[e]==[1,1] and hybrid_risk[e]==[0,0] for e in risks),definite_new_hybrid_failures=sum(risks[e]==[0,0] and hybrid_risk[e]==[1,1] for e in risks),hybrid_extra_mean_bytes=policies['hybrid']['mean_memory_bytes']-policies[name]['mean_memory_bytes'])
 return dict(policies=policies,paired_hybrid_contrasts=contrasts,control_costs=counts(rows),components=len(hybrid_risk),policy_rows=len(rows),scoring='Original sealed Mistral protocol; all 40 components exploratory; unknown intervals are not confidence intervals.',**flags()),detail

def run(root,h,p,s,q,a,ms,pin,ga,ja,resume):
 req(ga>=0 and ja==ga+4,'exact call authorization required');ms['history'].verify(root/LOCK,pin);eps,qa,old,groups,rows,spec=inputs(root,h,p,s,q,a,ms);req(ga==len(groups),'generation authorization mismatch');eq(protocol(spec,groups,rows),read(root/LOCK/'protocol.json'),'protocol mismatch');eq(groups,read(root/LOCK/'generation_plan_private.json'),'group plan changed');eq(rows,read(root/LOCK/'decisions_private.json'),'decisions changed');out=root/RUN;auth=dict(controls_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,**flags())
 with (out.parent/'.step35_controls_guard').open('a+b') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);p.start_run(a,out,auth,resume,('generation','judge','smoke'))
  try:res,gs,js,_=q.execute(a,ms,out,eps,qa,spec,groups,p.api_factory(a,ms,spec['identity']),resume)
  except a.Paused as exc:a.emit(dict(status='step35_representation_controls_paused_resume_pending',reason=str(exc),**flags()));return
  eq(a.live(root,ms),spec['identity'],'identity changed');req(len(gs)==ga and len(js)<=ga and set(res)=={g['group'] for g in groups} and not set(res)&set(old),'run coverage');summary,detail=report(h,p,q,rows,old|res,qa);req(all(summary['policies'][n]['over_budget_decisions']==0 and summary['control_costs'][n]['maximum_bytes_over_hybrid']<=0 for n in CONTROLS),'budget violated');summary.update(status='step35_representation_controls_complete_method_review_pending',controls_lock_manifest_sha256=pin,generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=4,model_calls=len(gs)+len(js)+4,old_generation_groups_reused=len(old),new_interval_counts=dict(collections.Counter(v['status'] for v in res.values())))
  for n,v in [('group_results_private.json',res),('component_risk_private.json',detail),('summary.json',summary)]:a.save_equal(out/n,v)
  final=a.seal(out);a.emit(summary|{'controls_run_manifest_sha256':final})

def self_test(h,p,s,q,a,ms):
 h.self_test(p,s,q,a,ms)
 history=q.smoke_cases()[0][0]['history'];e=dict(history=history,aliases={'p1':'I1','p2':'I2'},levels={'p1':{'L':b'l'*500,'M':b'm'*2000},'p2':{'L':b'L'*600,'M':b'M'*2200}},plan=dict(q=2,history_bytes=len(canon(history))),sketches={'I1':'red cube','I2':'blue circle'})
 pool=pixel_pool(e);base=e['plan']['history_bytes'];v=select(e,pool,'SL',base+1100);req(v=={'same_pixels':('DL',base+600),'matched_bytes_pixels':('LL',base+1100)},'control selection failed');z=dict(qa_index=0,capability='reference_resolution_grounding',question='Which historical image is the target?',answer='source_image_1',reference_image='source_image_1');eps={'C001':e};qa={'C001':[z]};row=dict(episode='C001',allocation='SL',hybrid_bytes=base+1100);rh=sha(canon(q.gen_body(a,ms,e,'DL',z)));gs,rows=build(h,p,s,q,a,ms,eps,qa,{('C001',0,rh):'old'},[row]);req(len(gs)==1 and rows[0]['same_pixels_groups']==['old'] and gs[0]['allocation']=='LL','exact reuse');gs2,rr=build(h,p,s,q,a,ms,eps,qa,{},[row,row]);req(len(gs2)==2 and len(rr)==2,'duplicate control plan');
 # Exercise exact paired bounds with reused unknown group; check no artificial uncertainty.
 req(q.bounds([('u',1),('u',-1)],{'u':{'interval':[0,1]}},1)['point']==0,'unknown cancellation')
 # Test analysis integration for both controls with three budgets and four QA per component.
 qa4={'C001':[dict(z,qa_index=i,capability=cap) for i,cap in enumerate(('reference_resolution_grounding','previous_turn_retrieval','constraint_keeping','user_correction_state_update'))]};fixture=[];results={}
 for name,val in [('r',1),('d',0),('s',1),('h',1),('x',0),('y',1)]:
  for i in range(4):results[name+str(i)]={'interval':[val,val]}
 for b in (1,2,3):
  g=lambda prefix:[prefix+str(i) for i in range(4)]
  fixture.append(dict(episode='C001',budget_index=b,budget=base+3000,reference_groups=g('r'),all_D_groups=g('d'),sketch_groups=g('s'),hybrid_groups=g('h'),feasible_groups=g('h'),same_pixels_groups=g('x'),matched_bytes_pixels_groups=g('y'),reference_bytes=base+2000,all_D_bytes=base,sketch_bytes=base+100,hybrid_bytes=base+1100,feasible_bytes=base+1100,same_pixels_bytes=base+600,matched_bytes_pixels_bytes=base+1100,sketch_feasible=True,allocation='SL',pixel_count=1,target_raised=False,same_pixels_allocation='DL',matched_bytes_pixels_allocation='LL'))
 rep,_=report(h,p,q,fixture,results,qa4);req(rep['paired_hybrid_contrasts']['same_pixels']['hybrid_minus_control']['point']==1 and rep['paired_hybrid_contrasts']['matched_bytes_pixels']['hybrid_minus_control']['point']==0,'paired analysis failed')
 # Exercise both real control requests with the original QA executor, including receipts and resume.
 ident=dict(generator=dict(tag=a.TAG,digest=a.GDIG),judge=dict(tag=a.JD,digest=a.JDIG,think_setting=None),ollama_version='0.40.18');spec={'identity':ident,'official_protocol':a.official_protocol(ms)}
 posts=collections.Counter();last={};verdicts=['yes','no','no','no','yes','yes']
 def mock(path,b):
  if path=='/api/chat':
   t=b['model'];last['tag']=t;posts[t]+=1;v='I2' if t==a.TAG else json.dumps({'verdict':verdicts[posts[t]-1],'reason':'fixture'});return dict(model=t,done=True,done_reason='stop',prompt_eval_count=100,eval_count=4,message=dict(content=v))
  t=last['tag'];return dict(models=[dict(name=t,digest=a.GDIG if t==a.TAG else a.JDIG,context_length=32768 if t==a.TAG else 8192)])
 with tempfile.TemporaryDirectory() as tmp:
  out=Path(tmp)/'run';p.start_run(a,out,{},False,('generation','judge','smoke'));res,*_=q.execute(a,ms,out,eps,qa,spec,gs2,mock,False,False);req(len(res)==2 and all(v['interval']==[1,1] for v in res.values()) and posts[a.TAG]==2 and posts[a.JD]==5,'control mock execution');before=dict(posts);res2,*_=q.execute(a,ms,out,eps,qa,spec,gs2,mock,True,False);eq(res,res2,'control resume mismatch');req(dict(posts)==before,'control call repeated')
 e8=dict(aliases={str(i):f'I{i+1}' for i in range(8)},levels={str(i):{'L':b'l'*500,'M':b'm'*2000} for i in range(8)},plan=dict(q=8,history_bytes=100));pool8=pixel_pool(e8);req(len(pool8)==6561 and select(e8,pool8,'LSSSSSSS',1100)['matched_bytes_pixels']==('DDDDDDLL',1100),'large pool')
 a.emit(dict(status='step35_representation_controls_self_test_passed',original_hybrid_mock=True,exact_same_pixel_ablation=True,matched_byte_search=True,prior_request_reuse=True,cross_control_dedup=True,paired_unknown_cancellation=True,paired_control_analysis=True,control_mock_and_resume=True,large_pool_arms=len(pool8),model_calls=0,**flags()))
def main():
 x=argparse.ArgumentParser(description=__doc__);x.add_argument('action',choices=['self-test','lock','run','resume']);x.add_argument('--root',type=Path,default=Path.cwd());x.add_argument('--controls-manifest');x.add_argument('--authorize-generation-calls',type=int);x.add_argument('--authorize-judge-calls',type=int);v=x.parse_args();root=v.root.resolve();h,p,s,q,a,ms=load(root,v.action=='self-test')
 if v.action=='self-test':self_test(h,p,s,q,a,ms)
 elif v.action=='lock':lock(root,h,p,s,q,a,ms)
 else:req(v.controls_manifest and v.authorize_generation_calls is not None and v.authorize_judge_calls is not None,'explicit authorization required');run(root,h,p,s,q,a,ms,v.controls_manifest,v.authorize_generation_calls,v.authorize_judge_calls,v.action=='resume')
if __name__=='__main__':main()
