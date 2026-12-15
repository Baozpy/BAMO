#!/usr/bin/env python3
"""One fixed, query-blind S/L/M hybrid pilot on the same 40 observed components.
No new source QA or test values. No support acquisition or risk guarantee.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, itertools, json, os, tempfile
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
LOCK=BASE/'yanami_hybrid_representation_lock_v1'; RUN=BASE/'yanami_hybrid_representation_run_v1'
PILOT_SHA='721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8'
WP='aab7c5a8f8f2823586226bd7cf363c2b60989b3b1802f8b1263d3a675511ba6d'; WR='417d1d2195b25ba75548d4a2813f2998b3598e6e8bee394c15ef00250c32158e'
EP='6c32667881249a65240b9e79cf87250ec146f69bb2872dabfee61e0718e398e9'; ER='e12d29cc177e4ed5ceb77313770e3cda3b4da0bd66a8a7f526f5140ff8e287b6'
RULE='Target history + floor(reference visual bytes/2), raised to all-S bytes if needed, never above original budget. Maximize number of pixel-retained images, then M count, then minimize exact bytes, then lexicographic arm. One representation per image. All-S floor; no QA-dependent choice.'
def req(c,m):
 if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(a,b,m):req(canon(a)==canon(b),m)
def load(root,fixture=False):
 p=root/SRC/'run_step35_semantic_sketch_pilot.py'
 if fixture and not p.is_file():p=Path(__file__).parent/p.name
 req(p.is_file() and digest(p)==PILOT_SHA,'pilot runner pin mismatch');spec=importlib.util.spec_from_file_location('bamo35_hybrid_pilot',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);s,q,a,ms=m.load(root,fixture);return m,s,q,a,ms

def selected_sketches(e,arm):return {alias:e['sketches'][alias] for alias,k in zip(e['aliases'].values(),arm) if k=='S'}
def size(p,e,arm):
 req(len(arm)==e['plan']['q'] and set(arm)<=set('SLM'),'invalid arm');return e['plan']['history_bytes']+len(p.block(selected_sketches(e,arm)).encode())+sum(len(e['levels'][path][k]) for path,k in zip(e['aliases'],arm) if k in 'LM')
def candidates(p,e):
 req(set(e['sketches'])==set(e['aliases'].values()),'all 183 sketches expected');q=e['plan']['q'];req(2<=q<=8,'resource envelope');return [(arm,size(p,e,arm),sum(k in 'LM' for k in arm),arm.count('M')) for arm in map(''.join,itertools.product('SLM',repeat=q))]
def select(pool,base,ref,budget,all_s):
 nominal=base+(ref-base)//2;cap=min(budget,max(nominal,all_s));req(all_s<=cap and base<=ref<=budget,'infeasible source budget');f=[x for x in pool if x[1]<=cap];req(f,'empty feasible set');arm,c,n,m=min(f,key=lambda x:(-x[2],-x[3],x[1],x[0]));return dict(allocation=arm,hybrid_bytes=c,pixel_count=n,medium_count=m,target_bytes=nominal,effective_cap=cap,target_raised=cap>nominal)
def body(p,q,a,ms,e,arm,z,original=None):
 if original is None:original=q.gen_body
 # S is represented as D in the existing pixel renderer; only selected sketches are appended.
 b=original(a,ms,e,arm.replace('S','D'),{'question':z['question']});m=b['messages'][0];req(len(m['images'])==sum(k in 'LM' for k in arm),'pixel count mismatch');suffix='\n\nEvaluation question: '+a.TURN_GUIDE+z['question']+'\nAnswer:';req(m['content'].endswith(suffix),'renderer suffix changed');m['content']=m['content'][:-len(suffix)]+p.block(selected_sketches(e,arm))+suffix;return b

def inputs(root,p,s,q,a,ms):
 for folder,pin in [(p.EL,EP),(p.ER,ER)]:ms['history'].verify(root/folder,pin)
 eps,qa,old,sg,dec,spec,ws=p.load_eval(root,s,q,a,ms,WP,WR)
 eq(p.eprotocol(spec,WP,WR,sg,dec),read(root/p.EL/'protocol.json'),'pilot eval protocol mismatch');eq(sg,read(root/p.EL/'generation_plan_private.json'),'pilot group mismatch');eq(dec,read(root/p.EL/'decisions_private.json'),'pilot allocation mismatch')
 ss=read(root/p.ER/'group_results_private.json');req(len(ss)==160 and len(old)==480 and not set(old)&set(ss) and set(ss)=={g['group'] for g in sg},'prior groups coverage');summary=read(root/p.ER/'summary.json');req(summary['eval_lock_manifest_sha256']==EP and summary['write_run_manifest_sha256']==WR and summary['stored_sketches']==183 and summary['definite_D_failure_components_rescued']==6 and summary['definite_new_failure_components']==4,'pilot result changed')
 oldmap={}
 for g in read(root/s.RUN/'bound_generation_plan_private.json')+sg:
  k=(g['episode'],g['qa_index'],g['request_sha256']);req(k not in oldmap,'prior request collision');oldmap[k]=g['group']
 req(len(oldmap)==640,'prior request map coverage')
 pools={e:candidates(p,x) for e,x in eps.items()};groups={};rows=[]
 for r in dec:
  e=r['episode'];x=eps[e];v=select(pools[e],r['all_D_bytes'],r['reference_bytes'],r['budget'],r['sketch_bytes']);arm=v['allocation'];links=[]
  for z in qa[e]:
   i=z['qa_index'];h=sha(canon(body(p,q,a,ms,x,arm,z)));k=(e,i,h)
   if k in oldmap:links.append(oldmap[k]);continue
   gid=sha(canon(['step35_hybrid_v1',e,i,h]));g=dict(group=gid,episode=e,qa_index=i,allocation=arm,capability=z['capability'],request_sha256=h);eq(groups.setdefault(gid,g),g,'new group collision');links.append(gid)
  rows.append(r|v|dict(hybrid_groups=links,feasible_groups=links,feasible_bytes=v['hybrid_bytes'],sketch_feasible=True))
 req(len(rows)==120 and len(groups)<=480 and not set(groups)&(set(old)|set(ss)),'scope changed');return eps,qa,old|ss,sorted(groups.values(),key=lambda g:g['group']),rows,spec

def protocol(spec,groups,rows):return dict(version='step35_hybrid_v1',script_sha256=digest(__file__),pilot_script_sha256=PILOT_SHA,pilot_write_run=WR,pilot_eval_lock=EP,pilot_eval_run=ER,rule=RULE,identity=spec['identity'],official_protocol=spec['official_protocol'],groups_sha256=sha(canon(groups)),rows_sha256=sha(canon(rows)),generation_cap=len(groups),judge_cap=len(groups)+4,**flags())
def flags():return dict(test_qa_values_read=0,new_source_qa_values_read=0,network_downloads=0,adaptive_support_calls=0,new_sketch_write_calls=0,calibration_authorized=False,method_frozen_for_calibration=False,independent_human_gold=False,context_truncation_certified=False,official_evaluator_reproduced=False)
def lock(root,p,s,q,a,ms):
 eps,qa,old,groups,rows,spec=inputs(root,p,s,q,a,ms);summary=dict(status='step35_hybrid_representation_locked_authorization_pending',components=40,policy_rows=120,old_generation_groups=len(old),unique_new_generation_groups=len(groups),generation_authorization_required=len(groups),judge_authorization_required=len(groups)+4,mean_hybrid_bytes=sum(r['hybrid_bytes'] for r in rows)/120,target_raised_decisions=sum(r['target_raised'] for r in rows),allocation_counts=dict(collections.Counter(k for r in rows for k in r['allocation'])),model_calls=0,**flags());pin=p.seal_lock(a,root/LOCK,{'protocol.json':protocol(spec,groups,rows),'generation_plan_private.json':groups,'decisions_private.json':rows,'summary.json':summary});a.emit(summary|{'hybrid_lock_manifest_sha256':pin})

def execute(p,q,a,ms,out,eps,qa,spec,groups,api,resume,verbose=True):
 original=q.gen_body
 def adapted(a_,ms_,e,arm,z):return body(p,q,a_,ms_,e,arm,z,original)
 q.gen_body=adapted
 try:return q.execute(a,ms,out,eps,qa,spec,groups,api,resume,verbose)
 finally:q.gen_body=original

def report(p,q,rows,results,qa):
 # Reuse exact pilot interval calculations, mapping hybrid to the fourth policy.
 summary,detail=p.report(q,rows,results,qa);summary['policies']['hybrid']=summary['policies'].pop('budget_feasible_S');summary.pop('feasible_S_fallback_decisions');summary['definite_D_failure_components_rescued_by_hybrid']=summary.pop('definite_D_failure_components_rescued');summary['definite_new_failure_components_vs_D']=summary.pop('definite_new_failure_components')
 for x in detail:
  if x['policy']=='budget_feasible_S':x['policy']='hybrid'
 h={x['episode']:x['failure_bounds'] for x in detail if x['policy']=='hybrid'};ss={x['episode']:x['failure_bounds'] for x in detail if x['policy']=='all_S'}
 summary['definite_S_failure_components_rescued']=sum(ss[e]==[1,1] and h[e]==[0,0] for e in h);summary['definite_new_failure_components_vs_S']=sum(ss[e]==[0,0] and h[e]==[1,1] for e in h)
 for b in ['all',1,2,3]:
  r=[x for x in rows if b=='all' or x['budget_index']==b];terms=[(k,sign) for x in r for field,sign in [('hybrid_groups',1),('sketch_groups',-1)] for k in x[field]];v=q.bounds(terms,results,4*len(r))
  if b=='all':summary['hybrid_gap_vs_all_S']=v
  else:summary['policies']['hybrid']['by_budget'][str(b)]['gap_vs_all_S']=v
 summary.update(target_raised_decisions=sum(r['target_raised'] for r in rows),allocation_counts=dict(collections.Counter(k for r in rows for k in r['allocation'])),mean_pixel_images=sum(r['pixel_count'] for r in rows)/len(rows),new_write_calls=0);return summary,detail

def run(root,p,s,q,a,ms,pin,ga,ja,resume):
 req(ga>=0 and ja==ga+4,'exact call authorization required');ms['history'].verify(root/LOCK,pin);eps,qa,old,groups,rows,spec=inputs(root,p,s,q,a,ms);req(ga==len(groups),'generation authorization mismatch');eq(protocol(spec,groups,rows),read(root/LOCK/'protocol.json'),'protocol mismatch');eq(groups,read(root/LOCK/'generation_plan_private.json'),'group plan changed');eq(rows,read(root/LOCK/'decisions_private.json'),'decisions changed');out=root/RUN;auth=dict(hybrid_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,**flags())
 with (out.parent/'.step35_hybrid_guard').open('a+b') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);p.start_run(a,out,auth,resume,('generation','judge','smoke'))
  try:res,gs,js,_=execute(p,q,a,ms,out,eps,qa,spec,groups,p.api_factory(a,ms,spec['identity']),resume)
  except a.Paused as exc:a.emit(dict(status='step35_hybrid_representation_paused_resume_pending',reason=str(exc),**flags()));return
  eq(a.live(root,ms),spec['identity'],'identity changed');req(len(gs)==ga and len(js)<=ga and set(res)=={g['group'] for g in groups} and not set(res)&set(old),'run coverage');summary,detail=report(p,q,rows,old|res,qa);req(summary['policies']['hybrid']['over_budget_decisions']==0 and summary['policies']['all_S']['component_failure_count_bounds']==[5,5] and summary['policies']['all_D']['component_failure_count_bounds']==[7,7],'old endpoint or budget mismatch');summary.update(status='step35_hybrid_representation_complete_method_review_pending',hybrid_lock_manifest_sha256=pin,generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=4,model_calls=len(gs)+len(js)+4,old_generation_groups_reused=len(old),new_interval_counts=dict(collections.Counter(v['status'] for v in res.values())),**flags())
  for name,v in [('group_results_private.json',res),('component_risk_private.json',detail),('summary.json',summary)]:a.save_equal(out/name,v)
  final=a.seal(out);a.emit(summary|{'hybrid_run_manifest_sha256':final})

def self_test(p,s,q,a,ms):
 p.self_test(s,q,a,ms);h=q.smoke_cases()[0][0]['history'];e=dict(history=h,aliases={'p1':'I1','p2':'I2'},levels={'p1':{'L':b'l'*500,'M':b'm'*2000},'p2':{'L':b'L'*600,'M':b'M'*2200}},plan=dict(q=2,history_bytes=len(canon(h))),sketches={'I1':'red cube','I2':'blue circle'})
 pool=candidates(p,e);base=e['plan']['history_bytes'];all_s=size(p,e,'SS');v=select(pool,base,base+2200,base+2200,all_s);req(v['allocation']=='LL' and v['hybrid_bytes']==base+1100,'exact cap selection');z=dict(question='Which image?',answer='SECRET_ANSWER');b=body(p,q,a,ms,e,'SL',z);req(len(b['messages'][0]['images'])==1 and p.block({'I1':'red cube'}) in b['messages'][0]['content'] and 'blue circle' not in b['messages'][0]['content'] and 'SECRET_ANSWER' not in canon(b).decode(),'mixed renderer');eq(body(p,q,a,ms,e,'SS',z),p.eval_body(q,a,ms,e,z['question']),'all S endpoint mismatch');eq(body(p,q,a,ms,e,'LL',z),q.gen_body(a,ms,e,'LL',z),'all pixel endpoint mismatch')
 # q=8 exact enumeration and all-S floor
 e8=dict(aliases={str(i):f'I{i+1}' for i in range(8)},levels={str(i):{'L':b'l'*500,'M':b'm'*2000} for i in range(8)},plan=dict(q=8,history_bytes=100),sketches={f'I{i+1}':'object' for i in range(8)});pool8=candidates(p,e8);req(len(pool8)==6561,'large pool');ss=size(p,e8,'S'*8);v=select(pool8,100,100+ss,100+ss,ss);req(v['hybrid_bytes']<=v['effective_cap'],'all-S floor')
 # Real mixed renderer through the pinned mock QA executor, including exact resume.
 ident=dict(generator=dict(tag=a.TAG,digest=a.GDIG),judge=dict(tag=a.JD,digest=a.JDIG,think_setting=None),ollama_version='0.40.18');spec={'identity':ident,'official_protocol':a.official_protocol(ms)}
 z=dict(qa_index=0,capability='reference_resolution_grounding',question='Which historical image is the target?',answer='source_image_1',reference_image='source_image_1');g=dict(group=sha(b'mixedfixture'),episode='C001',qa_index=0,allocation='SL',request_sha256=sha(canon(body(p,q,a,ms,e,'SL',z))))
 posts=collections.Counter();last={};verdicts=['yes','no','no','no','yes']
 def mock(path,b):
  if path=='/api/chat':
   t=b['model'];last['tag']=t;posts[t]+=1;v='I2' if t==a.TAG else json.dumps({'verdict':verdicts[posts[t]-1],'reason':'fixture'});return dict(model=t,done=True,done_reason='stop',prompt_eval_count=100,eval_count=4,message=dict(content=v))
  t=last['tag'];return dict(models=[dict(name=t,digest=a.GDIG if t==a.TAG else a.JDIG,context_length=32768 if t==a.TAG else 8192)])
 with tempfile.TemporaryDirectory() as tmp:
  out=Path(tmp)/'run';p.start_run(a,out,{},False,('generation','judge','smoke'));res,*_=execute(p,q,a,ms,out,{'C001':e},{'C001':[z]},spec,[g],mock,False,False);req(res[g['group']]['interval']==[1,1] and posts[a.TAG]==1 and posts[a.JD]==5,'mixed mock');before=dict(posts);res2,*_=execute(p,q,a,ms,out,{'C001':e},{'C001':[z]},spec,[g],mock,True,False);eq(res,res2,'mixed resume');req(dict(posts)==before,'mixed call repeated')
 a.emit(dict(status='step35_hybrid_representation_self_test_passed',original_pilot_mock=True,mixed_mock_and_resume=True,exact_mixed_byte_accounting=True,all_S_exact_request_reuse=True,pixel_only_exact_request_reuse=True,question_only_renderer=True,large_pool_arms=len(pool8),model_calls=0,**flags()))
def main():
 x=argparse.ArgumentParser(description=__doc__);x.add_argument('action',choices=['self-test','lock','run','resume']);x.add_argument('--root',type=Path,default=Path.cwd());x.add_argument('--hybrid-manifest');x.add_argument('--authorize-generation-calls',type=int);x.add_argument('--authorize-judge-calls',type=int);v=x.parse_args();root=v.root.resolve();p,s,q,a,ms=load(root,v.action=='self-test')
 if v.action=='self-test':self_test(p,s,q,a,ms)
 elif v.action=='lock':lock(root,p,s,q,a,ms)
 else:req(v.hybrid_manifest and v.authorize_generation_calls is not None and v.authorize_judge_calls is not None,'explicit authorization required');run(root,p,s,q,a,ms,v.hybrid_manifest,v.authorize_generation_calls,v.authorize_judge_calls,v.action=='resume')
if __name__=='__main__':main()
