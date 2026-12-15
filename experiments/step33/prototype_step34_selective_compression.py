#!/usr/bin/env python3
"""Exploratory query-blind selective compression after static calibration failure.
No generation, source QA access, support calls, or test evaluation. The original
calibration outcomes are development evidence for this NEW family, not a valid
prospective calibration of it. Never select a deployment threshold here.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, os, tempfile
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
OUT=BASE/'yanami_selective_compression_preview_v1'
STATIC_SHA='31b8944a7331c2139ce1b447c3f7b46deb84e069a03bfbbb8216e47b197d0566'
PINS={
 'yanami_cohort_lock_v1':'6a8b3e90eab0d0fb506cc8d18088ebe1f88daaab0c7dd12b31644b8b627a2c7a',
 'yanami_context_plan_v1':'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',
 'yanami_history_inventory_v1':'77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91',
 'yanami_development_support_packet_v1':'0db20ad689560dcf7a1e5d1f017afc037366a34e206fd20c29721f7e586a5176',
 'yanami_development_qa_protocol_v1':'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',
 'yanami_development_qa_run_v1':'06298b66006ed839185fc860c6456854e72344f62b178147e388089200871b62',
 'yanami_development_compression_completion_run_v1':'3ad6418b70ffd9f3e4595f69a90e4cad36fe2e9dfef1697ffdca21c80438205b',
 'yanami_static_calibration_lock_v1':'ba7b17ff8b326c5866cf0b29c4322e678b89c8c856f693bc52c9772b1825c6f0',
 'yanami_static_calibration_run_v1':'4d133694063420eb28771198fdc1f2aac02662105a6a5fd5d3d3508316fbdb54'}
FLAGS=dict(model_calls=0,network_downloads=0,adaptive_support_calls=0,source_qa_values_read=0,test_qa_values_read=0,calibration_authorized=False,method_frozen_for_calibration=False,threshold_selected=False,independent_human_gold=False)
def req(c,m):
 if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(a,b,m):req(canon(a)==canon(b),m)
def load(root,fixture=False):
 p=root/SRC/'run_step34_static_calibration.py'
 if fixture and not p.is_file():p=Path(__file__).parent/p.name
 req(p.is_file() and digest(p)==STATIC_SHA,'static script pin mismatch');s=importlib.util.spec_from_file_location('bamo34_selective_static',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);q,a,ms=m.load(root,fixture);return m,q,a,ms

def features(turns,expected_paths):
 # Only role-message boundaries and first occurrence of historical images.
 # No text semantics, source identifiers, official questions or responses.
 seen=set();sizes=[];groups=[]
 for i,t in enumerate(turns):
  new=[]
  for p in t['parts']:
   if p['type']=='image' and p['path'] not in seen:
    seen.add(p['path']);new.append(p['path'])
  if new:sizes.append(len(new));groups.append(dict(message_index=i,new_image_count=len(new)))
 req(seen==set(expected_paths) and len(seen)==len(expected_paths) and 2<=len(seen)<=8,'history feature coverage')
 return dict(q=len(seen),max_cointroduced_images=max(sizes),multi_introduction_images=sum(s for s in sizes if s>1),cointroduced_pairs=sum(s*(s-1)//2 for s in sizes),first_introduction_groups=groups)

def aggregate(q,rows,results,feat,threshold):
 by=collections.defaultdict(list);sel=[];ref=[];d=[];cost=base=0;d_components=set();detail=[]
 for r in rows:
  e=r['episode'];f=feat[e];use=f['max_cointroduced_images']<=threshold;chosen=r['all_D_groups'] if use else r['reference_groups'];rg=r['reference_groups'];dg=r['all_D_groups'];req(len(rg)==len(dg)==4,'QA group count')
  l=q.bounds([(g,1) for g in rg]+[(g,-1) for g in chosen],results,4)
  by[e].append(l);sel.extend((g,1) for g in chosen);ref.extend((g,1) for g in rg);d.extend((g,1) for g in dg);cost+=r['all_D_bytes'] if use else r['reference_bytes'];base+=r['reference_bytes']
  if use:d_components.add(e)
 for e,v in sorted(by.items()):detail.append(dict(episode=e,use_all_D=e in d_components,failure_lower=int(any(x['lower']>0 for x in v)),failure_upper=int(any(x['upper']>0 for x in v))))
 req(set(by)==set(feat) and all(len(v)==3 for v in by.values()),'component coverage')
 lo=sum(x['failure_lower'] for x in detail);hi=sum(x['failure_upper'] for x in detail);den=len(sel)
 return dict(threshold=threshold,components=len(by),all_D_components=len(d_components),reference_components=len(by)-len(d_components),component_failure_count_bounds=[lo,hi],observed_failure_rate_bounds=[lo/len(by),hi/len(by)],mean_memory_bytes=cost/len(rows),relative_memory_saving=1-cost/base,accuracy=q.bounds(sel,results,den),gap_vs_reference=q.bounds(sel+[(g,-1) for g,_ in ref],results,den),gap_vs_all_D=q.bounds(sel+[(g,-1) for g,_ in d],results,den)),detail

def evaluate(q,rows,results,feat):
 stats=[];detail=[]
 for t in range(9):
  s,d=aggregate(q,rows,results,feat,t);stats.append(s);detail.extend(dict(threshold=t,**x) for x in d)
 for a,b in zip(stats,stats[1:]):
  req(a['mean_memory_bytes']>=b['mean_memory_bytes'] and all(x<=y for x,y in zip(a['component_failure_count_bounds'],b['component_failure_count_bounds'])),'nested switch monotonicity failed')
 return stats,detail

def preview(root,s,q,a,ms):
 req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');d=ms['dev'];hmod=ms['history']
 for name,pin in PINS.items():hmod.verify(root/BASE/name,pin)
 # Read only sealed historical data and existing group scores, never source QA.
 split=read(root/d.COHORT/'splits_private.json');req({k:len(v) for k,v in split.items()}=={'development':20,'calibration':40,'test':40},'split sizes');req(len({x['component_id'] for v in split.values() for x in v})==100,'split overlap')
 plans={(x['scenario'],x['sample_id']):x for x in read(root/d.PLAN/'context_plans_private.json')};hist={(x['scenario'],x['sample_id']):x for x in read(root/d.INV/'histories_private.json')}
 db=read(root/d.PACK/'private_binding.json');cb=read(root/s.LOCK/'binding_private.json');req(len(db)==20 and len(cb)==40,'bindings')
 dev_ids={x['episode_id']:x for x in db};cal_ids=cb
 dev_scores=read(root/q.RUN/'group_results_private.json');cal_scores=read(root/s.RUN/'group_results_private.json');req(len(dev_scores)==752 and len(cal_scores)==480,'existing result counts')
 links=read(root/q.LOCK/'logical_links_private.json');dl=collections.defaultdict(list)
 for x in links:
  if x['policy'] in ('fixed_reference','all_D_text_only'):dl[x['episode'],x['budget_index'],x['policy']].append(x)
 allstats={};alldetail={};allfeatures={};allrows={};buckets={}
 for name,ids,res in [('development',dev_ids,dev_scores),('former_calibration',cal_ids,cal_scores)]:
  expected=split['development' if name=='development' else 'calibration'];req({(x['scenario'],x['sample_id']) for x in ids.values()}=={(x['scenario'],x['sample_id']) for x in expected},'binding scope')
  ps={};feat={}
  for e,x in sorted(ids.items()):
   k=(x['scenario'],x['sample_id']);p=plans[k];h=hist[k];req(p['offline_cost_eligible'] and p['source_history_sha256']==h['history_sha256']==sha(canon(h['turns'])),'history identity');req(p['component_id']==next(z['component_id'] for z in expected if (z['scenario'],z['sample_id'])==k),'component binding');ps[e]=p;feat[e]=features(h['turns'],p['history_image_paths']);req(feat[e]['q']==p['q'],'q mismatch')
  rr=s.decision_rows(ps)
  if name=='former_calibration':eq(rr,read(root/s.LOCK/'decisions_private.json'),'sealed calibration decisions changed')
  for r in rr:
   e=r['episode'];b=r['budget_index'];ar=r['reference'];ad=r['all_D']
   if name=='development':
    groups=[]
    for policy,arm in [('fixed_reference',ar),('all_D_text_only',ad)]:
     ls=dl[e,b,policy];req(len(ls)==4 and len({x['capability'] for x in ls})==4,'dev links');expected_groups={q.group_key(e,arm,i) for i in range(4)};req({x['group'] for x in ls}==expected_groups,'dev reference or all-D changed');groups.append(sorted(expected_groups))
    r['reference_groups'],r['all_D_groups']=groups
   else:r['reference_groups']=[s.key(e,ar,i) for i in range(4)];r['all_D_groups']=[s.key(e,ad,i) for i in range(4)]
   req(all(g in res for g in r['reference_groups']+r['all_D_groups']),'missing group')
  st,dt=evaluate(q,rr,res,feat)
  if name=='former_calibration':
   old=read(root/s.RUN/'summary.json');eq(st[8]['component_failure_count_bounds'],old['component_failure_count_bounds'],'cal failure replay');eq(st[8]['accuracy'],old['all_D_accuracy'],'cal D replay');eq(st[0]['accuracy'],old['reference_accuracy'],'cal reference replay');eq(st[8]['gap_vs_reference'],old['D_minus_reference'],'cal gap replay');req(abs(st[8]['relative_memory_saving']-old['relative_memory_saving'])<1e-12,'cal cost replay')
  else:
   req(st[8]['component_failure_count_bounds']==[1,1] and abs(st[8]['accuracy']['lower']-.975)<1e-12 and abs(st[0]['accuracy']['lower']-233/240)<1e-12,'development replay mismatch')
  # Summarize whether failed components have larger structural scores.
  risk={x['episode']:x for x in dt if x['threshold']==8};bucket=[]
  for k in sorted({v['max_cointroduced_images'] for v in feat.values()}):
   es=[e for e,v in feat.items() if v['max_cointroduced_images']==k];bucket.append(dict(max_cointroduced_images=k,components=len(es),all_D_failure_count_bounds=[sum(risk[e]['failure_lower'] for e in es),sum(risk[e]['failure_upper'] for e in es)]))
  allstats[name]=st;alldetail[name]=dt;allfeatures[name]=feat;allrows[name]=rr;buckets[name]=bucket
 out=root/OUT;req(not out.exists(),'Preserve previous preview');out.parent.mkdir(parents=True,exist_ok=True)
 summary=dict(status='step34_selective_compression_preview_complete_method_review_pending',family='Reference if max first-introduced images in any one role message > t; otherwise All-D. t=0 reference, t=8 All-D.',threshold_grid=list(range(9)),source_split_use='Both observed splits are exploratory development evidence for this new family; no prospective calibration or test claim.',risk_event='Any strict mean QA loss versus reference across three budgets; unknown intervals conservative.',thresholds=allstats,structural_score_buckets=buckets,source_manifests=PINS,script_sha256=digest(__file__),**FLAGS)
 with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
  t=Path(tmp)/'out';t.mkdir()
  for k,v in [('summary.json',summary),('features_private.json',allfeatures),('decisions_private.json',allrows),('threshold_component_risks_private.json',alldetail)]:(t/k).write_bytes(canon(v))
  (t/'manifest.json').write_bytes(canon({f.name:digest(f) for f in sorted(t.iterdir())}));t.rename(out)
 print(json.dumps(summary|{'preview_manifest_sha256':digest(out/'manifest.json')},ensure_ascii=False,indent=2))

def self_test(q):
 h=[dict(parts=[dict(type='image',path='A'),dict(type='text',text='unread'),dict(type='image',path='B')]),dict(parts=[dict(type='image',path='A'),dict(type='image',path='C')])];f=features(h,['A','B','C']);req(f['max_cointroduced_images']==2 and f['cointroduced_pairs']==1 and f['multi_introduction_images']==2,'first-introduction test');h[0]['parts'][1]['text']='changed text';eq(features(h,['A','B','C']),f,'text content used')
 rows=[];res={};feat={}
 for i,k in enumerate([1,2,3]):
  e=f'E{i}';feat[e]={'max_cointroduced_images':k}
  for b in range(1,4):
   r=[f'{e}R{b}_{j}' for j in range(4)];d=[f'{e}D{j}' for j in range(4)];res.update({g:{'interval':[1,1]} for g in r+d});rows.append(dict(episode=e,budget_index=b,reference_groups=r,all_D_groups=d,reference_bytes=100,all_D_bytes=10))
  if k==2:res[d[0]]={'interval':[0,0]}
  if k==3:res[d[0]]={'interval':[0,1]}
 st,_=evaluate(q,rows,res,feat);req(st[0]['component_failure_count_bounds']==[0,0] and st[1]['all_D_components']==1 and st[1]['component_failure_count_bounds']==[0,0] and st[2]['component_failure_count_bounds']==[1,1] and st[8]['component_failure_count_bounds']==[1,2],'risk gate test')
 req(st[8]['relative_memory_saving']==.9,'all D cost');res[rows[0]['reference_groups'][0]]={'interval':[0,1]};z,_=aggregate(q,rows,res,feat,0);req(z['component_failure_count_bounds']==[0,0] and z['gap_vs_reference']['lower']==z['gap_vs_reference']['upper']==0,'reference unknown cancellation')
 print(json.dumps(dict(status='step34_selective_compression_self_test_passed',first_introduction_not_repeat=True,text_content_independent=True,nested_cost_and_risk=True,unknown_conservative=True,reference_cancellation=True,**FLAGS),indent=2))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','preview']);p.add_argument('--root',type=Path,default=Path.cwd());x=p.parse_args();root=x.root.resolve();s,q,a,ms=load(root,x.action=='self-test')
 if x.action=='self-test':self_test(q)
 else:preview(root,s,q,a,ms)
if __name__=='__main__':main()
