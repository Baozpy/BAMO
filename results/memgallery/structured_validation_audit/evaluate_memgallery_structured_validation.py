#!/usr/bin/env python3
"""Evaluate fixed structured validation decisions; no fitting or inference.
Manual reference-match labels are bound to the exact reviewed archive.
"""
import argparse,csv,hashlib,io,json
from pathlib import Path
from statistics import mean
from collections import Counter,defaultdict
from zipfile import ZipFile

ROOT='results/memgallery/structured_validation/'
SOURCE='results/memgallery/validation_reward/'
HASHES={'reward_zip':'ce8e1b0be4c3b7b4e3ace1dc5b2cac60ac13ff96f240f03536fa5d232a3431b6','audit_zip':'5489d3bab2153767a0c365c2153734b917619bd1c6939993ec90f8f24c30d054','source_zip':'3b9e9535286b584611d5431c6bb1c30e28cdb497a97a796cf54cab002b040409','design_zip':'b70cb1e5e51a61b91344d6acf29f707a8c16bd40bb50be8c511f4ec16b5b4395'}
MASKS=['000','010','011','100','101','110']
# All entries are ordered by MASKS. Scores reflect the previous reference-based rubric.
LABELS={
 ('Astronomy',28):[0,.5,.5,1,1,1],
 ('Astronomy',29):[0,1,1,0,0,1],
 ('Astronomy',30):[0,0,.5,1,1,1],
 ('Astronomy',31):[0,0,1,0,1,0],
 ('Astronomy',32):[0,0,1,0,1,0],
 ('Fashion',33):[0,0,0,1,1,1],
 ('Fashion',34):[0,0,0,0,0,0],
 ('Fashion',35):[0,.5,.5,.5,.5,.5],
 ('Fashion',38):[0,0,1,0,1,0],
 ('Music',38):[0,.5,1,.5,1,.5],
 ('Music',39):[0,1,1,0,0,1],
 ('Music',40):[0,1,0,0,0,1],
 ('Music',41):[0,.5,1,0,.5,.5],
 ('Parenting',9):[0,0,0,0,0,0],
 ('Parenting',10):[0,0,0,0,0,0],
 ('Parenting',13):[0,0,0,0,0,0],
 ('Parenting',14):[0,0,1,0,1,0],
 ('Parenting',15):[0,0,1,0,1,0],
 ('Parenting',37):[0,.5,.5,.5,.5,.5],
 ('Parenting',38):[0,0,0,.5,.5,.5],
 ('Parenting',39):[0,0,.5,.5,1,.5],
 ('Parenting',40):[0,0,1,0,0,0],
}
BASE='text_first_lexical_coverage'; ADAPT='diagnostic_low_unary_high_lexical'
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
def check(x,m):
 if not x:raise ValueError(m)
def rows(z,n):return list(csv.DictReader(io.StringIO(z.read(n).decode())))
def js(z,n):return json.loads(z.read(n))
def save(p,rs):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def note(r,s):
 e=r['episode_id'].split('_')[0];q=int(r['query_id'][-4:]);m=r['allocation'][:3]
 if s==.5:
  if (e,q)==('Parenting',38):return 'Correct considered material stated, with explicit attribution refusal (prior rubric).'
  if (e,q)==('Parenting',39):return 'One endpoint correct, other missing or incorrect.'
  if (e,q)==('Music',41):return 'One or two correct explicit image-style mappings; incomplete.'
  if (e,q)==('Astronomy',30):return 'Relevant atmospheric examples but incomplete reference mechanism.'
  return 'Correct subset of reference list.'
 return 'Reference content matched.' if s==1 else 'Incorrect, abstention, or incomplete exact image ID set.'
def load(a):
 for k,h in HASHES.items():check(sha(getattr(a,k).read_bytes())==h,'Locked input differs: '+k)
 with ZipFile(a.reward_zip) as z,ZipFile(a.audit_zip) as az,ZipFile(a.source_zip) as sz,ZipFile(a.design_zip) as dz:
  for f in (z,az,sz,dz):check(f.testzip() is None and len(f.namelist())==len(set(f.namelist())),'Bad zip')
  cfg=js(z,ROOT+'config.json');pol=js(z,ROOT+'policy_plan.json');dp=js(z,ROOT+'decision_plan.json');expected=js(dz,'structured_plan.json')
  check(cfg['split']=='validation' and not cfg['simulation'],'Not actual validation data')
  check({k:v for k,v in cfg.items() if k not in ('simulation','url')}==expected,'Configuration differs from design')
  check(pol==js(dz,'policy_plan.json') and sha(canonical(pol))==cfg['policy_plan_sha256'],'Policy changed')
  check(sha(dz.read('structured_model_lock.json'))==cfg['structured_lock_sha256']==pol['model_lock_sha256'],'Model lock differs')
  pred=rows(z,ROOT+'text/predictions.csv');review={r['review_id']:r for r in rows(z,ROOT+'text/review_blind.csv')};ids={n.rsplit('/',1)[1][:-5] for n in z.namelist() if '/cache/' in n and n.endswith('.json')}
  check(len(pred)==len(ids)==len(review)==378 and ids==set(review)=={r['case_id'] for r in pred}==set(cfg['case_hashes']),'Record inventory differs')
  check(not any('/failed/' in n and n.endswith('.json') for n in z.namelist()),'Failed records present')
  old={r['case_id']:r for r in rows(az,'results/scored_predictions.csv')};check(len(old)==246,'Wrong prior score inventory')
  exact=defaultdict(set)
  for r in old.values():exact[r['query_id'],r['answer']].add(float(r['score']))
  scored=[];imported=set();newkeys=set()
  for r in pred:
   k=r['case_id'];c=js(z,ROOT+'cache/'+k+'.json');raw=c['raw_response'];m=c['meta'];v=review[k];sid=r['source_case_id']
   check(c['answer']==r['answer']==v['candidate_answer']==raw['message']['content'].strip(),'Answer mismatch')
   check(raw['done_reason']=='stop' and raw['prompt_eval_count']>0 and raw['eval_count']>0 and raw['prompt_eval_count']+raw['eval_count']<8192,'Invalid response')
   for f,val in m.items():check((json.loads(r[f])==val if f=='image_hashes' else str(val)==r[f]),'Metadata mismatch '+f)
   check(m['prompt_sha256']==cfg['case_hashes'][k] and m['image_hashes']==cfg['image_hashes'][k],'Hash mismatch')
   check((sid or None)==c['source_case_id']==cfg['reused_source_ids'].get(k),'Import mismatch')
   check(float(r['seconds'])==c['seconds'] and int(r['prompt_tokens'])==raw['prompt_eval_count'] and int(r['generated_tokens'])==raw['eval_count'],'Timing/token mismatch')
   flag=r['query_id'] in cfg['flagged_query_ids'];t,vm=r['allocation'].split(':');q=int(r['query_id'][-4:]);e=r['episode_id'].split('_')[0]
   if sid:
    o=old[sid];prior=js(sz,SOURCE+'cache/'+sid+'.json');check(all(prior[f]==c[f] for f in ('raw_response','answer','seconds')),'Prior cache changed')
    check(all(r[f]==o[f] for f in ('answer','query_id','episode_id','prompt_sha256','image_hashes','memory_bytes','point')),'Prior score binding differs')
    check(o['allocation']==('R' if t=='001' else 'F')+':'+vm and (o['preflagged']=='True')==flag,'Prior allocation/flag mismatch')
    s=float(o['score']);f1=float(o['image_set_f1']);n=o['notes'];imported.add(sid)
   else:
    check(set(vm)=={'D'} and t in MASKS,'Unexpected new allocation');key=(e,q,t);check(key not in newkeys,'Duplicate new label');newkeys.add(key)
    s=LABELS[e,q][MASKS.index(t)];f1=s;n=note(r,s)
    if (r['query_id'],r['answer']) in exact:check(s in exact[r['query_id'],r['answer']],'Identical prior answer scored differently')
    if (e,q)==('Parenting',40):f1={'000':0,'010':.5,'011':1,'100':0,'101':.8,'110':.5}[t]
   scored.append(dict(r,score=s,image_set_f1=f1,preflagged=flag,notes=n,answer_sha256=sha(r['answer'].encode()),question=v['question'],reference_answer=v['reference_answer']))
  check(imported==set(old) and len(newkeys)==132,'New/import counts differ')
  check(len(cfg['flagged_query_ids'])==5,'Flag count differs')
  for ep in cfg['plan']:
   e=ep['episode_id'];costs={m['allocation']:m['memory_bytes'] for m in ep['allocations']};rr=[r for r in scored if r['episode_id']==e];check(len(rr)==len(costs)*len(ep['queries']),'Episode inventory differs')
   for alloc,cost in costs.items():
    aa=[r for r in rr if r['allocation']==alloc];check({r['query_id'] for r in aa}==set(ep['queries']) and all(int(r['memory_bytes'])==cost for r in aa),'Allocation inventory differs')
   bp=[b for b in dp if b['episode_id']==e];check(len(bp)==len(set(costs.values())),'Baseline inventory differs')
   for eps in pol['models'].values():
    pe=eps[e];check(pe['costs']==costs and pe['full_text_bytes']==sum(ep['block_bytes']),'Cost mismatch')
    for b in pe['decisions']:
     check(set(b['feasible'])=={k for k,v in costs.items() if v<=b['budget']} and set(b['choices'].values())<=set(b['feasible']),'Infeasible policy')
     check(b['choices'][ADAPT]==b['choices']['unary' if b['budget']<pe['full_text_bytes'] else BASE],'Adaptive rule differs')
     prior=next(x for x in bp if x['budget']==b['budget']);check(all(b['choices'][k]==v for k,v in prior['choices'].items()),'Baseline decision mismatch')
 return cfg,pol,scored

def evaluate(scored,pol,mode,exclude,metric):
 ds=[];eps=[];allocs=[];paired=[];front=[]
 for e,p in sorted(pol['models'][mode].items()):
  rr=[r for r in scored if r['episode_id']==e and not(exclude and r['preflagged'])];u={a:mean(r[metric] for r in rr if r['allocation']==a) for a in p['costs']};full=p['full_text_bytes'];hi=max(p['costs'].values());scenario=p['scenario']
  for a,c in p['costs'].items():
   ar=dict(episode_id=e,scenario=scenario,allocation=a,cost=c,utility=u[a],queries=len({r['query_id'] for r in rr}));allocs.append(ar)
   if not any((d<=c and u[b]>=u[a]-1e-12 and (d<c or u[b]>u[a]+1e-12)) for b,d in p['costs'].items()):front.append(ar)
  for b in p['decisions']:
   f=b['feasible'];oracle=max(u[a] for a in f);legacy=max(u[a] for a in f if a[:3] in ('001','111') or a.startswith('000:'));base=b['choices'][BASE]
   for k,a in b['choices'].items():ds.append(dict(episode_id=e,scenario=scenario,method=k,budget=b['budget'],n_feasible=len(f),low=b['budget']<full,allocation=a,utility=u[a],oracle=oracle,legacy_oracle=legacy,regret=oracle-u[a],delta_vs_lexical=u[a]-u[base],changed_vs_lexical=a!=base))
  for k in p['decisions'][0]['choices']:
   d=sorted([r for r in ds if r['episode_id']==e and r['method']==k],key=lambda x:x['budget']);non=[r for r in d if r['n_feasible']>1];lo=[r for r in non if r['low']]
   integ=lambda field:sum((b['budget']-a['budget'])*a[field] for a,b in zip(d,d[1:]))/hi
   lowint=sum(max(0,min(full,b['budget'])-a['budget'])*a['regret'] for a,b in zip(d,d[1:]))/full
   highint=sum(max(0,b['budget']-max(full,a['budget']))*a['regret'] for a,b in zip(d,d[1:]))/(hi-full)
   eps.append(dict(episode_id=e,scenario=scenario,method=k,budgets=len(non),low_budgets=len(lo),regret=mean(r['regret'] for r in non),low_regret=mean(r['regret'] for r in lo),byte_weighted_regret=integ('regret'),low_byte_weighted_regret=lowint,high_byte_weighted_regret=highint,utility=mean(r['utility'] for r in non),oracle_gain=mean(r['oracle']-r['legacy_oracle'] for r in non),low_oracle_gain=mean(r['oracle']-r['legacy_oracle'] for r in lo),byte_oracle_gain=integ('oracle')-integ('legacy_oracle')))
 summary=[];scenarios=sorted({r['scenario'] for r in eps})
 for k in sorted({r['method'] for r in eps}):
  rr=[r for r in eps if r['method']==k];summary.append(dict(method=k,**{f:mean(mean(r[f] for r in rr if r['scenario']==s) for s in scenarios) for f in rr[0] if f not in ('episode_id','scenario','method','budgets','low_budgets')}))
  for scope in ('all','low'):
   r=[r for r in ds if r['method']==k and r['n_feasible']>1 and (scope=='all' or r['low'])];paired.append(dict(method=k,scope=scope,budgets=len(r),changed=sum(x['changed_vs_lexical'] for x in r),win=sum(x['delta_vs_lexical']>1e-12 for x in r),tie=sum(abs(x['delta_vs_lexical'])<=1e-12 for x in r),loss=sum(x['delta_vs_lexical']< -1e-12 for x in r)))
 return dict(summary=summary,episode_summary=eps,decisions=ds,allocation_scores=allocs,pareto_frontier=front,paired_comparison=paired)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in HASHES:p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args();cfg,pol,scored=load(a);a.output.mkdir(parents=True,exist_ok=True)
 save(a.output/'scored_predictions.csv',scored);new=[r for r in scored if not r['source_case_id']];save(a.output/'new_score_key.csv',[{k:r[k] for k in ('case_id','episode_id','query_id','allocation','question','reference_answer','answer','score','image_set_f1','preflagged','notes','answer_sha256')} for r in new]);stats=dict(total=len(scored),imported=len(scored)-len(new),new=len(new),new_score_counts=dict(Counter(r['score'] for r in new)),new_seconds=sum(float(r['seconds']) for r in new),new_prompt_tokens=sum(int(r['prompt_tokens']) for r in new),new_generated_tokens=sum(int(r['generated_tokens']) for r in new));print(json.dumps(stats))
 (a.output/'config.json').write_text(json.dumps(dict(input_hashes=HASHES,stats=stats,aggregation='equal scenarios, equal sessions within scenario, nontrivial budgets; byte integral over zero to full memory cost',primary='byte_weighted_regret; fixed adaptive versus lexical',scoring='AI-assisted reference matching; old scores reused verbatim; partial lists and incomplete committed mappings score 0.5; explicit refusals zero except prior rubric for considered material and correct subanswers; exact committed VS set; F1 sensitivity'),indent=2)+'\n')
 for name,mode,exclude,metric in [('all','all',False,'score'),('exclude_flagged','exclude_flagged',True,'score'),('fixed_primary_exclude_flagged','all',True,'score'),('image_set_f1','all',False,'image_set_f1')]:
  d=a.output/name;d.mkdir(exist_ok=True);res=evaluate(scored,pol,mode,exclude,metric)
  for k,rs in res.items():save(d/(k+'.csv'),rs)
  print(name)
  for r in sorted(res['summary'],key=lambda x:x['byte_weighted_regret']):print(f"{r['method']:35s} regret={r['regret']:.6f} low={r['low_regret']:.6f} byte={r['byte_weighted_regret']:.6f}")
 print('Saved:',a.output)
if __name__=='__main__':main()
