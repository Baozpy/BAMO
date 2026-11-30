"""Reproduce the train-only structured text audit with fixed, answer-bound labels."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

REWARD_SHA = '86dc56477c8875635c325c565706168c285cc38235ac327162f639d17b2773fc'
AUDIT_SHA = 'ce636c26a3a5fc08756213ffbf06a0a0ebf634655fb09cffc4d2a00d3c359176'
ROOT = 'results/memgallery/structured_pilot/'
MASKS = ['000','010','011','100','101','110']
# Full / partial / incorrect, with exact-set matching for VS.
LABELS = {
    42: [0,.5,.5,.5,1,.5], 44:[0,0,0,1,1,1],
    45: [0,0,0,0,0,0], 46:[0,0,0,1,1,1],
    91:[0,0,1,0,1,0], 92:[0,0,0,0,0,0],
    93:[0,0,0,1,1,1], 94:[0,0,0,0,0,0],
    95:[0,1,1,0,0,1], 96:[0,0,1,0,0,0],
    97:[0,0,1,0,1,0], 98:[0,0,1,0,1,0],
    99:[0,0,1,0,1,0], 100:[0,0,1,0,1,0],
    101:[0,0,1,0,1,0], 102:[0,0,1,.5,1,0],
}

def sha(b): return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not x: raise ValueError(m)
def readcsv(z,n): return list(csv.DictReader(io.StringIO(z.read(n).decode())))
def savecsv(p, rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def note(i,t,s):
    if i==42: return {'000':'Abstention','010':'One of four titles','011':'Three of four titles','100':'Two of four titles','101':'All four titles','110':'Two of four titles'}[t]
    if i==45: return 'Exact set not matched; abstention or incomplete set'
    if i in (92,94): return 'Explicit refusal; contextual ID alone is not a final identification'
    if i==96: return 'Exact ID' if s else 'Abstention, including refusal despite contextual ID'
    if i==102 and s==.5: return 'Accessibility and ASL present; research interests/prototypes not fully enumerated'
    return 'Matches reference content' if s==1 else 'Incorrect or explicit abstention'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reward-zip',type=Path,required=True)
    p.add_argument('--audit-zip',type=Path,required=True)
    p.add_argument('--source-zip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); check(sha(a.reward_zip.read_bytes())==REWARD_SHA,'Reward archive differs from reviewed answers');check(sha(a.audit_zip.read_bytes())==AUDIT_SHA,'Prior scoring archive differs')
    with ZipFile(a.reward_zip) as z, ZipFile(a.audit_zip) as az, ZipFile(a.source_zip) as sz:
        check(z.testzip() is None and az.testzip() is None and sz.testzip() is None,'Corrupt zip')
        cfg=json.loads(z.read(ROOT+'config.json')); plan=json.loads(z.read(ROOT+'decision_plan.json'))
        check(not cfg['simulation'] and cfg['split']=='train','Not real train data'); check(sha(a.source_zip.read_bytes())==cfg['source_zip_sha256'],'Source archive differs')
        rows=readcsv(z,ROOT+'text/predictions.csv'); reviews={r['review_id']:r for r in readcsv(z,ROOT+'text/review_blind.csv')}; old={r['case_id']:r for r in readcsv(az,'scored_predictions.csv')}
        caches={n.rsplit('/',1)[1][:-5] for n in z.namelist() if '/cache/' in n and n.endswith('.json')}
        check(len(rows)==len(reviews)==len(caches)==296 and {r['case_id'] for r in rows}==caches==set(reviews),'Inventory mismatch')
        imported=new=0; scored=[]
        for r in rows:
            k=r['case_id']; c=json.loads(z.read(ROOT+'cache/'+k+'.json')); m=c['meta']; raw=c['raw_response']; rev=reviews[k]
            check(c['answer']==r['answer']==rev['candidate_answer']==raw['message']['content'].strip(),'Answer mismatch')
            check(raw['done_reason']=='stop' and raw['prompt_eval_count']>0 and raw['eval_count']>0 and raw['prompt_eval_count']+raw['eval_count']<8192,'Invalid response')
            for field,value in m.items():
                check((json.loads(r[field])==value if field=='image_hashes' else str(value)==r[field]),'Metadata mismatch '+field)
            check(m['prompt_sha256']==cfg['case_hashes'][k] and m['image_hashes']==cfg['image_hashes'][k],'Hash mismatch')
            check(float(r['seconds'])==c['seconds'] and int(r['prompt_tokens'])==raw['prompt_eval_count'] and int(r['generated_tokens'])==raw['eval_count'],'Timing/token mismatch')
            sid=r['source_case_id']; check((sid or None)==c['source_case_id']==cfg['reused_source_ids'].get(k),'Import identity mismatch')
            if sid:
                prior=json.loads(sz.read('results/memgallery/expansion_reward/cache/'+sid+'.json')); o=old[sid]
                check(prior['raw_response']==raw and prior['answer']==r['answer']==o['answer'] and prior['seconds']==c['seconds'],'Imported answer differs')
                check(o['answer_sha256']==sha(r['answer'].encode()) and o['query_id']==r['query_id'] and o['memory_bytes']==r['memory_bytes'] and o['prompt_sha256']==r['prompt_sha256'],'Prior score binding differs')
                score=float(o['score']);notes=o['review_note']; imported+=1
            else:
                t,v=r['allocation'].split(':'); check(set(v)=={'D'},'Unexpected new visual allocation'); i=int(r['query_id'][-4:]);score=LABELS[i][MASKS.index(t)]; notes=note(i,t,score);new+=1
            scored.append(dict(r,score=score,review_note=notes,flagged=r['query_id'] in cfg['flagged_query_ids'],answer_sha256=sha(r['answer'].encode())))
        check((imported,new)==(200,96),'Unexpected import/new counts')
        check(not any('/failed/' in n and n.endswith('.json') for n in z.namelist()),'Failed records present')
    a.output.mkdir(parents=True,exist_ok=True); savecsv(a.output/'scored_predictions.csv',scored)
    result={}
    for variant in ('all','exclude_flagged'):
        data=[r for r in scored if variant=='all' or not r['flagged']];group=defaultdict(list)
        for r in data: group[(r['episode_id'],r['allocation'])].append(float(r['score']))
        alloc=[]; dec=[]; frontier=[]; episode=[]; text=[]
        for ep in cfg['plan']:
            e=ep['episode_id']; aa=[r for r in ep['allocations'] if r['phase']=='text']; d={r['allocation']:dict(r,utility=mean(group[e,r['allocation']])) for r in aa}
            for k,v in d.items():
                alloc.append(dict(episode_id=e,**v,queries=len(group[e,k])))
                if not any(w['memory_bytes']<=v['memory_bytes'] and w['utility']>=v['utility'] and (w['memory_bytes']<v['memory_bytes'] or w['utility']>v['utility']) for w in d.values()):frontier.append(dict(episode_id=e,**v))
                if v['image_bytes']==0: text.append(dict(episode_id=e,allocation=k,memory_bytes=v['memory_bytes'],utility=v['utility']))
            for b in [r for r in plan if r['episode_id']==e and r['phase']=='text']:
                feasible=[v for v in d.values() if v['memory_bytes']<=b['budget']]; check(set(b['feasible'])=={v['allocation'] for v in feasible},'Feasible mismatch')
                oracle=max(v['utility'] for v in feasible); legacy=max(v['utility'] for v in feasible if v['text_mask'] in ('001','111') or (v['text_mask']=='000' and v['image_bytes']==0))
                row=dict(episode_id=e,budget=b['budget'],n_feasible=len(feasible),oracle=oracle,legacy_oracle=legacy,oracle_gain=oracle-legacy)
                for name,k in b['choices'].items():
                    check(k in b['feasible'],'Infeasible policy');row[name+'_allocation']=k;row[name+'_regret']=oracle-d[k]['utility'];row[name+'_utility']=d[k]['utility']
                dec.append(row)
            ed=[r for r in dec if r['episode_id']==e and r['n_feasible']>1]; low=[r for r in ed if r['budget']<max(v['text_bytes'] for v in d.values())];full=max(v['memory_bytes'] for v in d.values()); bounds=[r for r in dec if r['episode_id']==e]
            summary=dict(episode_id=e,budgets=len(ed),low_budgets=len(low),oracle_gain=mean(r['oracle_gain'] for r in ed),low_oracle_gain=mean(r['oracle_gain'] for r in low),oracle_gain_byte_weighted=sum((y['budget']-x['budget'])*x['oracle_gain'] for x,y in zip(bounds,bounds[1:]))/full)
            for name in b['choices']:
                summary[name+'_regret']=mean(r[name+'_regret'] for r in ed);summary[name+'_low_regret']=mean(r[name+'_regret'] for r in low);summary[name+'_byte_weighted_regret']=sum((y['budget']-x['budget'])*x[name+'_regret'] for x,y in zip(bounds,bounds[1:]))/full
            episode.append(summary)
        for name,rr in [('allocation_scores',alloc),('decisions',dec),('pareto_frontier',frontier),('episode_summary',episode),('text_masks',text)]:savecsv(a.output/(variant+'_'+name+'.csv'),rr)
        result[variant]=dict(episodes=episode,macro={k:mean(r[k] for r in episode) for k in episode[0] if k!='episode_id'})
    newrows=[r for r in scored if not r['source_case_id']]; result['verification']=dict(total=296,imported=200,new=96,new_score_counts=dict(Counter(r['score'] for r in newrows)),new_seconds=sum(float(r['seconds']) for r in newrows),new_prompt_tokens=sum(int(r['prompt_tokens']) for r in newrows),new_generated_tokens=sum(int(r['generated_tokens']) for r in newrows),reward_sha256=REWARD_SHA,previous_audit_sha256=AUDIT_SHA,source_sha256=cfg['source_zip_sha256'])
    (a.output/'audit_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
