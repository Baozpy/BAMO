"""Answer-bound scoring and budget-matched comparison for the structured train pilot."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT='results/memgallery/structured_pilot/'
JOINT_SHA='71a98f87ece3a90280efa95dc3d502e2a3274480af740b5280192fe9aadf8f2f'
TEXT_SHA='86dc56477c8875635c325c565706168c285cc38235ac327162f639d17b2773fc'
AUDIT_SHA='3b84db1ce1d4478a34848592388ae9a8f7e030b860203468bc411a565aba1464'
# Columns correspond to image indices 1..n; all omitted query/mask entries score zero.
LABELS={
42:{'000':[0,.5,0,0,0],'010':[.5]*5,'100':[.5]*5},
44:{'100':[1]*5},
46:{'000':[1,1,0,1,1],'100':[1]*5},
91:{'100':[.5,.5,.5,0]},
92:{'010':[1,0,0,0],'100':[1,0,0,0]},
93:{'100':[1]*4},
95:{'010':[1]*4},
96:{'000':[0,0,0,1],'010':[0,0,0,1],'100':[0,0,0,1]},
101:{'000':[0,.5,.5,.5]},
102:{'100':[.5]*4},
}

def sha(b):return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not x:raise ValueError(m)
def readcsv(z,n):return list(csv.DictReader(io.StringIO(z.read(n).decode())))
def save(p,r):
    if not r:return
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def score(r):
    i=int(r['query_id'][-4:]);t,v=r['allocation'].split(':');j=v.index('L');s=LABELS.get(i,{}).get(t,[0]*len(v))[j]
    unsupported=(i in (46,101) and t=='000' and s>0)
    if unsupported: note='Reference agreement without sufficient historical evidence; zero in targeted grounding sensitivity'
    elif i==42:note='Partial correct documentary titles' if s else 'No matching titles'
    elif i==91:note='Research, networking and skills present; portfolio missing' if s else 'Wrong category list or abstention'
    elif i==102:note='Accessibility and ASL present; full progress list missing' if s else 'Incorrect or abstention'
    elif i in (45,92,94,96):note='Exact final image ID set' if s else 'Wrong or incomplete ID set, or explicit refusal'
    else:note='Matches reference content' if s else 'Incorrect or explicit abstention'
    return s,note,unsupported

def evaluate(scored,cfg,plan,variant,out):
    group=defaultdict(list)
    for r in scored:
        if variant=='exclude_flagged' and r['flagged']:continue
        val=r['score'] if variant!='targeted_grounding' or not r['unsupported_new'] else 0
        group[r['episode_id'],r['allocation']].append(val)
    alloc=[];frontier=[];dec=[];summ=[];marg=[];nonadd=[]
    for ep in cfg['plan']:
        e=ep['episode_id'];d={r['allocation']:dict(r,utility=mean(group[e,r['allocation']])) for r in ep['allocations']};zero='D'*len(next(iter(d.values()))['visual_mask'])
        for k,r in d.items():
            alloc.append(dict(episode_id=e,**r,queries=len(group[e,k])))
            if not any(w['memory_bytes']<=r['memory_bytes'] and w['utility']>=r['utility'] and (w['memory_bytes']<r['memory_bytes'] or w['utility']>r['utility']) for w in d.values()):frontier.append(dict(episode_id=e,**r))
        u=lambda t,v:d[t+':'+v]['utility']
        for t in ('000','010','100','001','111'):
            for i in range(len(zero)):
                v=zero[:i]+'L'+zero[i+1:];delta=u(t,v)-u(t,zero);ref=u('000',v)-u('000',zero)
                marg.append(dict(episode_id=e,text_mask=t,image_index=i+1,delta=delta,interaction_vs_empty=delta-ref))
        for t in ('001','111'):
            gain=u(t,'L'*len(zero))-u(t,zero);single=sum(u(t,zero[:i]+'L'+zero[i+1:])-u(t,zero) for i in range(len(zero)))
            nonadd.append(dict(episode_id=e,text_mask=t,all_image_gain=gain,sum_singleton_gain=single,residual=gain-single))
        for b in [r for r in plan if r['episode_id']==e and r['phase']=='joint']:
            f=[v for v in d.values() if v['memory_bytes']<=b['budget']];check(set(b['feasible'])=={v['allocation'] for v in f},'Feasible mismatch');o=max(v['utility'] for v in f)
            textstage=max(v['utility'] for v in f if v['phase']=='text');legacy=max(v['utility'] for v in f if v['text_mask'] in ('001','111') or v['allocation']=='000:'+zero);textonly=max(v['utility'] for v in f if not v['image_bytes'])
            row=dict(episode_id=e,budget=b['budget'],n_feasible=len(f),oracle=o,text_stage_oracle=textstage,legacy_oracle=legacy,text_only_oracle=textonly,joint_gain=o-textstage,structured_gain=o-legacy,visual_gain=o-textonly)
            for n,k in b['choices'].items():
                check(k in b['feasible'],'Infeasible choice');row[n+'_allocation']=k;row[n+'_utility']=d[k]['utility'];row[n+'_regret']=o-d[k]['utility']
            dec.append(row)
        ed=[r for r in dec if r['episode_id']==e];valid=[r for r in ed if r['n_feasible']>1];low=[r for r in valid if r['budget']<d['111:'+zero]['memory_bytes']];maximum=ed[-1]['budget'];keys=['joint_gain','structured_gain','visual_gain']+[n+'_regret' for n in b['choices']]
        summary=dict(episode_id=e,allocations=len(d),pareto=sum(r['episode_id']==e for r in frontier),budgets=len(valid),low_budgets=len(low),joint_gain_positive_budgets=sum(r['joint_gain']>1e-12 for r in valid))
        for k in keys:
            summary[k]=mean(r[k] for r in valid);summary['low_'+k]=mean(r[k] for r in low);summary['byte_weighted_'+k]=sum((y['budget']-x['budget'])*x[k] for x,y in zip(ed,ed[1:]))/maximum
        summ.append(summary)
    for n,r in [('allocation_scores',alloc),('pareto_frontier',frontier),('decisions',dec),('episode_summary',summ),('singleton_marginals',marg),('joint_residuals',nonadd)]:save(out/(variant+'_'+n+'.csv'),r)
    return dict(episodes=summ,macro={k:mean(r[k] for r in summ) for k in summ[0] if k!='episode_id'},new_singleton_signs=dict(Counter('positive' if r['delta']>1e-12 else 'negative' if r['delta']<-1e-12 else 'zero' for r in marg if r['text_mask'] in ('000','010','100'))))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reward-zip',type=Path,required=True);p.add_argument('--text-zip',type=Path,required=True);p.add_argument('--text-audit-zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    for f,h in [(a.reward_zip,JOINT_SHA),(a.text_zip,TEXT_SHA),(a.text_audit_zip,AUDIT_SHA)]:check(sha(f.read_bytes())==h,'Reviewed archive SHA differs: '+str(f))
    with ZipFile(a.reward_zip) as z,ZipFile(a.text_zip) as tz,ZipFile(a.text_audit_zip) as az:
        check(all(f.testzip() is None for f in (z,tz,az)),'Corrupt archive')
        for n in ('config.json','decision_plan.json','text/predictions.csv','text/review_blind.csv','text/summary.json'):check(z.read(ROOT+n)==tz.read(ROOT+n),'Previous file changed: '+n)
        cfg=json.loads(z.read(ROOT+'config.json'));plan=json.loads(z.read(ROOT+'decision_plan.json'));check(cfg['split']=='train' and not cfg['simulation'],'Not real train data')
        rows=readcsv(z,ROOT+'joint/predictions.csv');rev={r['review_id']:r for r in readcsv(z,ROOT+'joint/review_blind.csv')};old={r['case_id']:r for r in readcsv(az,'scored_predictions.csv')};cache={n.rsplit('/',1)[1][:-5] for n in z.namelist() if '/cache/' in n and n.endswith('.json')};check(len(rows)==len(rev)==len(cache)==500 and {r['case_id'] for r in rows}==cache==set(rev)==set(cfg['case_hashes']),'Inventory mismatch')
        check(len(old)==296 and set(old)<=cache,'Prior inventory mismatch');check(not any('/failed/' in n and n.endswith('.json') for n in z.namelist()),'Failed cache entries');scored=[]
        for r in rows:
            k=r['case_id'];fn=ROOT+'cache/'+k+'.json';c=json.loads(z.read(fn));raw=c['raw_response'];m=c['meta'];check(c['answer']==r['answer']==rev[k]['candidate_answer']==raw['message']['content'].strip(),'Answer mismatch')
            for f,v in m.items():check(json.loads(r[f])==v if f=='image_hashes' else str(v)==r[f],'Metadata mismatch '+f)
            check(m['prompt_sha256']==cfg['case_hashes'][k] and m['image_hashes']==cfg['image_hashes'][k],'Hash mismatch');check(raw['done_reason']=='stop' and raw['prompt_eval_count']>0 and raw['eval_count']>0 and raw['prompt_eval_count']+raw['eval_count']<8192,'Invalid response');check(float(r['seconds'])==c['seconds'] and int(r['prompt_tokens'])==raw['prompt_eval_count'] and int(r['generated_tokens'])==raw['eval_count'],'Timing/token mismatch');check((r['source_case_id'] or None)==c['source_case_id']==cfg['reused_source_ids'].get(k),'Import mismatch')
            if k in old:
                check(z.read(fn)==tz.read(fn),'Previous cache changed');o=old[k];check(all(r[f]==o[f] for f in r),'Prior prediction mismatch');check(sha(r['answer'].encode())==o['answer_sha256'],'Prior score binding mismatch');s,n,uns=float(o['score']),o['review_note'],False
            else:
                check(r['allocation'].split(':')[0] in ('000','010','100') and r['allocation'].count('L')==1,'Unexpected new allocation');s,n,uns=score(r)
            scored.append(dict(r,score=s,review_note=n,flagged=r['query_id'] in cfg['flagged_query_ids'],answer_sha256=sha(r['answer'].encode()),new_joint=k not in old,unsupported_new=uns))
    a.output.mkdir(parents=True,exist_ok=True);save(a.output/'scored_predictions.csv',scored);new=[r for r in scored if r['new_joint']];check(len(new)==204,'New inventory mismatch');result={v:evaluate(scored,cfg,plan,v,a.output) for v in ('all','exclude_flagged','targeted_grounding')};result['verification']=dict(total=500,prior=296,new=204,new_score_counts=dict(Counter(r['score'] for r in new)),new_seconds=sum(float(r['seconds']) for r in new),new_prompt_tokens=sum(int(r['prompt_tokens']) for r in new),new_generated_tokens=sum(int(r['generated_tokens']) for r in new),unsupported_new=sum(r['unsupported_new'] for r in new),reward_sha256=JOINT_SHA,text_sha256=TEXT_SHA,text_audit_sha256=AUDIT_SHA)
    (a.output/'audit_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
