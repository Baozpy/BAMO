"""Train-only structured reward audit and grouped LOSO utility learning.
Fixed labels apply only to the exact reviewed expansion archive. No model calls.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import numpy as np

HASHES = {
    'expansion_zip': '82f4141de375d2a0a9cb34167d22fbde443f6bb7dcd066b60b224149ca6e8b62',
    'audit_zip': 'ce636c26a3a5fc08756213ffbf06a0a0ebf634655fb09cffc4d2a00d3c359176',
    'pilot_audit_zip': '3b84db1ce1d4478a34848592388ae9a8f7e030b860203468bc411a565aba1464',
    'prepared_zip': 'f40ed697ae1b606a45b164683c949a1668a07c82e84067e5097c9c736934d05c',
    'source_zip': '7d36f88f89c31ced95e95ed9c2782ff68e66171d3786244e6d7accf2abafb8cb',
    'pilot_zip': '86dc56477c8875635c325c565706168c285cc38235ac327162f639d17b2773fc',
}
ROOT = 'results/memgallery/structured_text_expansion/'
PILOT = 'results/memgallery/structured_pilot/'
SOURCE = 'results/memgallery/expansion_reward/'
MASKS = ['000','010','011','100','101','110']
# Full, partial, incorrect. VS requires exact ID set and a committed answer.
LABELS = {
    ('Baking',99): [0,.5,.5,.5,.5,.5],
    ('Baking',100): [0,.5,.5,.5,.5,.5],
    ('Baking',101): [0,0,1,0,1,0],
    ('Baking',102): [0,1,1,1,1,1],
    ('Nature',69): [0,.5,.5,1,1,1],
    ('Nature',70): [0,0,0,0,0,0],
    ('Nature',71): [0,0,1,0,1,0],
    ('Nature',72): [0,0,1,0,0,0],
    ('Python',44): [0,0,0,1,1,1],
    ('Python',45): [0,0,0,1,1,1],
    ('Python',46): [0,0,0,1,1,1],
    ('Python',47): [0,0,1,0,0,1],
    ('Python',61): [0,0,1,0,1,0],
    ('Python',63): [0,0,1,0,1,0],
}
ALPHA = .1
LEARNED = ['unary','pairwise_tt','cross_modal','baseline_residual']

def sha(b): return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not x: raise ValueError(m)
def rows(z,n): return list(csv.DictReader(io.StringIO(z.read(n).decode())))
def save(p,rs):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def flag(r): return str(r['flagged']).lower()=='true'
def score_note(r,s):
    q=int(r['query_id'][-4:]); e=r['episode_id'].split('_')[0]; t=r['allocation'][:3]
    if s==.5:
        if e=='Baking': return 'Relevant items or preparation stages but incomplete reference list or sequence'
        return 'Competition and scale mentioned; mobile payments and explicit dense logistics missing'
    if e=='Python' and q==44 and t=='110': return 'Correct activity and location despite caveat about name'
    if e=='Python' and q==47 and t=='010': return 'Explicit insufficiency; four IDs in explanation are not a committed numeric answer'
    return 'Reference content matched' if s==1 else 'Incorrect, incomplete exact ID set, or explicit abstention'

def verify_records(z,root,expected):
    cfg=json.loads(z.read(root+'config.json')); plan=json.loads(z.read(root+'decision_plan.json'))
    pred=rows(z,root+'text/predictions.csv');rev={r['review_id']:r for r in rows(z,root+'text/review_blind.csv')}
    ids={n.rsplit('/',1)[1][:-5] for n in z.namelist() if '/cache/' in n and n.endswith('.json')}
    check(len(pred)==len(ids)==len(rev)==expected and ids==set(rev)=={r['case_id'] for r in pred},'Inventory mismatch')
    check(cfg['split']=='train' and not cfg['simulation'],'Not real train data')
    check(not any('/failed/' in n and n.endswith('.json') for n in z.namelist()),'Failed records present')
    cache={}
    for r in pred:
        k=r['case_id']; c=json.loads(z.read(root+'cache/'+k+'.json')); m=c['meta']; raw=c['raw_response']; cache[k]=c
        check(c['answer']==r['answer']==rev[k]['candidate_answer']==raw['message']['content'].strip(),'Answer mismatch')
        check(raw['done_reason']=='stop' and raw['prompt_eval_count']>0 and raw['eval_count']>0 and raw['prompt_eval_count']+raw['eval_count']<8192,'Invalid response')
        for f,v in m.items(): check((json.loads(r[f])==v if f=='image_hashes' else str(v)==r[f]),'Metadata mismatch '+f)
        check(m['prompt_sha256']==cfg['case_hashes'][k] and m['image_hashes']==cfg['image_hashes'][k],'Hash mismatch')
        check((r['source_case_id'] or None)==c['source_case_id']==cfg['reused_source_ids'].get(k),'Import mismatch')
        check(float(r['seconds'])==c['seconds'] and int(r['prompt_tokens'])==raw['prompt_eval_count'] and int(r['generated_tokens'])==raw['eval_count'],'Timing/token mismatch')
    return cfg,plan,pred,cache

def load(args):
    for key,h in HASHES.items(): check(sha(getattr(args,key).read_bytes())==h,'Locked input differs: '+key)
    with ZipFile(args.expansion_zip) as z, ZipFile(args.audit_zip) as az, ZipFile(args.pilot_audit_zip) as pz, ZipFile(args.source_zip) as sz, ZipFile(args.pilot_zip) as p, ZipFile(args.prepared_zip) as oz:
        for f in (z,az,pz,sz,p,oz): check(f.testzip() is None and len(f.namelist())==len(set(f.namelist())),'Bad zip')
        cfg,dp,pred,cache=verify_records(z,ROOT,256)
        pc,pd,pp,pca=verify_records(p,PILOT,296)
        old={r['case_id']:r for r in rows(az,'scored_predictions.csv')}; pilot={r['case_id']:r for r in rows(pz,'scored_predictions.csv')}
        check(len(old)==372 and len(pilot)==296,'Wrong score inventory')
        scored=[]
        for r in pred:
            k=r['case_id']; sid=r['source_case_id']; c=cache[k]
            if sid:
                prior=json.loads(sz.read(SOURCE+'cache/'+sid+'.json')); o=old[sid]
                check(all(prior[f]==c[f] for f in ('raw_response','answer','seconds')),'Import changed')
                check(o['answer_sha256']==sha(r['answer'].encode()) and o['query_id']==r['query_id'] and o['memory_bytes']==r['memory_bytes'] and o['prompt_sha256']==r['prompt_sha256'],'Prior score binding differs')
                s=float(o['score']); note=o['review_note']
            else:
                t,v=r['allocation'].split(':');check(set(v)=={'D'},'Unexpected new visual allocation');s=LABELS[(r['episode_id'].split('_')[0],int(r['query_id'][-4:]))][MASKS.index(t)];note=score_note(r,s)
            scored.append(dict(r,score=s,review_note=note,flagged=r['query_id'] in cfg['flagged_query_ids'],answer_sha256=sha(r['answer'].encode())))
        check(sum(not r['source_case_id'] for r in scored)==84,'New count mismatch')
        for r in pp:
            o=pilot[r['case_id']];check(o['answer_sha256']==sha(r['answer'].encode()) and all(o[f]==r[f] for f in ('answer','query_id','allocation','memory_bytes','prompt_sha256')),'Pilot score mismatch')
            scored.append(dict(r,score=float(o['score']),review_note=o['review_note'],flagged=flag(o),answer_sha256=o['answer_sha256']))
        obs={r['episode_id']:r for r in json.loads(oz.read('results/memgallery/prepared/train/observations.json'))}
    bank={}
    for config,plan in ((pc,pd),(cfg,dp)):
        for ep in config['plan']:
            e=ep['episode_id']; aa={r['allocation']:r for r in ep['allocations'] if r['phase']=='text'}
            bp=[r for r in plan if r['episode_id']==e and r['phase']=='text'];check(set(aa)=={r['allocation'] for r in scored if r['episode_id']==e},'Allocation mismatch')
            reward={a:[r for r in scored if r['episode_id']==e and r['allocation']==a] for a in aa}
            check(all({r['query_id'] for r in rs}==set(ep['queries']) and len(rs)==len(ep['queries']) for rs in reward.values()),'Query inventory mismatch')
            for b in bp:
                check(set(b['feasible'])=={a for a,r in aa.items() if r['memory_bytes']<=b['budget']},'Feasible inventory mismatch');check(set(b['choices'].values())<=set(b['feasible']),'Infeasible baseline')
            bank[e]=dict(meta=aa,plan=bp,reward=reward,obs=obs[e],block_rounds=ep['block_rounds'],block_bytes=ep['block_bytes'])
    check(len(scored)==552 and len(bank)==len({v['obs']['scenario'] for v in bank.values()})==5 and sum(len(v['meta']) for v in bank.values())==92,'Unexpected merged inventory')
    return scored,bank

def features(ep):
    # Only historic text and image metadata, no future QA or clue rounds.
    o=ep['obs']; hist={r['round']:r for r in o['history']}; blocks=ep['block_rounds']; lens=np.array(ep['block_bytes'],float); n=len(o['memories']); full=lens.sum()
    tokens=[set(re.findall(r'\b\w+\b',' '.join(hist[r]['user']+' '+hist[r]['assistant'] for r in b).lower())) for b in blocks]
    total=set.union(*tokens); vocab=max(1,len(total)); unique=[len(t-set.union(*(tokens[j] for j in range(3) if j!=i)))/vocab for i,t in enumerate(tokens)]
    usr=np.array([sum(len(hist[r]['user'].encode()) for r in b) for b in blocks])/full
    refs=np.array([[len(set(m['rounds'])&set(b)) for m in o['memories']] for b in blocks],float); refs/=np.maximum(1,refs.sum(axis=0))
    ix={r:i for i,r in enumerate(hist)}; ages=np.array([max(ix[r] for r in m['rounds'])/max(len(hist)-1,1) for m in o['memories']]);
    visual_cost=np.array([ep['meta']['111:'+'D'*i+'L'+'D'*(n-i-1)]['image_bytes'] for i in range(n)],float); visual_cost/=visual_cost.sum()
    bm=np.column_stack([lens/full,np.array([len(t)/vocab for t in tokens]),unique,usr,refs.sum(axis=1)/n])
    out={}
    for a in ep['meta']:
        t,v=a.split(':'); x=np.array([int(k) for k in t]); y=np.array([int(k=='L') for k in v]); frac=y.mean()
        u=np.r_[1,x,x@bm,frac,y@ages/n,y@visual_cost,y@refs[0]/n,y@refs[1]/n]
        pair=[]
        for i,j in combinations(range(3),2): pair += [x[i]*x[j],x[i]*x[j]*len(tokens[i]&tokens[j])/vocab]
        tt=np.r_[u,pair]; cross=np.r_[tt,x*frac,x*(refs@y/n),float(y.all())]
        out[a]={'unary':u,'pairwise_tt':tt,'cross_modal':cross,'baseline_residual':cross}
    return out

def fit(x,y,w,alpha=ALPHA,intercept=True):
    X=np.asarray(x,float); Y=np.asarray(y,float); W=np.asarray(w,float);W/=W.sum(); reg=np.eye(X.shape[1])*alpha
    if intercept:reg[0,0]=0
    return np.linalg.solve(X.T@(W[:,None]*X)+reg,X.T@(W*Y))
def utilities(ep,exclude):
    return {a:mean(float(r['score']) for r in rs if not(exclude and flag(r))) for a,rs in ep['reward'].items()}
def model_fit(source,exclude,kind):
    x=[];y=[];w=[]
    for ep in source:
        fs=features(ep);u=utilities(ep,exclude)
        if kind!='baseline_residual':
            for a in u: x.append(fs[a][kind]); y.append(u[a]); w.append(1/len(u))
        else:
            bs=[b for b in ep['plan'] if len(b['feasible'])>1]
            for b in bs:
                base=b['choices']['text_first_lexical_coverage']; alt=[a for a in b['feasible'] if a!=base]
                for a in alt: x.append(fs[a][kind]-fs[base][kind]); y.append(u[a]-u[base]);w.append(1/(len(bs)*len(alt)))
    return fit(x,y,w,intercept=kind!='baseline_residual')
def policy(meta,plan,fs,weights):
    # Pure decision function; deliberately has no reward or evaluation-query argument.
    out=[]
    for b in plan:
        f=b['feasible']; choices=dict(b['choices']); base=choices['text_first_lexical_coverage']
        # Diagnostic additional heuristic: prioritize earliest blocks, then image recency.
        choices['early_first']=max(f,key=lambda a:(a.split(':')[0],a.count('L'),a.split(':')[1][::-1],-meta[a]['memory_bytes'],a))
        for k,beta in weights.items():
            pred={a:float(fs[a][k]@beta) for a in f}; best=max(pred.values());ties=[a for a in f if best-pred[a]<=1e-12]
            choices[k]=base if k=='baseline_residual' and base in ties else min(ties,key=lambda a:(meta[a]['memory_bytes'],a))
        # Post-hoc diagnostic only: the budget rule was motivated by development results.
        choices['diagnostic_low_unary_high_lexical']=choices['unary'] if b['budget']<max(m['text_bytes'] for m in meta.values()) else base
        out.append((b,choices))
    return out

def run(bank,exclude):
    decisions=[]; eps=[]; masks=[]; predictions=[]; coef=[]
    for e,ep in sorted(bank.items()):
        src=[v for k,v in bank.items() if v['obs']['scenario']!=ep['obs']['scenario']];check(len(src)==4,'Fold isolation failed')
        fs=features(ep); weights={k:model_fit(src,exclude,k) for k in LEARNED}
        choices=policy(ep['meta'],ep['plan'],fs,weights); u=utilities(ep,exclude);full=max(m['text_bytes'] for m in ep['meta'].values()); high=max(m['memory_bytes'] for m in ep['meta'].values())
        for k,w in weights.items():coef.append(dict(episode_id=e,method=k,coefficients=json.dumps(w.tolist())))
        for a,m in ep['meta'].items():
            if m['image_bytes']==0:masks.append(dict(episode_id=e,allocation=a,cost=m['memory_bytes'],utility=u[a]))
            for k in LEARNED[:-1]:predictions.append(dict(episode_id=e,method=k,allocation=a,prediction=float(np.clip(fs[a][k]@weights[k],0,1)),utility=u[a]))
        for b,cs in choices:
            f=b['feasible'];oracle=max(u[a] for a in f);legacy=max(u[a] for a in f if a[:3] in ('001','111') or a== '000:'+'D'*len(a.split(':')[1]));
            for k,a in cs.items():decisions.append(dict(episode_id=e,method=k,budget=b['budget'],n_feasible=len(f),low=b['budget']<full,allocation=a,utility=u[a],oracle=oracle,legacy_oracle=legacy,regret=oracle-u[a]))
        for k in choices[0][1]:
            d=[r for r in decisions if r['episode_id']==e and r['method']==k];d.sort(key=lambda r:r['budget']); non=[r for r in d if r['n_feasible']>1];lo=[r for r in non if r['low']];
            integ=lambda field:sum((b['budget']-a['budget'])*a[field] for a,b in zip(d,d[1:]))/high
            low_integral=sum(max(0,min(full,b['budget'])-a['budget'])*a['regret'] for a,b in zip(d,d[1:]))/full
            high_integral=sum(max(0,b['budget']-max(full,a['budget']))*a['regret'] for a,b in zip(d,d[1:]))/(high-full)
            eps.append(dict(episode_id=e,method=k,budgets=len(non),low_budgets=len(lo),regret=mean(r['regret'] for r in non),low_regret=mean(r['regret'] for r in lo),byte_weighted_regret=integ('regret'),low_byte_weighted_regret=low_integral,high_byte_weighted_regret=high_integral,utility=mean(r['utility'] for r in non),oracle_gain=mean(r['oracle']-r['legacy_oracle'] for r in non),low_oracle_gain=mean(r['oracle']-r['legacy_oracle'] for r in lo),byte_oracle_gain=integ('oracle')-integ('legacy_oracle')))
    summary=[]
    for k in sorted({r['method'] for r in eps}):
        rr=[r for r in eps if r['method']==k];summary.append(dict(method=k,**{f:mean(r[f] for r in rr) for f in rr[0] if f not in ('episode_id','method')}))
    ix={(r['episode_id'],r['budget'],r['method']):r for r in decisions}; paired=[]
    for kind in LEARNED+['diagnostic_low_unary_high_lexical']:
        for scope in ('all_nontrivial','low_nontrivial'):
            rs=[r for r in decisions if r['method']==kind and r['n_feasible']>1 and (scope=='all_nontrivial' or r['low'])]
            base=[ix[(r['episode_id'],r['budget'],'text_first_lexical_coverage')] for r in rs]; delta=[r['utility']-b['utility'] for r,b in zip(rs,base)]
            paired.append(dict(method=kind,scope=scope,budgets=len(rs),win=sum(x>1e-12 for x in delta),tie=sum(abs(x)<=1e-12 for x in delta),loss=sum(x< -1e-12 for x in delta),changed=sum(r['allocation']!=b['allocation'] for r,b in zip(rs,base))))
    return dict(decisions=decisions,episode_summary=eps,summary=summary,text_masks=masks,predictions=predictions,coefficients=coef,paired_comparison=paired)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in HASHES:p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();scored,bank=load(a);a.output.mkdir(parents=True,exist_ok=True);save(a.output/'scored_predictions.csv',scored)
    new=[r for r in scored if r['episode_id'].split('_')[0] in ('Baking','Nature','Python') and not r['source_case_id']]
    check(len(new)==84,'Wrong expansion count')
    save(a.output/'new_score_key.csv',[dict(case_id=r['case_id'],episode_id=r['episode_id'],query_id=r['query_id'],allocation=r['allocation'],score=r['score'],review_note=r['review_note'],answer_sha256=r['answer_sha256']) for r in new])
    stats=dict(total=552,allocations=92,episodes=5,new=84,imported_expansion=172,new_score_counts=dict(Counter(r['score'] for r in new)),new_seconds=sum(float(r['seconds']) for r in new),new_prompt_tokens=sum(int(r['prompt_tokens']) for r in new),new_generated_tokens=sum(int(r['generated_tokens']) for r in new))
    (a.output/'config.json').write_text(json.dumps(dict(input_hashes=HASHES,alpha=ALPHA,protocol='five-scenario development LOSO; no held-out query or reward features; fixed sparse text-stage allocations; equal episode weights',stats=stats,notes='Baseline residual uses pairwise differences against lexical coverage at each source budget; no safety guarantee; early_first and low-unary/high-lexical added as development diagnostics; latter is post-hoc; raw scores for decisions, clipped scores for predictive MSE; byte-weighted integral over [0,full memory cost]'),indent=2)+'\n')
    print(json.dumps(stats))
    for name,exclude in [('all',False),('exclude_flagged',True)]:
        d=a.output/name;d.mkdir(exist_ok=True);res=run(bank,exclude)
        for k,rs in res.items():save(d/(k+'.csv'),rs)
        print(name)
        for r in sorted(res['summary'],key=lambda x:x['regret']):print(f"{r['method']:29s} regret={r['regret']:.6f} low={r['low_regret']:.6f} byte={r['byte_weighted_regret']:.6f}")
    # Perturb every held-out episode independently; prediction inputs are unchanged.
    import copy
    for e,ep in sorted(bank.items()):
        src=[v for k,v in bank.items() if k!=e];w={k:model_fit(src,False,k) for k in LEARNED};before=policy(ep['meta'],ep['plan'],features(ep),w)
        modified=copy.deepcopy(ep)
        for rs in modified['reward'].values():
            for r in rs:r['score']=1-float(r['score']);r['point']='PERTURBED';r['flagged']=not flag(r)
        after=policy(modified['meta'],modified['plan'],features(modified),{k:model_fit(src,False,k) for k in LEARNED});check(before==after,'Target reward leakage')
    print('Five-fold held-out reward/point/flag perturbation passed.')
if __name__=='__main__':main()
