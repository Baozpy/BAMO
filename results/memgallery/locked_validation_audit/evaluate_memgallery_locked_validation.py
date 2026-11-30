#!/usr/bin/env python3
"""Evaluate the fixed validation decision plan without model fitting. Uses a fixed AI-assisted score key."""
import argparse, csv, io, json, hashlib, zipfile, statistics
from pathlib import Path
from collections import defaultdict, Counter
mean=statistics.mean
EXPECTED_ZIP='3b9e9535286b584611d5431c6bb1c30e28cdb497a97a796cf54cab002b040409'
ROOT='results/memgallery/validation_reward/'
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
def rows(z,name):return list(csv.DictReader(io.StringIO(z.read(ROOT+name).decode())))
def write(path,rs):
    if not rs:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def macro(rs,key):
    ep=defaultdict(list); sc={}
    for r in rs:ep[r['episode_id']].append(r[key]);sc[r['episode_id']]=r['scenario']
    groups=defaultdict(list)
    for e,v in ep.items():groups[sc[e]].append(mean(v))
    return mean(mean(v) for v in groups.values())
def run(a):
    digest=sha(a.reward_zip.read_bytes()); assert digest==EXPECTED_ZIP,'Reward archive differs from scored archive'
    with a.score_key.open(encoding='utf-8') as f:ks=list(csv.DictReader(f))
    key={(r['query_id'],r['answer_sha256']):r for r in ks};assert len(key)==len(ks)
    with zipfile.ZipFile(a.reward_zip) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        cfg=json.loads(z.read(ROOT+'config.json'));dp=json.loads(z.read(ROOT+'decision_plan.json'))
        assert not cfg['simulation'] and cfg['split']=='validation' and dp['model_lock_sha256']==cfg['model_lock_sha256']
        assert sha(canonical(dp))==cfg['decision_plan_sha256'],'Decision plan hash mismatch'
        preds=rows(z,'singletons/predictions.csv');bl=rows(z,'singletons/review_blind.csv');ep=rows(z,'endpoints/predictions.csv'); pmap={r['case_id']:r for r in preds};bmap={r['review_id']:r for r in bl}
        assert len(preds)==len(pmap)==len(bl)==len(bmap)==246 and len(ep)==88 and all(pmap[r['case_id']]==r for r in ep)
        assert set(pmap)==set(bmap)==set(cfg['case_hashes'])==set(cfg['image_hashes'])
        cache={Path(n).stem:json.loads(z.read(n)) for n in z.namelist() if '/cache/' in n and n.endswith('.json')};assert set(cache)==set(pmap)
        assert not any('/failed/' in n and not n.endswith('/') for n in z.namelist())
        scored=[];blind=[]
        for r in preds:
            cid=r['case_id']; c=cache[cid];b=bmap[cid];raw=c['raw_response'];m=c['meta'];assert raw['done'] and raw['done_reason']=='stop' and raw['model']==cfg['model'];assert raw['message']['content'].strip()==c['answer']==r['answer']==b['candidate_answer'];assert int(r['prompt_tokens'])==raw['prompt_eval_count'] and int(r['generated_tokens'])==raw['eval_count'];assert float(r['seconds'])==c['seconds']
            assert all((json.loads(r[k]) if k=='image_hashes' else int(r[k]) if isinstance(v,int) else r[k])==v for k,v in m.items());assert m['prompt_sha256']==cfg['case_hashes'][cid] and m['image_hashes']==cfg['image_hashes'][cid]
            assert all(b[k]==r[k] for k in ('episode_id','query_id','point'))
            s=key[(r['query_id'],sha(r['answer'].encode()))];flag=r['query_id'] in cfg['flagged_query_ids'];scored.append(dict(**r,score=float(s['score']),image_set_f1=float(s['image_set_f1']),preflagged=flag,notes=s['notes']));blind.append(dict(**{k:v for k,v in b.items() if k not in ('score','notes')},score=float(s['score']),notes=s['notes'],preflagged=flag,image_set_f1=float(s['image_set_f1'])))
    a.output.mkdir(parents=True,exist_ok=True);write(a.output/'scored_predictions.csv',scored);write(a.output/'review_blind_scored.csv',blind)
    for name,model,exclude,metric in [('all','all',False,'score'),('exclude_flagged','exclude_flagged',True,'score'),('fixed_primary_exclude_flagged','all',True,'score'),('image_set_f1','all',False,'image_set_f1')]:
        bank=defaultdict(lambda:defaultdict(list))
        for r in scored:
            if not (exclude and r['preflagged']):bank[r['episode_id']][r['allocation']].append(r)
        decisions=[];predictions=[];mix=[];allocs=[];marginals=[];frontier=[]
        for e,p in dp['models'][model].items():
            rr=bank[e];sc=p['scenario'];assert set(rr)==set(p['costs']); truth={k:mean(r[metric] for r in v) for k,v in rr.items()};queries={r['query_id'] for r in next(iter(rr.values()))}; assert all({r['query_id'] for r in v}==queries and len(v)==len(queries) for v in rr.values())
            mix.append(dict(episode_id=e,scenario=sc,observed_mix=mean(r['point']=='VS' for r in next(iter(rr.values()))),global_mix=p['global_mix'],predicted_mix=p['predicted_mix'],queries=len(queries)))
            for k,v in truth.items():
                assert all(int(r['memory_bytes'])==p['costs'][k] for r in rr[k]);c=p['costs'][k];allocs.append(dict(episode_id=e,scenario=sc,allocation=k,cost_bytes=c,utility=v,queries=len(queries)))
                dom=[b for b,u in truth.items() if p['costs'][b]<=c and u>=v-1e-12 and (p['costs'][b]<c or u>v+1e-12)];frontier.append(dict(episode_id=e,scenario=sc,allocation=k,cost_bytes=c,utility=v,pareto=not dom,dominated_by=';'.join(dom)))
                mode,mask=k.split(':');empty=mode+':'+('D'*len(mask));
                if mask.count('L')==1:marginals.append(dict(episode_id=e,scenario=sc,allocation=k,delta=v-truth[empty],image_cost_bytes=c-p['costs'][empty]))
            for m,ps in p['predictions'].items():
                for k,v in ps.items():predictions.append(dict(episode_id=e,scenario=sc,method=m,allocation=k,predicted_utility=v,actual_utility=truth[k],squared_error=(v-truth[k])**2))
            for d in p['decisions']:
                b=d['budget_bytes'];f=d['feasible'];k=d['allocation'];assert set(f)=={k for k,c in p['costs'].items() if c<=b};assert k=='UNIFORM_EXPECTATION' or k in f
                u=mean(truth[s] for s in f) if k=='UNIFORM_EXPECTATION' else truth[k];c=mean(p['costs'][s] for s in f) if k=='UNIFORM_EXPECTATION' else p['costs'][k];o=max(truth[s] for s in f)
                decisions.append(dict(episode_id=e,scenario=sc,method=d['method'],budget_bytes=b,feasible_count=len(f),allocation=k,cost_bytes=c,utility=u,oracle=o,regret=max(0,o-u)))
        summ=[];eps=[];comparisons=[];non=[r for r in decisions if r['feasible_count']>1];methods=list(dict.fromkeys(r['method'] for r in decisions));base={(r['episode_id'],r['budget_bytes']):r for r in non if r['method']=='text_first_recency'}
        for m in methods:
            pr=[r for r in predictions if r['method']==m]
            for label,subset in [('all_breakpoints',decisions),('nontrivial_breakpoints',non)]:
                ss=[r for r in subset if r['method']==m];head=macro(ss,'oracle');u=macro(ss,'utility');reg=macro(ss,'regret');summ.append(dict(method=m,budget_set=label,utility=u,oracle=head,regret=reg,mse=macro(pr,'squared_error') if pr else '',cost_bytes=macro(ss,'cost_bytes'),n=len(ss)))
                for e in bank:
                    ee=[r for r in ss if r['episode_id']==e];eps.append(dict(episode_id=e,scenario=ee[0]['scenario'],method=m,budget_set=label,utility=mean(r['utility'] for r in ee),oracle=mean(r['oracle'] for r in ee),regret=mean(r['regret'] for r in ee),n=len(ee)))
            for r in non:
                if r['method']!=m:continue
                b=base[r['episode_id'],r['budget_bytes']];comparisons.append(dict(episode_id=r['episode_id'],scenario=r['scenario'],budget_bytes=r['budget_bytes'],method=m,baseline_allocation=b['allocation'],allocation=r['allocation'],baseline_headroom=b['regret'],utility_gain=r['utility']-b['utility'],baseline_regret=b['regret'],regret=r['regret']))
        path=a.output/name
        for fn,rs in [('decisions',decisions),('predictions',predictions),('task_mix',mix),('allocation_scores',allocs),('singleton_marginals',marginals),('pareto_frontier',frontier),('summary',summ),('episode_summary',eps),('paired_baseline',comparisons)]:write(path/(fn+'.csv'),rs)
        print(name, 'queries',sum(r['queries'] for r in mix),'budgets',len(non)//len(methods))
        for r in summ:
            if r['budget_set']=='nontrivial_breakpoints':print(f"{r['method']:25s} regret={r['regret']:.6f} utility={r['utility']:.6f} oracle={r['oracle']:.6f}")
    (a.output/'config.json').write_text(json.dumps(dict(reward_zip_sha256=digest,score_key_sha256=sha(a.score_key.read_bytes()),decision_plan_sha256=cfg['decision_plan_sha256'],model_lock_sha256=cfg['model_lock_sha256'],protocol='fixed decisions; average budgets within session, sessions within scenario, scenarios equally; primary excludes single-feasible budgets; no fitting',scoring='AI-assisted fixed score key, not independent human scores',sensitivity=['exclude_flagged uses corresponding locked sensitivity weights','fixed_primary_exclude_flagged uses primary decisions and clean labels','image_set_f1 uses primary decisions']),indent=2)+'\n')
    print('Saved:',a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reward-zip',type=Path,required=True);p.add_argument('--score-key',type=Path,default=Path(__file__).with_name('answer_score_key.csv'));p.add_argument('--output',type=Path,required=True);run(p.parse_args())
