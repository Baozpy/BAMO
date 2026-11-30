"""Structured validation extension with fixed training weights and exact prior imports."""
import argparse
import json
import random
import re
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint
import build_memgallery_validation_reward as validation
import build_memgallery_structured_text_expansion as structure
import train_memgallery_structured_utility as train

PROTOCOL = 'memgallery-structured-validation-v1'
ROOT = 'results/memgallery/validation_reward/'
SOURCE_SHA = '3b9e9535286b584611d5431c6bb1c30e28cdb497a97a796cf54cab002b040409'
MODEL_SHA = 'dbeb774b221690675c888c28e88fc47b0eae6ec74c1841ca9c01bcd6f40e0a8c'
DEPS = {validation:'41772e9547adda45a9472ee4d9ac8f0acb6ba93be1a2fcc6f73f2298932484f6',
        structure:'5658d1090b24e4e80316b08159ecfc49037875984e8f4c390b0a552d62a4ed67',
        train:'cb22b632d511be197a4947aff2eb1f5c7a2b6aa0616175e9b7f3cc0eabf8ee4f'}
check,sha=base.check,base.sha


def prepare(args):
    for module,digest in DEPS.items():
        check(sha(Path(module.__file__).read_bytes())==digest,'Dependency changed: '+module.__name__)
    lb=args.structured_lock.read_bytes();check(sha(lb)==MODEL_SHA,'Structured model lock changed')
    lock=json.loads(lb)
    check(lock['training_input_hashes']==train.HASHES and lock['training_code_sha256']==DEPS[train] and lock['training_cells']==552 and lock['training_allocations']==92 and lock['alpha']==train.ALPHA,'Model provenance mismatch')
    old,oc,odp=validation.prepare(args)
    obs={o['episode_id']:o for o in json.loads((args.prepared/'observations.json').read_bytes())}
    selected=sorted({c['episode_id'] for c in old})
    check(len(selected)==5 and len({obs[e]['scenario'] for e in selected})==4,'Validation inventory changed')
    check(not ({obs[e]['scenario'] for e in selected}&{e.split('::')[0] for e in lock['train_episodes']}),'Training/validation overlap')
    ix={(c['episode_id'],c['query_id'],c['allocation']):c for c in old}
    # Build allocation inventory and policy decisions from observations and costs.
    cases=[];reused={};plan=[]
    for e in selected:
        o=obs[e];bs=structure.blocks(o);n=len(o['memories']);zero='D'*n
        single=['D'*i+'L'+'D'*(n-i-1) for i in range(n)]
        qs=sorted({c['query_id'] for c in old if c['episode_id']==e})
        masks={(f'{i:03b}',zero) for i in range(8)} | {(t,v) for t in ('001','111') for v in [zero,'L'*n]+single}
        inventory=[]
        for t,v in sorted(masks):
            kept=[r for k,b in zip(t,bs) if k=='1' for r in b]
            text=structure.make_history(o,kept); history=base.history(o,1)
            images=ix[e,qs[0],'F:'+v]['images']
            u=sum(len(r['user'].encode()) for r in kept);a=sum(len(r['assistant'].encode()) for r in kept);ib=sum(map(len,images));alloc=t+':'+v
            inventory.append(dict(allocation=alloc,phase='text',memory_bytes=u+a+ib,text_bytes=u+a,image_bytes=ib,text_mask=t,visual_mask=v,retained_rounds=len(kept),lexical_coverage=len(set(re.findall(r'\b\w+\b',' '.join(r['user']+' '+r['assistant'] for r in kept).lower())))))
            for qid in qs:
                ref=ix[e,qid,'F:'+zero]
                p=base.make_prompt(o,ref['question'],'1:'+v)
                boundary='Historical conversation:\n'+history+'\n\nEvaluation question:'
                check(p.count(boundary)==1,'History boundary mismatch')
                p=p.replace(boundary,'Historical conversation:\n'+text+'\n\nEvaluation question:',1)
                c=dict(ref,case_id=sha(base.canonical([PROTOCOL,e,qid,alloc]))[:24],allocation=alloc,prompt=p,prompt_sha256=sha(p.encode()),images=images,image_hashes=[sha(b) for b in images],user_bytes=u,answer_bytes=a,image_bytes=ib,memory_bytes=u+a+ib,retained_rounds=len(kept),total_rounds=len(o['history']),phase='text')
                if t in ('001','111'):
                    prior=ix[e,qid,('R' if t=='001' else 'F')+':'+v]
                    check(base.payload(c)==base.payload(prior) and c['memory_bytes']==prior['memory_bytes'],'Nonidentical prior payload')
                    reused[c['case_id']]=prior['case_id']
                cases.append(c)
        plan.append(dict(episode_id=e,scenario=o['scenario'],queries=qs,block_rounds=[[r['round'] for r in b] for b in bs],block_bytes=[sum(len(r['user'].encode())+len(r['assistant'].encode()) for r in b) for b in bs],allocations=inventory))
    check(len(cases)==len({c['case_id'] for c in cases})==378 and len(reused)==246 and sum(len(e['allocations']) for e in plan)==86,'Structured inventory mismatch')
    cfg=dict(protocol=PROTOCOL,split='validation',model=base.MODEL,model_digest=base.DIGEST,context=8192,max_tokens=512,temperature=0,seed=2026,think=False,script_sha256=sha(Path(__file__).read_bytes()),dependency_sha256={m.__name__:d for m,d in DEPS.items()},structured_lock_sha256=MODEL_SHA,source_zip_sha256=SOURCE_SHA,case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},image_hashes={c['case_id']:c['image_hashes'] for c in cases},reused_source_ids=reused,plan=plan,cost=oc['cost'],scoring=oc['scoring'],flagged_query_ids=oc['flagged_query_ids'])
    baseline_plan=structure.decision_plan(cfg)
    policy_plan=dict(protocol=PROTOCOL,model_lock_sha256=MODEL_SHA,models={})
    for name in ('all','exclude_flagged'):
        weights={k:np.asarray(v,float) for k,v in lock['models'][name].items()}
        check(set(weights)==set(train.LEARNED),'Model inventory mismatch')
        result={}
        for ep in plan:
            e=ep['episode_id'];meta={a['allocation']:a for a in ep['allocations']}
            bp=[r for r in baseline_plan if r['episode_id']==e]
            fs=train.features(dict(obs=obs[e],block_rounds=ep['block_rounds'],block_bytes=ep['block_bytes'],meta=meta))
            policies=train.policy(meta,bp,fs,weights)
            result[e]=dict(scenario=obs[e]['scenario'],full_text_bytes=sum(ep['block_bytes']),costs={a:m['memory_bytes'] for a,m in meta.items()},predictions={k:{a:round(float(fs[a][k]@w),10) for a in meta} for k,w in weights.items()},decisions=[dict(budget=b['budget'],feasible=b['feasible'],choices=cs) for b,cs in policies])
        policy_plan['models'][name]=result
    cfg['policy_plan_sha256']=sha(base.canonical(policy_plan))
    # Read prior rewards only after the structured policy is computed. Validate the entire source.
    check(sha(args.source_zip.read_bytes())==SOURCE_SHA,'Source archive changed')
    source={}
    with zipfile.ZipFile(args.source_zip) as z:
        check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'Invalid source archive')
        oldcfg=json.loads(z.read(ROOT+'config.json'));oldplan=json.loads(z.read(ROOT+'decision_plan.json'))
        check(not oldcfg['simulation'] and sha(base.canonical(oldplan))==oldcfg['decision_plan_sha256'],'Source decision lock mismatch')
        expected=dict(oc,simulation=False,url=oldcfg['url']);expected['decision_plan_sha256']=oldcfg['decision_plan_sha256']
        check(oldcfg==expected,'Source configuration changed')
        for name,eps in odp['models'].items():
            for e,ep in eps.items():
                check(ep['decisions']==oldplan['models'][name][e]['decisions'],'Old policy decision mismatch')
        names={p for p in z.namelist() if p.startswith(ROOT+'cache/') and p.endswith('.json')}
        check(names=={ROOT+'cache/'+c['case_id']+'.json' for c in old},'Source cache inventory differs')
        for c in old:
            r=json.loads(z.read(ROOT+'cache/'+c['case_id']+'.json'))
            check(r['meta']==joint.meta(c) and r['answer']==base.validate_response(r['raw_response']),'Source record mismatch')
            source[c['case_id']]=r
    random.Random(2650).shuffle(cases)
    return cases,cfg,source,policy_plan


def run(args,cases,cfg,source,policy,simulate=False):
    args.output.mkdir(parents=True,exist_ok=True)
    # Lock both plans before any new inference. Never overwrite a mismatched plan.
    base.lock_file(args.output/'config.json',dict(cfg,simulation=simulate,url=args.url.rstrip('/')))
    check(sha(base.canonical(policy))==cfg['policy_plan_sha256'],'Policy plan changed')
    base.lock_file(args.output/'policy_plan.json',policy)
    return structure.run(args,cases,cfg,source,simulate)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/validation'))
    p.add_argument('--lock',type=Path,default=Path('results/memgallery/validation_lock.json'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/validation_reward_design/validation_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_validation_images.zip')
    p.add_argument('--source-zip',type=Path,default=Path.home()/'Downloads/bamo_memgallery_validation_reward.zip')
    p.add_argument('--structured-lock',type=Path,default=Path('results/memgallery/structured_validation_design/structured_model_lock.json'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/structured_validation'))
    p.add_argument('--url',default='http://127.0.0.1:11434');p.add_argument('--stage',choices=('text',),default='text')
    m=p.add_mutually_exclusive_group();m.add_argument('--plan',action='store_true');m.add_argument('--self-test',action='store_true')
    a=p.parse_args();cases,cfg,source,policy=prepare(a)
    for ep in cfg['plan']:
        print(ep['episode_id'],'queries',len(ep['queries']),'block rounds',ep['block_rounds'],'block bytes',ep['block_bytes'],'allocations',len(ep['allocations']))
    print('Structured validation: 378 cells = 246 exact imports + 132 new; 86 allocations; no refitting.')
    if a.plan:return
    if a.self_test:
        for c in cases:
            assert c['memory_bytes']==c['user_bytes']+c['answer_bytes']+sum(map(len,c['images']))
            assert len(c['images'])==c['allocation'].count('L')
        for eps in policy['models'].values():
            for ep in eps.values():
                for d in ep['decisions']:
                    assert set(d['feasible'])=={k for k,v in ep['costs'].items() if v<=d['budget']}
                    assert set(d['choices'].values())<=set(d['feasible'])
                    assert d['choices']['diagnostic_low_unary_high_lexical']==d['choices']['unary' if d['budget']<ep['full_text_bytes'] else 'text_first_lexical_coverage']
        with tempfile.TemporaryDirectory() as d:
            b=SimpleNamespace(output=Path(d),url='http://mock',stage='text')
            assert run(b,cases,cfg,source,policy,True)==(132,246)
            assert run(b,cases,cfg,source,policy,True)==(0,0)
        print('Self-test passed: 246 exact imports, 132 mock calls, locked policies, full cache reuse.');return
    run(a,cases,cfg,source,policy)

if __name__=='__main__':main()
