#!/usr/bin/env python3
"""Locked validation inference and pre-reward decisions; no model fitting."""
import argparse
import csv
import io
import json
import random
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint
import build_memgallery_expansion_reward as runner
import train_memgallery_task_distribution as dev
import lock_memgallery_validation as lockmod
import prepare_memgallery_expansion as ex

PROTOCOL = 'memgallery-validation-reward-v1'
APPROVAL_SHA = '3fd2de9d5ca02461b8b49ecc92dbbd2d81f52710152ecc1cb9e61ad559f179a6'
DEPENDENCIES = {
    base: '256fde8b8495b65b54722d101832bac65f0cf0e589e00da3ecbd192a47f8a70d',
    joint: 'd58251c554bba3db80b0c56f305849c7821c624eb05fad2409921278ba4e98b9',
    runner: 'd8e658ca18285a40c975b45313f0ba1c52d54896a17557aad2a26bfd6d904c98',
    ex: '1c24431851aa12162039169b50e849c71552579158e6a945548a03032d2732c1',
    dev: '1a7928e0a9f79c9ee65254601bf9d6c54a69c8d351b0b8e6595c8841818ec96e',
    lockmod: 'e7035a3676353b30d235ccc33b8420b82ecdef3ceae62ced1131a60f153612f6',
}
check, sha = base.check, base.sha

def prepare(args):
    for module, digest in DEPENDENCIES.items():
        check(sha(Path(module.__file__).read_bytes()) == digest, f'Dependency changed: {module.__name__}')
    ab = args.approval.read_bytes(); check(sha(ab) == APPROVAL_SHA, 'Approval changed')
    approval = json.loads(ab)
    check(approval['protocol'] == PROTOCOL and approval['split'] == 'validation', 'Wrong approval')
    check(sha(args.approval.with_name('visual_scope_review.csv').read_bytes()) == approval['visual_review_sha256'], 'Visual review changed')
    lb = args.lock.read_bytes(); check(sha(lb) == approval['lock_sha256'], 'Local model lock changed')
    locked = json.loads(lb)
    check(locked['training_code_sha256'] == DEPENDENCIES[dev] and locked['methods'] == dev.METHODS, 'Model protocol mismatch')
    with zipfile.ZipFile(args.images) as z:
        names = z.namelist(); check(len(names) == len(set(names)) == 38 and z.testzip() is None, 'Invalid archive')
        pb = z.read('expansion_plan.json'); check(sha(pb) == approval['plan_sha256'], 'Image plan changed')
        plan = json.loads(pb)
        check(plan['split'] == 'validation' and plan['lock_sha256'] == approval['lock_sha256'] and plan['query_ids'] == approval['query_ids'] and plan['counts'] == approval['counts'], 'Validation plan mismatch')
        mb = z.read('manifest.json'); check(sha(mb) == approval['image_manifest_sha256'], 'Image manifest changed')
        manifest = json.loads(mb)
        check(manifest['revision'] == plan['revision'] == locked['dataset_revision'] and manifest['plan_sha256'] == sha(pb), 'Provenance mismatch')
        reps = {}
        for r in manifest['images']:
            key = (r['episode_id'], r['image_id']); check(key not in reps, 'Duplicate image key')
            for kind in ('low', 'preview'):
                b = z.read(r[kind + '_archive_path'])
                check(sha(b) == r[kind + '_sha256'] and len(b) == r[kind + '_bytes'], 'Image bytes changed')
                if kind == 'low': reps[key] = (r['source_path'], b)
        check(len(reps) == 18 and {(e,i,p) for (e,i),(p,b) in reps.items()} == {(r['episode_id'],r['image_id'],r['source_path']) for r in plan['images']}, 'Image coverage mismatch')
    for name,digest in plan['prepared_hashes'].items():
        check(sha((args.prepared / name).read_bytes()) == digest, f'Prepared input changed: {name}')
    pc = json.loads((args.prepared / 'config.json').read_bytes())
    check(pc['split']=='validation' and pc['split_sha256']==locked['split_sha256'] and pc['inventory_sha256']==locked['inventory_sha256'], 'Invalid validation config')
    obs = {o['episode_id']:o for o in json.loads((args.prepared/'observations.json').read_bytes())}
    epplans = {e['episode_id']:e for e in plan['episodes']}
    candidates = {e['episode_id']:e for e in locked['candidates']}
    check(len(obs)==7 and set(obs)==set(candidates) and len(epplans)==5, 'Validation inventory mismatch')
    check(not ({obs[e]['scenario'] for e in epplans} & {e.split('::')[0] for e in locked['training_episodes']}), 'Training scenario overlap')
    # Compute decisions from observations and storage costs only; no query file is parsed here.
    allocation_meta = {}
    decision_plan = {'protocol':PROTOCOL,'model_lock_sha256':sha(lb),'models':{}}
    for e,ep in epplans.items():
        o=obs[e]; n=len(o['memories']); check(ep['allocations']==candidates[e]['allocations'], 'Locked masks changed')
        check(len(ep['allocations'])==2*(n+2), 'Incomplete masks')
        costs={}
        for a in ep['allocations']:
            mode,mask=a.split(':'); text,kept=joint.retained_history(o,mode)
            images=[]
            for m,k in zip(o['memories'],mask):
                p,b=reps[(e,m['image_id'])]; check(p==m['path'],'Source mismatch')
                if k=='L': images.append(b)
            u=sum(len(r['user'].encode()) for r in kept); v=sum(len(r['assistant'].encode()) for r in kept)
            costs[a]=dict(user_bytes=u,answer_bytes=v,image_bytes=sum(map(len,images)),memory_bytes=u+v+sum(map(len,images)),text=text,images=images,retained_rounds=len(kept))
        allocation_meta[e]=costs
    for name in ('all','exclude_flagged'):
        model=lockmod.unpack(locked['models'][name]); episodes={}
        for e,costs in allocation_meta.items():
            context,meta=dev.build_features(obs[e],{a:[{'cost':c['memory_bytes']}] for a,c in costs.items()})
            pred,pg,pt,choices=dev.plan(model,context,meta)
            episodes[e]=dict(scenario=obs[e]['scenario'],global_mix=float(pg),predicted_mix=float(pt),costs={a:int(m['cost']) for a,m in meta.items()},predictions={k:{a:float(v) for a,v in p.items()} for k,p in pred.items()},decisions=[dict(budget_bytes=int(b),method=m,allocation=a,feasible=list(f)) for b,m,a,f in choices])
        decision_plan['models'][name]=episodes
    # The query file is parsed only after all policy decisions have been computed.
    queries={q['query_id']:q for q in json.loads((args.prepared/'evaluation_queries.json').read_bytes())}
    check(len(queries)==30 and set(approval['query_ids'])=={q for ep in epplans.values() for q in ep['query_ids']}, 'Question inventory mismatch')
    cases=[]
    for qid in approval['query_ids']:
        q=queries[qid];e=q['episode_id'];o=obs[e];check(qid in epplans[e]['query_ids'], 'Question episode mismatch')
        check(set(q['clue_rounds']) <= {r['round'] for r in o['history']}, 'Clue outside session')
        history=base.history(o,1)
        for a,c in allocation_meta[e].items():
            mode,mask=a.split(':');p=base.make_prompt(o,q['question'],'1:'+mask)
            boundary='Historical conversation:\n'+history+'\n\nEvaluation question:'
            check(p.count(boundary)==1,'Prompt boundary mismatch');p=p.replace(boundary,'Historical conversation:\n'+c['text']+'\n\nEvaluation question:',1)
            cases.append(dict(case_id=sha(base.canonical([PROTOCOL,qid,a]))[:24],episode_id=e,query_id=qid,allocation=a,point=q['point'],question=q['question'],reference_answer=q['reference_answer'],history_full=history,prompt=p,prompt_sha256=sha(p.encode()),images=c['images'],image_hashes=[sha(b) for b in c['images']],user_bytes=c['user_bytes'],answer_bytes=c['answer_bytes'],image_bytes=c['image_bytes'],memory_bytes=c['memory_bytes'],retained_rounds=c['retained_rounds'],total_rounds=len(o['history'])))
    check(len(cases)==len({c['case_id'] for c in cases})==246 and sum(runner.endpoint(c) for c in cases)==88, 'Case inventory mismatch')
    check(len(approval['query_ids'])==22 and len(approval['flagged_query_ids'])==5 and set(approval['flagged_query_ids'])<=set(approval['query_ids']), 'Flag inventory mismatch')
    random.Random(2610).shuffle(cases)
    config=dict(protocol=PROTOCOL,split='validation',model=base.MODEL,model_digest=base.DIGEST,context=8192,max_tokens=512,temperature=0,seed=2026,think=False,approval_sha256=APPROVAL_SHA,model_lock_sha256=sha(lb),decision_plan_sha256=sha(base.canonical(decision_plan)),script_sha256=sha(Path(__file__).read_bytes()),dependency_sha256={m.__name__:d for m,d in DEPENDENCIES.items()},case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},image_hashes={c['case_id']:c['image_hashes'] for c in cases},cost='Retained UTF-8 user and assistant content plus exact L JPEG bytes; fixed IDs and overhead excluded',scoring=approval['scoring'],flagged_query_ids=approval['flagged_query_ids'])
    return cases,config,decision_plan

def run(args,cases,cfg,decision_plan,simulate=False):
    args.output.mkdir(parents=True,exist_ok=True)
    check(sha(base.canonical(decision_plan))==cfg['decision_plan_sha256'],'Decision plan mismatch')
    base.lock_file(args.output/'decision_plan.json',decision_plan)
    return runner.run(args,cases,cfg,simulate)

def self_test(cases,cfg,dp):
    for c in cases:
        assert len(base.payload(c)['messages'][0].get('images',[]))==c['allocation'].count('L')
        assert c['memory_bytes']==c['user_bytes']+c['answer_bytes']+sum(map(len,c['images']))
        assert c['prompt'].count('\nUser: ')==c['retained_rounds'] and c['prompt'].count('\nAssistant: ')==c['retained_rounds']
    for name,episodes in dp['models'].items():
        for ep in episodes.values():
            for d in ep['decisions']:
                assert d['feasible'] and all(ep['costs'][a]<=d['budget_bytes'] for a in d['feasible'])
                assert d['allocation']=='UNIFORM_EXPECTATION' or d['allocation'] in d['feasible']
    with tempfile.TemporaryDirectory() as d:
        a=SimpleNamespace(output=Path(d),url='http://mock',stage='endpoints')
        assert run(a,cases,cfg,dp,True)==88
        a.stage='singletons'; assert run(a,cases,cfg,dp,True)==158
        assert run(a,cases,cfg,dp,True)==0
    print('Self-test passed: locked validation inputs, pre-reward policy decisions, exact payloads, 88+158 mock calls, full cache reuse.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/validation'))
    p.add_argument('--lock',type=Path,default=Path('results/memgallery/validation_lock.json'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/validation_reward_design/validation_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_validation_images.zip')
    p.add_argument('--output',type=Path,default=Path('results/memgallery/validation_reward'))
    p.add_argument('--url',default='http://127.0.0.1:11434');p.add_argument('--stage',choices=('endpoints','singletons'),default='endpoints')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--plan',action='store_true');mode.add_argument('--self-test',action='store_true')
    a=p.parse_args();cases,cfg,dp=prepare(a)
    if a.self_test:self_test(cases,cfg,dp);return
    if a.plan:
        print('VALIDATION ONLY | four scenarios | five sessions | no refitting')
        for e,ep in dp['models']['all'].items():
            ec=[c for c in cases if c['episode_id']==e];print(e,'queries='+str(len({c['query_id'] for c in ec})), 'allocations='+str(len(ep['costs'])), 'predicted_VS_mix='+str(round(ep['predicted_mix'],6)))
            for alloc,c in ep['costs'].items():
                if len(set(alloc.split(':')[1]))==1:print(' ',alloc,'total_bytes='+str(c))
        print('Endpoints=88; singleton expansion=158; total=246; no inference.');return
    run(a,cases,cfg,dp)

if __name__=='__main__':main()
