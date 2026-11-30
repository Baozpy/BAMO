"""Development-only full-text singleton visual pilot for Travel D5."""
import argparse
import json
import random
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import build_memgallery_endpoint_pilot as base
import build_memgallery_joint_budget_pilot as joint

PROTOCOL='memgallery-full-text-singleton-dev-v1'
TARGET='Global_Travel_Sustainable_Fashion_Design::D5'
MODES=('LDD','DLD','DDL')
JOINT_SHA='d58251c554bba3db80b0c56f305849c7821c624eb05fad2409921278ba4e98b9'


def prepare(args):
    base.check(base.sha(Path(joint.__file__).read_bytes())==JOINT_SHA,'Joint endpoint script changed')
    endpoints, original_config=joint.prepare(args)
    # Require the same complete endpoint archive that motivated this development experiment.
    with zipfile.ZipFile(args.full_zip) as z:
        root='results/memgallery/joint_budget_pilot/'
        base.check(z.testzip() is None,'Invalid full archive')
        cfg=json.loads(z.read(root+'config.json'))
        base.check(cfg==dict(original_config,simulation=False,url=cfg['url']),'Full endpoint configuration mismatch')
        for c in endpoints:
            r=json.loads(z.read(root+'cache/'+c['case_id']+'.json'))
            base.check(r['meta']==joint.meta(c) and r['answer']==base.validate_response(r['raw_response']),'Full endpoint cache mismatch')
    observations={o['episode_id']:o for o in json.loads((args.prepared/'observations.json').read_bytes())}
    o=observations[TARGET]
    anchors=[c for c in endpoints if c['episode_id']==TARGET and c['allocation']=='F:LLL']
    base.check(len(anchors)==9,'Expected all nine D5 queries')
    cases=[]
    for c in anchors:
        for i,m in enumerate(MODES):
            a='F:'+m
            prompt=base.make_prompt(o,c['question'],'1:'+m)
            b=c['images'][i]
            case=dict(c,case_id=base.sha(base.canonical([PROTOCOL,c['query_id'],a]))[:24],allocation=a,prompt=prompt,prompt_sha256=base.sha(prompt.encode()),images=[b],image_hashes=[base.sha(b)],image_bytes=len(b),memory_bytes=c['user_bytes']+c['answer_bytes']+len(b))
            base.check(case['history_full']==base.history(o,1),'Full history mismatch')
            cases.append(case)
    base.check(len(cases)==27 and len({c['case_id'] for c in cases})==27,'Unexpected case count')
    random.Random(2606).shuffle(cases)
    cfg=dict(original_config,protocol=PROTOCOL,script_sha256=base.sha(Path(__file__).read_bytes()),joint_dependency_sha256=JOINT_SHA,case_count=len(cases),case_hashes={c['case_id']:c['prompt_sha256'] for c in cases},allocations=['F:'+m for m in MODES],target_episode=TARGET,endpoint_archive_sha256=base.sha(args.full_zip.read_bytes()),selection='Post-hoc development diagnosis: D5 was the only session with positive full-text visual endpoint gain; all nine questions used for each singleton, not just the failed query.')
    return cases,cfg


def self_test(cases,cfg):
    for c in cases:
        assert len(c['images'])==len(base.payload(c)['messages'][0]['images'])==1
        assert c['memory_bytes']==c['user_bytes']+c['answer_bytes']+c['image_bytes']
        assert c['retained_rounds']==c['total_rounds']
    with tempfile.TemporaryDirectory() as d:
        a=SimpleNamespace(output=Path(d),url='http://mock',stage='full')
        assert joint.run(a,cases,cfg,True)==27
        assert joint.run(a,cases,cfg,True)==0
    print('Self-test passed: locked full endpoints, all nine queries, exact singleton payloads, 27 mock calls, full cache reuse.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    p.add_argument('--approval',type=Path,default=Path('results/memgallery/visual_scope_audit/train/endpoint_approval.json'))
    p.add_argument('--images',type=Path,default=Path.home()/'Downloads/bamo_memgallery_pilot_images.zip')
    p.add_argument('--full-zip',type=Path,default=Path.home()/'Downloads/bamo_memgallery_joint_budget_full.zip')
    p.add_argument('--output',type=Path,default=Path('results/memgallery/singleton_pilot'))
    p.add_argument('--url',default='http://127.0.0.1:11434')
    p.add_argument('--plan',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args();cases,cfg=prepare(a)
    if a.self_test: self_test(cases,cfg);return
    if a.plan:
        print('D5 | DEVELOPMENT ONLY | nine queries per singleton')
        for m in MODES:
            c=next(c for c in cases if c['allocation']=='F:'+m)
            print(c['allocation'], 'memory_bytes='+str(c['memory_bytes']), 'image_bytes='+str(c['image_bytes']))
        print('27 planned calls; no inference.');return
    a.stage='full';joint.run(a,cases,cfg)

if __name__=='__main__':main()
