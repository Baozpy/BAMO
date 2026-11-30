import argparse, json, hashlib, zipfile
from pathlib import Path
parser=argparse.ArgumentParser(description='Rebuild history-only design from locked development inputs.')
parser.add_argument('--input-dir',type=Path,default=Path.home()/'Downloads')
parser.add_argument('--output-dir',type=Path,default=Path(__file__).parent)
args=parser.parse_args(); D=args.input_dir; out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
episodes={}
for split,files in [('train',[('bamo_memgallery_structured_text.zip','structured_pilot'),('bamo_memgallery_structured_text_expansion.zip','structured_text_expansion')]),('validation',[('bamo_memgallery_structured_validation.zip','structured_validation')])]:
    with zipfile.ZipFile(D/f'bamo_memgallery_prepared_{split}.zip') as z:
        raw=z.read(f'results/memgallery/prepared/{split}/observations.json'); obs={o['episode_id']:o for o in json.loads(raw)}
    for fname,root in files:
        with zipfile.ZipFile(D/fname) as z:
            prefix=f'results/memgallery/{root}/'; cfg=json.loads(z.read(prefix+'config.json')); plan=json.loads(z.read(prefix+'decision_plan.json'))
        assert cfg['split']==split and not cfg['simulation']
        for ep in cfg['plan']:
            e=ep['episode_id']; o=obs[e]; meta={r['allocation']:r for r in ep['allocations'] if r['phase']=='text'}
            bp=[{'budget':r['budget'],'feasible':r['feasible'],'choices':r['choices']} for r in plan if r['episode_id']==e and r['phase']=='text']
            assert e not in episodes and len(bp)==len({r['memory_bytes'] for r in meta.values()})
            assert all(set(r['feasible'])=={a for a,m in meta.items() if m['memory_bytes']<=r['budget']} for r in bp)
            assert [r['round'] for r in o['history']]==sum(ep['block_rounds'],[])
            assert ep['block_bytes']==[sum(len(r['user'].encode())+len(r['assistant'].encode()) for r in o['history'] if r['round'] in b) for b in ep['block_rounds']]
            # Keep only historic observation and fixed metadata; no query IDs or evaluation answers.
            episodes[e]=dict(split=split,obs=o,meta=meta,plan=bp,block_rounds=ep['block_rounds'],block_bytes=ep['block_bytes'])
assert len(episodes)==10
assert not ({v['obs']['scenario'] for v in episodes.values() if v['split']=='train'} & {v['obs']['scenario'] for v in episodes.values() if v['split']=='validation'})
score_files={'train':['bamo_step26c4_structured_utility.zip','results/scored_predictions.csv'],'validation':['bamo_step26c5_locked_structured_validation_audit.zip','scored_predictions.csv']}
for v in score_files.values():v.append(sha((D/v[0]).read_bytes()))
design=dict(protocol='semantic-evidence-v1',model=cfg['model'],digest=cfg['model_digest'],episodes=episodes,score_files=score_files,train_code_sha256=sha(Path(__file__).with_name('train_memgallery_structured_utility.py').read_bytes()))
target=out/'history_only_design.json'; encoded=(json.dumps(design,ensure_ascii=False,indent=2)+'\n').encode()
if target.exists():
    assert target.read_bytes()==encoded, 'Existing design differs'
else:
    target.write_bytes(encoded)
print('History-only design:',len(episodes),'sessions;',sum(len(v['meta']) for v in episodes.values()),'allocations;',sum(len(v['plan']) for v in episodes.values()),'budget points including zero')
