#!/usr/bin/env python3
"""Lock development models and validation inventory before validation rewards exist."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import train_memgallery_task_distribution as dev

EXPECTED_CODE = '1a7928e0a9f79c9ee65254601bf9d6c54a69c8d351b0b8e6595c8841818ec96e'

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def member(z, name):
    hits = [n for n in z.namelist() if n.rsplit('/', 1)[-1] == name]
    check(len(hits) == 1, f'Expected one {name}')
    return z.read(hits[0])

def pack(model):
    direct, heads, mix, beta = model
    return {'direct': direct.tolist(), 'heads': {k: v.tolist() for k,v in heads.items()}, 'global_mix': mix, 'mix_beta': beta.tolist()}

def unpack(model):
    return np.array(model['direct']), {k: np.array(v) for k,v in model['heads'].items()}, model['global_mix'], np.array(model['mix_beta'])

def build(args):
    code_hash = sha(Path(dev.__file__).read_bytes())
    check(code_hash == EXPECTED_CODE, 'Development code differs from reproduced version')
    bank = dev.load(args)
    with zipfile.ZipFile(args.prepared_zip) as z:
        config = json.loads(member(z, 'config.json'))
    with zipfile.ZipFile(args.structural_zip) as z:
        inv = member(z, 'session_inventory.csv')
        split = member(z, 'scenario_split.json')
        summary = json.loads(member(z, 'summary.json'))
    check(config['split'] == 'train', 'Expected training observations')
    check(sha(inv) == config['inventory_sha256'] and sha(split) == config['split_sha256'], 'Inventory/split hash mismatch')
    split_obj = json.loads(split)
    membership = split_obj['membership']
    check(split_obj['hashes'] == config['source_hashes'] == summary['input_hashes'], 'Dataset hash mismatch')
    check(split_obj['revision'] == config['revision'] == summary['revision'], 'Dataset revision mismatch')
    check(all(membership[e['scenario']] == 'train' for e in bank.values()), 'Training split violation')
    candidates = []
    for r in csv.DictReader(io.StringIO(inv.decode())):
        check(membership[r['scenario']] == r['split'], 'Inventory membership mismatch')
        eligible = 3 <= int(r['images']) <= 5 and int(r['scoped_no_query_image']) >= 4
        check(eligible == (r['candidate_text_query_only'] == '1'), 'Eligibility mismatch')
        if r['split'] != 'validation' or not eligible:
            continue
        n = int(r['images']); q = int(r['scoped_no_query_image']); d = 'D'*n
        masks = [d, *[d[:i]+'L'+d[i+1:] for i in range(n)], 'L'*n]
        candidates.append(dict(episode_id=r['scenario']+'::'+r['session_id'], scenario=r['scenario'], session_id=r['session_id'], images=n, structural_queries=q, text_bytes=int(r['text_bytes']), allocations=[f'{t}:{m}' for t in ('R','F') for m in masks], endpoint_calls=4*q, singleton_calls=2*n*q))
    candidates.sort(key=lambda c:c['episode_id'])
    check(len(candidates)==7 and len({c['scenario'] for c in candidates})==5 and sum(c['structural_queries'] for c in candidates)==30, 'Unexpected validation inventory')
    check(len({c['episode_id'] for c in candidates})==len(candidates), 'Duplicate candidates')
    check(not ({c['scenario'] for c in candidates} & {e['scenario'] for e in bank.values()}), 'Scenario leakage')
    models = {}
    for name, exclude in [('all',False),('exclude_flagged',True)]:
        model=dev.fit(list(bank.values()),exclude)
        models[name]=pack(model)
        reconstructed=unpack(json.loads(json.dumps(models[name])))
        for ep in bank.values():
            p,pg,pc,choices=dev.plan(model,ep['context'],ep['meta'])
            p2,pg2,pc2,choices2=dev.plan(reconstructed,ep['context'],ep['meta'])
            check(choices==choices2 and pg==pg2 and pc==pc2 and p==p2, 'Model serialization changed decisions')
    return dict(schema_version=1, protocol='locked validation; no model refit on validation', training_code_sha256=code_hash, training_reward_sha256=dev.SCORED_SHA, training_observation_sha256=dev.OBS_SHA, training_episodes=sorted(bank), dataset_revision=config['revision'], split_sha256=sha(split), inventory_sha256=sha(inv), ridge=dev.RIDGE, methods=dev.METHODS, models=models, primary_model='distribution_aware', primary_baseline='text_first_recency', primary_scoring='exact final image ID set; non-ID reward in {0,0.5,1}', sensitivity_scoring=['exclude preflagged entire queries with same exclusions for all allocations', 'image set F1'], scope_rule='Review before inference. Exclude unresolved missing evidence, missing timestamps, inconsistent image mapping or unusable reference; flag ambiguous but usable queries. Retain all other queries; session must have at least four retained queries. No reward-driven filtering.', allocation_rule='R retains last ceil(T/2) paired turns; F retains all paired turns; visual masks empty, each singleton, all. Fixed image-ID/round metadata; exact 128px JPEG90 payloads. Storage cost is UTF-8 retained user+assistant bytes plus JPEG bytes.', budgets='All unique observed costs, excluding budgets with only one feasible allocation in primary; report all breakpoints secondary.', aggregation='Mean regret over budgets within session, mean over sessions within scenario, then equal-weight mean over scenarios. Oracle restricted to observed sparse candidates. Report scenario-level differences and oracle headroom.', inference='Same Qwen3.5:27B digest, context 8192, predict 512, temperature 0, seed 2026, think false; same prompt protocol as development.', candidates=candidates, counts=dict(scenarios=5,sessions=len(candidates),queries=sum(c['structural_queries'] for c in candidates),images=sum(c['images'] for c in candidates),endpoint_calls=sum(c['endpoint_calls'] for c in candidates),singleton_calls=sum(c['singleton_calls'] for c in candidates)), limitations='Structural candidates only; no validation QA text, images or rewards read by this script. Development choices are fixed for validation, not a claim of independent final test.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-zip',type=Path,required=True)
    p.add_argument('--prepared-zip',type=Path,required=True)
    p.add_argument('--structural-zip',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/memgallery/validation_lock.json'))
    a=p.parse_args(); lock=build(a)
    payload=(json.dumps(lock,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():
        check(a.output.read_bytes()==payload,'Existing lock differs; refusing overwrite')
    else:
        with a.output.open('xb') as f: f.write(payload)
    print('LOCKED | five training scenarios | all and exclude_flagged model weights')
    print(json.dumps(lock['counts'],sort_keys=True))
    print('Model serialization and scenario isolation passed.')
    print('No validation QA text, image or reward access; no inference.')
    print(f'Saved: {a.output} | sha256={sha(payload)}')

if __name__=='__main__':
    main()
