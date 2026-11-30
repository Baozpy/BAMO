#!/usr/bin/env python3
"""Verify locked validation scope and export exact L images and review previews."""
import argparse
import csv
import io
import json
from pathlib import Path
import tempfile
import zipfile
from PIL import Image
import prepare_memgallery_expansion as common

PLAN_SHA = '796ab9e691319a6c9cb1bf6fe25455cbb4a58558047b4dbd4c120621ffcf003d'
COMMON_SHA = '1c24431851aa12162039169b50e849c71552579158e6a945548a03032d2732c1'


def load_plan(prepared, lock, audit):
    require, sha = common.require, common.sha
    require(sha(Path(common.__file__).read_bytes()) == COMMON_SHA, 'Image export helper changed')
    raw = (audit / 'validation_image_plan.json').read_bytes()
    require(sha(raw) == PLAN_SHA, 'Validation plan hash mismatch')
    plan = json.loads(raw)
    require(plan['split'] == 'validation' and plan['revision'] == common.REVISION and plan['repo'] == common.REPO, 'Dataset scope mismatch')
    lock_raw = lock.read_bytes()
    require(sha(lock_raw) == plan['lock_sha256'], 'Local validation model lock changed')
    locked = json.loads(lock_raw)
    for name, digest in plan['prepared_hashes'].items():
        require(sha((prepared / name).read_bytes()) == digest, f'Prepared hash mismatch: {name}')
    config = json.loads((prepared / 'config.json').read_bytes())
    require(config['split'] == 'validation' and config['revision'] == locked['dataset_revision'], 'Invalid validation config')
    require(config['split_sha256'] == locked['split_sha256'] and config['inventory_sha256'] == locked['inventory_sha256'], 'Split or inventory changed')
    review = (audit / 'scope_review_audited.csv').read_bytes()
    require(sha(review) == plan['review_sha256'], 'Scope audit changed')
    rows = list(csv.DictReader(io.StringIO(review.decode())))
    obs = {o['episode_id']:o for o in json.loads((prepared / 'observations.json').read_bytes())}
    qs = {q['query_id']:q for q in json.loads((prepared / 'evaluation_queries.json').read_bytes())}
    require(len(rows) == len(qs) == 30 and {r['query_id'] for r in rows} == set(qs), 'Unexpected query inventory')
    require(all(qs[r['query_id']]['episode_id'] == r['episode_id'] for r in rows), 'Query episode mismatch')
    candidates = {c['episode_id']:c for c in locked['candidates']}
    require(set(obs) == set(candidates) and len(obs) == 7, 'Validation inventory mismatch')
    retained = {e:[r['query_id'] for r in rows if r['episode_id'] == e and not r['scope_status'].startswith('exclude')] for e in obs}
    selected = {e for e, ids in retained.items() if len(ids) >= 4}
    require(selected == {e['episode_id'] for e in plan['episodes']}, 'Selection mismatch')
    require(not ({obs[e]['scenario'] for e in selected} & {e.split('::')[0] for e in locked['training_episodes']}), 'Training scenario overlap')
    require(set(plan['query_ids']) == {q for e in selected for q in retained[e]}, 'Retained query mismatch')
    expected_images = []
    for ep in plan['episodes']:
        eid = ep['episode_id']; o = obs[eid]
        require(set(ep['query_ids']) == set(retained[eid]) and ep['allocations'] == candidates[eid]['allocations'], 'Locked episode plan mismatch')
        for m in o['memories']:
            path = common.safe_path(m['path'])
            require(path.split('/')[2] == o['scenario'], 'Image scenario mismatch')
            expected_images.append(dict(episode_id=eid, image_id=m['image_id'], source_path=path))
    require(expected_images == plan['images'] and len({r['source_path'] for r in expected_images}) == 18, 'Image manifest mismatch')
    require(plan['counts'] == dict(scenarios=4, sessions=5, queries=22, images=18, pending_visual=8, allocations=56, endpoint_calls=88, singleton_calls=158), 'Unexpected plan counts')
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, default=Path('results/memgallery/prepared/validation'))
    p.add_argument('--lock', type=Path, default=Path('results/memgallery/validation_lock.json'))
    p.add_argument('--audit', type=Path, default=Path('results/memgallery/validation_scope_audit'))
    p.add_argument('--data', type=Path, default=Path('data/memgallery'))
    p.add_argument('--output', type=Path, default=Path.home() / 'Downloads/bamo_memgallery_validation_images.zip')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--local-only', action='store_true')
    a = p.parse_args(); plan = load_plan(a.prepared, a.lock, a.audit)
    print(json.dumps(plan['counts'], sort_keys=True))
    if a.plan:
        print('Locked validation image plan verified; no inference.')
        return
    if a.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'; output = Path(tmp) / 'mock.zip'
            for r in plan['images']:
                path = root / r['source_path']; path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (256, 128), 'blue').save(path)
            common.export(root, output, plan, False)
            with zipfile.ZipFile(output) as z:
                common.require(z.testzip() is None and len(z.namelist()) == 38, 'Mock archive mismatch')
                manifest = json.loads(z.read('manifest.json'))
                common.require(manifest['plan_sha256'] == common.sha(common.canonical(plan)), 'Plan hash mismatch')
                common.require(len(manifest['images']) == 18, 'Mock manifest mismatch')
            try:
                common.export(root, output, plan, False)
            except ValueError:
                pass
            else:
                raise AssertionError('Existing archive overwritten')
        print('Self-test passed: locked validation inputs, 18 mock image exports, manifest hashes, no overwrite.')
        return
    common.export(a.data, a.output, plan, not a.local_only)


if __name__ == '__main__':
    main()
