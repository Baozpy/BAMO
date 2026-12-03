#!/usr/bin/env python3
"""H7a v2: expand history-only cohort within the original locked train split.
No inference, no evaluation_queries files, no validation/test dialogue files.
Raw train JSON is parsed, but only dialogue fields are used; QA fields are ignored.
"""
import argparse
import json
import tempfile
from pathlib import Path, PurePosixPath
import lock_history_evaluation_cohort as v1

PROTOCOL = 'bamo-h7-cohort-lock-v2'
V1_SHA = '1a0c0da9245c49c268c1a48480df53f850a9f51e2dc90a206b452bec508fd85b'
N = 6
require, sha, dump = v1.require, v1.sha, v1.dump


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def image_path(p):
    require(isinstance(p, str) and p == p.strip(), 'Invalid image path')
    require(not any(c in p for c in '\\:%?#') and not any(ord(c) < 32 or ord(c) == 127 for c in p), 'Unsafe image path')
    if p.startswith('../image/'):
        p = 'data/image/' + p[len('../image/'):]
    parts = p.split('/')
    require(parts[:2] == ['data', 'image'] and len(parts) >= 4 and all(x not in ('', '.', '..') for x in parts), 'Unexpected image path')
    return PurePosixPath(*parts).as_posix()


def history_only(doc, scenario):
    out = []
    for session in doc['multi_session_dialogues']:
        sid = session['session_id']
        require(isinstance(sid, str) and sid, 'Invalid session ID')
        history, memories, seen = [], {}, set()
        for r in session['dialogues']:
            rid = r['round']
            require(rid not in seen, f'Duplicate round: {scenario}::{sid}')
            seen.add(rid)
            ids, paths = r.get('image_id', []), r.get('input_image', [])
            require(isinstance(ids, list) and isinstance(paths, list) and len(ids) == len(paths) and len(ids) == len(set(ids)), 'Invalid image mapping')
            require(all(isinstance(r[k], str) for k in ('user', 'assistant')), 'Non-text history')
            for iid, p in zip(ids, paths):
                p = image_path(p)
                m = memories.setdefault(iid, dict(image_id=iid, path=p, first_round=rid, rounds=[]))
                require(m['path'] == p, 'Inconsistent image path')
                m['rounds'].append(rid)
            history.append(dict(round=rid, user=r['user'], assistant=r['assistant'], image_ids=ids))
        out.append(dict(episode_id=f'{scenario}::{sid}', scenario=scenario, session_id=sid, history=history, memories=list(memories.values())))
    return out


def choose(inventory):
    grouped = {}
    for row in inventory:
        if row['eligible']:
            grouped.setdefault(row['scenario'], []).append(row)
    scenarios = sorted(grouped, key=lambda s: (v1.rank('scenario', s), s))
    for rows in grouped.values():
        rows.sort(key=lambda r: (r['episode_rank'], r['episode_id']))
    if len(scenarios) >= N:
        mode = 'six_distinct_scenarios'
        candidates = [grouped[s][0] for s in scenarios[:N]]
    elif len(scenarios) >= 2 and sum(map(len, grouped.values())) >= N:
        mode = 'six_episodes_clustered_by_scenario'
        candidates = []
        depth = 0
        while len(candidates) < N:
            for s in scenarios:
                if depth < len(grouped[s]):
                    candidates.append(grouped[s][depth])
                    if len(candidates) == N:
                        break
            depth += 1
    else:
        return 'insufficient_eligible_histories', []
    return mode, [dict(episode_alias=f'ep{i:02d}', **r) for i, r in enumerate(candidates, 1)]


def verify_prior(root, prior, train_audit):
    require(sha(Path(v1.__file__).read_bytes()) == V1_SHA, 'V1 selector source hash mismatch')
    summary, summary_sha = load(prior/'summary.json')
    inv, inv_sha = load(prior/'inventory.json')
    require(summary['protocol'] == v1.PROTOCOL and summary['status'] == 'insufficient_eligible_scenarios' and not summary['selected_episodes'], 'Expected original unsuccessful V1 lock')
    require(summary['inventory_sha256'] == inv_sha and summary['selection_script_sha256'] == V1_SHA, 'V1 provenance mismatch')
    require(summary['policy'] == v1.policy(), 'V1 policy changed')
    excluded = v1.excluded_from_audit(train_audit)
    require(sorted(excluded) == summary['excluded_scenarios'], 'Development exclusions changed')
    actual = {n:sha((root/'experiments/memgallery'/n).read_bytes()) for n in v1.SCRIPT_HASHES}
    require(actual == v1.SCRIPT_HASHES == summary['frozen_script_hashes'], 'Frozen source hash mismatch')
    prepared = root/'results/memgallery/prepared/train'
    cfg, cfg_sha = load(prepared/'config.json')
    obs, obs_sha = load(prepared/'observations.json')
    require(cfg['split'] == 'train' and cfg_sha == summary['prepared_config_sha256'] and obs_sha == summary['observations_sha256'], 'Prepared train changed since V1')
    rebuilt, _, selected = v1.select(obs, excluded)
    require(rebuilt == inv and not selected, 'V1 inventory replay mismatch')
    return summary, summary_sha, cfg, obs, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--train-audit', type=Path)
    p.add_argument('--prior', type=Path, default=Path('results/memgallery/history_evaluation_cohort_v1'))
    p.add_argument('--split-lock', type=Path, default=Path('results/memgallery/structural_audit/scenario_split.json'))
    p.add_argument('--output', type=Path)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test(); return
    if a.train_audit is None or a.output is None:
        p.error('--train-audit and --output are required')
    require(not a.output.exists(), 'Do not overwrite an evaluation lock')
    root = a.root.resolve()
    prior = root/a.prior
    old, old_sha, cfg, prepared, excluded = verify_prior(root, prior, a.train_audit)
    lock, lock_sha = load(root/a.split_lock)
    require(lock_sha == cfg['split_sha256'] and lock['revision'] == cfg['revision'] and lock['hashes'] == cfg['source_hashes'], 'Original split lock mismatch')
    train = sorted(s for s, split in lock['membership'].items() if split == 'train')
    require({o['scenario'] for o in prepared} <= set(train), 'Prepared train membership mismatch')
    eligible_train = [s for s in train if s not in excluded]
    observations, source_hashes = [], {}
    for s in eligible_train:
        require(Path(s).name == s and s not in ('.','..'), 'Unsafe scenario name')
        name = s+'.json'
        doc, digest = load(root/'data/memgallery/data/dialog'/name)
        require(digest == lock['hashes'][name], f'Raw train file changed: {name}')
        source_hashes[name] = digest
        observations.extend(history_only(doc, s))
    raw_by_id = {o['episode_id']:o for o in observations}
    require(len(raw_by_id) == len(observations), 'Duplicate raw episode')
    for o in prepared:
        if o['scenario'] in eligible_train:
            require(raw_by_id.get(o['episode_id']) == o, f'Prepared/raw history mismatch: {o["episode_id"]}')
    inventory, scenarios, _ = v1.select(observations, excluded)
    mode, selected = choose(inventory)
    selected_obs = [raw_by_id[r['episode_id']] for r in selected]
    counts = {s:sum(r['scenario']==s for r in selected) for s in scenarios}
    policy = v1.policy()
    policy['scope'] = 'original train split; scenario-disjoint from documented development; exploratory within-dataset cross-episode evaluation, not an untouched test'
    policy['eligibility']['one_episode_per_scenario'] = mode == 'six_distinct_scenarios'
    policy['selection_rule'] = 'same V1 SHA256 ranks; six distinct scenarios when possible, otherwise round-robin across eligible scenarios for six episodes; at least two scenarios required; no post-selection replacement'
    policy['metrics']['aggregation'] = 'mean seeds within episode, then mean episodes within scenario, then equal-weight macro across scenarios; report every episode and failures separately'
    policy['target_transfer'] = 'separate subset and locked target protocol; no assumption that additional raw histories have eligible target QAs'
    summary = dict(protocol=PROTOCOL, status='locked' if selected else mode, design=mode, prior_summary_sha256=old_sha, split_lock_sha256=lock_sha, train_audit_sha256=old['train_audit_sha256'], frozen_script_hashes=old['frozen_script_hashes'], selection_script_sha256=sha(Path(__file__).read_bytes()), train_scenarios=train, excluded_scenarios=sorted(excluded), new_train_scenarios=eligible_train, source_hashes=source_hashes, total_new_raw_episodes=len(inventory), eligible_episodes=sum(r['eligible'] for r in inventory), eligible_scenarios=len(scenarios), requested_episodes=N, selected_episodes=selected, selected_per_scenario=counts, model_calls=0, policy=policy)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp)/'lock'; stage.mkdir()
        dump(stage/'inventory.json', inventory)
        if selected:
            dump(stage/'selected_episodes.json', selected)
            dump(stage/'observations.json', selected_obs)
        summary['output_hashes'] = {f.name:sha(f.read_bytes()) for f in sorted(stage.iterdir())}
        dump(stage/'summary.json', summary)
        stage.rename(a.output)
    print('Status:', summary['status'], '| design:', mode, '| eligible scenarios:',len(scenarios),'| eligible episodes:',summary['eligible_episodes'],'| selected:',len(selected))
    for r in selected:
        print(r['episode_alias'],r['episode_id'],'rounds',r['rounds'],'images',r['images'])
    print('Saved:',a.output,'| no model calls; no validation/test dialogue files; target QA fields ignored')
    if not selected: raise SystemExit(2)


def self_test():
    def sample(s, n):
        return [dict(scenario=s,episode_id=f'{s}::D{i}',session_id=f'D{i}',eligible=True,episode_rank=v1.rank('episode',f'{s}::D{i}')) for i in range(n)]
    many = sum([sample(f'S{i}',3) for i in range(8)],[])
    mode, rows=choose(many)
    assert mode=='six_distinct_scenarios' and len({r['scenario'] for r in rows})==6
    assert choose(list(reversed(many)))==(mode,rows)
    clustered=sample('S1',5)+sample('S2',5)
    mode, rows=choose(clustered)
    assert mode=='six_episodes_clustered_by_scenario' and len(rows)==6
    assert all(sum(r['scenario']==s for r in rows)==3 for s in ('S1','S2'))
    assert choose(list(reversed(clustered)))==(mode,rows)
    assert choose(sample('S1',10))[1]==[] and choose(sample('S1',2)+sample('S2',3))[1]==[]
    assert len(choose(sample('S1',1)+sample('S2',5))[1])==6
    raw={'human-annotated QAs':[{'answer':'DO_NOT_EXPORT'}], 'multi_session_dialogues':[{'session_id':'D1','dialogues':[{'round':'R1','user':'u','assistant':'a','image_id':['I'],'input_image':['../image/S/x.jpg']}]}]}
    obs=history_only(raw,'S')
    assert 'DO_NOT_EXPORT' not in json.dumps(obs) and obs[0]['memories'][0]['path']=='data/image/S/x.jpg'
    try: image_path('../image/../x.jpg')
    except ValueError: pass
    else: raise AssertionError('Unsafe path accepted')
    print('H7 v2 cohort selection self-tests passed.')

if __name__=='__main__':
    main()
