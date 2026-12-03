#!/usr/bin/env python3
"""H7a: freeze a new train-scenario cohort before probe generation or rewards.
No model calls; no target-QA files or locked test archive opened.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

PROTOCOL = 'bamo-h7-cohort-lock-v1'
SEED = 'BAMO-H7-2026-11-30-v1'
N = 6
TRAIN_AUDIT_SHA = 'cdef8abd298112fe9be9133cfd17a6a129f3591a9d79cece97840eb700bc3c13'
DEVELOPMENT = {
    'Architecture_Art_Culture_Exhibition_Technology',
    'Baking_Dessert_Daily_Life_Skill',
    'Education_Career_Research_Lifestyle',
    'Nature_Economics_Programming_Student_Life',
    'Python_Botany_AI_Student_Life',
}
SCRIPT_HASHES = {
    'evaluate_history_oracle_replay.py': 'b838e46322ce5d7eaafd53fde666632ac257381de060c238c6f95900166d3768',
    'evaluate_history_dual_objective.py': '28f26b4ac7b48c83a8bc6a1a7e4b5f60ccb9a9ccbb10a036e7b71d876247ee3b',
    'evaluate_history_joint_batch.py': 'ef6ff3a5d35c6cfdaa12b517f85410d1b4fb98d5b0088459120b869836335fc1',
    'evaluate_history_cost_aware.py': 'e2518fe2d5a8a89b2697da14408da29b3a15840ffe150c5606b716c28142a839',
    'generate_history_probes_v2.py': '07e0962a3d7365c7077cd5b8b393dd6a40f3a5d17952ff3d127ef6278b275fd4',
    'generate_history_probes_v3.py': '3d8e42e26f6941e7e2cd5649b3768beed91edf924643dfdd104a9588ecd18841',
    'audit_history_probes.py': 'ddd69b18e1eabc7ef913fea3c03ef33df7d26b96451421d0e75208455a197954',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rank(kind, value):
    return sha(f'{SEED}|{kind}|{value}'.encode())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+'\n', encoding='utf-8')


def excluded_from_audit(path):
    require(path.name == 'bamo_step26c4_structured_utility.zip', 'Only the documented development train audit is accepted')
    require(sha(path.read_bytes()) == TRAIN_AUDIT_SHA, 'Train audit SHA mismatch')
    excluded = set(DEVELOPMENT)
    with zipfile.ZipFile(path) as z:
        with z.open('results/scored_predictions.csv') as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline=''))
            require('episode_id' in reader.fieldnames, 'Missing episode ID column')
            for row in reader:
                eid = row['episode_id']
                require('::' in eid, 'Invalid episode ID')
                excluded.add(eid.split('::', 1)[0])
    return excluded


def select(observations, excluded):
    require(isinstance(observations, list), 'Expected observations list')
    inventory, by_scenario, ids = [], {}, set()
    for o in observations:
        eid, scenario, session = o['episode_id'], o['scenario'], o['session_id']
        require(all(isinstance(v, str) and v for v in (eid, scenario, session)), 'Invalid episode metadata')
        require(eid == f'{scenario}::{session}' and eid not in ids, 'Episode identity mismatch or duplicate')
        ids.add(eid)
        h, m = o['history'], o['memories']
        require(isinstance(h, list) and isinstance(m, list), 'Malformed history')
        rounds, images = len(h), len(m)
        require(len({x['round'] for x in h}) == rounds and len({x['image_id'] for x in m}) == images, 'Duplicate history units')
        known_images = {x['image_id'] for x in m}
        require(all(set(r['image_ids']) <= known_images for r in h), 'Invalid image reference')
        reasons = []
        if scenario in excluded: reasons.append('previous_development_scenario')
        if rounds < 6: reasons.append('fewer_than_six_rounds')
        if not 2 <= images <= 8: reasons.append('outside_two_to_eight_images')
        item = dict(episode_id=eid, scenario=scenario, session_id=session, rounds=rounds, images=images,
                    scenario_rank=rank('scenario', scenario), episode_rank=rank('episode', eid), eligible=not reasons, reasons=reasons)
        inventory.append(item)
        if not reasons: by_scenario.setdefault(scenario, []).append(item)
    scenarios = sorted(by_scenario, key=lambda s: (rank('scenario', s), s))
    candidates = [min(by_scenario[s], key=lambda o: (o['episode_rank'], o['episode_id'])) for s in scenarios[:N]]
    # Never silently reduce the planned cohort or replace missing episodes.
    selected = [dict(episode_alias=f'ep{i:02d}', **item) for i,item in enumerate(candidates, 1)] if len(candidates) == N else []
    return sorted(inventory, key=lambda o: o['episode_id']), scenarios, selected


def policy():
    return {
        'scope': 'scenario-disjoint from documented H5/H6 and structured train development; drawn from existing prepared train split, not a new dataset or untouched benchmark test',
        'cohort_size': N, 'selection_seed': SEED,
        'eligibility': {'minimum_rounds': 6, 'minimum_images': 2, 'maximum_images': 8, 'one_episode_per_scenario': True},
        'selection_rule': 'SHA256 rank scenarios, then episodes within scenario; no target QA text, reward, image quality, or probe yield used; no replacement after selection',
        'primary_reward': 'answer correctness, two fixed binary criteria per audited probe; unresolved criterion remains an interval; no forced exact score',
        'secondary_reward': 'only separately specified and audited evidence availability constraints; same known structure for all acquisition methods',
        'probe_generation': {'model': 'qwen3.5:27b', 'model_digest': '7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e', 'context': 16384, 'max_tokens': 4096, 'temperature': 0, 'seed': 2026, 'think': False, 'v2_methods': ['uniform_evidence','direct_generation','structured_evidence'], 'v2_slots_per_method': 6, 'v3_slots': 6, 'retries': 0, 'min_unique_audited_probes': 3, 'rule': 'review every proposed probe, deduplicate before observing reward; retain all unique passing probes; report unusable episodes and denominator, do not replace'},
        'answer_model': {'name': 'qwen3.5:27b', 'digest': '7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e', 'num_ctx': 8192, 'num_predict': 512, 'temperature': 0, 'seed': 2026, 'think': False},
        'acquisition': {'rho': .5, 'epsilon_numeric': 1e-10, 'batch_size': 5, 'shortlist': 8, 'fantasies': 12, 'planning_prior': [0,.5,1], 'planning_prior_probs': 'independent uniform', 'objective_weights': [.5,.5], 'methods': [{'name': 'random', 'batch_size':5, 'seeds':list(range(100))}, {'name':'balanced','batch_size':5,'seeds':list(range(100))}, {'name':'weighted','batch_size':5,'seeds':[0]}, {'name':'weighted_then_max','batch_size':5,'seeds':[0]}, {'name':'weighted_then_max','batch_size':1,'seeds':[0]}, {'name':'additive_mc','batch_size':5,'seeds':list(range(10))}, {'name':'joint_mc','batch_size':5,'seeds':list(range(10))}], 'cost_ratio_policy': 'not primary; H6g negative control retained'},
        'metrics': {'primary': 'calls to all-budget exact certification / full matrix cells', 'secondary': ['max gap AUC','weighted gap AUC','weighted and maximum actual excess regret AUC','calls to max gap <= 0.05 and <= 0.10','recorded tokens and inference seconds to certification','probe generation and semantic audit yield','unusable episode count'], 'horizon': 'full episode matrix cell count, also report raw calls and actual recorded costs', 'aggregation': 'average seed results within episode, then macro across distinct scenarios; show every episode; report failures separately', 'inference': 'no claims of independence across seeds; cohort is exploratory, not final test'},
        'future_locks': ['freeze allocation construction and exact budget/rendering protocol before reward acquisition', 'freeze probe inventory and two-criterion rubrics after blinded semantic audit and before reward acquisition', 'freeze target evaluation protocol before accessing target QA text or rewards'],
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--train-audit',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        def example(s,i,n=6,m=2):
            return dict(episode_id=f'{s}::D{i}',scenario=s,session_id=f'D{i}',history=[dict(round=f'R{r}',image_ids=[]) for r in range(n)],memories=[dict(image_id=f'I{j}') for j in range(m)])
        obs=[example(f'S{s}',i) for s in range(8) for i in range(2)]+[example('blocked',0),example('short',0,2),example('wide',0,6,9)]
        v,sc,sel=select(obs,{'blocked'})
        assert len(sel)==6 and len({o['scenario'] for o in sel})==6 and sel==select(list(reversed(obs)),{'blocked'})[2]
        assert all(o['scenario'] not in {'blocked','short','wide'} for o in sel)
        assert select([example('S',0)],set())[2]==[]
        try: select([obs[0],obs[0]],set())
        except ValueError: pass
        else: raise AssertionError('Duplicate accepted')
        print('H7 cohort selection self-tests passed.'); return
    if a.train_audit is None or a.output is None: p.error('--train-audit and --output required')
    require(not a.output.exists(), 'Output already exists; do not overwrite an evaluation lock')
    root=a.root.resolve(); prepared=root/'results/memgallery/prepared/train'
    cfg_raw=(prepared/'config.json').read_bytes(); cfg=json.loads(cfg_raw)
    require(cfg['split']=='train', 'Not prepared train split')
    raw=(prepared/'observations.json').read_bytes(); observations=json.loads(raw)
    excluded=excluded_from_audit(a.train_audit)
    actual={name:sha((root/'experiments/memgallery'/name).read_bytes()) for name in SCRIPT_HASHES}
    require(actual==SCRIPT_HASHES, 'Frozen H6 or probe generator source hash mismatch: '+str([k for k in actual if actual[k]!=SCRIPT_HASHES[k]]))
    inventory, scenarios, selected=select(observations,excluded)
    summary=dict(protocol=PROTOCOL,status='locked' if selected else 'insufficient_eligible_scenarios',observations_sha256=sha(raw),prepared_config_sha256=sha(cfg_raw),train_audit_sha256=TRAIN_AUDIT_SHA,selection_script_sha256=sha(Path(__file__).read_bytes()),frozen_script_hashes=actual,excluded_scenarios=sorted(excluded),total_episodes=len(inventory),total_scenarios=len({x['scenario'] for x in inventory}),eligible_episodes=sum(x['eligible'] for x in inventory),eligible_scenarios=len(scenarios),requested_episodes=N,selected_episodes=selected,model_calls=0,policy=policy())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage=Path(tmp)/'lock'; stage.mkdir(); dump(stage/'inventory.json',inventory)
        summary['inventory_sha256']=sha((stage/'inventory.json').read_bytes())
        if selected:
            dump(stage/'selected_episodes.json',selected)
            summary['selected_episodes_sha256']=sha((stage/'selected_episodes.json').read_bytes())
        dump(stage/'summary.json',summary); stage.rename(a.output)
    print('Status:',summary['status'],'| eligible scenarios:',len(scenarios),'| selected:',len(selected))
    for s in selected: print(s['episode_alias'],s['episode_id'],'rounds',s['rounds'],'images',s['images'])
    print('Saved:',a.output,'| no model calls, no target QA or test access')
    if not selected: raise SystemExit(2)

if __name__=='__main__': main()
