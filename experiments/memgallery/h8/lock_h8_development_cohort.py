#!/usr/bin/env python3
"""H8a: metadata-only selection of new sessions from H7 train scenarios.
No raw dialogue, target QA, image, model, validation, or test access.
This is session-disjoint exploratory development, not scenario-held-out testing.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

PROTOCOL = 'bamo-h8-development-cohort-v1'
SEED = 'BAMO-H8-2026-12-02-v1'
H7_COHORT_SHA = '7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
H7_INVENTORY_SHA = 'a6ab8f89181ea9e27bf9eae0ac1aec1f33446df1f4b9feffee47c743d21f6ff5'
H7F_SUMMARY_SHA = 'b48d33e95f84f5c6601ec588a1ea79573b11de3dcc390be69368aff1a831cca5'
SPLIT_SHA = 'f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d'
FIELDS = {'episode_id', 'scenario', 'session_id', 'rounds', 'images', 'eligible', 'reasons', 'scenario_rank', 'episode_rank'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_locked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f'Locked file hash mismatch: {path}')
    return json.loads(raw)


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def rank(kind, value):
    return sha(f'{SEED}|{kind}|{value}'.encode())


def select(inventory, cohort):
    scenarios = set(cohort['new_train_scenarios'])
    excluded = set(cohort['excluded_scenarios'])
    old = {r['episode_id'] for r in cohort['selected_episodes']}
    require(len(scenarios) == 5 and len(old) == 6, 'Unexpected H7 cohort size')
    require(not scenarios & excluded and scenarios | excluded == set(cohort['train_scenarios']), 'Train scenario partition mismatch')
    require(len(inventory) == cohort['total_new_raw_episodes'], 'Inventory size mismatch')
    seen, eligible, rows = set(), 0, []
    for r in inventory:
        require(set(r) == FIELDS, 'Unexpected inventory schema; metadata-only input required')
        eid, sc, sid = r['episode_id'], r['scenario'], r['session_id']
        require(all(isinstance(v, str) and v for v in (eid, sc, sid)), 'Invalid identity')
        require(sc in scenarios and eid == f'{sc}::{sid}' and eid not in seen, 'Unexpected or duplicate episode')
        seen.add(eid)
        require(type(r['rounds']) is int and type(r['images']) is int and min(r['rounds'],r['images']) >= 0, 'Invalid counts')
        ok = r['rounds'] >= 6 and 2 <= r['images'] <= 8
        require(type(r['eligible']) is bool and r['eligible'] == ok, 'Eligibility mismatch')
        require(isinstance(r['reasons'], list) and (not r['reasons']) == ok, 'Eligibility reason mismatch')
        eligible += int(ok)
        reasons = ([] if ok else ['h7_structural_ineligible']) + (['previous_h7_session'] if eid in old else [])
        rows.append(dict(episode_id=eid, scenario=sc, session_id=sid, rounds=r['rounds'], images=r['images'], eligible=not reasons, reasons=reasons, selection_rank=rank('episode',eid)))
    require(old <= seen and eligible == cohort['eligible_episodes'], 'H7 inventory counts mismatch')
    by_id = {r['episode_id']:r for r in inventory}
    for r in cohort['selected_episodes']:
        require({k:r[k] for k in FIELDS} == by_id[r['episode_id']], 'H7 selected metadata mismatch')
    ordered = sorted(scenarios, key=lambda s:(rank('scenario',s),s))
    counts = {s:sum(r['eligible'] and r['scenario']==s for r in rows) for s in ordered}
    selected = []
    if all(counts.values()):
        for i,s in enumerate(ordered,1):
            r=min((r for r in rows if r['scenario']==s and r['eligible']),key=lambda r:(r['selection_rank'],r['episode_id']))
            selected.append(dict(episode_alias=f'h8ep{i:02d}', **r))
    return sorted(rows,key=lambda r:r['episode_id']), counts, selected


def self_test():
    # Synthetic metadata, never synthetic research results.
    def row(sc,i,ok=True):
        return dict(episode_id=f'{sc}::D{i}',scenario=sc,session_id=f'D{i}',rounds=6 if ok else 5,images=2,eligible=ok,reasons=[] if ok else ['fewer_than_six_rounds'],scenario_rank='x',episode_rank='y')
    scs=[f'S{i}' for i in range(5)]
    inv=[row(s,i) for s in scs for i in range(4)] + [row(s,4,False) for s in scs]
    old=[row(s,0) for s in scs]+[row(scs[0],1)]
    c=dict(new_train_scenarios=scs,excluded_scenarios=['excluded'],train_scenarios=scs+['excluded'],selected_episodes=old,total_new_raw_episodes=len(inv),eligible_episodes=20)
    a=select(inv,c)
    require(a==select(list(reversed(inv)),c),'Order invariance failed')
    require(len(a[2])==5 and not {r['episode_id'] for r in a[2]} & {r['episode_id'] for r in old},'Session exclusion failed')
    require(len({r['scenario'] for r in a[2]})==5,'Scenario balancing failed')
    smaller=[r for r in inv if r['scenario']!=scs[1] or r['episode_id']==f'{scs[1]}::D0']
    c2=dict(c,total_new_raw_episodes=len(smaller),eligible_episodes=sum(r['eligible'] for r in smaller))
    require(not select(smaller,c2)[2],'No-replacement test failed')
    try:
        select([dict(inv[0],answer='DO_NOT_READ')]+inv[1:],c)
    except ValueError:
        pass
    else:
        raise AssertionError('Unexpected field accepted')
    print('H8 cohort self-test passed: deterministic selection, session exclusion, scenario balancing, no replacement, metadata-only schema. No inference.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--cohort',type=Path,default=Path('results/memgallery/history_evaluation_cohort_v2'))
    p.add_argument('--risk-summary',type=Path,default=Path('results/memgallery/h7f_transfer_risk_v1/summary.json'))
    p.add_argument('--split-lock',type=Path,default=Path('results/memgallery/structural_audit/scenario_split.json'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/h8_development_cohort_v1'))
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test(); return
    root=a.root.resolve(); out=root/a.output; cohort=root/a.cohort
    require(not out.exists(),'Output already exists; never overwrite a cohort lock')
    h7=read_locked(cohort/'summary.json',H7_COHORT_SHA)
    require(h7['protocol']=='bamo-h7-cohort-lock-v2' and h7['status']=='locked','Expected locked H7 cohort')
    require(h7['output_hashes']['inventory.json']==H7_INVENTORY_SHA and h7['split_lock_sha256']==SPLIT_SHA,'H7 source lock mismatch')
    inv=read_locked(cohort/'inventory.json',H7_INVENTORY_SHA)
    risk=read_locked(root/a.risk_summary,H7F_SUMMARY_SHA)
    require(risk['protocol']=='bamo-h7f-posthoc-transfer-risk-v1' and risk['model_calls']==0,'H7f scope mismatch')
    split=read_locked(root/a.split_lock,SPLIT_SHA)
    require(sorted(s for s,v in split['membership'].items() if v=='train')==sorted(h7['train_scenarios']),'Original train membership changed')
    rows,counts,selected=select(inv,h7)
    summary=dict(protocol=PROTOCOL,status='h8_development_sessions_locked' if selected else 'insufficient_remaining_sessions',scope='post-H7 exploratory development; original train only; session-disjoint from H7 selected episodes, scenario-overlapping; not independent held-out evaluation',selection_seed=SEED,requested_episodes=5,selected_episodes=selected,eligible_remaining=sum(counts.values()),eligible_per_scenario=counts,excluded_h7_episodes=sorted(r['episode_id'] for r in h7['selected_episodes']),excluded_earlier_development_scenarios=sorted(h7['excluded_scenarios']),source_locks=dict(h7_cohort_sha256=H7_COHORT_SHA,h7_inventory_sha256=H7_INVENTORY_SHA,h7f_summary_sha256=H7F_SUMMARY_SHA,split_lock_sha256=SPLIT_SHA),script_sha256=sha(Path(__file__).read_bytes()),model_calls=0,raw_dialogue_files_opened=0,target_qa_files_opened=0,validation_test_dialogue_files_opened=0,policy=dict(eligibility='at least six rounds; two to eight images; exclude all six H7 sessions',selection='one per each of five H7 train scenarios; fixed SHA256 rank; no replacement if any scenario lacks candidates',next_lock='allocation pool and probe comparison protocol before generation; no target QA access'))
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'lock'; stage.mkdir()
        dump(stage/'inventory.json',rows)
        dump(stage/'selected_episodes.json',selected)
        summary['output_hashes']={f.name:sha(f.read_bytes()) for f in sorted(stage.iterdir())}
        dump(stage/'summary.json',summary)
        stage.rename(out)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    if not selected:
        raise SystemExit(2)

if __name__=='__main__':
    main()
