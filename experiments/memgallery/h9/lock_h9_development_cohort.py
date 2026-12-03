#!/usr/bin/env python3
"""H9a metadata-only cohort and experiment-design lock. No model calls or QA access."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

PROTOCOL = 'bamo-h9-development-cohort-v1'
SEED = 'BAMO-H9-2026-12-02-v1'
HASHES = {
    'h7_summary': '7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd',
    'h7_inventory': 'a6ab8f89181ea9e27bf9eae0ac1aec1f33446df1f4b9feffee47c743d21f6ff5',
    'h8_summary': '1163d1564a6c9510dece992c611d8de8a2f392eeb88777acabdca04158e4f63f',
    'h8_inventory': '68275a853dd60bf7cbe8407c709fbf9c9f97d6c44cf746aaaec39dfde312e7d2',
    'h8_selected': 'e351655825b5f19224005df96042fedca4da5864adffe1eb14461f97fad567c0',
    'split': 'f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d',
    'h8_joint_summary': '2615e6ae343462c2df6cab3663d0a8e2fbbcdab67145b69259973cdc8dfcd7dd',
    'h8_joint_analysis': 'fa8c9bf98a8582e451838d2cd8fc8d2f0e3982e529aeb18414a1356a264f75ce',
    'h8_diagnostics': '189fb3e666204ff8fc371a715661c0e48b4a23bb085cd51e99031e323f58dbf0',
}
H7_FIELDS = {'episode_id','scenario','session_id','rounds','images','eligible','reasons','scenario_rank','episode_rank'}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read_locked(path, key):
    expected = HASHES[key]
    require(len(expected) == 64 and all(c in "0123456789abcdef" for c in expected),
            f"Invalid locked SHA256 constant for {key}: {expected}")
    raw = path.read_bytes()
    actual = sha(raw)
    require(actual == expected,
            f"{key} SHA256 mismatch: {path}\nExpected: {expected}\nActual:   {actual}")
    return json.loads(raw)

def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8')

def rank(kind, value):
    return sha(f'{SEED}|{kind}|{value}'.encode())

def select(inv, h7, h8):
    scenarios = set(h7['new_train_scenarios'])
    old7 = {r['episode_id'] for r in h7['selected_episodes']}
    old8 = {r['episode_id'] for r in h8['selected_episodes']}
    require(len(scenarios)==5 and len(old7)==6 and len(old8)==5 and not old7 & old8, 'Prior cohort inventory mismatch')
    require(scenarios.isdisjoint(h7['excluded_scenarios']) and scenarios | set(h7['excluded_scenarios']) == set(h7['train_scenarios']), 'Scenario partition mismatch')
    require(len(inv)==h7['total_new_raw_episodes'], 'H7 inventory size mismatch')
    rows, seen = [], set()
    for r in inv:
        require(set(r)==H7_FIELDS,'Metadata schema mismatch')
        s, sid, eid = r['scenario'],r['session_id'],r['episode_id']
        require(all(isinstance(v,str) and v for v in (s,sid,eid)) and s in scenarios and eid==f'{s}::{sid}' and eid not in seen,'Invalid episode identity')
        seen.add(eid)
        n,m=r['rounds'],r['images']
        require(type(n) is int and type(m) is int and min(n,m)>=0,'Invalid inventory counts')
        require(type(r['eligible']) is bool and r['eligible']==(n>=6 and 2<=m<=8),'H7 eligibility mismatch')
        reasons=[]
        if not r['eligible']: reasons.append('h7_structural_ineligible')
        if eid in old7: reasons.append('previous_h7_session')
        if eid in old8: reasons.append('previous_h8_session')
        if not 2<=m<=3: reasons.append('outside_h9_exact_grid_image_limit')
        rows.append(dict(episode_id=eid,scenario=s,session_id=sid,rounds=n,images=m,eligible=not reasons,reasons=reasons,selection_rank=rank('episode',eid)))
    require(old7|old8 <= seen,'Prior sessions missing from metadata')
    require(sum(r['eligible'] for r in inv)==h7['eligible_episodes'],'H7 eligible count mismatch')
    by={r['episode_id']:r for r in inv}
    for r in h7['selected_episodes']+h8['selected_episodes']:
        require(all(r[k]==by[r['episode_id']][k] for k in ('scenario','session_id','rounds','images')),'Prior metadata mismatch')
    order=sorted(scenarios,key=lambda s:(rank('scenario',s),s))
    counts={s:sum(r['eligible'] and r['scenario']==s for r in rows) for s in order}
    selected=[]
    if all(counts.values()):
        for j,s in enumerate(order,1):
            r=min((r for r in rows if r['eligible'] and r['scenario']==s),key=lambda r:(r['selection_rank'],r['episode_id']))
            selected.append(dict(episode_alias=f'h9ep{j:02d}',**r))
    return sorted(rows,key=lambda r:r['episode_id']),counts,selected

def design(selected):
    planned=[dict(episode_alias=r['episode_alias'],images=r['images'],allocations=3**r['images'],requested_visual_probes=2*r['images'],max_reward_cells=2*r['images']*3**r['images'],max_common_calibration_cells=6*r['images']) for r in selected]
    return dict(
        scope='new original-train sessions in the same five scenarios; exploratory session-disjoint development; no validation/test or unknown target QA access',
        selection=dict(seed=SEED,eligibility='at least 6 rounds; 2 or 3 images; exclude all H7 and H8 selected sessions and earlier five development scenarios',rule='one per each of five scenarios by SHA256 rank; no replacement; halt if any scenario has no eligible episode'),
        allocation=dict(text='full historical text held constant',image_states={'D':'drop','L':'JPEG max side 128','M':'JPEG max side 512'},encoding='EXIF transpose, RGB, LANCZOS thumbnail without upscale, JPEG quality 90; record actual bytes, dimensions and hashes',cost='retained user/assistant UTF-8 bytes plus actual retained JPEG bytes; fixed scaffold excluded as in H8',grid='all 3^m states, image order locked before inference',budgets='all unique memory byte costs, with byte-width-weighted integral over [full-text bytes, all-M bytes]; terminal endpoint separately; report original all-L budget region separately'),
        proxies=dict(request='two distinct visual propositions per image, grounded in original image alone; no target QA fields',generation='one fixed generation request per image, no retries or replacement; exact prompt and generation schema lock in H9b before generation',review='blind semantic validation before reward inference; original image sufficiency and distinct propositions; reject duplicates, preserve zero-yield episodes',weights='equal weight among unique accepted propositions within episode; equal scenario weight; report zero-yield episodes explicitly (no reward optimization metric when no valid query)'),
        evaluation=dict(primary='nominal expected proxy reward and finite-pool simple regret; no target performance claim',certificate='max(0,max_{b != a, feasible}(U_upper(b)-U_lower(a))); singleton feasible set has zero; select minimum certificate; ties lower cost then lexicographic allocation',common_initial='for each accepted query, observe target-only D, L, M with all other images D; count these 3Q cells in every method cost',unknown_intervals='[0,1] until exact scoring; uncertain scores retain intervals; no prior-based narrowing',prior='target singleton reward at matching quality; fixed mixture 0.5 point mass at prior + 0.5 uniform over {0,0.5,1}; exact calibration needed for this replay; no fitting to H8 outcomes',methods=['uniform random remaining-cell order (20 fixed SHA256 seeds)','singleton-only fixed policy (no extra acquisitions)','certificate-witness weighted acquisition','one-step expected byte-weighted certificate reduction using fixed prior'],acquisition='sequential observation, reveal only selected cells; use common initial exact observations; match total calls including calibration; exact method formulas, tie rules and seeds locked before H9 reward collection',checkpoints='common initial; 25/50/75/100 percent of remaining cells (ceil); report total calls, tokens and seconds; no free calibration',metrics=['byte-weighted actual simple regret','byte-weighted certificate','maximum regret','actual reward','fraction of calls to reach certificate tolerance (report censoring)','full matrix MAE as secondary only','equal-budget binary and quality oracle comparison'],aggregation='mean random seeds within episode then equal scenario macro; report each episode; no treating cells as independent trials',transfer='separate target inventory and protocol after proxy policy lock; no Step26D access'),
        limits=dict(episodes=planned,total_allocations=sum(r['allocations'] for r in planned),max_requested_probes=sum(r['requested_visual_probes'] for r in planned),max_reward_calls=sum(r['max_reward_cells'] for r in planned),max_common_calibration_cells=sum(r['max_common_calibration_cells'] for r in planned),note='upper bounds assuming every requested probe passes; full oracle acquisition is not authorized by this metadata lock'),
        deviations='1024 omitted prospectively for this development design based on H8; expanded budgets not equal to original low-budget setting; full text fixed; no claim of text-image joint competition or population generalization')

def self_test():
    scs=[f'S{i}' for i in range(5)]
    def r(s,j,m=2,n=6):
        ok=n>=6 and 2<=m<=8
        return dict(episode_id=f'{s}::D{j}',scenario=s,session_id=f'D{j}',rounds=n,images=m,eligible=ok,reasons=[] if ok else ['ineligible'],scenario_rank='x',episode_rank='y')
    inv=[r(s,j,4 if j==3 else 2) for s in scs for j in range(5)]
    h7=dict(new_train_scenarios=scs,excluded_scenarios=['X'],train_scenarios=scs+['X'],selected_episodes=[r(s,0) for s in scs]+[r(scs[0],1)],total_new_raw_episodes=len(inv),eligible_episodes=len(inv))
    h8=dict(selected_episodes=[r(s,2) for s in scs])
    a=select(inv,h7,h8)
    require(a==select(inv[::-1],h7,h8),'Order invariance')
    require(len(a[2])==5 and all(x['session_id']!='D3' for x in a[2]),'Selection or image limit')
    require(design(a[2])['limits']['max_reward_calls']==180,'Grid accounting')
    smaller=[x for x in inv if x['scenario']!=scs[0] or x['session_id']!='D4']
    h7b=dict(h7,total_new_raw_episodes=len(smaller),eligible_episodes=len(smaller))
    require(not select(smaller,h7b,h8)[2],'No replacement')
    try: select([dict(inv[0],question='not allowed')]+inv[1:],h7,h8)
    except ValueError: pass
    else: raise AssertionError('Schema rejection failed')
    print('H9a self-test passed: deterministic ranks, exclusions, 2–3 image cap, no replacement, metadata-only schema and exact grid accounting. No inference.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/h9_development_cohort_v1'))
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    root=a.root.resolve(); base=root/'results/memgallery'; out=root/a.output
    require(not out.exists(),'Output already exists; do not overwrite cohort lock')
    h7=read_locked(base/'history_evaluation_cohort_v2/summary.json','h7_summary')
    inv=read_locked(base/'history_evaluation_cohort_v2/inventory.json','h7_inventory')
    h8=read_locked(base/'h8_development_cohort_v1/summary.json','h8_summary')
    h8inv=read_locked(base/'h8_development_cohort_v1/inventory.json','h8_inventory')
    h8sel=read_locked(base/'h8_development_cohort_v1/selected_episodes.json','h8_selected')
    split=read_locked(base/'structural_audit/scenario_split.json','split')
    js=read_locked(base/'h8_joint_quality_v1/summary.json','h8_joint_summary')
    ja=read_locked(base/'h8_joint_quality_v1/analysis.json','h8_joint_analysis')
    diag=read_locked(base/'h8_quality_interaction_diagnosis_v1/diagnostics.json','h8_diagnostics')
    require(h7['protocol']=='bamo-h7-cohort-lock-v2' and h7['status']=='locked','H7 status')
    require(h7['output_hashes']['inventory.json']==HASHES['h7_inventory'] and h7['split_lock_sha256']==HASHES['split'],'H7 lock linkage')
    require(h8['protocol']=='bamo-h8-development-cohort-v1' and h8['status']=='h8_development_sessions_locked','H8 status')
    require(h8['source_locks']['h7_cohort_sha256']==HASHES['h7_summary'] and h8['source_locks']['h7_inventory_sha256']==HASHES['h7_inventory'] and h8['source_locks']['split_lock_sha256']==HASHES['split'],'H8 lock linkage')
    require(h8['output_hashes']=={'inventory.json':HASHES['h8_inventory'],'selected_episodes.json':HASHES['h8_selected']} and h8sel==h8['selected_episodes'],'H8 selected lock mismatch')
    require(len(h8inv)==len(inv) and {r['episode_id'] for r in h8inv}=={r['episode_id'] for r in inv},'H8 inventory mismatch')
    require(sorted(s for s,v in split['membership'].items() if v=='train')==sorted(h7['train_scenarios']),'Train split mismatch')
    require(js['protocol']=='bamo-h8-joint-quality-v1' and js['exact_cells']==ja['exact_cells']==diag['cells']==135 and not js['pending_batches'],'H8 joint matrix incomplete')
    require(diag['input_sha256']=={'summary':HASHES['h8_joint_summary'],'analysis':HASHES['h8_joint_analysis']} and diag['model_calls']==0,'H8 diagnostic linkage')
    rows,counts,selected=select(inv,h7,h8)
    policy=design(selected)
    summary=dict(protocol=PROTOCOL,status='h9_development_sessions_locked' if selected else 'insufficient_eligible_sessions',scope=policy['scope'],selection_seed=SEED,requested_episodes=5,selected_episodes=selected,eligible_per_scenario=counts,eligible_remaining=sum(counts.values()),excluded_h7_episodes=sorted(r['episode_id'] for r in h7['selected_episodes']),excluded_h8_episodes=sorted(r['episode_id'] for r in h8sel),excluded_earlier_scenarios=sorted(h7['excluded_scenarios']),source_locks=HASHES,script_sha256=sha(Path(__file__).read_bytes()),model_calls=0,raw_dialogue_files_opened=0,target_qa_files_opened=0,validation_test_dialogue_files_opened=0,limits=policy['limits'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'lock'; stage.mkdir()
        dump(stage/'inventory.json',rows); dump(stage/'selected_episodes.json',selected); dump(stage/'design_protocol.json',policy)
        summary['output_hashes']={f.name:sha(f.read_bytes()) for f in sorted(stage.iterdir())}
        dump(stage/'summary.json',summary); stage.rename(out)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not selected: raise SystemExit(2)

if __name__=='__main__': main()
