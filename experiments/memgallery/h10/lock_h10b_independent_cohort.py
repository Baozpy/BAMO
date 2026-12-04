#!/usr/bin/env python3
"""H10b-B2.1: prospective metadata-only cohort and protocol lock.

Uses the exact H7/H8/H9 locks and the locally reproduced B1 summary.
No raw dialogue, image, target QA, validation/test dialogue or model access.
This program authorizes no model calls. It does not generate probes.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import tempfile

PROTOCOL = 'bamo-h10b-independent-cohort-v1'
SEED = 'BAMO-H10B-B2-2026-12-03-v1'
# Hashes from original H9a/H9b source contracts and actual user B1 archive.
LOCKS = {
    'history_evaluation_cohort_v2/summary.json': '7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd',
    'history_evaluation_cohort_v2/inventory.json': 'a6ab8f89181ea9e27bf9eae0ac1aec1f33446df1f4b9feffee47c743d21f6ff5',
    'h8_development_cohort_v1/summary.json': '1163d1564a6c9510dece992c611d8de8a2f392eeb88777acabdca04158e4f63f',
    'h8_development_cohort_v1/selected_episodes.json': 'e351655825b5f19224005df96042fedca4da5864adffe1eb14461f97fad567c0',
    'h9_development_cohort_v1/summary.json': 'c12d1ba5be3f397d5a61c005e5b89cf3c98811cdf37743fef21c6eb68ad22ef4',
    'structural_audit/scenario_split.json': 'f3f969e3b7621b477db86385420f8a8c51c25c64e920ad1d4478e37cb7785c6d',
    'h10b_target_unobserved_audit_v1/summary.json': 'd36479de2f457b28061f8442cdcabe667f54dbf8c361688e5d7a38452de129a0',
    'h10b_target_unobserved_audit_v1/manifest.json': 'a233297224c56bdc20509318a11e2235e8d948f2280cc133395bb8da4a83944e',
}
FIELDS = {'episode_id','scenario','session_id','rounds','images','eligible','reasons','scenario_rank','episode_rank'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f'SHA256 mismatch: {path}\nexpected {expected}\nactual   {sha(raw)}')
    return json.loads(raw)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def rank(kind, key):
    return sha(f'{SEED}|{kind}|{key}'.encode())


def select(inventory, scenarios, prior):
    """Strict metadata schema; two image episodes only; two waves, balanced."""
    require(len(scenarios)==5, 'Expected exactly five previously locked development scenarios')
    seen=set(); rows=[]
    for r in inventory:
        require(set(r)==FIELDS, 'Inventory schema mismatch; refusing unexpected fields')
        s,sid,eid=r['scenario'],r['session_id'],r['episode_id']
        require(all(isinstance(x,str) and x for x in (s,sid,eid)) and s in scenarios and eid==f'{s}::{sid}' and eid not in seen,'Invalid episode identity')
        seen.add(eid)
        n,m=r['rounds'],r['images']
        require(type(n) is int and type(m) is int and min(n,m)>=0,'Invalid inventory counts')
        require(type(r['eligible']) is bool and r['eligible']==(n>=6 and 2<=m<=8),'Original H7 eligibility mismatch')
        reasons=[]
        if n<6: reasons.append('fewer_than_six_rounds')
        if m!=2: reasons.append('outside_primary_two_image_grid')
        if eid in prior: reasons.append('previous_H7_H8_H9_session')
        rows.append(dict(episode_id=eid,scenario=s,session_id=sid,rounds=n,images=m,eligible=not reasons,reasons=reasons,selection_rank=rank('episode',eid)))
    require(prior<=seen,'Previously used episode missing from original inventory')
    order=sorted(scenarios,key=lambda s:(rank('scenario',s),s))
    available={s:sorted((r for r in rows if r['eligible'] and r['scenario']==s),key=lambda r:(r['selection_rank'],r['episode_id'])) for s in order}
    counts={s:len(available[s]) for s in order}
    waves=min(2,min(counts.values()))
    selected=[]
    for wave in range(1,waves+1):
        for s in order:
            r=available[s][wave-1]
            selected.append(dict(episode_alias=f'h10bep{len(selected)+1:02d}',wave=wave,**r))
    require(len({r['episode_id'] for r in selected})==len(selected),'Duplicate selection')
    require(not {r['episode_id'] for r in selected}&prior,'Prior session overlap')
    return sorted(rows,key=lambda r:r['episode_id']),counts,selected


def protocol(selected):
    # Each role gets its own generation request, with two candidate slots.
    # This is a fixed plan, not an actual draw or an inference authorization.
    jobs=[]
    for ep in selected:
        for image in ('i001','i002'):
            for role in ('support','heldout'):
                jid=f"{ep['episode_alias']}__{image}__{role}"
                seed=int(rank('generator',jid)[:8],16) & 0x7fffffff
                jobs.append(dict(job_id=jid,episode_alias=ep['episode_alias'],wave=ep['wave'],image_id=image,role=role,seed=seed,requested_slots=2))
    require(len({j['seed'] for j in jobs})==len(jobs),'Seed collision')
    counts={str(w):sum(x['wave']==w for x in selected) for w in (1,2)}
    limits={}
    for w,n in counts.items():
        limits[w]=dict(episodes=n,images=2*n,generation_requests=4*n,requested_support_probes=4*n,requested_heldout_probes=4*n,max_support_reward_cells=36*n,max_heldout_reward_cells=36*n,max_total_reward_cells=72*n,max_common_support_calibration_cells=12*n)
    return {
        'protocol':PROTOCOL,
        'scope':'Original-train, session-disjoint development within the same five H7-H9 scenarios. Not scenario-held-out or target-transfer evaluation.',
        'selection':{'seed':SEED,'rule':'At least six rounds, exactly two images, exclude every selected H7/H8/H9 session; rank by SHA256, one episode per scenario per wave. Lock wave 1 and wave 2 only if all scenarios have sufficient inventory. No replacement after selection. Zero waves means stop. Wave 2 remains unopened until the wave-1 design review.', 'planned_max_waves':2},
        'decision':{'time':'After complete observed episode history, before future target/question. One allocation shared by all future probes at each budget. No actual future target, question, target identity, probe slot or heldout score as policy features. Support synthetic tasks may be used for offline acquisition before choosing an allocation; generation and reward-query costs must be counted.', 'allocation':'Full historical text held fixed; D=drop, L=JPEG max side 128, M=JPEG max side 512; H9 encoding and byte accounting unchanged. All 9 allocations per episode. This is snapshot allocation, not online retention or joint text-image allocation.', 'budget':'Unique realized byte costs; left-constant byte-width integration on [D-all bytes,M-all bytes]; report endpoint separately; equal episode macro.'},
        'probe_design':{'roles':'Distinct support and heldout generation requests per original image; two slots each. Fixed per-request seed, no other role outputs passed into generator, no replacement or retries except separately logged transport failures with identical body. Original image only, no target QA. Separate role draws are not assumed independent or samples from real user distribution.', 'generation_contract':'Exact prompts, model digest, sampling parameters, request bodies and image hashes must be locked in B2.2 before any inference. Use stochastic separate seeded draws (temperature to be fixed before inference); temperature=0 with identical prompt is not adequate for independent draws.', 'review':'Blind semantic review before reward acquisition; require answerability from original image, distinct factual propositions within and across roles. Use predefined support-first deduplication (heldout duplicate rejected), preserve rejects, abstentions, all selected episodes and all requested slots. No reward-based filtering.', 'coverage_gate':'Wave 1: at least 80% of target-by-role groups have >=1 accepted probe, and at least 3 of 5 episodes have all four target-by-role groups covered. Gate applied before reward calls; if failed, stop and report all coverage; no substitution. If passed, retain incomplete episodes, report coverage and restrict full-target diagnostic to explicitly named complete subset. This is an engineering feasibility gate, not a significance threshold.'},
        'evaluation':{'primary_objective':'Support finite-pool contamination-robust minimax regret, with target-uniform nominal weights split evenly over accepted probes within target. Proposed rho grid [0,0.25,0.5,1], predeclare primary rho=0.5 for development. Missing targets are not silently reweighted for full-target claims.', 'baseline':'Shared calibration charged to each method (D-all and target-only L/M per accepted support probe); uniform random and balanced acquisition, existing shared-budget witness, exact one-step expected certificate reduction if feasible, simple lexical/cost baseline; matched support-call budgets and log prompt/generated tokens and latency. Final choices must depend only on acquired support values, not other oracle cells or heldout probes.', 'checkpoint':'After common calibration, 25/50/75/100% of remaining support cells (ceil); pre-lock exact algorithms, tie rules, seeds and cost convention before reward acquisition. Full matrix serves as replay oracle, not as free policy input.', 'heldout':'Heldout reward grid used exclusively for evaluation after support acquisition rules and selected actions are locked; no model/feature/hyperparameter tuning on heldout outputs. Compare heldout robust regret and excess versus heldout oracle, nominal reward, support certificate, and allocation-contrast discrepancy. The latter is empirical transfer evidence, not a confidence guarantee.', 'statistics':'Episode-level results and equal-scenario macro; no cell/probe/byte node treated as an independent episode. Wave 1 feasibility only; no ICML-level significance or generalization claim from five or ten episodes. Later independent larger scenario-disjoint and actual-task evaluation required.', 'review_uncertainty':'Retain interval-valued scoring; second blinded reviewer on a prespecified subset and disagreement reporting before any certificate claim. No automatic narrowing of [0,1] for unseen cells.'},
        'limits':{'per_wave':limits,'max_generation_requests':len(jobs),'max_requested_probes':2*len(jobs),'max_full_reward_cells':18*len(jobs),'generation_calls_authorized':0,'reward_calls_authorized':0},
        'guardrails':{'no_raw_dialogue_access_in_this_stage':True,'no_validation_test_access':True,'step26d_remains_sealed':True,'no_target_qa':True,'no_model_calls_in_this_stage':True,'context_certified':False},
    },jobs


def run(root,output):
    base=root/'results/memgallery'; out=root/output
    require(not out.exists(),f'Output already exists: {out}; do not overwrite lock')
    data={k:read(base/k,v) for k,v in LOCKS.items()}
    h7=data['history_evaluation_cohort_v2/summary.json']; inv=data['history_evaluation_cohort_v2/inventory.json']
    h8=data['h8_development_cohort_v1/summary.json']; h8sel=data['h8_development_cohort_v1/selected_episodes.json']
    h9=data['h9_development_cohort_v1/summary.json']; split=data['structural_audit/scenario_split.json']
    b1=data['h10b_target_unobserved_audit_v1/summary.json']; b1m=data['h10b_target_unobserved_audit_v1/manifest.json']
    require(h7['protocol']=='bamo-h7-cohort-lock-v2' and h7['status']=='locked','Invalid H7 lock')
    require(h7['output_hashes']['inventory.json']==LOCKS['history_evaluation_cohort_v2/inventory.json'],'H7 inventory linkage')
    require(h7['split_lock_sha256']==LOCKS['structural_audit/scenario_split.json'],'H7 split linkage')
    require(h8['protocol']=='bamo-h8-development-cohort-v1' and h8['status']=='h8_development_sessions_locked' and h8sel==h8['selected_episodes'],'Invalid H8 lock')
    require(h8['output_hashes']['selected_episodes.json']==LOCKS['h8_development_cohort_v1/selected_episodes.json'],'H8 selected linkage')
    require(h9['status']=='h9_development_sessions_locked','Invalid H9 lock')
    h9sel=read(base/'h9_development_cohort_v1/selected_episodes.json',h9['output_hashes']['selected_episodes.json'])
    require(h9sel==h9['selected_episodes'],'H9 selected linkage')
    require(b1['status']=='audit_complete' and b1['protocol']=='bamo-h10b-target-unobserved-oracle-v1','Invalid B1 state')
    require(b1m['summary.json']==LOCKS['h10b_target_unobserved_audit_v1/summary.json'],'B1 summary linkage')
    require(b1['target_qa_fields_used']==b1['validation_test_dialogue_files_opened']==b1['model_calls']==0 and b1['context_certified'] is False,'B1 guardrail mismatch')
    require(b1['primary']['certain_conflict_breakpoints']==11 and b1['primary']['budget_breakpoints']==63,'B1 checkpoint mismatch')
    require(len(inv)==h7['total_new_raw_episodes'] and sum(r['eligible'] for r in inv)==h7['eligible_episodes'],'H7 inventory counts mismatch')
    scenarios=set(h7['new_train_scenarios']); train={s for s,v in split['membership'].items() if v=='train'}
    require(train==set(h7['train_scenarios']) and scenarios.isdisjoint(h7['excluded_scenarios']) and scenarios|set(h7['excluded_scenarios'])==train,'Train scenario partition mismatch')
    sets=[{r['episode_id'] for r in x} for x in (h7['selected_episodes'],h8sel,h9sel)]
    require([len(x) for x in sets]==[6,5,5] and len(set.union(*sets))==16,'Prior cohorts are not disjoint')
    prior=set.union(*sets)
    rows,counts,selected=select(inv,scenarios,prior)
    design,jobs=protocol(selected)
    status='two_wave_cohort_locked' if len(selected)==10 else ('wave1_only_cohort_locked' if len(selected)==5 else 'insufficient_balanced_inventory')
    summary=dict(protocol=PROTOCOL,status=status,scope=design['scope'],selection_seed=SEED,eligible_per_scenario=counts,selected_episodes=len(selected),wave1_episodes=sum(r['wave']==1 for r in selected),wave2_episodes=sum(r['wave']==2 for r in selected),excluded_prior_episodes=sorted(prior),source_locks=LOCKS,limits=design['limits'],script_sha256=sha(Path(__file__).read_bytes()),model_calls=0,raw_dialogue_files_opened=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'lock';stage.mkdir()
        for name,obj in [('inventory.json',rows),('selected_episodes.json',selected),('probe_request_plan.json',jobs),('design_protocol.json',design),('summary.json',summary)]:dump(stage/name,obj)
        dump(stage/'manifest.json',{p.name:sha(p.read_bytes()) for p in sorted(stage.iterdir())})
        stage.rename(out)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not selected: raise SystemExit(2)


def self_test():
    scenarios={f'S{i}' for i in range(5)}
    def row(s,j,m=2,n=6):
        return dict(episode_id=f'{s}::D{j}',scenario=s,session_id=f'D{j}',rounds=n,images=m,eligible=n>=6 and 2<=m<=8,reasons=[],scenario_rank='x',episode_rank='x')
    inv=[row(s,j,3 if j==3 else 2) for s in sorted(scenarios) for j in range(5)]
    prior={f'{s}::D0' for s in scenarios}
    a=select(inv,scenarios,prior)
    assert a==select(inv[::-1],scenarios,prior)
    assert len(a[2])==10 and all(r['images']==2 and r['episode_id'] not in prior for r in a[2])
    p,jobs=protocol(a[2]); assert len(jobs)==40 and p['limits']['max_full_reward_cells']==720 and p['limits']['per_wave']['1']['max_total_reward_cells']==360
    assert p['limits']['generation_calls_authorized']==p['limits']['reward_calls_authorized']==0
    sparse=[r for r in inv if r['scenario']!='S0' or r['session_id'] in ('D0','D1')]
    assert len(select(sparse,scenarios,prior)[2])==5
    sparse=[r for r in sparse if r['scenario']!='S0' or r['session_id']=='D0']
    assert len(select(sparse,scenarios,prior)[2])==0
    try: select([dict(inv[0],question='forbidden')]+inv[1:],scenarios,prior)
    except ValueError: pass
    else: raise AssertionError('Unexpected fields accepted')
    print('H10b-B2.1 self-test passed: deterministic selection, prior-session exclusion, two-image restriction, balanced capacity fallback, request/cell accounting, forbidden-field rejection; no model calls.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/h10b_independent_cohort_v1'))
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    else:run(a.root.resolve(),a.output)

if __name__=='__main__':main()
