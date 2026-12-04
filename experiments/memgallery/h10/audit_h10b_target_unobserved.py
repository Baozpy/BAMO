#!/usr/bin/env python3
"""H10b-B1: episode-level target-unobserved allocation oracle audit.

Uses the locked H9 development grid only. At the end of observed history,
all images are available; neither the target image nor probe is known at
allocation time. All objectives here are finite-pool retrospective oracles,
not deployable policies or guarantees about unknown future tasks.

Python 3.9+ standard library only. No inference or dialogue-source access.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

EPS = 1e-10
LABELS = ('lower', 'midpoint', 'upper')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root, names=None):
    m = load(root / 'manifest.json')
    keys = sorted(m) if names is None else names
    for name in keys:
        require(name in m, f'Manifest entry missing: {name}')
        p = root / name
        require(p.is_file() and sha(p) == m[name], f'Hash mismatch: {p}')
    return {name: m[name] for name in keys}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path.name}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def ties(scores, maximize=True):
    val = (max if maximize else min)(scores.values())
    return val, sorted(a for a, v in scores.items() if abs(v-val) <= EPS)


def objective(actions, queries, group, R, weighting):
    targets = sorted(set(group.values()))
    groups = {t: [q for q in queries if group[q] == t] for t in targets}
    if weighting == 'target_uniform':
        weights = {q: 1.0 / (len(targets) * len(groups[group[q]])) for q in queries}
    elif weighting == 'probe_uniform':
        weights = {q: 1.0 / len(queries) for q in queries}
    else:
        raise ValueError(weighting)
    qw = {q: max(R[a,q] for a in actions) for q in queries}
    q_oracle = sum(weights[q] * qw[q] for q in queries)
    target_oracle = sum(max(sum(weights[q]*R[a,q] for q in qs) for a in actions)
                        for qs in groups.values())
    score = {a: sum(weights[q]*R[a,q] for q in queries) for a in actions}
    blind, blind_actions = ties(score)
    worst, maximin_actions = ties({a: min(R[a,q] for q in queries) for a in actions})
    regret = {a: max(qw[q]-R[a,q] for q in queries) for a in actions}
    minimax, minimax_actions = ties(regret, False)
    common = [a for a in actions if regret[a] <= EPS]
    require(q_oracle + EPS >= target_oracle >= blind-EPS, 'Oracle nesting violation')
    gap = max(0.,q_oracle-blind)
    require((gap <= EPS) == bool(common), 'Positive-weight common-optimal equivalence failed')
    require(minimax + EPS >= gap, 'Worst regret less than expected oracle gap')
    return dict(query_oracle=q_oracle, target_aware_oracle=target_oracle,
                target_unobserved_oracle=blind, within_target_gap=max(0.,q_oracle-target_oracle),
                hidden_target_gap=max(0.,target_oracle-blind), total_oracle_gap=gap,
                maximin_reward=worst, minimax_regret=minimax,
                common_optimal_exists=bool(common), common_optimal_actions=';'.join(common),
                nominal_actions=';'.join(blind_actions), maximin_actions=';'.join(maximin_actions),
                minimax_actions=';'.join(minimax_actions),
                nominal_worst_regret_best_tie=min(regret[a] for a in blind_actions),
                nominal_worst_regret_worst_tie=max(regret[a] for a in blind_actions),
                minimax_expected_regret_best_tie=blind-max(score[a] for a in minimax_actions),
                minimax_expected_regret_worst_tie=blind-min(score[a] for a in minimax_actions))


def regret_interval(actions, queries, L, H):
    # For pure-task adversaries, r(a)=max_{q,b} (R[b,q]-R[a,q]).
    # Self-comparison is identically zero, even when a cell is uncertain.
    lows, highs = {}, {}
    for a in actions:
        lows[a] = max([0.] + [L[b,q]-H[a,q] for b in actions if b!=a for q in queries])
        highs[a] = max([0.] + [H[b,q]-L[a,q] for b in actions if b!=a for q in queries])
    lb = min(lows.values()); ub, selected = ties(highs, False)
    require(0 <= lb <= ub+EPS <= 1+2*EPS, 'Invalid robust regret bounds')
    return dict(minimax_regret_interval_lower=lb, minimax_regret_interval_upper=ub,
                finite_pool_certificate_gap=max(0.,ub-lb),
                certain_conflict=lb>EPS, guaranteed_common_optimum_exists=ub<=EPS,
                interval_robust_actions=';'.join(selected))


def auc(rows, key):
    rows = sorted(rows,key=lambda x:x['budget_bytes'])
    span = rows[-1]['budget_bytes']-rows[0]['budget_bytes']
    require(span>0,'Zero budget span')
    return sum((b['budget_bytes']-a['budget_bytes'])*a[key] for a,b in zip(rows,rows[1:]))/span


def self_test():
    A=['DL','LD']; Q=['q1','q2']; group={'q1':'i1','q2':'i2'}
    R={('DL','q1'):0.,('DL','q2'):1.,('LD','q1'):1.,('LD','q2'):0.}
    o=objective(A,Q,group,R,'target_uniform')
    require(abs(o['hidden_target_gap']-.5)<EPS and o['minimax_regret']==1 and not o['common_optimal_exists'],'Conflict test')
    z=regret_interval(A,Q,R,R)
    require(z['certain_conflict'] and z['minimax_regret_interval_lower']==1 and z['finite_pool_certificate_gap']==0,'Exact test')
    H=dict(R); H['DL','q1']=1.
    z=regret_interval(A,Q,R,H)
    require(z['minimax_regret_interval_lower']==0 and z['minimax_regret_interval_upper']==1,'Interval test')
    z=regret_interval(['DL'],Q,R,H)
    require(z['minimax_regret_interval_upper']==0,'Self-comparison test')
    print(json.dumps({'status':'self_test_passed','tests':4}))


def run(root, output):
    base=root/'results/memgallery'; audit=base/'h9_full_allocation_matrix_audit_v1'; prev=base/'h10b_query_blind_audit_v1'; pool=base/'h9_quality_pool_v1'
    va=verify(audit); vp=verify(prev)
    a=load(audit/'audit_summary.json'); p=load(prev/'summary.json'); s=load(pool/'summary.json')
    require(a['status']=='audit_passed' and a['context_certified'] is False,'Invalid H9d status')
    require(p['status']=='audit_complete' and p['guardrails']['context_certified'] is False,'Invalid H10b-A status')
    require(a['checks']['target_qa_fields_used']==a['checks']['validation_test_dialogue_files_opened']==0,'H9d split guard failed')
    require(s['status']=='h9_quality_pool_and_generation_inputs_locked','Pool not locked')
    require(s['target_qa_fields_used']==s['validation_test_dialogue_files_opened']==0,'Pool split guard failed')
    require(s['manifest_sha256']==sha(pool/'manifest.json'),'Pool manifest mismatch')
    for k,v in p['input_verification']['h9d']['checked_files'].items():
        require(va[k]==v,'H10b-A linked audit mismatch')
    require(p['input_verification']['pool']['manifest_sha256']==sha(pool/'manifest.json'),'H10b-A linked pool mismatch')
    metadata={e['episode_alias']:e for e in s['episodes']}
    cells=read_csv(audit/'all_cells.csv'); require(len(cells)==153,'Unexpected cell count')
    episodes=defaultdict(list)
    for r in cells: episodes[r['episode_alias']].append(r)
    require(set(episodes)==set(metadata) and len(episodes)==5,'Episode cohort mismatch')
    all_rows=[]; interval_rows=[]; cohort=[]
    for ep,rr in sorted(episodes.items()):
        em=metadata[ep]; n=int(em['images']); actions=sorted(''.join(x) for x in itertools.product('DLM',repeat=n))
        queries=sorted({r['probe_id'] for r in rr}); group={}; cost={}; R={label:{} for label in LABELS}
        require(len(rr)==len(actions)*len(queries),'Incomplete or duplicated grid')
        seen=set()
        for r in rr:
            q=r['probe_id']; a0=r['allocation']; key=(a0,q)
            require(a0 in actions and key not in seen,'Invalid/duplicate cell'); seen.add(key)
            require(int(r['n_images'])==n,'Wrong image count')
            target=r['image_id']; require(q not in group or group[q]==target,'Inconsistent target')
            group[q]=target; c=int(r['memory_bytes']); require(a0 not in cost or cost[a0]==c,'Probe-dependent cost'); cost[a0]=c
            lo,mi,hi=(float(r['reward_'+lab]) for lab in LABELS)
            require(0<=lo<=mi<=hi<=1 and abs(mi-(lo+hi)/2)<EPS,'Invalid reward interval')
            for lab,v in zip(LABELS,(lo,mi,hi)): R[lab][key]=v
        # Match actual stored bytes, including fixed full text, not an assumed equal-quality price.
        levels=em['image_levels']; ids=[x['image_id'] for x in levels]
        require(len(ids)==n and len(set(ids))==n and set(group.values())<=set(ids),'Target coverage mismatch')
        for a0 in actions:
            expected=int(em['text_bytes'])+sum(int(x['levels'][state]['bytes']) for x,state in zip(levels,a0))
            require(cost[a0]==expected,f'{ep}/{a0}: byte cost mismatch')
        require(cost['D'*n]==min(cost.values()) and cost['M'*n]==max(cost.values()),'Budget endpoint mismatch')
        targets=set(group.values()); budgets=sorted(set(cost.values()))
        cohort.append(dict(episode_alias=ep,images=n,covered_target_images=len(targets),missing_target_images=';'.join(sorted(set(ids)-targets)),probes=len(queries),allocations=len(actions),budget_breakpoints=len(budgets),min_budget_bytes=min(budgets),max_budget_bytes=max(budgets)))
        for B in budgets:
            F=[x for x in actions if cost[x]<=B]; base_row=dict(episode_alias=ep,budget_bytes=B,n_feasible=len(F),n_probes=len(queries),n_targets=len(targets))
            interval_rows.append(dict(base_row,**regret_interval(F,queries,R['lower'],R['upper'])))
            for label in LABELS:
                for weighting in ('target_uniform','probe_uniform'):
                    o=objective(F,queries,group,R[label],weighting)
                    all_rows.append(dict(base_row,reward_label=label,weighting=weighting,**o))
    require(sum(c['probes'] for c in cohort)==13 and sum(c['covered_target_images'] for c in cohort)==8,'Unexpected probe cohort')
    require(sum(c['budget_breakpoints'] for c in cohort)==63,'Unexpected budget inventory')
    ep_rows=[]
    for c in cohort:
        ep=c['episode_alias']; I=[r for r in interval_rows if r['episode_alias']==ep]
        for label in LABELS:
            for weighting in ('target_uniform','probe_uniform'):
                rows=[r for r in all_rows if r['episode_alias']==ep and r['reward_label']==label and r['weighting']==weighting]
                ep_rows.append(dict(episode_alias=ep,n_targets=c['covered_target_images'],reward_label=label,weighting=weighting,budget_breakpoints=len(rows),conflict_breakpoints=sum(not r['common_optimal_exists'] for r in rows),within_target_gap_auc=auc(rows,'within_target_gap'),hidden_target_gap_auc=auc(rows,'hidden_target_gap'),total_oracle_gap_auc=auc(rows,'total_oracle_gap'),minimax_regret_auc=auc(rows,'minimax_regret'),interval_minimax_lower_auc=auc(I,'minimax_regret_interval_lower'),interval_minimax_upper_auc=auc(I,'minimax_regret_interval_upper'),certain_conflict_breakpoints=sum(r['certain_conflict'] for r in I)))
    macro=[]
    for label in LABELS:
        for weighting in ('target_uniform','probe_uniform'):
            for subset in ('all','multi_target'):
                rows=[r for r in ep_rows if r['reward_label']==label and r['weighting']==weighting and (subset=='all' or r['n_targets']>1)]
                macro.append(dict(reward_label=label,weighting=weighting,subset=subset,episodes=len(rows),episodes_with_conflict=sum(r['conflict_breakpoints']>0 for r in rows),budget_breakpoints=sum(r['budget_breakpoints'] for r in rows),conflict_breakpoints=sum(r['conflict_breakpoints'] for r in rows),certain_conflict_breakpoints=sum(r['certain_conflict_breakpoints'] for r in rows),**{k:mean(r[k] for r in rows) for k in ('within_target_gap_auc','hidden_target_gap_auc','total_oracle_gap_auc','minimax_regret_auc','interval_minimax_lower_auc','interval_minimax_upper_auc')}))
    primary=next(x for x in macro if x['reward_label']=='lower' and x['weighting']=='target_uniform' and x['subset']=='all')
    multi=next(x for x in macro if x['reward_label']=='lower' and x['weighting']=='target_uniform' and x['subset']=='multi_target')
    summary=dict(protocol='bamo-h10b-target-unobserved-oracle-v1',status='audit_complete',scope='Retrospective finite-pool H9 development only; end-of-observed-history allocation; future target and probe unobserved by the hypothetical decision maker. Oracles read all observed rewards, not deployable policies.',cohort=dict(episodes=5,probes=13,cells=153,images=11,covered_targets=8,multi_target_episodes=3),primary=primary,multi_target=multi,macro_sensitivity=macro,model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,input_hashes=dict(h9d_manifest=sha(audit/'manifest.json'),h10ba_manifest=sha(prev/'manifest.json'),pool_manifest=sha(pool/'manifest.json')),limitations=['Five episodes only; budgets/cells are nested conditions, not independent samples.','Target/probe uniform weights are diagnostic conventions, not calibrated task probabilities.','Three of eleven image targets have no accepted probes; single-target episodes do not establish lack of conflict.','Pointwise lower-label analysis treats lower endpoints as a reward table; it is not itself a rigorous regret lower bound. Separate interval results bound the finite-pool minimax optimum.','H9 generated visual probes are not actual future user tasks; no transfer claim.','Byte-normalized AUC integrates left-constant regret over the per-episode D-all to M-all storage span.'])
    require(not output.exists(),f'Output already exists: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.h10b-') as tmp:
        d=Path(tmp)/'out'; d.mkdir()
        write_csv(d/'coverage.csv',cohort);write_csv(d/'budget_oracles.csv',all_rows);write_csv(d/'interval_certificates.csv',interval_rows);write_csv(d/'episode_metrics.csv',ep_rows);write_csv(d/'macro_metrics.csv',macro)
        write_json(d/'summary.json',summary)
        lines=['# H10b-B1 — Target-unobserved allocation oracle audit','',f"- Status: `{summary['status']}`",'- H9 development only; no model calls.','- Decision time: after complete observed history; future probe and target unavailable.','', '## Primary: reward lower endpoints, target-uniform weights','', '| Subset | Episodes | Conflict nodes | Certain conflict nodes | Hidden-target gap AUC | Minimax regret AUC | Interval minimax AUC |','|---|---:|---:|---:|---:|---:|---|']
        for v in (primary,multi):
            lines.append(f"| {v['subset']} | {v['episodes']} | {v['conflict_breakpoints']}/{v['budget_breakpoints']} | {v['certain_conflict_breakpoints']} | {v['hidden_target_gap_auc']:.6f} | {v['minimax_regret_auc']:.6f} | [{v['interval_minimax_lower_auc']:.6f}, {v['interval_minimax_upper_auc']:.6f}] |")
        lines+=['','## Coverage','', '| Episode | Probes | Covered / all targets | Missing targets |','|---|---:|---:|---|']
        for c in cohort: lines.append(f"| {c['episode_alias']} | {c['probes']} | {c['covered_target_images']}/{c['images']} | {c['missing_target_images'] or 'none'} |")
        lines+=['','## Limitations','']+['- '+v for v in summary['limitations']]
        (d/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        write_json(d/'manifest.json',{f.name:sha(f) for f in sorted(d.iterdir())})
        d.rename(output)
    print(json.dumps(dict(status='audit_complete',output=str(output),primary=primary,multi_target=multi,model_calls=0,context_certified=False),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',nargs='?',choices=('self-test','run'),default='run');p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,default=Path('results/memgallery/h10b_target_unobserved_audit_v1'));a=p.parse_args()
    if a.action=='self-test':self_test()
    else:run(a.root.resolve(),(a.root/a.output).resolve())

if __name__=='__main__':main()
