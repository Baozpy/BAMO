#!/usr/bin/env python3
"""BAMO Step42D: sealed S/L/M replay and finite-panel policy frontier.
No inference, source QA, new cohorts, or new note writes.
Reconstruct cached original images through the pinned Step42C renderer.
The seven policies are already defined by Step42C; do not fit a new router.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

BASE=Path('results/step33')
OUT=BASE/'yanami_step42d_policy_frontier_v1'
PARENT='2eb6d8ee559e9bf4d0e15fe5ce7b1a04830316a2e39cd198b37c63ba5e82e5d8'
LOCK='3c39a8e65ac1c4d2419561bebd233aa1806954ab346bbcb29daa3166f724fbba'
RUN='66decc9b2b658d0f4295297f90b02fed53217b6f1d261c8eea2b3859b5e13279'
NAMES=('S_only','direct_L_else_S','direct_M_else_S','S_then_M','S_then_L',
       'S_then_L_then_M','L_else_S_then_M')
ARMS=('S','L','M')
INTERVALS={'correct':[1,1],'wrong':[0,0],'abstain':[0,0],'unresolved':[0,1]}
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,
    original_results_changed=False,prospective_evidence=False,calibration_authorized=False,
    independent_human_gold=False,context_truncation_certified=False,
    inference_authorized=False,method_frozen_for_new_test=False,
    risk_guarantee_claimed=False)
SCOPE=('Finite old panel, 38 components and 76 model-assisted authored visual questions. '
       'Target image identity is supplied by the experimental construction, not inferred by a retrieval policy. '
       'All policy outcomes are replayed, not live sequential runs. Per-request byte cap is NOT a '
       'cumulative budget. Unknown completions are logical identification possibilities, not probabilities. '
       'Cumulative logical request bytes and request counts are two distinct costs. They do not establish '
       'retained storage, wall-clock speed, token fit, GPU usage, independent benchmark efficacy or calibrated risk. '
       'No claim about untested policies, and no further old-panel model calls recommended.')

def check(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def parent(root):
    p=root/'experiments/step33/run_step42c_low_image_reference.py'
    check(p.is_file() and not p.is_symlink(),'Missing Step42C script')
    b=p.read_bytes();check(sha(b)==PARENT,'Step42C script SHA mismatch')
    ns={'__name__':'pinned42c','__file__':str(p)}
    exec(compile(b,str(p),'exec'),ns)
    c=SimpleNamespace(**ns)
    check(c.NAMES==NAMES,'Unexpected parent policy definitions')
    return c

def replay(c,v,d,x,ld,lr,rd,rr,pin):
    check(set(ld)==set(x.files) and all(lr(n)==z for n,z in x.files.items()),
          'Reconstructed Step42C lock differs')
    expected=dict(lock_manifest_sha256=pin,step42b_manifest_sha256=c.AUDIT,
        script_sha256=c.own(),authorized_generation=len(x.jobs),authorized_judge=0)
    check(rr('authorization.json')==expected,'Step42C authorization differs')
    wanted={'authorization.json','scores_private.json','query_replay_private.json','summary.json'}
    rs={}
    for j in x.jobs:
        k=j['request_sha256'];body=x.bodies[k]
        check(k not in rs and sha(enc(body))==k,'Request body hash')
        ip='generation/intents/'+k+'.json';rp='generation/receipts/'+k+'.json'
        wanted.update((ip,rp))
        i,r=rr(ip),rr(rp)
        check(i==r['intent']==dict(cell=k,model=d.TAG,digest=d.DIGEST,request_sha256=k),'Intent/receipt binding')
        z=r['result'];t=z['telemetry'];answer=z['candidate_answer']
        check(z['status']=='generated' and z['scoreable'] is True and z['operational_compatible'] is True,
              'Unexpected operational receipt')
        check(t['operational_compatible'] is True and t['done_reason']=='stop' and all(t['checks'].values()) and
              t['reported_model']['digest']==d.DIGEST and t['reported_model']['context_length']==32768 and
              t['reported_model']['identity_matches'] is True,'Telemetry identity')
        check(isinstance(answer,str) and t['output_sha256']==sha(answer.encode()) and
              t['output_bytes']==len(answer.encode()),'Stored answer identity')
        check(isinstance(z.get('response_sha256'),str) and len(z['response_sha256'])==64 and
              type(z.get('wall_seconds')) in (int,float) and math.isfinite(z['wall_seconds']) and z['wall_seconds']>=0,
              'Response receipt')
        rs[k]=z
    check(set(rd)==wanted,'Sealed run member coverage')
    summary,scores,rows=c.report(v,d,x,rs)
    summary.update(lock_manifest_sha256=pin,step42b_manifest_sha256=c.AUDIT,
                   source_run_manifest_sha256=c.SOURCE_RUN)
    check(summary==rr('summary.json') and scores==rr('scores_private.json') and
          rows==rr('query_replay_private.json'),'Step42C exact replay mismatch')
    return summary,rows

def bounds(xs):
    return [min(xs),max(xs)]

def completions(rows):
    # Each (question, arm) is one physical response. Aliases and policy reuse
    # share its binary score in every completion. Upstream replay verifies
    # distinct requests and both question/target bindings.
    unseen=[(i,a) for i,r in enumerate(rows) for a in ARMS if r[a+'_interval']==[0,1]]
    check(len(unseen)<=12,'Too many unknown variables for exact enumeration')
    base={(i,a):r[a+'_interval'][0] for i,r in enumerate(rows) for a in ARMS}
    return unseen,[base | dict(zip(unseen,bits)) for bits in product((0,1),repeat=len(unseen))]

def dominate(cost_a,cost_b,value_a,value_b):
    # Costs are fixed, scores paired within one completion.
    return (all(a<=b for a,b in zip(cost_a,cost_b)) and value_a>=value_b and
            (cost_a!=cost_b or value_a>value_b))

def frontier(costs,values):
    names=list(costs)
    worlds=len(next(iter(values.values())))
    check(worlds>0 and all(len(values[n])==worlds for n in names),'Completion alignment')
    robust={n:[] for n in names};all_winners=set(names);any_winners=set()
    for n in names:
        for p in names:
            if n!=p and all(dominate(costs[p],costs[n],a,b) for a,b in zip(values[p],values[n])):
                robust[n].append(p)
    for j in range(worlds):
        live={n for n in names if not any(p!=n and dominate(costs[p],costs[n],values[p][j],values[n][j]) for p in names)}
        all_winners &= live;any_winners |= live
    return dict(robustly_dominated_by={n:ps for n,ps in robust.items() if ps},
        not_robustly_dominated=[n for n in names if not robust[n]],
        on_frontier_in_every_completion=[n for n in names if n in all_winners],
        on_frontier_in_any_completion=[n for n in names if n in any_winners])

def analyze(c,d,rows,summary):
    check(rows and len({(r['episode'],r['q']) for r in rows})==len(rows),'Question coverage')
    for r in rows:
        check(all(r[a] in INTERVALS and r[a+'_interval']==INTERVALS[r[a]] for a in ARMS),'Score interval')
        check(all(type(r[a+'_memory_bytes']) is int and r[a+'_memory_bytes']>0 for a in ARMS),'Memory costs')
        check(r['L_memory_bytes']<r['M_memory_bytes'],'Pixel order')
        check(len(r['budget_caps'])==3 and r['budget_caps'][0]<r['budget_caps'][1]<r['budget_caps'][2],'Caps')
    unseen,worlds=completions(rows)
    budgets={};full={}
    for b in (0,1,2,None):
        key='unrestricted' if b is None else str(b)
        policies={n:c.policy(d,rows,b,n) for n in NAMES}
        check(policies==summary['budget_replay'][key]['policies'],'Replayed policies differ')
        paths={n:[c.route(r,b,n) for r in rows] for n in NAMES}
        vals={n:[sum(w[i,p[-1]] for i,p in enumerate(paths[n])) for w in worlds] for n in NAMES}
        for n in NAMES:
            check(bounds(vals[n])==policies[n]['correct_bounds'],'Completion endpoint bounds')
        pair={}
        for a in NAMES:
            pair[a]={}
            for z in NAMES:
                delta=bounds([x-y for x,y in zip(vals[a],vals[z])])
                rp=c.score_panel(d,rows,lambda r:c.route(r,b,a)[-1],lambda r:c.route(r,b,z)[-1])
                check(delta==rp['net_correct'],'Shared-unknown paired difference')
                pair[a][z]=delta
        check(pair['S_then_L_then_M']['S_then_M']==summary['budget_replay'][key]['ladder_minus_direct_M_fallback']['net_correct'],
              'Ladder comparison replay')
        cost={n:(p['sum_logical_request_memory_bytes'],p['request_count']) for n,p in policies.items()}
        bytefront=frontier({n:x[:1] for n,x in cost.items()},vals)
        bothfront=frontier(cost,vals)
        classes=defaultdict(list)
        for n in NAMES:classes[tuple(tuple(p) for p in paths[n])].append(n)
        # Retain every distinct path even if two policy names are equivalent.
        equiv=[ns for ns in classes.values() if len(ns)>1]
        abstain=Counter();blocked=Counter();primary_gap=[]
        for i,r in enumerate(rows):
            if r['S']!='abstain':continue
            abstain['L:'+r['L']+'/M:'+r['M']]+=1
            p=paths['S_then_L_then_M'][i];q=paths['S_then_M'][i]
            if c.fit(r,'L',b) and c.fit(r,'M',b) and p==['S','L'] and q==['S','M']:
                blocked[r['L']+' / '+r['M']]+=1
                primary_gap.append(i)
        # Any route difference between these two policies, including
        # L-only opportunities when M does not fit, is already in pair.
        compact={n:dict(correct=p['correct_bounds'],calls=p['request_count'],
                    logical_bytes=p['sum_logical_request_memory_bytes'],
                    S_L_M_calls=[p['requests_by_representation'][a] for a in ARMS],
                    paired_gain_vs_S=pair[n]['S_only']) for n,p in policies.items()}
        budgets[key]=dict(feasible_queries={a:sum(c.fit(r,a,b) for r in rows) for a in ARMS},
            policies=compact,identical_path_policies=equiv,
            robust_dominated_by_3D=bothfront['robustly_dominated_by'],
            frontier_3D_every_completion=bothfront['on_frontier_in_every_completion'],
            frontier_3D_any_completion=bothfront['on_frontier_in_any_completion'],
            frontier_2D_any_completion=bytefront['on_frontier_in_any_completion'],
            ladder_minus_direct_S_M=pair['S_then_L_then_M']['S_then_M'],
            S_L_minus_direct_L=pair['S_then_L']['direct_L_else_S'])
        full[key]=dict(policy_details=policies,paired_net_correct=pair,frontier_bytes_correct=bytefront,
                       frontier_bytes_calls_correct=bothfront,identical_paths=equiv,
                       S_abstain_cross_table=dict(abstain),
                       L_stops_ladder_while_M_feasible=dict(blocked),
                       stopped_opportunity_questions=len(primary_gap))
    high=full['2']
    return dict(components=len({r['episode'] for r in rows}),questions=len(rows),
        unknown_physical_slots=len(unseen),exact_joint_completions=len(worlds),
        representations=summary['overall']['representations'],
        S_abstention_L_M_cross_table=high['S_abstain_cross_table'],
        L_stops_ladder_while_M_feasible_high_budget=high['L_stops_ladder_while_M_feasible'],
        budget_replay=budgets,
        interpretation='Frontier is only among the seven already evaluated policies; 3D optimizes accuracy, cumulative logical bytes and number of requests, 2D ignores request count. Robust dominance requires one policy to dominate across every shared-score completion. Equality of path is not evidence of general equivalence.',
        scope=SCOPE),full

def audit(root):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    c=parent(root);w,v,d,e,m=c.dependencies(root)
    ld,lr=e.tree_reader(root/c.LOCK,LOCK);rd,rr=e.tree_reader(root/c.RUN,RUN)
    x=c.prepare(root,w,v,d,e,m)
    summary,rows=replay(c,v,d,x,ld,lr,rd,rr,LOCK)
    check(len(rows)==len(x.jobs)==76 and len({r['episode'] for r in rows})==38 and
          len({r['L_request_sha256'] for r in rows})==76 and
          len({r['M_sha256'] for r in rows})==76,'Frozen panel coverage')
    check(summary['generation_status_counts']=={'scored':73,'abstain':1,'invalid_format':2},'Terminal status mismatch')
    check({a:s['correct_bounds'] for a,s in summary['overall']['representations'].items()}==
          {'S':[52,52],'L':[64,66],'M':[70,71]},'Unexpected endpoints')
    check(summary['budget_replay']['2']['ladder_minus_direct_M_fallback']['net_correct']==[-4,-1],
          'Unexpected high budget ladder contrast')
    res,detail=analyze(c,d,rows,summary)
    check(res['unknown_physical_slots']==3 and res['exact_joint_completions']==8,'Unknown count')
    res.update(status='step42d_policy_frontier_audit_complete',source_lock_manifest_sha256=LOCK,
        source_run_manifest_sha256=RUN,source_step42b_manifest_sha256=c.AUDIT,
        script_sha256=own(),verified_lock_members=len(ld),verified_run_members=len(rd),
        exact_summary_scores_and_rows_replay=True,reconstructed_L_requests=len(x.jobs),
        raw_http_response_replay=False,old_panel_inference_recommended=False,
        next_stage='Stop old-panel inference. Decide a small fixed policy menu and lock a disjoint prospective design before any new outcome access.',
        **FLAGS)
    out=root/OUT
    pin=m.rv.a.seal(out,{'summary.json':enc(res),'frontier_detail.json':enc(detail)})
    # Compact output for copy/paste; complete matrices are sealed on disk.
    compact={k:v for k,v in res.items() if k!='budget_replay'}
    compact['policy_vector_columns']=['correct_lower','correct_upper','logical_bytes','calls','S_calls','L_calls','M_calls']
    compact['budget_replay']={k:dict(feasible_queries=b['feasible_queries'],
        policies={n:[*p['correct'],p['logical_bytes'],p['calls'],*p['S_L_M_calls']] for n,p in b['policies'].items()},
        identical_path_policies=b['identical_path_policies'],
        frontier_3D_any_completion=b['frontier_3D_any_completion'],
        frontier_3D_every_completion=b['frontier_3D_every_completion'],
        ladder_minus_direct_S_M=b['ladder_minus_direct_S_M'],
        S_L_minus_direct_L=b['S_L_minus_direct_L']) for k,b in res['budget_replay'].items()}
    return dict(compact,audit_manifest_sha256=pin)

def self_test():
    # Score sharing example: marginal intervals overlap, but A robustly
    # dominates B because the uncertain physical response is shared.
    costs={'A':(100,2),'B':(110,2),'C':(90,3),'D':(100,2),'E':(100,2)}
    vals={'A':[0,1],'B':[0,1],'C':[0,1],'D':[0,1],'E':[1,0]}
    f=frontier(costs,vals)
    check(f['robustly_dominated_by']['B']==['A','D'],'Paired dominance')
    check('A' in f['on_frontier_in_any_completion'] and 'A' not in f['on_frontier_in_every_completion'],'Frontier intersection')
    check('C' in f['on_frontier_in_every_completion'],'Request count tradeoff')
    rows=[{'S_interval':[0,0],'L_interval':[0,1],'M_interval':[0,1]},
          {'S_interval':[1,1],'L_interval':[1,1],'M_interval':[0,1]}]
    ids,ws=completions(rows)
    check(len(ids)==3 and len(ws)==8,'Exact enumeration')
    check(bounds([w[0,'L']-w[0,'L'] for w in ws])==[0,0],'Shared unknown cancellation')
    check(bounds([w[0,'L']-w[0,'M'] for w in ws])==[-1,1],'Distinct unknown separation')
    return dict(status='step42d_self_test_passed',joint_completions=len(ws),
        paired_dominance=True,frontier_intersection_and_union=True,
        independent_cost_dimensions=True,shared_unknown_cancellation=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','audit'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    a=p.parse_args()
    res=self_test() if a.action=='self-test' else audit(a.root.resolve())
    print(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
