#!/usr/bin/env python3
"""Step46E: replay and analyze the frozen remedial high-cap follow-up.
No model, network, judge, refit, replacement, or new routing.
Run at BAMO root. Standalone synthetic self-test.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
OUT=BASE/'yanami_step46e_onepass_followup_analysis_v1'
PARENT=Path('experiments/step33/run_step46d_onepass_endpoints.py')
PARENT_SHA='2a32e2b961494389e081a6a00817e5da0ee63f1e03cfedab668670b04cd319ec'
DECISION='a6065c036b3ec7b4a7f264c148d2092e5d5d10ba2c7fad0257d292a73787d1a4'
ROUTE='6c98a5c58b6236e7c239844c987d18ac1dd9f1f882d133321007c6438fd137f6'
RUN='a7cbe6feb25736e6eb87a69b088bb08eca80ff7c98cf979330bbb83ed0f7345a'
N=150
BOOT_DRAWS=20000
BOOT_SEED=2026121706
NULL_DRAWS=100000
NULL_SEED=2026121705
MIN_PAIRS=135
MIN_ACCEPTED=10000
HORIZONS=(1,2,5,10,20,25,35,50,100)
METRICS=('attempts','serialized_body_bytes','image_payload_bytes','prompt_eval_count_reported',
         'eval_count_reported','cached_count_reported','server_total_duration_ns','receipt_wall_seconds')

def need(ok,why):
    if not ok: raise ValueError(why)

def enc(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def own(): return sha(Path(__file__).read_bytes())

def guard(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for pat in ('yanami_step45e*','yanami_step45f*','yanami_step45g*','yanami_step45h*','yanami_step45i*','yanami_step46f*'):
        need(not any((root/BASE).glob(pat)),'Unexpected downstream artifacts')
    for pat,allowed in (('yanami_step46c*',BASE/'yanami_step46c_onepass_route_lock_v1'),
                        ('yanami_step46d*',BASE/'yanami_step46d_onepass_endpoints_run_v1'),('yanami_step46e*',OUT)):
        for p in (root/BASE).glob(pat):
            need(p==root/allowed and p.is_dir() and not p.is_symlink(),'Unexpected stage directory')

def load(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink(),'Missing pinned Step46D')
    b=p.read_bytes();need(sha(b)==PARENT_SHA,'Pinned Step46D script SHA mismatch')
    ns=dict(__name__='pinned_step46e_endpoint',__file__=str(p))
    exec(compile(b,str(p),'exec'),ns)
    d=SimpleNamespace(**ns)
    need(d.DECISION_PIN==DECISION and d.LOCK_PIN==ROUTE and d.CAP==592,'Source constants')
    c,m=d.deps(root)
    # Only widen prior directory guards to include this exact analysis directory.
    # No on-disk code modifications, and no outcome data enter feature construction.
    old=ns['guard'];ns['guard']=guard
    try:
        summary,scores,x,receipts=d.replay_run(root,c,m,DECISION,ROUTE,RUN)
    finally: ns['guard']=old
    need(summary['status']=='step46d_onepass_endpoints_complete_followup_analysis_pending'
         and summary['model_calls']==summary['generation_attempt_slots']==summary['scoreable_generation_receipts']==592
         and summary['interval_counts']=={'correct':546,'incorrect':46,'uncertain':0}
         and summary['logical_scoring_status_counts']=={'correct':546,'wrong':6,'abstain':40}
         and summary['endpoints']['S']['correct_bounds']==[252,252]
         and summary['endpoints']['M']['correct_bounds']==[294,294]
         and summary['followup_evaluated'] is False and summary['source_step45_primary_gate_failed'] is True,
         'Actual endpoint summary mismatch')
    proto=json.loads(x.files['step45a_protocol_frozen.json'])
    frozen=json.loads(x.files['protocol.json'])['frozen_method']
    need(frozen=={k:proto[k] for k in frozen}
         and proto['statistics']['bootstrap_draws']==BOOT_DRAWS and proto['statistics']['bootstrap_seed']==BOOT_SEED
         and proto['sample_size']['minimum_complete_verified_pairs']==MIN_PAIRS
         and proto['matched_control']['minimum_accepted_draws']==MIN_ACCEPTED
         and proto['matched_control']['draws']==NULL_DRAWS and proto['matched_control']['seed']==NULL_SEED,
         'Frozen protocol constants')
    # All writer intents, results, notes, and bytes were already fully replayed in
    # Step46C reconstruction. Read pinned receipts for their historical telemetry.
    bindings=json.loads(x.files['writer_cost_bindings_private.json'])
    _,read=m.b.tree_reader(root/m.b.RUN,c.WRITE_RUN_PIN)
    writers=[]
    for w in bindings:
        key=w['group'];rec=read(f'write/receipts/{key}.json')
        need(rec['intent']['cell']==key,'Writer receipt binding')
        z=m.b.validate_result(rec['result'])
        writers.append(dict(w,metrics=metrics(z,w['writer_body_bytes'],w['writer_M_bytes'])))
    need(len(writers)==300 and len({(w['episode'],w['role']) for w in writers})==300
         and sum(w['writer_body_bytes'] for w in writers)==16948416
         and sum(w['eligible'] for w in writers)==298
         and sum(w['eligible'] and not w['cap2_M_fits'] for w in writers)==2,'Writer cost ledger')
    return summary,scores,x,receipts,writers

def combine(terms,physical):
    """Interval of a weighted score contrast; cancel identical physical scores first."""
    coeff=defaultdict(Fraction)
    for key,c in terms: coeff[key]+=c
    lo=hi=Fraction(0)
    for key,c in coeff.items():
        if not c: continue
        l,u=physical[key]
        if c>0:lo+=c*l;hi+=c*u
        else:lo+=c*u;hi+=c*l
    return lo,hi

def scale(x,a): return tuple(v*a for v in x)
def pair_sum(a): return tuple(sum(v[i] for v in a) for i in (0,1))
def float_pair(x): return [float(v) for v in x]

def rows_for(routes, scores, null):
    byphysical={}
    for lid,z in scores.items():
        need(z['logical_id']==lid and z['interval'] in ([0,0],[0,1],[1,1]),'Score interval')
        k=z['request_sha256'];iv=tuple(z['interval'])
        need(k not in byphysical or byphysical[k]==iv,'Shared receipt interval mismatch')
        byphysical[k]=iv
    accept=null['accepted_draws'];need(accept>0,'No accepted draws')
    counts=null['accepted_S_selection_counts']
    exact={qid:Fraction(g['candidate_voluntary_S'],g['movable_count'])
          for g in null['stratum_rows'] for qid in g['query_ids']}
    need(set(exact)==set(counts)=={r['query_id'] for r in routes if r['movable']},'Matched movable coverage')
    seen=set();rows=[]
    for r in sorted(routes,key=lambda r:(r['episode'],r['question_role'])):
        q=r['query_id'];need(q not in seen,'Duplicate query');seen.add(q)
        ep=r['endpoints'];cand=r['candidate'];direct=r['direct']
        keys={arm:j['request_sha256'] for arm,j in ep.items()}
        for arm,j in ep.items():
            z=scores[j['logical_id']]
            need(z['query_id']==q and z['arm']==arm and all(z[k]==j[k] for k in
                ('request_sha256','serialized_body_bytes','memory_bytes','prompt_bytes')),'Score route join')
        def t(a,b=1):return (keys[a],Fraction(b))
        cand_terms=[t(cand)];direct_terms=[t(direct)]
        if r['movable']:
            p=Fraction(counts[q],accept);p0=exact[q]
            need(0<=p<=1 and 0<=p0<=1 and direct=='M' and set(ep)=={'S','M'},'Movable routing')
            null_terms=[t('S',p),t('M',1-p)]
            uncond_terms=[t('S',p0),t('M',1-p0)]
        else:
            need(cand==direct and set(ep)=={cand},'Fixed routing')
            p=p0=Fraction(cand=='S');null_terms=uncond_terms=direct_terms
        inverse=lambda terms:[(k,-v) for k,v in terms]
        val=lambda terms:combine(terms,byphysical)
        v=dict(query_id=q,episode=r['episode'],role=r['question_role'],scenario=r['scenario'],
            movable=r['movable'],candidate=cand,direct=direct,note_status=r['note_status'],
            conditional_S_probability=float(p),count_matched_S_probability=float(p0),
            candidate_score=val(cand_terms),direct_score=val(direct_terms),
            conditional_expected_score=val(null_terms),count_matched_expected_score=val(uncond_terms),
            matched_gap=val(cand_terms+inverse(null_terms)),
            count_matched_gap=val(cand_terms+inverse(uncond_terms)),
            direct_gap=val(cand_terms+inverse(direct_terms)),
            candidate_body=ep[cand]['serialized_body_bytes'],direct_body=ep[direct]['serialized_body_bytes'],
            candidate_memory=ep[cand]['memory_bytes'],direct_memory=ep[direct]['memory_bytes'],
            conditional_expected_body=(p*ep['S']['serialized_body_bytes']+(1-p)*ep['M']['serialized_body_bytes']
                                       if r['movable'] else ep[cand]['serialized_body_bytes']),
            candidate_status=scores[ep[cand]['logical_id']]['status'],
            direct_status=scores[ep[direct]['logical_id']]['status'])
        if r['movable']:
            v['S_minus_candidate']=val([t('S')]+inverse(cand_terms))
            v['M_minus_candidate']=val([t('M')]+inverse(cand_terms))
            v['S_body_minus_M']=ep['S']['serialized_body_bytes']-ep['M']['serialized_body_bytes']
            v['S_minus_M']=val([t('S'),t('M',-1)])
        rows.append(v)
    need(len(seen)==len(routes) and set(scores)=={j['logical_id'] for r in routes for j in r['endpoints'].values()},'Exact score coverage')
    return rows

def comp_rows(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['episode']].append(r)
    out=[]
    for ep,a in sorted(groups.items()):
        need(len(a)==2 and {r['role'] for r in a}=={'A','B'} and len({r['scenario'] for r in a})==1,'Complete paired component')
        out.append(dict(episode=ep,scenario=a[0]['scenario'],
            **{k:scale(pair_sum([r[k] for r in a]),Fraction(1,2)) for k in
               ('matched_gap','direct_gap','count_matched_gap','candidate_score','direct_score',
                'conditional_expected_score','count_matched_expected_score')},
            candidate_body=sum(r['candidate_body'] for r in a),direct_body=sum(r['direct_body'] for r in a)))
    return out

def percentile(v,p):
    a=sorted(v);need(bool(a),'Empty percentile')
    i=(len(a)-1)*p;k=math.floor(i);f=i-k
    return a[k]+f*(a[min(k+1,len(a)-1)]-a[k])

def bootstrap(comps,draws=BOOT_DRAWS,seed=BOOT_SEED):
    # Same resampled complete component indices for both accuracy contrasts
    # and bytes; no recomputation of conditional inclusion probabilities.
    a=sorted(comps,key=lambda r:r['episode']);n=len(a)
    vals=[tuple(map(float,(*r['matched_gap'],*r['direct_gap'],r['candidate_body'],r['direct_body']))) for r in a]
    rng=random.Random(seed);cols=[[] for _ in range(5)]
    for _ in range(draws):
        ids=[rng.randrange(n) for _ in range(n)]
        s=[0.0]*6
        for i in ids:
            v=vals[i]
            for k in range(6):s[k]+=v[k]
        for k in range(4):cols[k].append(s[k]/n)
        need(s[5]>0,'Positive direct bytes')
        cols[4].append(1-s[4]/s[5])
    return dict(draws=draws,seed=seed,unit='complete component (both questions)',
        matched_gap_outer_95=[percentile(cols[0],.025),percentile(cols[1],.975)],
        direct_gap_outer_95=[percentile(cols[2],.025),percentile(cols[3],.975)],
        query_body_saving_95=[percentile(cols[4],.025),percentile(cols[4],.975)],
        method='Python Random, shared sorted-component resamples, linear-interpolated percentile outer envelope; locked null probabilities fixed')

def descriptive_ranks(rows,null):
    # Reproduce the exact PRE-OUTCOME draw order/digest/counts to score the
    # existing reference draws. No new seed, no resampling for primary.
    ids={r['query_id']:i for i,r in enumerate(rows)}
    gs=[(tuple(ids[q] for q in g['query_ids']),g['candidate_voluntary_S']) for g in null['stratum_rows']]
    movable={i for g,_ in gs for i in g}
    need(movable=={i for i,r in enumerate(rows) if r['movable']},'Exact rank pool')
    # For each random assignment compare random vs candidate with receipt
    # cancellation; different queries have distinct physical scores.
    base=[sum(rows[i]['M_minus_candidate'][j] for i in movable) for j in (0,1)]
    delta={i:[rows[i]['S_minus_candidate'][j]-rows[i]['M_minus_candidate'][j] for j in (0,1)] for i in movable}
    # Individual query contrast bounds are integer, not fractional.
    base=list(map(int,base));delta={i:list(map(int,v)) for i,v in delta.items()}
    cost={i:rows[i]['S_body_minus_M'] for i in movable}
    direct=sum(r['direct_body'] for r in rows);ceiling=sum(r['candidate_body'] for r in rows)
    need(direct==null['direct_query_body_bytes'] and ceiling==null['candidate_query_body_bytes'],'Rank byte ceilings')
    rng=random.Random(null['seed']);h=hashlib.sha256();accept=0;counts=Counter();ge_lo=ge_hi=gt_lo=gt_hi=0;mean_l=mean_u=0
    for _ in range(null['draws']):
        drawn=[i for pool,k in gs for i in rng.sample(pool,k)]
        if direct+sum(cost[i] for i in drawn)>ceiling: continue
        accept+=1;counts.update(drawn);h.update(enc(drawn)+b'\n')
        l=base[0]+sum(delta[i][0] for i in drawn);u=base[1]+sum(delta[i][1] for i in drawn)
        ge_lo+=l>=0;ge_hi+=u>=0;gt_lo+=l>0;gt_hi+=u>0;mean_l+=l;mean_u+=u
    need(accept==null['accepted_draws'] and h.hexdigest()==null['accepted_draw_order_sha256']
         and {rows[i]['query_id']:counts[i] for i in movable}==null['accepted_S_selection_counts'],
         'Identical accepted-draw order, counts and digest')
    return dict(accepted_draws=accept,accepted_draw_order_sha256=h.hexdigest(),
        fraction_random_at_least_candidate_bounds=[ge_lo/accept,ge_hi/accept],
        fraction_random_strictly_better_bounds=[gt_lo/accept,gt_hi/accept],
        candidate_minus_random_mean_gap_bounds=[-mean_u/(accept*len(rows)),-mean_l/(accept*len(rows))],
        scope='Descriptive conditional policy ranks on fixed endpoint outcomes, ties included in at-least; not a population p-value')

def metrics(z,body,image):
    need(type(body) is int and type(image) is int and body>=image>=0,'Exact body/pixel bytes')
    t=z.get('telemetry') or {}
    a=dict(attempts=1,serialized_body_bytes=body,image_payload_bytes=image,
           prompt_eval_count_reported=t.get('prompt_eval_count'),eval_count_reported=t.get('eval_count'),
           cached_count_reported=t.get('prompt_eval_cached_count'),server_total_duration_ns=t.get('total_duration_ns'),
           receipt_wall_seconds=z.get('wall_seconds'))
    for k,v in a.items():
        need(v is None or (type(v) in ((int,float) if k=='receipt_wall_seconds' else (int,)) and math.isfinite(v) and v>=0),
             'Invalid receipt metric: '+k)
    return a

def totals(ms):
    out={}
    for k in METRICS:
        a=[v[k] for v in ms if v[k] is not None];s=math.fsum(a) if k=='receipt_wall_seconds' else sum(a)
        out[k]=dict(known=len(a),expected=len(ms),known_sum=s,complete_total=s if len(a)==len(ms) else None)
    return out

def comparison(c,d,wc,wd,k):
    qa,qb,wa,wb=[v[k]['complete_total'] for v in (c,d,wc,wd)]
    if None in (qa,qb,wa,wb):return dict(complete=False,reason='Missing recorded metric, not zero filled')
    per=qb-qa;extra=wa-wb
    # exact rational arithmetic on recorded numeric values
    if per>0:
        threshold=max(1,math.floor(Fraction(extra)/Fraction(per))+1);status='eventually_strict_saving'
    elif per==0 and extra<0:threshold=1;status='constant_strict_saving'
    else:threshold=None;status='initial_saving_only_not_sustained' if extra-per<0 else 'no_sustained_strict_saving'
    return dict(complete=True,candidate_query_per_pass=qa,direct_query_per_pass=qb,
        candidate_writer_once=wa,direct_writer_once=wb,extra_candidate_writer_cost=extra,
        per_pass_direct_minus_candidate=per,warm_saving_ratio=1-qa/qb if qb else None,
        sustained_strict_saving_min_integer_passes=threshold,status=status,
        horizons={str(h):dict(candidate=wa+h*qa,direct=wb+h*qb,
             saving_ratio=1-(wa+h*qa)/(wb+h*qb) if wb+h*qb else None) for h in HORIZONS})

def cost_report(x,scores,receipts,writers):
    q={a:[] for a in ('candidate','direct')}
    hist={a:[] for a in q};mem={a:0 for a in q}
    for r in x.routes:
        for a in q:
            j=scores[r['endpoints'][r[a]]['logical_id']]
            q[a].append(metrics(receipts[j['request_sha256']],j['serialized_body_bytes'],j['image_bytes']))
            hist[a].append(j['history_bytes']);mem[a]+=j['memory_bytes']
    c,d=(totals(q[a]) for a in ('candidate','direct'))
    wc=totals([w['metrics'] for w in writers]);we=totals([w['metrics'] for w in writers if w['eligible']])
    wd=totals([w['metrics'] for w in writers if w['eligible'] and not w['cap2_M_fits']])
    eligible={(r['episode'],r['question_role']) for r in x.routes}
    need({(w['episode'],w['role']) for w in writers if w['eligible']}==eligible
        and {(w['episode'],w['role']) for w in writers if w['eligible'] and not w['cap2_M_fits']}
           =={(r['episode'],r['question_role']) for r in x.routes if not r['M_feasible']},'Writer geometry joins')
    return dict(warm=dict(candidate=c,direct=d,candidate_memory_bytes=mem['candidate'],direct_memory_bytes=mem['direct'],
                          candidate_history_bytes=sum(hist['candidate']),direct_history_bytes=sum(hist['direct'])),
        upfront_writer=dict(candidate_all_locked_targets=wc,candidate_verified_targets_only=we,direct_M_infeasible_verified_targets=wd),
        cold_all_actual_writer={k:comparison(c,d,wc,wd,k) for k in METRICS},
        cold_verified_targets_only={k:comparison(c,d,we,wd,k) for k in METRICS},
        scope='Counterfactual sum of historical actual receipts, one query per verified task per pass. Cold candidate includes all locked writer attempts; direct control optimistically knows targets with M infeasible. Repeated same panel, stationary additive costs, reused notes; not runtime or live-policy latency. No cost assigned to excluded queries.')

def analyze(x,scores,receipts,writers,locked=N,boot_draws=BOOT_DRAWS,boot_seed=BOOT_SEED):
    null=x.null;rows=rows_for(x.routes,scores,null);comps=comp_rows(rows);n=len(comps);q=len(rows)
    eps=null['mc_allowance'];g=scale(pair_sum([r['matched_gap'] for r in comps]),Fraction(1,n))
    dg=scale(pair_sum([r['direct_gap'] for r in comps]),Fraction(1,n))
    p=bootstrap(comps,boot_draws,boot_seed);w=p['matched_gap_outer_95']
    adjusted=[w[0]-eps,w[1]+eps]
    rank=descriptive_ranks(rows,null)
    need(all(abs(a-b)<1e-12 for a,b in zip(rank['candidate_minus_random_mean_gap_bounds'],g)),
         'Draw replay equals marginal expected gap')
    body_c=sum(r['candidate_body'] for r in rows);body_d=sum(r['direct_body'] for r in rows)
    save=1-body_c/body_d
    gates=dict(sample_count=n>=MIN_PAIRS,conditional_draw_count=null['accepted_draws']>=MIN_ACCEPTED,
        matched_accuracy_lower_after_MC_strictly_positive=adjusted[0]>0,
        query_byte_saving_bootstrap_lower_strictly_positive=p['query_body_saving_95'][0]>0)
    summary=dict(complete_verified_pairs=n,locked_components=locked,excluded_pairs=locked-n,eligible_questions=q,
        matched_candidate_minus_expected_accuracy_bounds=float_pair(g),
        matched_gap_MC_widened_identification=[float(g[0])-eps,float(g[1])+eps],
        candidate_minus_direct_accuracy_bounds=float_pair(dg),
        bootstrap=dict(p,matched_gap_outer_95_MC_adjusted=adjusted),
        mc_allowance=eps,query_body_bytes_candidate=body_c,query_body_bytes_direct=body_d,
        warm_query_body_byte_saving_ratio=save,
        conditional_random_expected_query_body_bytes=float(sum(r['conditional_expected_body'] for r in rows)),
        missing_pair_sensitivity=dict(matched_gap_over_all_locked_components=
            [(float(g[0])*n-(locked-n))/locked,(float(g[1])*n+(locked-n))/locked],
            matched_gap_over_all_MC_adjusted=[((float(g[0])-eps)*n-(locked-n))/locked,
                                             ((float(g[1])+eps)*n+(locked-n))/locked],
            direct_gap_over_all_locked_components=[(float(dg[0])*n-(locked-n))/locked,(float(dg[1])*n+(locked-n))/locked],
            missing_components=locked-n,scope='Identification bounds, not confidence intervals; missing pair differences in [-1,1], no imputed costs'),
        criterion_gates=gates,followup_positive_evidence=all(gates.values()),conditional_random_rank=rank,
        cost_accounting=cost_report(x,scores,receipts,writers))
    sums=lambda a,k:float_pair(pair_sum([r[k] for r in a]))
    def describe(a):
        out={'questions':len(a),'components':len({r['episode'] for r in a}),
             'candidate_routes':dict(Counter(r['candidate'] for r in a)),'direct_routes':dict(Counter(r['direct'] for r in a)),
             'candidate_status_counts':dict(Counter(r['candidate_status'] for r in a)),
             'direct_status_counts':dict(Counter(r['direct_status'] for r in a)),
             'note_status_counts':dict(Counter(r['note_status'] for r in a)),
             'candidate_query_body_bytes':sum(r['candidate_body'] for r in a),'direct_query_body_bytes':sum(r['direct_body'] for r in a),
             'direct_errors_fixed_known':sum(r['direct_score']==(0,0) and r['candidate_score']==(1,1) for r in a),
             'direct_correct_lost_known':sum(r['direct_score']==(1,1) and r['candidate_score']==(0,0) for r in a),
             'paired_direct_gap_sign_counts':dict(Counter('win' if r['direct_gap']==(1,1) else 'loss' if r['direct_gap']==(-1,-1)
                else 'tie' if r['direct_gap']==(0,0) else 'uncertain' for r in a))}
        for k in ('candidate_score','direct_score','conditional_expected_score','count_matched_expected_score','matched_gap','direct_gap','count_matched_gap'):
            z=sums(a,k);out[k+'_total_bounds']=z;out[k+'_mean_bounds']=[v/len(a) for v in z]
        return out
    summary['policy_scores']=describe(rows)
    summary['by_scenario']={s:describe([r for r in rows if r['scenario']==s]) for s in sorted({r['scenario'] for r in rows})}
    summary['movable_diagnostic']={a:describe([r for r in rows if r['movable'] and r['candidate']==a]) for a in ('S','M')
                                   if any(r['movable'] and r['candidate']==a for r in rows)}
    # Fractions retained until final serialization for exact expected-score sums.
    def plain(z):
        if isinstance(z,Fraction):return float(z)
        if isinstance(z,dict):return {k:plain(v) for k,v in z.items()}
        if isinstance(z,(tuple,list)):return [plain(v) for v in z]
        return z
    return summary,plain(rows),plain(comps)

def seal(dest,docs):
    need(not dest.is_symlink() and 'manifest.json' not in docs,'Unsafe destination')
    data={k:enc(v) for k,v in docs.items()}
    data['manifest.json']=enc({k:sha(v) for k,v in data.items()})
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as td:
            stage=Path(td)/'stage';stage.mkdir()
            for k,v in data.items():(stage/k).write_bytes(v)
            stage.rename(dest)
    need(dest.is_dir() and set(p.name for p in dest.iterdir())==set(data)
         and all((dest/k).is_file() and not (dest/k).is_symlink() and (dest/k).read_bytes()==v for k,v in data.items()),
         'Existing sealed analysis differs; preserve it')
    return sha(data['manifest.json'])

def run(root):
    guard(root);print(json.dumps(dict(phase='replay_sealed_writer_route_endpoint_manifests',model_calls=0)),flush=True)
    ep,scores,x,receipts,writers=load(root)
    print(json.dumps(dict(phase='sealed_endpoint_replay_complete',requests=592,model_calls=0)),flush=True)
    need(len(x.routes)==298 and x.null['accepted_draws']==42586 and x.null['mc_allowance']==0.011355081691362737,'Actual frozen gates')
    s,q,c=analyze(x,scores,receipts,writers)
    need(s['complete_verified_pairs']==149 and s['query_body_bytes_candidate']==9784194 and s['query_body_bytes_direct']==17932408,'Actual locked totals')
    # Mandatory original-vs-follow-up separation; no rewriting the failed primary.
    s.update(status='step46e_onepass_remedial_followup_analysis_complete',script_sha256=own(),
        endpoint_script_sha256=PARENT_SHA,decision_manifest_sha256=DECISION,route_lock_manifest_sha256=ROUTE,
        endpoint_run_manifest_sha256=RUN,step45_design_manifest_sha256=ep['step45_design_manifest_sha256'],
        write_run_manifest_sha256=ep['write_run_manifest_sha256'],excluded_by_episode=x.info['excluded_by_episode'],
        attrition_by_scenario=x.info['by_scenario'],endpoint_descriptive_scores=ep['endpoints'],
        endpoint_receipts_replayed=592,writer_receipts_replayed=300,endpoint_outcomes_read=592,
        model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,source_qa_values_read=0,test_qa_read=0,
        source_step45_primary_gate_failed=True,source_step45_primary_evaluated=False,primary_evaluated=False,
        primary_positive_evidence=False,followup_evaluated=True,method_frozen_for_followup=True,
        original_results_changed=False,original_labels_changed=False,independent_replication=False,independent_human_gold=False,
        prospective_evidence=False,calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False,
        runtime_fit_verified=False,complete_prior_exposure_certified=False,
        scope='Outcome-blind-designed remedial follow-up on the same locked panel after Step45 verification gate failed; no original primary result, no independent replication. Known-target two-option model-assisted visual QA, one model, high cap only. Approximate descriptive bootstrap, not a finite-sample confidence guarantee. No direct-M noninferiority or all-cost dominance claim.')
    pin=seal(root/OUT,{'summary.json':s,'query_results_private.json':q,'component_results_private.json':c})
    # Compact terminal report; full sealed summary preserves every metric,
    # horizon, attribution table, and source pin.
    brief={k:v for k,v in s.items() if k not in ('cost_accounting','movable_diagnostic','by_scenario')}
    costs=s['cost_accounting']
    def compact(v):
        return {k:{a:x.get(a) for a in ('complete','candidate_query_per_pass','direct_query_per_pass',
            'candidate_writer_once','direct_writer_once','warm_saving_ratio',
            'sustained_strict_saving_min_integer_passes','status','reason')}
            for k,x in v.items()}
    brief['cold_all_actual_writer']=compact(costs['cold_all_actual_writer'])
    brief['cold_verified_targets_only']=compact(costs['cold_verified_targets_only'])
    brief['cold_body_bytes_full_horizons']=costs['cold_all_actual_writer']['serialized_body_bytes']['horizons']
    brief['full_summary_path']=(OUT/'summary.json').as_posix()
    brief['analysis_manifest_sha256']=pin
    return brief

def self_test():
    # Standalone mathematical fixtures with known conditional assignments,
    # uncertainty, exact shared cancellation, strict break-even, and seal.
    need(combine([('x',1),('x',-1)],{'x':(0,1)})==(0,0),'Shared unknown cancels')
    need(combine([('x',1),('y',-1)],{'x':(0,1),'y':(1,1)})==(-1,0),'Unshared uncertainty')
    need(percentile([0,10],.025)==.25,'Linear percentile')
    routes=[];score={};rec={};writers=[]
    for i,(ep,role,cand,movable,sc,mc) in enumerate([
        ('T1','A','S',True,1,0),('T1','B','M',True,0,1),
        ('T2','A','S',False,1,0),('T2','B','M',False,0,1)]):
        q=f'{ep}/{role}';direct='M' if movable else cand;ends={}
        for a in (('S','M') if movable else (direct,)):
            key=q+a;cost=10 if a=='S' else 20;v=sc if a=='S' else mc
            j=dict(logical_id=key,request_sha256=key,serialized_body_bytes=cost,memory_bytes=cost-1,
                prompt_bytes=2,image_bytes=1 if a=='M' else 0,history_bytes=1)
            ends[a]={k:j[k] for k in ('logical_id','request_sha256','serialized_body_bytes','memory_bytes','prompt_bytes')}
            score[key]=dict(j,query_id=q,arm=a,interval=[v,v],status='correct' if v else 'wrong')
            rec[key]=dict(telemetry={'prompt_eval_count':cost,'eval_count':1},wall_seconds=float(cost))
        routes.append(dict(query_id=q,episode=ep,question_role=role,scenario='X',candidate=cand,direct=direct,
            movable=movable,M_feasible=movable or direct=='M',note_status='stored',endpoints=ends))
        writers.append(dict(episode=ep,role=role,eligible=True,cap2_M_fits=movable or direct=='M',
            metrics=metrics(rec[q+cand],30,1)))
    rng=random.Random(123);counts=Counter();h=hashlib.sha256()
    for _ in range(100):
        drawn=rng.sample((0,1),1);counts.update(drawn);h.update(enc(drawn)+b'\n')
    null=dict(draws=100,seed=123,accepted_draws=100,mc_allowance=.1,
        accepted_draw_order_sha256=h.hexdigest(),accepted_S_selection_counts={routes[i]['query_id']:counts[i] for i in (0,1)},
        direct_query_body_bytes=70,candidate_query_body_bytes=60,
        stratum_rows=[dict(query_ids=['T1/A','T1/B'],candidate_voluntary_S=1,movable_count=2)])
    x=SimpleNamespace(routes=routes,null=null)
    s,q,c=analyze(x,score,rec,writers,locked=3,boot_draws=100,boot_seed=321)
    need(s['policy_scores']['candidate_score_total_bounds']==[4,4] and s['candidate_minus_direct_accuracy_bounds']==[.25,.25],
        'Known policy comparison')
    need(s['matched_candidate_minus_expected_accuracy_bounds']==[counts[1]/200]*2,'Exact matched expectation')
    need(s['conditional_random_rank']['fraction_random_at_least_candidate_bounds']==[counts[0]/100]*2,'Rank includes ties')
    need(s['missing_pair_sensitivity']['direct_gap_over_all_locked_components']==[-1/6,.5],'Missing pair sensitivity')
    z=s['cost_accounting']['cold_all_actual_writer']['serialized_body_bytes']
    need(z['sustained_strict_saving_min_integer_passes']==10 and z['horizons']['10']['saving_ratio']>0,'Strict break-even')
    need(not s['followup_positive_evidence'],'Conjunctive count gate')
    need(s['bootstrap']==analyze(x,score,rec,writers,locked=3,boot_draws=100,boot_seed=321)[0]['bootstrap'],'Deterministic bootstrap')
    score['T2/AS']['interval']=[0,1];score['T1/AS']['interval']=[0,1]
    u,rows,_=analyze(x,score,rec,writers,locked=3,boot_draws=100,boot_seed=321)
    need(rows[2]['matched_gap']==[0,0] and rows[2]['direct_gap']==[0,0] and u['candidate_minus_direct_accuracy_bounds']==[0,.25],
         'Unknown scores preserved with shared cancellation')
    with TemporaryDirectory() as td:
        p=Path(td)/'sealed';h=seal(p,{'summary.json':s});need(h==seal(p,{'summary.json':s}),'Replay')
        try:seal(p,{'summary.json':{'changed':True}})
        except ValueError:pass
        else:raise AssertionError('Overwrite guard')
    return dict(status='step46e_onepass_followup_self_test_passed',component_bootstrap=True,
        known_conditional_random_expectation=True,conditional_draw_digest_replay=True,shared_unknown_cancellation=True,
        all_locked_missing_pair_bounds=True,exact_strict_amortization=True,conjunctive_gate=True,
        deterministic_bootstrap=True,overwrite_guard=True,model_calls=0,judge_calls=0,new_sketch_writes=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('self-test','analyze'))
    p.add_argument('--decision-manifest');p.add_argument('--route-lock-manifest');p.add_argument('--run-manifest')
    x=p.parse_args()
    if x.action=='self-test':v=self_test()
    else:
        need((x.decision_manifest,x.route_lock_manifest,x.run_manifest)==(DECISION,ROUTE,RUN),'Use exact frozen manifest pins')
        v=run(Path.cwd())
    print(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__': main()
