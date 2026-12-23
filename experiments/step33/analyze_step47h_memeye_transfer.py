#!/usr/bin/env python3
"""Step47H: offline descriptive native MemEye transfer and amortized cost analysis.

Replay sealed Step47D/E/F/G artifacts, score pre-outcome matched-null draws
on the fixed endpoint receipts, and report the frozen descriptive criterion.
No official MemEye evaluation, population inference, new calls or fitting.
The output directory contains aggregate-only JSON, no prompts/keys/answers.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path("results/step33")
OUT=BASE/"memeye_step47h_transfer_analysis_v1"
PARENT=Path("experiments/step33/run_step47g_memeye_endpoints.py")
PARENT_SHA="3c470e862979dfb3ed32434912d8ae350e68bf19cf3985a2d674e30c54af1efa"
DP="8dc89b5713339e44dacd52e2f966a487c2367c5477d58d13a94ae13d5cadbfa8"
MP="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
LP="9d70a5736c7c9a9a6453fad62050ab104f25b9172fbc4a396d0de038a7ed3319"
RP="be2233634534d4e02c5d14cb121a16bf6e905c16df46773c86453e1f6d772da5"
EP="5338ebf423d63dff8441df4b3f506dbd2f17c816d99a9b919a899c51827aa095"
GP="9b8a5d4335ba1d823bb91fbf73644c3d3f86d846261017852d7533196f8dd99e"
LOCKED=99;N=98;CALLS=294;MIN_Q=90;MIN_ACCEPTED=10000
DRAWS=100000;SEED=2026121805
ARMS=("D","S","M")
METRICS=("attempts","serialized_body_bytes","image_payload_bytes","prompt_eval_count",
         "prompt_eval_cached_count","conservative_prompt_count_upper","eval_count",
         "server_total_duration_ns","receipt_wall_seconds")
HORIZONS=(1,2,5,9,10,20,25,50,100)
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    original_results_changed=False,original_labels_changed=False,old_endpoint_outcomes_read=0,
    independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,prospective_evidence=False,calibration_authorized=False,
    risk_guarantee_claimed=False,context_truncation_certified=False,runtime_fit_verified=False,
    inference_authorized=False,endpoint_inference_authorized=False,evaluation_authorized=False,
    confirmatory_success_claimed=False)

def need(c,msg):
    if not c:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def deps(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==PARENT_SHA,"Pinned Step47G script mismatch")
    t=importlib.util.spec_from_file_location("_memeye47h_g",p)
    g=importlib.util.module_from_spec(t);sys.modules[t.name]=g;t.loader.exec_module(g)
    need((g.DP,g.MP,g.LP,g.RP,g.EP)==(DP,MP,LP,RP,EP) and g.CAP==CALLS and g.N==N and g.LOCKED==LOCKED,
         "Actual frozen source identity")
    f,m=g.deps(root)
    need((f.DRAWS,f.SEED,f.MIN_Q,f.MIN_ACCEPTED)==(DRAWS,SEED,MIN_Q,MIN_ACCEPTED),"Frozen comparison constants")
    return g,f,m

def guard(root):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Analysis exists; preserve sealed results")
    need(not any((root/BASE).glob("memeye_step47[i-z]*")) and not any((root/BASE).glob("memeye_step48*")),
         "Later stage exists; do not overwrite the analysis")
    need(not any((root/BASE).glob("memeye_step47h*")),"Unexpected prior Step47H artifacts")

def metric(z,body,image):
    need(type(body) is int and type(image) is int and body>=image>=0,"Logical byte accounting")
    t=z.get("telemetry") or {}
    # Telemetry is compared only where the pinned operational guard passed.
    if not z["scoreable"]:t={}
    r=dict(attempts=1,serialized_body_bytes=body,image_payload_bytes=image,
       prompt_eval_count=t.get("prompt_eval_count"),prompt_eval_cached_count=t.get("prompt_eval_cached_count"),
       conservative_prompt_count_upper=t.get("conservative_prompt_count_upper"),eval_count=t.get("eval_count"),
       server_total_duration_ns=t.get("total_duration_ns"),receipt_wall_seconds=z.get("wall_seconds"))
    for k,v in r.items():
        need(v is None or (type(v) in ((float,int) if k=="receipt_wall_seconds" else (int,)) and
             math.isfinite(v) and v>=0),"Invalid telemetry metric: "+k)
    return r

def totals(rows):
    out={}
    for k in METRICS:
        a=[r[k] for r in rows if r[k] is not None]
        v=math.fsum(a) if k=="receipt_wall_seconds" else sum(a)
        out[k]=dict(known=len(a),expected=len(rows),known_sum=v,complete_total=v if len(a)==len(rows) else None)
    return out

def load(root,g,f,m):
    s,sc,x,rs=g.replay_run(root,f,m,DP,MP,LP,RP,EP,GP)
    need(s["status"]=="step47g_memeye_endpoints_complete_transfer_analysis_pending" and
         s["script_sha256"]==PARENT_SHA and s["locked_questions"]==LOCKED and s["eligible_questions"]==N and
         s["excluded_questions"]==1 and s["binding_dispositions"]=={"eligible":98,"unresolved_or_ambiguous_nested_key":1} and
         s["model_calls"]==s["generation_attempt_slots"]==s["scoreable_generation_receipts"]==
         s["endpoint_result_records_scored"]==CALLS and s["physical_generation_status_counts"]=={"generated":294} and
         s["logical_scoring_status_counts"]=={"abstain":123,"wrong":38,"correct":133} and
         s["interval_counts"]=={"correct":133,"incorrect":161,"uncertain":0} and
         {a:s["endpoints"][a]["correct_bounds"] for a in ARMS}=={"D":[0,0],"S":[41,41],"M":[92,92]} and
         {a:s["endpoints"][a]["exact_UNKNOWN"] for a in ARMS}=={"D":88,"S":35,"M":0} and
         {a:s["endpoints"][a]["logical_serialized_body_bytes"] for a in ARMS}=={"D":129988,"S":175442,"M":7045970} and
         s["judge_calls"]==s["new_sketch_writes"]==s["network_downloads"]==0 and s["primary_evaluated"] is False and
         s["policy_analysis_authorized"] is False and s["matched_null_locked_before_endpoint_outcomes"] is True and
         s["accepted_conditional_draws"]==89885 and s["mc_allowance"]==0.005773084146969654,
         "Exact actual Step47G receipt")
    need(x.info["native_answer_keys_bound"]==N and x.info["top_level_exact_text_agreements"]==0 and
         x.info["top_level_no_exact_option_text_match"]==N,"Frozen native key scope")
    disp=json.loads(x.files["binding_dispositions_private.json"])
    need(len(disp)==LOCKED and Counter(v["status"] for v in disp.values())==Counter(s["binding_dispositions"]),
         "Frozen question attrition")
    # Writer run was already replayed by Step47F reconstruction. Read pinned
    # historical receipt telemetry without requesting any new Sketch.
    w=json.loads(x.files["writer_cost_bindings_private.json"])
    _,r=m.w.old.tree_reader(root/m.e.RUN,RP)
    writers=[]
    for a in w:
        h=a["writer_group"];rec=r("write/receipts/"+h+".json");i=r("write/intents/"+h+".json")
        need(i==rec["intent"] and i["cell"]==h and a["note_status"]=="stored","Original writer receipt binding")
        v=m.w.old.validate_result(rec["result"])
        need(v["scoreable"] is True,"Actual stored note receipt")
        writers.append(dict(a,metrics=metric(v,a["writer_body_bytes"],a["writer_M_bytes"])))
    need(len(writers)==len({a["M_sha256"] for a in writers})==81 and sum(a["linked_questions"] for a in writers)==99 and
         sum(a["writer_body_bytes"] for a in writers)==5514081 and sum(a["writer_M_bytes"] for a in writers)==4104067,
         "All 81 original writer costs, including excluded question target")
    return s,sc,x,rs,writers,disp

def interval(terms,scores):
    """Cancel identical physical-score groups before taking bounds."""
    cs=defaultdict(Fraction)
    for g,c in terms:cs[g]+=Fraction(c)
    lo=hi=Fraction(0)
    for g,c in cs.items():
        if not c:continue
        a,b=scores[g]
        if c>0:lo+=c*a;hi+=c*b
        else:lo+=c*b;hi+=c*a
    return lo,hi

def sub(a,b):return a+[(g,-c) for g,c in b]
def pairmean(v):
    need(bool(v),"Empty mean")
    return tuple(sum((a[i] for a in v),Fraction(0))/len(v) for i in (0,1))
def sum_pair(v):return tuple(sum((a[i] for a in v),Fraction(0)) for i in (0,1))
def fpair(v):return [float(a) for a in v]

def paired_rows(routes,scores,null):
    iv={g:tuple(v["interval"]) for g,v in scores.items()}
    need(all(v in ((0,0),(0,1),(1,1)) for v in iv.values()),"Score identification interval")
    a=null["accepted_draws"];need(a>0,"No accepted null draws")
    p0={q:Fraction(z["candidate_voluntary_S"],z["movable_count"]) for z in null["stratum_rows"] for q in z["query_ids"]}
    ps={q:Fraction(n,a) for q,n in null["accepted_S_selection_counts"].items()}
    need(set(ps)==set(p0)=={r["query_id"] for r in routes if r["movable"]},"Frozen movable pool")
    rows=[];seen=set()
    for r in sorted(routes,key=lambda z:z["query_id"]):
        q=r["query_id"];ep=r["endpoints"];c=r["candidate"];d=r["direct"]
        for arm,j in ep.items():
            g=j["group"];z=scores[g]
            need(g not in seen and z["group"]==g and z["query_id"]==q and z["arm"]==arm and
                 z["target_M_sha256"]==r["target_M_sha256"] and z["scenario"]==r["scenario"] and
                 all(z[k]==v for k,v in j.items()),"Exact endpoint score binding")
            seen.add(g)
        t=lambda a,w=1:[(ep[a]["group"],Fraction(w))]
        val=lambda ts:interval(ts,iv)
        ct=t(c);dt=t(d)
        if r["movable"]:
            need(d=="M" and c in ("S","M") and set(ep)==set(ARMS),"Frozen movable arms")
            p=ps[q];u=p0[q];need(0<=p<=1 and 0<=u<=1,"Valid null probability")
            nt=t("S",p)+t("M",1-p);ut=t("S",u)+t("M",1-u)
        else:
            need(c==d,"Fixed routes shared")
            p=u=Fraction(c=="S");nt=ut=dt
        row=dict(query_id=q,scenario=r["scenario"],session_group=r["session_group"],target_M_sha256=r["target_M_sha256"],
            candidate=c,direct=d,movable=r["movable"],conditional_S_probability=p,count_matched_S_probability=u,
            candidate_score=val(ct),direct_score=val(dt),conditional_expected_score=val(nt),count_matched_expected_score=val(ut),
            matched_gap=val(sub(ct,nt)),count_matched_gap=val(sub(ct,ut)),direct_gap=val(sub(ct,dt)),
            candidate_body=ep[c]["serialized_body_bytes"],direct_body=ep[d]["serialized_body_bytes"],
            candidate_memory=ep[c]["memory_bytes"],direct_memory=ep[d]["memory_bytes"],
            conditional_expected_body=(p*ep["S"]["serialized_body_bytes"]+(1-p)*ep["M"]["serialized_body_bytes"]
                if r["movable"] else ep[c]["serialized_body_bytes"]),
            endpoint_scores={a:val(t(a)) for a in ep},endpoint_status={a:scores[j["group"]]["status"] for a,j in ep.items()})
        if "S" in ep and "M" in ep:
            row.update(S_minus_M=val(t("S")+t("M",-1)),S_minus_candidate=val(t("S")+sub([],ct)),
                       M_minus_candidate=val(t("M")+sub([],ct)),S_body_minus_M=ep["S"]["serialized_body_bytes"]-ep["M"]["serialized_body_bytes"])
        rows.append(row)
    need(seen==set(scores) and len({r["query_id"] for r in rows})==len(rows),"No dropped scores")
    return rows

CONTRASTS=("matched_gap","direct_gap","count_matched_gap","candidate_score","direct_score",
           "conditional_expected_score","count_matched_expected_score")
def group_stats(rows):
    n=len(rows)
    ans=dict(questions=n,scenario_session_groups=len({(r["scenario"],r["session_group"]) for r in rows}),
             distinct_M_groups=len({r["target_M_sha256"] for r in rows}),
             candidate_routes=dict(Counter(r["candidate"] for r in rows)),
             direct_routes=dict(Counter(r["direct"] for r in rows)),
             all_DSM_exact_scores=sum(set(r["endpoint_scores"])==set(ARMS) and
                 all(a==b for a,b in r["endpoint_scores"].values()) for r in rows),
             candidate_body_bytes=sum(r["candidate_body"] for r in rows),direct_body_bytes=sum(r["direct_body"] for r in rows),
             conditional_expected_body_bytes=float(sum(r["conditional_expected_body"] for r in rows)))
    ans.update({k+"_bounds":fpair(pairmean([r[k] for r in rows])) for k in CONTRASTS})
    ans["warm_body_byte_saving_ratio"]=1-ans["candidate_body_bytes"]/ans["direct_body_bytes"]
    ans["arm_score_bounds"]={a:fpair(pairmean([r["endpoint_scores"][a] for r in rows if a in r["endpoint_scores"]]))
                             for a in ARMS if any(a in r["endpoint_scores"] for r in rows)}
    return ans

def equal_group_stats(rows,group):
    groups=defaultdict(list)
    for r in rows:groups[group(r)].append(r)
    out=dict(groups=len(groups),weighting="equal group weight, equal question weight within each group; descriptive")
    for k in CONTRASTS:
        out[k+"_bounds"]=fpair(pairmean([pairmean([r[k] for r in z]) for z in groups.values()]))
    out["arm_score_bounds"]={a:fpair(pairmean([pairmean([r["endpoint_scores"][a] for r in z if a in r["endpoint_scores"]])
                                      for z in groups.values() if any(a in r["endpoint_scores"] for r in z)]))
                            for a in ARMS if any(a in r["endpoint_scores"] for r in rows)}
    return out

def outcome_table(rows,a,b):
    c=Counter()
    for r in rows:
        if a not in r["endpoint_scores"] or b not in r["endpoint_scores"]:continue
        u,v=r["endpoint_scores"][a],r["endpoint_scores"][b]
        if u[0]!=u[1] or v[0]!=v[1]:c["unknown"]+=1
        elif u[0]==v[0]==1:c["both_correct"]+=1
        elif u[0]==v[0]==0:c["both_incorrect"]+=1
        elif u[0]==1:c[a+"_only_correct"]+=1
        else:c[b+"_only_correct"]+=1
    return dict(c)

def null_ranks(rows,null):
    # Recreate accepted sample stream from precisely the frozen Step47F
    # sorted query/scenario pools. No seed, cutoff, strata or counts changed.
    lookup={r["query_id"]:i for i,r in enumerate(rows)}
    pools=defaultdict(list)
    for i,r in enumerate(rows):
        if r["movable"]:pools[r["scenario"]].append(i)
    groups=[(sc,tuple(p),sum(rows[i]["candidate"]=="S" for i in p)) for sc,p in sorted(pools.items())]
    need(len(groups)==len(null["stratum_rows"]),"Scenario pool count")
    for (sc,p,k),a in zip(groups,null["stratum_rows"]):
        need(a["scenario"]==sc and a["movable_count"]==len(p) and a["candidate_voluntary_S"]==k and
            a["query_ids"]==[rows[i]["query_id"] for i in p] and a["subset_count"]==str(math.comb(len(p),k)),
            "Exact frozen stratum")
    ids={i for _,p,_ in groups for i in p}
    direct=sum(r["direct_body"] for r in rows);ceil=sum(r["candidate_body"] for r in rows)
    need(direct==null["direct_query_body_bytes"] and ceil==null["candidate_query_body_bytes"],"Exact cost ceiling")
    # Fixed queries contribute zero paired difference. Movable rows store
    # random-M/candidate and random-S/candidate bounds, with shared cancellation.
    base=[sum(int(rows[i]["M_minus_candidate"][j]) for i in ids) for j in (0,1)]
    delta={i:[int(rows[i]["S_minus_candidate"][j]-rows[i]["M_minus_candidate"][j]) for j in (0,1)] for i in ids}
    cost={i:rows[i]["S_body_minus_M"] for i in ids}
    rng=random.Random(null["seed"]);h=hashlib.sha256();counts=Counter();accepted=total_cost=0
    mean_lo=mean_hi=0;ge_l=ge_u=gt_l=gt_u=0;lo_cost=hi_cost=None;hist=Counter()
    for _ in range(null["draws"]):
        selected=[i for _,pool,k in groups for i in rng.sample(pool,k)]
        cb=direct+sum(cost[i] for i in selected)
        if cb>ceil:continue
        accepted+=1;counts.update(selected);h.update(enc(selected)+b"\n");total_cost+=cb
        lo_cost=cb if lo_cost is None else min(lo_cost,cb);hi_cost=cb if hi_cost is None else max(hi_cost,cb)
        lo=base[0]+sum(delta[i][0] for i in selected);hi=base[1]+sum(delta[i][1] for i in selected)
        need(lo<=hi,"Rank interval")
        mean_lo+=lo;mean_hi+=hi
        ge_l+=lo>=0;ge_u+=hi>=0;gt_l+=lo>0;gt_u+=hi>0
        hist[str(lo)+","+str(hi)]+=1
    need(accepted==null["accepted_draws"] and h.hexdigest()==null["accepted_draw_order_sha256"] and
         {rows[i]["query_id"]:counts[i] for i in ids}==null["accepted_S_selection_counts"] and
         lo_cost==null["accepted_min_bytes"] and hi_cost==null["accepted_max_bytes"] and
         total_cost/accepted==null["accepted_mean_bytes"],"Replayed accepted stream, counts, byte moments and digest")
    expect=pairmean([r["matched_gap"] for r in rows])
    need(expect==(Fraction(-mean_hi,accepted*len(rows)),Fraction(-mean_lo,accepted*len(rows))),
         "Independent expected-gap vs accepted-draw replay")
    return dict(draws=null["draws"],seed=null["seed"],accepted_draws=accepted,
        accepted_draw_order_sha256=h.hexdigest(),accepted_cost_bytes_mean=total_cost/accepted,
        random_at_least_candidate_fraction_bounds=[ge_l/accepted,ge_u/accepted],
        random_strictly_better_fraction_bounds=[gt_l/accepted,gt_u/accepted],
        candidate_minus_random_mean_gap_bounds=fpair(expect),
        random_minus_candidate_net_correct_interval_histogram=dict(hist),
        scope="Ranks on fixed outcomes under the frozen conditional assignment distribution. Ties included in at-least; not a population p-value.")

def missing_sensitivity(rows,locked):
    n=len(rows);miss=locked-n;need(miss>=0,"Locked denominator")
    out=dict(locked_questions=locked,eligible_questions=n,excluded_questions=miss)
    for k in ("matched_gap","direct_gap","count_matched_gap"):
        l,u=sum_pair([r[k] for r in rows]);out[k+"_bounds_all_locked"]=fpair(((l-miss)/locked,(u+miss)/locked))
    out["scope"]="Unbound/excluded query contrast may range [-1,1]; scored unknowns retain their own paired intervals. No missing costs imputed."
    return out

def compare(c,d,wc,wd,k):
    qa,qb,wa,wb=[z[k]["complete_total"] for z in (c,d,wc,wd)]
    if any(z is None for z in (qa,qb,wa,wb)):return dict(complete=False)
    per=qb-qa;extra=wa-wb
    if per>0:
        threshold=max(1,math.floor(Fraction(extra)/Fraction(per))+1);status="eventual_strict_saving"
    elif per==0 and extra<0:threshold=1;status="constant_strict_saving"
    else:threshold=None;status="no_sustained_strict_saving"
    hor={}
    for h in HORIZONS:
        ca=wa+h*qa;db=wb+h*qb
        hor[str(h)]=dict(candidate=ca,direct=db,saving_ratio=1-ca/db if db else None)
    return dict(complete=True,candidate_query_per_pass=qa,direct_query_per_pass=qb,
        candidate_writer_once=wa,direct_writer_once=wb,extra_candidate_writer_cost=extra,
        direct_minus_candidate_query_per_pass=per,warm_saving_ratio=1-qa/qb if qb else None,
        sustained_strict_saving_min_integer_passes=threshold,status=status,horizons=hor)

def costs(x,scores,rs,writers):
    byarm={a:[] for a in ARMS};q={"candidate":[],"direct":[]};mem={a:0 for a in q};note={a:set() for a in q}
    for r in x.routes:
        for a,j in r["endpoints"].items():
            m=metric(rs[j["group"]],j["serialized_body_bytes"],j["image_bytes"])
            byarm[a].append(m)
        for pname in q:
            a=r[pname];j=r["endpoints"][a]
            q[pname].append(metric(rs[j["group"]],j["serialized_body_bytes"],j["image_bytes"]))
            mem[pname]+=j["memory_bytes"]
            if a=="S":note[pname].add(r["target_M_sha256"])
    led={a["M_sha256"]:a for a in writers}
    need(len(led)==len(writers) and (note["candidate"]|note["direct"])<=set(led),"Writer cost coverage")
    # Charge the actual full query-blind writer pass to candidate and charge
    # direct only required BASE writer notes, once per distinct M hash.
    wc=totals([v["metrics"] for v in writers]);wd=totals([led[h]["metrics"] for h in sorted(note["direct"])])
    c=totals(q["candidate"]);d=totals(q["direct"])
    need(c["serialized_body_bytes"]["complete_total"]==x.null["candidate_query_body_bytes"] and
         d["serialized_body_bytes"]["complete_total"]==x.null["direct_query_body_bytes"],"Frozen logical bytes")
    return dict(candidate_unique_notes_used=len(note["candidate"]),direct_unique_notes_required=len(note["direct"]),
        candidate_writer_attempts_charged=len(writers),direct_writer_attempts_charged=len(note["direct"]),
        per_arm_query_totals={a:totals(z) for a,z in byarm.items()},query_totals={"candidate":c,"direct":d},
        query_logical_memory_bytes=mem,writer_totals={"candidate":wc,"direct":wd},
        amortized={k:compare(c,d,wc,wd,k) for k in METRICS},
        scope="Logical replay of one query pass over the 98 eligible native items. All actual 81 writer attempts charged once to candidate, including excluded/unused targets. Integer passes repeat the identical query mix only; not measured future demand, live latency, RAM, or all-cost dominance. Receipt timing is a descriptive sum, not system runtime. Missing telemetry remains missing.")

def analyze(x,scores,rs,writers,disp,locked):
    rows=paired_rows(x.routes,scores,x.null)
    micro=group_stats(rows);rank=null_ranks(rows,x.null);miss=missing_sensitivity(rows,locked)
    scs=sorted({r["scenario"] for r in rows})
    groups=dict(question_micro=micro,
        by_scenario={s:group_stats([r for r in rows if r["scenario"]==s]) for s in scs},
        equal_target_M_group=equal_group_stats(rows,lambda r:r["target_M_sha256"]),
        equal_scenario=equal_group_stats(rows,lambda r:r["scenario"]),
        equal_scenario_session_group=equal_group_stats(rows,lambda r:(r["scenario"],r["session_group"])),
        S_vs_M_crosstab=outcome_table(rows,"S","M"),
        S_vs_M_on_candidate_S=outcome_table([r for r in rows if r["candidate"]=="S"],"S","M"),
        S_vs_M_on_candidate_M=outcome_table([r for r in rows if r["candidate"]=="M"],"S","M"),
        S_vs_D_crosstab=outcome_table(rows,"S","D"),M_vs_D_crosstab=outcome_table(rows,"M","D"),
        by_candidate_route={a:group_stats([r for r in rows if r["candidate"]==a]) for a in sorted({r["candidate"] for r in rows})})
    cost=costs(x,scores,rs,writers)
    mc=x.null["mc_allowance"];need(mc is not None and abs(mc-math.sqrt(math.log(400)/(2*x.null["accepted_draws"])))<1e-15,
        "Frozen MC allowance")
    lower=micro["matched_gap_bounds"][0]-mc
    n=micro["all_DSM_exact_scores"];qualified=n>=MIN_Q and x.null["accepted_draws"]>=MIN_ACCEPTED
    saving=micro["warm_body_byte_saving_ratio"]
    criterion=dict(evaluable_questions=n,minimum_evaluable_questions=MIN_Q,
        accepted_draws=x.null["accepted_draws"],minimum_accepted_draws=MIN_ACCEPTED,
        sample_and_draw_gates_met=qualified,matched_gap_identification_bounds=micro["matched_gap_bounds"],
        frozen_MC_allowance=mc,lower_matched_gap_minus_MC_allowance=lower,
        warm_query_body_byte_saving_ratio=saving,
        positive_descriptive_joint_criterion=bool(qualified and lower>0 and saving>0),
        all_locked_sensitivity_lower_minus_mc=miss["matched_gap_bounds_all_locked"][0]-mc,
        scope="Predeclared descriptive criterion on eligible native queries, not a confirmatory hypothesis test. Separately report all-99 missing sensitivity; not a population CI, risk/noninferiority guarantee or independent replication.")
    attr={}
    for r in disp.values():attr.setdefault(r["scenario"],Counter())[r["status"]]+=1
    need(sum(sum(z.values()) for z in attr.values())==locked,"Attrition")
    return groups,rank,miss,cost,criterion,{k:dict(v) for k,v in sorted(attr.items())}

def report(s,x,scores,rs,writers,disp):
    groups,rank,miss,cost,criterion,attr=analyze(x,scores,rs,writers,disp,LOCKED)
    micro=groups["question_micro"]
    need(micro["questions"]==N and micro["all_DSM_exact_scores"]==N and
         micro["candidate_routes"]=={"M":88,"S":10} and micro["direct_routes"]=={"M":98} and
         micro["arm_score_bounds"]=={"D":[0.,0.],"S":[41/98,41/98],"M":[92/98,92/98]} and
         micro["candidate_body_bytes"]==6435434 and micro["direct_body_bytes"]==7045970 and
         cost["candidate_writer_attempts_charged"]==81 and cost["direct_writer_attempts_charged"]==0,
         "Actual reconciled result")
    body=cost["amortized"]["serialized_body_bytes"]
    need(body["candidate_writer_once"]==5514081 and body["complete"] is True and
         body["sustained_strict_saving_min_integer_passes"]==10,"Exact cold/warm body break-even")
    out=dict(status="step47h_memeye_transfer_analysis_complete",
        script_sha256=own(),endpoint_script_sha256=PARENT_SHA,design_manifest_sha256=DP,media_manifest_sha256=MP,
        write_lock_manifest_sha256=LP,write_run_manifest_sha256=RP,endpoint_lock_manifest_sha256=EP,endpoint_run_manifest_sha256=GP,
        locked_questions=LOCKED,eligible_questions=N,excluded_questions=1,by_scenario_attrition=attr,
        eligible_target_M_groups=80,eligible_scenario_session_groups=49,endpoint_attempts_replayed=CALLS,writer_attempts_replayed=81,
        exact_endpoint_scores=s["interval_counts"],arm_correct={a:s["endpoints"][a]["correct_bounds"] for a in ARMS},
        per_arm_exact_UNKNOWN={a:s["endpoints"][a]["exact_UNKNOWN"] for a in ARMS},
        candidate_routes=micro["candidate_routes"],direct_routes=micro["direct_routes"],
        candidate_correct_bounds=fpair(sum_pair([r["candidate_score"] for r in paired_rows(x.routes,scores,x.null)])),
        direct_correct_bounds=[92,92],
        candidate_accuracy_bounds=micro["candidate_score_bounds"],direct_accuracy_bounds=micro["direct_score_bounds"],
        conditional_random_expected_accuracy_bounds=micro["conditional_expected_score_bounds"],
        count_only_random_expected_accuracy_bounds=micro["count_matched_expected_score_bounds"],
        candidate_minus_conditional_random_gap_bounds=micro["matched_gap_bounds"],candidate_minus_direct_gap_bounds=micro["direct_gap_bounds"],
        random_at_least_candidate_fraction_bounds=rank["random_at_least_candidate_fraction_bounds"],
        random_strictly_better_fraction_bounds=rank["random_strictly_better_fraction_bounds"],
        S_vs_M_crosstab=groups["S_vs_M_crosstab"],S_vs_M_on_candidate_S=groups["S_vs_M_on_candidate_S"],
        all_locked_sensitivity=miss,criterion=criterion,
        equal_target_M_group=groups["equal_target_M_group"],equal_scenario=groups["equal_scenario"],
        query_body_bytes_candidate=micro["candidate_body_bytes"],query_body_bytes_direct=micro["direct_body_bytes"],
        candidate_writer_body_bytes=body["candidate_writer_once"],direct_writer_body_bytes=body["direct_writer_once"],
        warm_query_body_byte_saving_ratio=body["warm_saving_ratio"],
        cold_one_pass_body_bytes=body["horizons"]["1"],
        sustained_strict_body_byte_saving_min_integer_passes=body["sustained_strict_saving_min_integer_passes"],
        original_endpoint_summary_replayed=True,accepted_null_stream_exact_replayed=True,
        all_81_writer_attempts_accounted=True,raw_prompts_or_answer_keys_exported=0,
        selective_native_lock_replay=True,question_text_values_redecoded=99,option_text_values_redecoded=396,
        nested_answer_values_redecoded=99,top_level_answer_values_redecoded=99,unique_clue_round_text_values_redecoded=162,
        unselected_qa_semantic_values_decoded=0,unselected_option_object_values_decoded=0,
        top_level_exact_text_agreements=0,top_level_no_exact_option_text_match=98,
        primary_descriptive_evaluated=True,primary_evaluated=True,
        primary_positive_evidence=False,
        positive_descriptive_joint_criterion=criterion["positive_descriptive_joint_criterion"],
        scope="Known-target native first-option-object four-choice diagnostic. Context is clue-round text only, not full MemEye or retrieval. Source keys not independently adjudicated. Five dependent scenarios; no independent-question CI or significance claim. Candidate-vs-matched-random and vs-direct contrasts separate.",
        **FLAGS)
    protocol=dict(source="Pinned Step47D/E/F/G, exact replay before analysis",analysis_script_sha256=own(),
        frozen_comparison=json.loads(x.files["protocol.json"])["frozen_design"]["comparison"],
        no_outcome_based_changes=True,outputs="Aggregate summary, grouped diagnostic statistics, conditional ranks, cost ledger totals, frozen criterion. No per-query text, keys, answers or image payloads.")
    return out,{"summary.json":enc(out),"grouped_statistics.json":enc(groups),"conditional_null_ranks.json":enc(rank),
        "missing_sensitivity.json":enc(miss),"cost_accounting.json":enc(cost),"criterion.json":enc(criterion),"analysis_protocol.json":enc(protocol)}

def run(root,g,f,m):
    guard(root)
    s,sc,x,rs,w,disp=load(root,g,f,m)
    out,files=report(s,x,sc,rs,w,disp)
    pin=m.b.publish(root/OUT,files)
    return dict(out,analysis_manifest_sha256=pin)

def selftest(g,f,m):
    # Small known complete panel with exact equal costs and one missing key.
    # Candidate selects q0 S (correct), q1 M (correct), direct M loses q0.
    # Matched random chooses exactly one of q0/q1, each of equal cost.
    def ep(q,a,c):
        return dict(group=q+a,request_sha256=sha(enc([q,a])),memory_bytes=c,serialized_body_bytes=c,
                    prompt_bytes=1,history_bytes=1,note_block_bytes=1 if a=="S" else 0,image_bytes=90 if a=="M" else 0,
                    question_sha256=sha(q.encode()))
    routes=[];scores={};rs={};disp={};writers=[]
    for i in range(2):
        q=str(i);h=sha(q.encode());eps={a:ep(q,a,c) for a,c in zip(ARMS,(10,20,100))}
        r=dict(query_id=q,scenario="one",session_group=q,target_M_sha256=h,S_feasible=True,M_feasible=True,movable=True,
               base="S",direct="M",candidate="S" if i==0 else "M",endpoints=eps)
        routes.append(r);disp[q]=dict(scenario="one",status="eligible")
        for a,j in eps.items():
            correct=int((a=="S" and i==0) or (a=="M" and i==1))
            scores[j["group"]]=dict(j,query_id=q,arm=a,scenario="one",target_M_sha256=h,interval=[correct,correct],status="correct" if correct else "wrong")
            rs[j["group"]]=dict(scoreable=True,telemetry=dict(prompt_eval_count=2,eval_count=1),wall_seconds=1.0)
        writers.append(dict(M_sha256=h,metrics=metric(rs[q+"S"],120,90)))
    disp["excluded"]=dict(scenario="one",status="unresolved_or_ambiguous_nested_key")
    null=f.conditional_null(routes,2000,SEED)
    x=SimpleNamespace(routes=routes,null=null)
    groups,rank,miss,cost,criterion,attr=analyze(x,scores,rs,writers,disp,3)
    v=groups["question_micro"];p=Fraction(null["accepted_S_selection_counts"]["0"],null["accepted_draws"])
    need(v["candidate_score_bounds"]==[1,1] and v["direct_score_bounds"]==[.5,.5] and
         v["matched_gap_bounds"]==fpair((1-p,1-p)) and rank["random_at_least_candidate_fraction_bounds"]==[float(p)]*2,
         "Known exact conditional gap and rank")
    need(miss["direct_gap_bounds_all_locked"]==[0.,2/3] and
         cost["amortized"]["serialized_body_bytes"]["sustained_strict_saving_min_integer_passes"]==4 and
         cost["candidate_writer_attempts_charged"]==2 and cost["direct_writer_attempts_charged"]==0 and
         not criterion["positive_descriptive_joint_criterion"],"Missing sensitivity, all-writer cost, draw gate")
    # On an unknown endpoint the identical physical score cancels exactly.
    need(interval([("g",1),("g",-1)],{"g":(0,1)})==(0,0),"Shared unknown cancels")
    unknown={k:dict(v) for k,v in scores.items()};unknown["0S"]=dict(unknown["0S"],interval=[0,1],status="malformed")
    rr=paired_rows(routes,unknown,null);r=null_ranks(rr,null)
    need(rr[0]["direct_gap"]==(0,1) and rr[0]["S_minus_candidate"]==(0,0) and
         r["candidate_minus_random_mean_gap_bounds"][0]<=r["candidate_minus_random_mean_gap_bounds"][1],
         "Paired identification bounds and exact null replay")
    # Missing telemetry does not become zero; strict break-even at equality + 1.
    a=totals([metric(dict(scoreable=True,telemetry={},wall_seconds=1),10,0)])
    z=totals([]);need(compare(a,a,z,z,"prompt_eval_count")=={"complete":False},"Missing telemetry")
    with TemporaryDirectory() as td:
        path=Path(td)/"sealed";files={"summary.json":enc({"synthetic":True})}
        pin=m.b.publish(path,files);raw,_=m.w.old.tree_reader(path,pin);need(raw==files,"Manifest replay")
        try:m.b.publish(path,files)
        except ValueError:pass
        else:raise AssertionError("Overwrite guard")
    return dict(status="step47h_memeye_transfer_self_test_passed",known_conditional_gap=True,exact_rank_replay=True,
        shared_unknown_cancellation=True,all_locked_missing_sensitivity=True,equal_group_weighting=True,
        all_writer_cost_charged=True,strict_amortization_threshold=True,missing_telemetry_preserved=True,
        manifest_replay=True,overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","analyze"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--endpoint-lock-manifest");p.add_argument("--endpoint-run-manifest")
    a=p.parse_args();root=a.root.resolve();g,f,m=deps(root)
    if a.action=="self-test":out=selftest(g,f,m)
    else:
        need(a.endpoint_lock_manifest==EP and a.endpoint_run_manifest==GP,"Use exact Step47F/G manifests")
        out=run(root,g,f,m)
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
