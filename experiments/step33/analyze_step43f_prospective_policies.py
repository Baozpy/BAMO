#!/usr/bin/env python3
"""BAMO Step43F: exact sealed endpoint replay and frozen prospective policy analysis.
No inference, no new questions, no threshold fitting. Step43A owns the protocol.
"""
import argparse
import copy
import hashlib
import itertools
import json
import os
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

BASE = Path("results/step33")
OUT = BASE / "yanami_step43f_prospective_policy_analysis_v1"
PARENT = "40fbbcd95aed729afc887234bbffb8c69851d7f9462c54f06eb8e463d05250d3"
DECISION_PIN = "b96c3639a26c32a5f4af5ba706de94611ea84827cb8914190616bc34dc215225"
LOCK_PIN = "6a60472d8bf30cf19fc0e688eda0d6686248e1dfe753f6691ad9c0635a52e603"
RUN_PIN = "d708ba3bb098fefc9e4cc9d49c7b875160d6b2c19304239128d46199fa736886"
DESIGN_PIN = "c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef"
ARMS = ("D","S","L","M")
NAMES = ("D_only","BASE_only","direct_L_else_BASE","direct_M_else_BASE",
         "BASE_then_L","BASE_then_M")
INTERVALS = {"correct":[1,1],"wrong":[0,0],"abstain":[0,0],
             "malformed":[0,1],"failed":[0,1],"interrupted":[0,1],"context_flagged":[0,1]}
SEED = 20261216
DRAWS = 20000
LOCKED_N = 100
SCENARIOS = {"World Modeling":28,"Image Editing":24,"Visual Reasoning":22,"Multi-Image Fusion":26}
FLAGS = dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
             source_qa_values_read=0,test_qa_read=0,original_results_changed=False,
             inference_authorized=False,method_frozen_for_new_test=True,
             calibration_authorized=False,independent_human_gold=False,
             risk_guarantee_claimed=False,context_truncation_certified=False,
             runtime_fit_verified=False,complete_prior_exposure_certified=False)
SCOPE = ("Prospective fixed-panel endpoint replay on model-assisted authored and verified "
         "visual questions. A target alias is supplied by construction. Policies are "
         "replayed, not live sequential runs. Caps constrain each individual request, "
         "not cumulative bytes. Byte sums charge every reached request, including "
         "repeated history. Costs exclude write-time acquisition and do not establish "
         "persistent storage, token fit, latency, GPU/energy use or official benchmark "
         "accuracy. Bootstrap is approximate component resampling, not a risk guarantee.")

def need(c,msg):
    if not c:
        raise ValueError(msg)
def enc(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def own():
    return sha(Path(__file__).read_bytes())
def number(x):
    return int(x) if x == int(x) else float(x)
def nums(x):
    return [number(t) for t in x]
def ratios(x):
    return [str(Fraction(t)) for t in x]

def parent(root):
    p=root/"experiments/step33/run_step43e_prospective_endpoints.py"
    need(p.is_file() and not p.is_symlink(),"Missing Step43E script")
    b=p.read_bytes()
    need(sha(b)==PARENT,"Step43E script SHA mismatch")
    ns={"__name__":"pinned43e","__file__":str(p)}
    exec(compile(b,str(p),"exec"),ns)
    out=SimpleNamespace(**ns)
    need(out.DECISION_PIN==DECISION_PIN and out.DESIGN_PIN==DESIGN_PIN and
         out.ARMS==ARMS and out.CAP==799,"Pinned Step43E interface")
    return out

def panel(scores):
    """Group verified question/arm records. Bind repeated physical variables."""
    groups=defaultdict(dict);ids={}
    for k,j in scores.items():
        need(k==j["logical_id"] and j["arm"] in ARMS and j["question_role"] in ("A","B"),
             "Logical identity")
        q=(j["component_id"],j["question_role"])
        need(j["arm"] not in groups[q],"Duplicate arm")
        need(j["status"] in INTERVALS and j["interval"]==INTERVALS[j["status"]] and
             j["explicit_unknown"]==(j["status"]=="abstain") and j["expected"] in ("A","B"),
             "Score parser replay")
        expected_answer = ("UNKNOWN" if j["status"]=="abstain" else
                           j["expected"] if j["status"]=="correct" else
                           ("A" if j["expected"]=="B" else "B") if j["status"]=="wrong" else None)
        need(j["answer"]==expected_answer,"Exact answer replay")
        h=j["request_sha256"]
        z=(q,j["interval"],j["status"],j["answer"],j["expected"])
        need(h not in ids or ids[h]==z,"Cross-question or inconsistent physical alias")
        ids[h]=z
        caps=j["budget_caps"]
        need(len(caps)==3 and 0<caps[0]<caps[1]<caps[2] and
             all(type(j[f]) is int and j[f]>=0 for f in
                 ("memory_bytes","history_bytes","image_bytes","note_block_bytes",
                  "serialized_body_bytes","prompt_bytes")) and
             j["memory_bytes"]==j["history_bytes"]+j["note_block_bytes"]+j["image_bytes"] and
             j["budget_fits_zero_based_indices"]==[i for i,c in enumerate(caps) if j["memory_bytes"]<=c],
             "Cost/cap replay")
        groups[q][j["arm"]]=j
    rows=[];components=defaultdict(list)
    for (cid,role),g in sorted(groups.items()):
        need(set(g)==set(ARMS),"Missing endpoint arm")
        d,s,l,m=(g[a] for a in ARMS)
        shared=("episode","component_id","question_role","scenario","historical_image_count",
                "alias","author_id","expected","budget_caps","history_bytes","note_status",
                "question_sha256","target_L_sha256","target_M_sha256")
        need(all(all(j[f]==d[f] for f in shared) for j in g.values()),"Question binding")
        miss=s["effective_arm"]=="D"
        need(d["effective_arm"]=="D" and l["effective_arm"]=="L" and m["effective_arm"]=="M" and
             (s["note_status"]!="stored")==miss and
             (s["request_sha256"]==d["request_sha256"])==miss and
             len({j["request_sha256"] for j in g.values()})==4-int(miss) and
             s["effective_arm"] in ("S","D"),"Exact alias/note availability")
        need(d["image_bytes"]==d["note_block_bytes"]==s["image_bytes"]==l["note_block_bytes"]==
             m["note_block_bytes"]==0 and
             (s["note_block_bytes"]==0)==miss and 0<l["image_bytes"]<m["image_bytes"] and
             (not miss or all(s[f]==d[f] for f in ("memory_bytes","prompt_bytes","serialized_body_bytes"))) and
             d["memory_bytes"]<=d["budget_caps"][0],"Frozen representation cost")
        row=dict(component_id=cid,role=role,episode=d["episode"],scenario=d["scenario"],
                 historical_image_count=d["historical_image_count"],budget_caps=d["budget_caps"],
                 arms=g)
        rows.append(row);components[cid].append(row)
    need(rows and all(len(rs)==2 and {r["role"] for r in rs}=={"A","B"} and
                      len({(r["episode"],r["scenario"],r["historical_image_count"],tuple(r["budget_caps"]))
                           for r in rs})==1 for rs in components.values()) and
         len({r["episode"] for r in rows})==len(components),"Complete paired components")
    intervals={h:tuple(z[1]) for h,z in ids.items()}
    return rows,intervals

def fit(r,a,b):
    return r["arms"][a]["memory_bytes"]<=r["budget_caps"][b]
def initial(r,b):
    s=r["arms"]["S"]
    return "S" if s["effective_arm"]=="S" and fit(r,"S",b) else "D"
def route(r,b,name):
    need(b in (0,1,2) and name in NAMES,"Frozen policy menu")
    a=initial(r,b)
    if name=="D_only":
        p=("D",)
    elif name=="BASE_only":
        p=(a,)
    else:
        pixel="L" if "_L" in name else "M"
        if name.startswith("direct_"):
            p=(pixel,) if fit(r,pixel,b) else (a,)
        else:
            p=(a,pixel) if fit(r,pixel,b) and r["arms"][a]["explicit_unknown"] else (a,)
    need(all(fit(r,z,b) for z in p) and len(set(p))==len(p),"Infeasible or repeated request")
    return p

def final_id(r,p):
    return r["arms"][p[-1]]["request_sha256"]
def request_cost(r,p,f):
    return sum(r["arms"][a][f] for a in p)
def expr(r,pa,pb):
    c=Counter({final_id(r,pa):1})
    c[final_id(r,pb)]-=1
    return c
def combine(dest,src,weight=1):
    for k,v in src.items():
        dest[k]+=weight*v
def bounds(c,intervals):
    # Shared physical unknown scores are one binary variable, not independent
    # interval copies. Linear extrema are attained by sign of the net coefficient.
    low=high=0
    for k,v in c.items():
        lo,hi=intervals[k]
        low+=v*(lo if v>=0 else hi)
        high+=v*(hi if v>=0 else lo)
    return low,high
def linear(rows,paths):
    return Counter(final_id(r,p) for r,p in zip(rows,paths))
def difference(rows,a,b):
    c=linear(rows,a);c.subtract(linear(rows,b));return c
def compare(rows,pa,pb,intervals):
    delta=bounds(difference(rows,pa,pb),intervals)
    wins=Counter()
    for r,a,b in zip(rows,pa,pb):
        lo,hi=bounds(expr(r,a,b),intervals)
        wins["win" if lo>0 else "loss" if hi<0 else "tie" if lo==hi==0 else "unresolved"]+=1
    ba=sum(request_cost(r,p,"memory_bytes") for r,p in zip(rows,pa))
    bb=sum(request_cost(r,p,"memory_bytes") for r,p in zip(rows,pb))
    sa=sum(request_cost(r,p,"serialized_body_bytes") for r,p in zip(rows,pa))
    sb=sum(request_cost(r,p,"serialized_body_bytes") for r,p in zip(rows,pb))
    return dict(net_correct=nums(delta),accuracy_gap=nums([Fraction(x,len(rows)) for x in delta]),
                paired_question_counts={k:wins[k] for k in ("win","loss","tie","unresolved")},
                cumulative_logical_bytes_candidate=ba,cumulative_logical_bytes_control=bb,
                logical_byte_saving_ratio=1-ba/bb,
                cumulative_serialized_body_bytes_candidate=sa,cumulative_serialized_body_bytes_control=sb,
                serialized_body_byte_saving_ratio=1-sa/sb,
                requests_candidate=sum(map(len,pa)),requests_control=sum(map(len,pb)))

def metrics(rows,paths,intervals):
    lo,hi=bounds(linear(rows,paths),intervals)
    counts=Counter(a for p in paths for a in p)
    endings=Counter(p[-1] for p in paths)
    status=Counter(r["arms"][p[-1]]["status"] for r,p in zip(rows,paths))
    return dict(correct_bounds=nums((lo,hi)),accuracy_bounds=[lo/len(rows),hi/len(rows)],
                final_status_counts=dict(status),
                cumulative_logical_request_bytes=sum(request_cost(r,p,"memory_bytes") for r,p in zip(rows,paths)),
                cumulative_serialized_body_bytes=sum(request_cost(r,p,"serialized_body_bytes") for r,p in zip(rows,paths)),
                request_count=sum(map(len,paths)),fallback_count=sum(len(p)-1 for p in paths),
                requests_by_representation={a:counts[a] for a in ARMS},
                final_representation_counts={a:endings[a] for a in ARMS},
                max_single_request_logical_bytes=max(r["arms"][a]["memory_bytes"] for r,p in zip(rows,paths) for a in p),
                max_cumulative_logical_bytes_per_question=max(request_cost(r,p,"memory_bytes") for r,p in zip(rows,paths)))

def percentile_sorted(vals,p):
    pos=Fraction(len(vals)-1)*p
    i=pos.numerator//pos.denominator
    t=float(pos-i)
    return vals[i]+(vals[min(i+1,len(vals)-1)]-vals[i])*t

def bootstrap(rows,pa,pb,intervals,draws=DRAWS,seed=SEED):
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r["component_id"]].append(i)
    units=[]
    for cid in sorted(by):
        ix=by[cid];need(len(ix)==2,"Bootstrap complete pair")
        cc=Counter()
        for i in ix:combine(cc,expr(rows[i],pa[i],pb[i]))
        lo,hi=bounds(cc,intervals)
        ba=sum(request_cost(rows[i],pa[i],"memory_bytes") for i in ix)
        bb=sum(request_cost(rows[i],pb[i],"memory_bytes") for i in ix)
        units.append((int(lo),int(hi),ba,bb))
    n=len(units);rand=random.Random(seed);ls,us,bs=[],[],[]
    # One paired resample of n complete components per draw; both questions,
    # policies and costs stay together. Physical hashes do not cross components.
    for _ in range(draws):
        lo=hi=ba=bb=0
        for _ in range(n):
            a,b,c,d=units[rand.randrange(n)]
            lo+=a;hi+=b;ba+=c;bb+=d
        ls.append(lo/(2*n));us.append(hi/(2*n));bs.append(1-ba/bb)
    ls.sort();us.sort();bs.sort()
    qlo,qhi=Fraction(1,40),Fraction(39,40)
    return dict(draws=draws,seed=seed,complete_components=n,
                accuracy_gap_outer_percentile_95=[percentile_sorted(ls,qlo),percentile_sorted(us,qhi)],
                logical_byte_saving_percentile_95=[percentile_sorted(bs,qlo),percentile_sorted(bs,qhi)],
                method="Python random.Random(seed).randrange(n), sorted component IDs; "
                       "paired component bootstrap, linear percentile interpolation. "
                       "Shared physical-score coefficient cancellation before resampling.")

def sensitivity(net,n,locked):
    need(0<n<=locked,"Locked sample size")
    missing=2*(locked-n)
    return dict(locked_components=locked,complete_verified_components=n,excluded_components=locked-n,
                worst_best_net_correct_over_all_locked=[net[0]-missing,net[1]+missing],
                worst_best_accuracy_gap_over_all_locked=[(net[0]-missing)/(2*locked),(net[1]+missing)/(2*locked)],
                no_cost_imputation=True)

def trigger_control(rows,b,pixel,paths,intervals):
    """Exact conditional uniform subset expectation; no simulation or fitting."""
    strata=defaultdict(list)
    actual=Counter();random_score=defaultdict(Fraction)
    random_bytes=Fraction();random_serialized=Fraction();reports=[]
    actual_bytes=0;actual_serialized=0;actual_k=0
    for i,r in enumerate(rows):
        base=initial(r,b);p=paths[i]
        need(p==(base,) or p==(base,pixel),"Trigger path")
        actual[final_id(r,p)]+=1
        random_score[final_id(r,(base,))]+=1
        random_bytes+=r["arms"][base]["memory_bytes"]
        random_serialized+=r["arms"][base]["serialized_body_bytes"]
        actual_bytes+=request_cost(r,p,"memory_bytes")
        actual_serialized+=request_cost(r,p,"serialized_body_bytes")
        actual_k+=int(len(p)==2)
        if fit(r,pixel,b):
            strata[(r["scenario"],r["historical_image_count"],base)].append(i)
        else:
            need(len(p)==1,"Infeasible fallback")
    # The reference selects uniformly from ALL feasible questions, including
    # correct, wrong, abstained and operationally unknown initial responses.
    # Within each stratum inclusion probability is exactly k/n.
    for (scenario,count,base),ix in sorted(strata.items()):
        n=len(ix);k=sum(len(paths[i])==2 for i in ix);prob=Fraction(k,n)
        for i in ix:
            r=rows[i]
            combine(random_score,expr(r,(pixel,),(base,)),prob)
            random_bytes+=prob*r["arms"][pixel]["memory_bytes"]
            random_serialized+=prob*r["arms"][pixel]["serialized_body_bytes"]
        reports.append(dict(scenario=scenario,historical_image_count=count,
                            initial_BASE=base,feasible=n,actual_fallbacks=k,
                            uniform_inclusion_probability=f"{prob.numerator}/{prob.denominator}"))
    contrast=defaultdict(Fraction,actual)
    combine(contrast,random_score,-1)
    elo,ehi=bounds(random_score,intervals)
    dlo,dhi=bounds(contrast,intervals)
    return dict(pixel=pixel,cap_index=b,feasible_questions=sum(s["feasible"] for s in reports),
                actual_fallback_count=actual_k,uniform_expected_fallback_count=sum(s["actual_fallbacks"] for s in reports),
                actual_correct_bounds=nums(bounds(actual,intervals)),
                uniform_expected_correct_bounds=nums((elo,ehi)),
                actual_minus_uniform_expected_correct_bounds=nums((dlo,dhi)),
                uniform_expected_correct_bounds_exact=ratios((elo,ehi)),
                actual_minus_uniform_expected_correct_bounds_exact=ratios((dlo,dhi)),
                actual_minus_uniform_expected_accuracy_gap=nums((dlo/len(rows),dhi/len(rows))),
                uniform_expected_cumulative_logical_bytes=number(random_bytes),
                uniform_expected_serialized_body_bytes=number(random_serialized),
                uniform_expected_cumulative_logical_bytes_exact=str(random_bytes),
                uniform_expected_serialized_body_bytes_exact=str(random_serialized),
                actual_cumulative_logical_bytes=actual_bytes,
                actual_cumulative_serialized_body_bytes=actual_serialized,
                actual_minus_uniform_expected_logical_bytes=number(actual_bytes-random_bytes),
                actual_minus_uniform_expected_serialized_body_bytes=number(actual_serialized-random_serialized),
                actual_request_count=len(rows)+actual_k,uniform_expected_request_count=len(rows)+actual_k,
                strata=reports,scope="Conditional descriptive count-matched uniform subset expectation, "
                  "not byte matched, not marginal population p-value; all feasible BASE outcomes eligible.")

def dominates(a,b,va,vb):
    return all(x<=y for x,y in zip(a,b)) and va>=vb and (a!=b or va>vb)
def frontier(rows,paths,metrics_by,intervals):
    # On our completed panel there are no unresolved physical responses.
    # Also exact general support for small unknown sets, preserving alias ties.
    used={final_id(r,p) for ps in paths.values() for r,p in zip(rows,ps)}
    unknown=sorted(k for k in used if intervals[k]==(0,1))
    need(len(unknown)<=12,"Exact joint frontier enumeration scope exceeded")
    vals={k:intervals[k][0] for k in used}
    coefficients={n:linear(rows,ps) for n,ps in paths.items()}
    worlds=[]
    for bits in itertools.product((0,1),repeat=len(unknown)):
        v=vals|dict(zip(unknown,bits))
        worlds.append({n:sum(v[k]*c for k,c in cf.items()) for n,cf in coefficients.items()})
    result={}
    for dim in ("bytes_correct","bytes_calls_correct"):
        costs={n:(m["cumulative_logical_request_bytes"],) if dim=="bytes_correct" else
               (m["cumulative_logical_request_bytes"],m["request_count"]) for n,m in metrics_by.items()}
        all_live=set(paths);any_live=set();robust=defaultdict(list)
        for a in paths:
            for b in paths:
                if a!=b and all(dominates(costs[b],costs[a],w[b],w[a]) for w in worlds):
                    robust[a].append(b)
        for w in worlds:
            live={a for a in paths if not any(b!=a and dominates(costs[b],costs[a],w[b],w[a]) for b in paths)}
            all_live&=live;any_live|=live
        result[dim]=dict(robustly_dominated_by=dict(robust),
            on_frontier_every_completion=[n for n in paths if n in all_live],
            on_frontier_any_completion=[n for n in paths if n in any_live])
    result.update(unknown_final_physical_variables=len(unknown),joint_completions=len(worlds))
    return result

def primary_gates(n,acc,byt):
    return dict(minimum_complete_pairs=n>=90,accuracy_gap_lower_strictly_positive=acc[0]>0,
                logical_byte_saving_lower_strictly_positive=byt[0]>0)

def analyze(rows,intervals,locked=LOCKED_N,draws=DRAWS,expected_scenarios=SCENARIOS):
    n=len(rows)//2;ns=len(rows)
    component_scenarios={r["component_id"]:r["scenario"] for r in rows}
    scenarios=Counter(component_scenarios.values())
    need(expected_scenarios is not None and sum(expected_scenarios.values())==locked and
         set(scenarios)<=set(expected_scenarios) and
         all(scenarios[s]<=expected_scenarios[s] for s in scenarios),"Frozen scenario sample")
    attrition={s:dict(locked=k,eligible=scenarios[s],excluded=k-scenarios[s])
               for s,k in expected_scenarios.items()}
    endpoint_paths={a:[(a,)]*ns for a in ARMS}
    ends={a:metrics(rows,ps,intervals) for a,ps in endpoint_paths.items()}
    endpoint_contrasts={a:{b:compare(rows,endpoint_paths[a],endpoint_paths[b],intervals)
                           for b in ARMS if a!=b} for a in ARMS}
    # Report answerability as explicit A/B availability, not correctness.
    s_d=Counter(r["arms"]["D"]["status"]+"/"+r["arms"]["S"]["status"] for r in rows)
    answerability={a:dict(explicit_AB_count=sum(r["arms"][a]["answer"] in ("A","B") for r in rows),
                          abstain_count=ends[a]["final_status_counts"].get("abstain",0),
                          unknown_score_count=sum(r["arms"][a]["interval"]==[0,1] for r in rows))
                   for a in ("D","S")}
    budgets={};private=[];primary=None
    for b in (0,1,2):
        paths={name:[route(r,b,name) for r in rows] for name in NAMES}
        pp={name:metrics(rows,ps,intervals) for name,ps in paths.items()}
        pair={a:{c:compare(rows,paths[a],paths[c],intervals) for c in NAMES if a!=c}
              for a in NAMES}
        classes=defaultdict(list)
        for a,ps in paths.items():classes[tuple(ps)].append(a)
        triggers={pixel:trigger_control(rows,b,pixel,paths["BASE_then_"+pixel],intervals)
                  for pixel in ("L","M")}
        contrasts={}
        for pixel in ("L","M"):
            a="BASE_then_"+pixel;c="direct_"+pixel+"_else_BASE"
            stat=copy.deepcopy(pair[a][c])
            # All secondary policy contrasts are exact paired identification
            # intervals; bootstrap for the predeclared primary and explicit
            # high-cap secondary tradeoff only.
            if (b,pixel) in ((0,"L"),(2,"M")):
                stat["bootstrap"]=bootstrap(rows,paths[a],paths[c],intervals,draws)
            contrasts[pixel]=stat
            if (b,pixel)==(0,"L"):
                primary=dict(cap_index=0,candidate=a,control=c,**stat)
        budgets[str(b)]=dict(feasible_questions={a:sum(fit(r,a,b) for r in rows) for a in ARMS},
              initial_BASE_counts=dict(Counter(initial(r,b) for r in rows)),
              policies=pp,paired_contrasts=pair,
              planned_upgrade_vs_direct=contrasts,trigger_control=triggers,
              frontier=frontier(rows,paths,pp,intervals),
              identical_path_policies=[ns for ns in classes.values() if len(ns)>1])
        for i,r in enumerate(rows):
            private.append(dict(component_id=r["component_id"],episode=r["episode"],question_role=r["role"],
                  cap_index=b,initial_BASE=initial(r,b),budget_cap=r["budget_caps"][b],
                  paths={a:list(ps[i]) for a,ps in paths.items()},
                  final_physical_sha256={a:final_id(r,ps[i]) for a,ps in paths.items()},
                  cumulative_memory_bytes={a:request_cost(r,ps[i],"memory_bytes") for a,ps in paths.items()},
                  cumulative_serialized_body_bytes={a:request_cost(r,ps[i],"serialized_body_bytes") for a,ps in paths.items()},
                  final_score_interval={a:r["arms"][ps[i][-1]]["interval"] for a,ps in paths.items()}))
    need(primary is not None,"Missing primary contrast")
    acc=primary["bootstrap"]["accuracy_gap_outer_percentile_95"]
    byt=primary["bootstrap"]["logical_byte_saving_percentile_95"]
    gates=primary_gates(n,acc,byt)
    primary.update(complete_verified_components=n,criterion_gates=gates,
                   primary_positive_evidence=all(gates.values()),
                   all_locked_component_sensitivity=sensitivity(primary["net_correct"],n,locked),
                   interpretation="Conjunction of both strict positive lower percentile endpoints and >=90 "
                         "complete components. No all-cost dominance or exact confidence guarantee.")
    result=dict(status="step43f_prospective_policy_analysis_complete",components=n,questions=ns,
       attrition_by_scenario=attrition,physical_requests=len(intervals),
       unresolved_physical_requests=sum(v==(0,1) for v in intervals.values()),
       unrestricted_endpoint_metrics=ends,unrestricted_paired_contrasts=endpoint_contrasts,
       S_vs_D_answerability=answerability,S_vs_D_status_cross_table=dict(s_d),
       primary=primary,primary_evaluated=True,primary_positive_evidence=primary["primary_positive_evidence"],
       budgets=budgets,scope=SCOPE,prospective_evidence=True,
       positive_primary_claim_requires_both_gates=True,**FLAGS)
    return result,private

def audit(root,decision_pin,lock_pin,run_pin):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need((decision_pin,lock_pin,run_pin)==(DECISION_PIN,LOCK_PIN,RUN_PIN),"Use exact posted manifests")
    e=parent(root);m=e.dependencies(root)
    proto=m.g.PROTOCOL
    need(proto["primary"]["cap_index"]==0 and proto["primary"]["candidate"]=="BASE_then_L" and
         proto["primary"]["control"]=="direct_L_else_BASE" and
         "20000 draws" in proto["statistics"] and "20261216" in proto["statistics"] and
         "all BASE outcomes eligible" in proto["trigger_control"],"Frozen Step43A protocol")
    source,scores,x=e.replay_run(root,m,decision_pin,lock_pin,run_pin)
    need(source["status"]=="step43e_prospective_endpoints_complete_policy_analysis_pending" and
         source["components"]==100 and source["questions"]==200 and
         source["logical_slots"]==800 and source["physical_requests"]==799 and
         source["physical_generation_status_counts"]=={"generated":799} and
         source["logical_scoring_status_counts"]=={"correct":644,"abstain":140,"wrong":16} and
         source["interrupted_without_receipt"]==0 and source["model_calls"]==799 and
         not source["primary_evaluated"],"Completed endpoint summary identity")
    expected={"D":(101,95,4,649356,[200,200,200]),"S":(150,45,5,738690,[200,200,200]),
              "L":(193,0,7,1593230,[191,200,200]),"M":(200,0,0,8681624,[1,35,197])}
    for a,(correct,abstain,wrong,cost,fits) in expected.items():
        z=source["endpoints"][a];c=source["costs"][a]
        need(z["correct_bounds"]==[correct,correct] and z["exact_UNKNOWN"]==abstain and
             z["status_counts"].get("wrong",0)==wrong and c["memory_bytes_total"]==cost and
             c["budget_fit_counts"]==fits,"Posted endpoint counts/cost mismatch")
    rows,intervals=panel(scores)
    need(len(rows)==200 and len(intervals)==799 and all(v in ((0,0),(1,1)) for v in intervals.values()),
         "Actual complete scoring panel")
    result,private=analyze(rows,intervals)
    for a in ARMS:
        z=result["unrestricted_endpoint_metrics"][a]
        need(z["correct_bounds"]==source["endpoints"][a]["correct_bounds"] and
             z["cumulative_logical_request_bytes"]==source["costs"][a]["memory_bytes_total"],
             "Exact endpoint replay")
    need(len(private)==600 and all(not r["excluded"] for r in result["attrition_by_scenario"].values()),
         "Frozen complete policy panel")
    need(x.info["by_scenario"]=={s:dict(locked=k,eligible=k,excluded=0,item_exclusions={})
                               for s,k in SCENARIOS.items()},"Exact no-attrition gate")
    result["attrition_by_scenario"]=x.info["by_scenario"]
    result["excluded_pairs_by_reason"]={}
    result.update(source_decision_manifest_sha256=decision_pin,
                  source_lock_manifest_sha256=lock_pin,source_run_manifest_sha256=run_pin,
                  source_design_manifest_sha256=DESIGN_PIN,
                  source_endpoint_script_sha256=PARENT,script_sha256=own(),
                  exact_endpoint_lock_and_receipt_replay=True,raw_http_response_replay=False,
                  reconstructed_historical_components=100,prior_generation_attempt_slots=799,
                  prior_sketch_write_attempts=200,policy_simulation_only=True)
    # Seal without altering upstream files. Full paired matrices and strata
    # on disk; compact stdout gives primary and the six policies at each cap.
    pin=m.b.seal_lock(root/OUT,{"summary.json":result,"policy_routes_private.json":private,
                               "frozen_design_protocol.json":proto})
    compact={k:v for k,v in result.items() if k not in ("budgets","unrestricted_paired_contrasts")}
    compact["policy_vector_columns"]=["correct_lower","correct_upper","logical_bytes","serialized_body_bytes",
                                     "requests","fallbacks","max_single_request_bytes"]
    compact["budgets"]={}
    for b,z in result["budgets"].items():
        compact["budgets"][b]=dict(feasible_questions=z["feasible_questions"],
             initial_BASE_counts=z["initial_BASE_counts"],
             policies={a:[*p["correct_bounds"],p["cumulative_logical_request_bytes"],
                         p["cumulative_serialized_body_bytes"],p["request_count"],p["fallback_count"],
                         p["max_single_request_logical_bytes"]] for a,p in z["policies"].items()},
             planned_upgrade_vs_direct=z["planned_upgrade_vs_direct"],
             trigger_control={a:{k:v for k,v in t.items() if k!="strata"} for a,t in z["trigger_control"].items()},
             frontier=z["frontier"])
    return dict(compact,analysis_manifest_sha256=pin,
                next_stage="Audit and report according to frozen primary criterion; do not retune on this panel.")

def selftest():
    # Four question records, two complete components; one shared missing
    # S/D unresolved outcome, one wrong (must never trigger) initial answer,
    # one explicit abstention that triggers only feasible L/M, one correct.
    scores={}
    for i in range(4):
        cid=f"C{i//2}";role="AB"[i%2];missing=i==0
        statuses=[("failed","failed","correct","correct"),
                  ("abstain","wrong","correct","correct"),
                  ("wrong","abstain","correct","correct"),
                  ("abstain","correct","wrong","correct")][i]
        # In component 0 M never fits; in component 1 it fits high only.
        caps=[20,40,50] if i//2==0 else [20,40,100]
        for a,st in zip(ARMS,statuses):
            e="D" if missing and a=="S" else a
            key=sha(enc([i,a]));h=sha(enc([i,e]))
            nb=4 if e=="S" else 0;ib={"L":10,"M":70}.get(e,0);mem=10+nb+ib
            scores[key]=dict(logical_id=key,episode=cid,component_id=cid,question_role=role,
                arm=a,effective_arm=e,scenario="synthetic",historical_image_count=3,
                alias="I"+str(i),author_id=f"Q{i}",expected="A",note_status="over_byte_cap" if missing else "stored",
                question_sha256=sha(enc(["q",i])),target_L_sha256=sha(enc(["l",i])),target_M_sha256=sha(enc(["m",i])),
                budget_caps=caps,history_bytes=10,note_block_bytes=nb,image_bytes=ib,memory_bytes=mem,
                prompt_bytes=mem+5,serialized_body_bytes=mem+20,
                budget_fits_zero_based_indices=[j for j,c in enumerate(caps) if mem<=c],
                request_sha256=h,status=st,interval=INTERVALS[st],
                explicit_unknown=st=="abstain",answer={"correct":"A","wrong":"B","abstain":"UNKNOWN"}.get(st))
    rows,iv=panel(scores)
    need(len(iv)==15 and len(rows)==4,"Synthetic physical dedup")
    need(route(rows[0],0,"BASE_then_L")==("D",) and
         route(rows[1],0,"BASE_then_L")==("S",) and
         route(rows[2],0,"BASE_then_L")==("S","L") and
         route(rows[2],0,"BASE_then_M")==("S",) and
         route(rows[2],2,"BASE_then_M")==("S","M"),"Explicit unknown trigger and feasibility")
    same=compare(rows,[("D",)]*4,[("S",)]*4,iv)
    need(same["net_correct"]==[-1,-1],"Shared unresolved cancellation")
    z,p=analyze(rows,iv,locked=2,draws=50,expected_scenarios={"synthetic":2})
    pri=z["primary"]
    need(pri["net_correct"]==[-1,0] and not pri["primary_positive_evidence"] and len(p)==12,
         "Primary paired interval or sample criterion")
    # Exact brute-force conditional random reference for L at cap 0.
    ps=[route(r,0,"BASE_then_L") for r in rows]
    t=trigger_control(rows,0,"L",ps,iv)
    # D stratum 1 question k=0, S stratum 3 questions k=1. Exhaust all
    # uniform subsets and both shared unknown completions.
    need(t["uniform_expected_fallback_count"]==1 and t["uniform_expected_request_count"]==5,
         "Matched fallback count")
    uncertain=next(k for k,v in iv.items() if v==(0,1))
    diffs=[];expect_bytes=[]
    for bit in (0,1):
        v={k:a[0] for k,a in iv.items()}|{uncertain:bit}
        ag=sum(v[final_id(r,a)] for r,a in zip(rows,ps))
        totals=[]
        for chosen in (1,2,3):
            pp=[(initial(r,0),"L") if i==chosen else (initial(r,0),) for i,r in enumerate(rows)]
            totals.append(sum(v[final_id(r,a)] for r,a in zip(rows,pp)))
            expect_bytes.append(sum(request_cost(r,a,"memory_bytes") for r,a in zip(rows,pp)))
        diffs.append(Fraction(ag)-Fraction(sum(totals),3))
    need(t["actual_minus_uniform_expected_correct_bounds"]==nums((min(diffs),max(diffs))) and
         t["uniform_expected_cumulative_logical_bytes"]==sum(expect_bytes)/len(expect_bytes),
         "Exact conditional uniform expectation")
    need(all(primary_gates(90,[.01,.1],[.01,.1]).values()) and
         not all(primary_gates(89,[.01,.1],[.01,.1]).values()) and
         not all(primary_gates(100,[0,.1],[.01,.1]).values()) and
         not all(primary_gates(100,[.01,.1],[0,.1]).values()),"Strict conjunction gates")
    need(sensitivity([-1,1],2,3)["worst_best_net_correct_over_all_locked"]==[-3,3],
         "Excluded-pair bounds")
    need(percentile_sorted([0,1,2,3,4],Fraction(1,40))==0.1 and
         percentile_sorted([0,1,2,3,4],Fraction(39,40))==3.9,"Percentiles")
    # 100 components / 200 questions / 20,000 full bootstrap draws:
    # each component contributes one gain, 20-byte saving per 40 control.
    synth=[];ivs={}
    for i in range(LOCKED_N):
        for role in ("A","B"):
            q=f"{i}:{role}";a=q+"a";b=q+"b"
            ivs[a]=(1,1);ivs[b]=(int(role=="A"),int(role=="A"))
            synth.append(dict(component_id=f"C{i:03d}",arms={"S":dict(request_sha256=a,memory_bytes=10),
                         "L":dict(request_sha256=b,memory_bytes=20)}))
    bs=bootstrap(synth,[("S",)]*200,[("L",)]*200,ivs)
    need(bs["accuracy_gap_outer_percentile_95"]==[.5,.5] and
         bs["logical_byte_saving_percentile_95"]==[.5,.5],"Full frozen bootstrap self-test")
    return dict(status="step43f_self_test_passed",synthetic_components=2,synthetic_questions=4,
                physical_alias_score_sharing=True,strict_explicit_unknown_trigger=True,
                per_request_cap_and_cumulative_charging=True,exact_conditional_uniform_expectation=True,
                complete_pair_bootstrap=True,full_100_component_20000_draw_check=True,
                primary_conjunction_and_missing_pair_bounds=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","analyze"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--decision-manifest",default=DECISION_PIN)
    p.add_argument("--lock-manifest",default=LOCK_PIN)
    p.add_argument("--run-manifest",default=RUN_PIN)
    a=p.parse_args()
    z=selftest() if a.action=="self-test" else audit(a.root.resolve(),a.decision_manifest,a.lock_manifest,a.run_manifest)
    print(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":
    main()
