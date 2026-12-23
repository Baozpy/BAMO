#!/usr/bin/env python3
"""Step43G: audit fixed prospective evidence and seal aggregate paper tables.
Independent arithmetic implementation for this fully resolved panel.
No new inference, no new questions, no changes to the frozen primary criterion.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

BASE=Path("results/step33")
OUT=BASE/"yanami_step43g_prospective_evidence_v1"
F_SHA="a8f35e908080e465a640dfb91246c77dfd79c1c505a46c0fb191b325e2d32889"
E_SHA="40fbbcd95aed729afc887234bbffb8c69851d7f9462c54f06eb8e463d05250d3"
DESIGN="c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef"
DECISION="b96c3639a26c32a5f4af5ba706de94611ea84827cb8914190616bc34dc215225"
LOCK="6a60472d8bf30cf19fc0e688eda0d6686248e1dfe753f6691ad9c0635a52e603"
RUN="d708ba3bb098fefc9e4cc9d49c7b875160d6b2c19304239128d46199fa736886"
ANALYSIS="7040118c84a9d6a80dace4d64c5e6652b529fe6956891f45bed60c45cafd5d4e"
ARMS=("D","S","L","M")
NAMES=("D_only","BASE_only","direct_L_else_BASE","direct_M_else_BASE","BASE_then_L","BASE_then_M")
SCENARIOS={"World Modeling":28,"Image Editing":24,"Visual Reasoning":22,"Multi-Image Fusion":26}
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    source_qa_values_read=0,test_qa_read=0,inference_authorized=False,
    original_results_changed=False,method_changed=False,method_frozen_for_new_test=True,
    calibration_authorized=False,independent_human_gold=False,risk_guarantee_claimed=False,
    context_truncation_certified=False,complete_prior_exposure_certified=False,runtime_fit_verified=False)
STATUS={"correct":1,"wrong":0,"abstain":0}

def need(c,msg):
    if not c:raise ValueError(msg)
def enc(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def module(root,name,pin):
    p=root/"experiments/step33"/name
    need(p.is_file() and not p.is_symlink(),"Missing pinned source "+str(p))
    raw=p.read_bytes();need(sha(raw)==pin,"Pinned source SHA mismatch")
    d={"__name__":"pinned_g_"+p.stem,"__file__":str(p)}
    exec(compile(raw,str(p),"exec"),d)
    return SimpleNamespace(**d)
def close(a,b):
    return type(a) in (int,float) and type(b) in (int,float) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
def eq(a,b,msg):
    need(a==b,msg)
def feq(a,b,msg):
    need(close(a,b),msg)
def percentile(v,q):
    z=sorted(v);a=(len(z)-1)*q;i=a.numerator//a.denominator
    frac=float(a-i)
    return z[i]+(z[min(i+1,len(z)-1)]-z[i])*frac

def make_rows(scores):
    # Step43E has already re-rendered the original requests, replayed exact
    # score parser and verified all sealed receipts. Rebind for this arithmetic.
    rows=defaultdict(dict);seen={}
    for ident,x in scores.items():
        need(x["logical_id"]==ident and x["arm"] in ARMS and x["status"] in STATUS,
             "Step43G requires resolved scores")
        key=(x["component_id"],x["question_role"]);a=x["arm"]
        need(a not in rows[key] and x["interval"]==[STATUS[x["status"]]]*2 and
             x["explicit_unknown"]==(x["answer"]=="UNKNOWN")== (x["status"]=="abstain"),
             "Endpoint scoring consistency")
        h=x["request_sha256"];z=(key,x["answer"],x["status"],x["expected"])
        need(h not in seen or seen[h]==z,"Physical response crossing questions or disagreeing")
        seen[h]=z;rows[key][a]=x
    grouped=[]
    for key,g in sorted(rows.items()):
        need(set(g)==set(ARMS),"Four endpoints required")
        d,s,l,m=(g[a] for a in ARMS)
        fields=("episode","component_id","question_role","scenario","historical_image_count",
                "expected","budget_caps","alias","note_status","history_bytes","question_sha256")
        need(all(all(j[k]==d[k] for k in fields) for j in g.values()),"Endpoint question binding")
        miss=d["request_sha256"]==s["request_sha256"]
        need(miss==(s["effective_arm"]=="D")== (s["note_status"]!="stored"),"Missing note alias")
        need(len({j["request_sha256"] for j in g.values()})==4-int(miss),"Distinct physical arms")
        need(all(j["memory_bytes"]==j["history_bytes"]+j["note_block_bytes"]+j["image_bytes"] and
                 j["budget_fits_zero_based_indices"]==[b for b,c in enumerate(d["budget_caps"])
                                                      if j["memory_bytes"]<=c] for j in g.values()),
             "Exact logical bytes/cap")
        grouped.append(dict(cid=key[0],role=key[1],ep=d["episode"],scenario=d["scenario"],
                            nimages=d["historical_image_count"],caps=d["budget_caps"],g=g))
    groups=defaultdict(list)
    for r in grouped:groups[r["cid"]].append(r)
    need(all(len(v)==2 and {r["role"] for r in v}=={"A","B"} and
             len({(r["ep"],r["scenario"]) for r in v})==1 for v in groups.values()),
         "Complete pairs")
    return grouped,len(seen)

def ok(r,a):return STATUS[r["g"][a]["status"]]
def fits(r,b,a):return r["g"][a]["memory_bytes"]<=r["caps"][b]
def base_arm(r,b):
    return "S" if r["g"]["S"]["effective_arm"]=="S" and fits(r,b,"S") else "D"
def choose(r,b,policy):
    base=base_arm(r,b)
    if policy=="D_only":return ["D"]
    if policy=="BASE_only":return [base]
    # Independent explicit branches, not calling the Step43F route function.
    if policy in ("direct_L_else_BASE","direct_M_else_BASE"):
        pixel="L" if policy=="direct_L_else_BASE" else "M"
        return [pixel] if fits(r,b,pixel) else [base]
    need(policy in ("BASE_then_L","BASE_then_M"),"Frozen policy menu")
    pixel="L" if policy=="BASE_then_L" else "M"
    return [base,pixel] if r["g"][base]["answer"]=="UNKNOWN" and fits(r,b,pixel) else [base]
def cost(r,p,k):return sum(r["g"][a][k] for a in p)
def score(r,p):return ok(r,p[-1])
def summarize(rows,paths):
    ys=[score(r,p) for r,p in zip(rows,paths)]
    mem=[cost(r,p,"memory_bytes") for r,p in zip(rows,paths)]
    body=[cost(r,p,"serialized_body_bytes") for r,p in zip(rows,paths)]
    a=Counter(v for p in paths for v in p);z=Counter(p[-1] for p in paths)
    return dict(correct_bounds=[sum(ys)]*2,accuracy_bounds=[sum(ys)/len(rows)]*2,
        final_status_counts=dict(Counter(r["g"][p[-1]]["status"] for r,p in zip(rows,paths))),
        cumulative_logical_request_bytes=sum(mem),cumulative_serialized_body_bytes=sum(body),
        request_count=sum(len(p) for p in paths),fallback_count=sum(len(p)-1 for p in paths),
        requests_by_representation={k:a[k] for k in ARMS},final_representation_counts={k:z[k] for k in ARMS},
        max_single_request_logical_bytes=max(r["g"][a]["memory_bytes"] for r,p in zip(rows,paths) for a in p),
        max_cumulative_logical_bytes_per_question=max(mem))
def contrast(rows,pa,pb):
    ds=[score(r,a)-score(r,b) for r,a,b in zip(rows,pa,pb)]
    c=Counter(ds);ma=sum(cost(r,a,"memory_bytes") for r,a in zip(rows,pa))
    mb=sum(cost(r,b,"memory_bytes") for r,b in zip(rows,pb))
    sa=sum(cost(r,a,"serialized_body_bytes") for r,a in zip(rows,pa))
    sb=sum(cost(r,b,"serialized_body_bytes") for r,b in zip(rows,pb))
    return dict(net_correct=[sum(ds)]*2,accuracy_gap=[sum(ds)/len(rows)]*2,
        paired_question_counts=dict(win=c[1],loss=c[-1],tie=c[0],unresolved=0),
        cumulative_logical_bytes_candidate=ma,cumulative_logical_bytes_control=mb,
        logical_byte_saving_ratio=1-ma/mb,cumulative_serialized_body_bytes_candidate=sa,
        cumulative_serialized_body_bytes_control=sb,serialized_body_byte_saving_ratio=1-sa/sb,
        requests_candidate=sum(map(len,pa)),requests_control=sum(map(len,pb)))

def component_bootstrap(rows,pa,pb,draws=20000):
    # Independent reconstruction of the locked draws. One sampled component
    # contributes BOTH questions, both ways of routing, and both byte costs.
    group=defaultdict(lambda:[0,0,0])
    for r,a,b in zip(rows,pa,pb):
        v=group[r["cid"]];v[0]+=score(r,a)-score(r,b)
        v[1]+=cost(r,a,"memory_bytes");v[2]+=cost(r,b,"memory_bytes")
    units=[group[k] for k in sorted(group)];n=len(units)
    rng=random.Random(20261216);acc=[];savings=[]
    for _ in range(draws):
        ix=Counter(rng.randrange(n) for _ in range(n))
        tot=[sum(units[i][j]*c for i,c in ix.items()) for j in range(3)]
        acc.append(tot[0]/(2*n));savings.append(1-tot[1]/tot[2])
    qs=(Fraction(1,40),Fraction(39,40))
    return dict(accuracy_gap_outer_percentile_95=[percentile(acc,q) for q in qs],
                logical_byte_saving_percentile_95=[percentile(savings,q) for q in qs])
def check_bootstrap(actual,want,n):
    need(want["draws"]==20000 and want["seed"]==20261216 and want["complete_components"]==n,
         "Frozen bootstrap identity")
    for k,v in actual.items():
        need(len(want[k])==2 and all(close(a,b) for a,b in zip(v,want[k])),"Bootstrap recomputation differs: "+k)

def random_expectation(rows,b,pixel,paths):
    # Algebraically independent formula: start from summed BASE scores and
    # bytes, then add each stratum's total pixel-minus-BASE outcome times k/n.
    strata=defaultdict(lambda:dict(n=0,k=0,gain=0,bytes=0,body=0))
    acc=Fraction(0);mem=Fraction(0);body=Fraction(0);actual_k=0
    actual_correct=sum(score(r,p) for r,p in zip(rows,paths))
    actual_mem=sum(cost(r,p,"memory_bytes") for r,p in zip(rows,paths))
    actual_body=sum(cost(r,p,"serialized_body_bytes") for r,p in zip(rows,paths))
    for r,p in zip(rows,paths):
        a=base_arm(r,b);acc+=ok(r,a);mem+=r["g"][a]["memory_bytes"];body+=r["g"][a]["serialized_body_bytes"]
        actual_k+=len(p)-1
        if not fits(r,b,pixel):
            need(len(p)==1,"Infeasible fallback")
            continue
        t=strata[r["scenario"],r["nimages"],a]
        t["n"]+=1;t["k"]+=len(p)-1;t["gain"]+=ok(r,pixel)-ok(r,a)
        t["bytes"]+=r["g"][pixel]["memory_bytes"];t["body"]+=r["g"][pixel]["serialized_body_bytes"]
    out=[]
    for (sc,nim,a),t in sorted(strata.items()):
        prob=Fraction(t["k"],t["n"])
        acc+=prob*t["gain"];mem+=prob*t["bytes"];body+=prob*t["body"]
        out.append(dict(scenario=sc,historical_image_count=nim,initial_BASE=a,feasible=t["n"],
                        actual_fallbacks=t["k"],uniform_inclusion_probability=f"{prob.numerator}/{prob.denominator}"))
    return dict(actual_correct=actual_correct,expected_correct=acc,gap=actual_correct-acc,
                actual_memory=actual_mem,expected_memory=mem,actual_body=actual_body,expected_body=body,
                actual_k=actual_k,feasible=sum(t["n"] for t in strata.values()),strata=out)
def check_random(t,w,n):
    eq(t["strata"],w["strata"],"Random-control strata")
    eq(t["feasible"],w["feasible_questions"],"Feasible random subset universe")
    eq(t["actual_k"],w["actual_fallback_count"],"Upgrade count")
    eq(t["actual_k"],w["uniform_expected_fallback_count"],"Matched k")
    eq(n+t["actual_k"],w["actual_request_count"],"Actual calls")
    eq(n+t["actual_k"],w["uniform_expected_request_count"],"Expected calls")
    eq([t["actual_correct"]]*2,w["actual_correct_bounds"],"Actual score")
    for k,wk in (("expected_correct","uniform_expected_correct_bounds_exact"),
                 ("gap","actual_minus_uniform_expected_correct_bounds_exact")):
        need([str(t[k])]*2==w[wk],"Exact conditional score expectation")
    for k,wk in (("expected_memory","uniform_expected_cumulative_logical_bytes_exact"),
                 ("expected_body","uniform_expected_serialized_body_bytes_exact")):
        eq(str(t[k]),w[wk],"Exact conditional byte expectation")
    eq(t["actual_memory"],w["actual_cumulative_logical_bytes"],"Trigger cost")
    eq(t["actual_body"],w["actual_cumulative_serialized_body_bytes"],"Trigger body cost")
    for observed,exact in ((w["uniform_expected_correct_bounds"][0],t["expected_correct"]),
                           (w["actual_minus_uniform_expected_correct_bounds"][0],t["gap"]),
                           (w["actual_minus_uniform_expected_accuracy_gap"][0],t["gap"]/n),
                           (w["uniform_expected_cumulative_logical_bytes"],t["expected_memory"]),
                           (w["uniform_expected_serialized_body_bytes"],t["expected_body"]),
                           (w["actual_minus_uniform_expected_logical_bytes"],t["actual_memory"]-t["expected_memory"]),
                           (w["actual_minus_uniform_expected_serialized_body_bytes"],t["actual_body"]-t["expected_body"])):
        feq(observed,float(exact),"Random expected float")
def front(m,both):
    # Fully resolved endpoint scores. Strict Pareto: minimize cost(s),
    # maximize correct count; identical points are not strictly dominated.
    vectors={a:(v["cumulative_logical_request_bytes"],v["request_count"],-v["correct_bounds"][0])
               if both else (v["cumulative_logical_request_bytes"],-v["correct_bounds"][0])
             for a,v in m.items()}
    dominated={}
    for a,v in vectors.items():
        d=[p for p,u in vectors.items() if p!=a and u!=v and all(x<=y for x,y in zip(u,v))]
        if d:dominated[a]=d
    live=[a for a in vectors if a not in dominated]
    return dict(robustly_dominated_by=dominated,on_frontier_every_completion=live,on_frontier_any_completion=live)

def diagnosis(rows,b,pixel,pa,pb):
    """Post-hoc mechanism counts, no threshold search or new tests."""
    c=Counter();win=Counter();loss=Counter()
    for r,a,d in zip(rows,pa,pb):
        base=base_arm(r,b);ast=r["g"][base]["status"];pst=r["g"][pixel]["status"]
        feasible=fits(r,b,pixel);delta=score(r,a)-score(r,d)
        c["feasible_pixel"]+=int(feasible)
        c["base_abstained"]+=int(ast=="abstain")
        c["base_wrong"]+=int(ast=="wrong")
        c["upgraded"]+=int(len(a)==2)
        c["abstention_blocked_by_budget"]+=int(ast=="abstain" and not feasible)
        c["upgrades_correct"]+=int(len(a)==2 and pst=="correct")
        c["upgrades_wrong"]+=int(len(a)==2 and pst=="wrong")
        c["accepted_wrong_feasible_pixel_correct"]+=int(ast=="wrong" and feasible and pst=="correct")
        c["accepted_correct_feasible_pixel_wrong"]+=int(ast=="correct" and feasible and pst=="wrong")
        c["final_correct"]+=score(r,a)
        c["final_wrong"]+=int(r["g"][a[-1]]["status"]=="wrong")
        c["final_abstain"]+=int(r["g"][a[-1]]["status"]=="abstain")
        if delta: 
            need(feasible and len(a)==1 and len(d)==1 and ast!="abstain" and
                 a==[base] and d==[pixel],"Unexpected discordant route")
            (win if delta==1 else loss)[ast+"/"+pst]+=1
    need(sum(win.values())==c["accepted_correct_feasible_pixel_wrong"] and
         sum(loss.values())==c["accepted_wrong_feasible_pixel_correct"],"Discordance accounting")
    return dict(counts=dict(c),win_mechanism=dict(win),loss_mechanism=dict(loss),
                scope="Post-hoc descriptive decomposition of already frozen routes; no method changes, "
                      "no significance test and no outcome-dependent routing.")

def verify_routes(rows,recorded):
    table={}
    for z in recorded:
        k=(z["component_id"],z["question_role"],z["cap_index"])
        need(k not in table,"Duplicate sealed policy route")
        table[k]=z
    need(len(table)==len(rows)*3,"Route coverage")
    budgets={};private_checks=0
    for b in range(3):
        paths={n:[] for n in NAMES}
        for r in rows:
            pp={n:choose(r,b,n) for n in NAMES}
            need(all(all(fits(r,b,k) for k in p) and len(p)==len(set(p)) for p in pp.values()),
                 "Infeasible or duplicate route")
            actual=dict(component_id=r["cid"],episode=r["ep"],question_role=r["role"],
                        cap_index=b,initial_BASE=base_arm(r,b),budget_cap=r["caps"][b],
                        paths=pp,final_physical_sha256={n:r["g"][p[-1]]["request_sha256"] for n,p in pp.items()},
                        cumulative_memory_bytes={n:cost(r,p,"memory_bytes") for n,p in pp.items()},
                        cumulative_serialized_body_bytes={n:cost(r,p,"serialized_body_bytes") for n,p in pp.items()},
                        final_score_interval={n:r["g"][p[-1]]["interval"] for n,p in pp.items()})
            eq(actual,table[r["cid"],r["role"],b],"Independent per-question route/cost/score replay")
            for n,p in pp.items():paths[n].append(p)
            private_checks+=len(NAMES)
        budgets[str(b)]=paths
    return budgets,private_checks

def verify_statistics(rows,budgets,report):
    vectors=[];triggers=[];mechanisms={};bootstrap_actual={};pairs=0
    for b in range(3):
        paths=budgets[str(b)];want=report["budgets"][str(b)]
        eq({a:sum(fits(r,b,a) for r in rows) for a in ARMS},want["feasible_questions"],"Budget fits")
        eq(dict(Counter(base_arm(r,b) for r in rows)),want["initial_BASE_counts"],"BASE counts")
        mm={n:summarize(rows,paths[n]) for n in NAMES}
        eq(mm,want["policies"],"Policy totals")
        for n,z in mm.items():
            vectors.append(dict(cap_index=b,policy=n,correct=z["correct_bounds"][0],
                accuracy=z["accuracy_bounds"][0],logical_bytes=z["cumulative_logical_request_bytes"],
                serialized_body_bytes=z["cumulative_serialized_body_bytes"],requests=z["request_count"],
                fallbacks=z["fallback_count"],max_single_request_bytes=z["max_single_request_logical_bytes"]))
        for a in NAMES:
            for z in NAMES:
                if a!=z:
                    eq(contrast(rows,paths[a],paths[z]),want["paired_contrasts"][a][z],"Paired contrast")
                    pairs+=1
        for label,both in (("bytes_correct",False),("bytes_calls_correct",True)):
            eq(front(mm,both),want["frontier"][label],"Pareto frontier")
        for pix in ("L","M"):
            a="BASE_then_"+pix;z="direct_"+pix+"_else_BASE"
            pa,pb=paths[a],paths[z];stat=contrast(rows,pa,pb)
            expected=want["planned_upgrade_vs_direct"][pix]
            eq(stat,{k:v for k,v in expected.items() if k!="bootstrap"},"Planned contrast")
            if (b,pix) in ((0,"L"),(2,"M")):
                bs=component_bootstrap(rows,pa,pb);check_bootstrap(bs,expected["bootstrap"],len(rows)//2)
                bootstrap_actual[str(b)+pix]=bs
                mechanisms[str(b)+pix]=diagnosis(rows,b,pix,pa,pb)
            t=random_expectation(rows,b,pix,pa);check_random(t,want["trigger_control"][pix],len(rows))
            triggers.append(dict(cap_index=b,pixel=pix,feasible=t["feasible"],upgrades=t["actual_k"],
                actual_correct=t["actual_correct"],expected_correct=float(t["expected_correct"]),
                expected_correct_exact=str(t["expected_correct"]),accuracy_gap=float(t["gap"]/len(rows)),
                actual_logical_bytes=t["actual_memory"],expected_logical_bytes=float(t["expected_memory"]),
                expected_logical_bytes_exact=str(t["expected_memory"]),
                actual_minus_expected_logical_bytes=float(t["actual_memory"]-t["expected_memory"]),
                requests=len(rows)+t["actual_k"]))
    return vectors,triggers,mechanisms,bootstrap_actual,pairs

def csv_bytes(rows):
    need(bool(rows),"No aggregate table")
    out=io.StringIO(newline="");w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows);return out.getvalue().encode()
def paper_markdown(z):
    p=z["primary"];h=z["high_cap_secondary"];s=z["semantic_sketch"]
    pc=p["accuracy_gap"]*100;pl,pu=(x*100 for x in p["accuracy_gap_ci"])
    cb=p["logical_saving"]*100;cl,cu=(x*100 for x in p["logical_saving_ci"])
    hc=h["accuracy_gap"]*100;hb=h["logical_saving"]*100
    lines=["# BAMO Step43 prospective evidence (aggregate-only)","",
           "**Primary hypothesis: NOT SUPPORTED.** The original criterion required strict positive lower endpoints for BOTH accuracy gain and cumulative logical byte saving, plus at least 90 complete components.","",
           f"100 components, 200 model-assisted authored/verified visual questions; 799 distinct endpoint generation attempts, 800 logical outcomes. No attrition. No new inference in policy analysis or this audit.","",
           "## Primary fixed comparison, lowest cap",
           f"BASE→L: {p['candidate_correct']}/200 vs direct L else BASE: {p['control_correct']}/200. Accuracy gap {pc:+.2f} pp (component percentile bootstrap 95% interval {pl:+.2f} to {pu:+.2f} pp). Cumulative logical request bytes {p['candidate_bytes']:,} vs {p['control_bytes']:,}; saving {cb:.2f}% (95% interval {cl:.2f}% to {cu:.2f}%). Replayed requests {p['candidate_requests']} vs {p['control_requests']}.",
           "No superiority, non-inferiority, or all-cost dominance claim. No threshold retuning on this panel.","",
           "## Secondary high-cap comparison",
           f"BASE→M: {h['candidate_correct']}/200 vs direct M else BASE: {h['control_correct']}/200; {hc:+.2f} pp; {hb:.2f}% cumulative logical request byte saving; {h['candidate_requests']} versus {h['control_requests']} requests. Descriptive predeclared secondary, not a replacement primary.","",
           "## Semantic sketch endpoint",
           f"Unrestricted D: {s['D_correct']}/200 and S (including one D alias): {s['S_correct']}/200. Difference {s['accuracy_gain']*100:+.2f} pp; logical byte increase {s['logical_byte_increase']*100:.2f}%. Paired status cross-table preserved. Writer acquisition is not included in request-memory bytes.","",
           "## Frozen policy table",
           "| Cap index | Policy | Correct / 200 | Logical bytes | Serialized bytes | Requests | Fallbacks |",
           "|---:|---|---:|---:|---:|---:|---:|"]
    for r in z["policy_vectors"]:
        lines.append(f"| {r['cap_index']} | {r['policy']} | {r['correct']} | {r['logical_bytes']:,} | {r['serialized_body_bytes']:,} | {r['requests']} | {r['fallbacks']} |")
    lines+=["","## Conditional fallback control",
            "Uniform subsets match fallback counts within scenario × historical-image count × initial BASE representation strata. All feasible initial outcomes are eligible. This is an exact conditional expectation, not a byte-matched test or a population p-value.",
            "| Cap | Pixel | Actual correct | Uniform expected correct | Actual-minus-expected pp | Actual bytes | Expected bytes |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for t in z["trigger_controls"]:
        lines.append(f"| {t['cap_index']} | {t['pixel']} | {t['actual_correct']} | {t['expected_correct']:.3f} | {100*t['accuracy_gap']:+.3f} | {t['actual_logical_bytes']:,} | {t['expected_logical_bytes']:.2f} |")
    lines+=["","## Limitations and wording boundary",
            "- The selected target identity is provided by construction, not learned retrieval. This is a fixed prospective panel disjoint from prior Step33 preflight components based on exact identity checks; complete prior exposure and semantic independence are not certified.",
            "- New visual questions and verification are model-assisted, not independent human gold or official benchmark QA.",
            "- Endpoint-score replay is not a live sequential system trial. The initial BASE and every reached pixel request each fit their own cap; cumulative cost may exceed that cap.",
            "- Logical bytes and serialized request bytes are not tokens, memory-resident storage, latency, GPU usage or energy. Request count rises for the main comparison. Upfront sketch writer acquisition is excluded.",
            "- Bootstrap is approximate component resampling. No risk guarantee, calibrated error bound, formal non-inferiority test, or cross-model generalization claim.",
            "- Failure diagnosis is post-hoc and descriptive only. No new policy may be tuned on this prospective panel and then relabeled as confirmatory.",
            "","Source Step43F manifest: "+ANALYSIS,"Source Step43E run manifest: "+RUN,"Source frozen design manifest: "+DESIGN,""]
    return "\n".join(lines).encode()

def audit(root,pin):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need(pin==ANALYSIS,"Use exact completed Step43F analysis manifest")
    f=module(root,"analyze_step43f_prospective_policies.py",F_SHA)
    e=module(root,"run_step43e_prospective_endpoints.py",E_SHA);m=e.dependencies(root)
    need(f.DESIGN_PIN==DESIGN and f.DECISION_PIN==DECISION and f.LOCK_PIN==LOCK and f.RUN_PIN==RUN,
         "Pinned parent identity")
    d,r=m.b.tree_reader(root/f.OUT,pin)
    eq(set(d),{"summary.json","policy_routes_private.json","frozen_design_protocol.json"},"Step43F members")
    report=r("summary.json");protocol=r("frozen_design_protocol.json")
    eq(protocol,m.g.PROTOCOL,"Exact frozen design protocol")
    need(report["status"]=="step43f_prospective_policy_analysis_complete" and report["primary_evaluated"] and
         report["primary_positive_evidence"] is False and report["script_sha256"]==F_SHA and
         (report["source_design_manifest_sha256"],report["source_decision_manifest_sha256"],
          report["source_lock_manifest_sha256"],report["source_run_manifest_sha256"])==(DESIGN,DECISION,LOCK,RUN),
         "Frozen analysis binding")
    # No live model invocation. The parent verifies the exact request bytes
    # against sealed lock and journals, then replays the endpoint scores.
    source,scores,x=e.replay_run(root,m,DECISION,LOCK,RUN)
    rows,nphysical=make_rows(scores)
    eq((len(rows),len(scores),nphysical),(200,800,799),"Actual panel coverage")
    eq(dict(Counter({r["cid"]:r["scenario"] for r in rows}.values())),SCENARIOS,"Component strata")
    need(source["physical_generation_status_counts"]=={"generated":799} and
         source["logical_scoring_status_counts"]=={"correct":644,"abstain":140,"wrong":16},"Complete endpoint source")
    paths,checks=verify_routes(rows,r("policy_routes_private.json"))
    vectors,triggers,mechanisms,bs,pairs=verify_statistics(rows,paths,report)
    ends={a:summarize(rows,[[a] for _ in rows]) for a in ARMS}
    eq(ends,report["unrestricted_endpoint_metrics"],"Endpoint totals")
    for a in ARMS:
        for b in ARMS:
            if a!=b:eq(contrast(rows,[[a]]*len(rows),[[b]]*len(rows)),
                       report["unrestricted_paired_contrasts"][a][b],"Endpoint paired contrast")
    cross=dict(Counter(r["g"]["D"]["status"]+"/"+r["g"]["S"]["status"] for r in rows))
    eq(cross,report["S_vs_D_status_cross_table"],"S versus D status transitions")
    ans={a:dict(explicit_AB_count=sum(r["g"][a]["answer"] in ("A","B") for r in rows),
                abstain_count=sum(r["g"][a]["answer"]=="UNKNOWN" for r in rows),unknown_score_count=0)
         for a in ("D","S")}
    eq(ans,report["S_vs_D_answerability"],"Answerability")
    n=len(rows)//2;p=contrast(rows,paths["0"]["BASE_then_L"],paths["0"]["direct_L_else_BASE"])
    high=contrast(rows,paths["2"]["BASE_then_M"],paths["2"]["direct_M_else_BASE"])
    actual=report["primary"];eq(actual["cap_index"],0,"Primary cap")
    eq((actual["candidate"],actual["control"]),("BASE_then_L","direct_L_else_BASE"),"Primary policy identity")
    eq(p,{k:actual[k] for k in p},"Primary point estimate")
    eq(actual["bootstrap"],report["budgets"]["0"]["planned_upgrade_vs_direct"]["L"]["bootstrap"],"Primary bootstrap link")
    gates=dict(minimum_complete_pairs=n>=90,accuracy_gap_lower_strictly_positive=bs["0L"]["accuracy_gap_outer_percentile_95"][0]>0,
               logical_byte_saving_lower_strictly_positive=bs["0L"]["logical_byte_saving_percentile_95"][0]>0)
    eq(gates,actual["criterion_gates"],"Frozen primary gates")
    need(not all(gates.values()) and actual["primary_positive_evidence"] is False,"Preserve negative primary")
    eq(actual["all_locked_component_sensitivity"],dict(locked_components=100,complete_verified_components=100,
        excluded_components=0,worst_best_net_correct_over_all_locked=p["net_correct"],
        worst_best_accuracy_gap_over_all_locked=p["accuracy_gap"],no_cost_imputation=True),"No-attrition sensitivity")
    eq(report["attrition_by_scenario"],x.info["by_scenario"],"Attrition source binding")
    # Verify against provided terminal result; no new threshold or outcome sorting.
    eq(p["net_correct"],[-4,-4],"Posted primary gain")
    eq((p["cumulative_logical_bytes_candidate"],p["cumulative_logical_bytes_control"],
        p["requests_candidate"],p["requests_control"]),(1076800,1551184,241,200),"Posted primary costs")
    eq(high["net_correct"],[-5,-5],"Posted high cap gain")
    eq((high["cumulative_logical_bytes_candidate"],high["cumulative_logical_bytes_control"],
        high["requests_candidate"],high["requests_control"]),(2799663,8497561,244,200),"Posted high cap costs")
    def compact(b,key,t,c):
        a="BASE_then_"+key;d="direct_"+key+"_else_BASE"
        v=report["budgets"][str(b)]["policies"]
        return dict(cap_index=b,candidate=a,control=d,candidate_correct=v[a]["correct_bounds"][0],
            control_correct=v[d]["correct_bounds"][0],accuracy_gap=t["accuracy_gap"][0],
            accuracy_gap_ci=c["accuracy_gap_outer_percentile_95"],logical_saving=t["logical_byte_saving_ratio"],
            logical_saving_ci=c["logical_byte_saving_percentile_95"],
            serialized_body_saving=t["serialized_body_byte_saving_ratio"],
            candidate_bytes=t["cumulative_logical_bytes_candidate"],control_bytes=t["cumulative_logical_bytes_control"],
            candidate_requests=t["requests_candidate"],control_requests=t["requests_control"],
            paired_question_counts=t["paired_question_counts"])
    primary=compact(0,"L",p,bs["0L"]);primary.update(criterion_gates=gates,primary_positive_evidence=False)
    secondary=compact(2,"M",high,bs["2M"])
    z=dict(status="step43g_prospective_evidence_audited_primary_not_supported",
           source_analysis_manifest_sha256=pin,source_run_manifest_sha256=RUN,
           source_lock_manifest_sha256=LOCK,source_design_manifest_sha256=DESIGN,
           source_decision_manifest_sha256=DECISION,script_sha256=own(),source_analysis_script_sha256=F_SHA,
           source_endpoint_script_sha256=E_SHA,components=n,questions=len(rows),physical_requests=nphysical,
           reconstructed_logical_outcomes=len(scores),verified_private_policy_routes=len(rows)*3,
           verified_policy_path_entries=checks,verified_paired_policy_contrasts=pairs,
           exact_trigger_control_checks=6,bootstrap_recomputed_draws_per_contrast=20000,
           bootstrap_recomputed_contrasts=2,exact_endpoint_lock_receipt_replay=True,
           raw_http_response_replay=False,primary_evaluated=True,primary_positive_evidence=False,
           primary=primary,high_cap_secondary=secondary,semantic_sketch=dict(D_correct=ends["D"]["correct_bounds"][0],
               S_correct=ends["S"]["correct_bounds"][0],
               accuracy_gain=(ends["S"]["correct_bounds"][0]-ends["D"]["correct_bounds"][0])/len(rows),
               logical_byte_increase=ends["S"]["cumulative_logical_request_bytes"]/ends["D"]["cumulative_logical_request_bytes"]-1,
               status_cross_table=cross,answerability=ans),
           policy_vectors=vectors,trigger_controls=triggers,posthoc_failure_mechanisms=mechanisms,
           attrition_by_scenario=report["attrition_by_scenario"],prior_generation_attempt_slots=799,
           prior_sketch_write_attempts=200,prospective_evidence=True,policy_simulation_only=True,
           no_new_hypothesis_test=True,retune_on_this_panel=False,
           manuscript_scope="Aggregate-only, model-assisted authored/verified prospective panel; "
                       "logical request bytes, not actual runtime or stored memory. Primary conjunction failed.",
           **FLAGS)
    blobs={"summary.json":enc(z),"paper_evidence.md":paper_markdown(z),
           "policy_summary.csv":csv_bytes(vectors),"trigger_control_summary.csv":csv_bytes(triggers)}
    seal=m.author.seal(root/OUT,blobs)
    return dict(z,evidence_manifest_sha256=seal,
                evidence_directory=str(OUT),next_stage="Preserve negative primary; report cost/accuracy frontier "
                "and limitations. No retuning or further inference on this panel.")

def selftest():
    # Explicit resolved synthetic data; two independent component pairs.
    # q0 accepts a wrong BASE answer when L would be correct; q1 abstains;
    # q2 accepts correct BASE vs wrong L; q3 cannot fit L at low cap.
    rows=[]
    for i,(base,l,high) in enumerate((("wrong","correct","correct"),("abstain","correct","correct"),
                                     ("correct","wrong","correct"),("abstain","correct","correct"))):
        g={}
        for a,st,mem in (("D","abstain",10),("S",base,15),("L",l,30 if i!=3 else 50),("M",high,80)):
            g[a]=dict(status=st,answer={"correct":"A","wrong":"B","abstain":"UNKNOWN"}[st],
              memory_bytes=mem,serialized_body_bytes=mem+10,effective_arm=a,
              interval=[STATUS[st]]*2,request_sha256=f"mock{i}{a}")
        rows.append(dict(cid=f"C{i//2}",role="AB"[i%2],ep=f"E{i//2}",scenario="mock",nimages=3,
                         caps=[35,60,100],g=g))
    a=[choose(r,0,"BASE_then_L") for r in rows];b=[choose(r,0,"direct_L_else_BASE") for r in rows]
    eq(a,[["S"],["S","L"],["S"],["S"]],"Strict fallback route")
    eq(b,[["L"],["L"],["L"],["S"]],"Direct route")
    eq(contrast(rows,a,b)["net_correct"],[0,0],"Paired point estimate")
    d=diagnosis(rows,0,"L",a,b)
    eq(d["loss_mechanism"],{"wrong/correct":1},"Accepted wrong")
    eq(d["win_mechanism"],{"correct/wrong":1},"Accepted correct")
    eq(d["counts"]["abstention_blocked_by_budget"],1,"Cap-blocked abstention")
    t=random_expectation(rows,0,"L",a)
    eq(t["expected_correct"],Fraction(4,3),"Exact subset expectation")
    eq(t["expected_memory"],Fraction(90),"Exact matched count cost")
    eq(t["actual_correct"],2,"Actual trigger score")
    need(all(close(x,y) for x,y in zip(component_bootstrap(rows,a,b,50)["accuracy_gap_outer_percentile_95"],
           [-.5,.5])),"Component bootstrap")
    return dict(status="step43g_self_test_passed",strict_route_replay=True,paired_outcome_replay=True,
                exact_random_expectation=True,posthoc_diagnosis=True,component_bootstrap=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit"));p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--analysis-manifest",default=ANALYSIS)
    a=p.parse_args()
    print(json.dumps(selftest() if a.action=="self-test" else audit(a.root.resolve(),a.analysis_manifest),
                     ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
