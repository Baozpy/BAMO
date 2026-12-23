#!/usr/bin/env python3
"""BAMO Step44C: fixed old-panel one-pass policy audit, including write costs.
No new inference, no new test or source QA, no rule fitting.
"""
import argparse
import base64
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
import hashlib
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace

BASE=Path("results/step33")
OUT=BASE/"yanami_step44c_onepass_cost_frontier_v1"
B_SCRIPT="0c36d9771081ecf219130450062d0bb72ed6f25fdb05aea8009e5e80df34b8f9"
B_LOCK="6472d414c0c965ae2900c5dfd72450a91cd069dfb5c8e3cdc9f4ddab20b1e4ff"
B_RUN="538cebbc721889e61e99dd39a14a828be16567f109318a8b24eacc02fa83e817"
W_SCRIPT="721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8"
PROMPT="Describe this image for compact, long-term visual memory. Preserve salient entities, distinguishing attributes, visible text, spatial relationships, and important details. Report only what is visible; do not speculate. Use concise English, at most 60 words. Return only the description."
DRAWS=100000
SEED=20261217
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    source_qa_values_read=0,test_qa_read=0,step43_test_artifacts_read=0,
    new_pool_histories_decoded=0,image_pixels_decoded=0,
    original_results_changed=False,method_changed=False,inference_authorized=False,
    prospective_evidence=False,calibration_authorized=False,method_frozen_for_new_test=False,
    independent_human_gold=False,risk_guarantee_claimed=False,context_truncation_certified=False,
    primary_positive_evidence=False)

def sha(b):return hashlib.sha256(b).hexdigest()
def enc(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def need(c,m):
    if not c:raise ValueError(m)
def own():return sha(Path(__file__).read_bytes())
def load_b(directory):
    p=directory/"audit_step44b_onepass_evidence.py";raw=p.read_bytes()
    need(sha(raw)==B_SCRIPT,"Step44B script pin mismatch")
    ns={"__name__":"pinned44b","__file__":str(p)};exec(compile(raw,str(p),"exec"),ns)
    return SimpleNamespace(**ns)
def writer_body(tag,image_b64):
    return dict(model=tag,messages=[dict(role="user",content=PROMPT,images=[image_b64])],
        stream=False,think=False,truncate=False,shift=False,
        options=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026),keep_alive="5m")
def writer_body_bytes(tag,n):
    need(type(n) is int and n>0,"Invalid exact M byte length")
    # Base64 alphabet has no characters escaped by this canonical JSON encoder.
    return len(enc(writer_body(tag,"")))+4*((n+2)//3)
def writers(b,u,rows,jobs,ds):
    # Recheck old writer lock and actual stored receipts. M length is pinned by
    # the paired endpoint for each target. No payload decoded; body length
    # reconstructed from the source renderer and exact encoded length only.
    _,wr=ds["writer_lock"];wf,rr=ds["writer_run"]
    wp=wr("protocol.json");ws=rr("summary.json")
    need(wp["version"]=="step35_sketch_write_v1" and wp["script_sha256"]==W_SCRIPT and
         wp["prompt"]==PROMPT and wp["per_description_byte_cap"]==512 and wp["write_cap"]==183,
         "Writer protocol")
    need(wp["identity"]["generator"]["tag"]==u.TAG and wp["identity"]["generator"]["digest"]==u.DIGEST,
         "Pinned writer model")
    plan=wr("write_plan_private.json");records=rr("write_results_private.json");notes=rr("sketches_private.json")
    need(len(plan)==len(records)==183 and wp["jobs_sha256"]==sha(enc(plan)) and
         ws["stored_sketches"]==ws["write_attempts"]==183,"Writer plan")
    by={(r["episode"],r["alias"]):r for r in rows}
    need(len(by)==76,"Distinct target aliases")
    output={};total_elapsed=[];total_prompt=[];total_eval=[]
    wanted={"summary.json","authorization.json","sketches_private.json","write_results_private.json"}
    seen=set();members=set()
    for j in plan:
        ep,alias,k=j["episode"],j["alias"],j["group"]
        need(k not in seen and (ep,alias) not in members and k in records and
             k==sha(enc(["step35_sketch_write_v1",ep,alias])),"Writer identity")
        seen.add(k);members.add((ep,alias))
        z,ns=u.journal(wf,rr,"write",k,j["request_sha256"]);wanted.update(ns)
        note=notes[ep][alias]
        need(z["scoreable"] is True and z["candidate_answer"].strip()==note and
             records[k]=={"status":"stored","text":note} and 0<len(note.encode())<=512,
             "Stored note receipt replay")
        # Validate receipt metrics even for non-target histories; do not
        # infer their body/image length (the target job does not expose it).
        v=u.receipt_metrics(z,0,0)
        total_elapsed.append(v["receipt_wall_seconds"]);total_prompt.append(v["prompt_eval_count_reported"])
        total_eval.append(v["eval_count_reported"])
        if (ep,alias) in by:
            r=by[ep,alias];job=jobs[b.key(r)+("M",)]
            need(job["target_M_sha256"]==j["image_sha256"] and job["image_bytes"]==r["costs"]["M"]["image_bytes"],
                 "Writer M payload binding")
            n=job["image_bytes"];output[b.key(r)]=u.receipt_metrics(z,writer_body_bytes(u.TAG,n),n)
    need(set(wf)==wanted and seen==set(records) and len(output)==76 and
         members=={(e,a) for e,v in notes.items() for a in v},"Complete old writer receipts")
    return output,dict(attempts=183,receipt_wall_seconds=math.fsum(total_elapsed),
        prompt_eval_count_reported=sum(total_prompt),eval_count_reported=sum(total_eval),
        serialized_body_bytes=None,scope="Actual complete 183-image old writer receipt telemetry only; non-target image lengths not reconstructed.")

def worlds_from(scores):
    unknown=sorted(k for k,v in scores.items() if v==[0,1])
    need(len(unknown)<=8 and all(v in ([0,0],[1,1],[0,1]) for v in scores.values()),"Unknown intervals")
    return [{k:v[0] for k,v in scores.items()} | dict(zip(unknown,x)) for x in product((0,1),repeat=len(unknown))]

def strata(rows,gate,direct,pixel):
    gs=defaultdict(list)
    need(len(rows)==len(gate)==len(direct),"Route length")
    for i,r in enumerate(rows):
        need(gate[i] in ("S",pixel) and direct[i] in ("S",pixel) and
             (direct[i]==pixel or gate[i]=="S"),"Route feasibility")
        if direct[i]==pixel:gs[r["scenario"]].append(i)
    return [(g,ids,sum(gate[i]=="S" for i in ids)) for g,ids in sorted(gs.items())]

def group_dp(ids,k,gains,costs):
    # Exact number of subsets at each gain, and minimum attainable
    # body-byte delta at each gain. DP does not round any byte.
    d=[{} for _ in range(k+1)];d[0][0]=(1,0)
    for j,i in enumerate(ids):
        for n in range(min(j+1,k),0,-1):
            for g,(cnt,cost) in d[n-1].items():
                p=g+gains[i];q=cost+costs[i]
                c,v=d[n].get(p,(0,q));d[n][p]=(c+cnt,min(v,q))
    need(sum(c for c,_ in d[k].values())==math.comb(len(ids),k),"Exact stratum subset count")
    return d[k]

def combined_dp(groups,gains,costs):
    d={0:(1,0)}
    for _,ids,k in groups:
        s=group_dp(ids,k,gains,costs);new={}
        for a,(na,ca) in d.items():
            for b,(nb,cb) in s.items():
                p=a+b;q=ca+cb;c,v=new.get(p,(0,q));new[p]=(c+na*nb,min(v,q))
        d=new
    need(sum(v[0] for v in d.values())==math.prod(math.comb(len(ids),k) for _,ids,k in groups),"Combined subset count")
    return d

def describe_null(groups,gate_ids,costs,gains,draws,seed):
    """All worlds share the same sampled subsets; score comparisons paired."""
    gate_cost=sum(costs[i] for i in gate_ids)
    gate_g=[sum(g[i] for i in gate_ids) for g in gains]
    exact=[]
    for w,g in enumerate(gains):
        d=combined_dp(groups,g,costs)
        n=sum(x[0] for x in d.values());c=sum(x[0] for a,x in d.items() if a>=gate_g[w])
        mu=Fraction(sum(a*x[0] for a,x in d.items()),n)
        valid=[a for a,x in d.items() if x[1]<=gate_cost]
        need(gate_g[w] in valid,"Gate absent from byte-constrained support")
        exact.append(dict(assignments=n,gate_gain_vs_direct=gate_g[w],
            expected_gain_vs_direct=float(mu),gate_minus_expected=float(gate_g[w]-mu),
            fraction_at_least_gate=c/n,possible_gain=[min(d),max(d)],
            at_most_gate_body_bytes_possible_gain=[min(valid),max(valid)],
            at_most_gate_body_bytes_hindsight_gap=max(valid)-gate_g[w]))
    rng=random.Random(seed);accepted=0
    draw_counts=[0]*len(gains);conditional_sum=[0]*len(gains)
    joint_robust=0;joint_possible=0;sample_all_sum=[0]*len(gains)
    for _ in range(draws):
        ids=[i for _,pool,k in groups for i in rng.sample(pool,k)]
        # Uniform independent choices within fixed scenario count strata.
        a=sum(costs[i] for i in ids)
        if a<=gate_cost:accepted+=1
        all_ge=True;any_ge=False
        for w,g in enumerate(gains):
            score=sum(g[i] for i in ids);sample_all_sum[w]+=score
            if a<=gate_cost:
                conditional_sum[w]+=score
                ge=score>=gate_g[w];draw_counts[w]+=ge;all_ge &= ge;any_ge |= ge
        if a<=gate_cost:
            joint_robust+=all_ge;joint_possible+=any_ge
    def bounds(vals):return [min(vals),max(vals)]
    mc=dict(draws=draws,seed=seed,accepted_at_most_gate_body_bytes=accepted,
        acceptance_fraction=accepted/draws,expected_gain_unconditional_bounds=bounds([v/draws for v in sample_all_sum]),
        joint_dominance_all_worlds_fraction=joint_robust/draws,joint_dominance_any_world_fraction=joint_possible/draws)
    if accepted:
        mc.update(conditional_expected_gain_bounds=bounds([v/accepted for v in conditional_sum]),
            gate_minus_conditional_expected_bounds=bounds([g-v/accepted for g,v in zip(gate_g,conditional_sum)]),
            conditional_fraction_at_least_gate_bounds=bounds([v/accepted for v in draw_counts]),
            conditional_fraction_at_least_gate_all_worlds=joint_robust/accepted,
            conditional_fraction_at_least_gate_any_world=joint_possible/accepted,
            worst_case_binomial_monte_carlo_se=0.5/math.sqrt(accepted))
    else:
        mc.update(conditional_expected_gain_bounds=None,gate_minus_conditional_expected_bounds=None,
            conditional_fraction_at_least_gate_bounds=None)
    return dict(assignments=exact[0]["assignments"],gate_gain_bounds=bounds(gate_g),
        exact_count_matched_fraction_at_least_gate_bounds=bounds([x["fraction_at_least_gate"] for x in exact]),
        exact_gate_minus_expected_bounds=bounds([x["gate_minus_expected"] for x in exact]),
        exact_byte_ceiling_hindsight_gain_bounds=[min(x["at_most_gate_body_bytes_possible_gain"][0] for x in exact),
            max(x["at_most_gate_body_bytes_possible_gain"][1] for x in exact)],
        exact_byte_ceiling_hindsight_gap_bounds=bounds([x["at_most_gate_body_bytes_hindsight_gap"] for x in exact]),
        sampling=mc,per_completion_exact=exact)

def costs_for(b,u,rows,route,tele,writer,write_ids):
    return dict(per_pass=u.total([tele[b.key(r)+(a,)] for r,a in zip(rows,route)]),
                upfront_writer=u.total([writer[b.key(rows[i])] for i in write_ids]))

def brief(x):
    if not x["complete"]:return x
    return {k:v for k,v in x.items() if k!="horizons"}|{"horizon_saving_ratios":{h:v["saving_ratio"] for h,v in x["horizons"].items()}}

def cost_comparison(b,u,rows,gate,direct,tele,writer):
    all_idx=list(range(len(rows)));forced=[i for i,a in enumerate(direct) if a=="S"]
    ga=costs_for(b,u,rows,gate,tele,writer,all_idx)
    da=costs_for(b,u,rows,direct,tele,writer,forced)
    # Already-written notes are a separate scenario, not an end-to-end claim.
    warm_g=costs_for(b,u,rows,gate,tele,writer,[])
    warm_d=costs_for(b,u,rows,direct,tele,writer,[])
    keys=("attempts","serialized_body_bytes","image_payload_bytes","prompt_eval_count_reported",
          "eval_count_reported","receipt_wall_seconds","server_total_duration_ns")
    return dict(candidate=ga,direct=da,
        cold_target_only={k:brief(u.comparison(ga,da,k)) for k in keys},
        warm_both_preexisting={k:brief(u.comparison(warm_g,warm_d,k)) for k in keys})

def component_sensitivity(rows,groups,gate_ids,gains):
    # Expected null contribution with fixed per-scenario inclusion probability.
    # This is not a refit or leave-one-component-out matching.
    chosen=set(gate_ids);by=defaultdict(list)
    for i,r in enumerate(rows):by[r["episode"]].append(i)
    prob={i:Fraction(k,len(ids)) for _,ids,k in groups for i in ids}
    vals=[]
    for w in gains:
        es={e:sum((Fraction(i in chosen)-prob.get(i,0))*w[i] for i in ids) for e,ids in by.items()}
        total=sum(es.values())
        vals.append(dict(positive=sum(v>0 for v in es.values()),negative=sum(v<0 for v in es.values()),
             zero=sum(v==0 for v in es.values()),delete_one_fixed_probability_gap_range=[float(min(total-v for v in es.values())),float(max(total-v for v in es.values()))]))
    return vals

def audit(root,b,u):
    fs,rd=u.read_tree(root/b.LOCK,B_LOCK)
    docs,s,rows,jobs,paths=b.make_lock(root,u)
    need(fs==docs and s["feature_route_sha256"]=="5a9c10aa1d575359f5344fc834c199f9453c0d26c248643f6e136671d1cb5cc9",
         "Step44B feature lock replay")
    bf,br=u.read_tree(root/b.OUT,B_RUN);old=br("summary.json")
    need(set(bf)=={"summary.json"} and old["script_sha256"]==B_SCRIPT and old["feature_lock_manifest_sha256"]==B_LOCK,
         "Step44B audit pin")
    scores,tele,totals=b.outcome_receipts(root,u,rows,jobs)
    old_results,n_unknown,n_world=b.evaluate(rows,paths,scores,tele)
    need(old_results==old["results"] and n_unknown==3 and n_world==8 and totals==old["unrestricted_correct_bounds"],
         "Step44B result replay")
    worlds=worlds_from(scores)
    # Reopen only pinned old writer artifacts for actual receipt accounting.
    writer,all_writer=writers(b,u,rows,jobs,{k:b.tree(root,u,k) for k in ("writer_lock","writer_run")})
    out={}
    for cap,pixel in b.COMPARISONS:
        name=str(cap)+pixel;gate=paths[name]
        direct=[pixel if b.group_ok(r,cap,pixel) else "S" for r in rows]
        groups=strata(rows,gate,direct,pixel)
        gi=[i for _,ids,_ in groups for i in ids if gate[i]=="S"]
        c=[r["costs"]["S"]["serialized_body_bytes"]-r["costs"][pixel]["serialized_body_bytes"] for r in rows]
        gain=[[w[b.key(r)+("S",)]-w[b.key(r)+(pixel,)] for r in rows] for w in worlds]
        diag=describe_null(groups,gi,c,gain,DRAWS,SEED+cap)
        def close(v,w):return all(abs(a-b)<1e-10 for a,b in zip(v,w))
        need(close(diag["exact_gate_minus_expected_bounds"],old_results[name]["candidate_minus_random_expected_correct_bounds"]),
             "Exact count-matched expectation replay")
        need(diag["gate_gain_bounds"]==old_results[name]["candidate_minus_direct_correct"],"Direct gap replay")
        cc=cost_comparison(b,u,rows,gate,direct,tele,writer)
        q=cc["cold_target_only"]["serialized_body_bytes"]
        need(q["candidate_per_pass"]==old_results[name]["onepass_evidence"]["body_bytes"] and
             q["control_per_pass"]==old_results[name]["direct_pixel_else_S"]["body_bytes"] and
             sum(c[i] for i in gi)==q["candidate_per_pass"]-q["control_per_pass"],"Serialized cost replay")
        out[name]=dict(cap_index=cap,pixel=pixel,exact_candidate_correct_bounds=old_results[name]["onepass_evidence"]["correct_bounds"],
             direct_correct_bounds=old_results[name]["direct_pixel_else_S"]["correct_bounds"],costs=cc,
             matched_policy_diagnostic=diag,component_fixed_probability_sensitivity=component_sensitivity(rows,groups,gi,gain))
    summary=dict(status="step44c_old_panel_onepass_cost_frontier_complete_no_inference",script_sha256=own(),
        source_step44b_feature_lock_manifest_sha256=B_LOCK,source_step44b_audit_manifest_sha256=B_RUN,
        source_manifests={k:v[1] for k,v in b.PINS.items()},
        step44b_exact_result_replay=True,components=38,questions=76,endpoint_attempts_replayed=228,
        writer_receipts_replayed=183,target_writer_receipts_used=76,target_writer_body_length_reconstructed_without_payload=True,
        old_full_writer=all_writer,exact_joint_completions=8,results=out,
        limitations=[
            "Same already-observed 38 components. Exact matched-policy fractions and conditional Monte Carlo are descriptive finite-panel comparisons, not population p-values.",
            "Matched random fixes voluntary S counts by scenario; the conditional subset uses no more query serialized body bytes than the candidate, not exactly equal bytes. Exact hindsight bounds use integer costs and are nondeployable.",
            "Shared unknown endpoint scores completed jointly; per-completion ranges are identification ranges, not confidence intervals.",
            "Cold cost: candidate must write all 76 known target notes; direct comparator writes only forced-S targets. This is an optimistic target-known accounting, not the original full 183-image or a deployable write pipeline. Full 183-image writer telemetry is separately reported.",
            "Writer request byte length is reconstructed from pinned renderer prompt/options and exact M endpoint payload length. Payload contents and request SHA are not regenerated; recorded intents/receipts and M hashes are checked.",
            "Repeated full-panel pass assumes the same requests recur with additive receipt costs, not live latency, runtime cache behavior, storage, or deployment generalization.",
            "Warm scenario excludes all initial writing, assuming notes already exist for both policies. No threshold tuning or Step43 artifacts used."],**FLAGS)
    h=u.seal(root/OUT,{"summary.json":enc(summary)})
    # Return complete audit in file; concise stdout, no private question values.
    console={k:v for k,v in summary.items() if k!="results"}
    console["results"]={}
    for n,r in out.items():
        cc=r["costs"]
        fields=("attempts","serialized_body_bytes","prompt_eval_count_reported","receipt_wall_seconds")
        console["results"][n]=dict(exact_candidate_correct_bounds=r["exact_candidate_correct_bounds"],
                direct_correct_bounds=r["direct_correct_bounds"],
                cold_target_only={k:cc["cold_target_only"][k] for k in fields},
                matched_policy_diagnostic={k:v for k,v in r["matched_policy_diagnostic"].items() if k!="per_completion_exact"},
                component_fixed_probability_sensitivity=r["component_fixed_probability_sensitivity"])
    return dict(console,audit_manifest_sha256=h)

def writer_fixture():
    # Check the exact old writer schema and writer-inclusive horizon accounting
    # on 183 synthetic receipts, 76 paired targets. No source data is loaded.
    b=load_b(Path(__file__).parent)
    p=Path(__file__).with_name("audit_step44a_cost_accounting.py");raw=p.read_bytes()
    need(sha(raw)==b.UTIL_SHA,"Self-test utility script pin")
    ns={"__name__":"synthetic44a","__file__":str(p)};exec(compile(raw,str(p),"exec"),ns)
    u=SimpleNamespace(**ns)
    plan=[];records={};notes={};wf={};rows=[];jobs={};tele={}
    for i in range(183):
        ep="E"+str(i//2);alias="I"+str(i%2);q="A" if i%2==0 else "B"
        note="Synthetic object";k=sha(enc(["step35_sketch_write_v1",ep,alias]));r=sha(enc(["body",i]));h=sha(enc(["M",i]))
        j=dict(episode=ep,alias=alias,group=k,request_sha256=r,image_sha256=h);plan.append(j)
        records[k]={"status":"stored","text":note};notes.setdefault(ep,{})[alias]=note
        intent=dict(cell=k,model=u.TAG,digest=u.DIGEST,request_sha256=r)
        z=dict(scoreable=True,status="generated",operational_compatible=True,candidate_answer=note,
               response_sha256=sha(enc(["response",i])),wall_seconds=2.0,
               telemetry=dict(operational_compatible=True,done_reason="stop",checks={"synthetic":True},
                 reported_model=dict(digest=u.DIGEST,context_length=32768,identity_matches=True),
                 output_sha256=sha(note.encode()),output_bytes=len(note.encode()),prompt_eval_count=100,
                 prompt_eval_cached_count=0,eval_count=5,total_duration_ns=2000000000))
        wf["write/intents/"+k+".json"]=intent;wf["write/receipts/"+k+".json"]=dict(intent=intent,result=z)
        if i<76:
            n=2000+i;rows.append(dict(episode=ep,q=q,alias=alias,costs={"M":{"image_bytes":n}}))
            jobs[ep,q,"M"]=dict(target_M_sha256=h,image_bytes=n)
            tele[ep,q,"S"]=u.receipt_metrics(z,400,0)
            tele[ep,q,"L"]=u.receipt_metrics(z,1000,450)
            tele[ep,q,"L"]["receipt_wall_seconds"]=3.0
    wp=dict(version="step35_sketch_write_v1",script_sha256=W_SCRIPT,prompt=PROMPT,
        per_description_byte_cap=512,write_cap=183,identity={"generator":{"tag":u.TAG,"digest":u.DIGEST}},jobs_sha256=sha(enc(plan)))
    ws=dict(stored_sketches=183,write_attempts=183)
    wf.update({"summary.json":ws,"authorization.json":{},"sketches_private.json":notes,"write_results_private.json":records})
    locks={"protocol.json":wp,"write_plan_private.json":plan}
    ds={"writer_lock":({},lambda n:locks[n]),"writer_run":(wf,lambda n:wf[n])}
    w,a=writers(b,u,rows,jobs,ds)
    need(len(w)==76 and a["attempts"]==183 and a["receipt_wall_seconds"]==366 and a["serialized_body_bytes"] is None,"Writer fixture coverage")
    g=["S"]*25+["L"]*51;d=["S"]*3+["L"]*73
    c=cost_comparison(b,u,rows,g,d,tele,w)
    z=c["cold_target_only"]["serialized_body_bytes"]
    need(z["candidate_writer_once"]==sum(writer_body_bytes(u.TAG,i+2000) for i in range(76)) and
         z["control_writer_once"]==sum(writer_body_bytes(u.TAG,i+2000) for i in range(3)) and
         z["candidate_per_pass"]==61000 and z["control_per_pass"]==74200,"Cold query/writer accounting")
    need(z["sustained_strict_saving_min_integer_passes"]==((z["candidate_writer_once"]-z["control_writer_once"])//13200+1),
         "Integer break-even calculation")
    need(c["cold_target_only"]["attempts"]["sustained_strict_saving_min_integer_passes"] is None,
         "No call-count saving with equal query count and extra writing")
    # Deliberately modify note binding to verify hard failure.
    records[plan[0]["group"]]["text"]="tampered"
    try:writers(b,u,rows,jobs,ds)
    except ValueError:pass
    else:raise ValueError("Tampered writer result accepted")

def selftest():
    for n in (1,2,3,4,5,6,7,96,1234):
        raw=bytes(i%256 for i in range(n))
        need(len(enc(writer_body("mock",base64.b64encode(raw).decode())))==writer_body_bytes("mock",n),"Exact Base64 length")
    groups=[("a",[0,1,2],2),("b",[3,4,5,6],1)]
    c=[-8,-2,-5,-1,-9,-3,-4];g=[1,-1,0,0,1,-1,1]
    w=[g,[1,-1,1,0,1,-1,1]];gate=[0,2,4]
    brute=[x+y for x in combinations(groups[0][1],2) for y in combinations(groups[1][1],1)]
    for v in w:
        exact=combined_dp(groups,v,c);ref={}
        for ids in brute:
            a=sum(v[i] for i in ids);b=sum(c[i] for i in ids)
            n,d=ref.get(a,(0,b));ref[a]=(n+1,min(d,b))
        need(exact==ref,"Exact brute subset/count/min byte")
    a=describe_null(groups,gate,c,w,10000,SEED)
    need(a==describe_null(groups,gate,c,w,10000,SEED),"Deterministic sampling")
    need(a["assignments"]==len(brute) and a["sampling"]["accepted_at_most_gate_body_bytes"]>0,"Conditional sample")
    cg=sum(c[i] for i in gate);eligible=[ids for ids in brute if sum(c[i] for i in ids)<=cg]
    for i,v in enumerate(w):
        best=max(sum(v[j] for j in ids) for ids in eligible)
        need(best==a["per_completion_exact"][i]["at_most_gate_body_bytes_possible_gain"][1],"Exact byte cap optimum")
    exact_mean=[sum(sum(v[i] for i in ids) for ids in eligible)/len(eligible) for v in w]
    est=a["sampling"]["conditional_expected_gain_bounds"]
    need(max(abs(x-y) for x,y in zip(est,[min(exact_mean),max(exact_mean)]))<0.1,"Conditional Monte Carlo check")
    writer_fixture()
    return dict(status="step44c_self_test_passed",synthetic_subsets=len(brute),
        synthetic_writer_receipts=183,synthetic_target_writer_receipts=76,writer_receipt_binding_and_cost_replay=True,integer_break_even=True,writer_tamper_rejected=True,
        exact_count_and_min_byte_dp=True,exact_byte_cap_optimum=True,deterministic_conditional_sampling=True,
        exact_base64_body_length=True,synthetic_joint_completions=len(w),**FLAGS)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","audit"))
    p.add_argument("--root",type=Path,default=Path.cwd());a=p.parse_args()
    if a.action=="self-test":out=selftest()
    else:
        need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
        root=a.root.resolve();b=load_b(root/"experiments/step33");u=b.utility(root)
        out=audit(root,b,u)
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
