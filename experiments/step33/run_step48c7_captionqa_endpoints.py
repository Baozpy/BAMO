#!/usr/bin/env python3
"""Step48C.7: execute the frozen paired CaptionQA endpoint schedule.

Local noncommercial research only. Exact replay before inference. Private
keys are decoded only after all physical attempts are finalized. No judge,
new sketch, retry, route change, replacement, or primary statistical analysis.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path("results/step33")
RUN=BASE/"captionqa_step48c7_endpoint_run_v1"
PARENT=Path("experiments/step33/prepare_step48c6_captionqa_route_lock.py")
PARENT_SHA="87b45ed0aafb4feaaaca5c511ca9cdc04a7cb56ecb77afce1b3e0451eb720354"
DEC="c6341fa58add3959a57acf3e249965946adb37cde4e6a5a88b1c7bda65548701"
RP="3b3f1503fc612c867fa76fb3e7619d90751d2da7705a46be406103a2535a872f"
KP="d85ea6ecd5bdabbdd0533e222dc320bacda5cbb2b56a606d3dd8d1c0d2263b74"
N=89; LOCKED=100; CAP=528
FORMATS=("2","4"); ARMS=("D","S","M"); LABELS="ABCD"
FLAGS=dict(judge_calls=0,new_sketch_writes=0,network_downloads=0,
    prior_endpoint_values_read=0,test_qa_read=0,new_source_qa_projection=False,
    original_results_changed=False,original_labels_changed=False,source_dataset_modified=False,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
    method_frozen_for_new_test=True,independent_replication=False,independent_human_gold=False,
    complete_prior_exposure_certified=False,official_evaluator_reproduced=False,prospective_evidence=False,
    calibration_authorized=False,risk_guarantee_claimed=False,context_truncation_certified=False,
    runtime_fit_verified=False,primary_evaluated=False,primary_positive_evidence=False,policy_analysis_authorized=False)


def need(ok,why):
    if not ok:raise ValueError(why)


def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())


def deps(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==PARENT_SHA,"Pinned C6 script mismatch")
    spec=importlib.util.spec_from_file_location("_captionqa48c7_parent",p)
    f=importlib.util.module_from_spec(spec);sys.modules[spec.name]=f;spec.loader.exec_module(f)
    m=f.deps(root)
    need(f.DEC==DEC and f.N==LOCKED and f.ELIGIBLE==N and 6*N==534 and
         m.d.MODEL["tag"]==m.a.TAG==m.old.TAG and m.d.MODEL["digest"]==m.a.GDIG==m.old.DIGEST,
         "Pinned endpoint identity and protocol")
    return f,m


def guard(root,execution=True):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    for p in (root/BASE).glob("captionqa_step48c7*"):
        need(p==root/RUN and p.is_dir() and not p.is_symlink(),"Unexpected C7 artifact")
    if execution:
        need(not any(any((root/BASE).glob("captionqa_step48c"+str(i)+"_*")) for i in (8,9)),
             "Later analysis artifacts exist; preserve completed run")


def check_shape(f,m,x,pr):
    need(set(x.routes)==set(FORMATS),"Two frozen formats")
    by={j["group"]:j for j in x.jobs}
    need(len(by)==len(x.jobs)==len(x.bodies) and set(by)==set(x.bodies),"Physical schedule coverage")
    seen=[];ids={};same={}
    for k in FORMATS:
        ids[k]={r["panel_id"] for r in x.routes[k]}
        need(len(ids[k])==len(x.routes[k]),"Unique panel members")
        for r in x.routes[k]:
            need(r["format"]==k and r["candidate"] in r["endpoints"] and r["direct"] in r["endpoints"] and
                 set(r["endpoints"])==({"D"}|({"S"} if r["S_feasible"] else set())|({"M"} if r["M_feasible"] else set())),
                 "Exact route and feasible arm schema")
            need(not {"answer","correct_label","key","correct_labels","answer_key"}&set(r),"Private key in route")
            ep=r["endpoints"];logical=r["logical_groups"]
            need(logical=={"D":ep["D"]["group"],"S":ep["S" if r["S_feasible"] else "D"]["group"],
                          "M":ep["M"]["group"] if r["M_feasible"] else None} and
                 r["S_aliased_to_D"]==(not r["S_feasible"]),"Exact S/D fallback identity")
            pair=(r["M_sha256"],r["domain"],r["S_feasible"],r["M_feasible"],r["direct"])
            need(same.get(r["panel_id"],pair)==pair,"Paired feasibility and image identity")
            same[r["panel_id"]]=pair
            for arm,e in ep.items():
                j=by[e["group"]];seen.append(j["group"])
                need(j["panel_id"]==r["panel_id"] and j["format"]==k and j["arm"]==arm and
                     j["domain"]==r["domain"] and j["M_sha256"]==r["M_sha256"] and
                     all(j[q]==v for q,v in e.items()) and
                     not {"answer","expected","correct_label","key","correct_labels","answer_key"}&set(j),
                     "Exact route-to-request join")
                f.verify_body(m,pr,j,x.bodies[j["group"]])
            need(len({v["display_sha256"] for v in ep.values()})==1,"Identical within-format displays")
    need(ids["2"]==ids["4"] and len(seen)==len(set(seen))==len(by) and set(seen)==set(by),
         "Complete paired job coverage without cross-format sharing")
    need(x.jobs==sorted(x.jobs,key=lambda j:(sha(enc(["captionqa-step48c6-order-v1",j["group"],j["request_sha256"]])),j["group"])),
         "Exact sealed endpoint order")


def replay_lock(root,f,m,dp,rp):
    guard(root,False)
    need((dp,rp)==(DEC,RP),"Exact actual C5/C6 manifest pins required")
    # C6 replay checks all members and private key hash as opaque bytes only.
    x=f.replay_lock(root,m,dp,rp);s=x.info
    need(s["status"]=="step48c6_captionqa_paired_routes_locked_authorization_pending" and
         s["script_sha256"]==PARENT_SHA and s["decision_key_member_sha256"]==KP and
         s["locked_components"]==LOCKED and s["complete_verified_pairs"]==s["eligible_questions_per_format"]==N and
         s["excluded_pairs"]==11 and s["dispositions"]==f.EXPECTED and s["by_domain"]==f.EXPECTED_DOMAIN and
         s["logical_arm_cells"]==534 and s["logical_S_D_alias_cells"]==6 and s["unavailable_M_cells"]==0 and
         s["physical_attempt_slots"]==s["generation_authorization_required"]==s["unique_request_body_hashes"]==CAP and
         s["judge_authorization_required"]==0 and s["maximum_generation_ceiling"]==534 and
         s["numpy_version"]=="1.26.4" and s["model_identity"]==m.d.MODEL and
         s["route_flips_2_to_4"]=={"M->M":63,"S->S":15,"M->S":3,"S->M":8} and
         s["combined_mc_allowance"]==0.02373285376673113 and
         s["preinference_sample_count_gate_met"] and s["all_preinference_gates_met"] and
         s["all_scheduled_requests_fit_logical_cap"] and s["private_answer_key_separate"] and
         s["answer_key_member_integrity_verified_without_decoding"] and s["option_permutation_invariant"] and
         s["per_query_routes_locked"] and s["endpoint_requests_locked"] and s["matched_null_locked_before_endpoint_outcomes"] and
         s["model_calls"]==s["endpoint_outcomes_read"]==s["answer_key_values_decoded"]==0 and
         not s["inference_authorized"] and not s["primary_evaluated"] and
         s["original_writer_attempts"]==100 and s["original_writer_query_body_bytes"]==6596492,
         "Exact actual pre-inference gate and receipt")
    for k,selected,accepted,ce,de,eps in (
         ("2",23,51441,4449533,5994357,0.010148790396518755),
         ("4",18,28713,4770091,5998415,0.013584063370212377)):
        z=s["by_format"][k];nu=x.nulls[k]
        need(z["eligible_questions"]==N and z["S_feasible"]==z["movable"]==86 and z["M_feasible"]==N and
             z["fixed"]==z["S_aliased_to_D"]==3 and z["candidate_routes"]=={"S":selected,"M":N-selected} and
             z["direct_routes"]=={"M":N} and z["physical_endpoint_slots"]==264 and
             z["accepted_conditional_draws"]==nu["accepted_draws"]==accepted and
             z["conditional_draw_gate_met"] and z["conditional_distribution_nondegenerate"] and
             nu["draws"]==100000 and nu["seed"]==f.SEEDS[k] and
             z["mc_allowance"]==nu["mc_allowance"]==eps and
             z["query_body_bytes_candidate"]==ce and z["query_body_bytes_direct"]==de,
             "Exact format-specific gate")
    need(len(x.jobs)==len(x.bodies)==CAP and len({j["request_sha256"] for j in x.jobs})==CAP and
         Counter((j["format"],j["arm"]) for j in x.jobs)=={
            (k,a):(86 if a=="S" else 89) for k in FORMATS for a in ARMS},
         "Exact physical arm counts")
    check_shape(f,m,x,m.c.protocol(m.d));return x


def auth(f,m,dp,rp,cap):
    return dict(decision_manifest_sha256=dp,route_lock_manifest_sha256=rp,route_lock_script_sha256=PARENT_SHA,
        script_sha256=own(),design_manifest_sha256=f.DP,write_lock_manifest_sha256=f.WL,write_run_manifest_sha256=f.WR,
        authorized_generation_attempt_slots=cap,authorized_judge_calls=0,new_sketch_writer_calls=0,
        model_identity=m.d.MODEL,local_noncommercial_research_confirmed=True,
        execution_scope="Exact sealed paired endpoints only. No retry, key edits, replacement, adaptive routing or primary analysis. Decode isolated key only after all attempts.")


def intent(m,j):
    return dict(cell=j["group"],model=m.d.MODEL["tag"],digest=m.d.MODEL["digest"],request_sha256=j["request_sha256"])


def expected_members(x):
    return {"authorization.json","summary.json","scores_private.json"}|{
        "generation/"+s+"/"+j["group"]+".json" for s in ("intents","receipts") for j in x.jobs}


def check_journal(out,x,m,resume):
    need(out.is_dir() and not out.is_symlink(),"Unsafe endpoint run")
    gen=out/"generation";need(not gen.is_symlink(),"Unsafe generation dir")
    for sub in ("intents","receipts"):
        d=gen/sub;need(not d.is_symlink(),"Unsafe journal directory");d.mkdir(parents=True,exist_ok=True)
        need(all(p.is_file() and not p.is_symlink() for p in d.iterdir()),"Unsafe journal entry")
    names=lambda sub:{p.name for p in (gen/sub).iterdir()}
    order=[j["group"]+".json" for j in x.jobs];existing=names("intents")
    need(len(order)==len(set(order)) and existing==set(order[:len(existing)]) and names("receipts")<=existing,
         "Strict intent prefix and no orphan receipt")
    need(resume or not existing,"Existing attempts require resume")
    holes=existing-names("receipts")
    need(not holes or holes=={order[len(existing)-1]},"Non-terminal missing receipt")
    for j in x.jobs[:len(existing)]:
        k=j["group"]+".json";i=m.a.read(gen/"intents"/k)
        need(i==intent(m,j),"Existing intent mismatch")
        if k not in holes:
            z=m.a.read(gen/"receipts"/k)
            need(set(z)=={"intent","result"} and z["intent"]==i,"Existing receipt binding")
            m.old.validate_result(z["result"])
    return existing,names,order


def execution_view(x):
    # No routes, null, score or key object is passed to execution.
    return SimpleNamespace(jobs=x.jobs,bodies=x.bodies)


def execute(f,m,pr,x,out,api,verify,resume,verbose=True):
    need(set(vars(x))=={"jobs","bodies"},"Execution object must be key/route/score free")
    existing,names,order=check_journal(out,x,m,resume)
    ident=dict(tag=m.d.MODEL["tag"],digest=m.d.MODEL["digest"]);rs={}
    for i,j in enumerate(x.jobs,1):
        k=j["group"];b=x.bodies[k];f.verify_body(m,pr,j,b)
        if k+".json" not in existing:verify()
        z=m.a.call_once(out,"generation",k,b,ident,api,
            lambda raw,ps,idn:m.a.parse_generation(raw,ps,idn,{"diag":m.diag}),resume,len(x.jobs))
        rs[k]=m.old.validate_result(z)
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(phase="generation",completed=i,total=len(x.jobs),
                       scoreable=sum(v["scoreable"] for v in rs.values()))),flush=True)
    need(names("intents")==names("receipts")==set(order),"Complete finalized attempt journal")
    return rs


def validate_keys(x,keys):
    ids={r["panel_id"] for r in x.routes["2"]}
    need(set(keys)==ids=={r["panel_id"] for r in x.routes["4"]} and all(
         isinstance(z,dict) and set(z)==set(FORMATS) and all(
         isinstance(z[k],str) and z[k] in tuple(LABELS[:int(k)]) for k in FORMATS) for z in keys.values()),
         "Exact isolated native key coverage")
    return keys


def load_keys(root,f,m,x,rs):
    # The first semantic key read in C7 occurs only after complete receipts.
    need(set(rs)=={j["group"] for j in x.jobs} and len(rs)==CAP,
         "Key decoding forbidden before every attempt is finalized")
    data=m.scout.read_seal(root/m.v.DEC,DEC,f.DEC_MEMBERS)
    raw=data["answer_keys_private.json"]
    need(sha(raw)==KP==x.info["decision_key_member_sha256"],"Isolated decision key digest")
    keys=validate_keys(x,json.loads(raw))
    return keys


def score(k,key,z):
    allowed=tuple(LABELS[:int(k)])
    need(k in FORMATS and key in allowed,"Native key and displayed format")
    if not z["scoreable"]:
        return dict(status=z["status"],interval=[0,1],answer=None,explicit_unknown=False)
    a=z["candidate_answer"].strip()
    if a in allowed:
        ok=a==key
        return dict(status="correct" if ok else "wrong",interval=[int(ok),int(ok)],answer=a,explicit_unknown=False)
    if a=="UNKNOWN":
        return dict(status="abstain",interval=[0,0],answer=a,explicit_unknown=True)
    # A C/D answer is malformed in the two-choice format, not a valid wrong option.
    return dict(status="malformed",interval=[0,1],answer=None,explicit_unknown=False)


def telemetry(rows):
    result={}
    for name in ("prompt_eval_count","prompt_eval_cached_count","conservative_prompt_count_upper","eval_count","total_duration_ns"):
        values=[z.get("telemetry",{}).get(name) for z in rows if z["scoreable"]]
        vals=[v for v in values if type(v) is int and v>=0]
        result[name]=dict(observed=len(vals),sum=sum(vals),maximum=max(vals) if vals else None)
    vals=[z["wall_seconds"] for z in rows if type(z.get("wall_seconds")) in (int,float) and
          math.isfinite(z["wall_seconds"]) and z["wall_seconds"]>=0]
    result["wall_seconds"]=dict(observed=len(vals),sum=sum(vals),maximum=max(vals) if vals else None)
    return result


def counts(rows):
    n=len(rows);lo=sum(z["interval"][0] for z in rows);hi=sum(z["interval"][1] for z in rows)
    return dict(questions=n,correct_bounds=[lo,hi],accuracy_bounds=[lo/n,hi/n] if n else None,
                status_counts=dict(Counter(z["status"] for z in rows)),exact_UNKNOWN=sum(z["explicit_unknown"] for z in rows))


def report(f,m,x,rs,keys,dp,rp):
    validate_keys(x,keys);need(set(rs)=={j["group"] for j in x.jobs},"Complete receipt results")
    scores={}
    for j in x.jobs:
        z=m.old.validate_result(rs[j["group"]]);sc=score(j["format"],keys[j["panel_id"]][j["format"]],z)
        need(sc["interval"] in ([0,1],[0,0],[1,1]),"Exact score bounds")
        scores[j["group"]]=dict(j,**sc)
    endpoints={};logical={};logical_rows=[]
    for k in FORMATS:
        endpoints[k]={};logical[k]={}
        for arm in ARMS:
            ss=[z for z in scores.values() if z["format"]==k and z["arm"]==arm]
            endpoints[k][arm]=dict(**counts(ss),physical_serialized_body_bytes=sum(z["serialized_body_bytes"] for z in ss),
                 logical_memory_bytes=sum(z["memory_bytes"] for z in ss),image_payload_bytes=sum(z["image_bytes"] for z in ss),
                 prompt_bytes=sum(z["prompt_bytes"] for z in ss),telemetry=telemetry([rs[z["group"]] for z in ss]))
            # Logical S includes D fallback by pointer to the exact same group.
            # No new score/attempt and no independent uncertainty for that alias.
            groups=[r["logical_groups"][arm] for r in x.routes[k]]
            zz=[scores[g] for g in groups if g is not None]
            logical_rows.extend(zz)
            logical[k][arm]=dict(**counts(zz),missing_infeasible_cells=groups.count(None),
                aliased_D_cells=sum(z["arm"]=="D" for z in zz) if arm=="S" else 0,
                logical_serialized_body_bytes=sum(z["serialized_body_bytes"] for z in zz))
    s=x.info
    return dict(status="step48c7_captionqa_paired_endpoints_complete_primary_analysis_pending",
        script_sha256=own(),route_lock_script_sha256=PARENT_SHA,decision_manifest_sha256=dp,route_lock_manifest_sha256=rp,
        design_manifest_sha256=f.DP,write_lock_manifest_sha256=f.WL,write_run_manifest_sha256=f.WR,
        decision_key_member_sha256=s["decision_key_member_sha256"],locked_components=s["locked_components"],
        complete_verified_pairs=len(keys),excluded_pairs=s["excluded_pairs"],eligible_questions_per_format=len(keys),
        dispositions=s["dispositions"],by_domain=s["by_domain"],logical_arm_cells=sum(len(rr)*3 for rr in x.routes.values()),
        logical_S_D_alias_cells=sum(r["S_aliased_to_D"] for rr in x.routes.values() for r in rr),
        unavailable_M_cells=sum(not r["M_feasible"] for rr in x.routes.values() for r in rr),
        physical_requests=len(rs),generation_attempt_slots=len(rs),authorized_generation_attempt_slots=len(x.jobs),
        model_calls=len(rs),endpoint_result_records_scored=len(scores),logical_endpoint_cells_scored=len(logical_rows),
        scoreable_generation_receipts=sum(z["scoreable"] for z in rs.values()),
        interrupted_without_receipt=sum(z["status"]=="interrupted" for z in rs.values()),
        physical_generation_status_counts=dict(Counter(z["status"] for z in rs.values())),
        physical_scoring_status_counts=dict(Counter(z["status"] for z in scores.values())),
        logical_scoring_status_counts=dict(Counter(z["status"] for z in logical_rows)),
        interval_counts=dict(correct=sum(z["interval"]==[1,1] for z in scores.values()),
            incorrect=sum(z["interval"]==[0,0] for z in scores.values()),uncertain=sum(z["interval"]==[0,1] for z in scores.values())),
        logical_interval_counts=dict(correct=sum(z["interval"]==[1,1] for z in logical_rows),
            incorrect=sum(z["interval"]==[0,0] for z in logical_rows),uncertain=sum(z["interval"]==[0,1] for z in logical_rows)),
        endpoints=endpoints,logical_endpoints=logical,
        conditional_draws_accepted={k:x.nulls[k]["accepted_draws"] for k in FORMATS},
        combined_mc_allowance=s["combined_mc_allowance"],all_preinference_gates_met=s["all_preinference_gates_met"],
        all_scheduled_requests_fit_logical_cap=True,private_answer_key_separate=True,
        per_query_routes_locked=True,endpoint_requests_locked=True,matched_null_locked_before_endpoint_outcomes=True,
        private_answer_keys_decoded_after_all_attempts=True,answer_key_values_decoded=2*len(keys),
        inference_authorized=True,endpoint_inference_authorized=True,evaluation_authorized=True,
        endpoint_inference_executed=True,endpoint_outcomes_collected=True,
        scope="Frozen CaptionQA 89 paired verified images. Descriptive feasible-arm and logical-fallback scores only. No policy comparison, primary H evaluation, human gold, or official benchmark accuracy claim.",
        attempt_count_contract="A durable intent consumes an authorized slot even if transport failed or delivery ambiguous. Not necessarily number of successful local HTTP POSTs.",
        scoring_contract="Exact stripped displayed letter (A/B for 2; A/B/C/D for 4) vs original isolated key. Exact UNKNOWN incorrect; malformed/out-of-format or operational failures [0,1]. No retry. Aliases reference same physical group.",
        telemetry_scope="Telemetry only from operationally scoreable receipts, observed time where available. Not policy runtime or context truncation certification.",
        **FLAGS),scores


def run(root,f,m,dp,rp,cap,resume,confirm):
    need((dp,rp)==(DEC,RP) and cap==CAP and confirm,
         "Explicit 528 attempt authorization, exact decision/route pins and local noncommercial research confirmation required")
    guard(root);out=root/RUN;g=root/BASE/".step48c7_endpoint_guard"
    need(not g.is_symlink(),"Unsafe run guard")
    with g.open("a+b") as gf:
        fcntl.flock(gf,fcntl.LOCK_EX|fcntl.LOCK_NB);guard(root)
        need(not out.is_symlink() and not (out/"manifest.json").exists(),"Sealed run exists; use replay")
        authorization=auth(f,m,dp,rp,cap)
        if resume:
            need(out.is_dir() and (out/"authorization.json").is_file() and not (out/"authorization.json").is_symlink() and
                 m.a.read(out/"authorization.json")==authorization and not any(p.is_symlink() for p in out.rglob("*")),
                 "Resume authorization mismatch or unsafe run directory")
        else:
            need(not out.exists(),"Incomplete run exists; use resume, never start again")
        print(json.dumps(dict(phase="offline_lock_replay",expected_attempt_slots=cap)),flush=True)
        x=replay_lock(root,f,m,dp,rp);pr=m.c.protocol(m.d)
        print(json.dumps(dict(phase="offline_lock_replayed",unique_requests=len(x.jobs),
             conditional_draws={k:x.nulls[k]["accepted_draws"] for k in FORMATS},
             private_key_values_decoded=0,model_calls=0)),flush=True)
        api,verify=m.old.api_for(m);verify()
        if not resume:
            out.mkdir(mode=0o700);m.a.journal(out/"authorization.json",authorization)
        need({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}<=expected_members(x),
             "Unexpected run members")
        if (out/"scores_private.json").exists() or (out/"summary.json").exists():
            # A crash after score writing may resume sealing only, never new POSTs.
            expected={j["group"]+".json" for j in x.jobs}
            need(all({p.name for p in (out/"generation"/sub).iterdir()}==expected
                     for sub in ("intents","receipts")),"Preexisting scores require complete finalized journal")
        try:rs=execute(f,m,pr,execution_view(x),out,api,verify,resume)
        except m.a.Paused:
            used=len(list((out/"generation/intents").glob("*.json")))
            need(0<used<=cap,"Attempt cap")
            return dict(status="step48c7_paused_attempt_consumed",route_lock_manifest_sha256=rp,
                attempt_slots_consumed=used,remaining_attempt_slots=cap-used,model_calls=used,resume_only=True,
                private_key_values_decoded=0,inference_authorized=True,endpoint_inference_authorized=True,
                evaluation_authorized=True,**FLAGS)
        verify()
        # No further model call is permitted after opening keys.
        keys=load_keys(root,f,m,x,rs)
        s,scores=report(f,m,x,rs,keys,dp,rp)
        m.a.save_equal(out/"scores_private.json",scores);m.a.save_equal(out/"summary.json",s)
        need(not any(p.is_symlink() for p in out.rglob("*")) and
             {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==expected_members(x),"Run member coverage")
        return dict(s,run_manifest_sha256=m.a.seal(out))


def replay_receipts(f,m,pr,x,data,r,authorization):
    need(set(data)==expected_members(x) and r("authorization.json")==authorization,
         "Pinned authorization and exact journal coverage")
    rs={}
    for j in x.jobs:
        g=j["group"];f.verify_body(m,pr,j,x.bodies[g]);i=r("generation/intents/"+g+".json");z=r("generation/receipts/"+g+".json")
        need(set(z)=={"intent","result"} and i==z["intent"]==intent(m,j),"Sealed receipt binding")
        rs[g]=m.old.validate_result(z["result"])
    return rs


def replay_run(root,f,m,dp,rp,runpin):
    x=replay_lock(root,f,m,dp,rp);pr=m.c.protocol(m.d)
    data,r=m.old.tree_reader(root/RUN,runpin)
    rs=replay_receipts(f,m,pr,x,data,r,auth(f,m,dp,rp,CAP))
    keys=load_keys(root,f,m,x,rs)
    summary,scores=report(f,m,x,rs,keys,dp,rp)
    need(summary==r("summary.json") and scores==r("scores_private.json"),"Exact saved scores/summary replay")
    return summary,scores,x,rs


def synthetic(f,m,n,missing):
    panel={};notes={};payloads={};keys={}
    for i in range(n):
        p=f"P{i+1:03d}";img=b"\xff\xd8"+str(i).encode()+b"\xff\xd9";h=sha(img)
        q="Which object is visible? "+str(i)
        ds={"2":{"question":q,"options":{"A":"red cube","B":"blue sphere"}},
            "4":{"question":q,"options":{"A":"green triangle","B":"red cube","C":"blue sphere","D":"orange star"}}}
        panel[p]=dict(panel_id=p,domain="natural" if i%2 else "document",
                      component_sha256=sha(p.encode()),M_sha256=h,displays=ds)
        payloads[h]=img
        if i not in missing:notes[h]="red cube"
        keys[p]={"2":"A","4":"B"}
    pr=m.c.protocol(m.d);x=f.schedule(m,pr,panel,notes,payloads);check_shape(f,m,x,pr)
    x.info=dict(locked_components=n+1,excluded_pairs=1,dispositions={"eligible":n,"verifier_neither":1},
                by_domain={},decision_key_member_sha256=sha(enc(keys)),combined_mc_allowance=.01,
                all_preinference_gates_met=False)
    x.nulls={k:{"accepted_draws":10000} for k in FORMATS}
    return x,keys,pr


def selftest(f,m):
    x,keys,pr=synthetic(f,m,3,{2})
    need(len(x.jobs)==16,"Synthetic 18 logical / 16 physical")
    for k in FORMATS:
        valid=LABELS[:int(k)]
        for a in valid:
            need(score(k,a,dict(scoreable=True,candidate_answer=" "+a+"\n"))["interval"]==[1,1],"Exact displayed answer")
        need(score(k,"A",dict(scoreable=True,candidate_answer="UNKNOWN"))["interval"]==[0,0],"Exact abstention")
        for a in ("unknown","A.","answer A","A B",""):
            need(score(k,"A",dict(scoreable=True,candidate_answer=a))["interval"]==[0,1],"Malformed stays unknown")
    need(score("2","A",dict(scoreable=True,candidate_answer="C"))["interval"]==[0,1] and
         score("4","A",dict(scoreable=True,candidate_answer="C"))["interval"]==[0,0],"Format-specific malformed")
    tag=m.d.MODEL["tag"];digest=m.d.MODEL["digest"];calls=[]
    body_hashes={j["request_sha256"] for j in x.jobs}
    def api(path,body):
        if path=="/api/ps":return dict(models=[dict(name=tag,digest=digest,context_length=32768)])
        h=sha(enc(body));need(path=="/api/chat" and h in body_hashes and h not in calls,"Mock exact body and no retry")
        calls.append(h);i=len(calls)
        if i==3:raise TimeoutError("mock")
        values=(" A ","UNKNOWN","A","Answer: A","C","D","A","B")
        return dict(model=tag,done=True,done_reason="length" if i==6 else "stop",prompt_eval_count=130,
                    eval_count=1,message=dict(content=values[(i-1)%len(values)]),total_duration=5000)
    with TemporaryDirectory() as td:
        out=Path(td);au=auth(f,m,DEC,RP,len(x.jobs));m.a.journal(out/"authorization.json",au)
        try:execute(f,m,pr,execution_view(x),out,api,lambda:None,False,False)
        except m.a.Paused:need(len(calls)==3,"Transport failure consumes attempt")
        else:raise ValueError("Expected pause")
        j=x.jobs[3];m.a.journal(out/"generation/intents"/(j["group"]+".json"),intent(m,j))
        rs=execute(f,m,pr,execution_view(x),out,api,lambda:None,True,False)
        need(len(rs)==16 and len(calls)==15 and rs==execute(f,m,pr,execution_view(x),out,api,lambda:None,True,False),
             "Exact no retry across failed and interrupted attempts")
        need(rs[x.jobs[2]["group"]]["status"]=="failed" and rs[x.jobs[3]["group"]]["status"]=="interrupted",
             "Failure and interruption retained")
        summary,scores=report(f,m,x,rs,keys,DEC,RP)
        need(summary["logical_arm_cells"]==18 and summary["logical_endpoint_cells_scored"]==18 and
             summary["logical_S_D_alias_cells"]==2 and summary["interval_counts"]["uncertain"]>=3 and
             summary["physical_generation_status_counts"]["context_flagged"]==1,"Logical aliases and uncertainty")
        for k in FORMATS:
            alias=[r for r in x.routes[k] if r["S_aliased_to_D"]][0]
            need(alias["logical_groups"]["S"]==alias["logical_groups"]["D"],"Shared unknown cancellation identity")
        m.a.save_equal(out/"summary.json",summary);m.a.save_equal(out/"scores_private.json",scores)
        pin=m.a.seal(out);data,r=m.old.tree_reader(out,pin)
        need(replay_receipts(f,m,pr,x,data,r,au)==rs and report(f,m,x,rs,keys,DEC,RP)==(summary,scores),
             "Exact journal and score replay")
    try:execute(f,m,pr,SimpleNamespace(jobs=x.jobs,bodies=x.bodies,keys=keys),Path("/not-used"),api,lambda:None,False,False)
    except ValueError:pass
    else:raise ValueError("Private key reached execution")
    try:load_keys(Path("/not-used"),f,m,x,{})
    except ValueError:pass
    else:raise ValueError("Key read before completed attempts")
    full,full_keys,_=synthetic(f,m,N,{4,57,88});validate_keys(full,full_keys)
    need(len(full.jobs)==CAP and len(full.bodies)==CAP and sum(len(rr)*3 for rr in full.routes.values())==534,
         "Full synthetic actual-sized schedule")
    return dict(status="step48c7_captionqa_endpoints_self_test_passed",synthetic_pairs=N,
        synthetic_logical_arm_cells=534,synthetic_physical_slots=CAP,synthetic_S_D_alias_cells=6,
        actual_pinned_dependencies=True,exact_format_specific_scoring=True,explicit_UNKNOWN_incorrect=True,
        malformed_operational_bounds=True,key_free_execution=True,private_keys_after_attempts_only=True,
        strict_no_retry=True,shared_unknown_alias_identity=True,mock_attempt_slots=16,mocked_chat_posts=len(calls),
        receipt_replay=True,model_calls=0,inference_authorized=False,endpoint_inference_authorized=False,
        evaluation_authorized=False,**FLAGS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","run","resume","replay"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--decision-manifest");p.add_argument("--route-lock-manifest");p.add_argument("--run-manifest")
    p.add_argument("--authorize-generation-calls",type=int,default=0)
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();root=a.root.resolve();f,m=deps(root)
    if a.action=="self-test":
        need(a.authorize_generation_calls==0,"No inference in self-test");z=selftest(f,m)
    elif a.action=="replay":
        need(a.authorize_generation_calls==0 and a.confirm_local_noncommercial_research,"No inference in offline replay")
        s,_,_,_=replay_run(root,f,m,a.decision_manifest,a.route_lock_manifest,a.run_manifest)
        z=dict(s,status="step48c7_captionqa_endpoint_run_offline_replay_verified",run_manifest_sha256=a.run_manifest,
               original_generation_attempt_slots=s["generation_attempt_slots"],model_calls=0,inference_authorized=False,
               endpoint_inference_authorized=False,evaluation_authorized=False,offline_replay=True)
    else:
        z=run(root,f,m,a.decision_manifest,a.route_lock_manifest,a.authorize_generation_calls,a.action=="resume",a.confirm_local_noncommercial_research)
    print(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":main()
