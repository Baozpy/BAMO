#!/usr/bin/env python3
"""Step47G: execute the exact sealed native MemEye D/S/M endpoint schedule.

No adaptive routing, retry, new note, judge, or policy comparison. The native
keys are kept outside the key-free execution object; score only after all
attempts. Step47F lock must replay byte for byte before any local inference.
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
RUN=BASE/"memeye_step47g_endpoint_run_v1"
PARENT=Path("experiments/step33/prepare_step47f_memeye_endpoint_lock.py")
PARENT_SHA="69fa115c7b0e9a9a2ddd393c4aa6d4d7f40c716b264720553d6175b90bc23c04"
DP="8dc89b5713339e44dacd52e2f966a487c2367c5477d58d13a94ae13d5cadbfa8"
MP="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
LP="9d70a5736c7c9a9a6453fad62050ab104f25b9172fbc4a396d0de038a7ed3319"
RP="be2233634534d4e02c5d14cb121a16bf6e905c16df46773c86453e1f6d772da5"
EP="5338ebf423d63dff8441df4b3f506dbd2f17c816d99a9b919a899c51827aa095"
N=98; LOCKED=99; CAP=294
ARMS=("D","S","M");LABELS=("A","B","C","D")
FLAGS=dict(judge_calls=0,new_sketch_writes=0,network_downloads=0,
    old_endpoint_outcomes_read=0,original_results_changed=False,original_labels_changed=False,
    independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,prospective_evidence=False,calibration_authorized=False,
    risk_guarantee_claimed=False,context_truncation_certified=False,runtime_fit_verified=False,
    primary_evaluated=False,primary_positive_evidence=False,policy_analysis_authorized=False)

def need(c,msg):
    if not c:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(z):return hashlib.sha256(z).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def deps(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==PARENT_SHA,"Pinned Step47F script mismatch")
    s=importlib.util.spec_from_file_location("_memeye47g_parent",p)
    f=importlib.util.module_from_spec(s);sys.modules[s.name]=f;s.loader.exec_module(f)
    m=f.deps(root)
    need((f.DP,f.MP,f.LP,f.RP)==(DP,MP,LP,RP) and f.N==LOCKED and f.MAX==297
         and m.w.a.GDIG==m.w.old.DIGEST==m.d.MODEL["digest"],"Pinned previous protocol")
    return f,m

def guard(root,execution=True):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    for p in (root/BASE).glob("memeye_step47g*"):
        need(p==root/RUN and p.is_dir() and not p.is_symlink(),"Unexpected Step47G path")
    if execution:
        need(not any((root/BASE).glob("memeye_step47[h-z]*")) and
             not any((root/BASE).glob("memeye_step48*")),"Later artifacts exist; preserve completed run")
    
def check_shape(f,m,x):
    qids={r["query_id"] for r in x.routes}
    need(len(qids)==len(x.routes) and set(x.keys)==qids and all(z in LABELS for z in x.keys.values()),
         "Separate native key coverage")
    by={j["group"]:j for j in x.jobs}
    need(len(by)==len(x.jobs)==len(x.bodies) and set(by)==set(x.bodies),"Physical schedule coverage")
    seen=[]
    for r in x.routes:
        need("correct_label" not in r and "answer" not in r and
             r["candidate"] in r["endpoints"] and r["direct"] in r["endpoints"],"Route schema")
        need(set(r["endpoints"])==({"D"}|({"S"} if r["S_feasible"] else set())|
                                  ({"M"} if r["M_feasible"] else set())),"Feasible arm coverage")
        for arm,z in r["endpoints"].items():
            g=z["group"];j=by[g];seen.append(g)
            need(j["query_id"]==r["query_id"] and j["scenario"]==r["scenario"] and
                 j["session_group"]==r["session_group"] and j["target_M_sha256"]==r["target_M_sha256"] and
                 j["arm"]==arm and all(j[k]==v for k,v in z.items()),
                 "Exact route-to-job join")
            need(not ({"answer","expected","correct_label","key"}&set(j)),"Private key isolation")
            f.verify_body(m,j,x.bodies[g])
    need(len(seen)==len(set(seen))==len(by) and set(seen)==set(by),"All jobs linked exactly once")
    need(x.jobs==sorted(x.jobs,key=lambda j:(sha(enc(["step47f-order-v1",j["group"],j["request_sha256"]])),j["group"])),
         "Sealed execution order")

def replay_lock(root,f,m,dp,mp,lp,rp,ep):
    guard(root,False)
    need((dp,mp,lp,rp,ep)==(DP,MP,LP,RP,EP),"Exact Step47D/E/F manifest chain required")
    x=f.replay_lock(root,m,dp,mp,lp,rp,ep);s=x.info
    need(s["status"]=="step47f_memeye_native_endpoints_locked_authorization_pending" and
         s["script_sha256"]==PARENT_SHA and s["locked_questions"]==LOCKED and s["eligible_questions"]==N and
         s["excluded_questions"]==1 and s["binding_dispositions"]=={"eligible":98,"unresolved_or_ambiguous_nested_key":1} and
         s["eligible_target_M_groups"]==80 and s["eligible_scenario_session_groups"]==49 and
         s["native_answer_keys_bound"]==N and s["native_selected_option_object_index_zero_based"]==0 and
         s["top_level_exact_text_agreements"]==0 and s["top_level_no_exact_option_text_match"]==N and
         s["D_feasible_questions"]==s["S_feasible_questions"]==s["M_feasible_questions"]==N and
         s["movable_queries"]==N and s["fixed_queries"]==0 and
         s["candidate_routes"]=={"M":88,"S":10} and s["direct_routes"]=={"M":98} and
         s["empty_distinctive_movable_queries"]==13 and
         s["conditional_null_draws"]==100000 and s["conditional_null_seed"]==2026121805 and
         s["accepted_conditional_draws"]==x.null["accepted_draws"]==89885 and
         s["mc_allowance"]==x.null["mc_allowance"]==0.005773084146969654 and
         s["conditional_draw_gate_met"] is True and s["preinference_sample_count_gate_met"] is True and
         s["query_body_bytes_candidate"]==6435434 and s["query_body_bytes_direct"]==7045970 and
         s["original_all_target_writer_attempts"]==81 and s["original_all_target_writer_body_bytes"]==5514081 and
         s["candidate_distinct_notes_used"]==10 and s["direct_cold_required_writer_attempts"]==0 and
         s["generation_logical_slots"]==s["physical_attempt_slots"]==s["unique_request_body_hashes"]==
              s["generation_authorization_required"]==CAP and s["judge_authorization_required"]==0 and
         s["all_scheduled_requests_fit_logical_cap"] is True and s["private_answer_key_separate"] is True and
         s["matched_null_locked_before_endpoint_outcomes"] is True and s["inference_authorized"] is False and
         s["primary_evaluated"] is False and s["model_calls"]==0 and
         s["unselected_qa_semantic_values_decoded"]==s["unselected_option_object_values_decoded"]==0,
         "Exact actual Step47F pre-inference receipt")
    need(len(x.jobs)==len(x.bodies)==CAP and len(x.routes)==N and Counter(j["arm"] for j in x.jobs)=={a:N for a in ARMS}
         and len({j["request_sha256"] for j in x.jobs})==CAP and all(r["movable"] for r in x.routes),
         "Exact actual 294-slot schedule")
    check_shape(f,m,x);return x

def auth(dp,mp,lp,rp,ep,cap):
    return dict(design_manifest_sha256=dp,media_manifest_sha256=mp,write_lock_manifest_sha256=lp,
        write_run_manifest_sha256=rp,endpoint_lock_manifest_sha256=ep,endpoint_lock_script_sha256=PARENT_SHA,
        script_sha256=own(),authorized_generation_attempt_slots=cap,authorized_judge_calls=0,
        new_sketch_writer_calls=0,execution_scope="Exact sealed endpoint schedule only. No adaptive support, retry, native label edits or statistical policy comparison.")

def intent(m,j):
    return dict(cell=j["group"],model=m.d.MODEL["tag"],digest=m.d.MODEL["digest"],request_sha256=j["request_sha256"])

def expected_members(x):
    return {"authorization.json","summary.json","scores_private.json"}|{
        "generation/"+s+"/"+j["group"]+".json" for s in ("intents","receipts") for j in x.jobs}

def check_journal(out,x,m,resume):
    need(out.is_dir() and not out.is_symlink(),"Unsafe endpoint run")
    gen=out/"generation";need(not gen.is_symlink(),"Unsafe generation directory")
    for sub in ("intents","receipts"):
        d=gen/sub;need(not d.is_symlink(),"Unsafe generation journal")
        d.mkdir(parents=True,exist_ok=True)
        need(all(p.is_file() and not p.is_symlink() for p in d.iterdir()),"Unsafe journal member")
    names=lambda sub:{p.name for p in (gen/sub).iterdir()}
    order=[j["group"]+".json" for j in x.jobs];existing=names("intents")
    need(len(order)==len(set(order)) and existing==set(order[:len(existing)]) and names("receipts")<=existing,
         "Strict attempt prefix and no orphan receipts")
    need(resume or not existing,"Existing attempts require resume")
    # Only the final intent may lack its receipt: no subsequent POST could be
    # reached on a crash. Validate every existing receipt before any new call.
    holes=existing-names("receipts")
    need(not holes or holes=={order[len(existing)-1]},"Non-terminal missing receipt")
    for j in x.jobs[:len(existing)]:
        k=j["group"]+".json";i=m.w.a.read(gen/"intents"/k)
        need(i==intent(m,j),"Existing intent mismatch")
        if k not in holes:
            z=m.w.a.read(gen/"receipts"/k)
            need(set(z)=={"intent","result"} and z["intent"]==i,"Existing receipt binding")
            m.w.old.validate_result(z["result"])
    return existing,names,order

def execute(f,m,x,out,api,verify,resume,verbose=True):
    need(set(vars(x))=={"jobs","bodies"},"Execution object cannot carry private keys, routes or scores")
    existing,names,order=check_journal(out,x,m,resume)
    a=m.w.a;ident=dict(tag=m.d.MODEL["tag"],digest=m.d.MODEL["digest"]);rs={}
    for i,j in enumerate(x.jobs,1):
        k=j["group"];body=x.bodies[k];f.verify_body(m,j,body)
        if k+".json" not in existing:verify()
        z=a.call_once(out,"generation",k,body,ident,api,
            lambda raw,ps,ident:a.parse_generation(raw,ps,ident,{"diag":m.w.diag}),resume,len(x.jobs))
        rs[k]=m.w.old.validate_result(z)
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(phase="generation",completed=i,total=len(x.jobs),
                  scoreable=sum(v["scoreable"] for v in rs.values()))),flush=True)
    need(names("intents")==names("receipts")==set(order),"Complete generation journal")
    return rs

def score(key,z):
    need(key in LABELS,"Native scoring key")
    if not z["scoreable"]:
        return dict(status=z["status"],interval=[0,1],answer=None,explicit_unknown=False)
    a=z["candidate_answer"].strip()
    if a in LABELS:
        ok=a==key
        return dict(status="correct" if ok else "wrong",interval=[int(ok),int(ok)],answer=a,explicit_unknown=False)
    if a=="UNKNOWN":
        return dict(status="abstain",interval=[0,0],answer=a,explicit_unknown=True)
    return dict(status="malformed",interval=[0,1],answer=None,explicit_unknown=False)

def telemetry_totals(rows):
    result={}
    fields=("prompt_eval_count","prompt_eval_cached_count","conservative_prompt_count_upper","eval_count","total_duration_ns")
    for name in fields:
        v=[z.get("telemetry",{}).get(name) for z in rows if z["scoreable"]]
        vals=[x for x in v if type(x) is int and x>=0]
        result[name]=dict(observed=len(vals),sum=sum(vals),maximum=max(vals) if vals else None)
    ws=[z.get("wall_seconds") for z in rows]
    vals=[x for x in ws if type(x) in (float,int) and math.isfinite(x) and x>=0]
    result["wall_seconds"]=dict(observed=len(vals),sum=sum(vals),maximum=max(vals) if vals else None)
    return result

def report(f,m,x,rs,dp,mp,lp,rp,ep):
    need(set(rs)=={j["group"] for j in x.jobs},"Complete receipt results")
    scores={}
    for j in x.jobs:
        z=m.w.old.validate_result(rs[j["group"]]);sc=score(x.keys[j["query_id"]],z)
        need(sc["interval"] in ([0,1],[0,0],[1,1]),"Score interval")
        scores[j["group"]]=dict(j,**sc)
    arms={}
    for arm in ARMS:
        ss=[s for s in scores.values() if s["arm"]==arm];n=len(ss)
        if not n:continue
        lo,hi=[sum(z["interval"][i] for z in ss) for i in (0,1)]
        arms[arm]=dict(questions=n,correct_bounds=[lo,hi],accuracy_bounds=[lo/n,hi/n],
            status_counts=dict(Counter(z["status"] for z in ss)),exact_UNKNOWN=sum(z["explicit_unknown"] for z in ss),
            logical_memory_bytes=sum(z["memory_bytes"] for z in ss),
            logical_serialized_body_bytes=sum(z["serialized_body_bytes"] for z in ss),
            image_payload_bytes=sum(z["image_bytes"] for z in ss),prompt_bytes=sum(z["prompt_bytes"] for z in ss),
            telemetry=telemetry_totals([rs[z["group"]] for z in ss]))
    s=x.info
    return dict(status="step47g_memeye_endpoints_complete_transfer_analysis_pending",
        script_sha256=own(),endpoint_lock_script_sha256=PARENT_SHA,design_manifest_sha256=dp,
        media_manifest_sha256=mp,write_lock_manifest_sha256=lp,write_run_manifest_sha256=rp,endpoint_lock_manifest_sha256=ep,
        locked_questions=s["locked_questions"],eligible_questions=len(x.routes),excluded_questions=s["excluded_questions"],
        binding_dispositions=s["binding_dispositions"],eligible_target_M_groups=s["eligible_target_M_groups"],
        eligible_scenario_session_groups=s["eligible_scenario_session_groups"],
        native_selected_option_object_index_zero_based=s["native_selected_option_object_index_zero_based"],
        top_level_exact_text_agreements=s["top_level_exact_text_agreements"],
        top_level_no_exact_option_text_match=s["top_level_no_exact_option_text_match"],
        logical_slots=len(x.jobs),physical_requests=len(rs),generation_attempt_slots=len(rs),
        authorized_generation_attempt_slots=len(x.jobs),model_calls=len(rs),
        endpoint_result_records_scored=len(scores),scoreable_generation_receipts=sum(z["scoreable"] for z in rs.values()),
        interrupted_without_receipt=sum(z["status"]=="interrupted" for z in rs.values()),
        physical_generation_status_counts=dict(Counter(z["status"] for z in rs.values())),
        logical_scoring_status_counts=dict(Counter(z["status"] for z in scores.values())),
        interval_counts=dict(correct=sum(z["interval"]==[1,1] for z in scores.values()),
            incorrect=sum(z["interval"]==[0,0] for z in scores.values()),uncertain=sum(z["interval"]==[0,1] for z in scores.values())),
        endpoints=arms,all_scheduled_requests_fit_logical_cap=True,private_answer_key_separate=True,
        per_query_routes_locked=True,endpoint_requests_locked=True,matched_null_locked_before_endpoint_outcomes=True,
        accepted_conditional_draws=x.null["accepted_draws"],mc_allowance=x.null["mc_allowance"],
        conditional_draw_gate_met=s["conditional_draw_gate_met"],preinference_sample_count_gate_met=s["preinference_sample_count_gate_met"],
        selective_native_lock_replay=True,question_text_values_redecoded=s["question_text_values_decoded"],
        option_text_values_redecoded=s["option_text_values_decoded"],nested_answer_values_redecoded=s["nested_answer_values_decoded"],
        top_level_answer_values_redecoded=s["top_level_answer_values_decoded"],
        unique_clue_round_text_values_redecoded=s["unique_clue_round_text_values_decoded"],
        unselected_qa_semantic_values_decoded=0,unselected_option_object_values_decoded=0,
        inference_authorized=True,endpoint_inference_authorized=True,evaluation_authorized=True,
        endpoint_inference_executed=True,endpoint_outcomes_collected=True,
        scope="Native first-object known-target four-choice diagnostic only. Per-arm scores are descriptive, not official MemEye or candidate-vs-matched-random policy results. No semantic key adjudication or statistical policy analysis.",
        attempt_count_contract="Durable intents consume attempt slots, including failed or receipt-missing. Not necessarily exact successful HTTP POST count.",
        scoring_contract="Exact stripped A/B/C/D versus isolated key. Exact UNKNOWN incorrect. Other answers or operational failures [0,1]. No retry or label edits.",
        telemetry_scope="Token telemetry only for operationally scoreable receipts; time totals only where reported. Observed receipt timing, not policy runtime or live latency.",
        **FLAGS),scores

def execution_view(x):return SimpleNamespace(jobs=x.jobs,bodies=x.bodies)

def run(root,f,m,dp,mp,lp,rp,ep,cap,resume):
    need((dp,mp,lp,rp,ep)==(DP,MP,LP,RP,EP) and cap==CAP,"Explicit authorization of exactly 294 attempt slots required")
    guard(root);out=root/RUN;g=root/BASE/".step47g_endpoint_guard"
    need(not g.is_symlink(),"Unsafe run guard")
    with g.open("a+b") as gf:
        fcntl.flock(gf,fcntl.LOCK_EX|fcntl.LOCK_NB);guard(root)
        need(not out.is_symlink() and not (out/"manifest.json").exists(),"Sealed run exists; use replay")
        a=m.w.a;authorization=auth(dp,mp,lp,rp,ep,cap)
        if resume:
            need(out.is_dir() and (out/"authorization.json").is_file() and not (out/"authorization.json").is_symlink()
                 and a.read(out/"authorization.json")==authorization,"Resume authorization mismatch")
            need(not any(p.is_symlink() for p in out.rglob("*")),"Unsafe incomplete run")
        else:need(not out.exists(),"Incomplete run exists: use resume, never start again")
        print(json.dumps(dict(phase="offline_lock_replay",expected_attempt_slots=cap)),flush=True)
        x=replay_lock(root,f,m,dp,mp,lp,rp,ep)
        print(json.dumps(dict(phase="offline_lock_replayed",unique_requests=len(x.jobs),
            conditional_draws=x.null["accepted_draws"],model_calls=0)),flush=True)
        api,verify=m.w.old.api_for(m.w);verify()
        if not resume:
            out.mkdir(mode=0o700);a.journal(out/"authorization.json",authorization)
        # Keep keys out of the execution view. Scoring happens once all
        # finalized attempts are collected, never inside the execution loop.
        view=execution_view(x)
        # Refuse unrelated files before any new POST on an incomplete run.
        need({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}<=expected_members(x),
             "Unexpected incomplete run members")
        try:rs=execute(f,m,view,out,api,verify,resume)
        except a.Paused:
            used=len(list((out/"generation/intents").glob("*.json")))
            need(0<used<=cap,"Attempt cap")
            return dict(status="step47g_paused_attempt_consumed",endpoint_lock_manifest_sha256=ep,
                attempt_slots_consumed=used,remaining_attempt_slots=cap-used,model_calls=used,resume_only=True,
                inference_authorized=True,endpoint_inference_authorized=True,evaluation_authorized=True,**FLAGS)
        verify();s,scores=report(f,m,x,rs,dp,mp,lp,rp,ep)
        a.save_equal(out/"scores_private.json",scores);a.save_equal(out/"summary.json",s)
        need(not any(p.is_symlink() for p in out.rglob("*")) and
            {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==expected_members(x),"Run member coverage")
        return dict(s,run_manifest_sha256=a.seal(out))

def replay_receipts(f,m,x,data,r,authorization):
    need(set(data)==expected_members(x) and r("authorization.json")==authorization,
         "Pinned authorization and exact journal coverage")
    rs={}
    for j in x.jobs:
        g=j["group"];f.verify_body(m,j,x.bodies[g])
        i=r("generation/intents/"+g+".json");z=r("generation/receipts/"+g+".json")
        need(set(z)=={"intent","result"} and i==z["intent"]==intent(m,j),"Exact sealed receipt binding")
        rs[g]=m.w.old.validate_result(z["result"])
    return rs

def replay_run(root,f,m,dp,mp,lp,rp,ep,runpin):
    x=replay_lock(root,f,m,dp,mp,lp,rp,ep)
    data,r=m.w.old.tree_reader(root/RUN,runpin)
    rs=replay_receipts(f,m,x,data,r,auth(dp,mp,lp,rp,ep,CAP))
    s,sc=report(f,m,x,rs,dp,mp,lp,rp,ep)
    need(s==r("summary.json") and sc==r("scores_private.json"),"Exact score and summary replay")
    return s,sc,x,rs

def selftest(f,m):
    # Actual parent renderer, original local generation parser and journal;
    # mock responses only. Use multiple labels, abstain, malformed, context
    # flag, one transport failure and one durable interrupted intent.
    public=dict(question="What shape is visible?",options=dict(A="red cube",B="blue sphere",C="orange star",D="green triangle"),
         history=[dict(role="user",content="Inspect this image.",image_ids=["I0"]),dict(role="assistant",content="Okay.",image_ids=[])])
    panel={};keys={}
    for i in range(4):
        q=str(i);pic=b"\xff\xd8"+str(i).encode()
        panel[q]=dict(query_id=q,scenario="s",session_group="h",target_M_sha256=sha(pic),
                      public=dict(public,question=public["question"]+f" [{i}]"),note="blue sphere",M=pic);keys[q]="ABCD"[i]
    x=f.schedule(m,panel);x.keys=keys;check_shape(f,m,x)
    x.null=dict(accepted_draws=100000,mc_allowance=math.sqrt(math.log(400)/200000))
    x.info=dict(locked_questions=5,excluded_questions=1,binding_dispositions={"eligible":4,"unresolved_or_ambiguous_nested_key":1},
        eligible_target_M_groups=4,eligible_scenario_session_groups=1,native_selected_option_object_index_zero_based=0,
        top_level_exact_text_agreements=0,top_level_no_exact_option_text_match=4,
        conditional_draw_gate_met=True,preinference_sample_count_gate_met=False,question_text_values_decoded=5,
        option_text_values_decoded=20,nested_answer_values_decoded=5,top_level_answer_values_decoded=5,unique_clue_round_text_values_decoded=8)
    a=m.w.a;tag=m.d.MODEL["tag"];digest=m.d.MODEL["digest"];calls=[]
    responses=[" C ","D","UNKNOWN","Answer: A","B","A","C","D","B","A","D"]
    body_hashes=[j["request_sha256"] for j in x.jobs]
    def api(path,body):
        if path=="/api/ps":return dict(models=[dict(name=tag,digest=digest,context_length=32768)])
        need(path=="/api/chat" and sha(enc(body)) not in calls and sha(enc(body)) in body_hashes,"Mock no retry or altered request")
        calls.append(sha(enc(body)));i=len(calls)
        if i==3:raise TimeoutError("mock")
        return dict(model=tag,done=True,done_reason="length" if i==6 else "stop",prompt_eval_count=130,
                    eval_count=1,message=dict(content=responses[i-1]),total_duration=5000)
    with TemporaryDirectory() as td:
        out=Path(td);au=auth(DP,MP,LP,RP,EP,len(x.jobs));a.journal(out/"authorization.json",au)
        try:execute(f,m,execution_view(x),out,api,lambda:None,False,False)
        except a.Paused:need(len(calls)==3,"Mock error consumes slot")
        else:raise AssertionError("Expected pause")
        j=x.jobs[3];a.journal(out/"generation/intents"/(j["group"]+".json"),intent(m,j))
        rs=execute(f,m,execution_view(x),out,api,lambda:None,True,False)
        need(len(rs)==12 and len(calls)==11 and rs==execute(f,m,execution_view(x),out,api,lambda:None,True,False),
             "Strict no retry across failure and missing receipt")
        need(rs[x.jobs[2]["group"]]["status"]=="failed" and rs[x.jobs[3]["group"]]["status"]=="interrupted",
             "Failure and interruption preserved")
        s,sc=report(f,m,x,rs,DP,MP,LP,RP,EP)
        need(sum(s["interval_counts"].values())==12 and s["interval_counts"]["uncertain"]>=3 and
             s["physical_generation_status_counts"]["context_flagged"]==1 and s["excluded_questions"]==1,
             "Context and unknown bounds")
        a.save_equal(out/"summary.json",s);a.save_equal(out/"scores_private.json",sc)
        pin=a.seal(out);data,r=m.w.old.tree_reader(out,pin)
        need(replay_receipts(f,m,x,data,r,au)==rs and report(f,m,x,rs,DP,MP,LP,RP,EP)==(s,sc),"Replay all receipts and scores")
        changed=dict(rs);z=changed[x.jobs[0]["group"]]
        need(score("C",z)["interval"]==[1,1] and score("A",z)["interval"]==[0,0],"Correct C, wrong A")
    # Strict output contract independent of mock sequence.
    for k in LABELS:
        need(score(k,dict(scoreable=True,candidate_answer=" "+k+"\n"))["interval"]==[1,1],"Exact A/B/C/D")
    need(score("A",dict(scoreable=True,candidate_answer="UNKNOWN"))["interval"]==[0,0] and
         all(score("A",dict(scoreable=True,candidate_answer=v))["interval"]==[0,1] for v in ("unknown","A.","","A B")),
         "Exact UNKNOWN and malformed")
    # Whole actual scheduled size on synthetic content.
    full={}
    for i in range(N):
        q=str(i);pic=b"\xff\xd8"+str(i).encode()
        full[q]=dict(query_id=q,scenario=str(i%5),session_group=str(i%49),target_M_sha256=sha(pic),
            public=dict(public,question=public["question"]+f" [{i}]"),note="blue sphere",M=pic)
    y=f.schedule(m,full);y.keys={q:"B" for q in full};check_shape(f,m,y)
    need(len(y.jobs)==CAP and len(y.bodies)==CAP,"Exact synthetic 294-attempt panel")
    try:execute(f,m,x,Path("/nonexistent"),api,lambda:None,False,False)
    except ValueError:pass
    else:raise AssertionError("Private keys reached execution")
    return dict(status="step47g_memeye_endpoints_self_test_passed",synthetic_queries=N,synthetic_endpoint_slots=CAP,
        actual_pinned_renderer=True,exact_native_four_choice_scoring=True,explicit_UNKNOWN_incorrect=True,
        malformed_and_operational_unknown_bounds=True,key_free_execution=True,strict_no_retry=True,
        mock_attempt_slots=12,mocked_chat_posts=len(calls),receipt_replay=True,model_calls=0,
        inference_authorized=False,endpoint_inference_authorized=False,evaluation_authorized=False,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","run","resume","replay"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    for n in ("design","media","write-lock","write-run","endpoint-lock","run"):p.add_argument("--"+n+"-manifest")
    p.add_argument("--authorize-generation-calls",type=int,default=0)
    a=p.parse_args();root=a.root.resolve();f,m=deps(root)
    pins=(a.design_manifest,a.media_manifest,a.write_lock_manifest,a.write_run_manifest,a.endpoint_lock_manifest)
    if a.action=="self-test":
        need(a.authorize_generation_calls==0,"Self-test does not authorize any inference")
        z=selftest(f,m)
    elif a.action=="replay":
        need(a.authorize_generation_calls==0,"Replay authorizes no inference")
        s,sc,x,rs=replay_run(root,f,m,*pins,a.run_manifest)
        z=dict(s,status="step47g_memeye_endpoint_run_offline_replay_verified",run_manifest_sha256=a.run_manifest,
            original_generation_attempt_slots=s["generation_attempt_slots"],model_calls=0,inference_authorized=False,
            endpoint_inference_authorized=False,evaluation_authorized=False,offline_replay=True)
    else:z=run(root,f,m,*pins,a.authorize_generation_calls,a.action=="resume")
    print(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
