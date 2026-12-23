#!/usr/bin/env python3
"""Step47E: freeze native object adapter and query-blind MemEye sketch writing.
Consumes only Step47D metadata and verified M JPEGs. No native QA JSON is opened.
Reuses the pinned Step35 writer and Step45B strict no-retry receipt machinery.
"""
import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path("results/step33")
DESIGN=BASE/"memeye_step47d_transfer_design_v1"
MEDIA=BASE/"memeye_step47d_target_media_v1"
LOCK=BASE/"memeye_step47e_sketch_write_lock_v1"
RUN=BASE/"memeye_step47e_sketch_write_run_v1"
DESIGN_PIN="8dc89b5713339e44dacd52e2f966a487c2367c5477d58d13a94ae13d5cadbfa8"
MEDIA_PIN="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
PINS={
 "d":("experiments/step33/prepare_step47d_memeye_transfer_design.py","8e69dc0e7b50b16991d3196a88092135ca6906fc8ff6d2a8876ad0a9cff4b5f8"),
 "old":("experiments/step33/run_step45b_onepass_sketch_write.py","b48e62bbe7249c7b374cab55d27cf39fda9b0f3a7af3b9a0b7e13c44c0954cb8"),
 "w":("experiments/step33/run_step35_semantic_sketch_pilot.py","721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8"),
 "a":("experiments/step33/run_step33_development_acquisition.py","1df7859555175ebd797808d2b1288c23a67ed1a9714f059a97ddcc732fd9bc86"),
 "diag":("experiments/step31/prepare_step31_context_diagnostics.py","b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006"),
}
N=81;Q=99
SCENARIOS={"Home_Renovation_Interior_Design":39,"Cartoon_Entertainment_Companion":29,
           "Multi-Scene_Visual_Case_Archive_Assistant":25,"Social_Chat_Memory_Test":5,"Brand_Memory_Test":1}
TAG="qwen3.5:27b";DIGEST="7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
REV="f139f89d08bf0f66986153b5ff010cac24ba383d"
LABELS=("A","B","C","D")
SHAPE={k:"string" for k in (*LABELS,"answer")}
FLAGS=dict(native_source_json_files_opened=0,question_text_values_decoded=0,
 option_text_values_decoded=0,answer_key_values_decoded=0,history_text_values_decoded=0,
 prior_endpoint_outcomes_read=0,network_downloads=0,judge_calls=0,
 endpoint_model_calls=0,endpoint_inference_authorized=False,evaluation_authorized=False,
 method_protocol_frozen=True,option_schema_adapter_frozen=True,
 native_answer_keys_verified=False,original_results_changed=False,
 independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
 official_evaluator_reproduced=False,prospective_evidence=False,calibration_authorized=False,
 risk_guarantee_claimed=False,context_truncation_certified=False,runtime_fit_verified=False)

def need(x,msg):
    if not x:raise ValueError(msg)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def valid_hash(x):return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def deps(root):
    mods={}
    for k,(rel,pin) in PINS.items():
        p=root/rel
        need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned dependency mismatch: "+rel)
        spec=importlib.util.spec_from_file_location("_memeye47e_"+k,p)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);mods[k]=mod
    m=SimpleNamespace(**mods)
    need(m.a.TAG==m.old.TAG==TAG and m.a.GDIG==m.old.DIGEST==DIGEST and
         m.d.MODEL["tag"]==TAG and m.d.MODEL["digest"]==DIGEST and
         m.d.MODEL["ollama_version"]==m.old.VERSION and m.d.MODEL["options"]==m.old.OPTIONS and
         m.w.PROMPT==m.d.WRITER_PROMPT and m.w.HEADER==m.d.NOTE_HEADER and m.w.LIMIT==512,
         "Pinned original writer identity")
    return m

def adapter_protocol():
    return dict(version="step47e_native_first_option_object_v1",
      justification="Step47D observed exactly four objects each with A/B/C/D/answer string fields in all 371 items. Freeze object index 0 by source array position before any semantic values or outcomes are decoded. No assumption that objects 1-3 are equivalent or harder/easier. Not official evaluator reproduction.",
      option_object_index_zero_based=0, expected_array_length=4, expected_selected_keys=list(LABELS)+["answer"],
      labels=list(LABELS),
      display="Preserve the original question and selected A/B/C/D strings verbatim, presented in A,B,C,D order. Do not use any unselected object for a replacement, paraphrase, permutation, or scoring.",
      key="Selected object's answer is authoritative for this diagnostic. Resolve exact stripped A/B/C/D label or exact stripped match to one unique displayed option. Interpret both forms together; if more than one label possible, reject. No case folding, fuzzy matching, inferred answer, or key rewriting.",
      top_level_answer="Not an evaluation prompt field or route input. For consistency audit only, if the top-level answer exactly matches one displayed option text after strip and contradicts the resolved nested label, exclude this query as a key conflict before any endpoint inference. Unmatched top-level free-text references are reported, not interpreted or judged; no claim that they semantically agree.",
      context="Exactly clue round user text then assistant text, original strings verbatim, target image alias I0. Ignore every other field and round, including auxiliary arrays. Empty user or assistant strings allowed; require both are strings.",
      exclusions="Reject blank question, malformed first object, empty or duplicate stripped options, unresolved/nonunique nested answer mapping, exact inconsistent top-level match, missing user/assistant strings. Keep each excluded query in the frozen 99-question denominator for missing-outcome sensitivity. Never inspect alternatives to rescue exclusion.",
      isolation="Pass only question, selected display strings and clue-round user/assistant text with I0 to endpoint construction; answer keys separate, route uses only sketch and display strings. Verify route and body invariance under correct-key changes for otherwise valid items. No semantic input is loaded during Step47E.",
      no_model_calls_in_adapter_definition=True)

class BindingError(ValueError):
    pass

def bind_first_object(question, options, top_answer, user, assistant):
    """Future semantic adapter. NOT called on real source by Step47E.
    Return display/context and isolated key separately. No source paths in display.
    """
    def accept(v,code):
        if not v:raise BindingError(code)
    accept(isinstance(question,str) and question.strip(),"invalid_question")
    accept(isinstance(user,str) and isinstance(assistant,str),"invalid_clue_text")
    accept(isinstance(options,list) and len(options)==4,"invalid_options_array")
    obj=options[0]
    accept(isinstance(obj,dict) and set(obj)==set(SHAPE) and
           all(isinstance(v,str) for v in obj.values()),"invalid_first_object")
    display={k:obj[k] for k in LABELS}
    vals={k:v.strip() for k,v in display.items()}
    accept(all(vals.values()) and len(set(vals.values()))==4,"duplicate_or_empty_option")
    raw=obj["answer"].strip()
    hits={k for k,v in vals.items() if v==raw}
    if raw in LABELS:hits.add(raw)
    accept(len(hits)==1,"unresolved_or_ambiguous_nested_key")
    label=next(iter(hits))
    accept(isinstance(top_answer,str),"invalid_top_level_answer_type")
    th=[k for k,v in vals.items() if v==top_answer.strip()]
    accept(not th or th==[label],"exact_top_level_answer_conflict")
    public=dict(question=question,options=display,history=[dict(role="user",content=user,image_ids=["I0"]),
              dict(role="assistant",content=assistant,image_ids=[])])
    private=dict(correct_label=label,top_level_exact_text_agreement=bool(th))
    return public,private

def require_shapes(s):
    for k,n in (("all_native_object_schema_shapes",371),("candidate_native_object_schema_shapes",99)):
        table=s[k]
        need(len(table)==1 and list(table.values())==[n] and json.loads(next(iter(table)))==[SHAPE]*4,
             "Native option object schema changed")
    rs=s["candidate_clue_round_schema_shapes"]
    need(sum(rs.values())==Q and all(json.loads(k).get("user")==json.loads(k).get("assistant")=="string"
         for k in rs),"Native clue text schema changed")

def schedule(m,queries,files,fp,data):
    need(len(queries)==Q and len({q["query_id"] for q in queries})==Q and
         dict(Counter(q["scenario"] for q in queries))==SCENARIOS and
         len({(q["scenario"],q["target_session_id_sha256"]) for q in queries})==49,
         "Locked question cohort")
    paths={e["path"]:e for e in files}
    need(len(paths)==len(files)==N and set(paths)==set(fp)=={q["target_path"] for q in queries},
         "Exact media path coverage")
    need(all(q["media_status"]=="eligible" for q in queries),"Unexpected excluded query")
    byhash={};counts=Counter()
    for p,f in fp.items():
        need(f["status"]=="eligible" and f["overlap_keys"]==[] and
             all(valid_hash(f[k]) for k in ("raw_sha256","rgb_sha256","M_sha256")) and
             f["bytes"]==paths[p]["size_bytes"] and f["raw_sha256"]==paths[p]["lfs_sha256"],
             "Verified raw media binding")
        name="M_private/"+f["M_sha256"]+".jpg";raw=data[name]
        need(len(raw)==f["M_bytes"] and sha(raw)==f["M_sha256"] and raw[:2]==b"\xff\xd8","M payload binding")
        need(f["M_sha256"] not in byhash,"Unexpected duplicate M in real panel")
        byhash[f["M_sha256"]]=raw
    for q in queries:counts[fp[q["target_path"]]["M_sha256"]]+=1
    need(set(counts)==set(byhash) and sum(x>1 for x in counts.values())==15 and max(counts.values())==4,
         "Repeated image cohort")
    jobs=[];bodies={}
    # Build the body from only M bytes; do not include scenario, path,
    # question identity, query count, or choice/key metadata in the body.
    for h,raw in sorted(byhash.items()):
        body=m.w.write_body(m.a,raw);k=sha(enc(body));group=sha(enc(["step47e-image-note-v1",h]))
        j=dict(group=group,M_sha256=h,M_bytes=len(raw),request_sha256=k,
               serialized_body_bytes=len(enc(body)),linked_questions=counts[h])
        m.old.verify_body(m,body,j);jobs.append(j);bodies[group]=body
    jobs.sort(key=lambda j:(sha(enc(["step47e-order-v1",j["request_sha256"]])),j["request_sha256"]))
    need(len(jobs)==len(bodies)==len({j["request_sha256"] for j in jobs})==N,"Writer physical count")
    return jobs,bodies

def load_inputs(root,m,dp,mp):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need(dp==DESIGN_PIN and mp==MEDIA_PIN,"Exact Step47D design and media pins required")
    d,dr=m.old.tree_reader(root/DESIGN,dp);media,mr=m.old.tree_reader(root/MEDIA,mp)
    need(set(d)=={"summary.json","protocol.json","questions_metadata_private.json","target_files_private.json"},
         "Design member scope")
    s=dr("summary.json");pr=dr("protocol.json");t=mr("summary.json")
    need(s["status"]=="step47d_memeye_transfer_design_locked_media_pending" and
         s["script_sha256"]==PINS["d"][1] and s["revision"]==REV and s["locked_questions"]==Q and
         s["target_files"]==N and s["scenario_session_groups"]==49 and s["method_protocol_frozen"] is True and
         s["option_schema_adapter_pending"] is True and pr==m.d.sealed_protocol(None) and
         s["media_expected_verified_bytes"]==65752854 and s["by_scenario"]==SCENARIOS,
         "Design receipt")
    require_shapes(s)
    need(t["status"]=="step47d_memeye_target_media_complete_writer_lock_pending" and
         t["design_manifest_sha256"]==dp and t["script_sha256"]==PINS["d"][1] and
         t["source_revision"]==REV and t["locked_questions"]==t["eligible_questions"]==Q and
         t["target_files"]==t["distinct_eligible_M_payloads"]==t["writer_authorization_upper"]==N and
         t["M_unique_payload_bytes"]==4104067 and t["verified_raw_payload_bytes"]==65752854 and
         t["file_integrity_modes"]=={"LFS_SHA256":N} and t["exact_known_media_overlap_checked"] is True and
         t["media_path_status_counts"]=={"eligible":N} and t["question_media_status_counts"]=={"eligible":Q} and
         t["prior_hash_scope_counts"]=={"raw":15485,"rgb":15398,"M":1885} and
         t["eligible_by_scenario"]==SCENARIOS and t["model_calls"]==0 and
         t["question_text_values_decoded"]==t["answer_key_values_decoded"]==t["option_text_values_decoded"]==0,
         "Media receipt")
    queries=mr("query_media_dispositions_private.json");q0=dr("questions_metadata_private.json")
    need([{k:v for k,v in q.items() if k!="media_status"} for q in queries]==q0,"Exact query metadata replay")
    fp=mr("media_fingerprints_private.json");files=dr("target_files_private.json")
    need(set(media)=={"summary.json","media_fingerprints_private.json","query_media_dispositions_private.json"}|
          {"M_private/"+v["M_sha256"]+".jpg" for v in fp.values()},"Media member scope")
    need(sum(f["bytes"] for f in fp.values())==65752854 and sum(f["M_bytes"] for f in fp.values())==4104067,
         "Real raw and M bytes")
    return queries,files,fp,media

def prepare(root,m,dp,mp):
    q,f,fp,data=load_inputs(root,m,dp,mp);jobs,bodies=schedule(m,q,f,fp,data)
    proto=dict(version="step47e_query_blind_write_v1",design_manifest_sha256=dp,media_manifest_sha256=mp,
        script_sha256=own(),source_scripts={p:h for p,h in PINS.values()},identity=m.d.MODEL,
        writer=m.d.sealed_protocol(None)["writer"],native_adapter=adapter_protocol(),
        writer_job_sha256=sha(enc(jobs)),maximum_write_attempts=N,maximum_later_endpoint_attempts=3*Q,
        attempt_rule="Durable intent before local chat. Failed or receipt-missing attempt consumes one slot. No retry, no note repair, no replacement.",
        **FLAGS)
    info=dict(status="step47e_memeye_sketch_write_locked_authorization_pending",
        design_manifest_sha256=dp,media_manifest_sha256=mp,script_sha256=own(),
        locked_questions=Q,unique_target_M_payloads=N,unique_writer_requests=N,write_authorization_required=N,
        M_payload_bytes=sum(j["M_bytes"] for j in jobs),writer_serialized_body_bytes=sum(j["serialized_body_bytes"] for j in jobs),
        selected_option_object_index_zero_based=0,writer_native_semantic_isolation=True,
        maximum_later_endpoint_attempts=3*Q,model_calls=0,new_sketch_writes=0,write_authorized=False,
        **FLAGS)
    return SimpleNamespace(jobs=jobs,bodies=bodies,info=info,files={
        "protocol.json":proto,"jobs_private.json":jobs,"summary.json":info})

def later(root):
    return any((root/BASE).glob("memeye_step47[f-z]*")) or any((root/BASE).glob("memeye_step48*"))

def lock(root,m,dp,mp):
    need(not (root/RUN).exists() and not later(root),"Writer already started or later stage exists")
    x=prepare(root,m,dp,mp);h=m.old.seal_lock(root/LOCK,x.files)
    return dict(x.info,write_lock_manifest_sha256=h)

def check_lock(root,m,dp,mp,lp):
    d,r=m.old.tree_reader(root/LOCK,lp);x=prepare(root,m,dp,mp)
    need(set(d)==set(x.files) and all(r(k)==v for k,v in x.files.items()),"Exact write lock replay mismatch")
    return x

def report(m,x,rs,dp,mp,lp):
    need(set(rs)=={j["group"] for j in x.jobs},"Incomplete writer receipts")
    rec={};notes={};blocks=[];sizes=[]
    for j in x.jobs:
        h=j["M_sha256"];z=m.w.sketch_result(m.old.validate_result(rs[j["group"]]))
        status=z["status"];txt=z["text"];size=block=0
        need(status in ("stored","empty","over_byte_cap","failed","interrupted","context_flagged"),"Writer status")
        if status=="stored":
            size=len(txt.encode());need(0<size<=m.w.LIMIT,"Note byte cap")
            b=m.w.block({"I0":txt});need(b==m.w.HEADER+enc({"I0":txt}).decode(),"Original note rendering")
            block=len(b.encode());notes[h]=txt;blocks.append(block);sizes.append(size)
        else:need(txt is None,"Failed note retained")
        rec[h]=dict(M_sha256=h,group=j["group"],status=status,text=txt,
                    note_text_bytes=size,note_block_bytes=block,linked_questions=j["linked_questions"])
    kept=len(notes);total=len(x.jobs)
    covered=sum(rec[h]["linked_questions"] for h in notes);question_total=sum(j["linked_questions"] for j in x.jobs)
    summary=dict(status="step47e_memeye_sketch_write_complete_native_binding_pending",
        script_sha256=own(),design_manifest_sha256=dp,media_manifest_sha256=mp,write_lock_manifest_sha256=lp,
        locked_questions=question_total,unique_target_M_payloads=total,write_attempts=total,
        stored_sketches=kept,question_targets_with_stored_sketch=covered,
        question_targets_missing_sketch=question_total-covered,
        write_status_counts=dict(Counter(v["status"] for v in rec.values())),
        generation_status_counts=dict(Counter(v["status"] for v in rs.values())),
        stored_note_text_bytes_total=sum(sizes),stored_single_note_block_bytes_total=sum(blocks),
        mean_single_note_block_bytes=sum(blocks)/kept if kept else None,
        writer_request_M_payload_bytes=sum(j["M_bytes"] for j in x.jobs),
        writer_request_serialized_body_bytes=sum(j["serialized_body_bytes"] for j in x.jobs),
        interrupted_without_receipt=sum(v["status"]=="interrupted" for v in rs.values()),
        model_calls=total,new_sketch_writes=total,write_authorized=True,
        note_failures_preserved_without_replacement=True,selected_option_object_index_zero_based=0,
        attempt_count_contract="Durable intent slots, including failed/interrupted, not necessarily actual chat POST count.",
        future_note_feasibility="Actual clue-round text and final memory-budget fit assessed only after frozen writer. Missing notes fall back to D according to Step47D.",
        **FLAGS)
    return summary,rec,notes

def authorization(dp,mp,lp,cap):
    return dict(design_manifest_sha256=dp,media_manifest_sha256=mp,write_lock_manifest_sha256=lp,
                script_sha256=own(),authorized_write_calls=cap,authorized_judge_calls=0)

def expected_members(x):
    return {"authorization.json","write_results_private.json","sketches_private.json","summary.json"}|{
       "write/"+s+"/"+j["group"]+".json" for j in x.jobs for s in ("intents","receipts")}

def run(root,m,dp,mp,lp,cap,resume):
    need(dp==DESIGN_PIN and mp==MEDIA_PIN and valid_hash(lp) and cap==N,"Exact 81 attempt authorization required")
    x=check_lock(root,m,dp,mp,lp);a=authorization(dp,mp,lp,cap);out=root/RUN
    guard=root/BASE/".step47e_writer_guard";need(not guard.is_symlink(),"Unsafe guard")
    with guard.open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not out.is_symlink() and not (out/"manifest.json").exists() and not later(root),
             "Preserve sealed writer and later stage")
        api,verify=m.old.api_for(m)
        if resume:
            need(out.is_dir() and not (out/"authorization.json").is_symlink() and
                 m.a.read(out/"authorization.json")==a,"Resume authorization mismatch")
        else:
            need(not out.exists(),"Existing incomplete writer: use resume")
            verify();out.mkdir();m.a.journal(out/"authorization.json",a)
        try:rs=m.old.execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            used=len(list((out/"write/intents").glob("*.json")))
            return dict(status="step47e_paused_attempt_consumed",attempt_slots_consumed=used,
                remaining_attempt_slots=N-used,model_calls=used,new_sketch_writes=used,
                write_authorized=True,resume_only=True,**FLAGS)
        verify();summary,rec,notes=report(m,x,rs,dp,mp,lp)
        for name,value in (("summary.json",summary),("write_results_private.json",rec),("sketches_private.json",notes)):
            m.a.save_equal(out/name,value)
        need({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==expected_members(x) and
             not any(p.is_symlink() for p in out.rglob("*")),"Writer journal member coverage")
        return dict(summary,write_run_manifest_sha256=m.a.seal(out))

def replay_write(root,m,dp,mp,lp,rp):
    x=check_lock(root,m,dp,mp,lp);data,r=m.old.tree_reader(root/RUN,rp)
    need(set(data)==expected_members(x) and r("authorization.json")==authorization(dp,mp,lp,N),
         "Writer run authorization and coverage")
    rs={}
    for j in x.jobs:
        k=j["group"];i=r("write/intents/"+k+".json");z=r("write/receipts/"+k+".json")
        need(i==z["intent"]==dict(cell=k,model=TAG,digest=DIGEST,request_sha256=j["request_sha256"]),
             "Writer receipt request binding")
        rs[k]=m.old.validate_result(z["result"])
    s,rec,notes=report(m,x,rs,dp,mp,lp)
    need(s==r("summary.json") and rec==r("write_results_private.json") and notes==r("sketches_private.json"),
         "Exact sketch result replay")
    return s,rec,notes,x

def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("Expected rejection")

def selftest(m):
    obj={"A":"red cube","B":"blue sphere","C":"green triangle","D":"orange star","answer":"B"}
    others=[dict(obj,answer="C") for _ in range(3)]
    public,key=bind_first_object("What? ",[obj,*others],"blue sphere","User text","Assistant text")
    need(key==dict(correct_label="B",top_level_exact_text_agreement=True) and public["question"]=="What? " and
         "answer" not in public["options"],"Native selected object and key isolation")
    changed=copy.deepcopy([obj,*others]);changed[0]["answer"]="D"
    need(bind_first_object("What? ",changed,"unmatched reference","User text","Assistant text")[0]==public,
         "Changing key cannot change displayed input")
    need(bind_first_object("What? ",[dict(obj,answer="blue sphere"),*others],"free text","User text","Assistant text")[1]["correct_label"]=="B",
         "Exact native text key")
    reject(lambda:bind_first_object("What?",[dict(obj,answer="Z"),*others],"","u","a"))
    reject(lambda:bind_first_object("What?",[dict(obj,A="B"),*others],"","u","a"))
    reject(lambda:bind_first_object("What?",[dict(obj,C="blue sphere"),*others],"","u","a"))
    reject(lambda:bind_first_object("What?",[obj,*others],"red cube","u","a"))
    # Real pinned library routines on synthetic media. No real QA or images.
    jobs=[];bodies={}
    for i in range(8):
        raw=b"\xff\xd8"+str(i).encode();h=sha(raw);body=m.w.write_body(m.a,raw);k=sha(enc(body));g=sha(enc(["test",i]))
        j=dict(group=g,M_sha256=h,M_bytes=len(raw),request_sha256=k,
               serialized_body_bytes=len(enc(body)),linked_questions=2 if i==0 else 1)
        m.old.verify_body(m,body,j);jobs.append(j);bodies[g]=body
    x=SimpleNamespace(jobs=jobs,bodies=bodies);seen=[]
    def mock(path,body):
        if path=="/api/ps":return dict(models=[dict(name=TAG,digest=DIGEST,context_length=32768)])
        need(path=="/api/chat" and sha(enc(body)) not in seen,"Mock retry")
        seen.append(sha(enc(body)));i=len(seen)
        if i==3:raise TimeoutError("mock")
        ans="字"*171 if i==2 else " " if i==4 else "A visible blue sphere."
        return dict(model=TAG,done=True,done_reason="length" if i==5 else "stop",
                    prompt_eval_count=120,eval_count=2,message=dict(content=ans))
    with TemporaryDirectory() as td:
        out=Path(td)
        try:m.old.execute(m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:need(len(seen)==3,"Failure consumes attempt")
        else:raise AssertionError("Failure should pause")
        j=jobs[3];m.a.journal(out/"write/intents"/(j["group"]+".json"),
           dict(cell=j["group"],model=TAG,digest=DIGEST,request_sha256=j["request_sha256"]))
        rs=m.old.execute(m,x,out,mock,lambda:None,True,False)
        need(len(seen)==7 and len(rs)==8 and rs==m.old.execute(m,x,out,mock,lambda:None,True,False),"No retry")
        s,rec,notes=report(m,x,rs,"mock-design","mock-media","mock-lock")
        need(s["write_status_counts"]=={"stored":3,"over_byte_cap":1,"failed":1,"interrupted":1,"empty":1,"context_flagged":1}
             and s["question_targets_with_stored_sketch"]==4 and s["question_targets_missing_sketch"]==5,"Failure and repeated-query accounting")
    # Exact 81/99 panel schedule, using real scenario/cluster cardinalities only.
    import itertools
    scs=list(itertools.chain.from_iterable([k]*v for k,v in SCENARIOS.items()))
    # 13 double + 1 triple + 1 quadruple = 18 extra query occurrences.
    group_sizes=[2]*13+[3,4]+[1]*66
    need(sum(group_sizes)==Q and len(group_sizes)==N,"Synthetic group arithmetic")
    queries=[];files=[];fps={};data={}
    for i,count in enumerate(group_sizes):
        p="mock_target_"+str(i);raw=b"\xff\xd8"+str(i).encode()+b"mock";rh=sha(b"raw"+raw);h=sha(raw)
        files.append(dict(path=p,size_bytes=100,lfs_sha256=rh))
        fps[p]=dict(status="eligible",overlap_keys=[],raw_sha256=rh,rgb_sha256=sha(b"rgb"+raw),M_sha256=h,bytes=100,M_bytes=len(raw))
        data["M_private/"+h+".jpg"]=raw
        for _ in range(count):
            j=len(queries);queries.append(dict(query_id=sha(enc(["mock",j]))[:24],scenario=scs[j],
              target_session_id_sha256=sha(enc(["session",j%49])),target_path=p,media_status="eligible"))
    # Build exactly 49 scenario-session pairs, allocating one first, then
    # additional groups up to the frozen scenario counts; no real IDs used.
    offset=0;remaining=49
    for si,(sc,n) in enumerate(SCENARIOS.items()):
        g=min(n,remaining-(len(SCENARIOS)-si-1))
        for i in range(n):queries[offset+i]["target_session_id_sha256"]=sha(enc([sc,i%g]))
        remaining-=g;offset+=n
    jj,bb=schedule(m,queries,files,fps,data)
    need(len(jj)==len(bb)==N,"Full synthetic writer panel")
    alt=copy.deepcopy(queries)
    for q in alt:q["private_question"]="MUST NOT APPEAR";q["private_key"]="B"
    need(schedule(m,alt,files,fps,data)==(jj,bb),"Writer ignores semantic fields in metadata")
    bad=dict(data);name=next(iter(bad));bad[name]+=b"bad"
    reject(lambda:schedule(m,queries,files,fps,bad))
    return dict(status="step47e_memeye_writer_self_test_passed",synthetic_panel_questions=Q,
       synthetic_panel_images=N,synthetic_mock_attempt_slots=8,mocked_chat_posts=7,first_object_lock=True,
       ambiguous_answer_rejected=True,other_objects_not_used=True,correct_key_isolation=True,
       exact_M_byte_binding=True,original_writer_body=True,repeated_query_note_reuse=True,
       strict_no_retry=True,failed_notes_omitted=True,model_calls=0,new_sketch_writes=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","lock","write","resume","verify"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--design-manifest");p.add_argument("--media-manifest");p.add_argument("--write-lock-manifest")
    p.add_argument("--write-run-manifest");p.add_argument("--authorize-write-calls",type=int)
    a=p.parse_args();root=a.root.resolve();m=deps(root)
    if a.action in ("lock","write","resume","verify"):
        need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    if a.action in ("self-test","lock","verify"):
        need(a.authorize_write_calls in (None,0),"No call authorization in offline phase")
    if a.action=="self-test":out=selftest(m)
    elif a.action=="lock":out=lock(root,m,a.design_manifest,a.media_manifest)
    elif a.action=="verify":
        s,_,_,_=replay_write(root,m,a.design_manifest,a.media_manifest,a.write_lock_manifest,a.write_run_manifest)
        out=dict(status="step47e_memeye_writer_exact_replay_verified",stored_sketches=s["stored_sketches"],
            write_run_manifest_sha256=a.write_run_manifest,model_calls=0,new_sketch_writes=0,**FLAGS)
    else:out=run(root,m,a.design_manifest,a.media_manifest,a.write_lock_manifest,a.authorize_write_calls,a.action=="resume")
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":main()
