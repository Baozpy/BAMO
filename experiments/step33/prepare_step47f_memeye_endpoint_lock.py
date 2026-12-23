#!/usr/bin/env python3
"""Step47F: sealed, outcome-blind native MemEye endpoint and router lock.
Selectively bind only the 99 preselected native questions and clue rounds.
Reuse verified query-blind sketches; freeze D/S/M requests and conditional
matched-random null before endpoint inference. No model/judge calls or downloads.
"""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import importlib.util
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
OUT=BASE/"memeye_step47f_endpoint_lock_v1"
SCRIPT=Path("experiments/step33/run_step47e_memeye_sketch_write.py")
SCRIPT_PIN="c830f8438b4f0c768085c4ebed63957afafb5efa9f6bd84798f367c3d639357d"
DP="8dc89b5713339e44dacd52e2f966a487c2367c5477d58d13a94ae13d5cadbfa8"
MP="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
LP="9d70a5736c7c9a9a6453fad62050ab104f25b9172fbc4a396d0de038a7ed3319"
RP="be2233634534d4e02c5d14cb121a16bf6e905c16df46773c86453e1f6d772da5"
N=99;MAX=297;CAP=262144
DRAWS=100000;SEED=2026121805;MIN_ACCEPTED=10000;MIN_Q=90
LABELS=("A","B","C","D")
ARM_ORDER=("D","S","M")
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    endpoint_outcomes_read=0,old_endpoint_outcomes_read=0,original_results_changed=False,
    independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,prospective_evidence=False,inference_authorized=False,
    endpoint_inference_authorized=False,evaluation_authorized=False,calibration_authorized=False,
    risk_guarantee_claimed=False,context_truncation_certified=False,runtime_fit_verified=False,
    primary_evaluated=False,primary_positive_evidence=False)

def need(c,msg):
    if not c:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def load_module(root,rel,pin,name):
    p=root/rel
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned dependency mismatch: "+str(rel))
    spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def deps(root):
    e=load_module(root,SCRIPT,SCRIPT_PIN,"_memeye47f_writer")
    w=e.deps(root)
    b,r=w.d.deps(root)
    need(e.DESIGN_PIN==DP and e.MEDIA_PIN==MP and e.Q==N and e.N==81 and w.d.MEMORY_CAP==CAP,
         "Frozen Step47D/E identity")
    proto=w.d.sealed_protocol(r);c=proto["comparison"]
    need(c["null_draws"]==DRAWS and c["null_seed"]==SEED and c["min_accepted"]==MIN_ACCEPTED,"Null contract")
    return SimpleNamespace(e=e,w=w,b=b,r=r,d=w.d)

def guard(root):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need(not any((root/BASE).glob("memeye_step47[g-z]*")) and
         not any((root/BASE).glob("memeye_step48*")),"Later stage exists; preserve pre-outcome lock")

def target_paths(b,queries):
    """Exact selected semantic value paths only; no other option object."""
    qpaths=set();hpaths=set()
    for x in queries:
        qp=(b.QKEY,x["qa_index_zero_based"])
        qpaths.update((qp+("question",),qp+("answer",)))
        qpaths.update(qp+("options",0,k) for k in (*LABELS,"answer"))
        hp=(b.SKEY,x["session_index_zero_based"],"dialogues",x["round_index_zero_based"])
        hpaths.update(hp+(k,) for k in ("user","assistant"))
    return qpaths,hpaths

def project(b,raw,queries):
    """Pinned JSON traversal, with only the frozen scalar semantic paths unmasked."""
    qpaths,hpaths=target_paths(b,queries);wanted=qpaths|hpaths
    class Selective(b.ProjectionParser):
        def __init__(self,raw):
            super().__init__(raw);self.decoded=set()
        def value(self,p=()):
            self.ws()
            if p in wanted and self.i<len(self.s) and self.s[self.i]=='"':
                t=self.tok();need(p not in self.decoded,"Duplicated semantic value path")
                self.decoded.add(p);return json.loads(t)
            return super().value(p)
    x=Selective(raw);o=x.parse()
    need(x.decoded==wanted,"Selected semantic string field missing or changed type")
    return o,dict(question_text_values_decoded=len([p for p in qpaths if p[-1]=="question"]),
        option_text_values_decoded=len([p for p in qpaths if p[-1] in LABELS]),
        nested_answer_values_decoded=len([p for p in qpaths if p[-1]=="answer" and len(p)>3]),
        top_level_answer_values_decoded=len([p for p in qpaths if p[-1]=="answer" and len(p)==3]),
        unique_clue_round_text_values_decoded=len(hpaths))

def join_query(m,o,x,ref):
    b=m.b
    q=o[b.QKEY][x["qa_index_zero_based"]]
    s=o[b.SKEY][x["session_index_zero_based"]]
    r=s["dialogues"][x["round_index_zero_based"]]
    rid=r["round"];sid=s["session_id"]
    iv=b.ls_strings(r.get("input_image"),allow_scalar=True)
    need(q.get("point")[1]==["Y1"] and q.get("clue")==[rid] and
         b.ls_strings(q.get("session_id"),allow_scalar=True)==[sid] and
         sha(rid.encode())==x["target_round_id_sha256"] and sha(sid.encode())==x["target_session_id_sha256"] and
         iv is not None and len(iv)==1 and sha(iv[0].encode())==ref["reference_sha256"] and
         ref["disposition"]=="resolved" and ref["exact_candidate_count"]==1 and ref["exact_target"]==x["target_path"],
         "Native selected clue/session/media binding mismatch")
    return m.e.bind_first_object(q.get("question"),q.get("options"),q.get("answer"),r.get("user"),r.get("assistant"))

def load_panel(root,m,dp,mp,lp,rp):
    need((dp,mp,lp,rp)==(DP,MP,LP,RP),"Use exact Step47D/E manifest chain")
    e=m.e;w=m.w
    ws,records,notes,xw=e.replay_write(root,w,dp,mp,lp,rp)
    need(ws["stored_sketches"]==ws["write_attempts"]==81 and ws["question_targets_with_stored_sketch"]==99 and
         ws["write_status_counts"]=={"stored":81} and ws["generation_status_counts"]=={"generated":81} and
         ws["writer_request_M_payload_bytes"]==4104067 and ws["writer_request_serialized_body_bytes"]==5514081 and
         ws["stored_note_text_bytes_total"]==25994 and ws["stored_single_note_block_bytes_total"]==36685 and
         ws["native_source_json_files_opened"]==0 and ws["option_schema_adapter_frozen"] is True,
         "Actual frozen writer receipt")
    q,f,fp,data=e.load_inputs(root,w,dp,mp)
    # Recompute the entire 99/81 structural selection via pinned projection,
    # without unmasking any question/answer/option/history semantics.
    q0,f0,shapes=m.d.selection(root,m.b,m.d.C_PIN)
    need(q0==[{k:v for k,v in row.items() if k!="media_status"} for row in q] and f0==f,
         "Exact Step47D structural selection replay")
    g,t=m.d.reader(root,m.d.C,m.d.C_PIN,m.b)
    refs=m.b.read_json(g("reference_bindings_private.json"))
    refmap={(v["scenario"],v["session_index_zero_based"],v["round_index_zero_based"],v["image_index_zero_based"]):v for v in refs}
    need(len(refs)==len(refmap)==438,"Exact Step47C reference coverage")
    rawget,_=m.d.reader(root,m.b.OUT,m.d.B_PIN,m.b)
    source,_=m.b.inventory(root,m.d.A_PIN);sources={z["path"]:z for z in source}
    grouping=defaultdict(list)
    for y in q:grouping[y["source_json_path"]].append(y)
    need(len(grouping)==5 and len(q)==N,"Selected source scope")
    panel={};keys={};dispositions={};decoded=Counter()
    # The receipt key is created only after binding the selected object.
    for path,rows in sorted(grouping.items()):
        need(path in sources,"Source identity")
        raw=rawget("source_private/"+path);m.b.verify_payload(raw,sources[path])
        obj,counts=project(m.b,raw,rows);decoded.update(counts)
        for y in rows:
            qid=y["query_id"];h=fp[y["target_path"]]["M_sha256"]
            meta=dict(query_id=qid,scenario=y["scenario"],target_M_sha256=h,
                      session_group=y["target_session_id_sha256"])
            need(qid not in dispositions,"Duplicate bound query")
            ref=refmap[(y["scenario"],y["session_index_zero_based"],y["round_index_zero_based"],0)]
            try:public,key=join_query(m,obj,y,ref)
            except e.BindingError as exc:
                # Keep rejected identities; never try another option object.
                dispositions[qid]=dict(meta,status=str(exc));continue
            if len(enc(public["history"]))>CAP:
                dispositions[qid]=dict(meta,status="D_history_over_fixed_cap");continue
            img=data["M_private/"+h+".jpg"]
            need(h in records and records[h]["status"]=="stored" and records[h]["text"]==notes[h] and sha(img)==h,
                 "Verified note and exact M join")
            panel[qid]=dict(meta,public=public,note=notes[h],M=img)
            keys[qid]=key
            dispositions[qid]=dict(meta,status="eligible")
        del obj
    need(set(dispositions)=={x["query_id"] for x in q} and set(panel)==set(keys)==
         {k for k,v in dispositions.items() if v["status"]=="eligible"},"Complete binding dispositions")
    need(decoded["question_text_values_decoded"]==N and decoded["option_text_values_decoded"]==4*N and
         decoded["nested_answer_values_decoded"]==decoded["top_level_answer_values_decoded"]==N,
         "Exact selected semantic values")
    writer_costs=[dict(M_sha256=j["M_sha256"],writer_group=j["group"],writer_body_bytes=j["serialized_body_bytes"],
                      writer_M_bytes=j["M_bytes"],note_status=records[j["M_sha256"]]["status"],
                      linked_questions=j["linked_questions"]) for j in xw.jobs]
    need(len(writer_costs)==81 and sum(v["writer_body_bytes"] for v in writer_costs)==5514081,
         "All original writer attempts retained")
    return panel,keys,dispositions,dict(decoded),writer_costs

def make(m,public,note,img,arm):
    need(set(public)=={"question","options","history"} and set(public["options"])==set(LABELS),"Public reader schema")
    hist=public["history"];opts=public["options"]
    need(len(hist)==2 and hist[0]["role"]=="user" and hist[0]["image_ids"]==["I0"] and
         hist[1]["role"]=="assistant" and hist[1]["image_ids"]==[],"Frozen clue context and opaque alias")
    need(arm in ARM_ORDER and isinstance(img,bytes) and img[:2]==b"\xff\xd8","Reader arm/payload")
    block=""
    if arm=="S":
        need(isinstance(note,str) and 0<len(note.encode())<=m.w.w.LIMIT,"Frozen stored note cap")
        block=m.w.w.block({"I0":note});need(block==m.d.NOTE_HEADER+enc({"I0":note}).decode(),"Exact note block")
    images=[img] if arm=="M" else []
    question=m.d.TASK+"\nHistorical image alias: I0\n"+public["question"]+"".join("\n"+k+". "+opts[k] for k in LABELS)
    table="attachment 1 = I0" if images else "none"
    prompt=("Use the historical conversation and available attachments as evidence. Historical image aliases refer "
            "to the same asset at every occurrence. If evidence is insufficient, say so.\n"
            "Available image attachments in order: "+table+".\nHistorical conversation (JSON):\n"+
            enc(hist).decode()+block+"\n\nEvaluation question: "+question+"\nAnswer:")
    ident=m.d.MODEL
    body=dict(model=ident["tag"],messages=[dict(role="user",content=prompt,images=[base64.b64encode(z).decode("ascii") for z in images])],
        stream=ident["stream"],think=ident["think"],truncate=ident["truncate"],shift=ident["shift"],
        options=ident["options"].copy(),keep_alive=ident["keep_alive"])
    hb=len(enc(hist));nb=len(block.encode());ib=sum(map(len,images))
    c=dict(history_bytes=hb,note_block_bytes=nb,image_bytes=ib,memory_bytes=hb+nb+ib,
        prompt_bytes=len(prompt.encode()),serialized_body_bytes=len(enc(body)),attachment_hashes=[sha(z) for z in images],
        question_sha256=sha(question.encode()))
    return body,c

def verify_body(m,j,b):
    ident=m.d.MODEL
    need(sha(enc(b))==j["request_sha256"] and len(enc(b))==j["serialized_body_bytes"] and
         set(b)=={"model","messages","stream","think","truncate","shift","options","keep_alive"} and
         b["model"]==ident["tag"] and b["options"]==ident["options"] and b["keep_alive"]==ident["keep_alive"] and
         all(b[k] is ident[k] for k in ("stream","think","truncate","shift")) and len(b["messages"])==1,
         "Exact endpoint body replay")
    x=b["messages"][0]
    need(set(x)=={"role","content","images"} and x["role"]=="user" and len(x["content"].encode())==j["prompt_bytes"],"Endpoint prompt")
    images=[base64.b64decode(z,validate=True) for z in x["images"]]
    need(len(images)==int(j["arm"]=="M") and all(z[:2]==b"\xff\xd8" for z in images) and
         [sha(z) for z in images]==j["attachment_hashes"] and sum(map(len,images))==j["image_bytes"] and
         j["memory_bytes"]==j["history_bytes"]+j["note_block_bytes"]+j["image_bytes"]<=CAP and
         (j["attachment_hashes"]==[j["target_M_sha256"]] if j["arm"]=="M" else not j["attachment_hashes"]),
         "Endpoint exact image and budget binding")

def schedule(m,panel):
    """No key argument. Per-query distinct feasible endpoints, no cross-query receipt reuse."""
    jobs=[];routes=[];bodies={}
    for qid,y in sorted(panel.items()):
        need(set(y)=={"query_id","scenario","target_M_sha256","session_group","public","note","M"} and y["query_id"]==qid,
             "Display-only route projection")
        public=y["public"];note=y["note"];img=y["M"];hb=len(enc(public["history"]))
        need(hb<=CAP and sha(img)==y["target_M_sha256"],"Text/context and image binding")
        nb=len(m.w.w.block({"I0":note}).encode()) if note is not None else 0
        sf=note is not None and hb+nb<=CAP;mf=hb+len(img)<=CAP
        base="S" if sf else "D";direct="M" if mf else base
        movable=sf and mf
        feat=None
        if movable:
            options=[public["options"][k] for k in LABELS];feat=m.d.support(note,options,m.r.tokens)
            need(all(m.d.support(note,list(p),m.r.tokens)==feat for p in permutations(options)),
                 "All 24 option permutations invariant")
        cand=("S" if feat["exclusive_full_support"] else "M") if movable else direct
        by={}
        for arm in ARM_ORDER:
            if arm=="S" and not sf or arm=="M" and not mf:continue
            b,c=make(m,public,note,img,arm)
            group=sha(enc(["step47f-query-endpoint-v1",qid,arm]));h=sha(enc(b))
            j=dict(group=group,query_id=qid,scenario=y["scenario"],session_group=y["session_group"],
                   target_M_sha256=y["target_M_sha256"],arm=arm,request_sha256=h,**c)
            verify_body(m,j,b);need(group not in bodies,"Physical slot collision")
            bodies[group]=b;jobs.append(j)
            by[arm]={k:j[k] for k in ("group","request_sha256","memory_bytes","serialized_body_bytes","prompt_bytes","history_bytes","note_block_bytes","image_bytes","question_sha256")}
        need(len({v["question_sha256"] for v in by.values()})==1 and
             len({v["request_sha256"] for v in by.values()})==len(by),"Matched native question or within-query arm identity")
        routes.append(dict(query_id=qid,scenario=y["scenario"],session_group=y["session_group"],
            target_M_sha256=y["target_M_sha256"],S_feasible=sf,M_feasible=mf,movable=movable,
            base=base,direct=direct,candidate=cand,feature=feat,endpoints=by))
    jobs.sort(key=lambda j:(sha(enc(["step47f-order-v1",j["group"],j["request_sha256"]])),j["group"]))
    need(len(jobs)==len(bodies)==sum(len(r["endpoints"]) for r in routes)<=MAX,"Endpoint generation ceiling")
    return SimpleNamespace(routes=routes,jobs=jobs,bodies=bodies)

def null_setup(routes):
    rows=sorted(routes,key=lambda r:r["query_id"])
    need(len({r["query_id"] for r in rows})==len(rows),"Unique null queries")
    pools=defaultdict(list);delta={};selected=set();direct=0;candidate=0
    for i,r in enumerate(rows):
        d=r["direct"];c=r["candidate"];ep=r["endpoints"]
        direct+=ep[d]["serialized_body_bytes"];candidate+=ep[c]["serialized_body_bytes"]
        if r["movable"]:
            need(d=="M" and c in ("M","S") and set(ep)=={"D","S","M"},"Movable S/M routes")
            pools[r["scenario"]].append(i);delta[i]=ep["S"]["serialized_body_bytes"]-ep["M"]["serialized_body_bytes"]
            if c=="S":selected.add(i)
        else:need(c==d,"Fixed route")
    groups=[(sc,tuple(p),sum(i in selected for i in p)) for sc,p in sorted(pools.items())]
    need(candidate==direct+sum(delta[i] for i in selected),"Exact candidate body budget")
    return rows,groups,delta,direct,candidate

def iter_accepted(routes,draws=DRAWS,seed=SEED):
    rows,groups,delta,direct,candidate=null_setup(routes)
    rng=random.Random(seed)
    for _ in range(draws):
        y=[i for _,pool,k in groups for i in rng.sample(pool,k)]
        cost=direct+sum(delta[i] for i in y)
        if cost<=candidate:yield y,cost

def conditional_null(routes,draws=DRAWS,seed=SEED):
    rows,groups,delta,direct,candidate=null_setup(routes);counts=[0]*len(rows)
    h=hashlib.sha256();n=total=0;lo=hi=None
    for y,c in iter_accepted(routes,draws,seed):
        n+=1;total+=c;lo=c if lo is None else min(lo,c);hi=c if hi is None else max(hi,c)
        for i in y:counts[i]+=1
        h.update(enc(y)+b"\n")
    need(all(sum(counts[i] for i in pool)==k*n for _,pool,k in groups),"Exact accepted scenario quotas")
    return dict(draws=draws,seed=seed,accepted_draws=n,acceptance_fraction=n/draws,
       minimum_accepted_draws=MIN_ACCEPTED,conditional_draw_gate_met=n>=MIN_ACCEPTED,
       movable_queries=len(delta),mc_allowance=math.sqrt(math.log(400)/(2*n)) if n else None,
       candidate_query_body_bytes=candidate,direct_query_body_bytes=direct,
       accepted_min_bytes=lo,accepted_max_bytes=hi,accepted_mean_bytes=total/n if n else None,
       accepted_draw_order_sha256=h.hexdigest(),python_version=list(sys.version_info[:3]),
       stratum_rows=[dict(scenario=sc,movable_count=len(pool),candidate_voluntary_S=k,
          query_ids=[rows[i]["query_id"] for i in pool],subset_count=str(math.comb(len(pool),k))) for sc,pool,k in groups],
       accepted_S_selection_counts={rows[i]["query_id"]:counts[i] for i in delta},
       rule="Uniform exact S-count subsampling within sorted scenario/query ID pools; accept integer logical query-body bytes <= candidate. Fixed routes unchanged. Counts and stream hash sealed before scores. No resampling to pass gate.")

def assemble(m,panel,keys,dispositions,decoded,writer_costs,dp,mp,lp,rp):
    x=schedule(m,panel);r=x.routes;n=len(r)
    need(set(keys)==set(panel)=={z["query_id"] for z in r} and all(v["correct_label"] in LABELS for v in keys.values()) and
         len(dispositions)==N,"Isolated score key and frozen denominator")
    null=conditional_null(r)
    direct_notes={z["target_M_sha256"] for z in r if z["direct"]=="S"}
    cand_notes={z["target_M_sha256"] for z in r if z["candidate"]=="S"}
    costs={z["M_sha256"]:z for z in writer_costs}
    need((direct_notes|cand_notes)<=set(costs),"Cold writer ledger coverage")
    bysc={}
    for sc in sorted({z["scenario"] for z in dispositions.values()}):
        rows=[z for z in dispositions.values() if z["scenario"]==sc]
        bysc[sc]=dict(locked=len(rows),eligible=sum(z["status"]=="eligible" for z in rows),
                      dispositions=dict(Counter(z["status"] for z in rows)))
    cbytes=null["candidate_query_body_bytes"];dbytes=null["direct_query_body_bytes"]
    report=dict(status="step47f_memeye_native_endpoints_locked_authorization_pending",script_sha256=own(),
       design_manifest_sha256=dp,media_manifest_sha256=mp,write_lock_manifest_sha256=lp,write_run_manifest_sha256=rp,
       locked_questions=N,eligible_questions=n,excluded_questions=N-n,
       binding_dispositions=dict(Counter(z["status"] for z in dispositions.values())),by_scenario=bysc,
       eligible_target_M_groups=len({z["target_M_sha256"] for z in r}),
       eligible_scenario_session_groups=len({(z["scenario"],z["session_group"]) for z in r}),
       native_selected_option_object_index_zero_based=0,native_answer_keys_bound=n,
       top_level_exact_text_agreements=sum(k["top_level_exact_text_agreement"] for k in keys.values()),
       top_level_no_exact_option_text_match=n-sum(k["top_level_exact_text_agreement"] for k in keys.values()),
       native_key_binding_scope="Exact selected nested answer label/text and frozen conflict check, not semantic adjudication or official evaluator reproduction.",
       fixed_logical_memory_cap_bytes=CAP,D_feasible_questions=n,S_feasible_questions=sum(z["S_feasible"] for z in r),
       M_feasible_questions=sum(z["M_feasible"] for z in r),movable_queries=null["movable_queries"],
       fixed_queries=n-null["movable_queries"],candidate_routes=dict(Counter(z["candidate"] for z in r)),
       direct_routes=dict(Counter(z["direct"] for z in r)),
       exclusive_support_movable_queries=sum(z["movable"] and z["candidate"]=="S" for z in r),
       empty_distinctive_movable_queries=sum(z["movable"] and not z["feature"]["all_distinctive_nonempty"] for z in r),
       conditional_null_draws=DRAWS,conditional_null_seed=SEED,accepted_conditional_draws=null["accepted_draws"],
       acceptance_fraction=null["acceptance_fraction"],minimum_accepted_conditional_draws=MIN_ACCEPTED,
       conditional_draw_gate_met=null["conditional_draw_gate_met"],mc_allowance=null["mc_allowance"],
       minimum_evaluable_questions=MIN_Q,preinference_sample_count_gate_met=n>=MIN_Q,
       scenario_matched_counts=[{k:v for k,v in g.items() if k!="query_ids"} for g in null["stratum_rows"]],
       query_body_bytes_candidate=cbytes,query_body_bytes_direct=dbytes,
       warm_query_body_byte_saving_ratio=1-cbytes/dbytes if dbytes else None,
       original_all_target_writer_attempts=len(writer_costs),original_all_target_writer_body_bytes=sum(v["writer_body_bytes"] for v in writer_costs),
       direct_cold_required_writer_attempts=len(direct_notes),direct_cold_required_writer_body_bytes=sum(costs[h]["writer_body_bytes"] for h in direct_notes),
       candidate_distinct_notes_used=len(cand_notes),
       generation_logical_slots=len(x.jobs),physical_attempt_slots=len(x.jobs),
       unique_request_body_hashes=len({j["request_sha256"] for j in x.jobs}),
       generation_authorization_required=len(x.jobs),judge_authorization_required=0,maximum_generation_ceiling=MAX,
       physical_slot_contract="One distinct feasible arm per query; no cross-query receipt sharing even for identical body hashes; D/S alias uses D once.",
       all_scheduled_requests_fit_logical_cap=True,private_answer_key_separate=True,
       option_permutation_invariant=True,per_query_routes_locked=True,endpoint_requests_locked=True,
       matched_null_locked_before_endpoint_outcomes=True,semantic_source_json_files_projected=5,
       unselected_qa_semantic_values_decoded=0,unselected_option_object_values_decoded=0,
       **decoded,**FLAGS)
    proto=dict(version="step47f_memeye_onepass_endpoints_v1",script_sha256=own(),source_revision=m.e.REV,
       design_manifest_sha256=dp,media_manifest_sha256=mp,write_lock_manifest_sha256=lp,write_run_manifest_sha256=rp,
       source_scripts={str(SCRIPT):SCRIPT_PIN,**{p:h for p,h in m.e.PINS.values()},
           str(m.d.PARENT):m.d.B_SCRIPT,str(m.d.RULE):m.d.RULE_PIN},
       frozen_design=m.d.sealed_protocol(m.r),frozen_adapter=m.e.adapter_protocol(),
       scoring="Strip exact A/B/C/D against separately held key; exact UNKNOWN incorrect; all other or operational failures [0,1]. Same physical endpoint cancels. No new judge, retries or label edits.",
       render="Recorded clue-round user then assistant verbatim as canonical JSON and I0. D text-only, S exact note block, M attachment only. Fixed framing and ordered native options. No private key field in renderer. Logical memory: history + note block or decoded M JPEG. Separate canonical serialized body.",
       scheduling="Deterministic salted group/request hash order. D on all eligible queries, feasible S/M additionally; equal fixed routes share the same arm within query; no cross-query dedup. No outcome-adaptive scheduling.",
       null="100000 fixed seed draws sorted by scenario and query ID. Same scenario S count, not above candidate exact logical serialized query bytes. Lower identification gap minus sqrt(log(400)/(2*accepted)). All 99 missing sensitivity mandatory. No population significance or independent replication.",
       authorization="Only selective semantic projection and lock. No inference. Future endpoint run requires exact lock manifest and explicit physical attempt cap. No private artifact export.")
    # Keys attached only after construction of every route and body.
    x.keys={qid:v["correct_label"] for qid,v in keys.items()}
    x.files={"protocol.json":enc(proto),"routes_private.json":enc(r),"jobs_private.json":enc(x.jobs),
       "endpoint_bodies_private.json":enc(x.bodies),"answer_keys_private.json":enc(x.keys),
       "binding_dispositions_private.json":enc(dispositions),"matched_null_private.json":enc(null),
       "writer_cost_bindings_private.json":enc(writer_costs),"summary.json":enc(report)}
    x.info=report;x.null=null
    return x

def prepare(root,m,dp,mp,lp,rp):
    return assemble(m,*load_panel(root,m,dp,mp,lp,rp),dp,mp,lp,rp)

def lock(root,m,dp,mp,lp,rp,authorized):
    guard(root);need(authorized==N,"Explicit authorization of exactly 99 native questions required")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Preserve existing endpoint lock")
    x=prepare(root,m,dp,mp,lp,rp)
    pin=m.b.publish(root/OUT,x.files)
    return dict(x.info,endpoint_lock_manifest_sha256=pin)

def replay_lock(root,m,dp,mp,lp,rp,pin):
    # Reconstruct from pinned sources with no outcome access; do not enforce
    # pre-lock absence of the downstream run during a future resume/verify.
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Offline replay required")
    saved,_=m.w.old.tree_reader(root/OUT,pin)
    x=prepare(root,m,dp,mp,lp,rp)
    need(saved==x.files,"Exact endpoint lock replay mismatch")
    return x

def selftest(m):
    b=m.b
    # Use actual pinned projection + adapter on synthetic source. Other
    # option-group and nonselected question text must remain masks.
    opts={"A":"red cube","B":"blue sphere","C":"green triangle","D":"orange star","answer":"B"}
    q=dict(question="What is visible?",answer="blue sphere",point=[["X1"],["Y1"]],clue=["r1"],session_id=["s1"],
           options=[opts,*[dict(opts,answer="A",A="UNSELECTED OPTION") for _ in range(3)]])
    rd=dict(round="r1",input_image=["x/a.png"],user="Look at image.",assistant="Acknowledged.")
    raw=enc({b.SKEY:[dict(session_id="s1",dialogues=[rd,dict(rd,round="r2",user="UNSELECTED HISTORY")])],
             b.QKEY:[q,dict(q,question="UNSELECTED QUESTION")]})
    row=dict(query_id="test",scenario="s",qa_index_zero_based=0,session_index_zero_based=0,round_index_zero_based=0,
             target_round_id_sha256=sha(b"r1"),target_session_id_sha256=sha(b"s1"),target_path="path")
    ref=dict(reference_sha256=sha(b"x/a.png"),disposition="resolved",exact_candidate_count=1,exact_target="path")
    obj,c=project(b,raw,[row]);need(c==dict(question_text_values_decoded=1,option_text_values_decoded=4,
        nested_answer_values_decoded=1,top_level_answer_values_decoded=1,unique_clue_round_text_values_decoded=2),"Selective counts")
    need(isinstance(obj[b.QKEY][0]["options"][1]["A"],b.Mask) and
         isinstance(obj[b.QKEY][1]["question"],b.QuestionShape) and
         isinstance(obj[b.SKEY][0]["dialogues"][1]["user"],b.Mask),"Unselected values masked")
    public,key=join_query(m,obj,row,ref);need(key["correct_label"]=="B" and public["question"]==q["question"],"Native binding")
    changed=enc({b.SKEY:[dict(session_id="s1",dialogues=[rd])],b.QKEY:[dict(q,answer="free answer",
                 options=[dict(opts,answer="A"),*q["options"][1:]])]})
    o,_=project(b,changed,[row]);p2,k2=join_query(m,o,row,ref)
    need(p2==public and k2["correct_label"]=="A","Private key changes not display")
    # Exact note-only support, one image, cap and missing-note fallback paths.
    normal=b"\xff\xd8"+b"m"*1000;big=b"\xff\xd8"+b"x"*CAP
    panel={}
    for i,(note,img) in enumerate([("blue sphere",normal),("red blue",normal),(None,normal),("blue sphere",big),(None,big)]):
        qid=str(i);panel[qid]=dict(query_id=qid,scenario="s",session_group="h",target_M_sha256=sha(img),public=public,note=note,M=img)
    x=schedule(m,panel);routes={z["query_id"]:z for z in x.routes}
    need([routes[str(i)]["candidate"] for i in range(5)]==["S","M","M","S","D"] and
         [routes[str(i)]["direct"] for i in range(5)]==["M","M","M","S","D"] and len(x.jobs)==11,
         "D/S/M feasible and fallback routes")
    panel2={**panel,"0":dict(panel["0"],public=p2)};x2=schedule(m,panel2)
    need(x.routes==x2.routes and x.bodies==x2.bodies,"Correct key isolation")
    # Matched-null toy: equal costs for both movable selections -> all
    # accepted; exact per-scenario quota and stream reproducibility.
    a=conditional_null(x.routes);a2=conditional_null(x.routes)
    need(a==a2 and a["accepted_draws"]==DRAWS and sum(a["accepted_S_selection_counts"].values())==DRAWS,
         "Deterministic 100000-draw count/byte matching")
    need(abs(a["mc_allowance"]-math.sqrt(math.log(400)/(2*DRAWS)))<1e-15,"Frozen MC allowance")
    # Tight ceiling should permit only the cheaper candidate in a known
    # two-row matched pool. A different M size changes body byte deltas.
    larger=b"\xff\xd8"+b"Y"*1500
    p3={**panel,"0":dict(panel["0"],M=larger,target_M_sha256=sha(larger))}
    xx=schedule(m,p3);nn=conditional_null(xx.routes,2000,SEED)
    need(0<nn["accepted_draws"]<2000 and nn["accepted_S_selection_counts"]["0"]==nn["accepted_draws"] and
         nn["accepted_S_selection_counts"]["1"]==0,"Known cost-conditioned null")
    # Synthetic whole-cohort 99 * 3 endpoint ceiling.
    pp={}
    for i in range(N):
        qid=f"q{i:03d}";pp[qid]=dict(query_id=qid,scenario=f"s{i%5}",session_group=f"h{i%49}",target_M_sha256=sha(normal),
             public=public,note="blue sphere" if i%2 else "red blue",M=normal)
    full=schedule(m,pp)
    need(len(full.jobs)==MAX and len(full.routes)==N and len(full.bodies)==MAX,"Whole-cohort generation ceiling")
    # Assemble the complete private and public artifacts from a synthetic
    # panel (one intentionally excluded question), and confirm changing only
    # keys leaves routes, requests, null and dispositions completely invariant.
    p99=dict(pp);removed=sorted(p99)[-1];p99.pop(removed)
    dd={qid:dict(query_id=qid,scenario=y["scenario"],session_group=y["session_group"],
                 target_M_sha256=y["target_M_sha256"],status="eligible" if qid!=removed else "exact_top_level_answer_conflict")
        for qid,y in pp.items()}
    kk={qid:dict(correct_label="B",top_level_exact_text_agreement=True) for qid in p99}
    cc=[dict(M_sha256=sha(normal),writer_body_bytes=123)]
    a99=assemble(m,p99,kk,dd,{},cc,DP,MP,LP,RP)
    a99b=assemble(m,p99,{qid:dict(k,correct_label="A") for qid,k in kk.items()},dd,{},cc,DP,MP,LP,RP)
    need(a99.info["eligible_questions"]==98 and a99.info["excluded_questions"]==1 and
         a99.info["generation_authorization_required"]==294 and a99.info["native_answer_keys_bound"]==98 and
         a99.files["answer_keys_private.json"]!=a99b.files["answer_keys_private.json"] and
         all(a99.files[k]==a99b.files[k] for k in a99.files if k!="answer_keys_private.json"),
         "Full artifact isolation and retained attrition")
    # Actual atomic manifest helper, no source QA or model calls.
    with TemporaryDirectory() as td:
        out=Path(td)/"locked";files={"jobs.json":enc(x.jobs),"bodies.json":enc(x.bodies)}
        h=b.publish(out,files);saved,_=m.w.old.tree_reader(out,h)
        need(saved==files,"Sealed schedule replay")
        try:b.publish(out,files)
        except ValueError:pass
        else:raise AssertionError("Overwrite guard")
    return dict(status="step47f_memeye_endpoint_lock_self_test_passed",synthetic_queries=N,
        synthetic_max_endpoint_slots=MAX,selective_semantic_projection=True,unselected_objects_masked=True,
        exact_native_clue_binding=True,private_key_body_and_route_invariance=True,all_24_option_permutations=True,
        fallback_and_cap_paths=True,known_byte_conditional_null=True,deterministic_100000_draws=True,
        frozen_MC_allowance=True,full_artifact_key_isolation=True,retained_attrition=True,manifest_replay=True,overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","lock","verify"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    for n in ("design","media","write-lock","write-run","endpoint-lock"):p.add_argument("--"+n+"-manifest")
    p.add_argument("--authorize-native-questions",type=int,default=0)
    a=p.parse_args();root=a.root.resolve();m=deps(root)
    if a.action=="self-test":
        need(a.authorize_native_questions==0,"Self-test does not authorize native values");out=selftest(m)
    elif a.action=="lock":
        out=lock(root,m,a.design_manifest,a.media_manifest,a.write_lock_manifest,a.write_run_manifest,a.authorize_native_questions)
    else:
        need(a.authorize_native_questions==N,"Exact native question replay authorization")
        x=replay_lock(root,m,a.design_manifest,a.media_manifest,a.write_lock_manifest,a.write_run_manifest,a.endpoint_lock_manifest)
        out=dict(status="step47f_memeye_endpoint_lock_exact_replay_verified",eligible_questions=x.info["eligible_questions"],
                 physical_attempt_slots=len(x.jobs),endpoint_lock_manifest_sha256=a.endpoint_lock_manifest,**FLAGS)
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
