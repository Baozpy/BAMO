#!/usr/bin/env python3
"""Step48C.6: outcome/key-blind paired CaptionQA routes and conditional nulls.

Local noncommercial research only. No model calls, QA source projection,
replacement, or output-dependent adjustment. Future scoring must obtain
answer keys separately from the pinned Step48C.5 decision.
"""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

BASE = Path("results/step33")
SCRIPTS = Path("experiments/step33")
OUT = BASE / "captionqa_step48c6_route_lock_v1"
C5 = SCRIPTS / "prepare_step48c5_captionqa_native_verification.py"
C5_SHA = "62e19824bd0fdc22c87ff159ee9bbd3cf6de4d4407fea024edd87d88a673e091"
WRITER = SCRIPTS / "run_step48c4_captionqa_sketch_write.py"
WRITER_SHA = "ef379637f1272f8402fb19ee3bd96c89cff79572c72ab253f665c607cbe23554"
DP = "78255794e29e90dee482692c54687b4b56369dfac8f1f7e2ee6df30b719da69d"
WL = "cdbdbf4ccf04ac79db5b2204f011a08eb86fb3f5b4ab6f06be8b30cc7c7e0bde"
WR = "68d04e9b1e89d51ad589b26e3c227a21da174451737d9319d89ed1257d64c886"
BP = "2783eb15a4815bbe63a040649e4a4843800b4ee7d4cc1de0b77b439b923ea8c9"
VP = "dd22e510d2c9a2424077ab4420757a8b1adc4154d2139c8410d711151257a85a"
DEC = "c6341fa58add3959a57acf3e249965946adb37cde4e6a5a88b1c7bda65548701"
DEC_MEMBERS = {"summary.json","dispositions_private.json","eligible_pairs_private.json","answer_keys_private.json"}
N = 100
ELIGIBLE = 89
MIN = 80
DRAWS = 100000
MIN_ACCEPTED = 10000
SEEDS = {"2":2026122006,"4":2026122007}
ALPHA = .01
CAP = 262144
FORMATS = ("2","4")
ARMS = ("D","S","M")
LABELS = "ABCD"
EXPECTED = {"eligible":89,"duplicate_normalized_choices":1,
            "verifier_native_key_conflict":9,"verifier_neither":1}
EXPECTED_DOMAIN = {
    "natural":{"eligible":18,"verifier_native_key_conflict":2},
    "document":{"eligible":27,"duplicate_normalized_choices":1,"verifier_native_key_conflict":3},
    "ecommerce":{"eligible":21},
    "embodiedai":{"eligible":23,"verifier_native_key_conflict":4,"verifier_neither":1}}
FLAGS = dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    endpoint_model_calls=0,endpoint_outcomes_read=0,prior_endpoint_values_read=0,
    answer_key_values_decoded=0,private_key_values_decoded=0,parquet_data_pages_decoded=False,
    image_pixels_decoded=0,test_qa_read=0,raw_or_derived_qa_exported=False,
    raw_or_rendered_images_exported=False,source_dataset_modified=False,
    original_results_changed=False,original_labels_changed=False,
    method_frozen_for_new_test=True,independent_human_gold=False,
    independent_replication=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,prospective_evidence=False,
    primary_evaluated=False,primary_positive_evidence=False,
    calibration_authorized=False,risk_guarantee_claimed=False,
    context_truncation_certified=False,runtime_fit_verified=False,
    inference_authorized=False,endpoint_inference_authorized=False,evaluation_authorized=False)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def enc(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def own():
    return sha(Path(__file__).read_bytes())


def deps(root):
    import importlib.util
    def load(p,pin,name):
        need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,
             "Pinned dependency mismatch: "+str(p))
        spec=importlib.util.spec_from_file_location(name,p)
        x=importlib.util.module_from_spec(spec)
        sys.modules[name]=x;spec.loader.exec_module(x)
        return x
    v=load(root/C5,C5_SHA,"_captionqa48c5_route")
    m=v.deps(root);m.v=v
    need(sha((root/WRITER).read_bytes())==WRITER_SHA and v.WRITER_SHA==WRITER_SHA
         and (v.DP,v.WL,v.WR)==(DP,WL,WR) and v.DEC==BASE/"captionqa_step48c5_native_decision_v1",
         "Pinned writer and verification lineage")
    m.rule=load(root/m.d.RULE,m.d.RULE_PIN,"_captionqa48c6_support")
    need(m.c.N==N and m.c.MIN==MIN and m.c.NULL_DRAWS==DRAWS and
         m.c.MIN_ACCEPTED==MIN_ACCEPTED and m.c.NULL_SEEDS==SEEDS and
         m.c.MC_ALPHA==ALPHA and m.d.MEMORY_CAP==CAP,
         "Frozen statistical protocol mismatch")
    return m


def read_panel(root,m,pin):
    need(pin==DEC,"Exact Step48C.5 decision manifest required")
    data=m.scout.read_seal(root/m.v.DEC,pin,DEC_MEMBERS)
    # Key file integrity is checked as opaque bytes only. NEVER json.loads it,
    # pass it to the renderer, copy it into the lock, or report its positions.
    key_digest=sha(data.pop("answer_keys_private.json"))
    s=json.loads(data["summary.json"])
    dispositions=json.loads(data["dispositions_private.json"])
    panel=json.loads(data["eligible_pairs_private.json"])
    need(s["status"]=="step48c5_captionqa_native_verification_complete_route_lock_pending" and
         s["script_sha256"]==C5_SHA and s["writer_script_sha256"]==WRITER_SHA and
         (s["design_manifest_sha256"],s["write_lock_manifest_sha256"],s["write_run_manifest_sha256"])==(DP,WL,WR) and
         (s["binding_manifest_sha256"],s["verification_run_manifest_sha256"])==(BP,VP) and
         s["locked_components"]==N and s["bound_native_questions"]==99 and
         s["complete_verified_pairs"]==s["eligible_questions_per_format"]==s["native_keys_consistent_with_verifier"]==ELIGIBLE and
         s["excluded_pairs"]==N-ELIGIBLE and s["dispositions"]==EXPECTED and s["by_domain"]==EXPECTED_DOMAIN and
         s["minimum_complete_pairs"]==MIN and s["semantic_sample_gate_met"] and
         s["semantic_verification_completed"] and s["no_rewriting_or_replacement"] and
         s["reviewer_identity"]==m.v.MODEL and s["reviewer_provenance"]=="local_model_assisted" and
         s["maximum_future_endpoint_attempts"]==6*ELIGIBLE and
         s["endpoint_model_calls"]==0 and not s["endpoint_inference_authorized"],
         "Decision summary or semantic gate mismatch")
    # Bind the original predecessor manifests, without decoding their private keys.
    for path,h in ((m.v.BIND,BP),(m.v.RUN,VP)):
        m.c.read_checked(root/path/"manifest.json",h)
    ds,selection,protocol,_,_,_=m.writer.load_design(root,m,DP)
    byid={z["panel_id"]:z for z in selection}
    validate_panel(m,panel,dispositions,byid)
    ws,rec,notes,wx=m.writer.replay_write(root,m,DP,WL,WR)
    need(ws["write_attempts"]==N and ws["stored_sketches"]==97 and
         ws["missing_sketches"]==3 and ws["write_status_counts"]=={"stored":97,"over_byte_cap":3} and
         ws["generation_status_counts"]=={"generated":100} and
         set(wx.payloads)==set(rec)=={z["M_sha256"] for z in selection},"Completed writer replay")
    writer_costs={j["M_sha256"]:dict(M_sha256=j["M_sha256"],
                  writer_request_body_bytes=j["serialized_body_bytes"],writer_attempts=1,
                  writer_status=rec[j["M_sha256"]]["status"],note_block_bytes=rec[j["M_sha256"]]["note_block_bytes"])
                  for j in wx.jobs}
    need(len(writer_costs)==N and sum(z["writer_request_body_bytes"] for z in writer_costs.values())==
         ws["writer_request_serialized_body_bytes"],"Writer ledger coverage")
    return SimpleNamespace(panel=panel,dispositions=dispositions,summary=s,protocol=protocol,
                           payloads=wx.payloads,notes=notes,writer_costs=writer_costs,
                           key_digest=key_digest,writer_summary=ws)


def validate_pair(y):
    need(set(y)=={"panel_id","domain","component_sha256","M_sha256","displays"} and
         set(y["displays"])==set(FORMATS),"Display-only paired schema")
    d2,d4=(y["displays"][k] for k in FORMATS)
    for k,z in zip(FORMATS,(d2,d4)):
        need(set(z)=={"question","options"} and isinstance(z["question"],str) and z["question"].strip()
             and set(z["options"])==set(LABELS[:int(k)]) and
             all(isinstance(t,str) and t.strip() for t in z["options"].values()) and
             len(set(z["options"].values()))==int(k),"Exact display schema")
    need(d2["question"]==d4["question"] and set(d2["options"].values())<=set(d4["options"].values()),
         "Paired native question and exact option subset")


def validate_panel(m,panel,dispositions,byid):
    need(len(dispositions)==len(byid)==N and set(dispositions)==set(byid) and
         len(panel)==ELIGIBLE and set(panel)=={p for p,z in dispositions.items() if z["disposition"]=="eligible"},
         "Keep every locked image and exclude whole pairs only")
    need(dict(Counter(z["disposition"] for z in dispositions.values()))==EXPECTED and
         {d:dict(Counter(z["disposition"] for z in dispositions.values() if z["domain"]==d))
          for d in m.c.DOMAINS}==EXPECTED_DOMAIN,"Frozen attrition replay")
    for pid,row in dispositions.items():
        need(row["panel_id"]==pid and all(row[k]==byid[pid][k] for k in ("domain","component_sha256","M_sha256")),
             "Disposition/selection identity")
    for pid,y in panel.items():
        validate_pair(y)
        need(y["panel_id"]==pid and all(y[k]==byid[pid][k] for k in ("domain","component_sha256","M_sha256")),
             "Display/selection identity")
    need(len({y["M_sha256"] for y in panel.values()})==ELIGIBLE,"Distinct eligible images")


def note_block(m,note):
    need(isinstance(note,str) and 0<len(note.encode("utf-8"))<=512,"Exact stored note")
    b=m.w.block({"I0":note})
    need(b==m.d.NOTE_HEADER+enc({"I0":note}).decode("utf-8"),"Pinned Step35 note renderer")
    return b


def make(m,pr,display,note,img,arm):
    """Only display, frozen note and target image enter the body. No keys."""
    need(arm in ARMS and isinstance(img,bytes) and img[:2]==b"\xff\xd8","Endpoint media")
    e=pr["endpoints"];background=e["fixed_background"]
    block=note_block(m,note) if arm=="S" else ""
    images=[img] if arm=="M" else []
    prompt=(e["task"]+"\n\nHistorical background (JSON):\n"+enc(background).decode("utf-8")+
            "\n\nAvailable image attachments in order: "+("attachment 1 = I0" if images else "none")+
            block+"\n\nQuestion and displayed options (JSON):\n"+enc(display).decode("utf-8")+"\nAnswer:")
    ident=pr["model"]
    b=dict(model=ident["tag"],messages=[dict(role="user",content=prompt,
                 images=[base64.b64encode(z).decode("ascii") for z in images])],
           options=ident["options"].copy(),stream=ident["stream"],think=ident["think"],
           truncate=ident["truncate"],shift=ident["shift"],keep_alive=ident["keep_alive"])
    bg=len(enc(background));nb=len(block.encode("utf-8"));ib=sum(map(len,images))
    c=dict(background_bytes=bg,note_block_bytes=nb,image_bytes=ib,memory_bytes=bg+nb+ib,
           prompt_bytes=len(prompt.encode("utf-8")),serialized_body_bytes=len(enc(b)),
           attachment_hashes=[sha(z) for z in images],display_sha256=sha(enc(display)))
    return b,c


def verify_body(m,pr,j,b):
    root=pr["model"];msg=b["messages"][0]
    need(set(b)=={"model","messages","options","stream","think","truncate","shift","keep_alive"} and
         b["model"]==root["tag"] and b["options"]==root["options"] and b["keep_alive"]==root["keep_alive"] and
         all(b[k] is root[k] for k in ("stream","think","truncate","shift")) and
         len(b["messages"])==1 and set(msg)=={"role","content","images"} and msg["role"]=="user",
         "Exact frozen request identity")
    images=[base64.b64decode(z,validate=True) for z in msg["images"]]
    need(sha(enc(b))==j["request_sha256"] and len(enc(b))==j["serialized_body_bytes"] and
         len(msg["content"].encode("utf-8"))==j["prompt_bytes"] and
         sum(map(len,images))==j["image_bytes"] and
         [sha(z) for z in images]==j["attachment_hashes"] and
         j["attachment_hashes"]==([j["M_sha256"]] if j["arm"]=="M" else []) and
         j["memory_bytes"]==j["background_bytes"]+j["note_block_bytes"]+j["image_bytes"]<=CAP and
         (j["note_block_bytes"]>0)==(j["arm"]=="S"),"Exact endpoint cost or image binding")


def schedule(m,pr,panel,notes,payloads,cap=CAP):
    jobs=[];bodies={};routes={k:[] for k in FORMATS}
    need(0<cap<=CAP,"Logical cap")
    bg=len(enc(pr["endpoints"]["fixed_background"]))
    for pid,y in sorted(panel.items()):
        validate_pair(y)
        h=y["M_sha256"];img=payloads[h];note=notes.get(h)
        need(sha(img)==h and bg<=cap,"Fixed background or target JPEG mismatch")
        sf=note is not None and bg+len(note_block(m,note).encode("utf-8"))<=cap
        mf=bg+len(img)<=cap
        movable=sf and mf
        base="S" if sf else "D";direct="M" if mf else base
        for k in FORMATS:
            display=y["displays"][k]
            options=[display["options"][a] for a in LABELS[:int(k)]]
            flag=None
            if movable:
                feature=m.d.support(note,options,m.rule.tokens)
                need(all(m.d.support(note,list(p),m.rule.tokens)==feature for p in permutations(options)),
                     "Frozen lexical rule permutation invariance")
                if k=="2":
                    original=m.rule.support(note,dict(zip("AB",options)))
                    need(original["exclusive_full_support"]==feature["exclusive_full_support"],"Parent binary equivalence")
                flag=feature["exclusive_full_support"]
            cand=("S" if flag else "M") if movable else direct
            ep={}
            for arm in ARMS:
                if (arm=="S" and not sf) or (arm=="M" and not mf):
                    continue
                b,c=make(m,pr,display,note,img,arm)
                need(c["memory_bytes"]<=cap,"Feasible physical slot")
                rh=sha(enc(b));g=sha(enc(["captionqa-step48c6-endpoint-v1",pid,k,arm,rh]))
                j=dict(group=g,panel_id=pid,format=k,domain=y["domain"],M_sha256=h,
                       arm=arm,request_sha256=rh,**c)
                verify_body(m,pr,j,b)
                need(g not in bodies,"Physical group collision")
                ep[arm]={q:j[q] for q in ("group","request_sha256","memory_bytes","serialized_body_bytes",
                    "prompt_bytes","background_bytes","note_block_bytes","image_bytes","display_sha256")}
                bodies[g]=b;jobs.append(j)
            need(len({v["display_sha256"] for v in ep.values()})==1 and
                 len({v["request_sha256"] for v in ep.values()})==len(ep),"Exact matched display and distinct actual arms")
            # S fallback is an alias of precisely the D physical group, not a new attempt.
            logical={"D":ep["D"]["group"],"S":ep[base]["group"],"M":ep["M"]["group"] if mf else None}
            routes[k].append(dict(panel_id=pid,format=k,domain=y["domain"],M_sha256=h,
                 S_feasible=sf,M_feasible=mf,movable=movable,base=base,direct=direct,candidate=cand,
                 exclusive_support=flag,S_aliased_to_D=not sf,endpoints=ep,logical_groups=logical))
    jobs.sort(key=lambda j:(sha(enc(["captionqa-step48c6-order-v1",j["group"],j["request_sha256"]])),j["group"]))
    need(len(jobs)==len(bodies)==sum(len(r["endpoints"]) for rs in routes.values() for r in rs)<=6*len(panel),
         "Paired endpoint slots")
    return SimpleNamespace(jobs=jobs,bodies=bodies,routes=routes)


def conditional_null(routes,seed,draws=DRAWS):
    """PCG64 exact within-domain subsets, then deterministic integer byte rejection."""
    need(type(draws) is int and draws>0,"Fixed number of random draws")
    rows=sorted(routes,key=lambda r:r["panel_id"])
    need(len({r["panel_id"] for r in rows})==len(rows),"Unique null images")
    mov=[r for r in rows if r["movable"]]
    pools=defaultdict(list)
    for i,r in enumerate(mov):
        need(r["direct"]=="M" and r["candidate"] in ("S","M"),"Movable route")
        pools[r["domain"]].append(i)
    for r in rows:
        if not r["movable"]:need(r["candidate"]==r["direct"],"Fixed route")
    cost=lambda r,a:r["endpoints"][a]["serialized_body_bytes"]
    direct=sum(cost(r,r["direct"]) for r in rows)
    candidate=sum(cost(r,r["candidate"]) for r in rows)
    delta=np.array([cost(r,"S")-cost(r,"M") for r in mov],dtype=np.int64)
    selected=np.array([r["candidate"]=="S" for r in mov],dtype=bool)
    need(candidate==direct+int(delta[selected].sum()),"Exact candidate total")
    rng=np.random.Generator(np.random.PCG64(seed))
    choices=np.zeros((draws,len(mov)),dtype=bool)
    strata=[]
    for dom,pool in sorted(pools.items()):
        k=int(selected[pool].sum());n=len(pool)
        if k==n:
            choices[:,pool]=True
        elif k:
            # Every row is an independent permutation, unlike rng.permutation
            # on a matrix. First k values form a uniform size-k subset.
            idx=rng.permuted(np.broadcast_to(np.arange(n,dtype=np.int64),(draws,n)),axis=1)[:,:k]
            choices[np.arange(draws)[:,None],np.asarray(pool,dtype=np.int64)[idx]]=True
        need(np.all(choices[:,pool].sum(axis=1)==k),"Exact within-domain count in every draw")
        strata.append(dict(domain=dom,movable_count=n,candidate_voluntary_S=k,
                           panel_ids=[mov[i]["panel_id"] for i in pool],
                           subset_count=str(math.comb(n,k))))
    costs=direct+choices.astype(np.int64)@delta
    accepted=costs<=candidate
    n=int(accepted.sum())
    counts=choices[accepted].sum(axis=0,dtype=np.int64)
    for st in strata:
        pool=pools[st["domain"]]
        need(int(counts[pool].sum())==n*st["candidate_voluntary_S"],"Exact accepted quotas")
    nondegenerate=bool(n and np.any((counts>0)&(counts<n)))
    pack=np.packbits(choices,axis=1,bitorder="little").tobytes()
    mask=np.packbits(accepted,bitorder="little").tobytes()
    meta=dict(draws=draws,seed=seed,numpy_version=np.__version__,accepted_draws=n,
         acceptance_fraction=n/draws,min_accepted_draws=MIN_ACCEPTED,conditional_draw_gate_met=n>=MIN_ACCEPTED,
         nondegenerate=nondegenerate,movable_count=len(mov),mc_alpha=ALPHA,mc_locked_N=N,
         mc_allowance=math.sqrt(math.log(4*N/ALPHA)/(2*n)) if n else None,
         direct_query_body_bytes=direct,candidate_query_body_bytes=candidate,
         accepted_min_bytes=int(costs[accepted].min()) if n else None,
         accepted_max_bytes=int(costs[accepted].max()) if n else None,
         accepted_sum_bytes=int(costs[accepted].sum(dtype=np.int64)),
         accepted_mean_bytes=int(costs[accepted].sum(dtype=np.int64))/n if n else None,
         stratum_rows=strata,movable_panel_ids=[r["panel_id"] for r in mov],
         accepted_S_selection_counts={r["panel_id"]:int(counts[i]) for i,r in enumerate(mov)},
         p_i={r["panel_id"]:int(counts[i])/n if n else None for i,r in enumerate(mov)},
         packed_draws_sha256=sha(pack),packed_accept_mask_sha256=sha(mask),
         packed_draws_shape=[draws,len(mov)],packed_row_bytes=(len(mov)+7)//8,
         packed_bitorder="little",
         sampling="PCG64; domain then sorted panel ID; independently permuted rows, first k; all/none fixed; integer body-byte rejection. No adaptive extension.")
    return meta,pack,mask


def summarize_costs(r,ledger):
    result={}
    for k in ("D","S","M"):
        rr=[(a, a["endpoints"][k]) for a in r if k in a["endpoints"]]
        result[k]=dict(physical_questions=len(rr),
           **{f+"_total":sum(e[f] for _,e in rr) for f in ("memory_bytes","serialized_body_bytes","prompt_bytes","background_bytes","note_block_bytes","image_bytes")})
    # D/S alias counted transparently in routes rather than duplicated generation.
    c=sum(a["endpoints"][a["candidate"]]["serialized_body_bytes"] for a in r)
    d=sum(a["endpoints"][a["direct"]]["serialized_body_bytes"] for a in r)
    policy={}
    for p in ("candidate","direct"):
        notes={a["M_sha256"] for a in r if a[p]=="S"}
        policy[p]=dict(distinct_notes_used=len(notes),note_M_hashes=sorted(notes),
                       selected_note_writer_body_bytes=sum(ledger[h]["writer_request_body_bytes"] for h in notes))
    return result,policy,c,d


def assemble(m,z):
    x=schedule(m,z.protocol,z.panel,z.notes,z.payloads)
    n=len(z.panel);ns={};bs={};byfmt={}
    for k in FORMATS:
        rr=x.routes[k];nu,packed,mask=conditional_null(rr,SEEDS[k]);ns[k]=nu
        bs["conditional_"+k+"_draws_packed.bin"]=packed
        bs["conditional_"+k+"_accept_mask.bin"]=mask
        costs,policy,cb,db=summarize_costs(rr,z.writer_costs)
        need((cb,db)==(nu["candidate_query_body_bytes"],nu["direct_query_body_bytes"]),"Policy and null costs")
        byfmt[k]=dict(eligible_questions=n,S_feasible=sum(a["S_feasible"] for a in rr),
             M_feasible=sum(a["M_feasible"] for a in rr),movable=nu["movable_count"],
             fixed=n-nu["movable_count"],S_aliased_to_D=sum(a["S_aliased_to_D"] for a in rr),
             candidate_routes=dict(Counter(a["candidate"] for a in rr)),direct_routes=dict(Counter(a["direct"] for a in rr)),
             candidate_voluntary_S=sum(a["movable"] and a["candidate"]=="S" for a in rr),
             physical_endpoint_slots=sum(len(a["endpoints"]) for a in rr),
             accepted_conditional_draws=nu["accepted_draws"],conditional_draw_gate_met=nu["conditional_draw_gate_met"],
             conditional_distribution_nondegenerate=nu["nondegenerate"],acceptance_fraction=nu["acceptance_fraction"],
             conditional_null_seed=nu["seed"],mc_allowance=nu["mc_allowance"],
             domain_matched_counts=[{q:v for q,v in a.items() if q!="panel_ids"} for a in nu["stratum_rows"]],
             query_body_bytes_candidate=cb,query_body_bytes_direct=db,
             conditional_expected_query_body_bytes=nu["accepted_mean_bytes"],
             warm_query_body_byte_saving_ratio=1-cb/db,feasible_endpoint_costs=costs,
             **{p+"_distinct_notes_used":v["distinct_notes_used"] for p,v in policy.items()},
             **{p+"_used_note_writer_body_bytes":v["selected_note_writer_body_bytes"] for p,v in policy.items()})
    r2={a["panel_id"]:a for a in x.routes["2"]};r4={a["panel_id"]:a for a in x.routes["4"]}
    need(set(r2)==set(r4)==set(z.panel) and all(
         (r2[p]["S_feasible"],r2[p]["M_feasible"],r2[p]["direct"])==
         (r4[p]["S_feasible"],r4[p]["M_feasible"],r4[p]["direct"]) for p in r2),"Paired evidence feasibility")
    flips=Counter(r2[p]["candidate"]+"->"+r4[p]["candidate"] for p in r2)
    movable_flips=Counter(r2[p]["candidate"]+"->"+r4[p]["candidate"] for p in r2 if r2[p]["movable"])
    gate=n>=MIN and all(v["conditional_draw_gate_met"] and v["nondegenerate"] for v in ns.values())
    e=sum(v["mc_allowance"] for v in ns.values()) if all(v["mc_allowance"] is not None for v in ns.values()) else None
    summary=dict(status="step48c6_captionqa_paired_routes_locked_authorization_pending" if gate else
         "step48c6_captionqa_conditional_gate_failed_no_inference",
         script_sha256=own(),design_manifest_sha256=DP,write_lock_manifest_sha256=WL,write_run_manifest_sha256=WR,
         binding_manifest_sha256=BP,verification_run_manifest_sha256=VP,decision_manifest_sha256=DEC,
         decision_key_member_sha256=z.key_digest,locked_components=N,complete_verified_pairs=n,
         excluded_pairs=N-n,eligible_questions_per_format=n,minimum_complete_pairs=MIN,
         dispositions=z.summary["dispositions"],by_domain=z.summary["by_domain"],
         paired_formats=["2","4"],by_format=byfmt,route_flips_2_to_4=dict(flips),
         movable_route_flips_2_to_4=dict(movable_flips),
         logical_memory_cap_bytes=CAP,paired_equal_evidence_feasibility=True,
         conditional_draws_per_format=DRAWS,minimum_accepted_per_format=MIN_ACCEPTED,
         conditional_null_seeds=SEEDS,numpy_version=np.__version__,combined_mc_allowance=e,
         preinference_sample_count_gate_met=n>=MIN,all_preinference_gates_met=gate,
         logical_arm_cells=6*n,logical_S_D_alias_cells=sum(a["S_aliased_to_D"] for rr in x.routes.values() for a in rr),
         unavailable_M_cells=sum(not a["M_feasible"] for rr in x.routes.values() for a in rr),
         physical_attempt_slots=len(x.jobs),unique_request_body_hashes=len({j["request_sha256"] for j in x.jobs}),
         maximum_generation_ceiling=6*n,generation_authorization_required=len(x.jobs) if gate else 0,
         judge_authorization_required=0,model_identity=z.protocol["model"],
         original_writer_attempts=z.writer_summary["write_attempts"],
         original_writer_query_body_bytes=z.writer_summary["writer_request_serialized_body_bytes"],
         original_writer_stored_notes=z.writer_summary["stored_sketches"],
         writer_note_values_replayed=len(z.notes),
         sealed_native_questions_bound=n,display_question_occurrences_decoded=2*n,
         display_option_occurrences_decoded=6*n,new_source_qa_projection=False,
         private_answer_key_separate=True,answer_key_member_integrity_verified_without_decoding=True,
         option_permutation_invariant=True,parent_binary_rule_equivalent=True,
         per_query_routes_locked=True,endpoint_requests_locked=True,
         matched_null_locked_before_endpoint_outcomes=True,all_scheduled_requests_fit_logical_cap=True,
         scope="Local model-assisted selected panel; gate lock only, not endpoint outcome or positive primary evidence. Byte costs are canonical serialized request bytes, not runtime tokens or wall time. Original writer costs separate; no all-cost dominance.",
         **FLAGS)
    proto=dict(version="step48c6_captionqa_paired_route_lock_v1",script_sha256=own(),
         source_manifests=dict(design=DP,write_lock=WL,write_run=WR,binding=BP,verification_run=VP,decision=DEC),
         source_scripts={str(C5):C5_SHA,str(WRITER):WRITER_SHA,str(m.d.RULE):m.d.RULE_PIN},
         frozen_design=z.protocol,
         renderer="Canonical UTF-8 JSON fixed background and exact displayed question/options. Same task and framing for D/S/M. S uses exact pinned Step35 I0 note block; M uses exact pinned decoded M JPEG with attachment alias I0. No other history. No key or reviewer output.",
         sampling="Sorted domain and panel ID; NumPy PCG64 Generator.permuted independent rows, first k, deterministic all/none groups; fixed seeds; exact byte ceiling; packed choices and accept masks retained. Version recorded; no resampling.",
         scoring_key_contract="Key member remains only in original pinned C5 decision; no semantic decoding or copy in C6. Future scoring alone may join keys after endpoint requests/routes frozen.",
         scheduling="Distinct feasible arms per image and format; S fallback aliases D; absent M no endpoint; no cross-format/image sharing, deterministic salted group/request hash order. No retry.",
         primary_gate="Both conditional populations nondegenerate plus minimum sample/accepted counts; no endpoint calls authorized by this script. No substitute primary.",
         **FLAGS)
    files={"summary.json":enc(summary),"protocol.json":enc(proto),"routes_private.json":enc(x.routes),
           "jobs_private.json":enc(x.jobs),"endpoint_bodies_private.json":enc(x.bodies),
           "conditional_nulls_private.json":enc(ns),"dispositions_private.json":enc(z.dispositions),
           "writer_cost_bindings_private.json":enc(z.writer_costs),**bs}
    x.info=summary;x.files=files;x.nulls=ns
    return x


def prepare(root,m,pin):
    return assemble(m,read_panel(root,m,pin))


def lock(root,m,pin,authorized,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1" and authorized==ELIGIBLE,
         "Confirm local noncommercial research, HF_HUB_OFFLINE=1, and exactly 89 sealed display pairs")
    need(not any(any((root/BASE).glob("captionqa_step48c"+str(i)+"_*")) for i in range(7,10)),
         "Preserve downstream artifacts")
    m.scout.empty_out(root/OUT)
    x=prepare(root,m,pin)
    return dict(x.info,route_lock_manifest_sha256=m.scout.seal(root/OUT,x.files))


def replay_lock(root,m,pin,route_pin):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Offline lock replay")
    x=prepare(root,m,pin)
    need(x.files==m.scout.read_seal(root/OUT,route_pin,set(x.files)),"Exact route lock replay mismatch")
    return x


def rejects(fn):
    try:fn()
    except (ValueError,AssertionError,KeyError):return
    raise ValueError("Expected guard failure")


def selftest(m):
    pr=m.c.protocol(m.d)
    # No real payloads, source QA, answer keys, or endpoints.
    panel={};notes={};payloads={}
    opts4={"A":"red chair","B":"blue table","C":"yellow lamp","D":"purple rug"}
    for i in range(1,9):
        pid=f"P{i:03d}";img=b"\xff\xd8"+bytes([i])*500+ b"\xff\xd9";h=sha(img)
        display={"2":{"question":"What is shown?","options":{"A":"red chair","B":"blue table"}},
                 "4":{"question":"What is shown?","options":opts4.copy()}}
        panel[pid]=dict(panel_id=pid,domain="natural" if i<=4 else "document",
                        component_sha256=sha(pid.encode()),M_sha256=h,displays=display)
        payloads[h]=img
        if i!=8:notes[h]="red chair" if i%2 else "red chair yellow lamp"
    x=schedule(m,pr,panel,notes,payloads)
    need(len(x.jobs)==46 and all(rr[-1]["logical_groups"]["D"]==rr[-1]["logical_groups"]["S"] for rr in x.routes.values()),
         "Exact missing S/D alias")
    need(x.routes["2"][1]["candidate"]=="S" and x.routes["4"][1]["candidate"]=="M","Option-set gate flip")
    need(all("answer_keys_private.json" not in b for b in x.bodies.values()),"No key field")
    y=schedule(m,pr,dict(reversed(list(panel.items()))),notes,payloads)
    need(x.jobs==y.jobs and x.bodies==y.bodies and x.routes==y.routes,"Order/key-independent display construction")
    bad=dict(panel["P001"],answer="A")
    rejects(lambda:validate_pair(bad))
    # Small cap: all M infeasible, some S feasible, fixed route = direct.
    small=schedule(m,pr,panel,notes,payloads,cap=300)
    need(all(not r["M_feasible"] and not r["movable"] and r["candidate"]==r["direct"]
             for rr in small.routes.values() for r in rr),"M infeasible fixed route")
    for rr in small.routes.values():
        meta,_,_=conditional_null(rr,1,64)
        need(meta["accepted_draws"]==64 and not meta["nondegenerate"],"All-fixed degenerate distribution")
    # Known exact conditional distribution: 1 selected in each domain; three out
    # of four combinations meet ceiling. Check every draw and frequency.
    def row(p,dom,s,m,c):
        return dict(panel_id=p,domain=dom,movable=True,direct="M",candidate=c,
                    endpoints={"S":{"serialized_body_bytes":s},"M":{"serialized_body_bytes":m}})
    rr=[row("P1","a",1,11,"S"),row("P2","a",1,6,"M"),
        row("P3","b",1,11,"M"),row("P4","b",1,6,"S")]
    v,b,mask=conditional_null(rr,SEEDS["2"])
    need((v,b,mask)==conditional_null(list(reversed(rr)),SEEDS["2"]),"Deterministic 100000 draw replay")
    choices=np.unpackbits(np.frombuffer(b,dtype=np.uint8).reshape(DRAWS,1),axis=1,bitorder="little")[:,:4]
    ac=np.unpackbits(np.frombuffer(mask,dtype=np.uint8),bitorder="little")[:DRAWS].astype(bool)
    delta=np.array([-10,-5,-10,-5]);cost=34+choices.astype(np.int64)@delta
    need(np.array_equal(ac,cost<=19) and v["accepted_draws"]==int(ac.sum()) and
         v["nondegenerate"] and abs(v["acceptance_fraction"]-.75)<.015 and
         abs(v["p_i"]["P1"]-2/3)<.015 and v["mc_allowance"]==math.sqrt(math.log(4*N/ALPHA)/(2*v["accepted_draws"])),
         "Exact byte rejection and known three-of-four null")
    # All k=0 or n, identical assignment every draw -> cannot declare evidence.
    deg=[dict(r,candidate="M") for r in rr]
    need(not conditional_null(deg,2,100)[0]["nondegenerate"],"Degenerate quota guard")
    ledger={h:dict(writer_request_body_bytes=1000,writer_attempts=1) for h in payloads}
    synthetic=SimpleNamespace(panel=panel,notes=notes,payloads=payloads,writer_costs=ledger,
        dispositions={p:{"disposition":"eligible"} for p in panel},protocol=pr,
        summary={"dispositions":{"eligible":8},"by_domain":{}},key_digest="a"*64,
        writer_summary={"write_attempts":8,"writer_request_serialized_body_bytes":8000,"stored_sketches":7})
    a=assemble(m,synthetic)
    need(a.jobs==x.jobs and len(a.files)==12 and not a.info["all_preinference_gates_met"] and
         a.info["generation_authorization_required"]==0 and "answer_keys_private.json" not in a.files,
         "Complete lock assembly and failed sample gate")
    with TemporaryDirectory() as td:
        q=Path(td)/"assembled";h=m.scout.seal(q,a.files)
        need(m.scout.read_seal(q,h,a.files)==a.files,"Whole lock seal replay")
        p=Path(td)/"seal";files={"a.json":enc(v),"draws.bin":b,"mask.bin":mask}
        h=m.scout.seal(p,files);need(m.scout.read_seal(p,h,files)==files,"Manifest roundtrip")
        rejects(lambda:m.scout.seal(p,files));(p/"mask.bin").write_bytes(b"bad")
        rejects(lambda:m.scout.read_seal(p,h,files))
    return dict(status="step48c6_captionqa_route_lock_self_test_passed",synthetic_pairs=8,
                synthetic_physical_slots=len(x.jobs),actual_pinned_dependencies=True,paired_option_set_gate_flip=True,
                private_keys_absent_from_route_schema=True,all_option_permutations=True,parent_binary_rule_equivalent=True,
                paired_fallback_and_alias_checks=True,exact_request_bytes=True,known_conditional_distribution=True,
                deterministic_100000_draws=True,nondegenerate_gate=True,frozen_MC_allowance=True,
                complete_synthetic_lock_seal=True,failed_sample_gate_stops_inference=True,
                manifest_tamper_and_overwrite_guard=True,**FLAGS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","lock","replay"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--decision-manifest")
    p.add_argument("--route-lock-manifest")
    p.add_argument("--authorize-route-pairs",type=int)
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();root=a.root.resolve();m=deps(root)
    if a.action=="self-test":r=selftest(m)
    elif a.action=="lock":r=lock(root,m,a.decision_manifest,a.authorize_route_pairs,a.confirm_local_noncommercial_research)
    else:
        need(a.confirm_local_noncommercial_research and a.authorize_route_pairs is None,"Offline replay scope")
        x=replay_lock(root,m,a.decision_manifest,a.route_lock_manifest)
        r=dict(x.info,route_lock_manifest_sha256=a.route_lock_manifest,exact_lock_replayed=True)
    print(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":main()
