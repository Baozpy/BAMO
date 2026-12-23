#!/usr/bin/env python3
"""BAMO Step49F: frozen later visits 2,3,4, local development only.
Replay Step49E, reuse its exact notes and media, lock old-gate routes before
later outcomes, execute exact durable attempt schedule, then pair scores.
No new writing, fitting, model judge, sample extension, or source export.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from collections import Counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import zipfile

BASE=Path("results/step33")
SRC=Path("experiments/step33")
LOCK=BASE/"captionqa_step49f_later_stage_lock_v1"
RUN=BASE/"captionqa_step49f_later_stage_run_v1"
DEC=BASE/"captionqa_step49f_later_stage_analysis_v1"
E_SHA="7db183a7bc2eadf21c2d01504d2adadb4da2e3b0c2e7aa54164302588fee3b59"
EL="68dac07c8881316a0340bf0869beffab5473595955de1483ae10fbe44025ebda"
ER="3fb645614cfe06514e15f0390b242da0c68e2a54761d384c5ea65d520390f115"
ED="4deac4e634bb333c041f1c7b1d9e672d827af1987a955f81d88360fbd8720c3d"
N=20; H=4; Q=N*(H-1); LIMIT=262144
ARMS=("M","L","S_separate","S_joint")
POLICIES=("direct_M","direct_L","separate_gate","joint_gate","separate_all_S","joint_all_S")
PAIRS=(("joint_gate","separate_gate"),("joint_gate","direct_M"),("separate_gate","direct_M"),
       ("direct_L","direct_M"),("joint_all_S","separate_all_S"),
       ("separate_all_S","direct_M"),("joint_all_S","direct_M"))
DOMAIN={"document":6,"ecommerce":6,"embodiedai":4,"natural":4}
LABELS="ABCD"
SCOPE=dict(development_only=True, prospective_evidence=False, primary_evaluated=False,
           primary_positive_evidence=False, independent_replication=False, independent_human_gold=False,
           no_further_expansion=True, prior_failed_gate_preserved=True, previous_step48_primary_changed=False,
           method_frozen_for_new_test=False, calibration_authorized=False, risk_guarantee_claimed=False,
           official_evaluator_reproduced=False, context_truncation_certified=False, runtime_fit_verified=False,
           judge_calls=0, network_downloads=0, new_sketch_writes=0,
           original_results_changed=False, original_labels_changed=False, source_dataset_modified=False,
           raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
           old_per_item_endpoint_values_read=0)

def need(c,msg):
    if not c: raise ValueError(msg)

def enc(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def own(): return sha(Path(__file__).read_bytes())
def module(path,pin,name):
    need(path.is_file() and not path.is_symlink() and sha(path.read_bytes())==pin,"Pinned source mismatch: "+str(path))
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
    sys.modules[name]=m;s.loader.exec_module(m);return m

def deps(root):
    e=module(root/SRC/"run_step49e_joint_write_first_stage.py",E_SHA,"_bamo49f_e")
    m=e.deps(root)
    m.e=e
    m.rule=module(root/m.design.SUPPORT,m.design.SUPPORT_PIN,"_bamo49f_rule")
    need(m.design.SUPPORT_PIN==m.d.RULE_PIN and e.N==N and e.DOMAIN==DOMAIN and m.d2.H==H and
         e.LIMIT==LIMIT and sha(enc(m.d2.protocol(m)))==e.PP,"Frozen old gate or protocol mismatch")
    return m

def pins(m):
    return dict(script_sha256=own(),first_stage_script_sha256=E_SHA,first_stage_lock_manifest_sha256=EL,
                first_stage_run_manifest_sha256=ER,first_stage_decision_manifest_sha256=ED,
                design_manifest_sha256=m.e.DP,protocol_sha256=m.e.PP,selection_sha256=m.e.SP,
                binding_manifest_sha256=m.e.BP,verification_run_manifest_sha256=m.e.VP,
                native_decision_manifest_sha256=m.e.CP,lexical_gate_sha256=m.design.SUPPORT_PIN)

def check_e(s):
    need(s["status"]=="step49e_first_stage_gate_passed_later_lock_pending" and s["first_stage_gate_met"] and
         all(s["checks"].values()) and not s["failed_checks"] and s["eligible_episodes"]==20 and
         s["physical_first_stage_slots"]==80 and s["valid_joint_sketches"]==20 and
         s["sketch_dispositions"]=={"J1":{"stored":20},"W_separate":{"stored":20}} and
         s["correct_bounds"]=={"M1":[19,19],"L1":[12,12],"J1":[18,18]} and
         s["joint_minus_M_net_correct_bounds"]==[-1,-1] and s["M_correct_J_wrong_bounds"]==[1,1] and
         s["retained_sketch_utf8_bytes"]=={"J1":6444,"W_separate":7021} and
         s["receipt_saving_fraction"]==0.08335426673031654 and
         s["later_stage_maximum_if_separately_locked"]==240 and not s["later_stage_authorized"],"Step49E actual gate differs")

def parents(root,m):
    e=m.e;x=e.parents(root,m);p=e.load_lock(root,m,x,EL)
    rs,t=e.read_run(root,m,p,EL,ER)
    # Replay Step49E first-visit evaluation exactly. It only opens Q1 keys.
    keys=e.load_keys(root,m,p,rs)
    expected=e.decision(m,p,rs,t,keys,EL,ER)
    raw=m.scout.read_seal(root/e.DEC,ED,set(expected))
    need(raw==expected,"Step49E decision replay mismatch")
    s=json.loads(raw["summary.json"]);check_e(s)
    need(len(rs)==80 and all(z["status"]=="generated" for z in rs.values()),"Unexpected first receipt status")
    notes=json.loads(raw["notes_private.json"])
    fs=json.loads(raw["first_scores_private.json"])
    bind=m.scout.read_seal(root/m.d2.DEC,e.CP,e.DEC_FILES)
    panel=json.loads(bind["eligible_episodes_private.json"])
    # Hash-only verification of all later keys here. No semantic key extraction.
    need(sha(bind["answer_keys_private.json"])==p.info["key_member_sha256"],"Native key member changed")
    lowdata,_=m.old.tree_reader(root/e.LOCK,EL)
    low={ep:lowdata.get("L_"+ep+".jpg") for ep in x.first}
    later={}
    need(set(panel)==set(notes)==set(fs)==set(x.first) and len(panel)==N,"Later coverage")
    for ep,item in sorted(panel.items()):
        hi=x.first[ep]["M"]
        need(sha(hi)==p.index[ep]["M_sha256"]==item["M_sha256"],"M identity")
        l=low[ep];r=p.index[ep]
        need((sha(l) if l is not None else None)==r["L_sha256"],"L identity")
        items=item["questions"];need(len(items)==4 and items[0]["display"]==x.first[ep]["display"],"Ordered native questions")
        displays={}
        for visit in (2,3,4):
            q=items[visit-1];d=q["display"]
            need(q["turn"]==visit and q["query_id"]==m.d2.qid(ep,visit) and
                 set(d)=={"question","options"} and set(d["options"])==set(LABELS) and
                 all(isinstance(v,str) and v.strip() for v in [d["question"],*d["options"].values()]),"Later display")
            displays[visit]=d
        nn=notes[ep];need(set(nn)=={"J1","W_separate"},"Frozen note schema")
        later[ep]=dict(domain=item["domain"],M=hi,L=l,displays=displays,
                       notes={"S_separate":nn["W_separate"],"S_joint":nn["J1"]})
    return NS(later=later,first_plan=p,first_results=rs,first_scores=fs,first_summary=s,
              first_timing=t,key_hash=p.info["key_member_sha256"])

def physical(m,d,img,note,rep):
    body,cost=m.c6.make(m,m.pr,d,note,img,rep)
    if cost["memory_bytes"]>LIMIT:return None
    m.c6.verify_body(m,m.pr,dict(cost,arm=rep,M_sha256=sha(img),request_sha256=sha(enc(body))),body)
    return body,cost

def schedule(m,later):
    # Outcome-free: only exact frozen notes, current display and images enter.
    need(len(later)==N and Counter(r["domain"] for r in later.values())==DOMAIN,"Episode scope")
    jobs=[];bodies={};routes={}
    order=sorted(later,key=lambda ep:(sha(enc(["49f-episode-order-v1",ep])),ep))
    for t in (2,3,4):
        local={}
        for ep in order:
            src=later[ep];d=src["displays"][t];hi=src["M"];lo=src["L"];qid=m.d2.qid(ep,t)
            need(set(src)=={"domain","M","L","displays","notes"} and set(src["notes"])==set(ARMS[2:]),"Route input isolation")
            r=dict(episode_id=ep,turn=t,domain=src["domain"],groups={},fallback_reasons={},features={},selected={})
            opts=[d["options"][a] for a in LABELS]
            candidates={"M":physical(m,d,hi,None,"M")}
            need(candidates["M"] is not None,"Infeasible M")
            candidates["L"]=physical(m,d,lo,None,"M") if lo is not None else None
            for a,n in src["notes"].items():
                need(n is None or m.e.note(n)==(n,"stored"),"Missing or nonexact note")
                candidates[a]=physical(m,d,hi,n,"S") if n is not None else None
                ft=m.d.support(n,opts,m.rule.tokens) if n is not None else None
                if ft is not None:
                    need(all(ft==m.d.support(n,list(o),m.rule.tokens) for o in itertools.permutations(opts)),"Gate permutation invariance")
                r["features"][a]=ft
                r["selected"][a]=a if candidates[a] is not None and ft["exclusive_full_support"] else "M"
            by_hash={}
            for arm in ARMS:
                c=candidates[arm]
                if c is None:
                    r["groups"][arm]=r["groups"]["M"];r["fallback_reasons"][arm]="missing_or_infeasible"
                    continue
                b,cost=c;digest=sha(enc(b))
                if digest in by_hash:
                    r["groups"][arm]=by_hash[digest];r["fallback_reasons"][arm]="same_request_within_visit"
                    continue
                g=sha(enc(["step49f-v1",qid,arm,digest]))
                by_hash[digest]=g;r["groups"][arm]=g
                j=dict(group=g,query_id=qid,episode_id=ep,turn=t,domain=src["domain"],arm=arm,request_sha256=digest,**cost)
                need(g not in bodies,"Duplicate physical slot")
                bodies[g]=b;local[(ep,arm)]=j
            routes[qid]=r
        # Within each visit use the same fixed balanced Latin-style arm ordering as E;
        # rotate with visit index. Identical requests only coalesce within one query.
        for k,shift in enumerate((0,1,3,2),1):
            for i,ep in enumerate(order):
                a=ARMS[(i+shift+t-2)%4]
                if (ep,a) in local:jobs.append(dict(local[(ep,a)],order_round=k))
    need(len(routes)==Q and Q<=len(jobs)<=4*Q and len(bodies)==len(jobs) and
         set(bodies)=={g for r in routes.values() for g in r["groups"].values()},"Exact later schedule")
    return NS(jobs=jobs,bodies=bodies,routes=routes)

def lock_files(m,x):
    p=schedule(m,x.later)
    s=dict(status="step49f_later_stage_locked_generation_pending",**pins(m),**SCOPE,
           eligible_episodes=N,later_questions=Q,logical_arm_cells=4*Q,
           physical_slots=len(p.jobs),generation_authorization_required=len(p.jobs),
           maximum_later_attempts=240,physical_by_arm=dict(Counter(j["arm"] for j in p.jobs)),
           aliases=4*Q-len(p.jobs),alias_reasons=dict(Counter(a+":"+why for r in p.routes.values()
               for a,why in r["fallback_reasons"].items())),
           gate_selected_S={a:sum(r["selected"][a]==a for r in p.routes.values()) for a in ARMS[2:]},
           key_sha256=x.key_hash,order_sha256=sha(enc(p.jobs)),route_sha256=sha(enc(p.routes)),
           later_answer_key_values_decoded=0,first_stage_scores_replayed_only_for_gate=True,
           gate_inputs="Existing note and current four displayed options, pinned exclusive-support rule.",
           schedule="Visits 2,3,4; fixed episode hash and balanced arm rounds; no retries; same-body alias within query.",
           later_inference_authorized=False,evaluation_authorized=False,model_calls=0)
    p.info=s
    return p,{"summary.json":enc(s),"jobs_private.json":enc(p.jobs),"routes_private.json":enc(p.routes)}

def load_lock(root,m,x,pin):
    p,data=lock_files(m,x)
    need(m.scout.read_seal(root/LOCK,pin,set(data))==data,"Frozen plan replay mismatch")
    return p

def authorize(m,lp,n):
    return dict(**pins(m),later_stage_lock_manifest_sha256=lp,authorized_generation_attempt_slots=n,
                authorized_judge_calls=0,new_sketch_writes=0,local_noncommercial_research_confirmed=True,
                model_identity=m.design.MODEL)

def execute(m,out,p,api,verify,resume,verbose=True):
    used=m.e.audit_partial(m,out,p.jobs);need(resume or not used,"Resume only")
    rs={}
    for i,j in enumerate(p.jobs):
        g=j["group"];b=p.bodies[g]
        need(sha(enc(b))==j["request_sha256"],"Frozen request changed")
        if i>=used:verify()
        z=m.a.call_once(out,"generation",g,b,m.design.MODEL,api,
             lambda a,b,c:m.a.parse_generation(a,b,c,{"diag":m.diag}),resume,len(p.jobs))
        rs[g]=m.old.validate_result(z)
        if verbose and ((i+1)%10==0 or i+1==len(p.jobs)):
            print(json.dumps(dict(phase="later_visits",finalized_slots=i+1,total=len(p.jobs),
                                  later_answer_key_values_decoded=0)),flush=True)
    need(m.e.audit_partial(m,out,p.jobs)==len(p.jobs),"Journal coverage")
    return rs

def run_summary(m,p,lp,rs,t):
    need(set(rs)==set(p.bodies) and set(t)=={"started_epoch_ns","completed_epoch_ns","elapsed_seconds_including_pauses"} and
         type(t["started_epoch_ns"]) is int and type(t["completed_epoch_ns"]) is int and
         m.e.valid_time(t["elapsed_seconds_including_pauses"]) and
         t["elapsed_seconds_including_pauses"]==(t["completed_epoch_ns"]-t["started_epoch_ns"])/1e9,"Timing or receipt coverage")
    return dict(status="step49f_later_stage_run_complete_analysis_pending",**pins(m),**SCOPE,
                later_stage_lock_manifest_sha256=lp,physical_slots_finalized=len(rs),
                by_arm=p.info["physical_by_arm"],status_counts=dict(Counter(z["status"] for z in rs.values())),
                later_answer_key_values_decoded=0,model_calls=len(rs),later_inference_authorized=True,
                evaluation_authorized=False,batch_wall_seconds_including_pauses=t["elapsed_seconds_including_pauses"])

def read_run(root,m,p,lp,rp):
    data,r=m.old.tree_reader(root/RUN,rp);need(set(data)==m.e.expected_run(p.jobs),"Run member coverage")
    a=r("authorization.json");t=r("timing.json")
    need(a==dict(contract=authorize(m,lp,len(p.jobs)),started_epoch_ns=t["started_epoch_ns"]),"Authorization mismatch")
    rs={}
    for j in p.jobs:
        ip,zp=m.e.paths(j);rs[j["group"]]=m.e.validate_receipt(m,j,r(ip),r(zp))
    need(run_summary(m,p,lp,rs,t)==r("summary.json"),"Run summary replay")
    return rs,t

def run(root,m,p,lp,cap,resume,provider=None,verbose=True):
    need(Q<=cap==len(p.jobs)<=240,"Exact generation authorization")
    m.scout.empty_out(root/DEC)
    out=root/RUN
    need(not out.is_symlink() and not (out/"manifest.json").exists(),"Sealed run already exists")
    contract=authorize(m,lp,cap);api,verify=(provider or m.old.api_for)(m)
    if resume:
        m.e.audit_partial(m,out,p.jobs);au=m.a.read(out/"authorization.json")
        need(au["contract"]==contract and type(au["started_epoch_ns"]) is int,"Resume contract mismatch")
    else:
        m.scout.empty_out(out);verify()
        au=dict(contract=contract,started_epoch_ns=time.time_ns())
        with TemporaryDirectory(dir=out.parent,prefix=".49f-run-") as td:
            stage=Path(td)/"start";stage.mkdir(mode=0o700);m.a.journal(stage/"authorization.json",au);stage.rename(out)
    try:rs=execute(m,out,p,api,verify,resume,verbose)
    except m.a.Paused:
        u=m.e.audit_partial(m,out,p.jobs)
        return dict(status="step49f_paused_attempt_consumed_resume_only",attempt_slots_consumed=u,
                    remaining_attempt_slots=cap-u,resume_only=True,later_answer_key_values_decoded=0)
    tp=out/"timing.json"
    if tp.exists(): t=m.a.read(tp)
    else:
        end=time.time_ns();start=au["started_epoch_ns"]
        t=dict(started_epoch_ns=start,completed_epoch_ns=end,elapsed_seconds_including_pauses=(end-start)/1e9)
        m.a.journal(tp,t)
    verify();s=run_summary(m,p,lp,rs,t);m.a.save_equal(out/"summary.json",s)
    need({z.relative_to(out).as_posix() for z in out.rglob("*") if z.is_file()}==m.e.expected_run(p.jobs),"Run coverage")
    rp=m.a.seal(out);read_run(root,m,p,lp,rp)
    return dict(s,later_stage_run_manifest_sha256=rp)

def later_keys(raw,routes):
    pairs=re.findall(rb'"(R[0-9]{3}_Q[234])":"([ABCD])"',raw)
    z={k.decode():v.decode() for k,v in pairs}
    need(len(pairs)==len(z)==Q and set(z)==set(routes),"Later private key coverage")
    return z

def load_keys(root,m,x,p,rs):
    need(set(rs)==set(p.bodies),"No later key read before complete journal")
    raw=m.scout.read_seal(root/m.d2.DEC,m.e.CP,m.e.DEC_FILES)["answer_keys_private.json"]
    need(sha(raw)==x.key_hash,"Key member hash mismatch")
    return later_keys(raw,p.routes)

METRICS=("attempt_slots","serialized_request_bytes","image_bytes","logical_memory_bytes",
         "prompt_bytes","wall_seconds","total_duration_ns","prompt_eval_count",
         "prompt_eval_cached_count","eval_count","output_bytes")

def receipt_cost(m,j,z):
    c=dict(attempt_slots=1,serialized_request_bytes=j["serialized_body_bytes"],
           image_bytes=j["image_bytes"],logical_memory_bytes=j["memory_bytes"],prompt_bytes=j["prompt_bytes"])
    for k in METRICS[5:]:
        v=z.get(k) if k=="wall_seconds" else z.get("telemetry",{}).get(k)
        c[k]=v if m.e.valid_time(v) else None
    return c

def bound_sum(values):
    known=[v for v in values if v is not None]
    total=sum(known) if all(type(v) is int for v in known) else math.fsum(known)
    return dict(known_sum=total,missing=len(values)-len(known),
                complete_sum=total if len(known)==len(values) else None)

def totals(groups,ledger):
    return {k:bound_sum([ledger[g]["cost"][k] for g in groups]) for k in METRICS}

def diff_cost(a,b,ledger):
    # Alias cancellation is exact, even if a shared receipt has missing telemetry.
    coeff=Counter(a);coeff.subtract(b)
    out={}
    for metric in METRICS:
        known=[];pos=neg=0
        for g,n in sorted(coeff.items()):
            if not n:continue
            val=ledger[g]["cost"][metric]
            if val is None:
                if n>0:pos+=n
                else:neg-=n
            else:known.append(n*val)
        s=math.fsum(known)
        out[metric]=dict(known_signed_sum=s,missing_positive=pos,missing_negative=neg,
                         difference_bounds=[None if neg else s,None if pos else s])
    return out

def answer_metrics(groups,ledger,excluded_questions=0):
    a=[ledger[g]["interval"] for g in groups]
    n=len(a);lo=sum(v[0] for v in a);hi=sum(v[1] for v in a)
    return dict(questions=n,correct_bounds=[lo,hi],
                accuracy_bounds=[lo/n,hi/n] if n else None,
                explicit_UNKNOWN=sum(ledger[g]["answer"]=="UNKNOWN" for g in groups),
                unresolved=sum(v[0]!=v[1] for v in a),
                all_locked_question_accuracy_bounds=[lo/(n+excluded_questions),(hi+excluded_questions)/(n+excluded_questions)]
                    if n+excluded_questions else None)

def pair_answers(a,b,ledger):
    # a is candidate, b comparator; each pair is the same native question.
    need(len(a)==len(b),"Paired score scope")
    lo=hi=hl=hu=rl=ru=0
    shared=0
    for ga,gb in zip(a,b):
        if ga==gb:shared+=1;continue
        x=ledger[ga]["interval"];y=ledger[gb]["interval"]
        lo+=x[0]-y[1];hi+=x[1]-y[0]
        hl+=y[0]*(1-x[1]);hu+=y[1]*(1-x[0])
        rl+=x[0]*(1-y[1]);ru+=x[1]*(1-y[0])
    return dict(net_correct_bounds=[lo,hi],newly_wrong_bounds=[hl,hu],repaired_bounds=[rl,ru],
                shared_request_pairs=shared,questions=len(a))

def paths_for(x,p):
    paths={}
    for ep,first in sorted(x.first_plan.index.items()):
        fg=first["groups"];rows=[]
        for t in (2,3,4):
            r=p.routes[ep+"_Q"+str(t)]
            g=r["groups"]
            rows.append(dict(M=g["M"],L=g["L"],S_separate=g["S_separate"],S_joint=g["S_joint"],
                             separate_gate=g[r["selected"]["S_separate"]],joint_gate=g[r["selected"]["S_joint"]]))
        paths[ep]={}
        for pol in POLICIES:
            a=fg["L1"] if pol=="direct_L" else fg["J1"] if pol.startswith("joint") else fg["M1"]
            rkey={"direct_M":"M","direct_L":"L","separate_gate":"separate_gate","joint_gate":"joint_gate",
                  "separate_all_S":"S_separate","joint_all_S":"S_joint"}[pol]
            writer=[fg["W_separate"]] if pol.startswith("separate") else []
            paths[ep][pol]=dict(answers=[a]+[z[rkey] for z in rows],extra_writer=writer)
    return paths

def policy_group(paths,ids,pol,h,answer_only):
    result=[]
    for ep in ids:
        row=paths[ep][pol]
        result.extend(row["answers"][:h])
        if not answer_only:result.extend(row["extra_writer"])
    return result

def compare(paths,ids,ledger,h,a,b,excluded=0):
    aa=policy_group(paths,ids,a,h,True);bb=policy_group(paths,ids,b,h,True)
    cc=pair_answers(aa,bb,ledger);n=len(aa)
    lo,hi=cc["net_correct_bounds"]
    cc["accuracy_difference_pp_bounds"]=[100*lo/n,100*hi/n]
    cc["all_locked_accuracy_difference_pp_bounds"]=[100*(lo-excluded)/(n+excluded),
                                                     100*(hi+excluded)/(n+excluded)]
    c=policy_group(paths,ids,a,h,False);d=policy_group(paths,ids,b,h,False)
    costs=diff_cost(c,d,ledger)
    sa=totals(c,ledger);sb=totals(d,ledger)
    saving={}
    for k in METRICS:
        va=sa[k]["complete_sum"];vb=sb[k]["complete_sum"]
        saving[k]=None if va is None or vb is None or vb<=0 else 1-va/vb
    return dict(answers=cc,cost_difference_candidate_minus_reference=costs,cost_saving_fraction=saving)

def report(m,x,p,rs,t,keys,lp,rp):
    need(set(rs)==set(p.bodies) and set(keys)==set(p.routes),"Later score scope")
    ledger={}
    for j in x.first_plan.jobs:
        g=j["group"];ep=j["episode_id"];a=j["arm"];z=x.first_results[g]
        f=x.first_scores[ep]
        ledger[g]=dict(episode_id=ep,turn=1,arm=a,interval=f["scores"].get(a),
                       answer=f["answers"].get(a),cost=receipt_cost(m,j,z))
    for j in p.jobs:
        g=j["group"];z=rs[g];a,_,_=m.e.decode("M1",z);key=keys[j["query_id"]]
        need(g not in ledger,"Cross-stage collision")
        ledger[g]=dict(episode_id=j["episode_id"],turn=j["turn"],arm=j["arm"],
                       interval=m.e.score(a,key),answer=a,cost=receipt_cost(m,j,z))
    paths=paths_for(x,p);ids=sorted(paths)
    horizon={}
    for h in range(1,5):
        row={}
        for pol in POLICIES:
            ans=policy_group(paths,ids,pol,h,True);cost=policy_group(paths,ids,pol,h,False)
            row[pol]=dict(answers=answer_metrics(ans,ledger,16*h),cost=totals(cost,ledger))
        horizon[str(h)]=row
    comparisons={str(h):{a+"_vs_"+b:compare(paths,ids,ledger,h,a,b,16*h)
                          for a,b in PAIRS} for h in range(1,5)}
    # Descriptive, later-only endpoint quality and harm/repair with shared alias cancellation.
    route_rows=sorted(p.routes.values(),key=lambda r:(r["episode_id"],r["turn"]))
    later_arms={a:answer_metrics([r["groups"][a] for r in route_rows],ledger,48) for a in ARMS}
    later_pairs={a+"_vs_M":pair_answers([r["groups"][a] for r in route_rows],
                                        [r["groups"]["M"] for r in route_rows],ledger)
                 for a in ARMS[1:]}
    gate_diagnostics={}
    for a in ARMS[2:]:
        selected=[r for r in route_rows if r["selected"][a]==a and r["groups"][a]!=r["groups"]["M"]]
        movable=[r for r in route_rows if r["groups"][a]!=r["groups"]["M"]]
        gate_diagnostics[a]=dict(selected_S=len(selected),movable=len(movable),
             selected_S_quality=pair_answers([r["groups"][a] for r in selected],
                                            [r["groups"]["M"] for r in selected],ledger),
             all_movable_S_quality=pair_answers([r["groups"][a] for r in movable],
                                            [r["groups"]["M"] for r in movable],ledger))
    later_policy_pairs={}
    for a,b in PAIRS:
        aa=[g for ep in ids for g in paths[ep][a]["answers"][1:]]
        bb=[g for ep in ids for g in paths[ep][b]["answers"][1:]]
        ans=pair_answers(aa,bb,ledger)
        ans["accuracy_difference_pp_bounds"]=[100*v/Q for v in ans["net_correct_bounds"]]
        later_policy_pairs[a+"_vs_"+b]=ans
    route_pairs=dict(Counter(
        ("S" if r["selected"]["S_separate"]=="S_separate" else "M")+"->"+
        ("S" if r["selected"]["S_joint"]=="S_joint" else "M") for r in route_rows))
    first_later={}
    for pol in POLICIES:
        f=[paths[ep][pol]["answers"][0] for ep in ids]
        l=[g for ep in ids for g in paths[ep][pol]["answers"][1:]]
        first_later[pol]=dict(first=answer_metrics(f,ledger,16),later=answer_metrics(l,ledger,48))
    by_domain={}
    for d in DOMAIN:
        use=[ep for ep in ids if x.later[ep]["domain"]==d]
        by_domain[d]=dict(episodes=len(use),locked_episodes=9,
            policies={pol:dict(answers=answer_metrics(policy_group(paths,use,pol,4,True),ledger,4*(9-len(use))),
                               cost=totals(policy_group(paths,use,pol,4,False),ledger)) for pol in POLICIES},
            comparisons={a+"_vs_"+b:compare(paths,use,ledger,4,a,b,4*(9-len(use))) for a,b in PAIRS[:3]})
    note_bytes=x.first_summary["retained_sketch_utf8_bytes"]
    # Logical retained media: M remains available in all memory policies because of fallback.
    hi=sum(len(v["M"]) for v in x.later.values());lo=sum(len(v["L"] or b"") for v in x.later.values())
    saved=dict(status="step49f_joint_write_development_analysis_complete",**pins(m),**SCOPE,
        later_stage_lock_manifest_sha256=lp,later_stage_run_manifest_sha256=rp,
        locked_episodes=36,eligible_episodes=N,excluded_episodes=16,independent_unit="image episode",
        evaluated_first_questions=N,evaluated_later_questions=Q,later_answer_key_values_decoded=Q,
        physical_first_attempt_slots=len(x.first_results),physical_later_attempt_slots=len(rs),
        actual_experiment_total_generation_slots=len(x.first_results)+len(rs),
        original_blind_verification_slots=144,logical_later_arm_cells=Q*4,later_aliases=Q*4-len(rs),
        physical_later_status_counts=dict(Counter(z["status"] for z in rs.values())),
        route_gate_selected=p.info["gate_selected_S"],later_endpoints=later_arms,later_endpoint_pairs=later_pairs,
        gate_diagnostics=gate_diagnostics,first_vs_later=first_later,later_policy_pairs=later_policy_pairs,
        separate_to_joint_route_counts=route_pairs,by_horizon=horizon,
        paired_comparisons_by_horizon=comparisons,by_domain=by_domain,
        retained_representation_bytes=dict(M=hi,L=lo,W_separate=note_bytes["W_separate"],J1=note_bytes["J1"],
            M_plus_W=hi+note_bytes["W_separate"],M_plus_J=hi+note_bytes["J1"]),
        actual_batch_wall_seconds=dict(first=x.first_timing["elapsed_seconds_including_pauses"],
            later=t["elapsed_seconds_including_pauses"],rendering=x.first_summary["rendering_seconds_L_and_M"]),
        accounting="Counterfactual policy replay of frozen request receipts, including one writer at first visit for separate policies, J1 includes first answer and joint writing. No oracle choices. Shared requests counted once per policy visit, canceled in paired differences. Actual experiment executes every feasible arm.",
        answer_bounds="Exact finite-panel bounds under unknown/malformed receipts. Excluded 16 image episodes contribute [0,1] per answer; paired difference [-1,1] per excluded answer. No missing cost imputation. No confidence or risk guarantee.",
        cost_bounds="Known sums and missing slots by metric; null complete_sum if any missing. Null endpoint of signed cost difference means unbounded on that side. Actual measured receipt wall sums, not policy latency; cold/warm ordering and render costs reported separately.",
        scope="Development-only, model-assisted selected H4 designed distinct-query stream. No new primary, no test tuning or automatic continuation. First query known to J writer; later queries distinct and never used for writing.",
        later_inference_authorized=False,analysis_authorized=True,model_calls=0)
    # Full paired results local only.
    return {"summary.json":enc(saved),"policy_paths_private.json":enc(paths),"outcomes_private.json":enc(ledger)}

def collect(root,m,x,p,lp,rp,ap=None):
    was_replay=ap is not None
    if ap is None:m.scout.empty_out(root/DEC)
    rs,t=read_run(root,m,p,lp,rp)
    data=report(m,x,p,rs,t,load_keys(root,m,x,p,rs),lp,rp)
    if ap is None:ap=m.scout.seal(root/DEC,data)
    need(m.scout.read_seal(root/DEC,ap,set(data))==data,"Offline analysis replay mismatch")
    s=json.loads(data["summary.json"])
    # Small console output. Full aggregates remain in sealed summary.json.
    h=s["by_horizon"]["4"];c=s["paired_comparisons_by_horizon"]["4"]
    compact={k:s[k] for k in ("status","physical_first_attempt_slots","physical_later_attempt_slots",
        "physical_later_status_counts","route_gate_selected","later_endpoints","later_endpoint_pairs",
        "later_policy_pairs","separate_to_joint_route_counts",
        "retained_representation_bytes","actual_batch_wall_seconds")}
    compact.update(H4_policies={k:dict(correct_bounds=v["answers"]["correct_bounds"],accuracy_bounds=v["answers"]["accuracy_bounds"],
        all_locked_accuracy_bounds=v["answers"]["all_locked_question_accuracy_bounds"],
        **{metric:v["cost"][metric]["complete_sum"] for metric in ("attempt_slots","serialized_request_bytes","wall_seconds","prompt_eval_count","eval_count")})
        for k,v in h.items()},H4_joint_comparisons={k:dict(answers=c[k]["answers"],cost_saving_fraction=c[k]["cost_saving_fraction"])
        for k in ("joint_gate_vs_direct_M","joint_gate_vs_separate_gate")},
        H1_H4_wall_saving_by_comparison={hh:{p:v["cost_saving_fraction"]["wall_seconds"] for p,v in vv.items()}
        for hh,vv in s["paired_comparisons_by_horizon"].items()},
        analysis_manifest_sha256=ap,locked_manifest_sha256=lp,run_manifest_sha256=rp,
        model_calls=0,offline_replay=was_replay,
        later_inference_authorized=False,primary_evaluated=False,prospective_evidence=False)
    return compact

def export(root,m,ap):
    data=m.scout.read_seal(root/DEC,ap,{"summary.json","policy_paths_private.json","outcomes_private.json"})
    summary=json.loads(data["summary.json"])
    need(all(summary[k]==v for k,v in pins(m).items()) and summary["status"]=="step49f_joint_write_development_analysis_complete","Analysis identity")
    # Aggregate only. Do not include private paths, receipts, score rows, keys, notes, QA or images.
    target=root/BASE/"captionqa_step49f_later_stage_analysis_v1_aggregate.zip"
    files={"summary.json":data["summary.json"],"provenance.json":enc(dict(analysis_manifest_sha256=ap,**pins(m)))}
    manifest=enc({k:sha(v) for k,v in files.items()});files["manifest.json"]=manifest
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,b in sorted(files.items()):z.writestr(k,b)
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(k)==b for k,b in files.items()),"Aggregate ZIP verification")
    return dict(status="step49f_aggregate_export_complete",path=str(target.relative_to(root)),
                archive_sha256=sha(target.read_bytes()),aggregate_manifest_sha256=sha(manifest),
                analysis_manifest_sha256=ap,aggregate_only=True,model_calls=0)

def self_test(m):
    e=m.e
    fx,lows,meta,keys=e.fixture(m)
    p,_=e.lock_files(m,fx,lows,meta)
    ident=m.design.MODEL
    ps=dict(models=[dict(name=ident["tag"],digest=ident["digest"],context_length=32768)])
    def result(answer,seconds=1.0):
        raw=dict(model=ident["tag"],done=True,done_reason="stop",prompt_eval_count=70,
                 eval_count=5,message=dict(content=answer),total_duration=10000)
        z=m.a.parse_generation(raw,ps,ident,{"diag":m.diag})
        z.update(response_sha256=sha(enc(raw)),wall_seconds=seconds)
        return m.old.validate_result(z)
    rs={}
    for j in p.jobs:
        a=j["arm"];s={"M1":"A","L1":"B","W_separate":"red","J1":'{"answer":"A","sketch":"blue"}'}[a]
        rs[j["group"]]=result(s,3.0 if a=="W_separate" else 1.0)
    timing=dict(elapsed_seconds_including_pauses=120.0,started_epoch_ns=1,completed_epoch_ns=120000000001)
    first={k:json.loads(v) for k,v in e.decision(m,p,rs,timing,keys,EL,ER).items()}
    later={}
    for ep,v in fx.first.items():
        later[ep]=dict(domain=v["domain"],M=v["M"],L=lows[ep],
                       displays={t:dict(question="New "+ep+" "+str(t),
                           options=dict(zip(LABELS,["red","blue","orange","green"]))) for t in (2,3,4)},
                       notes=dict(S_separate="red",S_joint="blue"))
    keymap={ep+"_Q"+str(t):"A" for ep in later for t in (2,3,4)}
    allkeys=dict(keymap,**{ep+"_Q1":"B" for ep in later})
    x=NS(later=later,first_plan=p,first_results=rs,first_scores=first["first_scores_private.json"],
         first_summary=first["summary.json"],first_timing=timing,key_hash=sha(enc(allkeys)))
    p,files=lock_files(m,x)
    need(len(p.jobs)==240 and p.info["gate_selected_S"]=={"S_joint":60,"S_separate":60},"Full schedule")
    need(later_keys(enc(allkeys),p.routes)==keymap,"Key isolation")
    for j in p.jobs:
        msg=p.bodies[j["group"]]["messages"][0]
        need("New "+j["episode_id"]+" "+str(j["turn"]) in msg["content"] and
             "First display" not in msg["content"] and m.design.JOINT_TASK not in msg["content"],"Visit isolation")
        need(len(msg["images"])==(1 if j["arm"] in ("M","L") else 0),"Representation isolation")
    alt={ep:dict(v) for ep,v in later.items()}
    alt["R001"]=dict(alt["R001"],notes=dict(S_separate=None,S_joint="blue"),L=None)
    alt["R002"]=dict(alt["R002"],notes=dict(S_separate="blue",S_joint="blue"),L=alt["R002"]["M"])
    a=schedule(m,alt)
    need(len(a.jobs)==228 and all(a.routes["R001_Q"+str(t)]["groups"]["S_separate"]==
        a.routes["R001_Q"+str(t)]["groups"]["M"] for t in (2,3,4)),"Aliased requests")
    m.e.reject(lambda:later_keys(enc({"R001_Q2":"A"}),p.routes))
    # Test cancellation and missing-time arithmetic explicitly.
    l={"a":dict(interval=[0,1],cost=dict.fromkeys(METRICS,None)),
       "b":dict(interval=[1,1],cost=dict.fromkeys(METRICS,1))}
    need(pair_answers(["a"],["a"],l)["net_correct_bounds"]==[0,0]
         and diff_cost(["a"],["a"],l)["wall_seconds"]["difference_bounds"]==[0,0]
         and diff_cost(["a"],["b"],l)["wall_seconds"]["difference_bounds"]==[-1,None],
         "Exact alias cancellation")
    calls=[];lookup={j["request_sha256"]:j for j in p.jobs}
    def mock_api(path,body):
        if path=="/api/ps":return ps
        digest=sha(enc(body));need(path=="/api/chat" and digest in lookup and digest not in calls,"Mock unplanned request")
        calls.append(digest)
        if len(calls)==3:raise TimeoutError("mock")
        raw=dict(model=ident["tag"],done=True,done_reason="length" if len(calls)==5 else "stop",prompt_eval_count=70,
                 eval_count=2,message=dict(content="B" if lookup[digest]["arm"]=="S_joint" else "A"),total_duration=10000)
        return raw
    def mock(_m):return mock_api,lambda:None
    with TemporaryDirectory() as td:
        root=Path(td);lp=m.scout.seal(root/LOCK,files);p=load_lock(root,m,x,lp)
        m.e.reject(lambda:load_keys(root,m,x,p,{}))
        m.e.reject(lambda:run(root,m,p,lp,241,False,mock,False))
        z=run(root,m,p,lp,240,False,mock,False);need(z["attempt_slots_consumed"]==3,"Timeout accounting")
        pending=p.jobs[3];m.a.journal(root/RUN/m.e.paths(pending)[0],m.e.intent(m,pending))
        z=run(root,m,p,lp,240,True,mock,False);rp=z["later_stage_run_manifest_sha256"]
        rs,t=read_run(root,m,p,lp,rp)
        need(len(calls)==239 and len(rs)==240 and Counter(v["status"] for v in rs.values())==
             dict(generated=237,failed=1,interrupted=1,context_flagged=1),"Strict replay and no retry")
        data=report(m,x,p,rs,t,keymap,lp,rp)
        ss=json.loads(data["summary.json"])
        need(ss["by_horizon"]["4"]["joint_gate"]["answers"]["questions"]==80 and
             ss["by_horizon"]["4"]["joint_gate"]["cost"]["attempt_slots"]["complete_sum"]==80 and
             ss["by_horizon"]["4"]["separate_gate"]["cost"]["attempt_slots"]["complete_sum"]==100 and
             ss["by_horizon"]["4"]["direct_M"]["cost"]["attempt_slots"]["complete_sum"]==80 and
             ss["by_horizon"]["1"]["joint_gate"]["answers"]["correct_bounds"]==[20,20] and
             ss["later_endpoint_pairs"]["S_joint_vs_M"]["newly_wrong_bounds"][1]>=57,"H4 paired accounting")
        ap=m.scout.seal(root/DEC,data);need(m.scout.read_seal(root/DEC,ap,set(data))==
             report(m,x,p,*read_run(root,m,p,lp,rp),keymap,lp,rp),"Exact offline report replay")
        ag=export(root,m,ap);need(ag["aggregate_only"],"Export")
        (root/RUN/m.e.paths(pending)[1]).write_bytes(b"tampered")
        m.e.reject(lambda:read_run(root,m,p,lp,rp))
        (root/LOCK/"routes_private.json").write_bytes(b"tampered")
        m.e.reject(lambda:load_lock(root,m,x,lp))
    return dict(status="step49f_later_stage_self_test_passed",script_sha256=own(),
                synthetic_episodes=N,synthetic_later_questions=Q,synthetic_attempt_slots=240,
                mock_posts=239,synthetic_alias_slots=228,strict_no_retry=True,shared_alias_cancellation=True,
                policy_replay_and_cost_accounting=True,permutation_invariance=True,key_and_visit_isolation=True,
                aggregate_only_export=True,manifest_tamper_guard=True,network_downloads=0,model_calls=0,judge_calls=0)

def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    commands=parser.add_subparsers(dest="action",required=True);commands.add_parser("self-test")
    for k in ("lock","run","resume","collect","replay","export"):
        p=commands.add_parser(k)
        p.add_argument("--confirm-local-noncommercial-research",action="store_true",required=True)
        if k=="lock":
            p.add_argument("--first-stage-decision-manifest",required=True)
            p.add_argument("--authorize-later-questions",type=int,required=True)
        elif k!="export":p.add_argument("--lock-manifest",required=True)
        if k in ("run","resume"):p.add_argument("--authorize-generation-calls",type=int,required=True)
        if k in ("collect","replay"):p.add_argument("--run-manifest",required=True)
        if k=="collect":p.add_argument("--authorize-later-evaluation",type=int,required=True)
        if k in ("replay","export"):p.add_argument("--analysis-manifest",required=True)
    return parser.parse_args()

def main():
    a=cli();root=a.root.resolve();m=deps(root)
    if a.action=="self-test":return self_test(m)
    m.d2.guard(a)
    need((root/BASE).is_dir() and not (root/BASE).is_symlink(),"Run from BAMO directory")
    guard=root/BASE/".step49f_later_stage_guard"
    need(not guard.is_symlink(),"Unsafe guard")
    with guard.open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=="export":return export(root,m,a.analysis_manifest)
        if a.action=="lock":
            need(a.first_stage_decision_manifest==ED and a.authorize_later_questions==Q,"Exact later planning scope")
            for d in (LOCK,RUN,DEC):m.scout.empty_out(root/d)
            x=parents(root,m);p,data=lock_files(m,x);lp=m.scout.seal(root/LOCK,data)
            load_lock(root,m,x,lp)
            return dict(p.info,later_stage_lock_manifest_sha256=lp)
        x=parents(root,m);p=load_lock(root,m,x,a.lock_manifest)
        if a.action in ("run","resume"):return run(root,m,p,a.lock_manifest,a.authorize_generation_calls,a.action=="resume")
        if a.action=="collect":
            need(a.authorize_later_evaluation==Q,"Exact 60 later question evaluation authorization")
            return collect(root,m,x,p,a.lock_manifest,a.run_manifest)
        return collect(root,m,x,p,a.lock_manifest,a.run_manifest,a.analysis_manifest)

if __name__=="__main__":
    os.umask(0o077)
    z=main();print(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
    if z.get("resume_only"):raise SystemExit(75)
