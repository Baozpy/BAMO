#!/usr/bin/env python3
"""Step49G: offline H1-H4 selective admission headroom on sealed Step49F.
No new data, prompts, network, model inference, fitting or primary test.
Every oracle is outcome-visible and cost-visible, hence not a deployable policy.
Replays and verifies the exact local Step49F receipt chain before analysis.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import zipfile
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
OUT=BASE/"captionqa_step49g_admission_headroom_v1"
ZIP=BASE/"captionqa_step49g_admission_headroom_v1_aggregate.zip"
SRC=Path("experiments/step33/run_step49f_joint_write_later_stage.py")
SRC_SHA="1aadba06ac753c9d46d632be621194190a4e82d5fa078bfc8e0338639646b9d7"
LP="90996c26566da52405d0d2116c93276fcbcb7ebca6bb6bbc7868bffab2af2aca"
RP="e59bb1e5c899268631ed47f2530db42a864adc272372eba8c2beb27e9fd6cfb2"
AP="8b2896b1587a39b09ee6f57b60f80323aa6e8185846e25284601cb9839976371"
SUM_SHA="aaed442f20ecd97c07b7fa00725e4b32169f9abe7830844ce9895232ff509951"
ZIP_PIN="c4b3af7c9f8bdfbdd31e789ff359b3cf97d1d753993807124de58ff667667eaf"
AGG_MANIFEST="9e4512b7a51b3624593f684a1289bd7bd3304124fc6fd5d3c25c11b11b924613"
N=20
METRICS=("wall_seconds","serialized_request_bytes","prompt_eval_count","eval_count","attempt_slots")
FAMILIES=("select_separate_fixed_gate","select_joint_fixed_gate","select_either_fixed_gate",
          "select_separate_free_MS","select_joint_free_MS","select_either_free_MS","no_write_free_ML")
CONSTRAINTS=("cost_only","no_new_M_loss","no_net_loss_within_episode")
SCOPE=dict(development_only=True,retrospective=True,outcome_visible_oracle=True,
           model_calls=0,judge_calls=0,network_downloads=0,new_sketch_writes=0,new_dataset_read=False,
           original_results_changed=False,original_labels_changed=False,method_frozen_for_new_test=False,
           prospective_evidence=False,primary_evaluated=False,primary_positive_evidence=False,
           independent_replication=False,independent_human_gold=False,calibration_authorized=False,
           inference_authorized=False,risk_guarantee_claimed=False,raw_or_derived_qa_exported=False,
           raw_or_rendered_images_exported=False,no_further_expansion=True)

def need(c,s):
    if not c:raise ValueError(s)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def module(root):
    p=root/SRC
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==SRC_SHA,"Pinned F source mismatch")
    s=importlib.util.spec_from_file_location("_bamo49g_f",p);f=importlib.util.module_from_spec(s)
    sys.modules[s.name]=f;s.loader.exec_module(f)
    return f,f.deps(root)

def first_gate_info(s):
    need(s["status"]=="step49f_joint_write_development_analysis_complete" and
         s["locked_episodes"]==36 and s["eligible_episodes"]==20 and s["excluded_episodes"]==16 and
         s["physical_first_attempt_slots"]==80 and s["physical_later_attempt_slots"]==240 and
         s["physical_later_status_counts"]=={"generated":240} and
         s["route_gate_selected"]=={"S_joint":11,"S_separate":10} and
         s["by_horizon"]["4"]["direct_M"]["answers"]["correct_bounds"]==[75,75] and
         s["by_horizon"]["4"]["joint_gate"]["answers"]["correct_bounds"]==[71,71] and
         s["by_horizon"]["4"]["separate_gate"]["answers"]["correct_bounds"]==[75,75],
         "Actual Step49F experiment identity mismatch")

def parents(root,f,m):
    # Exact sealed local source-chain replay; no inference.
    x=f.parents(root,m);p=f.load_lock(root,m,x,LP);rs,t=f.read_run(root,m,p,LP,RP)
    expected=f.report(m,x,p,rs,t,f.load_keys(root,m,x,p,rs),LP,RP)
    d=m.scout.read_seal(root/f.DEC,AP,set(expected))
    need(d==expected and sha(d["summary.json"])==SUM_SHA,"F replay or uploaded aggregate summary mismatch")
    s=json.loads(d["summary.json"]);first_gate_info(s)
    return s,json.loads(d["policy_paths_private.json"]),json.loads(d["outcomes_private.json"])

def path(mode,answer,extra=()):
    return dict(mode=mode,answers=tuple(answer),extra_writer=tuple(extra))

def options(z,h,family):
    base=tuple(z["direct_M"]["answers"][:h])
    rows=[path("none",base)]
    if family=="no_write_free_ML":
        l=z["direct_L"]["answers"][:h]
        rows.extend(path("none",a) for a in itertools.product(*[tuple(dict.fromkeys((m,n))) for m,n in zip(base,l)]))
    else:
        modes=("separate","joint") if family.startswith("select_either") else (
            ("separate",) if family.startswith("select_separate") else ("joint",))
        for mode in modes:
            if family.endswith("fixed_gate"):
                q=z[mode+"_gate"]
                rows.append(path(mode,q["answers"][:h],q["extra_writer"]))
            elif family.endswith("free_MS"):
                q=z[mode+"_all_S"]
                # J must produce the first answer; W is separate and M1 answers first.
                # Later visits may choose M or the *already written* S with hindsight.
                first=q["answers"][0]
                choices=[tuple(dict.fromkeys((base[t],q["answers"][t]))) for t in range(1,h)]
                rows.extend(path(mode,(first,)+a,q["extra_writer"]) for a in itertools.product(*choices))
            else:raise ValueError("Unknown family")
    # Deterministic deduplication; retain the direct baseline.
    uniq={}
    for r in rows:uniq.setdefault((r["mode"],r["answers"],r["extra_writer"]),r)
    return list(uniq.values())

def correct(r,ledger):
    ans=[]
    for g in r["answers"]:
        v=ledger[g]["interval"]
        need(v in ([0,0],[1,1]),"This actual-data audit requires identified endpoint scores")
        ans.append(v[0])
    return ans

def losses(r,base,ledger):
    x=correct(r,ledger);y=correct(base,ledger)
    loss=sum(b==1 and a==0 for a,b in zip(x,y))
    repair=sum(a==1 and b==0 for a,b in zip(x,y))
    return loss,repair,sum(x)

def cost(r,ledger,metric):
    a=[ledger[g]["cost"][metric] for g in r["answers"]+r["extra_writer"]]
    if any(v is None for v in a):return None
    need(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in a),"Bad cost")
    return math.fsum(a)

def select(rows,base,ledger,metric,criterion):
    # Do not assert a lower bound if a feasible candidate has missing cost.
    ok=[]
    for r in rows:
        l,p,c=losses(r,base,ledger)
        if criterion=="no_new_M_loss" and l:continue
        if criterion=="no_net_loss_within_episode" and p<l:continue
        v=cost(r,ledger,metric)
        if v is None:return None
        # Prefer direct M on cost ties, then less harm, more correct, deterministic identity.
        tie=(r!=base,l,-c,r["mode"],r["answers"],r["extra_writer"])
        ok.append((v,tie,r,l,p,c))
    need(bool(ok),"Missing feasible direct baseline")
    v,_,r,l,p,c=min(ok,key=lambda z:(z[0],z[1]))
    return dict(cost=v,mode=r["mode"],answers=r["answers"],extra_writer=r["extra_writer"],
                newly_wrong=l,repaired=p,correct=c)

def oracle(paths,ledger,h,fam,metric,criterion):
    all_base=[];chosen=[]
    for ep,z in sorted(paths.items()):
        rows=options(z,h,fam)
        b=rows[0]
        v=cost(b,ledger,metric)
        if v is None:return dict(complete=False,reason="unknown_baseline_cost")
        all_base.append(v)
        r=select(rows,b,ledger,metric,criterion)
        if r is None:return dict(complete=False,reason="unknown_feasible_candidate_cost")
        r["episode_id"]=ep
        chosen.append(r)
    total=math.fsum(r["cost"] for r in chosen);baseline=math.fsum(all_base)
    need(total<=baseline+1e-8,"Direct baseline was available")
    count=collections.Counter(r["mode"] for r in chosen)
    l=sum(r["newly_wrong"] for r in chosen);p=sum(r["repaired"] for r in chosen)
    if criterion=="no_new_M_loss":need(l==0,"Unexpected loss")
    if criterion=="no_net_loss_within_episode":need(all(r["repaired"]>=r["newly_wrong"] for r in chosen),"Net loss")
    return dict(complete=True,cost=total,direct_M_cost=baseline,saving=baseline-total,
                saving_fraction=1-total/baseline if baseline else None,admission_counts=dict(count),
                images_written=count["joint"]+count["separate"],
                correct=sum(r["correct"] for r in chosen),newly_wrong=l,repaired=p,
                switched_later_or_first_answers=sum(sum(g!=k for g,k in zip(r["answers"],
                    paths[r["episode_id"]]["direct_M"]["answers"][:h])) for r in chosen),
                episodes=len(chosen),questions=h*len(chosen))

def headroom(s):
    out={}
    for hs,pol in s["by_horizon"].items():
        m=pol["direct_M"]["cost"]["wall_seconds"]["complete_sum"]
        z={}
        for name in ("joint_gate","joint_all_S","separate_gate","separate_all_S"):
            total=pol[name]["cost"]["wall_seconds"]["complete_sum"]
            first=s["by_horizon"]["1"][name]["cost"]["wall_seconds"]["complete_sum"]
            later=total-first;available=m-later
            z[name]=dict(first=first,later=later,total=total,direct_M=m,
                eager_first_cost_exceeds_entire_reference=first>m,
                available_first_cost_at_break_even=available,
                first_cost_reduction_fraction_at_break_even=1-available/first if first>0 and available>=0 else None)
        out[hs]=z
    return out

def analysis(s,paths,ledger):
    need(len(paths)==N,"80 questions in 20 images")
    for ep,z in paths.items():
        need(set(z)=={"direct_M","direct_L","separate_gate","joint_gate","separate_all_S","joint_all_S"},"Policy set")
        for q,r in z.items():
            need(len(r["answers"])==4 and len(r["extra_writer"])==(1 if q.startswith("separate") else 0),"Cost accounting")
            correct(path("none",r["answers"]),ledger)
            need(all(ledger[g]["episode_id"]==ep and ledger[g]["turn"]==t for t,g in enumerate(r["answers"],1)),"Exact paired question identity")
            need(all(ledger[g]["episode_id"]==ep and ledger[g]["turn"]==1 and ledger[g]["arm"]=="W_separate" for g in r["extra_writer"]),"Writer cost identity")
    table={}
    for h in (1,2,3,4):
        row={}
        for metric in METRICS:
            row[metric]={family:{c:oracle(paths,ledger,h,family,metric,c) for c in CONSTRAINTS} for family in FAMILIES}
            # Verify computed reference costs independently against the source aggregate.
            ref=s["by_horizon"][str(h)]["direct_M"]["cost"][metric]["complete_sum"]
            for fam in row[metric].values():
                for r in fam.values():
                    if r["complete"]:need(ref is not None and math.isclose(r["direct_M_cost"],ref,rel_tol=1e-12,abs_tol=1e-12),"Baseline replay")
        table[str(h)]=row
    return dict(status="step49g_selective_admission_headroom_complete",script_sha256=own(),source_script_sha256=SRC_SHA,
      source_later_lock_manifest_sha256=LP,source_later_run_manifest_sha256=RP,source_analysis_manifest_sha256=AP,
      source_uploaded_aggregate_zip_sha256=ZIP_PIN,source_uploaded_aggregate_manifest_sha256=AGG_MANIFEST,
      source_summary_sha256=SUM_SHA,eligible_episodes=N,locked_episodes=36,excluded_episodes=16,
      source_first_and_later_attempt_slots=320,**SCOPE,
      assumptions="Cost and actual answer correctness are known to every oracle, and observed receipt costs are stationary for hypothetical subset execution. Each image can be independently admitted; no contention, concurrent scheduling, real arrival history or future reuse prediction. No adaptation of frozen endpoints, no significance or noninferiority claim.",
      criteria="cost_only permits loss; no_new_M_loss forbids any query scored correct under M becoming incorrect; no_net_loss_within_episode permits compensating errors only within the same image. Direct M always available. Each cost unit has its own independently optimized oracle. Exact finite-panel calculation, no population extrapolation.",
      no_write_diagnostic="Outcome-visible M/L selection only, no new write. A headroom diagnostic, not a fitted router or novelty claim.",
      eager_break_even=headroom(s),oracle_by_horizon=table)

def export(root,m,pin):
    files=m.scout.read_seal(root/OUT,pin,{"summary.json"})
    x=json.loads(files["summary.json"])
    need(x["status"]=="step49g_selective_admission_headroom_complete" and x["script_sha256"]==own(),"Audit identity")
    files["provenance.json"]=enc(dict(audit_manifest_sha256=pin,script_sha256=own(),source_analysis_manifest_sha256=AP,source_summary_sha256=SUM_SHA))
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    with zipfile.ZipFile(root/ZIP,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,b in sorted(files.items()):z.writestr(k,b)
    with zipfile.ZipFile(root/ZIP) as z:
        need(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(k)==b for k,b in files.items()),"ZIP verification")
    return dict(status="step49g_aggregate_export_complete",archive_sha256=sha((root/ZIP).read_bytes()),
                aggregate_manifest_sha256=sha(files["manifest.json"]),path=str(ZIP),audit_manifest_sha256=pin,model_calls=0)

def self_test():
    ledger={}
    def add(g,c,q,t,arm):
        ledger[g]=dict(cost={"wall_seconds":c},interval=[q,q],episode_id="R001",turn=t,arm=arm)
        return g
    m=[add("m"+str(t),10,1,t,"M") for t in range(1,5)]
    l=[add("l"+str(t),2,1 if t!=3 else 0,t,"L") for t in range(1,5)]
    s=[add("s"+str(t),1,1 if t!=4 else 0,t,"S_separate") for t in range(2,5)]
    j=[add("j"+str(t),1,1,t,"S_joint") for t in range(2,5)]
    first=add("j1",12,0,1,"J1");w=add("w1",6,0,1,"W_separate")
    z={"direct_M":path("none",m),"direct_L":path("none",l),
       "separate_gate":path("separate",[m[0],s[0],m[2],m[3]],[w]),
       "joint_gate":path("joint",[first,j[0],j[1],m[3]]),
       "separate_all_S":path("separate",[m[0]]+s,[w]),
       "joint_all_S":path("joint",[first]+j)}
    r=oracle({"R001":z},ledger,4,"select_either_free_MS","wall_seconds","no_new_M_loss")
    need(r["cost"]==28 and r["images_written"]==1 and r["correct"]==4,"Separate safe selective optimum")
    r=oracle({"R001":z},ledger,4,"select_either_free_MS","wall_seconds","cost_only")
    need(r["cost"]==15 and r["newly_wrong"]==1 and r["admission_counts"]=={"joint":1},"Cost-only optimum")
    r=oracle({"R001":z},ledger,4,"no_write_free_ML","wall_seconds","no_new_M_loss")
    need(r["cost"]==16 and r["correct"]==4 and r["images_written"]==0,"M/L optimum")
    r=oracle({"R001":z},ledger,1,"select_either_free_MS","wall_seconds","no_new_M_loss")
    need(r["cost"]==10 and not r["images_written"],"One visit never write if cost higher")
    # Tie goes to original direct route. Missing cost cannot imply a finite oracle.
    ledger["l1"]["cost"]["wall_seconds"]=10
    r=oracle({"R001":z},ledger,1,"no_write_free_ML","wall_seconds","no_new_M_loss")
    need(r["switched_later_or_first_answers"]==0,"Strict tie")
    ledger["l1"]["cost"]["wall_seconds"]=None
    r=oracle({"R001":z},ledger,1,"no_write_free_ML","wall_seconds","no_new_M_loss")
    need(not r["complete"],"Missing cost")
    return dict(status="step49g_admission_headroom_self_test_passed",no_harm_optimum=True,
                cost_only_optimum=True,strict_tie=True,unknown_cost_preserved=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","audit","replay","export"))
    p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--analysis-manifest")
    p.add_argument("--audit-manifest");p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(os.environ.get("HF_HUB_OFFLINE")=="1" and a.confirm_local_noncommercial_research,"Local offline research confirmation required")
    root=a.root.resolve();f,m=module(root)
    if a.action=="export":return export(root,m,a.audit_manifest)
    need(a.analysis_manifest==AP,"Exact Step49F analysis manifest required")
    if a.action=="audit":m.scout.empty_out(root/OUT)
    s,paths,ledger=parents(root,f,m);x=analysis(s,paths,ledger)
    data={"summary.json":enc(x)}
    if a.action=="audit":pin=m.scout.seal(root/OUT,data)
    else:pin=a.audit_manifest
    need(m.scout.read_seal(root/OUT,pin,set(data))==data,"Audit replay mismatch")
    h=x["oracle_by_horizon"]["4"]["wall_seconds"]
    return dict(status=x["status"],audit_manifest_sha256=pin,source_analysis_manifest_sha256=AP,
                eager_break_even_H4=x["eager_break_even"]["4"],
                H4_wall_seconds={f:{c:{k:v.get(k) for k in ("complete","cost","direct_M_cost","saving_fraction",
                    "images_written","correct","newly_wrong","repaired")} for c,v in d.items()} for f,d in h.items()},
                source_receipts_replayed=True,model_calls=0,judge_calls=0,prospective_evidence=False)

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
