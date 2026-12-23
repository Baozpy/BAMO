#!/usr/bin/env python3
"""Step49B: retrospective, accuracy-preserving construction cost headroom.
The old four-choice and binary endpoints are repeated *arithmetically*;
there are no new question streams or new outcomes. No model calls, fitting,
external exports, policy tuning or change to the Step48C primary.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
CAPDIR=BASE/"captionqa_step49a_multireuse_capacity_v1"
ANADIR=BASE/"captionqa_step48c8_paired_mechanism_analysis_v1"
EVDIR=BASE/"captionqa_step48c9_evidence_v1"
OUT=BASE/"captionqa_step49b_write_headroom_v1"
CP="f9e66b29fa0ff68a8d027c266ab387005f8f056e7d6e51f6c6c39f1b2243a514"
AP="17560bf2456824d8978eae3d03ad44280a04a12d36be1de4cd67a8f61a2fbd89"
EP="a1a09fca12f85e85ac63057d7cfe4efb472848178bbfaf90bd736d9b102d787e"
C8=Path("experiments/step33/analyze_step48c8_captionqa_paired_mechanism.py")
C8SHA="55f2c191eb006d6f80cb19992091acbb7a09f364b589c8d75f491d97290ce791"
HORIZONS=(1,2,4,8,16,20)
METRICS=("serialized_body_bytes","prompt_eval_count","wall_seconds","attempts")
SCOPE=("Retrospective stationary arithmetic: repeat each old physical query's observed "
       "cost and correctness. Not a workload of distinct queries, not measured "
       "sequential latency, not a bound on a different writer or future population. "
       "The oracle knows costs and outcomes before deciding and avoids all unused/failed "
       "writes; its zero per-query observed M-loss constraint includes both-wrong ties. "
       "No policy can claim oracle results as deployable performance.")

def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing or unsafe file "+str(p))
    return p.read_bytes()
def verified(d,pin,names):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed directory")
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest pin mismatch "+str(d))
    m=json.loads(b);need(set(m)==set(names) and {p.name for p in d.iterdir()}==set(names)|{"manifest.json"},"Members differ")
    v={k:read(d/k) for k in names};need(all(sha(b)==m[k] for k,b in v.items()),"Member hash mismatch")
    return v
def load_c8(root):
    p=root/C8;need(sha(read(p))==C8SHA,"C8 script mismatch")
    s=importlib.util.spec_from_file_location("_step49b_c8",p);c=importlib.util.module_from_spec(s)
    sys.modules[s.name]=c;s.loader.exec_module(c);return c

def point(v):
    need(tuple(v) in ((0,0),(1,1)),"Pinned old run requires point score (no uncertainty imputation)")
    return int(v[0])

def prepare_rows(c,x,scores,rs,writers):
    # exact score/route binding already proven by C8.paired_rows; check feasibility,
    # bind writer and endpoints to same image identity, never export row-level data.
    pairs=c.plain(c.paired_rows(x,scores))
    by={k:{r["panel_id"]:r for r in pairs} for k in c.FORMATS}
    out={}
    for k in c.FORMATS:
        rows=[]
        for r in x.routes[k]:
            p=by[k][r["panel_id"]];z=p["formats"][k];ep=r["endpoints"]
            need(r["direct"]=="M" and r["M_sha256"]==p["M_sha256"],"Direct M / image identity")
            w=writers[r["M_sha256"]]
            def q(a):
                j=ep[a];return c.metric(rs[j["group"]],j["serialized_body_bytes"],j["image_bytes"])
            movable=r["movable"]
            need(movable==z["genuine_S_feasible"] and (not movable or w["status"]=="stored"),"Feasibility / writer")
            rows.append(dict(domain=r["domain"],movable=movable,candidate=r["candidate"],
                m=point(z["endpoint_intervals"]["M"]),s=point(z["endpoint_intervals"]["S"]),
                M=q("M"),S=q("S") if movable else None,W=w["metrics"]))
        out[k]=rows
    return out,pairs

def aggregate(rows,h,metric,mode,delay=0,write_scale=1.0,eager_cost=None):
    """Independent per-image oracle: max(0,(h-delay)*(M-S)-W).
    Fixed M never writes; eager policy includes all actually attempted writes.
    Missing positive-weight measurements are not assumed zero.
    """
    need(type(h)==int and h>=1 and 0<=delay<=h and 0<=write_scale<=1,"Invalid horizon")
    need(mode in ("harm_free_oracle","unconstrained_cost_oracle","old_eager_gate","first_touch_old_gate"),"Bad mode")
    def val(r,k):
        a=r[k]
        return None if a is None else a[metric]
    vals=[];direct=[];writer=[];dscore=score=loss=repair=writes=s_queries=0
    for r in rows:
        mc=val(r,"M")
        if mc is None:return dict(complete=False,reason="missing_direct_measurement")
        direct.append(h*mc);dscore+=h*r["m"]
        available=r["movable"]
        allowed=available and (mode!="harm_free_oracle" or r["s"]>=r["m"])
        chosen=False
        if mode in ("old_eager_gate","first_touch_old_gate"):
            chosen=r["candidate"]=="S" and h>delay
            need(not chosen or available,"Old gate feasibility")
            # First-touch writes all eligible images after serving the first query,
            # not just gate-selected images. A failed write still incurs cost.
            if mode=="first_touch_old_gate":
                wc=val(r,"W")
                if wc is None:return dict(complete=False,reason="missing_writer_measurement")
                writer.append(wc);writes+=1
        elif allowed and h>delay:
            sc,wc=val(r,"S"),val(r,"W")
            if sc is None or wc is None:return dict(complete=False,reason="missing_oracle_candidate_measurement")
            chosen=(h-delay)*(mc-sc)>write_scale*wc
            if chosen:
                writer.append(write_scale*wc);writes+=1
        if chosen:
            sc=val(r,"S")
            if sc is None:return dict(complete=False,reason="missing_chosen_S_measurement")
            n=h-delay
            vals.append(delay*mc+n*sc);score+=delay*r["m"]+n*r["s"]
            loss+=n*int(r["m"]==1 and r["s"]==0)
            repair+=n*int(r["m"]==0 and r["s"]==1);s_queries+=n
        else:vals.append(h*mc);score+=h*r["m"]
    if mode=="old_eager_gate":
        need(eager_cost is not None,"Eager ledger must be supplied")
        if eager_cost[0] is None:return dict(complete=False,reason="missing_eager_writer_measurement")
        writer=[eager_cost[0]];writes=eager_cost[1]
    d=math.fsum(direct);q=math.fsum(vals);w=math.fsum(writer);total=q+w
    need(score-dscore==repair-loss,"Paired score decomposition")
    if mode=="harm_free_oracle":need(loss==0 and total<=d+1e-6,"Oracle lower cost/no loss")
    return dict(complete=True,images=len(rows),logical_query_visits=len(rows)*h,direct_cost=d,
                query_cost=q,writer_cost=w,total_cost=total,
                total_saving_ratio=(d-total)/d if d else None,
                writer_attempts_attributed=writes,S_queries=s_queries,
                direct_correct=dscore,policy_correct=score,
                observed_M_correct_lost=loss,observed_M_wrong_repaired=repair)

def evaluate(rows,writers):
    report={}
    for k in ("2","4"):
        rr=rows[k]
        report[k]={}
        for metric in METRICS:
            wa=[r["metrics"][metric] for r in writers.values()]
            eager=(None if any(v is None for v in wa) else math.fsum(wa),len(wa))
            res={}
            for h in HORIZONS:
                res[str(h)]={
                    "old_eager_gate":aggregate(rr,h,metric,"old_eager_gate",eager_cost=eager),
                    "first_touch_old_gate":aggregate(rr,h,metric,"first_touch_old_gate",delay=1),
                    "unconstrained_cost_oracle":aggregate(rr,h,metric,"unconstrained_cost_oracle"),
                    "harm_free_oracle":aggregate(rr,h,metric,"harm_free_oracle"),
                    "harm_free_oracle_after_first_query":aggregate(rr,h,metric,"harm_free_oracle",delay=1)}
            report[k][metric]=dict(horizons=res)
            if metric!="attempts":
                report[k][metric]["hypothetical_writer_cost_multiplier_at_H8"]={
                    str(a):aggregate(rr,8,metric,"harm_free_oracle",write_scale=a)
                    for a in (0,.25,.5,.75,1)}
    return report

def seal(root,result):
    d=root/OUT;need(not d.exists() and not d.is_symlink(),"Refuse overwrite")
    d.parent.mkdir(parents=True,exist_ok=True);b=enc(result);m=enc({"summary.json":sha(b)})
    with TemporaryDirectory(prefix=".step49b-",dir=d.parent) as t:
        p=Path(t)/"sealed";p.mkdir();(p/"summary.json").write_bytes(b);(p/"manifest.json").write_bytes(m)
        need(not d.exists() and not d.is_symlink(),"Refuse overwrite");p.rename(d)
    return sha(m)

def audit(root,cp,ap,ep,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Explicit offline local noncommercial research required")
    need((cp,ap,ep)==(CP,AP,EP),"Exact pinned manifests required")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Refuse overwrite")
    cap=json.loads(verified(root/CAPDIR,cp,{"summary.json"})["summary.json"])
    need(cap["status"]=="step49a_multireuse_metadata_capacity_complete" and cap["residual"]["images"]==473 and cap["residual"]["by_distinct_question_slot_horizon"]["8"]["structural_images_with_at_least_h"]==399 and not cap["new_split_locked"],"Exact capacity gate")
    orig=verified(root/ANADIR,ap,{"summary.json","paired_metrics_private.json"})
    ev=verified(root/EVDIR,ep,{"summary.json","source_manifest_pins.json","EVIDENCE.md","policy_results.csv","amortization.csv"})
    summary=json.loads(orig["summary.json"])
    need(summary["primary_evaluated"] and not summary["primary_positive_evidence"] and summary["complete_verified_pairs"]==89,"Preserve negative Step48 primary")
    c=load_c8(root);g,f,m=c.deps(root)
    s,x,scores,rs,writers,disp=c.load(root,g,f,m,c.DEC,c.ROUTE,c.RUN)
    rows,pairs=prepare_rows(c,x,scores,rs,writers)
    need(c.enc(pairs)==orig["paired_metrics_private.json"],"Exact sealed paired metric replay")
    for k in ("2","4"):
        rr=rows[k]
        need(len(rr)==89 and sum(r["m"] for r in rr)==78 and sum(r["s"] for r in rr)==54 and sum(r["movable"] for r in rr)==86,"Pinned old observed endpoint totals")
    need(len(writers)==100 and Counter(v["status"] for v in writers.values())=={"stored":97,"over_byte_cap":3},"Writer receipt ledger")
    report=evaluate(rows,writers)
    # Cross-check exact actual eager and direct arithmetic against sealed C8 for each format.
    for k in ("2","4"):
        old=summary["cost_accounting"]["by_format_and_joint"][k]["cold_all_actual_writer"]
        for metric in METRICS:
            a=report[k][metric]["horizons"]["1"]["old_eager_gate"];z=old[metric]
            need(a["complete"]==z["complete"],"Original cost coverage")
            if a["complete"]:
                for key,v in (("direct_cost",z["direct_query_per_pass"]),("query_cost",z["candidate_query_per_pass"]),("writer_cost",z["candidate_writer_once"])):
                    need(math.isclose(a[key],v,rel_tol=1e-10,abs_tol=1e-7),"Original "+key)
    result=dict(status="step49b_retrospective_write_headroom_complete",script_sha256=sha(read(Path(__file__))),
        capacity_manifest_sha256=cp,prior_analysis_manifest_sha256=ap,prior_evidence_manifest_sha256=ep,
        replay_script_sha256=C8SHA,old_endpoint_records_replayed=len(rs),old_writer_records_replayed=len(writers),
        old_verified_images=89,old_excluded_images_not_imputed=11,principal_diagnostic_format="4",
        horizon_results=report,
        main_h8_four_choice={metric:report["4"][metric]["horizons"]["8"] for metric in METRICS},
        scope=SCOPE,first_touch_scope="Construct after first query for all 89 touched images, including failed writes; use old gate thereafter. No cache/prefix reuse or async effects modelled.",
        writer_sensitivity_scope="Hypothetical proportional reduction in writer cost only, holding note quality, route and endpoint cost unchanged. Not an actual cheaper writer.",
        source_scope="Existing sealed results and old receipt/key/route replay via pinned C8. No new pool or new questions read.",
        model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,new_source_qa_read=0,
        new_pool_histories_decoded=0,raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
        per_item_rows_exported=False,original_results_changed=False,original_labels_changed=False,
        source_step48_primary_evaluated=True,source_step48_primary_positive_evidence=False,
        new_primary_evaluated=False,prospective_evidence=False,inference_authorized=False,
        new_split_locked=False,method_frozen_for_new_test=False,calibration_authorized=False,
        risk_guarantee_claimed=False,runtime_fit_verified=False)
    return dict(result,headroom_manifest_sha256=seal(root,result))

def selftest():
    def r(m,s,mc,sc,w,movable=True,candidate="S"):
        return dict(m=m,s=s,movable=movable,candidate=candidate,M={"x":mc},S={"x":sc} if movable else None,W={"x":w})
    rs=[r(1,1,10,2,12),r(1,0,10,0,1),r(0,1,10,4,2),r(1,0,10,0,99,False,"M")]
    a=aggregate(rs,2,"x","harm_free_oracle");need(a["direct_cost"]==80 and a["total_cost"]==66 and a["observed_M_correct_lost"]==0 and a["observed_M_wrong_repaired"]==2 and a["writer_attempts_attributed"]==2,"Hand oracle")
    b=aggregate(rs,2,"x","unconstrained_cost_oracle");need(b["total_cost"]==47 and b["observed_M_correct_lost"]==2,"Cost-only oracle")
    c=aggregate(rs,2,"x","harm_free_oracle",delay=1);need(c["total_cost"]==76 and c["writer_attempts_attributed"]==1,"Delayed oracle")
    e=aggregate(rs,2,"x","first_touch_old_gate",delay=1);need(e["writer_cost"]==114 and e["writer_attempts_attributed"]==4,"First-touch charges failures and non-users")
    z=aggregate([r(1,1,10,5,5)],1,"x","harm_free_oracle");need(z["total_cost"]==10 and z["writer_attempts_attributed"]==0,"Strict ties do not write")
    z=aggregate([r(1,1,10,None,5)],8,"x","harm_free_oracle");need(not z["complete"],"Missing telemetry preserved")
    # Exhaustive binary subset search, both accuracy constraint modes, arbitrary writer delay.
    import itertools
    checks=0
    for h in HORIZONS:
        for delay in (0,1):
            for harmfree in (True,False):
                z=aggregate(rs,h,"x","harm_free_oracle" if harmfree else "unconstrained_cost_oracle",delay=delay)
                opts=[]
                for choose in itertools.product((False,True),repeat=len(rs)):
                    if any(b and (not x["movable"] or (harmfree and x["s"]<x["m"])) for x,b in zip(rs,choose)):continue
                    cost=sum((delay*x["M"]["x"]+(h-delay)*x["S"]["x"]+x["W"]["x"]) if b else h*x["M"]["x"] for x,b in zip(rs,choose))
                    opts.append(cost)
                need(z["total_cost"]==min(opts),"Exact oracle optimum");checks+=1
    with TemporaryDirectory() as t:
        root=Path(t);pin=seal(root,a);need(json.loads(verified(root/OUT,pin,{"summary.json"})["summary.json"])==a,"Seal roundtrip")
        try:seal(root,a)
        except ValueError:pass
        else:raise AssertionError("Overwrite not rejected")
        (root/OUT/"summary.json").write_bytes(b"bad")
        try:verified(root/OUT,pin,{"summary.json"})
        except ValueError:pass
        else:raise AssertionError("Tamper not rejected")
    return dict(status="step49b_write_headroom_self_test_passed",exact_oracle_enumeration_checks=checks,
        strict_tie_no_write=True,harm_free_oracle=True,first_touch_charges_all=True,
        missing_measurement_preserved=True,manifest_tamper_and_overwrite_guard=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit"));p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--capacity-manifest");p.add_argument("--analysis-manifest");p.add_argument("--evidence-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();z=selftest() if a.action=="self-test" else audit(a.root.resolve(),a.capacity_manifest,a.analysis_manifest,a.evidence_manifest,a.confirm_local_noncommercial_research)
    # Full horizon table is sealed locally; console keeps only decisive H8 and flags.
    if a.action=="audit":z={k:v for k,v in z.items() if k!="horizon_results"}
    print(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=="__main__":main()
