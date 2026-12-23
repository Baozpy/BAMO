#!/usr/bin/env python3
"""BAMO Step44A: sealed-receipt cost accounting for the already frozen panel.
No inference, no new question or image access, no model fitting or new test.
Observed endpoint telemetry is replayed additively, not live policy latency.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE = Path("results/step33")
OUT = BASE / "yanami_step44a_cost_accounting_v1"
PINS = {
    "evidence": ("yanami_step43g_prospective_evidence_v1", "2eded7e6aa7c7d6cd5e474018acdf3c90cf7043fed96d88c6de25e8ba16bd8c7"),
    "analysis": ("yanami_step43f_prospective_policy_analysis_v1", "7040118c84a9d6a80dace4d64c5e6652b529fe6956891f45bed60c45cafd5d4e"),
    "endpoint_lock": ("yanami_step43e_prospective_endpoints_lock_v1", "6a60472d8bf30cf19fc0e688eda0d6686248e1dfe753f6691ad9c0635a52e603"),
    "endpoint_run": ("yanami_step43e_prospective_endpoints_run_v1", "d708ba3bb098fefc9e4cc9d49c7b875160d6b2c19304239128d46199fa736886"),
    "writer_lock": ("yanami_step43b_sketch_write_lock_v1", "7f4f4221f187e829504b75f95aa12cb2156c6d1818c0637013eda217f9db0444"),
    "writer_run": ("yanami_step43b_sketch_write_run_v1", "0b38a57afe0be28991a88a6521d6c1497f948165672163b71b1e6370e1179ef6"),
}
G_SHA = "2d6824b5c378428461b5ff8d5190b26b07c434a423d8fbd99d8a8a19bf50d0bb"
TAG = "qwen3.5:27b"
DIGEST = "7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
FIELDS = ("attempts", "serialized_body_bytes", "image_payload_bytes",
          "prompt_eval_count_reported", "cached_count_reported", "eval_count_reported",
          "server_total_duration_ns", "receipt_wall_seconds")
HORIZONS = (1,2,5,10,20,50,100)
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0, network_downloads=0,
             source_qa_values_read=0, test_qa_read=0, new_authored_questions_read=0,
             image_pixels_decoded=0, new_pool_histories_decoded=0,
             original_results_changed=False, method_changed=False,
             inference_authorized=False, calibration_authorized=False,
             primary_positive_evidence=False, new_hypothesis_test=False,
             runtime_measurement_new=False, live_policy_latency_measured=False,
             storage_savings_certified=False, context_truncation_certified=False,
             independent_human_gold=False, risk_guarantee_claimed=False)

def need(c, msg):
    if not c:
        raise ValueError(msg)

def sha(b): return hashlib.sha256(b).hexdigest()
def enc(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def own(): return sha(Path(__file__).read_bytes())
def ishash(x): return isinstance(x, str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def decode(raw):
    def pairs(items):
        d={}
        for k,v in items:
            need(k not in d,"Duplicate JSON key")
            d[k]=v
        return d
    def invalid(s): raise ValueError("Invalid numeric constant "+s)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)

def read_tree(p, pin):
    need(p.is_dir() and not p.is_symlink(),"Missing/unsafe sealed directory "+str(p))
    manifest=p/"manifest.json"
    need(manifest.is_file() and not manifest.is_symlink(),"Missing manifest")
    raw=manifest.read_bytes()
    need(sha(raw)==pin,"Manifest pin mismatch: "+str(p))
    table=decode(raw)
    need(isinstance(table,dict) and table and "manifest.json" not in table,"Manifest schema")
    for n,h in table.items():
        pp=PurePosixPath(n)
        need(n and not pp.is_absolute() and str(pp)==n and all(x not in (".","..") for x in pp.parts) and ishash(h),"Unsafe manifest entry")
    actual=set()
    for f in p.rglob("*"):
        need(not f.is_symlink(),"Symlink in sealed directory")
        if f.is_file(): actual.add(f.relative_to(p).as_posix())
        else: need(f.is_dir(),"Unexpected sealed entry")
    need(actual==set(table)|{"manifest.json"},"Manifest member coverage")
    files={}
    for n,h in table.items():
        files[n]=(p/n).read_bytes()
        need(sha(files[n])==h,"Member hash mismatch: "+n)
    return files,lambda n:decode(files[n])

def load_g(root):
    p=root/"experiments/step33/audit_step43g_prospective_evidence.py"
    need(p.is_file() and not p.is_symlink(),"Missing Step43G script")
    b=p.read_bytes();need(sha(b)==G_SHA,"Step43G script pin mismatch")
    ns={"__name__":"pinned_step43g","__file__":str(p)}
    exec(compile(b,str(p),"exec"),ns)
    return SimpleNamespace(**ns)

def nonnegative(x,integer=True):
    return (type(x) is int if integer else type(x) in (int,float)) and math.isfinite(x) and x>=0

def receipt_metrics(z, body, image):
    need(z["scoreable"] is True and z["status"]=="generated" and z["operational_compatible"] is True,"Expected generated receipt")
    t=z["telemetry"]; a=z["candidate_answer"]
    need(t["operational_compatible"] is True and t["done_reason"]=="stop" and all(t["checks"].values()) and
         t["reported_model"]==dict(digest=DIGEST,context_length=32768,identity_matches=True) and
         isinstance(a,str) and t["output_sha256"]==sha(a.encode()) and t["output_bytes"]==len(a.encode()) and
         ishash(z["response_sha256"]),"Receipt identity/telemetry mismatch")
    need(nonnegative(body) and nonnegative(image) and body>=image,"Body/attachment cost")
    d=dict(attempts=1,serialized_body_bytes=body,image_payload_bytes=image,
           prompt_eval_count_reported=t.get("prompt_eval_count"),
           cached_count_reported=t.get("prompt_eval_cached_count"),
           eval_count_reported=t.get("eval_count"),
           server_total_duration_ns=t.get("total_duration_ns"),
           receipt_wall_seconds=z.get("wall_seconds"))
    for k,v in d.items():
        need(v is None or nonnegative(v,k!="receipt_wall_seconds"),"Invalid receipt metric: "+k)
    for k in ("prompt_eval_count_reported","eval_count_reported","receipt_wall_seconds"):
        need(d[k] is not None,"Required receipt metric absent")
    return d

def journal(files,r,folder,cell,req):
    intent=dict(cell=cell,model=TAG,digest=DIGEST,request_sha256=req)
    i=folder+"/intents/"+cell+".json";p=folder+"/receipts/"+cell+".json"
    rec=r(p);need(r(i)==rec["intent"]==intent,"Intent/receipt binding")
    return rec["result"],{i,p}

def total(metrics):
    out={}
    for k in FIELDS:
        a=[x[k] for x in metrics if x[k] is not None]
        s=math.fsum(a) if k=="receipt_wall_seconds" else sum(a)
        out[k]=dict(known=len(a),expected=len(metrics),known_sum=s,
                    complete_total=s if len(a)==len(metrics) else None)
    return out

def val(z,k): return z[k]["complete_total"]

def writer_subset(g, rows, cap, policy, writer):
    # This is geometry-only selective accounting for the FIXED target set,
    # never a learned prewrite selector. Include the failed note attempt.
    if policy in ("D_only","D","L","M"): return []
    if policy.startswith("direct_"):
        pix=policy.split("_")[1]
        return [writer[r["ep"],r["role"]] for r in rows if not g.fits(r,cap,pix)]
    need(policy in ("S","BASE_only","BASE_then_L","BASE_then_M"),"Unknown write-account policy")
    return [writer[r["ep"],r["role"]] for r in rows]

def aggregate(g, rows, paths, endpoint, writer, cap, policy):
    used=[endpoint[r["g"][a]["request_sha256"]] for r,p in zip(rows,paths) for a in p]
    wm=writer_subset(g,rows,cap,policy,writer)
    q=total(used);w=total(wm)
    return dict(cap_index=cap,policy=policy,questions=len(rows),correct=sum(g.score(r,p) for r,p in zip(rows,paths)),
                per_pass_logical_memory_bytes=sum(g.cost(r,p,"memory_bytes") for r,p in zip(rows,paths)),
                per_pass=q,upfront_writer=w)

def comparison(a,b,k):
    qa,qb,wa,wb=(val(a["per_pass"],k),val(b["per_pass"],k),val(a["upfront_writer"],k),val(b["upfront_writer"],k))
    if None in (qa,qb,wa,wb):
        return dict(complete=False,reason="Missing receipt field; not imputed")
    d=qb-qa;w=wa-wb
    threshold=None
    if d>0:
        # exact arithmetic for integer costs; float times are observed
        # floating-point receipt values, not certified timing precision.
        threshold=max(1,math.floor(Fraction(w)/Fraction(d))+1)
        status="eventually_strict_saving"
    elif d==0 and w<0:
        threshold=1;status="constant_strict_saving"
    elif d<0 and w-d<0:
        status="initial_saving_only_not_sustained"
    else:status="no_sustained_strict_saving"
    estimates={}
    for h in HORIZONS:
        ca=wa+h*qa;cb=wb+h*qb
        estimates[str(h)]=dict(candidate=ca,control=cb,
                               saving_ratio=(1-ca/cb) if cb else None)
    return dict(complete=True,candidate_per_pass=qa,control_per_pass=qb,
                candidate_writer_once=wa,control_writer_once=wb,
                query_only_saving_ratio=1-qa/qb if qb else None,
                extra_candidate_writer_cost=w,per_pass_control_minus_candidate=d,
                sustained_strict_saving_min_integer_passes=threshold,status=status,horizons=estimates)

def seal(dest,blobs):
    need(not dest.is_symlink(),"Unsafe output")
    files=dict(blobs);files["manifest.json"]=enc({k:sha(v) for k,v in blobs.items()})
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as td:
            p=Path(td)/"stage";p.mkdir()
            for k,v in files.items(): (p/k).write_bytes(v)
            p.rename(dest)
    need(dest.is_dir() and {f.name for f in dest.iterdir()}==set(files) and
         all((dest/k).is_file() and not (dest/k).is_symlink() and (dest/k).read_bytes()==v for k,v in files.items()),"Existing output differs; preserved")
    return sha(files["manifest.json"])

def csv_table(vectors):
    o=io.StringIO(newline="")
    w=csv.writer(o);w.writerow(["cap_index","policy","questions","correct","per_pass_logical_memory_bytes","phase","metric","known","expected","known_sum","complete_total"])
    for v in vectors:
        for ph in ("per_pass","upfront_writer"):
            for k,t in v[ph].items():
                w.writerow([v["cap_index"],v["policy"],v["questions"],v["correct"],v["per_pass_logical_memory_bytes"],ph,k,t["known"],t["expected"],t["known_sum"],t["complete_total"]])
    return o.getvalue().encode()

def audit(root,pin):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    need(pin==PINS["evidence"][1],"Use exact Step43G evidence manifest")
    g=load_g(root)
    sources={k:read_tree(root/BASE/d,h) for k,(d,h) in PINS.items()}
    ef,er=sources["evidence"];ev=er("summary.json")
    need(set(ef)=={"summary.json","paper_evidence.md","policy_summary.csv","trigger_control_summary.csv"} and
         ev["script_sha256"]==G_SHA and ev["status"]=="step43g_prospective_evidence_audited_primary_not_supported" and
         ev["primary_positive_evidence"] is False and ev["exact_endpoint_lock_receipt_replay"] is True and
         ev["source_analysis_manifest_sha256"]==PINS["analysis"][1] and
         ev["source_run_manifest_sha256"]==PINS["endpoint_run"][1] and
         ev["source_lock_manifest_sha256"]==PINS["endpoint_lock"][1],"Step43G evidence binding")
    af,ar=sources["analysis"]
    need(set(af)=={"summary.json","policy_routes_private.json","frozen_design_protocol.json"},"Analysis members")
    lf,lr=sources["endpoint_lock"];rf,rr=sources["endpoint_run"]
    jobs=lr("jobs_private.json");physical=lr("physical_schedule_private.json");scores=rr("scores_private.json")
    need(len(jobs)==len(scores)==800 and len(physical)==799,"Endpoint counts")
    byid={x["logical_id"]:x for x in jobs}
    need(len(byid)==800 and set(byid)==set(scores),"Logical job coverage")
    for i,s in scores.items():
        need(all(s[k]==v for k,v in byid[i].items()),"Bound score job differs")
    rows,np=g.make_rows(scores)
    need(len(rows)==200 and np==799 and len({r["cid"] for r in rows})==100,"Resolved score panel")
    paths,checks=g.verify_routes(rows,ar("policy_routes_private.json"))
    need(checks==3600,"Frozen path count")
    endpoint={};used=set();wanted={"authorization.json","summary.json","scores_private.json"}
    for p in physical:
        k=p["request_sha256"];ids=p["logical_ids"]
        need(k not in endpoint and ids and len(set(ids))==len(ids) and not used.intersection(ids),"Duplicate physical/logical binding")
        need(all(i in byid and byid[i]["request_sha256"]==k and
                 byid[i]["serialized_body_bytes"]==p["serialized_body_bytes"] and
                 byid[i]["image_bytes"]==p["image_bytes"] for i in ids),"Physical costs binding")
        z,files=journal(rf,rr,"generation",k,k);wanted.update(files)
        need(all(scores[i]["answer"]==z["candidate_answer"].strip() for i in ids),"Endpoint receipt answer mismatch")
        endpoint[k]=receipt_metrics(z,p["serialized_body_bytes"],p["image_bytes"]);used.update(ids)
    need(used==set(scores) and set(rf)==wanted,"Endpoint journal coverage")
    wl,wr=sources["writer_lock"];wf,wrr=sources["writer_run"]
    wjobs=wr("jobs_private.json");records=wrr("write_results_private.json")
    need(len(wjobs)==len(records)==200,"Writer job count")
    writer={};writer_groups=set();wanted={"authorization.json","write_results_private.json","sketches_private.json","summary.json"}
    rmap={(r["ep"],r["role"]):r for r in rows}
    for j in wjobs:
        k=j["group"];key=(j["episode"],j["role"])
        need(key in rmap and key not in writer and k not in writer_groups and k in records,"Writer target coverage")
        x=rmap[key];rec=records[k];s=x["g"]["S"];m=x["g"]["M"];l=x["g"]["L"]
        need(rec["episode"]==key[0] and rec["role"]==key[1] and rec["alias"]==j["alias"]==s["alias"] and
             rec["status"]==s["note_status"] and rec["note_block_bytes"]==s["note_block_bytes"] and
             j["M_sha256"]==m["target_M_sha256"] and j["L_sha256"]==l["target_L_sha256"] and
             j["M_bytes"]==m["image_bytes"] and j["L_bytes"]==l["image_bytes"] and
             j["budget_caps"]==x["caps"] and j["history_bytes"]==s["history_bytes"],"Writer/endpoint target join")
        z,files=journal(wf,wrr,"write",k,j["request_sha256"]);wanted.update(files)
        # Count all attempts (including over-byte-cap note) from actual receipt.
        writer[key]=receipt_metrics(z,j["serialized_body_bytes"],j["M_bytes"]);writer_groups.add(k)
    need(set(writer)==set(rmap) and writer_groups==set(records) and set(wf)==wanted,"Writer journal coverage")
    need(Counter(x["status"] for x in records.values())=={"stored":199,"over_byte_cap":1},"Note statuses")
    actual_writer=total(list(writer.values()));actual_endpoint=total(list(endpoint.values()))
    need(val(actual_writer,"image_payload_bytes")==8032268 and val(actual_writer,"serialized_body_bytes")==10813372,"Actual writer costs")
    vectors=[];controls={}
    expected={(v["cap_index"],v["policy"]):v for v in ev["policy_vectors"]}
    need(len(expected)==18,"Evidence vector coverage")
    for b in range(3):
        for n in g.NAMES:
            ps=paths[str(b)][n]
            v=aggregate(g,rows,ps,endpoint,writer,b,n)
            e=expected[b,n]
            need(v["correct"]==e["correct"] and v["per_pass_logical_memory_bytes"]==e["logical_bytes"] and
                 val(v["per_pass"],"serialized_body_bytes")==e["serialized_body_bytes"] and
                 val(v["per_pass"],"attempts")==e["requests"],"Frozen policy totals")
            vectors.append(v);controls[b,n]=v
    unrestricted=[aggregate(g,rows,[[a] for _ in rows],endpoint,writer,None,a) for a in g.ARMS]
    contrasts={}
    for b in range(3):
        for a in ("L","M"):
            u=controls[b,"BASE_then_"+a];v=controls[b,"direct_"+a+"_else_BASE"]
            contrasts[str(b)+a]=dict(cap_index=b,candidate=u["policy"],control=v["policy"],
                   correct_difference=u["correct"]-v["correct"],
                   metrics={k:comparison(u,v,k) for k in FIELDS})
    out=dict(status="step44a_sealed_cost_accounting_complete_no_inference",
             source_manifests={k:h for k,(_,h) in PINS.items()},script_sha256=own(),
             writer_receipts=200,endpoint_receipts=799,logical_endpoint_outcomes=800,
             complete_components=100,questions=200,replayed_policy_path_entries=checks,
             actual_experiment_attempt_costs=dict(writer=actual_writer,endpoint=actual_endpoint),
             unrestricted_endpoints=unrestricted,policy_costs=vectors,
             fixed_route_comparisons=contrasts,
             assumptions=[
                 "Replayed query costs add the actual receipt fields for each reached endpoint, charging repeated requests. No new policy execution.",
                 "Target identities fixed by experiment. Hypothetical prewrite: all 200 target attempts for BASE policies; direct pixel policies only targets whose pixel cannot fit at that cap; D only and unrestricted pixel endpoints no writes. Missing note attempt charged; no target discovery or all-history write costs included.",
                 "Each horizon is repeated passes of the SAME 200-query mix, costs held fixed. This is an accounting sensitivity, not a prediction of actual caching, future query arrival, accuracy, speed, or amortized deployed system benefit.",
                 "Per-request logical cap applies to inference routes only; writer overhead is a separate phase. No aggregate-byte budget, actual disk/GPU footprint, token-memory or energy result.",
                 "Reported prompt_eval_count and optional cached_count are separate as recorded; no assumption about cached token semantics. Missing optional fields are not zero-filled or used for a break-even.",
                 "Server total_duration_ns is vendor telemetry. Receipt wall_seconds includes /api/chat, /api/ps and parsing but excludes pre-call identity checks and journal IO. Different run order/cache/thermal state and sequential fallback effects are unmeasured. Summed times are receipt proxies, NOT live latency.",
                 "Model-assisted authored/verified questions, known target alias, frozen original primary failed. All new contrasts are descriptive costs only; no selected winner or method change."
             ],validation="All members of six pinned directories hash verified. Step43G path replay, score/lock/receipt/target joins. Trust prior renderer replay; no raw HTTP or pixels replayed here.",
             **FLAGS)
    lines=["# Step44A — fixed-panel cost accounting","",
           "Post-hoc receipt accounting only. The Step43F primary remains unsupported.","",
           "| Comparison | Correct difference | Candidate writer attempts | Control writer attempts | Candidate query calls | Control query calls |",
           "|---|---:|---:|---:|---:|---:|"]
    for b in range(3):
        for a in ("L","M"):
            c=contrasts[str(b)+a];x=c["metrics"]["attempts"]
            lines.append(f"| Cap {b}: BASE→{a} vs direct {a} | {c['correct_difference']:+d} | {x['candidate_writer_once']} | {x['control_writer_once']} | {x['candidate_per_pass']} | {x['control_per_pass']} |")
    lines+=["","See summary.json for receipt coverage, per-pass and one-time costs, and fixed-horizon sensitivity.","","## Limits"]+["- "+s for s in out["assumptions"]]
    manifest=seal(root/OUT,{"summary.json":enc(out),"costs_long.csv":csv_table(unrestricted+vectors),
                             "cost_accounting.md":("\n".join(lines)+"\n").encode()})
    # Console view omits large horizon tables; the full values are sealed.
    def short(c):
        return {**{k:v for k,v in c.items() if k!="metrics"},
                "metrics":{m:({**{k:v for k,v in t.items() if k!="horizons"},
                              "saving_ratio_at_repeated_passes":{h:t["horizons"][h]["saving_ratio"] for h in ("1","5","10","100")}}
                             if t["complete"] else t)
                           for m,t in c["metrics"].items()}}
    def endpoint_short(v):
        return dict(policy=v["policy"],correct=v["correct"],
                    logical_memory_bytes=v["per_pass_logical_memory_bytes"],
                    query_only_metrics={k:x["complete_total"] for k,x in v["per_pass"].items()},
                    writer_attempts=val(v["upfront_writer"],"attempts"))
    return dict(status=out["status"],source_manifests=out["source_manifests"],script_sha256=own(),
                writer_receipts=200,endpoint_receipts=799,questions=200,replayed_policy_path_entries=checks,
                actual_experiment_attempt_costs=out["actual_experiment_attempt_costs"],
                unrestricted_endpoints=[endpoint_short(v) for v in unrestricted],
                primary_cost_comparison=short(contrasts["0L"]),high_cap_cost_comparison=short(contrasts["2M"]),
                other_fixed_contrasts={k:{m:dict(complete=t["complete"],query_only_saving_ratio=t.get("query_only_saving_ratio"),
                      sustained_strict_saving_min_integer_passes=t.get("sustained_strict_saving_min_integer_passes"))
                    for m,t in v["metrics"].items()} for k,v in contrasts.items() if k not in ("0L","2M")},
                assumptions=out["assumptions"],**FLAGS,evidence_manifest_sha256=manifest,evidence_directory=str(OUT))

def selftest():
    def met(v,cached=None):
        return dict(attempts=1,serialized_body_bytes=v,image_payload_bytes=0,prompt_eval_count_reported=v,
                    cached_count_reported=cached,eval_count_reported=1,server_total_duration_ns=v,receipt_wall_seconds=float(v))
    x=total([met(2),met(3,0)])
    need(val(x,"cached_count_reported") is None and x["cached_count_reported"]["known"]==1 and val(x,"serialized_body_bytes")==5,"Missing not zero")
    need(val(total([]),"cached_count_reported")==0,"Empty writer cost")
    a=dict(per_pass=total([met(4)]),upfront_writer=total([met(10)]))
    b=dict(per_pass=total([met(6)]),upfront_writer=total([]))
    r=comparison(a,b,"serialized_body_bytes")
    need(r["sustained_strict_saving_min_integer_passes"]==6 and r["horizons"]["5"]["saving_ratio"]==0,"Strict break-even")
    need(comparison(a,b,"cached_count_reported")["complete"] is False,"Missing field contrast")
    g=SimpleNamespace(fits=lambda r,c,a:r["fits"][a][c])
    rows=[dict(ep="x",role="A",fits={"L":[True]*3,"M":[False,False,True]}),
          dict(ep="x",role="B",fits={"L":[False,True,True],"M":[False,False,True]})]
    m={("x","A"):met(3),("x","B"):met(9)}
    need(len(writer_subset(g,rows,0,"BASE_then_L",m))==2 and writer_subset(g,rows,0,"direct_L_else_BASE",m)==[met(9)] and
         writer_subset(g,rows,2,"direct_M_else_BASE",m)==[],"Geometry-only write subset")
    with TemporaryDirectory() as td:
        p=Path(td)/"stage";h=seal(p,{"x.json":enc({"x":1})})
        need(read_tree(p,h)[1]("x.json")=={"x":1} and seal(p,{"x.json":enc({"x":1})})==h,"Sealed roundtrip")
        try:seal(p,{"x.json":enc({"x":2})})
        except ValueError:pass
        else:raise AssertionError("Overwrite not rejected")
    return dict(status="step44a_self_test_passed",missing_telemetry_preserved=True,strict_break_even=True,
                selective_write_accounting=True,manifest_and_overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","audit"))
    p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--evidence-manifest",default=PINS["evidence"][1])
    a=p.parse_args();print(json.dumps(selftest() if a.action=="self-test" else audit(a.root.resolve(),a.evidence_manifest),
                                     indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
