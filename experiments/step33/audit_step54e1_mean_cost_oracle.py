#!/usr/bin/env python3
"""Final BAMO post-result sensitivity: replace scored receipt costs by
tier x domain means; one DP, fixed outcomes, measured per-scene render and common
startup. No inference, no new scenes, no change to old results or stop.
Requires the exact pinned closeout helper and original sealed local inputs.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, sys, zipfile
from pathlib import Path
sys.dont_write_bytecode = True
HELPER_SHA = "f2cee5ec19a04c25413efd7affeea5f7497cd2e155631f432acda72aa5bbb079"
CLOSEOUT_SHA = "523b0616c6518cc60b2802debb365e0ff4361164cbcc79eeb67f23f437fe904e"
CLOSEOUT_MANIFEST_SHA = "7f06939e6eb6095d3734c4fec6a6afc88fc9dc92ddbab86f5014522f12926f16"
SIDES = (512,256,192,128)
DOMAINS = ("table","chart","spatial_grid")
def need(x,msg):
    if not x: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def close(x,y): return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-8)
def encode(x):return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()

def import_helper(path):
    need(sha(path.read_bytes())==HELPER_SHA,"closeout helper checksum mismatch")
    spec=importlib.util.spec_from_file_location("pinned_e1_closeout",path)
    h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h)
    return h

def validated_original(path):
    need(sha(path.read_bytes())==CLOSEOUT_SHA,"original closeout ZIP SHA mismatch")
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None and set(z.namelist())=={"summary.json","README.md","manifest.json"} and len(z.namelist())==3,"closeout ZIP integrity or membership")
        mb=z.read("manifest.json");need(sha(mb)==CLOSEOUT_MANIFEST_SHA,"manifest SHA mismatch")
        m=json.loads(mb);need(set(m)=={"summary.json","README.md"} and all(sha(z.read(k))==v for k,v in m.items()),"manifest members mismatch")
        o=json.loads(z.read("summary.json"))
    need(o["script_sha256"]==HELPER_SHA and o["model_calls"]==0 and o["original_stop_preserved"] is True and o["primary_positive_evidence"] is False,"prior closeout scope")
    return o

def smooth(per,domains,*,real):
    grouped=collections.defaultdict(list)
    for (ep,s,q),r in per.items():
        c=r["cost"]
        need(math.isfinite(c) and c>=0 and s in SIDES and domains[ep] in DOMAINS,"invalid cost or domain")
        grouped[(domains[ep],s)].append(c)
    if real:
        need(set(grouped)==set((d,s) for d in DOMAINS for s in SIDES),"incomplete cells")
        need(all(len(v)==64 for v in grouped.values()),"not 64 reads per tier/domain")
    means={k:math.fsum(v)/len(v) for k,v in grouped.items()}
    new={(ep,s,q):dict(r,cost=means[(domains[ep],s)]) for (ep,s,q),r in per.items()}
    for k,v in grouped.items():
        d,s=k
        need(close(math.fsum(v),math.fsum(r["cost"] for (ep,side,q),r in new.items() if domains[ep]==d and side==s)),"smoothing failed to preserve stratum total")
    need(all(new[k]["harm"]==r["harm"] and new[k]["correct"]==r["correct"] for k,r in per.items()),"changed labels")
    return new,{f"{d}/{s}":{"read_count":len(grouped[(d,s)]),"mean_wall_plus_body_seconds":c} for (d,s),c in means.items()}

def run(h,root,out,generator,original):
    old=validated_original(original)
    need(old["source_manifest_pins"]==h.PINS,"source lineage mismatch")
    rows,per,rend,epqs,domains,shared,programs,inventory=h.collect(root,generator)
    need(len(per)==768 and len(epqs)==48 and len(rows)==772,"unexpected receipt count")
    z,means=smooth(per,domains,real=True)
    # Only one run of the pinned DP on the smoothed costs: it returns both budgets.
    result=h.best_oracle(z,rend,epqs,domains,shared,budget=4)
    raw=old["oracle"]
    need(close(result["baseline_M_seconds"],raw["baseline_M_seconds"]),"M total changed")
    need(close(result["domain_hindsight_512_256_256"]["cost_seconds"],raw["domain_hindsight_512_256_256"]["cost_seconds"]),"static baseline changed")
    need(result["domain_hindsight_512_256_256"]["correct"]==raw["domain_hindsight_512_256_256"]["correct"] and result["domain_hindsight_512_256_256"]["harmed_episodes"]==raw["domain_hindsight_512_256_256"]["harmed_episodes"],"static outcomes changed")
    gap_raw=raw["gross_increment_vs_domain_pp"];gap_mean=result["gross_increment_vs_domain_pp"]
    result["scope"]="Exact same-panel DP after replacing scored receipt wall+body costs with domain x tier means, retaining realized per-scene selected-tier renders and common startup; same labels and observed 4/48 harm budget. No actual mixed-tier runtime, selector or cache control."
    result["trace_gross_gap_below_10pp"]=gap_mean<10
    delta={
       "raw_gross_increment_vs_domain_pp":gap_raw,
       "mean_cost_gross_increment_vs_domain_pp":gap_mean,
       "raw_minus_mean_increment_pp": gap_raw-gap_mean,
       "raw_zero_harm_saving":raw["optimal_zero_observed_harm"]["saving"],
       "mean_zero_harm_saving":result["optimal_zero_observed_harm"]["saving"],
       "raw_minus_mean_zero_harm_saving_pp":100*(raw["optimal_zero_observed_harm"]["saving"]-result["optimal_zero_observed_harm"]["saving"]),
       "common_hypothetical_overhead_fraction_of_M":.04,
       "mean_cost_net_increment_vs_domain_pp":result["net_increment_vs_domain_pp"],
       "raw_minus_mean_interpretation":"Sensitivity to suppressing within-domain-tier receipt-cost variation. It removes real heterogeneity as well as noise and can change selected tiers, so the difference is not an identified estimate of timing noise or a causal correction."
    }
    summary={"status":"step54e1_mean_cost_oracle_readonly_descriptive_complete","post_result":True,
      "model_calls":0,"judge_calls":0,"network_requests":0,"new_scenes":0,"new_inference_authorized":False,
      "original_stop_preserved":True,"primary_positive_evidence":False,
      "one_smoothed_dp_execution":True,"source_manifest_pins":h.PINS,
      "original_closeout_archive_sha256":CLOSEOUT_SHA,"original_closeout_manifest_sha256":CLOSEOUT_MANIFEST_SHA,
      "closeout_helper_sha256":HELPER_SHA,"script_sha256":sha(Path(__file__).read_bytes()),
      "means":means,"always_M_and_static_mapping_totals_preserved":True,
      "render_and_startup_unchanged":True,"outcomes_unchanged":True,
      "raw_trace_oracle":raw,"smoothed_oracle":result,"sensitivity":delta,
      "private_procedural_keys_decoded_locally":192,"raw_qa_or_images_exported":False,
      "receipt_inventory":inventory}
    payload={"summary.json":encode(summary),"README.md":b"One post-result sensitivity on the existing E.1 development receipts; no new inference or gates. Replaces each scored wall+body cost by its domain/tier mean. Render and startup unchanged. No raw receipt rows or QA exported. Raw-minus-mean is sensitivity, not isolated noise.\n"}
    mb=encode({k:sha(v) for k,v in payload.items()});payload["manifest.json"]=mb
    with out.open("xb") as f,zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as zipf:
        for k,v in payload.items():zipf.writestr(k,v)
    with zipfile.ZipFile(out) as z:
        need(z.testzip() is None and all(sha(z.read(k))==sha(v) for k,v in payload.items()),"output integrity")
    print(json.dumps({k:summary[k] for k in ("status","model_calls","original_stop_preserved","source_manifest_pins","smoothed_oracle","sensitivity")} | {"path":str(out),"archive_sha256":sha(out.read_bytes()),"manifest_sha256":sha(mb)},indent=2))

def self_test(h):
    per={};rend={};domains={"e1":"table","e2":"table"};epqs={e:list("abcd") for e in domains}
    for e in domains:
        for s in SIDES:
            rend[(e,s)]={"render_seconds":.5}
            for i,q in enumerate(epqs[e]):
                base={512:10,256:2,192:3,128:4}[s]
                jitter=(-1 if i%2==0 else 1) if s!=512 else 0
                per[(e,s,q)]={"cost":base+jitter,"correct":1,"harm":0}
    # Artificial cost variation only; actual historical receipts never opened.
    old={k:dict(v) for k,v in per.items()}
    new,means=smooth(per,domains,real=False)
    need(per==old and all(new[e,256,q]["cost"]==2 for e in domains for q in epqs[e]),"mean or mutation")
    need(means["table/256"]["read_count"]==8,"group count")
    result=h.best_oracle(new,rend,epqs,domains,3.,budget=0)
    need(close(result["baseline_M_seconds"],84.) and close(result["optimal_at_observed_budget"]["cost_seconds"],20.) and result["optimal_at_observed_budget"]["harmed_episodes"]==0,"smoothed DP arithmetic")
    print(json.dumps({"status":"mean_cost_oracle_synthetic_self_test_passed","model_calls":0,"real_data_opened":False,"stratum_totals_preserved":True,"no_mutation":True,"smoothed_dp_arithmetic":True},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--helper",type=Path,default=Path("experiments/step33/audit_step54e1_closeout.py"))
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("self-test")
    a=sub.add_parser("audit");a.add_argument("--source-root",type=Path,default=Path("results/step33"))
    a.add_argument("--generator",type=Path,default=Path("experiments/step33/prepare_step53a_programmatic_gold_development.py"))
    a.add_argument("--original-closeout",type=Path,default=Path("results/step33/BAMO_Step54E1_Closeout_v1.zip"))
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--confirm-readonly-single-mean-cost-sensitivity",action="store_true")
    q=p.parse_args();h=import_helper(q.helper)
    if q.mode=="self-test":self_test(h);return
    need(q.confirm_readonly_single_mean_cost_sensitivity,"explicit authorization required")
    root=q.source_root.resolve(strict=True);out=q.out.parent.resolve(strict=True)/q.out.name
    need(not out.exists() and not out.is_symlink() and out.suffix==".zip","output exists or wrong suffix")
    need(all(root/name not in out.parents for name in h.NAMES.values()),"output inside sealed source")
    run(h,root,out,q.generator,q.original_closeout)
if __name__=="__main__":
    try:main()
    except (ValueError,KeyError,TypeError,OSError) as e:raise SystemExit("MEAN COST ORACLE STOPPED: "+str(e))
