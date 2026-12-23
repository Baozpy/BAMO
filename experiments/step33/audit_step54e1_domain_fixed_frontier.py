#!/usr/bin/env python3
"""BAMO Step54E.1 post-result domain replay: actual sealed cost receipts and
existing aggregate correctness counts only. No inference, calibration, selection
of test data, gold decoding, or modification of earlier failure decisions.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, io, itertools, json, math, zipfile
from pathlib import Path

BASE=Path("results/step33")
NAMES={"lock":"bamo_step54e1_warm_distinct_query_lock_v1",
       "run":"bamo_step54e1_warm_distinct_query_run_v1",
       "analysis":"bamo_step54e1_warm_distinct_query_analysis_v1"}
PINS={"lock":"eec0752895ec46486d44193dd9efc4a57520ad368c211b60c8fc344b5e974723",
      "run":"b4f57f3972b7a7f8e49a4f9f514240cbd920fbebf8d0590484e1246ccc198b10",
      "analysis":"82f2db43e3fb210bc0e88a7fc7fb99ff98b2bd0243451e30eb8c898d22ccf8e5"}
E1SCRIPT="7508026b356693c3fb000730dff70bd0b7fa9ef29790c01bc8b0700cfb9937b8"
DOMAINS=("table","chart","spatial_grid")
SIDES=(512,256,192,128)
EPS=.10; SAVING=.10; N=48; Q=192; WARMUP=4; CALLS=772
SUGGESTED=(512,256,256)

def need(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def jbytes(x):return (json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
def close(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8)
def finite(v):return type(v) in (int,float) and math.isfinite(v) and v>=0

class Pinned:
    """Read only needed manifest-pinned members; never read gold or prompts."""
    def __init__(self,path,pin):
        self.path=path
        need(path.is_dir() and not path.is_symlink(),"missing/aliased source: "+str(path))
        p=path/"manifest.json"
        need(p.is_file() and not p.is_symlink(),"missing manifest")
        b=p.read_bytes();need(sha(b)==pin,"manifest pin mismatch: "+str(path))
        self.m=json.loads(b)
        need(isinstance(self.m,dict),"manifest schema")
    def get(self,name):
        need(Path(name).name==name and name in self.m,"unexpected source member")
        p=self.path/name;need(p.is_file() and not p.is_symlink(),"missing/aliased member: "+name)
        b=p.read_bytes();need(sha(b)==self.m[name],"member hash mismatch: "+name)
        return json.loads(b)

def collect(root):
    lock,run,an=[Pinned(root/NAMES[k],PINS[k]) for k in ("lock","run","analysis")]
    ls=lock.get("summary.json");rs=run.get("summary.json");a=an.get("summary.json")
    need(ls["script_sha256"]==rs["script_sha256"]==a["script_sha256"]==E1SCRIPT,"script identity")
    need(ls["episodes"]==48 and ls["questions"]==192 and ls["attempt_slots"]==772 and ls["fixture"] is False,"lock scope")
    need(rs["complete"] is True and rs["status"]=="step54e1_generation_complete_evaluation_pending"
         and rs["charged_attempt_slots"]==rs["authorized_attempt_slots"]==rs["model_calls"]==772
         and rs["lock_manifest_sha256"]==PINS["lock"] and rs["parent_E0_stop_preserved"] is True,"run scope")
    need(a["status"]=="step54e1_warm_distinct_query_analysis_complete"
         and a["source_lock_manifest_sha256"]==PINS["lock"] and a["source_run_manifest_sha256"]==PINS["run"]
         and a["new_model_calls"]==0 and a["original_run_model_calls"]==772
         and a["procedural_development_episodes"]==48 and a["scored_calls"]==768
         and a["questions"]==192 and a["warmup_calls"]==4 and a["tiers_not_rejected"]==[]
         and a["reference_quality_check_passed"] is True and a["unexpected_load_slots"]==0
         and a["post_result_management_action"]=="stop_new_low_harm_fixed_tier_premise_at_this_pilot"
         and a["no_more_inference_authorized"] is True and a["parent_E0_stop_preserved"] is True
         and a["primary_positive_evidence"] is False,"analysis scope/stop")
    slots=lock.get("slots.json");render=lock.get("render_private.json")
    need(len(slots)==CALLS and [s["slot"] for s in slots]==list(range(1,CALLS+1)),"slot order")
    need(len(render)==N*4+WARMUP,"render count")
    rend={}
    for r in render:
        key=(r["episode_id"],r["side"])
        need(key not in rend and r["side"] in SIDES and finite(r["render_seconds"]),"render key/cost")
        rend[key]=r
    rows=[];byep=collections.defaultdict(list)
    warm=[]
    for s in slots:
        r=run.get(f"receipt_{s['slot']:04d}.json")
        need(all(r.get(k)==v for k,v in s.items()) and r["status"]=="generated","receipt binding")
        need(r["side"] in SIDES and r["domain"] in DOMAINS and finite(r["wall_seconds"]) and r["wall_seconds"]>0 and finite(r["body_seconds"]),"cost/scope")
        # Do not inspect r["parsed"]["answer"]; original analysis provides domain counts.
        key=(r["episode_id"],r["side"]);need(key in rend,"render missing")
        rr=rend[key]
        need(rr["domain"]==r["domain"] and rr["warmup"]==r["warmup"],"render binding")
        if s["slot"]<=WARMUP:
            need(r["warmup"] is True,"warmup binding");warm.append(r)
        else:
            need(r["warmup"] is False,"scored binding");byep[key].append(r)
        rows.append(r)
    need(len(warm)==4 and {r["side"] for r in warm}==set(SIDES),"warmup coverage")
    need(len(byep)==48*4 and set(rend)==set(byep)|{(r["episode_id"],r["side"]) for r in warm},"render/score coverage")
    shared=sum(r["wall_seconds"]+r["body_seconds"]+rend[(r["episode_id"],r["side"])]["render_seconds"] for r in warm)
    need(close(shared,a["warmup_common_cost_seconds"]),"startup arithmetic")
    epdomains={};eqs={};per=collections.defaultdict(lambda:dict(episodes=0,wall_seconds=0.,body_seconds=0.,render_seconds=0.))
    for (ep,side),rr in byep.items():
        need(len(rr)==4 and len({x["domain"] for x in rr})==1 and len({x["question_id"] for x in rr})==4,"episode slots")
        d=rr[0]["domain"]
        need(epdomains.setdefault(ep,d)==d,"episode domain changed")
        qset=set(x["question_id"] for x in rr)
        need(eqs.setdefault(ep,qset)==qset,"paired question identity")
        o=per[(d,side)];o["episodes"]+=1
        o["wall_seconds"]+=sum(x["wall_seconds"] for x in rr)
        o["body_seconds"]+=sum(x["body_seconds"] for x in rr)
        o["render_seconds"]+=rend[(ep,side)]["render_seconds"]
    need(len(epdomains)==48 and len(set().union(*eqs.values()))==192,"episode/question coverage")
    for d,side in itertools.product(DOMAINS,SIDES):
        o=per[(d,side)];counts=a["by_side"][str(side)]["by_domain"][d]
        need(o["episodes"]==counts["episodes"]==16,"domain coverage")
        for k in ("correct","harmed_episodes","newly_wrong"):
            v=counts[k]
            need(type(v) is int and 0<=v<=(16 if k=="harmed_episodes" else 64),"aggregate count bounds")
            o[k]=v
        o["questions"]=64
        o["warm_cost"]=o["wall_seconds"]+o["body_seconds"]+o["render_seconds"]
    for side in SIDES:
        s=a["by_side"][str(side)]
        need(s["questions"]==192 and s["episodes"]==48 and s["triage_not_rejected"] is False,"tier scope")
        need(s["invalid"]==0,"unexpected invalid answers")
        need(all(sum(per[(d,side)][k] for d in DOMAINS)==s[k] for k in ("correct","newly_wrong","harmed_episodes")),"score aggregate mismatch")
        need(close(sum(per[(d,side)]["wall_seconds"] for d in DOMAINS),s["wall_seconds"]),"wall total")
        need(close(sum(per[(d,side)]["warm_cost"] for d in DOMAINS),s["warm_render_body_and_wall_seconds"]),"warm total")
        need(close(sum(per[(d,side)]["warm_cost"] for d in DOMAINS)+shared,s["cost_with_common_startup"]),"full total")
    return dict(per),shared

def enumerate_maps(per,shared):
    need(set(per)==set(itertools.product(DOMAINS,SIDES)),"domain/tier matrix coverage")
    baseline=sum(per[(d,512)]["warm_cost"] for d in DOMAINS)+shared
    need(baseline>0,"nonpositive baseline")
    allrows=[]
    for mapping in itertools.product(SIDES,repeat=3):
        r=[per[(d,s)] for d,s in zip(DOMAINS,mapping)]
        cor=sum(x["correct"] for x in r);harm=sum(x["harmed_episodes"] for x in r)
        wrong=sum(x["newly_wrong"] for x in r)
        warm=sum(x["warm_cost"] for x in r);full=warm+shared
        saving=1-full/baseline
        allrows.append(dict(zip(DOMAINS,mapping),correct=cor,questions=Q,accuracy=cor/Q,
             newly_wrong=wrong,harmed_episodes=harm,episodes=N,observed_episode_harm=harm/N,
             warm_cost_seconds=warm,common_startup_seconds=shared,full_cost_seconds=full,saving=saving,
             constant_tier=len(set(mapping))==1,suggested_posthoc_mapping=mapping==SUGGESTED,
             observed_risk_threshold_met=harm/N<=EPS,observed_savings_threshold_met=saving>=SAVING,
             observed_both_numeric_thresholds_met=harm/N<=EPS and saving>=SAVING))
    need(len(allrows)==64,"enumeration count")
    for r in allrows:
        r["pareto_nondominated_cost_harm"]=not any(
             x["harmed_episodes"]<=r["harmed_episodes"] and x["full_cost_seconds"]<=r["full_cost_seconds"]
             and (x["harmed_episodes"]<r["harmed_episodes"] or x["full_cost_seconds"]<r["full_cost_seconds"])
             for x in allrows)
    feasible=[r for r in allrows if r["observed_risk_threshold_met"]]
    best=min(feasible,key=lambda r:(r["full_cost_seconds"],r["harmed_episodes"],-r["correct"],tuple(r[d] for d in DOMAINS)))
    constants=[r for r in allrows if r["constant_tier"]]
    m=next(r for r in constants if r["table"]==512)
    suggested=next(r for r in allrows if r["suggested_posthoc_mapping"])
    return allrows,dict(
        observed_risk_feasible_configs=len(feasible),
        observed_both_numeric_thresholds_configs=sum(r["observed_both_numeric_thresholds_met"] for r in allrows),
        observed_both_numeric_thresholds_constant_configs=sum(r["observed_both_numeric_thresholds_met"] for r in constants),
        fixed_all_M=m,constant_tiers=constants,suggested_posthoc_mapping=suggested,
        hindsight_best_domain_mapping_at_observed_risk_budget=best,
        pareto_frontier=[r for r in allrows if r["pareto_nondominated_cost_harm"]])

def csvbytes(rows):
    b=io.StringIO(newline="");w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows);return b.getvalue().encode()

def audit(root,out):
    root=root.resolve(strict=True);out=out.absolute()
    need(out.parent.is_dir() and not out.exists() and not out.is_symlink(),"output exists or parent missing")
    out=out.parent.resolve(strict=True)/out.name
    need(all(root/name not in out.parents and out!=root/name for name in NAMES.values()),"output within source")
    per,shared=collect(root)
    rows,m=enumerate_maps(per,shared)
    summary=dict(status="step54e1_domain_fixed_frontier_descriptive_complete",source_manifest_sha256=PINS,
        script_sha256=sha(Path(__file__).read_bytes()),fully_enumerated_mappings=64,domains=list(DOMAINS),tiers=list(SIDES),
        original_stop_preserved=True,parent_E0_stop_preserved=True,post_result_analysis=True,
        new_endpoint_calls=0,new_model_calls=0,judge_calls=0,network_requests=0,
        gold_values_decoded=0,raw_answers_exported=False,prior_results_changed=False,
        endpoint_inference_authorized=False,calibration_authorized=False,independent_test=False,
        primary_positive_evidence=False,population_risk_guarantee=False,
        scope="All 64 domain-to-fixed-tier mappings on the existing 48-scene development panel. Domain metadata is privileged by procedural generation; classification overhead not measured. No per-query training or choices. Numerical thresholds are descriptive only; hindsight optimization among 64, not deployable or a continuation gate.",
        measured_accounting="Reconstructed receipt wall + locked body serialization + one-time tier render per episode; same full common startup charge for every mapping. Original aggregate domain counts reused without decoding keys.",**m)
    domrows=[dict(domain=d,side=side,**per[(d,side)]) for d,side in itertools.product(DOMAINS,SIDES)]
    payload={"summary.json":jbytes(summary),"all_64_mappings.csv":csvbytes(rows),"domain_tier_cost_counts.csv":csvbytes(domrows),
         "README.md":b"Post-result read-only finite-grid replay. All 64 configurations included. No new model calls, no gold or question export, no new selection/continuation gate. Correctness/harm counts are from the sealed original domain summaries; costs are checked against all original tier totals. Neither the posthoc suggested policy nor the hindsight best is an independent test or a proof of a new method.\n"}
    manifest=jbytes({k:sha(v) for k,v in sorted(payload.items())});payload["manifest.json"]=manifest
    with out.open("xb") as f,zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(payload.items()):z.writestr(k,v)
    with zipfile.ZipFile(out) as z:
        need(z.testzip() is None and set(z.namelist())==set(payload),"ZIP integrity")
        need(all(sha(z.read(k))==sha(v) for k,v in payload.items()),"ZIP member hash")
    # Keep terminal output concise; every configuration remains in archive.
    print(json.dumps(dict(summary,archive_sha256=sha(out.read_bytes()),archive_manifest_sha256=sha(manifest),path=str(out)),indent=2))

def self_test():
    per={}
    for d,s in itertools.product(DOMAINS,SIDES):
        c,h=(64,0) if s==512 else ((57,6) if d=="table" else (64,0) if d=="chart" else (62,1))
        per[(d,s)]=dict(correct=c,harmed_episodes=h,newly_wrong=64-c,warm_cost=(100 if s==512 else 60))
    rows,x=enumerate_maps(per,30.)
    need(len(rows)==64 and len({tuple(r[d] for d in DOMAINS) for r in rows})==64,"enumeration uniqueness")
    r=x["suggested_posthoc_mapping"]
    need(r["correct"]==190 and r["harmed_episodes"]==1 and close(r["saving"],1-250/330),"synthetic arithmetic")
    need(x["observed_both_numeric_thresholds_constant_configs"]==0,"constant check")
    need(r["observed_both_numeric_thresholds_met"],"numeric threshold")
    need(close(x["fixed_all_M"]["saving"],0),"baseline check")
    print(json.dumps(dict(status="step54e1_domain_fixed_frontier_self_test_passed",synthetic_mappings=64,shared_startup_arithmetic=True,synthetic_only=True,actual_run_opened=False,model_calls=0),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    s.add_parser("self-test")
    a=s.add_parser("audit");a.add_argument("--source-root",type=Path,default=BASE);a.add_argument("--out",type=Path,required=True)
    q=p.parse_args()
    if q.cmd=="self-test":self_test()
    else:audit(q.source_root,q.out)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile) as e:raise SystemExit("DOMAIN REPLAY STOPPED: "+str(e))
