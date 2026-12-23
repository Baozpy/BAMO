#!/usr/bin/env python3
"""BAMO Step52B.-1: exact retrospective ceiling, no inference or dataset read.

Uses already-scored Step49F sealed private cost/score ledger. Recomputes Step49H
from F/G sealed results, never opens original answer keys, questions or images.
Only aggregate metrics leave this program. No new model or judge calls.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

BASE = Path("results/step33")
F = BASE / "captionqa_step49f_later_stage_analysis_v1"
G = BASE / "captionqa_step49g_admission_headroom_v1"
H = BASE / "captionqa_step49h_resolution_reuse_signal_v1"
OUT = BASE / "captionqa_step52b_minus1_paid_cascade_headroom_v1"
ZIP = BASE / "captionqa_step52b_minus1_paid_cascade_headroom_v1_aggregate.zip"
HSCRIPT = Path("experiments/step33/audit_step49h_resolution_reuse_signal.py")
HP = "de3d5580abd7d99653e93ca2797836b7e40b9cdb660bfbfd2b76a8ceb1fe2402"
HS = "054e07ef194158b57d6917c495ba4d2717e0f3b179cc28b1e218527a39d92547"
HSH = "8a6f0a410cc2ac3160e35c4eff1a03f315f18b5be73c977c2580099206b54199"
FP = "8b2896b1587a39b09ee6f57b60f80323aa6e8185846e25284601cb9839976371"
FS = "aaed442f20ecd97c07b7fa00725e4b32169f9abe7830844ce9895232ff509951"
GP = "f8f0a5d3c2b5e067ddc033b0d2fe3c45f045a3bf2b08c98b8be11ebc34de2899"
GS = "d711f3bb23e304635ba0cdce37d009c4233e731c89ef588ad1ba9f7f290a5e3d"
METRICS = ("wall_seconds", "serialized_request_bytes", "prompt_eval_count", "eval_count", "attempt_slots")
STATUS = "step52b_minus1_paid_cascade_headroom_complete"
THRESHOLD = 0.10
EPS_PCT = (0, 5, 10)
LABELS = frozenset("ABCD")
SCOPE = dict(development_only=True, retrospective=True, selected_panel_only=True,
             outcome_visible_oracles=True, source_receipts_replayed_in_step49h=True,
             new_raw_receipt_replay=False, sealed_scored_ledger_read=True,
             original_answer_keys_decoded=0, source_qa_values_read=0, image_pixels_decoded=0,
             model_calls=0, judge_calls=0, network_downloads=0, new_sketch_writes=0,
             new_dataset_read=False, new_sample_selection=False, no_further_expansion=True,
             primary_evaluated=False, primary_positive_evidence=False,
             prospective_evidence=False, independent_replication=False, independent_human_gold=False,
             calibration_authorized=False, endpoint_inference_authorized=False,
             large_sample_collection_authorized=False, risk_guarantee_claimed=False,
             original_results_changed=False, original_labels_changed=False,
             raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
             new_per_item_values_exported=False)

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def enc(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def own():
    return sha(Path(__file__).read_bytes())

def read_file(p):
    need(p.is_file() and not p.is_symlink(), f"Missing or unsafe source member: {p}")
    return p.read_bytes()

def read_seal(out, pin, expected):
    need(out.is_dir() and not out.is_symlink(), f"Missing or unsafe sealed directory: {out}")
    manifest = read_file(out / "manifest.json")
    need(sha(manifest) == pin, f"Manifest pin mismatch: {out}")
    m = json.loads(manifest)
    need(isinstance(m, dict) and set(m) == set(expected), "Unexpected manifest members")
    need({p.name for p in out.iterdir()} == set(expected) | {"manifest.json"}, "Unexpected sealed directory members")
    d = {k: read_file(out / k) for k in expected}
    need(all(sha(v) == m[k] for k, v in d.items()), f"Sealed member mismatch: {out}")
    return d

def protocol():
    # Fixed BEFORE local per-question costs are analysed; historic aggregate
    # knowledge explicitly acknowledged. Not a prospective preregistration.
    return dict(stage="Step52B.-1", horizon=4, episodes=20, questions=80,
        exposure="Post-development cost-headroom diagnostic; Step49H aggregates already known. No new panel.",
        primary_metric="Observed sum of receipt wall_seconds, relative to direct M; not online latency.",
        primary_gate="Zero-new-M-loss, optimally accepted L after paying L on EVERY query. >=10% is headroom not ruled out. Also require valid-answer-only sensitivity >=10% before this gate permits source scouting; not authorization to collect.",
        gate_fraction=THRESHOLD,
        risk_sensitivity="0, 5, 10 percent of 20 eligible episodes, i.e. 0,1,2 episodes allowed with at least one new M-correct/L-wrong answer. Outcome-visible; not calibrated or independent.",
        escalation_gate="If even optimistic paid oracle at observed 10% episode harm is below 10% savings, stop paid cascade for this measured panel/configuration. If zero-loss fails but 10% allowed harm passes, hold (no automatic large-sample collection).",
        score_contract="Use existing identified 0/1 scores. New harm iff M correct and final answer L wrong. M-wrong/L-wrong not new harm but invalid/UNKNOWN may be unusable; report valid literal ABCD-only sensitivity.",
        exact_policy_families={
            "pre_route": "Choose exactly one M or L for each query; perfect outcome/cost foreknowledge. No routing cost.",
            "paid_cascade": "Pay one L receipt on EVERY query; return L if accepted, otherwise pay one M receipt in addition. No new signal cost, routing overhead, construction or online cache simulation.",
            "same_set_paid": "Use exact original Step49H wall-minimal zero-new-loss query Oracle L-answer set, but charge every rejected L probe too."},
        optimization="Enumerate 16 masks per episode; exact DP over allowed harmed-episode count. Costs minimized on same wall_seconds objective. Ties: fewer harms/questions newly wrong, higher correct, fewer acceptances, deterministic mask order.",
        render_sensitivity="Charge the known shared L+M render measurement identically once to direct M and oracle; no independent M-only vs L-only render timing known. This sensitivity is NOT measured deployment total cost.",
        other_metrics="Serialized bytes, prompt_eval_count, eval_count, attempt slots on SAME wall-optimal path; no metric switching. Extra probe costs count even for rejected answers.",
        limitations="Outcome/cost oracle uses actual fixed panel scores. Validity gate is optimistic; no guarantee on new data, H, models, resolutions or alternative representation. Cold costs not known separately; no population confidence statement.",
        source_manifest_pins={"F":FP,"G":GP,"H":HP}, source_summary_pins={"F":FS,"G":GS,"H":HS},
        source_H_script_sha256=HSH)

def load_source(root):
    f = read_seal(root/F, FP, {"summary.json", "policy_paths_private.json", "outcomes_private.json"})
    g = read_seal(root/G, GP, {"summary.json"})
    h = read_seal(root/H, HP, {"summary.json"})
    need(sha(f["summary.json"]) == FS and sha(g["summary.json"]) == GS and sha(h["summary.json"]) == HS,
         "Pinned historical summaries mismatch")
    s = json.loads(f["summary.json"]); gs = json.loads(g["summary.json"]); hs = json.loads(h["summary.json"])
    paths = json.loads(f["policy_paths_private.json"]); ledger = json.loads(f["outcomes_private.json"])
    p = root / HSCRIPT
    need(sha(read_file(p)) == HSH, "Pinned Step49H script mismatch")
    spec = importlib.util.spec_from_file_location("_bamo52b_minus1_h", p)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    # Pure function over the already scored, sealed F outcomes and G summary.
    # DO NOT call H.source/G.parents/F.parents; those replay original keys/media.
    need(mod.AP == FP and mod.GP == GP and mod.GS == GS, "H source constants mismatch")
    need(mod.enc(mod.payload(s, paths, ledger, gs)) == h["summary.json"], "Exact H report replay failed")
    need(s["eligible_episodes"] == hs["eligible_episodes"] == 20 and len(paths) == 20, "Actual panel scope")
    need(s["physical_first_attempt_slots"] == 80 and s["physical_later_attempt_slots"] == 240,
         "Unexpected F attempt scope")
    return s, hs, paths, ledger, mod

def finite_cost(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0

def rows_from(paths, ledger, horizon=4):
    need(1 <= horizon <= 4 and bool(paths), "Panel/horizon")
    episodes = []
    seen = set()
    for ep, z in sorted(paths.items()):
        m = z["direct_M"]["answers"][:horizon]; l = z["direct_L"]["answers"][:horizon]
        need(len(m) == len(l) == horizon, "Paired horizon")
        q = []
        for t, (a, b) in enumerate(zip(m, l), 1):
            need(a != b and a not in seen and b not in seen, "Duplicated M/L receipt")
            seen.update((a,b))
            x,y = ledger[a],ledger[b]
            need(x["episode_id"] == y["episode_id"] == ep and x["turn"] == y["turn"] == t,
                 "Exact same-question pairing")
            need(x["interval"] in ([0,0],[1,1]) and y["interval"] in ([0,0],[1,1]),
                 "Unidentified outcome, fail closed")
            for v in (x,y):
                need(all(finite_cost(v["cost"].get(k)) for k in METRICS), "Missing or invalid per-question cost")
            need(x["cost"]["attempt_slots"] == y["cost"]["attempt_slots"] == 1, "Unexpected attempt cost")
            q.append(dict(m=x["interval"][0],l=y["interval"][0],
                          valid=y["answer"] in LABELS,
                          mc={k:x["cost"][k] for k in METRICS},
                          lc={k:y["cost"][k] for k in METRICS}))
        episodes.append(q)
    need(len(seen) == 2 * len(episodes)*horizon, "Incomplete distinct paired receipt scope")
    return episodes

def amounts(episodes, masks, family):
    need(family in ("pre_route","paid_cascade") and len(episodes)==len(masks), "Policy family")
    final=[]; extras=[]; acc=harm=repair=correct=bad_ep=invalid=0
    m_accepted=[]
    for q, mask in zip(episodes, masks):
        need(0<=mask<2**len(q), "Invalid mask")
        h=0
        for t,r in enumerate(q):
            a=bool(mask & (1<<t))
            final.append(r["lc"] if a else r["mc"])
            if family=="paid_cascade" and not a: extras.append(r["lc"])
            correct+=r["l"] if a else r["m"]
            acc+=a
            h+=int(a and r["m"] and not r["l"])
            repair+=int(a and r["l"] and not r["m"])
            invalid+=int(a and not r["valid"])
            if a:m_accepted.append(r["mc"]["wall_seconds"])
        harm+=h;bad_ep+=bool(h)
    costs={k:math.fsum(r[k] for r in final+extras) for k in METRICS}
    overhead={k:math.fsum(r[k] for r in extras) for k in METRICS}
    return dict(costs=costs, extra_rejected_L_probe_costs=overhead, L_answers=acc,
                correct=correct,newly_wrong=harm,repaired=repair,
                episodes_with_new_loss=bad_ep,accepted_invalid_or_UNKNOWN=invalid,
                accepted_M_wall_seconds=math.fsum(m_accepted))

def key(result,masks):
    return (result["costs"]["wall_seconds"],result["episodes_with_new_loss"],result["newly_wrong"],
            -result["correct"],result["L_answers"],tuple(masks))

def exact(episodes, family, cap, valid_only=False):
    # Every episode contributes exactly 0 or 1 to episode-risk budget.
    # For each budget used exactly, retain the cost-minimal prefix. Tie
    # objectives add across episodes and mask lexicographic order is stable.
    need(0<=cap<=len(episodes), "Risk cap")
    dp={0:((),amounts([],(),family))}
    for i,q in enumerate(episodes):
        candidates=[]
        for mask in range(2**len(q)):
            if valid_only and any(mask&(1<<t) and not r["valid"] for t,r in enumerate(q)): continue
            z=amounts([q],(mask,),family)
            candidates.append((mask,z["episodes_with_new_loss"]))
        nxt={}
        for used,(prefix,_) in dp.items():
            for mask,ep_loss in candidates:
                n=used+ep_loss
                if n>cap:continue
                route=prefix+(mask,)
                a=amounts(episodes[:i+1],route,family)
                if n not in nxt or key(a,route)<key(nxt[n][1],nxt[n][0]):nxt[n]=(route,a)
        need(bool(nxt),"DP has no feasible direct/fallback path")
        dp=nxt
    route,a=min(dp.values(),key=lambda v:key(v[1],v[0]))
    need(a["episodes_with_new_loss"]<=cap and (not valid_only or not a["accepted_invalid_or_UNKNOWN"]),
         "DP constraint violation")
    return route,a

def with_baseline(a,b,render):
    m=b["costs"]["wall_seconds"];c=a["costs"]["wall_seconds"]
    need(m>0 and finite_cost(render),"Baseline or rendering invalid")
    return dict(**a, wall_saving_fraction=1-c/m,
                wall_saving_seconds=m-c,
                wall_saving_fraction_with_common_render=1-(c+render)/(m+render),
                acceptance_fraction=a["L_answers"]/b["questions"],
                weighted_M_wall_acceptance_fraction=a["accepted_M_wall_seconds"]/m,
                observed_episode_harm_fraction=a["episodes_with_new_loss"]/b["episodes"],
                margin_over_10pct_gate_seconds=(1-THRESHOLD)*m-c,
                margin_over_10pct_gate_seconds_with_common_render=(1-THRESHOLD)*(m+render)-(c+render),
                saving_fraction_by_metric_same_wall_route={k:1-a["costs"][k]/b["costs"][k] if b["costs"][k] else None
                                                          for k in METRICS})

def analyse(episodes, render, h0=None, source_masks=None):
    n=len(episodes);nq=sum(map(len,episodes))
    b=dict(**amounts(episodes,(0,)*n,"pre_route"),questions=nq,episodes=n)
    direct_l=amounts(episodes,tuple(2**len(q)-1 for q in episodes),"pre_route")
    need(b["correct"]-direct_l["newly_wrong"]+direct_l["repaired"]==direct_l["correct"],"Score accounting")
    m=b["costs"]["wall_seconds"]; l=direct_l["costs"]["wall_seconds"]
    need(m>0,"Positive reference cost")
    risky=[r for q in episodes for r in q if r["m"] and not r["l"]]
    safe=[r for q in episodes for r in q if not(r["m"] and not r["l"])]
    sums=lambda rows,k:math.fsum(r[k]["wall_seconds"] for r in rows)
    rows={}
    for eps in EPS_PCT:
        cap=n*eps//100
        policy={}
        for family in ("pre_route","paid_cascade"):
            for valid in (False,True):
                route,a=exact(episodes,family,cap,valid)
                name=family+("_valid_only" if valid else "_optimistic")
                need(a["correct"]==b["correct"]-a["newly_wrong"]+a["repaired"],"Policy score accounting")
                policy[name]=with_baseline(a,b,render)
        need(policy["paid_cascade_optimistic"]["costs"]["wall_seconds"]+1e-8>=
             policy["pre_route_optimistic"]["costs"]["wall_seconds"],"Paid overhead lower bound")
        for family in ("pre_route","paid_cascade"):
            need(policy[family+"_valid_only"]["costs"]["wall_seconds"]+1e-8>=
                 policy[family+"_optimistic"]["costs"]["wall_seconds"],"Validity restriction")
        rows[str(eps)]=dict(max_harmed_episodes=cap,policies=policy)
    zero=rows["0"]["policies"]
    cascade_floor=l+sums(risky,"mc")
    pre_floor=math.fsum(r["lc"]["wall_seconds"] if not(r["m"] and not r["l"]) and r["lc"]["wall_seconds"]<r["mc"]["wall_seconds"]
                        else r["mc"]["wall_seconds"] for q in episodes for r in q)
    need(math.isclose(zero["paid_cascade_optimistic"]["costs"]["wall_seconds"],cascade_floor,rel_tol=1e-12,abs_tol=1e-9),
         "Closed-form paid oracle mismatch")
    need(math.isclose(zero["pre_route_optimistic"]["costs"]["wall_seconds"],pre_floor,rel_tol=1e-12,abs_tol=1e-9),"Closed-form pre-route oracle mismatch")
    same=None
    if source_masks is not None:
        old=amounts(episodes,source_masks,"pre_route");same=with_baseline(amounts(episodes,source_masks,"paid_cascade"),b,render)
        need(old["newly_wrong"]==0 and math.isclose(old["costs"]["wall_seconds"],pre_floor,rel_tol=1e-12,abs_tol=1e-9),
             "Old H oracle set mismatch")
        need(same["L_answers"]==old["L_answers"],"Same-set answer identity")
        if h0 is not None:
            need(old["L_answers"]==h0["query_oracle_wall_no_new_loss"]["L_answers"] and
                 old["correct"]==h0["query_oracle_wall_no_new_loss"]["correct"],"Sealed H zero-loss oracle identity")
            for a,name in ((b,"direct_M"),(direct_l,"direct_L"),(old,"query_oracle_wall_no_new_loss")):
                need(a["correct"]==h0[name]["correct"] and all(math.isclose(a["costs"][k],h0[name]["costs"][k],rel_tol=1e-12,abs_tol=1e-9)
                    for k in METRICS),"Sealed H baseline/oracle mismatch")
    a0=zero["paid_cascade_optimistic"]["wall_saving_fraction"]
    v0=zero["paid_cascade_valid_only"]["wall_saving_fraction"]
    a10=rows["10"]["policies"]["paid_cascade_optimistic"]["wall_saving_fraction"]
    if a10<THRESHOLD:
        disposition="stop_measured_paid_cascade_even_hindsight_at_10pct_episode_harm"
    elif a0<THRESHOLD:
        disposition="hold_zero_loss_headroom_below_gate_risk_budget_sensitive"
    elif v0<THRESHOLD:
        disposition="hold_valid_answer_headroom_below_gate"
    else:
        disposition="headroom_not_ruled_out_source_scout_only"
    # The status above concerns receipt-walls on selected development data.
    # Common-render sensitivity and positive extra signal cost may erase margin.
    return dict(episodes=n,questions=nq,direct_M=b,direct_L=with_baseline(direct_l,b,render),
        L_over_M_wall=l/m, common_render_seconds=render,
        unit_cost_approx_zero_harm_acceptance=len(safe)/nq,
        unit_cost_approx_zero_harm_saving=len(safe)/nq-l/m,
        required_wall_weighted_acceptance_at_gate=l/m+THRESHOLD,
        safe_questions=len(safe),harmful_questions=len(risky),
        safe_M_wall_seconds=sums(safe,"mc"),safe_L_wall_seconds=sums(safe,"lc"),
        harmful_M_wall_seconds=sums(risky,"mc"),harmful_L_wall_seconds=sums(risky,"lc"),
        harmful_M_wall_budget_for_10pct=(1-THRESHOLD)*m-l,
        max_harmful_L_wall_for_same_set_10pct=(1-THRESHOLD)*m-pre_floor if h0 and h0["query_oracle_wall_no_new_loss"]["L_answers"]==len(safe) else None,
        H4_original_query_oracle_set_paid=same,
        by_observed_episode_harm_budget_pct=rows,
        primary_zero_harm_paid_oracle_pass_10pct=a0>=THRESHOLD,
        valid_only_zero_harm_paid_oracle_pass_10pct=v0>=THRESHOLD,
        ten_pct_episode_harm_paid_oracle_pass_10pct=a10>=THRESHOLD,
        pre_route_zero_harm_oracle_pass_10pct=zero["pre_route_optimistic"]["wall_saving_fraction"]>=THRESHOLD,
        primary_metric="receipt wall_seconds; all other metrics are descriptive",
        decision=disposition,
        decision_scope="Finite observed panel only; no claim on future population or other low-cost representations. Positive gate not large-sample authorization.")

def self_test():
    # Vary costs, deliberately include safe L costlier than M; also invalid
    # L on an M-wrong item. Check exact DP against full enumeration.
    eps=[
        [dict(m=1,l=1,valid=True,mc=cost(8),lc=cost(2)),
         dict(m=1,l=0,valid=True,mc=cost(11),lc=cost(3)),
         dict(m=0,l=0,valid=False,mc=cost(1),lc=cost(7)),
         dict(m=0,l=1,valid=True,mc=cost(10),lc=cost(4))],
        [dict(m=1,l=1,valid=True,mc=cost(6),lc=cost(2)),
         dict(m=1,l=1,valid=True,mc=cost(7),lc=cost(4)),
         dict(m=1,l=0,valid=True,mc=cost(17),lc=cost(4)),
         dict(m=1,l=1,valid=True,mc=cost(1),lc=cost(5))]]
    tested=0
    for family in ("pre_route","paid_cascade"):
        for valid in (False,True):
            for cap in (0,1,2):
                r,a=exact(eps,family,cap,valid)
                brute=[]
                for mask in itertools.product(range(16),repeat=2):
                    v=amounts(eps,mask,family)
                    if v["episodes_with_new_loss"]<=cap and (not valid or v["accepted_invalid_or_UNKNOWN"]==0):
                        brute.append((key(v,mask),mask,v))
                wanted=min(brute,key=lambda x:x[0])
                need(r==wanted[1] and a==wanted[2],"DP versus exhaustive")
                tested+=1
    result=analyse(eps,2.)
    zero=result["by_observed_episode_harm_budget_pct"]["0"]["policies"]
    need(zero["paid_cascade_optimistic"]["L_answers"]==6 and zero["pre_route_optimistic"]["L_answers"]==4,
         "Sunk L cost means accept additional safe items even if L cost exceeds M")
    need(zero["paid_cascade_optimistic"]["costs"]["wall_seconds"]==59,
         "Hand paid cost: 31 total L + 28 harmful M")
    need(zero["pre_route_optimistic"]["costs"]["wall_seconds"]==42,
         "Hand pre-route cost")
    need(zero["paid_cascade_valid_only"]["accepted_invalid_or_UNKNOWN"]==0 and
         zero["paid_cascade_valid_only"]["costs"]["wall_seconds"]==60,"Forced invalid fallback")
    # Malformed source guard.
    p={"ep":{"direct_M":{"answers":["m"]},"direct_L":{"answers":["l"]}}}
    ledger={k:dict(episode_id="ep",turn=1,interval=[1,1],answer="A",cost=cost(2)) for k in ("m","l")}
    rows_from(p,ledger,1)
    ledger["l"]["cost"]["wall_seconds"]=None
    try: rows_from(p,ledger,1)
    except ValueError: pass
    else: raise AssertionError("Missing cost not rejected")
    need(protocol()["gate_fraction"]==0.10 and protocol()["horizon"]==4,"Frozen gate")
    return dict(status="step52b_minus1_self_test_passed",synthetic_exhaustive_comparisons=tested,
                exact_paid_oracle=True,exact_pre_route_oracle=True,valid_fallback=True,
                sunk_cost_acceptance=True,missing_cost_guard=True,protocol_sha256=sha(enc(protocol())),
                script_sha256=own(),model_calls=0)

def cost(w):
    return dict(wall_seconds=w,serialized_request_bytes=100*w,prompt_eval_count=3*w,eval_count=2,attempt_slots=1)

def seal(out, data):
    need(not out.exists() and not out.is_symlink(),"Refuse overwrite of prior audit")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".step52bminus1-",dir=out.parent) as d:
        p=Path(d)/"sealed";p.mkdir()
        manifest=enc({k:sha(v) for k,v in data.items()})
        for k,v in {**data,"manifest.json":manifest}.items():(p/k).write_bytes(v)
        need(not out.exists() and not out.is_symlink(),"Output path already exists")
        p.rename(out)
    pin=sha(manifest)
    need(read_seal(out,pin,set(data))==data,"Written audit verification")
    return pin

def audit(root):
    need(not (root/OUT).exists(),"Refuse overwrite")
    s,hs,paths,ledger,hmod=load_source(root)
    ep=rows_from(paths,ledger,4)
    masks=[]
    for _,z in sorted(paths.items()):
        a,_=hmod.options(z,4,ledger)["query_oracle_wall_no_new_loss"]
        masks.append(sum(1<<t for t,(x,y) in enumerate(zip(a,z["direct_L"]["answers"])) if x==y))
    h0=hs["by_horizon"]["4"]["policies"]
    render=s["actual_batch_wall_seconds"]["rendering"]
    r=analyse(ep,render,h0,tuple(masks))
    need(r["questions"]==80 and r["direct_M"]["correct"]==75 and r["direct_L"]["correct"]==56 and
         r["harmful_questions"]==20 and r["safe_questions"]==60,"Actual outcome identity")
    report=dict(status=STATUS,protocol_sha256=sha(enc(protocol())),script_sha256=own(),
                source_F_analysis_manifest_sha256=FP,source_G_audit_manifest_sha256=GP,
                source_H_audit_manifest_sha256=HP,source_H_summary_sha256=HS,
                source_H_report_exactly_recomputed=True,**SCOPE,**r)
    pin=seal(root/OUT,{"protocol.json":enc(protocol()),"summary.json":enc(report)})
    compact={}
    for budget,v in r["by_observed_episode_harm_budget_pct"].items():
        compact[budget]={"max_harmed_episodes":v["max_harmed_episodes"],"policies":{}}
        for k,w in v["policies"].items():
            compact[budget]["policies"][k]={q:w[q] for q in ("correct","newly_wrong","episodes_with_new_loss","L_answers","accepted_invalid_or_UNKNOWN",
                       "wall_saving_fraction","wall_saving_fraction_with_common_render","margin_over_10pct_gate_seconds")}
            compact[budget]["policies"][k]["wall_seconds"]=w["costs"]["wall_seconds"]
    summary={k:r[k] for k in ("episodes","questions","L_over_M_wall","required_wall_weighted_acceptance_at_gate",
            "safe_questions","harmful_questions","safe_M_wall_seconds","safe_L_wall_seconds","harmful_M_wall_seconds","harmful_L_wall_seconds",
            "unit_cost_approx_zero_harm_saving","common_render_seconds","harmful_M_wall_budget_for_10pct",
            "primary_zero_harm_paid_oracle_pass_10pct","valid_only_zero_harm_paid_oracle_pass_10pct",
            "ten_pct_episode_harm_paid_oracle_pass_10pct","pre_route_zero_harm_oracle_pass_10pct","decision","decision_scope")}
    return dict(status=STATUS,audit_manifest_sha256=pin,protocol_sha256=report["protocol_sha256"],script_sha256=own(),
                source_H_report_exactly_recomputed=True,**summary,
                direct_M_wall_seconds=r["direct_M"]["costs"]["wall_seconds"],direct_L_wall_seconds=r["direct_L"]["costs"]["wall_seconds"],
                original_H_query_oracle_set_paid_wall_saving_fraction=r["H4_original_query_oracle_set_paid"]["wall_saving_fraction"],
                by_observed_episode_harm_budget_pct=compact,model_calls=0,judge_calls=0,
                new_dataset_read=False,large_sample_collection_authorized=False,prospective_evidence=False)

def export(root,pin):
    d=read_seal(root/OUT,pin,{"protocol.json","summary.json"})
    j=json.loads(d["summary.json"])
    need(d["protocol.json"]==enc(protocol()) and j["status"]==STATUS and j["script_sha256"]==own() and
         j["protocol_sha256"]==sha(d["protocol.json"]) and j["source_H_audit_manifest_sha256"]==HP,
         "Audit protocol/source mismatch")
    d["provenance.json"]=enc(dict(audit_manifest_sha256=pin,script_sha256=own(),source_H_audit_manifest_sha256=HP,
                                    source_F_analysis_manifest_sha256=FP,source_G_audit_manifest_sha256=GP))
    d["manifest.json"]=enc({k:sha(v) for k,v in d.items()})
    target=root/ZIP
    need(not target.exists() and not target.is_symlink(),"Refuse overwrite")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(d.items()):z.writestr(k,v)
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None and set(z.namelist())==set(d) and all(z.read(k)==v for k,v in d.items()),"Export verification")
    return dict(status="step52b_minus1_aggregate_export_complete",path=str(ZIP),archive_sha256=sha(target.read_bytes()),
                aggregate_manifest_sha256=sha(d["manifest.json"]),audit_manifest_sha256=pin,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit","export"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--resolution-audit-manifest")
    p.add_argument("--audit-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(os.environ.get("HF_HUB_OFFLINE")=="1" and a.confirm_local_noncommercial_research,"Offline local noncommercial confirmation required")
    if a.action=="export":return export(a.root.resolve(),a.audit_manifest)
    need(a.resolution_audit_manifest==HP,"Exact Step49H manifest required")
    return audit(a.root.resolve())

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
