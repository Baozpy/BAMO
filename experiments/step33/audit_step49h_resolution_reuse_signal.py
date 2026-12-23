#!/usr/bin/env python3
"""Step49H: costed cross-question resolution-reuse diagnostic, no inference.

Only replay the sealed Step49F/G development panel. The first-visit probe uses
the actual M1 and L1 answer labels (not correctness) and charges both receipts.
Oracle comparisons have hindsight, not predictive or deployment value.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import zipfile

BASE = Path("results/step33")
OUT = BASE / "captionqa_step49h_resolution_reuse_signal_v1"
ZIP = BASE / "captionqa_step49h_resolution_reuse_signal_v1_aggregate.zip"
GFILE = Path("experiments/step33/audit_step49g_selective_admission_headroom.py")
G_SHA = "2290839efe1bbb6bc796b6f7566b5b985e774ceafff170604c3378f02c9f7cb9"
GP = "f8f0a5d3c2b5e067ddc033b0d2fe3c45f045a3bf2b08c98b8be11ebc34de2899"
GS = "d711f3bb23e304635ba0cdce37d009c4233e731c89ef588ad1ba9f7f290a5e3d"
GZIP_SHA = "d358165678fe98a4b46bfea62b5dcf845924d15c297a69de24bba7cf1dae0ee3"
AP = "8b2896b1587a39b09ee6f57b60f80323aa6e8185846e25284601cb9839976371"
METRICS = ("wall_seconds", "serialized_request_bytes", "prompt_eval_count", "eval_count", "attempt_slots")
LABELS = frozenset("ABCD")
POLICIES = ("direct_M", "direct_L", "first_M_then_L",
            "probe_all_M", "probe_all_L", "probe_agree",
            "static_image_oracle_wall_no_new_loss", "query_oracle_wall_no_new_loss",
            "mandatory_probe_oracle_wall_no_new_loss")

SCOPE = dict(development_only=True, retrospective=True, selected_panel_only=True,
             model_calls=0, judge_calls=0, network_downloads=0, new_sketch_writes=0,
             new_dataset_read=False, old_step48_per_item_read=False, new_sample_selection=False,
             no_further_expansion=True, outcome_visible_oracles=True, trained_router=False,
             prospective_evidence=False, method_frozen_for_new_test=False,
             primary_evaluated=False, primary_positive_evidence=False, independent_replication=False,
             independent_human_gold=False, calibration_authorized=False, inference_authorized=False,
             risk_guarantee_claimed=False, original_results_changed=False,
             original_labels_changed=False, raw_or_derived_qa_exported=False,
             raw_or_rendered_images_exported=False)

def need(ok, message):
    if not ok:
        raise ValueError(message)

def enc(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def own():
    return sha(Path(__file__).read_bytes())

def pinned_g(root):
    p = root / GFILE
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes()) == G_SHA, "Pinned Step49G script mismatch")
    spec = importlib.util.spec_from_file_location("_bamo49h_g", p)
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    need(g.AP == AP, "Step49F source pin")
    f, m = g.module(root)
    return g, f, m

def source(root, g, f, m):
    s, paths, ledger = g.parents(root, f, m)
    original = m.scout.read_seal(root / g.OUT, GP, {"summary.json"})
    need(sha(original["summary.json"]) == GS, "Actual Step49G summary pin")
    computed = g.analysis(s, paths, ledger)
    need(enc(computed) == original["summary.json"], "Step49G exact replay mismatch")
    need(len(paths) == 20, "Exact 20 eligible episodes")
    return s, paths, ledger, computed

def pair(path, baseline, ledger):
    c, l, r = 0, 0, 0
    for x, y in zip(path, baseline):
        a, b = ledger[x]["interval"], ledger[y]["interval"]
        need(a in ([0, 0], [1, 1]) and b in ([0, 0], [1, 1]), "Unidentified endpoint score")
        c += a[0]
        l += int(b[0] == 1 and a[0] == 0)
        r += int(b[0] == 0 and a[0] == 1)
    need(len(path) == len(baseline), "Paired scope")
    return c, l, r

def total(groups, ledger, key):
    a = [ledger[g]["cost"][key] for g in groups]
    need(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in a),
         "Unidentified or invalid source cost: " + key)
    return math.fsum(a)

def route(answer, extra=()):
    return tuple(answer), tuple(extra)

def classify(m, l, ledger):
    a, b = ledger[m]["answer"], ledger[l]["answer"]
    if a not in LABELS or b not in LABELS:
        return "invalid_or_UNKNOWN"
    return "valid_agree" if a == b else "valid_disagree"

def choose_wall(candidates, baseline, ledger):
    # All action costs included. Direct baseline wins equal-cost ties when feasible.
    good = []
    for answers, extra in candidates:
        c, l, r = pair(answers, baseline, ledger)
        if l:
            continue
        cost = total(answers + extra, ledger, "wall_seconds")
        good.append((cost, sum(a != b for a, b in zip(answers, baseline)), -c, answers, extra))
    need(bool(good), "No feasible no-loss route")
    _, _, _, a, e = min(good)
    return route(a, e)

def options(z, h, ledger):
    m = tuple(z["direct_M"]["answers"][:h])
    l = tuple(z["direct_L"]["answers"][:h])
    need(len(m) == len(l) == h and all(a != b for a, b in zip(m, l)), "Expected exact distinct M/L receipts")
    for t, (a,b) in enumerate(zip(m,l),1):
        need(ledger[a]["episode_id"] == ledger[b]["episode_id"] and
             ledger[a]["turn"] == ledger[b]["turn"] == t, "Paired question identity")
    agreement = classify(m[0], l[0], ledger)
    probe = (l[0],)
    all_later_l = (m[0],) + l[1:]
    adaptive = all_later_l if agreement == "valid_agree" else m
    static = choose_wall((route(m), route(l)), m, ledger)
    any_q = choose_wall((route(a) for a in itertools.product(*zip(m,l))), m, ledger)
    probe_oracle = choose_wall((route((m[0],) + a, probe) for a in itertools.product(*zip(m[1:],l[1:]))), m, ledger)
    return dict(direct_M=route(m), direct_L=route(l), first_M_then_L=route(all_later_l),
                probe_all_M=route(m,probe), probe_all_L=route(all_later_l,probe),
                probe_agree=route(adaptive,probe),
                static_image_oracle_wall_no_new_loss=static,
                query_oracle_wall_no_new_loss=any_q,
                mandatory_probe_oracle_wall_no_new_loss=probe_oracle)

def summarize(chosen, baseline, ledger):
    cost = {k: total(tuple(g for a,e in chosen.values() for g in a+e),ledger,k) for k in METRICS}
    probe_cost = {k: total(tuple(g for a,e in chosen.values() for g in e),ledger,k) for k in METRICS}
    n = sum(len(a) for a,e in chosen.values())
    c = l = r = switches = 0
    loss_episodes = 0
    for ep, (a,e) in chosen.items():
        y = baseline[ep][0]
        x = pair(a,y,ledger)
        c += x[0]; l += x[1]; r += x[2]; loss_episodes += bool(x[1])
        switches += sum(g != k for g,k in zip(a,y))
    return dict(questions=n,correct=c,newly_wrong=l,repaired=r,episodes_with_new_loss=loss_episodes,
                L_answers=switches,probe_slots=sum(len(e) for a,e in chosen.values()),
                costs=cost,extra_probe_costs=probe_cost)

def random_reference(target, a, b):
    # Bernoulli mixture of the same two request paths, equal EXPECTED wall sum.
    # Fractional outcomes are expectations. Does not estimate a p-value.
    cost = target["costs"]["wall_seconds"]
    ca, cb = a["costs"]["wall_seconds"], b["costs"]["wall_seconds"]
    if math.isclose(ca, cb, abs_tol=1e-12):
        return dict(available=False,reason="no_cost_range")
    p = (cost-ca)/(cb-ca)
    if p < -1e-10 or p > 1+1e-10:
        return dict(available=False,reason="outside_random_mixture_cost_range")
    p = max(0.,min(1.,p))
    mix = lambda x,y: (1-p)*x+p*y
    out = {k:mix(a[k],b[k]) for k in ("correct","newly_wrong","repaired","L_answers")}
    costs = {k:mix(a["costs"][k],b["costs"][k]) for k in METRICS}
    need(math.isclose(costs["wall_seconds"],cost,rel_tol=1e-12,abs_tol=1e-9), "Matched expected cost")
    return dict(available=True, probability_L=p,expected=out,expected_costs=costs,
                candidate_minus_expected_correct=target["correct"]-out["correct"],
                candidate_minus_expected_newly_wrong=target["newly_wrong"]-out["newly_wrong"],
                scope="Equal expected receipt-wall sum, not exact cost of any sampled realization or significance test.")

def transfer(paths, ledger):
    # Does an actual first-query M/L answer agreement predict that L is
    # safe on different later questions? Answer keys are used only for scoring.
    out={}
    for ep,z in sorted(paths.items()):
        m = tuple(z["direct_M"]["answers"]); l = tuple(z["direct_L"]["answers"])
        typ=classify(m[0],l[0],ledger)
        a=out.setdefault(typ,dict(episodes=0,first_M_correct=0,first_L_correct=0,
              later_questions=0,later_M_correct=0,later_L_correct=0,later_newly_wrong=0,
              later_repaired=0,episodes_with_later_new_loss=0,episodes_all_later_no_new_loss=0))
        cf,lf,rf=pair(l[:1],m[:1],ledger)
        cl,ll,rl=pair(l[1:],m[1:],ledger)
        a["episodes"]+=1;a["first_L_correct"]+=cf;a["first_M_correct"]+=cf+lf-rf
        a["later_questions"]+=3;a["later_L_correct"]+=cl;a["later_M_correct"]+=cl+ll-rl
        a["later_newly_wrong"]+=ll;a["later_repaired"]+=rl
        a["episodes_with_later_new_loss"]+=bool(ll);a["episodes_all_later_no_new_loss"]+=not ll
    for a in out.values():
        a["later_harm_per_M_correct"]=a["later_newly_wrong"]/a["later_M_correct"] if a["later_M_correct"] else None
        a["episodes_with_later_loss_fraction"]=a["episodes_with_later_new_loss"]/a["episodes"]
    return out

def make_report(paths, ledger, source_summary=None, g_summary=None):
    table={}
    for h in (1,2,3,4):
        routes={ep:options(z,h,ledger) for ep,z in sorted(paths.items())}
        by={name:{ep:r[name] for ep,r in routes.items()} for name in POLICIES}
        base=by["direct_M"]
        pol={name:summarize(v,base,ledger) for name,v in by.items()}
        ref=pol["direct_M"]
        for name,v in pol.items():
            need(v["correct"] == ref["correct"]-v["newly_wrong"]+v["repaired"], "Accuracy accounting")
            v["saving_fraction"]={k:1-v["costs"][k]/ref["costs"][k] if ref["costs"][k] else None for k in METRICS}
            if "oracle" in name:need(v["newly_wrong"]==0,"Oracle loss")
        for a,b in (("query_oracle_wall_no_new_loss","static_image_oracle_wall_no_new_loss"),
                    ("static_image_oracle_wall_no_new_loss","direct_M"),
                    ("query_oracle_wall_no_new_loss","mandatory_probe_oracle_wall_no_new_loss")):
            need(pol[a]["costs"]["wall_seconds"] <= pol[b]["costs"]["wall_seconds"]+1e-8,"Oracle inclusion order")
        # Same probe overhead and same first answer; only randomize later route.
        matched_probe = random_reference(pol["probe_agree"],pol["probe_all_M"],pol["probe_all_L"])
        no_probe = random_reference(pol["probe_agree"],pol["direct_M"],pol["direct_L"])
        if source_summary is not None:
            for name in ("direct_M","direct_L"):
                a=source_summary["by_horizon"][str(h)][name]
                need(pol[name]["correct"] == a["answers"]["correct_bounds"][0], "Step49F matched outcome")
                for k in METRICS:
                    need(math.isclose(pol[name]["costs"][k],a["cost"][k]["complete_sum"],rel_tol=1e-12,abs_tol=1e-9),
                         "Step49F matched " + k)
            g=g_summary["oracle_by_horizon"][str(h)]["wall_seconds"]["no_write_free_ML"]["no_new_M_loss"]
            need(math.isclose(pol["query_oracle_wall_no_new_loss"]["costs"]["wall_seconds"],g["cost"],rel_tol=1e-12,abs_tol=1e-9),
                 "Step49G matched query-level optimum")
            # Independent analytic cross-check: the first query oracle can be
            # subtracted since unconstrained per-query M/L choices are separable.
            o1=g_summary["oracle_by_horizon"]["1"]["wall_seconds"]["no_write_free_ML"]["no_new_M_loss"]["cost"]
            m1=source_summary["by_horizon"]["1"]["direct_M"]["cost"]["wall_seconds"]["complete_sum"]
            l1=source_summary["by_horizon"]["1"]["direct_L"]["cost"]["wall_seconds"]["complete_sum"]
            need(math.isclose(pol["mandatory_probe_oracle_wall_no_new_loss"]["costs"]["wall_seconds"],
                              m1+l1+g["cost"]-o1,rel_tol=1e-12,abs_tol=1e-9),
                 "Mandatory-probe analytic floor")
        table[str(h)]=dict(policies=pol,probe_agree_equal_expected_wall_random_same_probe=matched_probe,
                           probe_agree_equal_expected_wall_random_no_probe=no_probe)
    return dict(by_horizon=table,first_agreement_to_later_transfer=transfer(paths,ledger))

def payload(s,paths,ledger,g_summary):
    t=make_report(paths,ledger,s,g_summary)
    return dict(status="step49h_resolution_reuse_signal_complete",script_sha256=own(),source_G_script_sha256=G_SHA,
                source_G_audit_manifest_sha256=GP,source_G_summary_sha256=GS,source_uploaded_G_zip_sha256=GZIP_SHA,
                source_F_analysis_manifest_sha256=AP,eligible_episodes=20,locked_episodes=36,excluded_episodes=16,
                source_existing_attempt_slots=320,source_receipts_replayed=True,
                scope="Fixed 20-image selected development panel. Observed costs and outcomes reused; no new requests. Probes are hypothetical accounting of two existing first-stage receipts, not measured execution of a sequential system. Probe is NOT independent gold or calibrated confidence.",
                method="Always answer first question with M; L1 is extra charge. If both M1/L1 return the same valid literal label, choose L on visits 2–4; else M. Later questions/outcomes not accessible to decision. No retry or cascading. Direct M and L and first-M-later-L controls included. Oracles assume known costs and outcomes, minimize receipt-wall only, other metrics all evaluated on that same chosen path. No storage/VRAM or latency guarantees.",
                random_comparator="Independent mixing with equal expected aggregate receipt-wall cost. Candidate is compared with same-probe and no-probe mixing separately. No inference test; no tuning.",
                interpretation="Diagnostic only. Check image-level vs query-level oracle gap, unavoidable mandatory-probe overhead, and whether first-visit answer agreement transfers to distinct later questions. Do not treat test-panel score as independent validation.",
                related_work=[dict(title="Do Vision-Language Models Already Know When They Need More Pixels?",
                                   id="arXiv:2612.25938",url="https://arxiv.org/abs/2612.25938",
                                   relevance="Compare against cost-matched random resolution mixing; distinguish accuracy and resolution-specific benefit. Preprint, not reproduced."),
                              dict(title="ResAdapt: Adaptive Resolution for Efficient Multimodal Reasoning",
                                   id="arXiv:2603.28610",url="https://arxiv.org/abs/2603.28610",
                                   relevance="Learned input-side adaptive visual budget allocation. Preprint, not reproduced.")],
                **SCOPE,**t)

def export(root, m, pin):
    d = m.scout.read_seal(root / OUT, pin, {"summary.json"})
    s = json.loads(d["summary.json"])
    need(s["status"]=="step49h_resolution_reuse_signal_complete" and s["script_sha256"]==own() and s["source_G_audit_manifest_sha256"]==GP,
         "Step49H identity")
    d["provenance.json"] = enc(dict(audit_manifest_sha256=pin,script_sha256=own(),source_G_audit_manifest_sha256=GP,
                                   source_F_analysis_manifest_sha256=AP))
    d["manifest.json"] = enc({k:sha(v) for k,v in d.items()})
    target=root/ZIP
    need(not target.exists() and not target.is_symlink(), "Refuse overwrite")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,b in sorted(d.items()):z.writestr(k,b)
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None and set(z.namelist())==set(d) and all(z.read(k)==v for k,v in d.items()),
             "Aggregate zip verification")
    return dict(status="step49h_aggregate_export_complete",path=str(ZIP),archive_sha256=sha(target.read_bytes()),
                aggregate_manifest_sha256=sha(d["manifest.json"]),audit_manifest_sha256=pin,model_calls=0)

def self_test():
    p={};l={}
    for ep in ("a","b"):
        ms=[];ls=[]
        for t in range(1,5):
            mm=ep+"M"+str(t);ll=ep+"L"+str(t)
            ms.append(mm);ls.append(ll)
            for g,correct,wall in ((mm,1,10),(ll,int((ep,t) not in (("a",3),("b",1))),4)):
                l[g]=dict(episode_id=ep,turn=t,answer="A" if correct else "B",
                          interval=[correct,correct],cost=dict(wall_seconds=wall,serialized_request_bytes=wall*100,
                          prompt_eval_count=wall*3,eval_count=2,attempt_slots=1))
        p[ep]=dict(direct_M=dict(answers=ms),direct_L=dict(answers=ls))
    x=make_report(p,l)
    h=x["by_horizon"]["4"];a=h["policies"]
    need(a["direct_M"]["costs"]["wall_seconds"]==80 and
         a["static_image_oracle_wall_no_new_loss"]["costs"]["wall_seconds"]==80 and
         a["query_oracle_wall_no_new_loss"]["costs"]["wall_seconds"]==44 and
         a["mandatory_probe_oracle_wall_no_new_loss"]["costs"]["wall_seconds"]==58 and
         a["probe_agree"]["costs"]["wall_seconds"]==70 and
         a["probe_agree"]["newly_wrong"]==1 and a["probe_agree"]["probe_slots"]==2,
         "Hand cost/route oracle")
    b=h["probe_agree_equal_expected_wall_random_same_probe"]
    need(b["available"] and b["probability_L"]==.5 and b["expected"]["newly_wrong"]==.5, "Equal expected cost control")
    need(x["first_agreement_to_later_transfer"]["valid_agree"]["later_newly_wrong"]==1 and
         x["first_agreement_to_later_transfer"]["valid_disagree"]["later_newly_wrong"]==0, "Cross-query transfer")
    # Verify current/future answers cannot affect probe selection.
    before=options(p["a"],4,l)["probe_agree"]
    l["aL3"]["answer"]="D"
    l["aL3"]["interval"]=[1,1]
    need(options(p["a"],4,l)["probe_agree"]==before,"Future outcomes must not alter probe route")
    l["aL1"]["answer"]="UNKNOWN"
    need(options(p["a"],4,l)["probe_agree"][0]==tuple(p["a"]["direct_M"]["answers"]),"UNKNOWN fallback")
    try:
        l["aL2"]["cost"]["wall_seconds"]=None
        make_report(p,l)
    except ValueError as e:
        need("cost" in str(e),"Missing cost guard")
    else:
        raise AssertionError("Missing cost accepted")
    return dict(status="step49h_resolution_reuse_self_test_passed",synthetic_episodes=2,
                exact_oracles=True,first_probe_charge=True,future_outcomes_isolated=True,
                invalid_agreement_fallback=True,random_expected_cost_matching=True,
                missing_cost_guard=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit","replay","export"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--headroom-manifest")
    p.add_argument("--audit-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(os.environ.get("HF_HUB_OFFLINE")=="1" and a.confirm_local_noncommercial_research,
         "Offline local noncommercial confirmation required")
    root=a.root.resolve();g,f,m=pinned_g(root)
    if a.action=="export":return export(root,m,a.audit_manifest)
    need(a.headroom_manifest==GP,"Exact Step49G headroom manifest required")
    if a.action=="audit":m.scout.empty_out(root/OUT)
    s,paths,ledger,gs=source(root,g,f,m)
    x=payload(s,paths,ledger,gs)
    d={"summary.json":enc(x)}
    pin=m.scout.seal(root/OUT,d) if a.action=="audit" else a.audit_manifest
    need(m.scout.read_seal(root/OUT,pin,set(d))==d,"Audit replay mismatch")
    h=x["by_horizon"]["4"]
    compact={k:dict(correct=v["correct"],newly_wrong=v["newly_wrong"],repaired=v["repaired"],L_answers=v["L_answers"],
                    probe_slots=v["probe_slots"],wall_seconds=v["costs"]["wall_seconds"],
                    wall_saving_fraction=v["saving_fraction"]["wall_seconds"]) for k,v in h["policies"].items()}
    return dict(status=x["status"],audit_manifest_sha256=pin,source_G_audit_manifest_sha256=GP,
                first_agreement_to_later_transfer=x["first_agreement_to_later_transfer"],
                H4_policies=compact,H4_same_probe_random=h["probe_agree_equal_expected_wall_random_same_probe"],
                H4_no_probe_random=h["probe_agree_equal_expected_wall_random_no_probe"],
                source_receipts_replayed=True,model_calls=0,judge_calls=0,prospective_evidence=False)

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
