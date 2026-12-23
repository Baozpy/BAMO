#!/usr/bin/env python3
"""Step51A: sealed, retrospective CaptionQA development-only diagnostic.

No new image/question selection, endpoint calls, OCR, annotation, external data,
calibration authorization, or certification. Fit small diagnostic models only on
previously exposed Step49D2 E/F endpoints. Outer fixed five-fold episode split, inner leave-one-episode-out.
Step50B remains FAILED; its public aggregates are provenance only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import io
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
from pathlib import Path
import re
import sys
import zipfile

BASE = Path("results/step33")
OUT = BASE / "captionqa_step51a_episode_risk_signal_v1"
ZIP = BASE / "captionqa_step51a_episode_risk_signal_v1_aggregate.zip"
HFILE = Path("experiments/step33/audit_step49h_resolution_reuse_signal.py")
H_SHA = "8a6f0a410cc2ac3160e35c4eff1a03f315f18b5be73c977c2580099206b54199"
HP = "de3d5580abd7d99653e93ca2797836b7e40b9cdb660bfbfd2b76a8ceb1fe2402"
HS = "054e07ef194158b57d6917c495ba4d2717e0f3b179cc28b1e218527a39d92547"
AZIP = BASE / "captionqa_step50a_visual_atlas_v1_aggregate.zip"
AZ = "aad29bc2f5fc7dcc08b89146fcd1c5702cb3af6c003fccda6794d3c7c9495447"
AD = "804aaae9756ea0dfdf580303c5a516138dfe91ca421cfa454e3683e99964e08e"
AS = "5e91fa4844b161d5b13e711e653788ce1a85985d1e656909ec60e973761fd359"
BZIP = BASE / "captionqa_step50b_atlas_query_routes_v1_aggregate.zip"
BZ = "dffa5d57a36939d169ef0487f3d2d7342a2e1d056b582c07b3a618a10c250bac"
BP = "e557f7d0bd8d58deb4791a8c9970854b98ff6f84481b9cb8114a90a1a42c0100"
BR = "2f0b139e7677dc3b53d22df45c3dde14c6de88f26ebc6afcf85c31f2f9836966"
BS = "85175b6e2e8bc9d3adc021e85482b10d4447bd253756348cef00b54c7e9d9aca"
B_BIND_SUM = "1c0ce4e9469ed9e2716ee3bac83b41d15201510087983ec83af3cf7de4ee3183"
BSTATUS = "step50b_atlas_query_coverage_gate_failed_stop"
DOMAINS = ("document", "ecommerce", "embodiedai", "natural")
BUDGETS = (0, 5, 10, 15, 20)
GATES = (None,) + tuple(i / 40 for i in range(41))
L2 = .2
VIEWS = ("intercept", "question", "question_media", "question_media_domain")
MAIN = "question_media"
TARGETS = ("harm", "oracle_L")
METRICS = ("wall_seconds", "serialized_request_bytes", "prompt_eval_count", "eval_count", "attempt_slots")
PATTERNS = {
    "text": r"\b(?:read|text|word|words|letter|letters|written|printed|label|title|name|brand|language|says|say|number|price|year|date)\b",
    "count_compare": r"\b(?:how many|how much|total|count|compare|both|between|difference|more|less|longer|larger)\b",
    "location": r"\b(?:where|left|right|top|bottom|upper|lower|above|below|next to|behind|front|corner|center|centre)\b",
    "color": r"\b(?:color|colour|red|blue|green|white|black|yellow|orange|purple|brown|pink|gray|grey)\b",
    "global": r"\b(?:overall|entire|whole|all|both|scene|background)\b",
    "digit": r"\d",
}
Q_NAMES = ("log1p_question_chars", *PATTERNS.keys())
MEDIA_NAMES = ("log_M_jpeg_bytes", "log_L_over_M_jpeg_bytes", "log_aspect_ratio")
STATUS = "step51a_episode_risk_signal_development_audit_complete"
SCOPE = dict(development_only=True, retrospective=True, post_development_pivot=True,
             new_sample_selection=False, new_dataset_read=False, model_calls=0, judge_calls=0,
             network_downloads=0, new_ocr_calls=0, new_sketch_writes=0,
             diagnostic_model_fits_authorized=True, deployment_training_authorized=False,
             old_step49_per_item_endpoint_values_replayed=True, old_step48_per_item_endpoint_values_read=False,
             calibration_authorized=False, endpoint_inference_authorized=False,
             primary_evaluated=False, prospective_evidence=False, independent_human_gold=False,
             independent_replication=False, risk_guarantee_claimed=False,
             complete_prior_exposure_certified=False, clean_split_certified=False,
             method_frozen_for_new_test=False, original_results_changed=False,
             original_labels_changed=False, source_dataset_modified=False,
             step50b_failed_gate_preserved=True, no_further_expansion_step50b=True,
             raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
             individual_features_or_predictions_exported=False)

def need(c, msg):
    if not c:
        raise ValueError(msg)

def enc(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def own():
    return sha(Path(__file__).read_bytes())

def read(p):
    need(p.is_file() and not p.is_symlink(), "Missing or unsafe file: " + str(p))
    return p.read_bytes()

def load_module(p, pin, name):
    need(sha(read(p)) == pin, "Pinned source script mismatch: " + str(p))
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def zipcheck(p, pin, files):
    need(sha(read(p)) == pin, "Uploaded aggregate ZIP mismatch: " + str(p))
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())) and
             set(z.namelist()) == set(files) | {"manifest.json"}, "Aggregate member or CRC mismatch")
        d = {n: z.read(n) for n in files}
        need(json.loads(z.read("manifest.json")) == {k: sha(v) for k, v in d.items()}, "Aggregate manifest mismatch")
    return d

def exposure(root):
    a = zipcheck(root / AZIP, AZ, ("design_summary.json", "media_summary.json", "protocol.json", "provenance.json"))
    b = zipcheck(root / BZIP, BZ, ("binding_summary.json", "route_summary.json", "route_protocol.json", "provenance.json"))
    need(sha(a["design_summary.json"]) == AS and sha(b["route_summary.json"]) == BS and
         sha(b["binding_summary.json"]) == B_BIND_SUM, "A/B actual summary mismatch")
    aa, bb = json.loads(a["design_summary.json"]), json.loads(b["route_summary.json"])
    pp = json.loads(b["provenance.json"])
    need(pp["route_manifest_sha256"] == BR and pp["binding_manifest_sha256"] == BP and
         pp["source_A_design_manifest_sha256"] == AD, "A/B provenance mismatch")
    # Check live local sealed root identities and summary bytes, not private Step50 QA/OCR.
    for d, pin, s in (
        ("captionqa_step50a_visual_atlas_design_v1", AD, a["design_summary.json"]),
        ("captionqa_step50b_atlas_native_binding_v1", BP, b["binding_summary.json"]),
        ("captionqa_step50b_atlas_query_routes_v1", BR, b["route_summary.json"])):
        p = root / BASE / d
        mp = read(p / "manifest.json")
        need(not p.is_symlink() and sha(mp) == pin and json.loads(mp)["summary.json"] == sha(s)
             and read(p / "summary.json") == s, "Step50 local summary seal mismatch")
    r = bb["complete_native_episode_routes"]
    need(bb["status"] == BSTATUS and bb["route_coverage_gate_met"] is False and
         bb["semantic_verification_completed"] is False and r["routed_P_questions"] == 17 and
         r["routed_P_episodes"] == 10 and bb["model_calls"] == 0, "Do not reopen failed Step50B")
    need(aa["prior_quarantine_breakdown"] == {"step48c": 100, "step49c_failed": 24, "step49d2": 36}
         and aa["locked_development_images"] == 36 and aa["remaining_unselected_H4_structural_components"] == 376
         and aa["remaining_unselected_images"] == 377, "Structural capacity mismatch")
    return dict(scope="Verified Step50A/B aggregate lineage and local summary seal; no private B data parsed. "
                      "Counts are structural, not proof of prior exposure completeness or IID sampling.",
                known_disjoint_quarantine={"step48c": 100, "step49c_failed": 24, "step49d2": 36, "step50ab_failed": 36},
                known_quarantined_captionqa_components=196, structural_universe=573,
                unselected_structural_components=377, unselected_H4_structural_components=376,
                clean_calibration_episodes_certified=0, clean_test_episodes_certified=0,
                new_split_created=False, no_new_data_or_selection=True,
                step50b_status=bb["status"], step50b_locked_episodes=bb["locked_images"],
                step50b_endpoint_labels_available=0, step50b_routed_questions=r["routed_P_questions"],
                step50b_route_domains=r["by_domain"], step50b_failed_checks=bb["coverage_gate_checks"])

def features(question, domain, m_bytes, l_bytes, w, h):
    # No answer options, labels, image/episode ID, other questions, model receipts,
    # runtime, judge, native key, or future information is an input.
    need(isinstance(question, str) and question.strip() and domain in DOMAINS and
         all(type(a) in (int, float) and math.isfinite(a) and a > 0 for a in (m_bytes,l_bytes,w,h)),
         "Invalid pre-inference feature")
    q = question.casefold()
    qv = [math.log1p(len(q))] + [float(bool(re.search(p, q))) for p in PATTERNS.values()]
    mv = [math.log(m_bytes), math.log(l_bytes/m_bytes), math.log(w/h)]
    return dict(intercept=[], question=qv, question_media=qv+mv,
                question_media_domain=qv+mv+[float(domain == d) for d in DOMAINS])

def source(root):
    h = load_module(root / HFILE, H_SHA, "_bamo51a_h")
    g,f,m = h.pinned_g(root)
    s, paths, ledger, gs = h.source(root,g,f,m)
    pred = m.scout.read_seal(root/h.OUT, HP, {"summary.json"})["summary.json"]
    need(sha(pred)==HS and enc(h.payload(s,paths,ledger,gs))==pred, "Exact Step49H replay mismatch")
    history = json.loads(pred)
    # Parse only previously sealed development displays and media metadata; no original corpus reads.
    d,_ = m.old.tree_reader(root/m.d2.DEC,m.e.CP)
    need(set(d) == m.e.DEC_FILES, "D2 decision member scope")
    semantic = json.loads(d["summary.json"])
    panel = json.loads(d["eligible_episodes_private.json"])
    sd = m.scout.read_seal(root/m.d2.DESIGN,m.e.DP,{"summary.json","selection_private.json","protocol.json"})
    sel = {r["episode_id"]:r for r in json.loads(sd["selection_private.json"])}
    el,_ = m.old.tree_reader(root/m.e.LOCK,f.EL)
    media = json.loads(el["arms_private.json"])
    need(len(sel)==36 and len(panel)==20 and set(paths)==set(panel)==set(media), "Exact paired episodes")
    rows=[]
    for ep,z in sorted(panel.items()):
        i=sel[ep]; b=media[ep]; domain=z["domain"]
        need(domain==i["domain"]==b["domain"] and b["L_alias_reason"] is None and len(z["questions"])==4,
             "Episode/media identity")
        for t,q in enumerate(z["questions"],1):
            need(q["turn"] == t and q["query_id"]==m.d2.qid(ep,t), "Question identity")
            mg=paths[ep]["direct_M"]["answers"][t-1]; lg=paths[ep]["direct_L"]["answers"][t-1]
            a=ledger[mg]; c=ledger[lg]
            need(mg!=lg and a["episode_id"]==c["episode_id"]==ep and a["turn"]==c["turn"]==t and
                 a["interval"] in ([0,0],[1,1]) and c["interval"] in ([0,0],[1,1]), "Exact identified pair required")
            need(a["arm"]==("M1" if t==1 else "M") and c["arm"]==("L1" if t==1 else "L"),"Arm mismatch")
            mc,lc=a["interval"][0],c["interval"][0]
            costs={k:[a["cost"][k],c["cost"][k]] for k in METRICS}
            need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for vv in costs.values() for v in vv),
                 "Missing cost: do not impute")
            loss=int(mc==1 and lc==0)
            rows.append(dict(ep=ep,domain=domain,turn=t,x=features(q["display"]["question"],domain,
                        b["M_bytes"],b["L_bytes"],i["width"],i["height"]),
                        M=mc,L=lc,harm=loss,oracle_L=int(not loss and costs["wall_seconds"][1]<costs["wall_seconds"][0]),
                        L_valid=c["answer"] in h.LABELS,cost=costs))
    need(len(rows)==80 and sum(r["M"] for r in rows)==75 and sum(r["L"] for r in rows)==56
         and sum(r["harm"] for r in rows)==20, "Observed paired source counts")
    quality=dict(locked_episodes=36,verified_complete_episodes=20,excluded_episodes=16,
                 locked_questions=144,individually_eligible_questions=125,used_questions=80,
                 eligible_questions_in_excluded_episodes=45,
                 native_verifier_dispositions=semantic["question_dispositions"],
                 verifier_identity=semantic["reviewer_identity"],verifier_provenance=semantic["reviewer_provenance"],
                 gold="Native four-choice keys filtered by ONE local model verifier; not independent human gold.",
                 selection="Complete-case inclusion only if all four verify; selection may favor visually clear items.",
                 endpoint_repeated_runs_per_arm_question=1,additional_repeated_runs=0,
                 run_to_run_variance_estimated=False,confidence_logprobs_available_for_analysis=False,
                 per_item_qa_key_replayed_for_existing_scores=True,
                 interpretation="Score and cost changes across repeated runs unknown. Single fixed receipt per M/L request; "
                                "do not infer stable oracle choices or causal population harm. No new judgment or repeat authorized.")
    return m,rows,history,quality,s["actual_batch_wall_seconds"]["rendering"]

def protocol():
    return dict(version="step51a_episode_signal_v1",target="Development falsification of low-cost signal, NOT standard CRC certification.",
                outcomes={"harm":"M correct AND L incorrect", "oracle_L":"L incurs no new M error and its observed wall receipt is strictly cheaper"},
                features={"intercept":[],"question":list(Q_NAMES),"question_media":list(Q_NAMES+MEDIA_NAMES),
                          "question_media_domain":list(Q_NAMES+MEDIA_NAMES)+list(DOMAINS)},
                feature_patterns=PATTERNS,primary_view=MAIN,domain_view_scope="Dataset domain label is diagnostic only, not assumed available in deployment.",
                feature_exclusions="No option text, raw OCR, answer identity, verifier, M/L outcome, latency/telemetry, "
                                  "confidence surrogate, past/future question, episode/component ID. Known JPEG bytes and geometry only.",
                low_model_confidence="No recorded confidence/log-prob feature used. Paid L invalid fallback reported separately.",
                estimator="Fixed L2 logistic regression, train-only unit variance scaling, smoothed constant if labels homogeneous; "
                          "same fixed estimator for harm and oracle-action targets. No hyperparameter search.",l2=L2,
                split="Fixed five-fold outer split: SHA256 order of episode IDs with fixed salt, round-robin assignment. No outcomes or costs. "
                      "Each fold holds four episodes (on the 20-episode panel). Outer held episodes contribute NO features to training scaling, "
                      "NO answers, NO costs or labels to training/threshold selection. Inner leave-one-episode-out on outer training episodes only.",
                threshold_grid=list(GATES),risk_budget_percent=list(BUDGETS),
                policy="For each outer fold and budget, use inner OOF training scores to minimize observed training receipt-wall "
                       "among thresholds with <= floor(epsilon * training episode count) newly harmed episodes. All-M available; "
                       "then refit training-only estimator, apply chosen threshold to held-episode current-query features.",
                caveat="Inner scores are from smaller fitted folds than refit scores; no exchangeability or calibrated probabilities asserted. "
                       "Pair-weighted within-outer-fold AUC compares scores fitted by the same estimator; pooled cross-fold AUC is supplementary "
                       "and may be distorted by prevalence differences. Cross-validated results are not independent validation. Multiple budgets/views reported, no winner selection.",
                oracle="Retrospective exact DP over H=1..4, binary episode harm budgets; free M/L actions or static image action. "
                       "Uses actual costs and labels, optimistic on this same panel, not population bound.",
                comparator="Expected-cost-matched independent random per-question and per-episode direct M/L routing. "
                           "Episode risk expectation computed exactly, no sampled-result or significance claim.",
                triage={"budget_percent":10,"min_observed_receipt_wall_saving":.10,
                        "max_observed_episode_harm":.10,"min_harm_auc_exclusive":.5,
                        "strictly_lower_harm_than_both_equal_expected_cost_random_controls":True,
                        "interpretation":"New prespecified development-only screening threshold; not an ICML threshold. "
                                         "Pass is only headroom/signal for further consideration, never authorization or certification.",
                        "if_failed":"Stop this fixed cheap-feature signal family; no retuning on held folds or substitution of another view."},
                cost="Observed receipt-wall sums, not actual deployment latency. Additionally charge entire historical shared M+L render sum as "
                     "conservative sensitivity if any L used; preprocessing and model evaluation overhead not measured in real deployment.",
                confidence="Exact zero-event upper bound illustrations assume fixed policy, independent same-distribution episodes, no multiplicity. "
                           "Not applied as a certificate to cross-validated results.",
                **SCOPE)

def group(rows):
    out={}
    for i,r in enumerate(rows):out.setdefault(r["ep"],[]).append(i)
    need(all([rows[i]["turn"] for i in z]==list(range(1,len(z)+1)) for z in out.values()),"Turn alignment")
    return out

def sigmoid(x):
    import numpy as np
    return 1/(1+np.exp(-np.clip(x,-35,35)))

def predict(train, test, view, target):
    import numpy as np
    # test consists exclusively of feature vectors, no labels, costs, metadata or IDs.
    X=np.array([r["x"][view] for r in train],dtype=float)
    Xt=np.array(test,dtype=float)
    y=np.array([r[target] for r in train],dtype=float)
    need(len(train)>0 and len(test)>0 and np.all(np.isfinite(X)) and np.all(np.isfinite(Xt)),"Train features")
    if X.shape[1]==0 or np.min(y)==np.max(y):
        return [float((y.sum()+1)/(len(y)+2))]*len(test)
    mu=X.mean(0); sd=X.std(0); sd=np.where(sd<1e-12,1.,sd)
    X=np.column_stack((np.ones(len(X)),(X-mu)/sd)); Xt=np.column_stack((np.ones(len(Xt)),(Xt-mu)/sd))
    w=np.zeros(X.shape[1]); w[0]=math.log((float(y.sum())+1)/(len(y)-float(y.sum())+1))
    reg=np.eye(X.shape[1])*L2; reg[0,0]=0
    def objective(v):
        z=X@v
        return float(np.mean(np.logaddexp(0,z)-y*z)+.5*v@reg@v)
    for _ in range(40):
        p=sigmoid(X@w)
        grad=X.T@(p-y)/len(y)+reg@w
        if np.max(np.abs(grad))<1e-9:break
        hess=(X.T*(p*(1-p)))@X/len(y)+reg
        step=np.linalg.solve(hess,grad)
        v0=objective(w)
        for j in range(21):
            v=w-step*(.5**j)
            if objective(v)<=v0+1e-14:break
        else:raise ValueError("Logistic solver descent failure")
        w=v
    res=sigmoid(Xt@w)
    need(np.all(np.isfinite(res)),"Invalid model score")
    return [float(x) for x in res]

def stats(rows, choose, *, fallback=None, render=0.):
    need(len(rows)==len(choose) and (fallback is None or len(fallback)==len(rows)), "Route scope")
    if fallback is None:fallback=[False]*len(rows)
    eps=group(rows); harms={e:0 for e in eps}; domains={}
    correct=loss=repair=0
    costs={k:[] for k in METRICS}; base={k:[] for k in METRICS}
    for r,use,extra in zip(rows,choose,fallback):
        need(not (use and extra), "Fallback charged only if final answer M")
        v=r["L"] if use else r["M"]; b=r["M"]
        h=int(b==1 and v==0); p=int(b==0 and v==1)
        correct+=v;loss+=h;repair+=p;harms[r["ep"]]+=h
        for k in METRICS:
            base[k].append(r["cost"][k][0]);costs[k].append(r["cost"][k][int(use)]+(r["cost"][k][1] if extra else 0))
        a=domains.setdefault(r["domain"],dict(questions=0,L_answers=0,newly_wrong=0,correct=0,episodes=set(),harmed=set()))
        a["questions"]+=1;a["L_answers"]+=int(use);a["newly_wrong"]+=h;a["correct"]+=v;a["episodes"].add(r["ep"])
        if h:a["harmed"].add(r["ep"])
    for a in domains.values():
        a["episodes"]=len(a["episodes"]);a["harmed_episodes"]=len(a.pop("harmed"))
    costs={k:math.fsum(v) for k,v in costs.items()};base={k:math.fsum(v) for k,v in base.items()}
    n=len(eps); hit=sum(v>0 for v in harms.values())
    need(correct==sum(r["M"] for r in rows)-loss+repair and base["wall_seconds"]>0, "Outcome/cost accounting")
    charge=render if any(choose) or any(fallback) else 0.
    return dict(episodes=n,questions=len(rows),correct=correct,newly_wrong=loss,repaired=repair,
                harmed_episodes=hit,episode_harm_fraction=hit/n,question_harm_fraction=loss/len(rows),
                L_answers=sum(choose),extra_L_attempts=sum(fallback),costs=costs,baseline_costs=base,
                saving_fraction={k:1-costs[k]/base[k] if base[k] else None for k in METRICS},
                entire_panel_shared_render_charge_seconds=charge,
                wall_saving_after_full_shared_render_charge=1-(costs["wall_seconds"]+charge)/base["wall_seconds"],
                by_domain=domains)

def auc(y,p):
    pos=[a for a,b in zip(p,y) if b];neg=[a for a,b in zip(p,y) if not b]
    if not pos or not neg:return None
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))

def score_metrics(rows,p,target,folds):
    y=[r[target] for r in rows]
    w=0; total_pairs=0; used=0
    for ix in folds:
        fy=[y[i] for i in ix];fp=[p[i] for i in ix];n=sum(fy);pairs=n*(len(fy)-n)
        if pairs:
            w+=auc(fy,fp)*pairs;total_pairs+=pairs;used+=1
    return dict(positive=sum(y),total=len(y),roc_auc_within_fold_pair_weighted=w/total_pairs if total_pairs else None,
                within_fold_pairs=total_pairs,within_fold_evaluable_folds=used,pooled_oof_roc_auc=auc(y,p),
                brier=math.fsum((a-b)**2 for a,b in zip(y,p))/len(y))

def outer_splits(rows):
    g=group(rows)
    need(len(g)>=5,"Need at least five whole episodes")
    eps=sorted(g,key=lambda e:(sha(enc(["bamo51a-outer-fivefold-v1",e])),e))
    folds=[[] for _ in range(5)]
    for j,e in enumerate(eps):folds[j%5]+=g[e]
    need(sorted(i for f in folds for i in f)==list(range(len(rows))) and all(folds),"Outer fold coverage")
    return folds

def route_scores(p,t):
    return [False]*len(p) if t is None else [a<=t for a in p]

def choose_threshold(rows,p,budget):
    # No held-out row can be passed here. Integer budget avoids floating floor errors.
    n=len(group(rows));limit=budget*n//100; best=None
    for idx,t in enumerate(GATES):
        z=stats(rows,route_scores(p,t))
        if z["harmed_episodes"]>limit:continue
        key=(z["costs"]["wall_seconds"],z["harmed_episodes"],z["L_answers"],idx)
        if best is None or key<best[0]:best=(key,t)
    need(best is not None,"All-M baseline feasible")
    return best[1]

def inner_scores(train, view):
    p=[None]*len(train);groups=group(train)
    for ix in groups.values():
        skip=set(ix);tr=[r for i,r in enumerate(train) if i not in skip]
        z=predict(tr,[train[i]["x"][view] for i in ix],view,"harm")
        for i,v in zip(ix,z):p[i]=v
    need(all(v is not None for v in p),"Inner coverage")
    return p

def outer_fold(rows, ix, view):
    skip=set(ix);train=[r for i,r in enumerate(rows) if i not in skip]
    need(not ({r["ep"] for r in train}&{rows[i]["ep"] for i in ix}),"Episode leakage")
    test=[rows[i]["x"][view] for i in ix]
    ip=inner_scores(train,view)
    thresholds={str(b):choose_threshold(train,ip,b) for b in BUDGETS}
    return {target:predict(train,test,view,target) for target in TARGETS},thresholds

def random_refs(rows,z):
    m=sum(r["cost"]["wall_seconds"][0] for r in rows);l=sum(r["cost"]["wall_seconds"][1] for r in rows)
    need(m>0,"Baseline")
    if math.isclose(m,l,abs_tol=1e-10):return dict(available=False,reason="no_random_cost_range")
    p=(z["costs"]["wall_seconds"]-m)/(l-m)
    if not -1e-10<=p<=1+1e-10:return dict(available=False,reason="outside_random_cost_range")
    p=max(0.,min(1.,p));g=group(rows)
    k=[sum(rows[i]["harm"] for i in ix) for ix in g.values()]
    hit=math.fsum(1-(1-p)**v for v in k)
    static=p*sum(v>0 for v in k)
    loss=p*sum(k);correct=sum(r["M"] for r in rows)+p*sum(r["L"]-r["M"] for r in rows)
    return dict(available=True,L_probability=p,expected_correct=correct,expected_newly_wrong=loss,
                query_random_expected_harmed_episodes=hit,query_random_expected_episode_risk=hit/len(g),
                image_random_expected_harmed_episodes=static,image_random_expected_episode_risk=static/len(g),
                expected_costs={k:math.fsum((1-p)*r["cost"][k][0]+p*r["cost"][k][1] for r in rows) for k in METRICS},
                candidate_minus_expected_query_random_harmed_episodes=z["harmed_episodes"]-hit,
                candidate_minus_expected_image_random_harmed_episodes=z["harmed_episodes"]-static,
                scope="Equal EXPECTED receipt-wall sum; not exact sampled cost, not statistical test.")

def crossfit(rows, view, render):
    n=len(rows);g=group(rows);folds=outer_splits(rows)
    pp={t:[None]*n for t in TARGETS}
    routes={str(b):[None]*n for b in BUDGETS}
    th={str(b):[] for b in BUDGETS}
    for ix in folds:
        predictions,thresholds=outer_fold(rows,ix,view)
        for t in TARGETS:
            for i,p in zip(ix,predictions[t]):pp[t][i]=p
        for b,t in thresholds.items():
            th[b].append(t)
            for i,v in zip(ix,route_scores(predictions["harm"],t)):routes[b][i]=v
    need(all(v is not None for p in pp.values() for v in p) and all(v is not None for p in routes.values() for v in p),"Outer coverage")
    curve={}
    for b,p in routes.items():
        z=stats(rows,p,render=render)
        curve[b]=dict(**z,matched_random=random_refs(rows,z),
                      threshold_histogram=dict(Counter("all_M" if a is None else str(a) for a in th[b])))
    return dict(outer_episodes=len(g),outer_folds=len(folds),outer_fold_episode_counts=[len({rows[i]["ep"] for i in ix}) for ix in folds],
                signal_metrics={t:score_metrics(rows,pp[t],t,folds) for t in TARGETS},risk_cost_curve=curve)

def oracle(rows,budget,static=False):
    # Exact additive DP with an episode loss indicator, no dependence assumptions.
    g=group(rows);cap=budget*len(g)//100
    states={0:(0.,())}
    for ix in g.values():
        n=len(ix)
        choices=[(False,)*n,(True,)*n] if static else itertools.product((False,True),repeat=n)
        nd={}
        for bits in choices:
            harm=int(any(rows[i]["harm"] and b for i,b in zip(ix,bits)))
            cost=math.fsum(rows[i]["cost"]["wall_seconds"][int(b)] for i,b in zip(ix,bits))
            for old,(v,prev) in states.items():
                k=old+harm
                if k>cap:continue
                cand=(v+cost,prev+tuple(bits))
                if k not in nd or cand<nd[k]:nd[k]=cand
        states=nd
    need(bool(states),"Oracle M feasibility")
    _,(_,bits)=min(states.items(),key=lambda x:(x[1][0],x[0],x[1][1]))
    result=stats(rows,list(bits))
    need(result["harmed_episodes"]<=cap,"Oracle budget")
    return result

def capacity():
    return dict(scope="Illustration only: fixed policy, IID episode sample, zero failures, one-sided exact binomial 95% limit; "
                      "not a guarantee for cross validation, fixed quota domains, selected historical examples or distribution shift.",
                zero_failure_upper_95={str(n):-math.expm1(math.log(.05)/n) for n in (4,6,9,20,36,59,100,149,299)},
                zero_failure_minimum_n={str(p):math.ceil(math.log(.05)/math.log1p(-p/100)) for p in (1,2,5,10)},
                per_domain_sample_warning="Only 4–6 scored Step49 episodes/domain; no valid independent domain certificate.",
                certified_calibration_episodes=0,certified_test_episodes=0)

def report(rows,history,quality,exposure_info,render):
    need(len(rows)==80 and len(group(rows))==20 and all(len(x)==4 for x in group(rows).values()),"Only fixed H4 source")
    views={}
    for view in VIEWS:views[view]=crossfit(rows,view,render)
    front={}
    for H in range(1,5):
        z=[r for r in rows if r["turn"]<=H]
        front[str(H)]={str(b):dict(query_oracle=oracle(z,b),static_image_oracle=oracle(z,b,True)) for b in BUDGETS}
    old=history["by_horizon"]["4"]["policies"]
    for a,b in (("query_oracle","query_oracle_wall_no_new_loss"),("static_image_oracle","static_image_oracle_wall_no_new_loss")):
        need(math.isclose(front["4"]["0"][a]["costs"]["wall_seconds"],old[b]["costs"]["wall_seconds"],rel_tol=1e-12,abs_tol=1e-9),"H zero-harm oracle cross-check")
    baselines=dict(direct_M=stats(rows,[False]*len(rows)),direct_L=stats(rows,[True]*len(rows),render=render),
                   paid_L_first_invalid_fallback=stats(rows,[r["L_valid"] for r in rows],fallback=[not r["L_valid"] for r in rows],render=render),
                   prior_first_agreement_paid_probe=old["probe_agree"])
    point=views[MAIN]["risk_cost_curve"]["10"];a=views[MAIN]["signal_metrics"]["harm"]["roc_auc_within_fold_pair_weighted"];r=point["matched_random"]
    checks=dict(observed_episode_risk_le_10pct=point["episode_harm_fraction"]<=.10,
                observed_receipt_wall_saving_ge_10pct=point["saving_fraction"]["wall_seconds"]>=.10,
                harm_discrimination_auc_gt_half=a is not None and a>.5,
                lower_harm_than_both_equal_expected_wall_random=r["available"] and r["candidate_minus_expected_query_random_harmed_episodes"]<0 and r["candidate_minus_expected_image_random_harmed_episodes"]<0)
    import numpy as np
    return dict(status=STATUS,script_sha256=own(),diagnostic_runtime=dict(python=platform.python_version(),numpy=np.__version__),source_H_manifest_sha256=HP,source_H_summary_sha256=HS,
                source_B_route_manifest_sha256=BR,source_B_archive_sha256=BZ,protocol_sha256=sha(enc(protocol())),
                source_receipts_replayed=True,paired_episodes=20,paired_questions=80,source_existing_attempt_slots=320,
                confidence_available=False,source_quality=quality,exposure_audit=exposure_info,
                statistical_feasibility=capacity(),fixed_controls=baselines,oracle_risk_cost_frontiers=front,
                diagnostic_views=views,signal_triage_checks=checks,signal_triage_met=all(checks.values()),
                next_decision="consider additional distinct development proposal; no authorization" if all(checks.values())
                else "stop this prespecified feature family; no tuning, no new endpoint calls or sample substitution",
                **SCOPE)

def curve_artifacts(s):
    """Aggregate-only CSV plus SVG, no third party plotting dependencies."""
    source=s["diagnostic_views"][MAIN]["risk_cost_curve"]
    oracle4=s["oracle_risk_cost_frontiers"]["4"]
    names=("primary_crossfit","query_oracle","static_oracle")
    vals={name:[] for name in names}
    buf=io.StringIO(newline="")
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(("policy","target_episode_risk_pct","observed_episode_risk_pct","receipt_wall_saving_pct","correct","newly_wrong","harmed_episodes"))
    for budget in BUDGETS:
        k=str(budget)
        for name,z in zip(names,(source[k],oracle4[k]["query_oracle"],oracle4[k]["static_image_oracle"])):
            risk=100*z["episode_harm_fraction"];saving=100*z["saving_fraction"]["wall_seconds"]
            vals[name].append((budget,saving,risk))
            writer.writerow((name,budget,format(risk,".8f"),format(saving,".8f"),z["correct"],z["newly_wrong"],z["harmed_episodes"]))
    colors={"primary_crossfit":"#21618C","query_oracle":"#A04000","static_oracle":"#6C3483"}
    lo=min(0,10*math.floor(min(z[1] for vv in vals.values() for z in vv)/10))
    hi=max(10,10*math.ceil(max(z[1] for vv in vals.values() for z in vv)/10))
    rhi=max(20,10*math.ceil(max(z[2] for vv in vals.values() for z in vv)/10))
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="650" viewBox="0 0 900 650">',
         '<rect width="900" height="650" fill="white"/>',
         '<g font-family="Arial,sans-serif" fill="#17202A" font-size="13">',
         '<text x="25" y="30" font-size="21" font-weight="bold">Step51A — H4 episode risk and observed receipt cost</text>',
         '<text x="25" y="52">Retrospective development only | 20 episodes / 80 queries | no certified risk or deployment latency</text>']
    def x(a):return 90+760*a/20
    def y0(a):return 310-200*(a-lo)/(hi-lo)
    def y1(a):return 590-180*a/rhi
    def tx(px,py,t,extra=""):out.append(f'<text x="{px:.3f}" y="{py:.3f}" {extra}>{t}</text>')
    def line(x1,y1,x2,y2,color="#D5D8DC",dash=""):
        out.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" {dash}/>')
    tx(25,95,"Receipt-wall saving (%)")
    tx(25,395,"Observed harmed episodes (%)")
    for yy in range(lo,hi+1,10):
        line(90,y0(yy),850,y0(yy));tx(80,y0(yy)+4,yy,'text-anchor="end"')
    for yy in range(0,rhi+1,10):
        line(90,y1(yy),850,y1(yy));tx(80,y1(yy)+4,yy,'text-anchor="end"')
    for b in BUDGETS:
        line(x(b),110,x(b),310)
        line(x(b),410,x(b),590)
        tx(x(b),608,b,'text-anchor="middle"')
    tx(470,636,"Target episode harm budget (%)",'text-anchor="middle"')
    line(x(0),y1(0),x(20),y1(20),"#7B7D7D",'stroke-dasharray="4 4"')
    tx(730,y1(20)-8,"Budget line")
    for j,name in enumerate(names):
        vv=vals[name];color=colors[name]
        lx=100+j*250
        line(lx,74,lx+22,74,color,'stroke-width="3"')
        tx(lx+28,78,{"primary_crossfit":"Held-fold policy","query_oracle":"Query oracle (hindsight)","static_oracle":"Image oracle (hindsight)"}[name])
        for axis,idx in ((y0,1),(y1,2)):
            pts=" ".join(f"{x(z[0]):.3f},{axis(z[idx]):.3f}" for z in vv)
            out.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.6" fill="none"/>')
            for z in vv:
                out.append(f'<circle cx="{x(z[0]):.3f}" cy="{axis(z[idx]):.3f}" r="4" fill="{color}"/>')
    out.append('</g></svg>')
    return {"risk_cost_curve.csv":buf.getvalue().encode(),"risk_cost_curve.svg":"\n".join(out).encode()}


def self_test():
    rows=[]
    for j in range(5):
        for t in range(1,5):
            m=1;l=int((j,t) not in ((0,1),(0,2),(1,3)))
            r=dict(ep=str(j),domain="document",turn=t,M=m,L=l,harm=1-l,oracle_L=l,L_valid=True,
                   x=features("What color?" if j%2 else "How many?", "document",1000+j,200,512,300),
                   cost={k:[10,4] for k in METRICS})
            rows.append(r)
    g=group(rows)
    z=oracle(rows,0);need(z["correct"]==20 and z["L_answers"]==17 and z["costs"]["wall_seconds"]==98,"Exact oracle")
    # Verify exact constrained DP against full enumeration on two small episodes.
    small=[r for r in rows if r["ep"] in ("0","1")]
    for pct in (0,50,100):
        for static in (False,True):
            got=oracle(small,pct,static)
            cand=[]
            for a in itertools.product((False,True),repeat=8):
                if static and (len(set(a[:4]))!=1 or len(set(a[4:]))!=1):continue
                q=stats(small,a)
                if q["harmed_episodes"]<=pct*2//100:cand.append(q["costs"]["wall_seconds"])
            need(got["costs"]["wall_seconds"]==min(cand),"Brute force DP")
    ix=g["0"]
    before=outer_fold(rows,ix,MAIN)
    altered=json.loads(enc(rows))
    for i in ix:
        r=altered[i]; r["harm"]=1-r["harm"]; r["oracle_L"]=1-r["oracle_L"]
        r["cost"]["wall_seconds"]=[800,900]
        r["M"]=0;r["L"]=1
    need(outer_fold(altered,ix,MAIN)==before,"Held-out outcomes/cost leakage")
    cf=crossfit(rows,MAIN,0.)
    need(cf["outer_episodes"]==5 and cf["outer_folds"]==5 and all(c["questions"]==20 for c in cf["risk_cost_curve"].values()),"Crossfit coverage")
    cp=crossfit(rows,"intercept",0.)
    need(cp["signal_metrics"]["harm"]["roc_auc_within_fold_pair_weighted"]==.5,"Within-fold intercept AUC must tie")
    random=random_refs(rows,stats(rows,[i%2==0 for i in range(20)]))
    need(random["available"] and random["L_probability"]==.5 and math.isclose(random["query_random_expected_harmed_episodes"],1.25),"Random episode risk")
    need(capacity()["zero_failure_minimum_n"]["5"]==59,"Sample size")
    return dict(status="step51a_episode_risk_signal_self_test_passed",synthetic_episodes=5,
                exact_DP_brute_force=True,nested_episode_isolation=True,held_episode_outcome_and_cost_tamper_no_effect=True,
                random_episode_risk_exact=True,zero_event_size_check=True,model_calls=0)

def compact(s,pin):
    def v(z):
        return dict(episode_risk=z["episode_harm_fraction"],wall_saving=z["saving_fraction"]["wall_seconds"],
                    correct=z["correct"],newly_wrong=z["newly_wrong"],harmed_episodes=z["harmed_episodes"],L_answers=z["L_answers"],
                    wall_saving_after_shared_render_charge=z["wall_saving_after_full_shared_render_charge"],
                    matched_random=z.get("matched_random"))
    return dict(status=s["status"],audit_manifest_sha256=pin,paired_episodes=s["paired_episodes"],paired_questions=s["paired_questions"],
                signals={k:r["signal_metrics"] for k,r in s["diagnostic_views"].items()},
                primary_H4_curve={b:v(z) for b,z in s["diagnostic_views"][MAIN]["risk_cost_curve"].items()},
                H4_query_oracle={b:v(z["query_oracle"]) for b,z in s["oracle_risk_cost_frontiers"]["4"].items()},
                H4_static_oracle={b:v(z["static_image_oracle"]) for b,z in s["oracle_risk_cost_frontiers"]["4"].items()},
                signal_triage_checks=s["signal_triage_checks"],signal_triage_met=s["signal_triage_met"],next_decision=s["next_decision"],
                model_calls=0,judge_calls=0,risk_guarantee_claimed=False,step50b_failed_gate_preserved=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit","replay","export"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--resolution-audit-manifest")
    p.add_argument("--failed-route-manifest")
    p.add_argument("--audit-manifest")
    p.add_argument("--confirm-development-only-diagnostic-fitting",action="store_true")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(os.environ.get("HF_HUB_OFFLINE")=="1" and a.confirm_local_noncommercial_research,"Confirm offline local noncommercial research")
    need(a.resolution_audit_manifest==HP and a.failed_route_manifest==BR,"Exact H/B pins required")
    root=a.root.resolve()
    if a.action=="export":
        h=load_module(root/HFILE,H_SHA,"_bamo51a_export_h");g,f,m=h.pinned_g(root)
        d=m.scout.read_seal(root/OUT,a.audit_manifest,{"summary.json","protocol.json","risk_cost_curve.csv","risk_cost_curve.svg"})
        s=json.loads(d["summary.json"])
        need(s["script_sha256"]==own() and s["source_H_manifest_sha256"]==HP and s["source_B_route_manifest_sha256"]==BR
             and s["protocol_sha256"]==sha(d["protocol.json"]) and d["protocol.json"]==enc(protocol())
             and all(d[k]==v for k,v in curve_artifacts(s).items()),"Audit identity")
        d["provenance.json"]=enc(dict(audit_manifest_sha256=a.audit_manifest,script_sha256=own(),source_H_manifest_sha256=HP,source_B_route_manifest_sha256=BR))
        d["manifest.json"]=enc({k:sha(v) for k,v in d.items()})
        target=root/ZIP;need(not target.exists() and not target.is_symlink(),"Refuse export overwrite")
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for k,b in sorted(d.items()):z.writestr(k,b)
        with zipfile.ZipFile(target) as z:
            need(z.testzip() is None and set(z.namelist())==set(d) and all(z.read(k)==v for k,v in d.items()),"Export verification")
        return dict(status="step51a_episode_risk_signal_aggregate_export_complete",path=str(ZIP),archive_sha256=sha(read(target)),
                    aggregate_manifest_sha256=sha(d["manifest.json"]),audit_manifest_sha256=a.audit_manifest,model_calls=0)
    need(a.confirm_development_only_diagnostic_fitting,"Explicit retrospective diagnostic fitting authorization")
    if a.action=="audit":need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Refuse overwrite prior audit")
    e=exposure(root)
    m,rows,h,q,render=source(root)
    s=report(rows,h,q,e,render);d={"summary.json":enc(s),"protocol.json":enc(protocol()),**curve_artifacts(s)}
    pin=m.scout.seal(root/OUT,d) if a.action=="audit" else a.audit_manifest
    need(m.scout.read_seal(root/OUT,pin,set(d))==d,"Audit exact replay mismatch")
    return compact(s,pin)

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
