#!/usr/bin/env python3
"""Step49A: metadata-only residual multi-query workload capacity audit.

A new workload question, not a replacement Step48C primary. Verify exact
sealed structural metadata and exclude ALL 100 previously selected images.
No Parquet read, question/option/key/response/note or image decode, no image
or question selection, no model calls, no method or split lock.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
AUDIT=BASE/"captionqa_step48c2_structure_media_audit_v1"
DESIGN=BASE/"captionqa_step48c3_panel_lock_v1"
EVIDENCE=BASE/"captionqa_step48c9_evidence_v1"
OUT=BASE/"captionqa_step49a_multireuse_capacity_v1"
AP="5a23673a25eaaafb749f857089f19d90bd5ec6b432bbeba72e300c3262e44316"
DP="78255794e29e90dee482692c54687b4b56369dfac8f1f7e2ee6df30b719da69d"
EP="a1a09fca12f85e85ac63057d7cfe4efb472848178bbfaf90bd736d9b102d787e"
C3=Path("experiments/step33/prepare_step48c3_captionqa_panel_lock.py")
C3_SHA="7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4"
HORIZONS=(1,2,4,8,16,32)
CAP=262144
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    parquet_data_pages_decoded=False,question_text_values_decoded=0,option_text_values_decoded=0,
    answer_key_values_decoded=0,sketch_values_decoded=0,image_pixels_decoded=0,
    prior_endpoint_values_decoded=0,old_aggregate_evidence_members_hash_verified=True,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,per_item_rows_exported=False,
    original_results_changed=False,original_labels_changed=False,source_dataset_modified=False,
    new_split_locked=False,method_frozen_for_new_test=False,selection_authorized=False,
    inference_authorized=False,write_authorized=False,evaluation_authorized=False,
    calibration_authorized=False,semantic_capacity_verified=False,native_keys_verified=False,
    primary_evaluated=False,primary_positive_evidence=False,prospective_evidence=False,
    independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,risk_guarantee_claimed=False,runtime_fit_verified=False)


def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):
    need(p.is_file() and not p.is_symlink(),"Unsafe/missing file "+str(p))
    return p.read_bytes()
def seal_read(d,pin,names):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed directory")
    raw=read(d/"manifest.json");need(sha(raw)==pin,"Manifest pin mismatch "+str(d))
    m=json.loads(raw)
    need(set(m)==set(names) and {p.name for p in d.iterdir()}==set(names)|{"manifest.json"},"Manifest member mismatch "+str(d))
    out={}
    for k in names:
        need(Path(k).name==k,"Unsafe manifest path")
        out[k]=read(d/k);need(sha(out[k])==m[k],"Tampered member "+k)
    return out
def load_c3(root):
    p=root/C3;need(sha(read(p))==C3_SHA,"Pinned Step48C3 source mismatch")
    sp=importlib.util.spec_from_file_location("_step49a_c3",p)
    c=importlib.util.module_from_spec(sp);sys.modules[sp.name]=c;sp.loader.exec_module(c);return c


def inventory(rows,selected):
    # Identity-bound whole-panel exclusion, not just previously verified 89.
    ids=set(selected);need(len(ids)==len(selected) and ids<=set(rows),"Prior selected ID coverage")
    remaining=[v for k,v in rows.items() if k not in ids]
    need(len(remaining)==len(rows)-len(ids),"Disjoint residual pool")
    for k in ("raw_sha256","rgb_sha256","M_sha256"):
        prior={rows[p][k] for p in ids};res=[r[k] for r in remaining]
        need(len(res)==len(set(res)) and not prior.intersection(res),"Exact prior "+k+" collision")
    def stats(rr):
        hist=Counter(len(r["structurally_four_choice_indices"]) for r in rr)
        return dict(images=len(rr),four_choice_question_slots=sum(k*v for k,v in hist.items()),
            M_payload_bytes=sum(r["M_bytes"] for r in rr),
            M_payload_at_most_cap_images=sum(r["M_bytes"]<=CAP for r in rr),
            question_count_histogram={str(k):v for k,v in sorted(hist.items())},
            by_distinct_question_slot_horizon={str(h):dict(
                structural_images_with_at_least_h=sum(v for k,v in hist.items() if k>=h),
                structural_images_with_at_least_h_and_M_payload_at_most_cap=sum(len(r["structurally_four_choice_indices"])>=h and r["M_bytes"]<=CAP for r in rr),
                residual_question_slots_on_images_with_at_least_h=sum(k*v for k,v in hist.items() if k>=h))
                for h in HORIZONS})
    domains=sorted({v["domain"] for v in rows.values()})
    return dict(total_structural_images=len(rows),excluded_prior_locked_images=len(ids),
        residual=stats(remaining),by_domain={d:stats([r for r in remaining if r["domain"]==d]) for d in domains})


def plans(result):
    # Illustrative planning arithmetic only. No choices, assignment or authorization.
    out=[]
    for h in (4,8,16):
        cap=result["residual"]["by_distinct_question_slot_horizon"][str(h)]["structural_images_with_at_least_h_and_M_payload_at_most_cap"]
        for n in (24,60,100):
            out.append(dict(example_images=n,distinct_question_slots_per_image=h,
                fits_structural_capacity=n<=cap,available_structural_images=cap,
                upper_writer_attempt_slots=n,upper_two_arm_endpoint_slots=2*n*h,
                upper_separate_verifier_slots=n*h,
                upper_total_local_attempt_slots_if_all_arms_and_verification=n+3*n*h))
    return out


def seal(root,s):
    d=root/OUT;need(not d.exists() and not d.is_symlink(),"Refuse overwrite "+str(d))
    d.parent.mkdir(parents=True,exist_ok=True)
    b=enc(s);m=enc({"summary.json":sha(b)})
    with TemporaryDirectory(prefix=".step49a-",dir=d.parent) as t:
        p=Path(t)/"sealed";p.mkdir();(p/"summary.json").write_bytes(b);(p/"manifest.json").write_bytes(m)
        need(not d.exists() and not d.is_symlink(),"Refuse overwrite")
        p.rename(d)
    return sha(m)


def audit(root,ap,dp,ep,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Explicit offline local noncommercial research required")
    need((ap,dp,ep)==(AP,DP,EP),"Exact source/old-panel/evidence pins required")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Refusing overwrite")
    c=load_c3(root)
    ar=seal_read(root/AUDIT,ap,c.AUDIT_MEMBERS)
    dd=seal_read(root/DESIGN,dp,{"summary.json","selection_private.json","protocol.json"})
    # Verify negative-result evidence archive bytes locally without decoding outcomes.
    ev=seal_read(root/EVIDENCE,ep,{"summary.json","source_manifest_pins.json","EVIDENCE.md","policy_results.csv","amortization.csv"})
    del ev
    s=json.loads(dd["summary.json"]);prior=json.loads(dd["selection_private.json"])
    need(s["script_sha256"]==C3_SHA and s["manifest_pins"]["structural_audit"]==ap and
         s["selection_sha256"]==sha(dd["selection_private.json"]) and s["protocol_sha256"]==sha(dd["protocol.json"]) and
         s["locked_components"]==100 and s["remaining_unselected_components"]==473,"Frozen prior design receipt")
    rows=c.validate(json.loads(ar["structural_rows_private.json"]),json.loads(ar["image_components_private.json"]),json.loads(ar["summary.json"]))
    exact,quotas=c.select(rows)
    need(exact==prior and quotas==s["selected_by_domain"],"Exact C3 selection replay")
    result=inventory(rows,[r["component_sha256"] for r in prior])
    need(result["total_structural_images"]==573 and result["excluded_prior_locked_images"]==100 and result["residual"]["images"]==473,"Exact residual count")
    result.update(status="step49a_multireuse_metadata_capacity_complete",
        script_sha256=sha(read(Path(__file__))),source_script_sha256=C3_SHA,
        structural_audit_manifest_sha256=ap,prior_panel_design_manifest_sha256=dp,
        prior_negative_evidence_manifest_sha256=ep,prior_selection_exact_replayed=True,
        exact_prior_hash_exclusion=True,prior_scope="All 100 Step48C locked images excluded, including all 11 rejected. Exact prior dataset overlap bounded by original C2 sealed fingerprint audit; no comprehensive exposure or semantic independence claim.",
        scope="Question slot cardinality only, not unique semantics, valid answer keys, independent tasks, or natural temporal access. M payload bytes alone do not certify full logical/request/physical cap. Source is single-image QA; any later distinct-query order would be a designed workload, not observed long-term memory traffic.",
        illustrative_attempt_plans=plans(result), **FLAGS)
    return dict(result,capacity_manifest_sha256=seal(root,result))


def selftest():
    rows={}
    for i,n in enumerate([1,2,4,8,16,32]):
        k=f"id{i}";r=dict(domain="A" if i<3 else "B",structurally_four_choice_indices=list(range(n)),
            M_bytes=CAP+1 if n==32 else 1000)
        r.update({z:sha(enc([z,i])) for z in ("raw_sha256","rgb_sha256","M_sha256")});rows[k]=r
    x=inventory(rows,["id0","id2"])
    need(x["residual"]["images"]==4 and x["residual"]["four_choice_question_slots"]==58,"Synthetic residual")
    need(x["residual"]["by_distinct_question_slot_horizon"]["16"]["structural_images_with_at_least_h"]==2
         and x["residual"]["by_distinct_question_slot_horizon"]["16"]["structural_images_with_at_least_h_and_M_payload_at_most_cap"]==1,"Payload cap sensitivity")
    bad=dict(rows);bad["id1"]=dict(rows["id1"],M_sha256=rows["id0"]["M_sha256"])
    try:inventory(bad,["id0"])
    except ValueError:pass
    else:raise AssertionError("Collision not rejected")
    with TemporaryDirectory() as t:
        p=Path(t);h=seal(p,x);need(json.loads(seal_read(p/OUT,h,{"summary.json"})["summary.json"])==x,"Roundtrip")
        try:seal(p,x)
        except ValueError:pass
        else:raise AssertionError("Overwrite not rejected")
        (p/OUT/"summary.json").write_bytes(b"tampered")
        try:seal_read(p/OUT,h,{"summary.json"})
        except ValueError:pass
        else:raise AssertionError("Tamper not rejected")
    return dict(status="step49a_multireuse_capacity_self_test_passed",synthetic_components=6,whole_prior_panel_exclusion=True,
        exact_hash_overlap_guard=True,payload_cap_sensitivity=True,sealed_roundtrip=True,tamper_guard=True,overwrite_guard=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit"));p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--structural-audit-manifest");p.add_argument("--prior-design-manifest");p.add_argument("--prior-evidence-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    z=selftest() if a.action=="self-test" else audit(a.root.resolve(),a.structural_audit_manifest,a.prior_design_manifest,a.prior_evidence_manifest,a.confirm_local_noncommercial_research)
    print(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=="__main__":main()
