#!/usr/bin/env python3
"""Step49C: lock new *development-only* image/question indices and pilot protocol.
No Parquet, pixels, QA, private outcomes or model calls. Not a new primary test.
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
HEADDIR=BASE/"captionqa_step49b_write_headroom_v1"
OUT=BASE/"captionqa_step49c_joint_write_development_v1"
CAP_PIN="f9e66b29fa0ff68a8d027c266ab387005f8f056e7d6e51f6c6c39f1b2243a514"
HEAD_PIN="fc166d604689cb81603da6e167c8d830db1e2a9dea60e947e428dd3a49d7621e"
A_SCRIPT=Path("experiments/step33/audit_step49a_multireuse_capacity.py")
A_SHA="bcfaa9d7550b9f714b3716a0cb815b15594b5bb8dbd663366e415e0daaaadce4"
B_SHA="f1e309c23dbee0a99b9b436b514bf54219bbe1e6848eaa6c327b3a5349e747ce"
C3_SHA="7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4"
DOMAINS=("document","ecommerce","embodiedai","natural")
N=24; PER_DOMAIN=6; H=4; MIN=16; CAP=262144
SEED=2026122009; Q_SEED=2026122010; POS_SEED=2026122011
FP=("raw_sha256","rgb_sha256","M_sha256")
FP_NUM=("bytes","width","height","M_bytes")
MODEL=dict(tag="qwen3.5:27b",digest="7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e",
    ollama_version="0.40.18",options=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026),
    stream=False,think=False,truncate=False,shift=False,keep_alive="5m")
VERIFIER=dict(MODEL,tag="gemma4:12b",digest="c7597fc90b86aff6965317f37dd5465402284e26382d9b4bf2dfe3ef1491f4b6")
WRITER_PROMPT="Describe this image for compact, long-term visual memory. Preserve salient entities, distinguishing attributes, visible text, spatial relationships, and important details. Report only what is visible; do not speculate. Use concise English, at most 60 words. Return only the description."
JOINT_TASK=("Answer the displayed visual multiple-choice question using the attached image. "
    "Use exactly one displayed letter A, B, C or D, or UNKNOWN if the evidence is insufficient. "
    "Then provide a compact, general-purpose visual memory sketch of the same image, "
    "not a restatement of this question, answer, or option labels. Preserve salient entities, "
    "distinguishing attributes, visible text, spatial relationships, and important details. "
    "Describe only what is visible; do not speculate. Use concise English, at most 60 words. "
    "Return only one JSON object with exactly two string fields: \"answer\" and \"sketch\". "
    "Put answer first. Do not add an explanation or Markdown.")
RENDER=Path("experiments/step31/prepare_step31_context_plan_v3.py")
RENDER_PIN="00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594"
SUPPORT=Path("experiments/step33/audit_step44b_onepass_evidence.py")
SUPPORT_PIN="0c36d9771081ecf219130450062d0bb72ed6f25fdb05aea8009e5e80df34b8f9"
WRITER=Path("experiments/step33/run_step35_semantic_sketch_pilot.py")
WRITER_PIN="721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8"
C5=Path("experiments/step33/prepare_step48c5_captionqa_native_verification.py")
C5_PIN="62e19824bd0fdc22c87ff159ee9bbd3cf6de4d4407fea024edd87d88a673e091"
C6=Path("experiments/step33/prepare_step48c6_captionqa_route_lock.py")
# C6 identity supplied by actual source hash below; only used to pin the old renderer and gate, never run old lock.
C6_PIN="87b45ed0aafb4feaaaca5c511ca9cdc04a7cb56ecb77afce1b3e0451eb720354"
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    parquet_data_pages_decoded=False,image_pixels_decoded=0,question_text_values_decoded=0,
    option_text_values_decoded=0,answer_key_values_decoded=0,sketch_values_decoded=0,
    old_per_item_endpoint_values_read=0,raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
    per_item_rows_exported=False,original_results_changed=False,original_labels_changed=False,
    source_dataset_modified=False,previous_step48_primary_changed=False,
    prospective_evidence=False,primary_evaluated=False,primary_positive_evidence=False,
    new_test_split_locked=False,method_frozen_for_new_test=False,development_only=True,
    inference_authorized=False,write_authorized=False,evaluation_authorized=False,
    verification_authorized=False,calibration_authorized=False,risk_guarantee_claimed=False,
    independent_human_gold=False,independent_replication=False,complete_prior_exposure_certified=False,
    native_semantic_validity_verified=False,native_keys_verified=False,runtime_fit_verified=False)

def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing or unsafe file "+str(p));return p.read_bytes()
def module(p,pin,name):
    need(sha(read(p))==pin,"Pinned source differs: "+str(p))
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def verified(d,pin,names):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed directory "+str(d))
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest pin mismatch "+str(d))
    m=json.loads(b);need(set(m)==set(names) and {p.name for p in d.iterdir()}==set(names)|{"manifest.json"},"Member set mismatch")
    out={k:read(d/k) for k in names};need(all(sha(b)==m[k] for k,b in out.items()),"Member hash mismatch")
    return out

def ranked(seq,seed,purpose,ident):
    return sorted(seq,key=lambda x:(sha(enc(["captionqa-step49c-v1",seed,purpose,ident,x])),x))
def choose(rows,previous,per_domain=PER_DOMAIN,h=H):
    prior=set(previous);need(len(prior)==len(previous) and prior<=set(rows),"Prior coverage")
    residual={k:v for k,v in rows.items() if k not in prior}
    for key in FP:
        old={rows[k][key] for k in prior};new=[v[key] for v in residual.values()]
        need(len(new)==len(set(new)) and not old.intersection(new),"Exact duplicate/overlap "+key)
    pool={d:[] for d in DOMAINS}
    for cid,r in residual.items():
        need(r["domain"] in pool and r["component_sha256"]==cid and
             r["structurally_four_choice_indices"]==sorted(set(r["structurally_four_choice_indices"])),"Structural row mismatch")
        if len(r["structurally_four_choice_indices"])>=h and r["M_bytes"]<=CAP:pool[r["domain"]].append(cid)
    out=[]
    for d,ids in pool.items():
        need(len(ids)>=per_domain,"Insufficient domain capacity "+d)
        for cid in ranked(ids,SEED,"image",d)[:per_domain]:
            r=rows[cid];qs=ranked(r["structurally_four_choice_indices"],Q_SEED,"query-order",cid)[:h]
            need(len(qs)==len(set(qs))==h,"Distinct slot indices")
            x=dict(domain=d,component_sha256=cid,row_index_zero_based=r["row_index_zero_based"],
                native_question_count=r["native_question_count"],structural_four_choice_count=len(r["structurally_four_choice_indices"]),
                image_count=1,query_indices_in_frozen_order=qs,**{k:r[k] for k in FP+FP_NUM})
            x["display_option_permutations"]=[ranked(list(range(4)),POS_SEED,"option-order",[cid,q]) for q in qs]
            out.append(x)
    for i,x in enumerate(out,1):x["episode_id"]=f"D{i:03d}"
    need(len(out)==len({r["component_sha256"] for r in out})==per_domain*len(DOMAINS),"Selection cardinality")
    return out,{d:len(z) for d,z in pool.items()}

def protocol():
    return dict(status="development_design_not_confirmatory_or_inference_authorization",
        scope="CaptionQA four-choice known-image pilot. Synthetic ordered stream of distinct native indices; not observed dialogue, real query arrival distribution, official evaluator, or independent replication.",
        question_count=H,images=N,minimum_complete_verified_episodes=MIN,
        selection_seed=SEED,query_order_seed=Q_SEED,option_position_seed=POS_SEED,
        split="Development only, never eligible for subsequent prospective test/calibration, including any rejected image. Entire old 100 excluded. Equal domain quotas, not population-representative.",
        binding=dict(adapter="Pinned C3.native_key exact native answer TEXT, four distinct normalized choices. Preserve exact question/option text; display permutation fixed in metadata independent of key. Reject blank/duplicate normalized question within episode; retain all dispositions. No replacement.",
          verification="One pinned Gemma4:12b C5-style original-resolution lossless RGB blind verifier per structurally bound native four-choice question. Do not expose native key, sketches, future question, episode context or results to verifier. Key join only after receipts. Unique visible correct answer and substantive distractors; accept only exact key agreement. Require all four locked items valid for an eligible episode; retain entire rejected episodes and reasons. If fewer than 16 complete episodes, stop before generation. Model-assisted, not human gold."),
        media=dict(M="Reproduce exact pinned C2 M bytes and original raw/RGB hashes.",
                   L="Pinned Step31 renderer L from same original raw bytes, verify M matches locked bytes; report L bytes/hash and rendering time. No model call. L must fit common logical cap; if absent/nonfit use M and record fallback, no substitute render. L need not be assumed visually equivalent.",
                   logical_cap_bytes=CAP,report="Distinct units: raw payload/retained representation bytes, full serialized request bytes, generated response UTF8 bytes, prompt/eval token counts, per-request receipt wall and elapsed batch wall, model attempt slots. Report deterministic media conversion time separately. Raw M retained for fallback, no persistent storage reduction claim."),
        models=dict(generator=MODEL,verifier=VERIFIER),
        writer=dict(separate=WRITER_PROMPT,joint_task=JOINT_TASK,sketch_utf8_cap=512,
            input_isolation="Standalone writer sees only exact M. Joint sees M and first selected public question/options only, no answer key, future questions or verifier outcomes. One physical call, produces first answer plus reusable sketch. No subsequent note refresh. Joint note is query-aware; compare subsequent distinct questions; cannot isolate cost change from note-content or initial-output format change.",
            failure="Standalone or joint malformed/empty/over-512-byte sketch retained as absent. No trimming, repair, retry or replacement. Separate joint answer extraction: unique JSON object with exact keys, answer exact A/B/C/D or UNKNOWN; valid answer can be scored even if sketch invalid. Malformed answer or receipt = [0,1]; exact UNKNOWN incorrect. No future question or verifier information in either writer."),
        endpoints=dict(base_renderer="Pinned C6 four-choice M/S prompt, same background, model options and displayed choices. L replaces M attachment only. Render both note arms identically with pinned Step35 block. J first uses fixed JOINT_TASK in place of C6 task and exact same M/background/display. Isolate keys from request builders.",
            first_stage=["M1","L1","W_separate","J1"],
            later_stage=["M_t","L_t","S_separate_t","S_joint_t"],
            after_first="For t=2,3,4, each valid episode receives M and feasible L and S representations; missing S/L aliases M (no duplicated physical attempt). Fixed historical exclusive-support gate may choose S else M, computed only using note/choices BEFORE later endpoint calls. Also report all-feasible-S and all-L as descriptive baselines. No adaptive optimization or tuning on these development results.",
            scoring="Exact displayed label against isolated key. UNKNOWN=0. Other invalid/interrupted [0,1] and shared request cancellation. No endpoint judge.",
            controls="Direct_M: M on all four. Direct_L: L all four, M fallback. Standalone: M first + separate writer cost + fixed old gate on later questions. Joint: J1 + fixed old gate on same later questions using J sketch. Operational failures charged; no extra speculative write or follow-up retries. Direct L and M endpoints reused by all policies with identity binding."),
        stage_gates=dict(semantic=">=16 complete verified episodes out of 24 fixed. No replacement.", 
           first_stage="No later endpoint authorization by design. After first stage, inspect no-loss paired first question and writer success. Planning gate: at least 80% of complete episodes have valid joint sketch; joint first vs M first has worst-case net correct >= -1 AND no more than one worst-case newly lost M-correct instance; complete observed receipt wall_seconds for M1, W, J1; sum(J1) < sum(M1 + W), with failures charged. Otherwise stop this writer variant instead of spending later calls. These are development triage thresholds, no risk or population guarantee.",
           final="Report paired 4-visit complete-episode cost and answer intervals, attrition, harm/repair, first vs later accuracy, L baseline, per-domain diagnostics, all locked denominator bounds. No statistical success criterion or new primary claim. Distinct-question H4 pilot, not proof of H8 or deployment. A subsequent test must use disjoint residual images and independently frozen method."),
        caps=dict(selected_questions=N*H,verification_attempts=N*H,first_stage_generation_attempts=4*N,
                  later_stage_generation_attempts=4*N*(H-1),all_endpoint_and_writer_generation_attempts=4*N*H,
                  total_local_attempts_including_verification=5*N*H),
        authorization="This metadata lock authorizes no read of new QA/pixels, verification, construction, inference, or evaluation. Each future stage requires explicit separate authorization and immutable request manifest.")

def seal(root,files):
    d=root/OUT;need(not d.exists() and not d.is_symlink(),"Refuse overwrite")
    d.parent.mkdir(parents=True,exist_ok=True);m=enc({k:sha(v) for k,v in files.items()})
    with TemporaryDirectory(prefix=".step49c-",dir=d.parent) as t:
        p=Path(t)/"sealed";p.mkdir()
        for k,v in files.items():(p/k).write_bytes(v)
        (p/"manifest.json").write_bytes(m);need(not d.exists() and not d.is_symlink(),"Refuse overwrite");p.rename(d)
    return sha(m)

def lock(root,cp,hp,n,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Explicit offline local noncommercial research required")
    need((cp,hp,n)==(CAP_PIN,HEAD_PIN,N),"Exact manifests and selection authorization required")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Refuse overwrite")
    a=module(root/A_SCRIPT,A_SHA,"_step49c_a");c=a.load_c3(root)
    need(a.C3_SHA==C3_SHA and c.N==100,"Prior selection code identity")
    ca=json.loads(verified(root/CAPDIR,cp,{"summary.json"})["summary.json"])
    he=json.loads(verified(root/HEADDIR,hp,{"summary.json"})["summary.json"])
    need(ca["status"]=="step49a_multireuse_metadata_capacity_complete" and ca["script_sha256"]==A_SHA and
         not ca["new_split_locked"] and he["status"]=="step49b_retrospective_write_headroom_complete" and
         he["script_sha256"]==B_SHA and he["capacity_manifest_sha256"]==cp and he["old_verified_images"]==89 and
         he["old_endpoint_records_replayed"]==528 and he["old_writer_records_replayed"]==100 and
         not he["source_step48_primary_positive_evidence"] and not he["new_split_locked"] and not he["prospective_evidence"],"Parent audit receipt mismatch")
    need(math.isclose(he["main_h8_four_choice"]["wall_seconds"]["harm_free_oracle"]["total_saving_ratio"],.053609460320330864,rel_tol=1e-12),"Observed headroom result mismatch")
    for p,h in ((RENDER,RENDER_PIN),(SUPPORT,SUPPORT_PIN),(WRITER,WRITER_PIN),(C5,C5_PIN),(C6,C6_PIN)):
        need(sha(read(root/p))==h,"Pinned dependency "+str(p))
    ar=verified(root/a.AUDIT,a.AP,c.AUDIT_MEMBERS)
    dd=verified(root/a.DESIGN,a.DP,{"summary.json","selection_private.json","protocol.json"})
    ds=json.loads(dd["summary.json"]);old=json.loads(dd["selection_private.json"])
    need(ds["script_sha256"]==C3_SHA and ds["selection_sha256"]==sha(dd["selection_private.json"]) and ds["protocol_sha256"]==sha(dd["protocol.json"]),"Old design identity")
    rows=c.validate(json.loads(ar["structural_rows_private.json"]),json.loads(ar["image_components_private.json"]),json.loads(ar["summary.json"]))
    old2,q=c.select(rows);need(old==old2 and q==ds["selected_by_domain"],"Exact C3 selection replay")
    p=[r["component_sha256"] for r in old]
    inv=a.inventory(rows,p);need(all(ca[k]==v for k,v in inv.items()),"Exact Step49A aggregate replay")
    need(len(rows)==573 and len(p)==100 and inv["residual"]["images"]==473,"Residual pool counts")
    selected,counts=choose(rows,p);need(counts=={"document":146,"ecommerce":99,"embodiedai":134,"natural":93},"H4 exact capacity")
    pr=protocol()
    result=dict(status="step49c_joint_write_development_locked_no_inference",
        script_sha256=sha(read(Path(__file__))),capacity_manifest_sha256=cp,headroom_manifest_sha256=hp,
        old_design_manifest_sha256=a.DP,structural_audit_manifest_sha256=a.AP,
        locked_development_images=N,locked_question_slots=N*H,distinct_native_indices_per_image=H,
        minimum_complete_verified_episodes=MIN,old_panel_images_excluded=100,remaining_residual_images_unselected=473-N,
        H4_available_by_domain=counts,selected_by_domain=dict(Counter(z["domain"] for z in selected)),
        selected_M_bytes=sum(z["M_bytes"] for z in selected),selection_sha256=sha(enc(selected)),
        protocol_sha256=sha(enc(pr)),exact_prior_selection_replay=True,capacity_exact_recomputed=True,
        development_selection_locked=True,future_test_exclusion_all_selected=True,
        local_noncommercial_only=True,model_identity=MODEL,verifier_identity=VERIFIER,
        pinned_scripts={str(p):h for p,h in ((A_SCRIPT,A_SHA),(a.C3,C3_SHA),(RENDER,RENDER_PIN),(SUPPORT,SUPPORT_PIN),(WRITER,WRITER_PIN),(C5,C5_PIN),(C6,C6_PIN))},
        planned_attempt_ceiling=pr["caps"],**FLAGS)
    z=seal(root,{"summary.json":enc(result),"selection_private.json":enc(selected),"protocol.json":enc(pr)})
    return dict(result,development_design_manifest_sha256=z)

def reject(f):
    try:f()
    except ValueError:return
    raise AssertionError("Expected rejection")

def selftest():
    rs={}
    for i,d in enumerate(DOMAINS):
        for j in range(9):
            cid=sha(enc([d,j]));r=dict(domain=d,component_sha256=cid,row_index_zero_based=j,
                native_question_count=9,structurally_four_choice_indices=list(range(3 if j==8 else 8)),
                bytes=100,width=100,height=120,M_bytes=CAP+1 if j==7 else 10)
            r.update({k:sha(enc([k,cid])) for k in FP});rs[cid]=r
    p=[sha(enc([d,0])) for d in DOMAINS]
    sel,n=choose(rs,p,per_domain=3);need(len(sel)==12 and all(v==6 for v in n.values()),"Synthetic capacity")
    need(choose(dict(reversed(list(rs.items()))),list(reversed(p)),per_domain=3)==(sel,n),"Order invariant")
    need(all(x["component_sha256"] not in p and len(x["query_indices_in_frozen_order"])==H and len(set(x["query_indices_in_frozen_order"]))==H and all(sorted(k)==list(range(4)) for k in x["display_option_permutations"]) for x in sel),"No old image, distinct question and option permutations")
    bad={k:dict(v) for k,v in rs.items()};other=next(k for k in bad if k not in p);bad[other]["M_sha256"]=bad[p[0]]["M_sha256"]
    reject(lambda:choose(bad,p,3))
    reject(lambda:choose(rs,p,7))
    pr=protocol();need(pr["caps"]==dict(selected_questions=96,verification_attempts=96,first_stage_generation_attempts=96,later_stage_generation_attempts=288,all_endpoint_and_writer_generation_attempts=384,total_local_attempts_including_verification=480),"Budget arithmetic")
    with TemporaryDirectory() as t:
        root=Path(t);files={"summary.json":enc(n),"selection_private.json":enc(sel),"protocol.json":enc(pr)}
        h=seal(root,files);need(verified(root/OUT,h,files)==files,"Roundtrip")
        reject(lambda:seal(root,files));(root/OUT/"summary.json").write_bytes(b"bad");reject(lambda:verified(root/OUT,h,files))
    return dict(status="step49c_joint_write_development_self_test_passed",synthetic_selected_images=12,
        balanced_domains=True,order_invariant=True,exact_prior_hash_guard=True,distinct_indices=True,
        key_independent_option_permutations=True,stage_budget_arithmetic=True,manifest_tamper_overwrite_guard=True,
        model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("self-test","lock"))
    p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--capacity-manifest");p.add_argument("--headroom-manifest")
    p.add_argument("--authorize-development-components",type=int);p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();z=selftest() if a.action=="self-test" else lock(a.root.resolve(),a.capacity_manifest,a.headroom_manifest,a.authorize_development_components,a.confirm_local_noncommercial_research)
    print(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=="__main__":main()
