#!/usr/bin/env python3
"""Step50A: disjoint visual evidence atlas development design and media feasibility.
No QA projection, answer keys, verification, OCR invocation, endpoint inference or
training. Only explicitly locked source images are rendered. Native M is retained;
all candidate packages are local audit artifacts, not a claimed storage reduction.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import zipfile

from PIL import Image

BASE=Path("results/step33")
SRC=Path("experiments/step33")
DESIGN=BASE/"captionqa_step50a_visual_atlas_design_v1"
MEDIA=BASE/"captionqa_step50a_visual_atlas_media_v1"
ZIP=BASE/"captionqa_step50a_visual_atlas_v1_aggregate.zip"
HFILE=SRC/"audit_step49h_resolution_reuse_signal.py"
H_SHA="8a6f0a410cc2ac3160e35c4eff1a03f315f18b5be73c977c2580099206b54199"
HP="de3d5580abd7d99653e93ca2797836b7e40b9cdb660bfbfd2b76a8ceb1fe2402"
H_SUM="054e07ef194158b57d6917c495ba4d2717e0f3b179cc28b1e218527a39d92547"
H_ZIP="febd692d54b1225e4f0c5d4f808a60aee2ed7b023554cb15e6a46dbd623c4e5e"
DP2="d9cc1e8e90d26c6357ffff0becbc27305c700435f4996e27b1730e6a74ecccd5"
SP2="1024a3e3a9a924b94798a997ff0de6329345d4215867cdc97cb9bc8cce4ddb54"
DOMAINS=("document","ecommerce","embodiedai","natural")
N=36; PER_DOMAIN=9; H=4; CAP=262144
MIN_MEDIA=27 # development engineering threshold, not outcome or population claim
SEED=20261221050
FP=("raw_sha256","rgb_sha256","M_sha256")
NUM=("bytes","width","height","M_bytes")
REGIONS=("TL","TR","BL","BR")
GAP=8
SCOPE=dict(development_only=True,source_local_noncommercial_research=True,
           independent_human_gold=False,independent_replication=False,
           complete_prior_exposure_certified=False,method_frozen_for_new_test=False,
           primary_evaluated=False,primary_positive_evidence=False,prospective_evidence=False,
           prior_step48_primary_changed=False,prior_step49_results_changed=False,
           old_per_item_endpoint_values_read=0,old_private_answer_key_values_decoded=0,
           answer_key_values_decoded=0,question_text_values_decoded=0,
           verification_authorized=False,endpoint_inference_authorized=False,
           evaluation_authorized=False,training_authorized=False,calibration_authorized=False,
           risk_guarantee_claimed=False,runtime_fit_verified=False,context_truncation_certified=False,
           network_downloads=0,model_calls=0,judge_calls=0,new_sketch_writes=0,ocr_calls=0,
           raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
           source_dataset_modified=False,official_evaluator_reproduced=False)

def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def mod(p,pin,name):
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned source mismatch: "+str(p))
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s)
    sys.modules[s.name]=m;s.loader.exec_module(m);return m

def dependencies(root):
    h=mod(root/HFILE,H_SHA,"_bamo50a_h")
    g,f,m=h.pinned_g(root)
    need(m.e.DP==DP2 and m.e.SP==SP2,"Prior design pin")
    raw=m.scout.read_seal(root/h.OUT,HP,{"summary.json"})["summary.json"]
    need(sha(raw)==H_SUM,"Actual Step49H aggregate pin")
    s=json.loads(raw)
    q=s["by_horizon"]["4"]["policies"]
    need(s["status"]=="step49h_resolution_reuse_signal_complete" and s["eligible_episodes"]==20
         and s["locked_episodes"]==36 and s["no_further_expansion"] and not s["primary_positive_evidence"]
         and q["probe_agree"]["correct"]==71 and q["direct_M"]["correct"]==75
         and q["probe_agree"]["newly_wrong"]==5 and
         math.isclose(q["query_oracle_wall_no_new_loss"]["saving_fraction"]["wall_seconds"],.3106188493182065),
         "Actual H result drift")
    # H aggregate only. Deliberately do NOT call h.source, g.parents or F report.
    return m

def ranked(items,purpose,identity):
    return sorted(items,key=lambda x:(sha(enc(["bamo50a-atlas-v1",SEED,purpose,identity,x])),x))

def choose(rows,prior,per_domain=PER_DOMAIN):
    prior=set(prior);need(prior<=set(rows),"Unknown quarantine component")
    residual={k:v for k,v in rows.items() if k not in prior}
    for fp in FP:
        before={rows[k][fp] for k in prior}
        rr=[z[fp] for z in residual.values()]
        need(len(rr)==len(set(rr)) and not before.intersection(rr),"Prior exact fingerprint collision: "+fp)
    pools={d:[] for d in DOMAINS}
    for cid,r in residual.items():
        qs=r["structurally_four_choice_indices"]
        need(cid==r["component_sha256"] and r["domain"] in pools and qs==sorted(set(qs)),"Structural row drift")
        if len(qs)>=H and r["M_bytes"]<=CAP:pools[r["domain"]].append(cid)
    selected=[]
    for d in DOMAINS:
        need(len(pools[d])>=per_domain,"Insufficient archive residual domain: "+d)
        for cid in ranked(pools[d],"image",d)[:per_domain]:
            r=rows[cid];qs=ranked(r["structurally_four_choice_indices"],"question-order",cid)[:H]
            selected.append(dict(domain=d,component_sha256=cid,row_index_zero_based=r["row_index_zero_based"],
               native_question_count=r["native_question_count"],structural_four_choice_count=len(r["structurally_four_choice_indices"]),
               image_count=1,query_indices_in_frozen_order=qs,
               display_option_permutations=[ranked(list(range(4)),"option-order",[cid,q]) for q in qs],
               **{k:r[k] for k in FP+NUM}))
    for i,r in enumerate(selected,1):r["episode_id"]="A%03d"%i
    need(len(selected)==4*per_domain and len({s["component_sha256"] for s in selected})==len(selected),"Selection count")
    return selected,{d:len(v) for d,v in pools.items()}

def inventory(root,m):
    d=m.d2
    # Replays original 100 + failed 24 + D2 36 using pinned, structural metadata only.
    d.configure(root,m,DP2)
    a=m.design.module(root/m.design.A_SCRIPT,m.design.A_SHA,"_bamo50a_capacity")
    c=a.load_c3(root)
    def read_selection(path,pin):
        return json.loads(m.design.verified(root/path,pin,{"summary.json","selection_private.json","protocol.json"})["selection_private.json"])
    p48=read_selection(a.DESIGN,a.DP)
    p49c=read_selection(d.OLD_DESIGN,d.OLD_DP)
    p49d2=read_selection(d.DESIGN,DP2)
    need((len(p48),len(p49c),len(p49d2))==(100,24,36) and sha(enc(p49d2))==SP2,"Prior lock coverage")
    prior=[r["component_sha256"] for r in p48+p49c+p49d2]
    need(len(prior)==len(set(prior))==160,"All prior locks must be quarantined")
    audit=m.design.verified(root/a.AUDIT,a.AP,c.AUDIT_MEMBERS)
    rows=c.validate(json.loads(audit["structural_rows_private.json"]),
                    json.loads(audit["image_components_private.json"]),json.loads(audit["summary.json"]))
    need(len(rows)==573,"Source structural universe changed")
    old=a.inventory(rows,prior)
    residual=old["residual"]
    need(residual["images"]==413 and residual["by_distinct_question_slot_horizon"]["4"]["structural_images_with_at_least_h_and_M_payload_at_most_cap"]==412,
         "Exact residual structural capacity")
    s,counts=choose(rows,prior)
    need(sum(counts.values())==412 and len(s)==N,"H4 capacity and selection")
    return s,counts

def protocol(m):
    return dict(version="step50a_visual_atlas_design_v1",
       question="Can a low-resolution global overview plus a native-M local region retain useful evidence under a lower input budget without generated memory or extra decoder probes?",
       sample=dict(development_only=True,images=N,questions_per_image=H,per_domain=PER_DOMAIN,seed=SEED,
         exclusions="All 100 Step48C, 24 failed Step49C, 36 Step49D2 locked images including omitted/rejected; raw/RGB/M exact fingerprint checks. No inference-based selection. All new selected images quarantined from any later independent test.",
         no_replacement=True,no_expansion_this_design=True,future_verification="To be separately specified; no authorization here."),
       representation=dict(M="Pinned Step31 512-side JPEG from original RGB; retain exact M as backing evidence.",
         L="Pinned Step31 128-side JPEG; one global overview.",
         atlas="Four overlapping native-M crops, fixed 9/16 extent each axis, extreme corners, no upscaling, source pixels from decoded M only. No original/raw finer detail beyond M. Fixed 8-pixel white gap; pack L overview and one crop into one JPEG (quality 90) using smaller of horizontal/vertical canvas.",
         U="Whole decoded M uniformly resized aspect-preservingly to at most atlas canvas pixel area, same JPEG quality; pixel budget control, not equal request bytes or tokens.",
         routing="No routing in Step50A. Later pre-outcome rule may use current question geometry and cheap local OCR anchor index if available; no option texts, keys, future question, semantic verifier output or endpoints as route features. Must freeze routing and baselines separately before inference.",
         storage="Conceptual retained core M+L+coordinate index; P/U audit copies are separately charged and not hidden. If retaining P/U in a real cache include their bytes. Never claim storage savings versus M when backing M retained.",
         accounting="Record raw, M/L, every candidate JPEG payload, decoded pixel areas, per-image media construction timings and per-pack timings. JPEG bytes and pixel area are proxies; no token, VRAM, inference wall or quality guarantee."),
       feasibility_gate=dict(minimum_feasible_images=MIN_MEDIA,condition="A selected image is feasible only if four distinct crop boxes, canvas area <=60% of M, every P payload and U payload <90% of M JPEG bytes, U area <= P area and >=95% of P area, L is strictly smaller in pixels and bytes, and all payloads fit logical cap. Fail => no replacement; no new QA or endpoint work authorized.",
         cap_bytes=CAP,geometry_only=True,min_fraction=MIN_MEDIA/N),
       future_controls=["M direct","L direct","U uniform pixel-area control",
           "P chosen by frozen question-conditioned cheap route","P query-hash/random matched coverage control"],
       future_controls_scope="Not an authorized endpoint design. Actual serialized request caps, visual prompt template, aliases, random cost matching, OCR provenance/cost, semantic gate and one-call request isolation must be locked separately. Any future prediction/training uses new development labels only, no held-out outcomes.",
       related_work=[
         dict(title="FOCUS: Internal MLLM Representations for Efficient Fine-Grained Visual Question Answering",id="arXiv:2506.21710",url="https://arxiv.org/abs/2506.21710",relation="Training-free crop retrieval with internal model state; precludes generic crop novelty."),
         dict(title="Learning to Look Again: Loss-Gap Supervision for Free-form Crop Routing in Vision-Language Models",id="arXiv:2608.21762",url="https://arxiv.org/abs/2608.21762",relation="Learning query crop utility; not reproduced."),
         dict(title="SparseVILA: Decoupling Visual Sparsity for Efficient VLM Inference",id="arXiv:2510.17777",url="https://arxiv.org/abs/2510.17777",relation="Multi-turn query-aware visual-cache retrieval; not a direct pixels API comparison."),
         dict(title="MEMO: Multimodal Evidence Memory Organization for Long-Horizon LLM Agents",id="arXiv:2609.07471",url="https://arxiv.org/abs/2609.07471",relation="Budgeted evidence presentation and learned query-conditioned memory organization; generic evidence allocation is not a novelty claim.")],
       method_frozen_for_new_test=False,model=m.design.MODEL,verifier=m.design.VERIFIER)

def design_data(root,m):
    sel,counts=inventory(root,m);pr=protocol(m)
    s=dict(status="step50a_visual_atlas_design_locked_media_pending",script_sha256=own(),
      source_H_audit_manifest_sha256=HP,source_H_summary_sha256=H_SUM,source_H_archive_sha256=H_ZIP,
      source_D2_design_manifest_sha256=DP2,source_D2_selection_sha256=SP2,
      prior_quarantined_images=160,prior_quarantine_breakdown={"step48c":100,"step49c_failed":24,"step49d2":36},
      residual_images_before_selection=413,residual_H4_structural_components=412,
      H4_available_by_domain=counts,locked_development_images=N,locked_question_slots=N*H,
      by_domain=dict(Counter(x["domain"] for x in sel)),remaining_unselected_images=413-N,
      remaining_unselected_H4_structural_components=412-N,all_selected_images_quarantined_from_future_test=True,
      selection_sha256=sha(enc(sel)),protocol_sha256=sha(enc(pr)),image_pixels_decoded=0,
      parquet_data_pages_decoded=False,semantic_verified=False,materialization_authorized=False,**SCOPE)
    return sel,{"summary.json":enc(s),"selection_private.json":enc(sel),"protocol.json":enc(pr)}

def decoded(b):
    with Image.open(io.BytesIO(b)) as im:
        need(im.format=="JPEG" and getattr(im,"n_frames",1)==1,"Expected single JPEG")
        return im.convert("RGB")

def jpeg(im):
    b=io.BytesIO();im.save(b,format="JPEG",quality=90);return b.getvalue()

def geometry(ms,ls):
    w,h=ms;lw,lh=ls
    need(min(w,h,lw,lh)>0 and lw<=w and lh<=h,"Image size")
    tw=(9*w+15)//16;th=(9*h+15)//16
    boxes={k:[x,y,x+tw,y+th] for k,x,y in
           (("TL",0,0),("TR",w-tw,0),("BL",0,h-th),("BR",w-tw,h-th))}
    hs=(lw+GAP+tw,max(lh,th));vs=(max(lw,tw),lh+GAP+th)
    horizontal=hs[0]*hs[1]<=vs[0]*vs[1]
    canvas=hs if horizontal else vs
    pos=(lw+GAP,0) if horizontal else (0,lh+GAP)
    p=canvas[0]*canvas[1];mp=w*h
    scale=min(1.,math.sqrt(p/mp))
    uw=max(1,math.floor(w*scale));uh=max(1,math.floor(h*scale))
    # When an extremely thin image hits the one-pixel floor, cap the
    # longer side as needed. Rounding/aspect errors are reported by the
    # area/shape feasibility checks rather than causing the entire run to abort.
    if uw*uh>p:
        if uw>=uh:uw=max(1,min(uw,p//uh))
        else:uh=max(1,min(uh,p//uw))
    need(uw<=w and uh<=h and uw*uh<=p,"Uniform no-upsample and area floor")
    return dict(M_size=[w,h],L_size=[lw,lh],boxes=boxes,canvas_size=list(canvas),crop_origin=list(pos),
                layout="overview_left_crop_right" if horizontal else "overview_top_crop_bottom",
                U_size=[uw,uh],gap=GAP,M_pixels=mp,L_pixels=lw*lh,P_pixels=p,U_pixels=uw*uh,
                no_upsampling=True)

def compose(mi,li,idx,region):
    need(region in REGIONS and list(mi.size)==idx["M_size"] and list(li.size)==idx["L_size"],"Atlas input")
    canvas=Image.new("RGB",tuple(idx["canvas_size"]),(255,255,255))
    canvas.paste(li,(0,0));crop=mi.crop(tuple(idx["boxes"][region]))
    canvas.paste(crop,tuple(idx["crop_origin"]));return canvas

def build(mb,lb):
    a=time.perf_counter()
    mi=decoded(mb);li=decoded(lb);idx=geometry(mi.size,li.size)
    init=time.perf_counter()-a
    a=time.perf_counter()
    ub=jpeg(mi.resize(tuple(idx["U_size"]),Image.Resampling.LANCZOS));u_sec=time.perf_counter()-a
    packs={};seconds={}
    for tile in REGIONS:
        a=time.perf_counter();packs[tile]=jpeg(compose(mi,li,idx,tile));seconds[tile]=time.perf_counter()-a
    reasons=[]
    if len(set(tuple(b) for b in idx["boxes"].values()))!=4 or min(idx["M_size"])<16:
        reasons.append("degenerate_boxes")
    if idx["P_pixels"]>0.60*idx["M_pixels"]:reasons.append("canvas_pixel_budget")
    if idx["U_pixels"]>idx["P_pixels"] or idx["U_pixels"]<.95*idx["P_pixels"]:reasons.append("uniform_area_match")
    if idx["L_pixels"]>=idx["M_pixels"] or len(lb)>=len(mb):reasons.append("L_not_smaller")
    if any(len(v)>=.90*len(mb) for v in [ub,*packs.values()]):reasons.append("U_or_P_JPEG_budget")
    if any(len(v)>CAP for v in [mb,lb,ub,*packs.values()]):reasons.append("payload_cap")
    sizes=dict(M=len(mb),L=len(lb),U=len(ub),**{k:len(v) for k,v in packs.items()})
    # This is an accounting baseline, NOT an actual memory performance claim.
    # All M and L bytes and the serialized coordinate index are counted.
    core=len(mb)+len(lb)+len(enc(idx));payloads=sum(sizes.values())
    record=dict(geometry=idx,sizes=sizes,core_retained_bytes=core,audit_payload_bytes=payloads,
             extra_candidate_payload_bytes=len(ub)+sum(map(len,packs.values())),
             feasible=not reasons,reasons=reasons,core_index_decode_seconds=init,
             U_render_seconds=u_sec,P_render_seconds=seconds,
             hashes=dict(M=sha(mb),L=sha(lb),U=sha(ub),**{k:sha(b) for k,b in packs.items()}))
    return record,dict(M=mb,L=lb,U=ub,**packs)

def source_payloads(root,m,selection):
    import PIL
    scout,files=m.c2.source(root)
    intake=scout.read_seal(root/m.c2.FOOTER,m.c.INTAKE_PIN,m.c.INTAKE_MEMBERS)
    ts=json.loads(intake["summary.json"]);cache=json.loads(intake["cached_payloads_private.json"])
    pa,_=m.c2.arrow()
    need(pa.__version__==ts["pyarrow_version"]=="18.1.0" and PIL.__version__=="13.0.0"
         and ts["source_revision"]==m.c2.REV and ts["script_sha256"]==m.c.C2_SHA
         and ts["noncommercial_local_research_confirmed"] and set(files)==set(cache)==set(DOMAINS),"Pinned local source")
    found={};stats={}
    for domain in DOMAINS:
        wanted={r["row_index_zero_based"]:r for r in selection if r["domain"]==domain}
        need(len(wanted)==PER_DOMAIN,"Per-domain selection")
        e=cache[domain];path=Path(e["cache_path"])
        need(path.is_absolute() and e["source_path"]==files[domain]["path"],"Source identity")
        digest=m.c2.verify_payload(path,files[domain])
        need(all(e[k]==v for k,v in digest.items()),"Source changed")
        meta=m.c2.footer(path)
        need(all(ts["by_domain"][domain].get(k)==v for k,v in meta.items()),"Footer changed")
        raw,stat=m.writer.project_images(m.c2,path,meta,wanted)
        need(set(raw)==set(wanted),"Selected raw row coverage")
        for idx,b in raw.items():
            r=wanted[idx];a=time.perf_counter();lv=m.renderer.encode(b,r);elapsed=time.perf_counter()-a
            need(sha(lv["M"])==r["M_sha256"] and len(lv["M"])==r["M_bytes"],"M reproduction")
            found[r["episode_id"]]=(lv,elapsed)
        stats[domain]=dict(stat,selected_pixels_decoded=len(raw))
        print(json.dumps(dict(phase="image_only_projection",domain=domain,selected=len(raw),model_calls=0)),flush=True)
    need(set(found)=={r["episode_id"] for r in selection} and len(found)==N,"Exact selected media scope")
    return found,stats

def summarize(records):
    vals=list(records.values());good=[r for r in vals if r["feasible"]]
    out=dict(selected_images=len(vals),feasible_images=len(good),fallback_M_images=len(vals)-len(good),
       feasibility_gate_met=len(good)>=MIN_MEDIA,minimum_feasible_images=MIN_MEDIA,
       dispositions=dict(Counter("atlas_feasible" if r["feasible"] else "M_fallback" for r in vals)),
       failure_reason_counts=dict(Counter(reason for r in vals for reason in r["reasons"])),
       by_domain={d:{"selected":sum(r["domain"]==d for r in vals),
                     "feasible":sum(r["domain"]==d for r in good)} for d in DOMAINS},
       measured_renderer_seconds=math.fsum(r["raw_to_M_and_L_seconds"] for r in vals),
       measured_core_index_decode_seconds=math.fsum(r["core_index_decode_seconds"] for r in vals),
       measured_all_U_and_P_construction_seconds=math.fsum(r["U_render_seconds"]+sum(r["P_render_seconds"].values()) for r in vals),
       retained_core_bytes_all_images=sum(r["core_retained_bytes"] for r in vals),
       audit_payload_bytes_all_images=sum(r["audit_payload_bytes"] for r in vals),
       candidate_payload_bytes_all_images=sum(r["extra_candidate_payload_bytes"] for r in vals))
    if good:
        m=sum(r["sizes"]["M"] for r in good)
        mpx=sum(r["geometry"]["M_pixels"] for r in good)
        out["feasible_panel"]={
         "M_payload_bytes":m,"L_payload_bytes":sum(r["sizes"]["L"] for r in good),
         "U_payload_bytes":sum(r["sizes"]["U"] for r in good),
         "mean_per_image_four_P_payload_aggregate":sum(sum(r["sizes"][k] for k in REGIONS)/4 for r in good),
         "worst_per_image_P_payload_aggregate":sum(max(r["sizes"][k] for k in REGIONS) for r in good),
         "M_pixels":mpx,"U_pixels":sum(r["geometry"]["U_pixels"] for r in good),
         "P_pixels":sum(r["geometry"]["P_pixels"] for r in good),
         "U_JPEG_saving_fraction":1-sum(r["sizes"]["U"] for r in good)/m,
         "mean_P_JPEG_saving_fraction":1-sum(sum(r["sizes"][k] for k in REGIONS)/4 for r in good)/m,
         "worst_P_JPEG_saving_fraction":1-sum(max(r["sizes"][k] for k in REGIONS) for r in good)/m,
         "P_pixel_saving_fraction":1-sum(r["geometry"]["P_pixels"] for r in good)/mpx,
         "retained_core_bytes":sum(r["core_retained_bytes"] for r in good)}
    else:out["feasible_panel"]=None
    return out

def media_data(sel,found,stats,dp):
    records={};files={}
    for r in sel:
        ep=r["episode_id"];lv,t=found[ep]
        rec,material=build(lv["M"],lv["L"]);rec.update(domain=r["domain"],raw_to_M_and_L_seconds=t)
        need(rec["hashes"]["M"]==r["M_sha256"],"Exact M binding")
        records[ep]=rec
        for k,b in material.items():files[ep+"_"+k+".jpg"]=b
    result=summarize(records)
    summary=dict(status="step50a_visual_atlas_media_feasibility_complete" if result["feasibility_gate_met"] else "step50a_visual_atlas_media_gate_failed_stop",
      script_sha256=own(),design_manifest_sha256=dp,source_H_audit_manifest_sha256=HP,
      selected_images_pixels_decoded=N,unselected_image_pixels_decoded=0,projected_QA_columns=False,
      image_only_projection=stats,private_media_sealed_locally=True,
      storage_scope="Core=M+L+coordinate index; all seven JPEGs per image additionally retained as local audit payload artifacts. Does not claim persistent storage/VRAM savings.",
      time_scope="Local perf_counter media construction, not actual inference latency; raw verification/M/L combined renderer time not isolated by level. Future end-to-end replay must charge routing and any per-read construction.",
      ocr_capability=dict(platform=platform.system(),swift_executable_found=bool(shutil.which("swift")),
                          tesseract_executable_found=bool(shutil.which("tesseract")),
                          checked_executable_presence_only=True,ocr_invoked=False),
      no_qa_or_endpoint_authorized=True,**result,**SCOPE)
    files.update({"summary.json":enc(summary),"index_private.json":enc(records)})
    return files,summary

def export(root,m,dp,mp):
    d=m.scout.read_seal(root/DESIGN,dp,{"summary.json","selection_private.json","protocol.json"})
    ds=json.loads(d["summary.json"]);need(ds["script_sha256"]==own(),"Design script changed")
    selected=json.loads(d["selection_private.json"])
    members={"summary.json","index_private.json"}|{r["episode_id"]+"_"+k+".jpg" for r in selected for k in ("M","L","U",*REGIONS)}
    media=m.scout.read_seal(root/MEDIA,mp,members)
    ms=json.loads(media["summary.json"]);need(ms["design_manifest_sha256"]==dp and ms["script_sha256"]==own(),"Media identity")
    index=json.loads(media["index_private.json"])
    need(set(index)=={r["episode_id"] for r in selected},"Private index scope")
    for r in selected:
        ep=r["episode_id"]
        need(index[ep]["hashes"]["M"]==r["M_sha256"],"M identity")
        for k,h in index[ep]["hashes"].items():
            b=media[ep+"_"+k+".jpg"];need(sha(b)==h and len(b)==index[ep]["sizes"][k],"Media accounting")
    result=summarize(index)
    need(all(ms[k]==v for k,v in result.items()),"Summary replay")
    files={"design_summary.json":d["summary.json"],"protocol.json":d["protocol.json"],
           "media_summary.json":media["summary.json"],"provenance.json":enc(dict(script_sha256=own(),design_manifest_sha256=dp,media_manifest_sha256=mp,source_H_audit_manifest_sha256=HP))}
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    target=root/ZIP;need(not target.exists() and not target.is_symlink(),"Refuse overwrite aggregate")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):z.writestr(k,v)
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(k)==v for k,v in files.items()),"ZIP seal verification")
    return dict(status="step50a_visual_atlas_aggregate_export_complete",path=str(ZIP),archive_sha256=sha(target.read_bytes()),
       aggregate_manifest_sha256=sha(files["manifest.json"]),design_manifest_sha256=dp,media_manifest_sha256=mp,model_calls=0,ocr_calls=0)

def self_test():
    # Synthetic only, no real image or QA. Validate crop positions before JPEG.
    rng=random.Random(501)
    mi=Image.new("RGB",(512,384));mi.putdata([(rng.randrange(256),rng.randrange(256),rng.randrange(256)) for _ in range(512*384)])
    li=mi.copy();li.thumbnail((128,128),Image.Resampling.LANCZOS)
    idx=geometry(mi.size,li.size);need(idx["P_pixels"]<=.6*idx["M_pixels"] and .95*idx["P_pixels"]<=idx["U_pixels"]<=idx["P_pixels"],"Matched geometry")
    for k,box in idx["boxes"].items():
        can=compose(mi,li,idx,k);x,y=idx["crop_origin"];tw=box[2]-box[0];th=box[3]-box[1]
        need(can.crop((x,y,x+tw,y+th)).tobytes()==mi.crop(tuple(box)).tobytes(),"Native decoded-M crop pixels")
        need(can.crop((0,0,*li.size)).tobytes()==li.tobytes(),"Overview pixels")
    mb=jpeg(mi);lb=jpeg(li);r,p=build(mb,lb)
    need(r["feasible"] and len({decoded(p[k]).size for k in REGIONS})==1 and r["core_retained_bytes"]>len(mb),"Construction and accounting")
    tiny=jpeg(Image.new("RGB",(16,16),"white"));r2,_=build(tiny,tiny)
    need(not r2["feasible"] and "L_not_smaller" in r2["reasons"],"Degenerate image conservative fallback")
    for size in ((1,512),(512,1),(17,509),(509,17),(3,3),(128,128),(512,511)):
        im=Image.new("RGB",size,"gray");overview=im.copy();overview.thumbnail((128,128),Image.Resampling.LANCZOS)
        x,_=build(jpeg(im),jpeg(overview))
        need(x["geometry"]["U_pixels"]<=x["geometry"]["P_pixels"],"Extreme aspect ratio safe")
        if min(size)<16:need(not x["feasible"],"Thin/tiny fallback")
    rows={};prior=[]
    for d in DOMAINS:
        for i in range(5):
            cid=sha(enc([d,i]));rows[cid]=dict(component_sha256=cid,domain=d,structurally_four_choice_indices=[0,1,2,3,4],native_question_count=5,
               row_index_zero_based=i,M_bytes=1000,width=512,height=384,bytes=2000,
               **{fp:sha(enc([fp,cid])) for fp in FP})
            if i==0:prior.append(cid)
    a,counts=choose(rows,prior,2);b,_=choose(dict(reversed(list(rows.items()))),prior,2)
    need(a==b and len(a)==8 and all(r["component_sha256"] not in prior for r in a),"Deterministic disjoint selection")
    return dict(status="step50a_visual_atlas_self_test_passed",synthetic_only=True,geometry=True,overview_crop_pixel_integrity_before_JPEG=True,
                conservative_fallback=True,uniform_pixel_area_matching=True,core_storage_charged=True,deterministic_disjoint_selection=True,
                model_calls=0,ocr_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","lock","media","export"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--closure-manifest");p.add_argument("--design-manifest");p.add_argument("--media-manifest")
    p.add_argument("--authorize-development-components",type=int)
    p.add_argument("--authorize-image-projections",type=int)
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(a.confirm_local_noncommercial_research and os.environ.get("HF_HUB_OFFLINE")=="1","Offline local noncommercial research confirmation")
    root=a.root.resolve();m=dependencies(root)
    if a.action=="export":return export(root,m,a.design_manifest,a.media_manifest)
    if a.action=="lock":
        need(a.closure_manifest==HP and a.authorize_development_components==N,"Exact closure and image selection authorization")
        for d in (DESIGN,MEDIA,ZIP):need(not (root/d).exists() and not (root/d).is_symlink(),"Refuse overwrite "+str(d))
        sel,d=design_data(root,m);pin=m.scout.seal(root/DESIGN,d)
        need(m.scout.read_seal(root/DESIGN,pin,set(d))==d,"Design verification")
        return dict(json.loads(d["summary.json"]),design_manifest_sha256=pin)
    need(a.authorize_image_projections==N and a.design_manifest,"Exact image-only projection authorization")
    m.scout.empty_out(root/MEDIA)
    sel,d=design_data(root,m)
    need(m.scout.read_seal(root/DESIGN,a.design_manifest,set(d))==d,"Exact Step50A selection replay")
    found,stats=source_payloads(root,m,sel);files,s=media_data(sel,found,stats,a.design_manifest)
    pin=m.scout.seal(root/MEDIA,files);need(m.scout.read_seal(root/MEDIA,pin,set(files))==files,"Media verification")
    return dict(s,media_manifest_sha256=pin)

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
