#!/usr/bin/env python3
"""Step50B: exact native binding and pre-outcome, costed OCR/spatial atlas routes.
No Ollama, VLM, verifier, training, new selection, or endpoint requests. Once per
image local Tesseract OCR on M, with durable intents, no retries, and no selection
using answers/options/verifier outcomes. All raw/derived data remain local.
"""
from __future__ import annotations
import argparse
import base64
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import zipfile
from types import SimpleNamespace as NS

BASE=Path("results/step33")
SRC=Path("experiments/step33")
BIND=BASE/"captionqa_step50b_atlas_native_binding_v1"
ROUTE=BASE/"captionqa_step50b_atlas_query_routes_v1"
ZIP=BASE/"captionqa_step50b_atlas_query_routes_v1_aggregate.zip"
A_FILE=SRC/"prepare_step50a_reusable_visual_atlas.py"
A_SHA="73259d8bb33a89c538a5847a3792e04a694923375d55a8626ae2b65ab1090fa3"
DP="804aaae9756ea0dfdf580303c5a516138dfe91ca421cfa454e3683e99964e08e"
MP="9d87bbcc87f604be18134ef57b619034d6573947357c8de1505a451b22341414"
AS="5e91fa4844b161d5b13e711e653788ce1a85985d1e656909ec60e973761fd359"
MS="26b895415bd8db604816c761d84ec91ecccdd9dfdc69dcda477d87179078c84f"
SP="2bbdc0b86bdc26e5953bc120d314dc41f718debf216eca6df28fcbefb001ae3e"
PP="76f87f9dcb62df254520bb1c58a1b2a75411bf7ca0b09325f89227dc6e4fb824"
AZIP="aad29bc2f5fc7dcc08b89146fcd1c5702cb3af6c003fccda6794d3c7c9495447"
N=36;H=4;MIN_BOUND=16
DOMAINS=("document","ecommerce","embodiedai","natural")
REGIONS=("TL","TR","BL","BR")
MIN_ROUTED=24;MIN_ROUTED_EP=12;MIN_ROUTE_DOMAINS=2;MIN_PAYLOAD_SAVING=.08
CONFIDENCE=60.;CONTAIN=.90;TIMEOUT=30.
STOP=frozenset("""
what which where when whose whom who why how does did doing done have has had this that these those there
their they them from with about into onto over under before after above below between among through
please identify describe according shown shows showing visible visually depicted display displayed
image images picture pictures photo photos photograph screenshot screen figure diagram chart document page
item items object objects product products thing things information text words word written writing
read reads reading letter letters number numbers amount value values name names color colour type
kind answer options option following correct incorrect true false yes no question says said state stated
is are was were will would could should can may might must been being being called title titled
left right upper lower top bottom corner corners quadrant quadrants side sides center centre middle
different same some many much more most least each any only one two three four five six seven eight nine ten
long short small large black white red blue green background front back place located location next near
""".split())
GLOBAL=re.compile(r"\b(?:how\s+many|in\s+total|total\s+number|overall|entire|whole|compare|both|between|difference|all\s+of)\b")
ANCHOR=re.compile(r"\b(?:corner|quadrant|of\s+(?:the\s+)?(?:image|photo(?:graph)?|picture|screen(?:shot)?|frame|page|document|diagram))\b")
QUADS={
 "TL":re.compile(r"\b(?:top|upper)[\s-]+left\b|\bleft[\s-]+(?:top|upper)\b"),
 "TR":re.compile(r"\b(?:top|upper)[\s-]+right\b|\bright[\s-]+(?:top|upper)\b"),
 "BL":re.compile(r"\b(?:bottom|lower)[\s-]+left\b|\bleft[\s-]+(?:bottom|lower)\b"),
 "BR":re.compile(r"\b(?:bottom|lower)[\s-]+right\b|\bright[\s-]+(?:bottom|lower)\b"),
}
HEADER="level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
SCOPE=dict(development_only=True,prior_step48_primary_changed=False,prior_step49_results_changed=False,
           new_sample_selection=False,model_calls=0,judge_calls=0,network_downloads=0,new_sketch_writes=0,
           old_per_item_endpoint_values_read=0,old_private_answer_key_values_decoded=0,
           endpoint_inference_authorized=False,evaluation_authorized=False,verification_authorized=False,
           training_authorized=False,calibration_authorized=False,primary_evaluated=False,
           primary_positive_evidence=False,prospective_evidence=False,method_frozen_for_new_test=False,
           independent_human_gold=False,independent_replication=False,risk_guarantee_claimed=False,
           complete_prior_exposure_certified=False,official_evaluator_reproduced=False,
           context_truncation_certified=False,runtime_fit_verified=False,
           raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
           raw_or_derived_ocr_exported=False,source_dataset_modified=False,source_local_noncommercial_research=True)

def need(x,msg):
    if not x:raise ValueError(msg)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def read_json(p):
    need(p.is_file() and not p.is_symlink(),"Missing or unsafe journal "+str(p));return json.loads(p.read_bytes())

def parent(root):
    p=root/A_FILE
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==A_SHA,"Pinned Step50A script mismatch")
    s=importlib.util.spec_from_file_location("_bamo50b_a",p);a=importlib.util.module_from_spec(s)
    sys.modules[s.name]=a;s.loader.exec_module(a)
    m=a.dependencies(root);sel,expected=a.design_data(root,m)
    d=m.scout.read_seal(root/a.DESIGN,DP,set(expected))
    need(d==expected and sha(d["summary.json"])==AS and sha(d["selection_private.json"])==SP and sha(d["protocol.json"])==PP,"Exact actual A design replay")
    names={"summary.json","index_private.json"}|{r["episode_id"]+"_"+k+".jpg" for r in sel for k in ("M","L","U",*REGIONS)}
    media=m.scout.read_seal(root/a.MEDIA,MP,names)
    need(sha(media["summary.json"])==MS,"Actual A media summary mismatch")
    ms=json.loads(media["summary.json"]);index=json.loads(media["index_private.json"])
    need(ms["status"]=="step50a_visual_atlas_media_feasibility_complete" and ms["feasible_images"]==N and ms["feasibility_gate_met"]
         and ms["selected_images_pixels_decoded"]==N and not ms["projected_QA_columns"] and ms["ocr_calls"]==ms["model_calls"]==0,
         "Actual A media gate and permissions")
    need(set(index)=={r["episode_id"] for r in sel},"Exact index coverage")
    for r in sel:
        ep=r["episode_id"];z=index[ep]
        need(z["hashes"]["M"]==r["M_sha256"] and z["feasible"] and z["domain"]==r["domain"],"Atlas identity")
        for k in ("M","L","U",*REGIONS):
            b=media[ep+"_"+k+".jpg"];need(len(b)==z["sizes"][k] and sha(b)==z["hashes"][k],"Atlas byte identity")
            im=a.decoded(b);g=z["geometry"];sz=g["canvas_size"] if k in REGIONS else g[k+"_size"]
            need(list(im.size)==sz,"Atlas decoded size identity")
    need(all(ms[k]==v for k,v in a.summarize(index).items()),"A summary accounting")
    return NS(a=a,m=m,sel=sel,media=media,index=index)

def pins():
    return dict(script_sha256=own(),source_A_script_sha256=A_SHA,source_A_design_manifest_sha256=DP,
       source_A_media_manifest_sha256=MP,source_A_selection_sha256=SP,source_A_protocol_sha256=PP,
       source_uploaded_A_zip_sha256=AZIP,source_A_media_summary_sha256=MS)

def expected_rows(x):
    return {x.m.d2.qid(r["episode_id"],t):x.m.d2.metadata(r,t) for r in x.sel for t in range(1,H+1)}

def binding_member_names(x,rows):
    return {"summary.json","binding_rows_private.json","display4_private.json","answer_keys_private.json","verifier_jobs_private.json"}|{x.m.d2.pngname(r["episode_id"]) for r in rows.values() if r["binding_status"]=="bound"}

def bind(root,x,cap):
    need(cap==N*H,"Exact 144 native slots authorization")
    m=x.m;m.scout.empty_out(root/BIND);m.scout.empty_out(root/ROUTE)
    scout,files=m.c2.source(root)
    raw=scout.read_seal(root/m.c2.FOOTER,m.c.INTAKE_PIN,m.c.INTAKE_MEMBERS)
    ts=json.loads(raw["summary.json"]);cache=json.loads(raw["cached_payloads_private.json"])
    import PIL
    pa,_=m.c2.arrow()
    need(pa.__version__==ts["pyarrow_version"]=="18.1.0" and PIL.__version__=="13.0.0"
         and ts["source_revision"]==m.c2.REV and ts["script_sha256"]==m.c.C2_SHA and
         ts["noncommercial_local_research_confirmed"] and set(files)==set(cache)==set(DOMAINS),"Pinned local source")
    rows={};disp={};keys={};jobs=[];images={};proj={}
    for d in DOMAINS:
        wanted={s["row_index_zero_based"]:s for s in x.sel if s["domain"]==d};need(len(wanted)==9,"Domain count")
        e=cache[d];p=Path(e["cache_path"]);need(p.is_absolute() and e["source_path"]==files[d]["path"],"Source identity")
        dig=m.c2.verify_payload(p,files[d]);need(all(e[k]==v for k,v in dig.items()),"Source payload digest")
        meta=m.c2.footer(p);need(all(ts["by_domain"][d].get(k)==v for k,v in meta.items()),"Footer changed")
        vv,stat=m.d2.project(m.c2,m.v,p,meta,wanted);proj[d]=stat
        for i,(vals,raw_image) in vv.items():
            s=wanted[i];ep=s["episode_id"];fp,jpg=m.d.fp(raw_image,m.renderer)
            need(set(fp)==set(m.design.FP+m.design.FP_NUM) and all(s[k]==v for k,v in fp.items())
                 and jpg==x.media[ep+"_M.jpg"],"Exact raw/RGB/M binding")
            r,v,k=m.d2.bind_episode(m.c,s,vals);rows.update(r);disp.update(v);keys.update(k)
            if v:
                png=m.v.original_png(raw_image,s);images[m.d2.pngname(ep)]=png
                jobs.extend(m.v.make_job(q,display,png) for q,display in v.items())
        print(json.dumps(dict(phase="native_binding",domain=d,locked_questions=36,
             bound_questions=sum(z["domain"]==d and z["binding_status"]=="bound" for z in rows.values()),model_calls=0)),flush=True)
    jobs.sort(key=lambda j:j["panel_id"])
    bound={q for q,r in rows.items() if r["binding_status"]=="bound"}
    need(len(rows)==N*H and set(rows)==set(expected_rows(x)) and bound==set(disp)==set(keys)=={j["panel_id"] for j in jobs},"Binding completeness")
    complete={s["episode_id"] for s in x.sel if all(m.d2.qid(s["episode_id"],t) in bound for t in range(1,H+1))}
    gate=len(complete)>=MIN_BOUND
    summary=dict(status="step50b_native_binding_complete_ocr_route_pending" if gate else "step50b_native_binding_gate_failed_stop",
      **pins(),locked_images=N,locked_questions=N*H,bound_native_questions=len(bound),complete_bound_episodes=len(complete),
      minimum_complete_bound_episodes=MIN_BOUND,binding_sample_gate_met=gate,binding_dispositions=dict(Counter(r["binding_status"] for r in rows.values())),
      by_domain={d:{"complete":sum(s["episode_id"] in complete for s in x.sel if s["domain"]==d),
                    "questions":dict(Counter(r["binding_status"] for r in rows.values() if r["domain"]==d))} for d in DOMAINS},
      projection=proj,question_text_values_converted=N*H,native_answer_values_converted=N*H,option_text_values_converted=N*H*4,
      original_verifier_PNGs=len(images),verifier_jobs_prepared=len(jobs),verifier_requests_executed=0,
      unselected_qa_values_semantically_examined=0,ocr_calls=0,**SCOPE)
    data={"summary.json":enc(summary),"binding_rows_private.json":enc(rows),"display4_private.json":enc(disp),
          "answer_keys_private.json":enc(keys),"verifier_jobs_private.json":enc(jobs),**images}
    need(set(data)==binding_member_names(x,rows),"Binding members")
    pin=m.scout.seal(root/BIND,data);need(m.scout.read_seal(root/BIND,pin,set(data))==data,"Native binding seal")
    return dict(summary,binding_manifest_sha256=pin)

def read_binding(root,x,pin):
    m=x.m;data,r=m.old.tree_reader(root/BIND,pin);s=r("summary.json");rows=r("binding_rows_private.json");d4=r("display4_private.json");jobs=r("verifier_jobs_private.json")
    # Do not parse the key member in route stages. It is merely verified as bytes.
    need(all(s[k]==v for k,v in pins().items()) and s["locked_questions"]==N*H and set(data)==binding_member_names(x,rows),"Binding identity")
    e=expected_rows(x);need(set(rows)==set(e) and all(all(rows[k][a]==b for a,b in v.items()) for k,v in e.items()),"Selected ordinal/turn binding")
    bound={k for k,v in rows.items() if v["binding_status"]=="bound"}
    need(set(d4)==bound=={j["panel_id"] for j in jobs} and len(jobs)==len(bound)==s["bound_native_questions"]==len({j["group"] for j in jobs}),"Verifier schedule coverage")
    for j in jobs:
        q=j["panel_id"];png=data[m.d2.pngname(rows[q]["episode_id"])]
        need(m.v.make_job(q,d4[q],png)==j,"Blind verifier request identity")
    complete={z["episode_id"] for z in x.sel if all(m.d2.qid(z["episode_id"],t) in bound for t in range(1,H+1))}
    need(len(complete)==s["complete_bound_episodes"] and s["binding_sample_gate_met"]==(len(complete)>=MIN_BOUND),"Complete bound gate")
    return NS(data=data,read=r,rows=rows,d4=d4,jobs=jobs,summary=s,complete=complete,key_member_sha256=sha(data["answer_keys_private.json"]))

def engine_preflight():
    exe=shutil.which("tesseract");need(exe is not None,"Local Tesseract executable not found; no OCR or installation attempted")
    p=Path(exe).resolve();need(p.is_file() and os.access(p,os.X_OK),"Unsafe OCR executable")
    def command(args):
        z=subprocess.run([str(p),*args],capture_output=True,timeout=10,check=True)
        return z.stdout.decode("utf-8",errors="strict")
    ver=command(["--version"]);langs=command(["--list-langs"])
    match=re.search(r'List of available languages in\s+"([^"]+)"\s*\(\d+\):',langs)
    need(match is not None and "eng" in langs.splitlines()[1:],"Pin locally installed English tessdata explicitly; no download")
    td=Path(match.group(1)).resolve();model=td/"eng.traineddata"
    need(model.is_file() and model.stat().st_size>0,"English traineddata not installed; stop")
    # Only hashes and version are exported, never local paths.
    return dict(executable=str(p),tessdata_dir=str(td),version=ver.splitlines()[0],
         full_version_sha256=sha(ver.encode()),binary_sha256=sha(p.read_bytes()),
         eng_traineddata_sha256=sha(model.read_bytes()),eng_traineddata_bytes=model.stat().st_size,
         language="eng",oem=1,psm=11,OMP_THREAD_LIMIT="1",timeout_seconds=TIMEOUT)

def public_engine(e):
    return {k:v for k,v in e.items() if k not in ("executable","tessdata_dir")}

def protocol():
    return dict(version="step50b_atlas_query_route_v1",
        input="Only current question string and fixed geometry, plus once-per-image Tesseract TSV words on the exact M JPEG. No options, native answer, verifier output, other turns, future question or endpoint result as selector features.",
        selector="Global/compare/count lexical guard => M. One explicit anchored quadrant and/or OCR evidence covering every exact query token hit => P. Spatial/OCR conflicts and unmatched/fragmented/multiple spatial cues => M. OCR words at confidence >=60, valid boxes, exact normalized non-stopword term matching; ASCII Latin/numeric tokens >=4 letters/alphanumeric or >=3 digits. Each matched word box must be >=90% contained in the chosen tile. If several crops contain all same word hits, choose nearest tile center to union of word boxes (fixed quadrant tie break). No learning or post-result tuning.",
        objective="Pre-verifier engineering coverage and JPEG-payload accounting, not accuracy, actual token/latency or novel method evidence.",
        stopwords=sorted(STOP),global_regex=GLOBAL.pattern,anchor_regex=ANCHOR.pattern,quadrant_regexes={k:v.pattern for k,v in QUADS.items()},
        control="M/L direct; U and fixed-image hash P and query-hash P on the exact same selected questions (otherwise M). Hash controls independent of outcomes; pixel area matched, JPEG costs may differ. Random expected JPEG shown separately, not significance or cost-matched observed latency.",
        ocr="One durable attempt per 36 locked images, English Tesseract psm11 OEM1, no additional VLM. Pin binary, full-version output hash and eng.traineddata. Timeout/failed/interrupted never retried. Interrupted without receipt has unknown cost. Local text stays private. Engine language/threshold are fixed development choices, not claimed optimal.",
        gate=dict(min_complete_bound_episodes=MIN_BOUND,min_routed_questions_complete_native=MIN_ROUTED,
                  min_distinct_routed_complete_episodes=MIN_ROUTED_EP,min_route_domains=MIN_ROUTE_DOMAINS,
                  min_estimated_JPEG_payload_saving_complete_native=MIN_PAYLOAD_SAVING,all_ocr_attempt_costs_observed=True,
                  stop_if_fail=True,replace_or_expand=False,interpretation="Predeclared development triage, no population guarantee. Pass only permits consideration of a separately authorized blind verifier."),
        authorization="No verification, endpoint, training or evaluation authorization. All 36 images remain excluded from future independent test.")

def normalized(s):
    return unicodedata.normalize("NFKC",s).casefold().replace("\u2013","-").replace("\u2014","-").replace("\u2212","-")

def terms(s):
    return {t for t in re.findall(r"[a-z0-9]+",normalized(s)) if t not in STOP and
       ((t.isdigit() and len(t)>=3) or (not t.isdigit() and len(t)>=4))}

def parse_tsv(raw,sz):
    txt=raw.decode("utf-8",errors="strict");lines=txt.splitlines()
    need(bool(lines) and lines[0].lstrip("\ufeff")==HEADER,"Unexpected OCR TSV header")
    words=[];word_rows=0
    for line in lines[1:]:
        if not line.strip():continue
        f=line.split("\t",11);need(len(f)==12,"Malformed OCR TSV row")
        if int(f[0])!=5:continue
        word_rows+=1
        x,y,w,h=map(int,f[6:10]);conf=float(f[10])
        need(math.isfinite(conf),"Nonfinite OCR confidence")
        text=f[11].strip()
        if not text or conf<CONFIDENCE or x<0 or y<0 or w<=0 or h<=0 or x+w>sz[0] or y+h>sz[1]:continue
        words.append(dict(text=text,box=[x,y,x+w,y+h],confidence=conf))
    return dict(word_rows=word_rows,words=words,retained_words=len(words))

def intent(ep,md):
    return dict(episode_id=ep,input_M_sha256=md["hashes"]["M"],input_size=md["geometry"]["M_size"],
                language="eng",oem=1,psm=11,timeout_seconds=TIMEOUT)

def invoke(engine,it,mb):
    need(sha(mb)==it["input_M_sha256"],"Exact OCR input")
    env=dict(os.environ);env["OMP_THREAD_LIMIT"]="1"
    args=[engine["executable"],"stdin","stdout","--tessdata-dir",engine["tessdata_dir"],"-l","eng","--oem","1","--psm","11","tsv"]
    a=time.perf_counter()
    try:
        z=subprocess.run(args,input=mb,capture_output=True,env=env,timeout=TIMEOUT,check=False)
        elapsed=time.perf_counter()-a
        status="generated" if z.returncode==0 else "failed_exit"
        if status=="generated":
            try:parse_tsv(z.stdout,it["input_size"])
            except (ValueError,UnicodeDecodeError,OverflowError):status="malformed_tsv"
        return dict(intent=it,status=status,returncode=z.returncode,wall_seconds=elapsed,
                    stdout_b64=base64.b64encode(z.stdout).decode("ascii"),stdout_sha256=sha(z.stdout),
                    stderr_sha256=sha(z.stderr))
    except subprocess.TimeoutExpired as e:
        b=e.stdout or b"";err=e.stderr or b""
        return dict(intent=it,status="timeout",returncode=None,wall_seconds=time.perf_counter()-a,
                    stdout_b64=base64.b64encode(b).decode("ascii"),stdout_sha256=sha(b),stderr_sha256=sha(err))
    except OSError as e:
        return dict(intent=it,status="failed_spawn",returncode=None,wall_seconds=time.perf_counter()-a,
                    stdout_b64="",stdout_sha256=sha(b""),stderr_sha256=sha(type(e).__name__.encode()))

def interrupted(it):
    return dict(intent=it,status="interrupted_without_receipt",returncode=None,wall_seconds=None,
                stdout_b64="",stdout_sha256=sha(b""),stderr_sha256=sha(b""))

def receipt_index(it,r):
    need(r["intent"]==it and r["status"] in ("generated","failed_exit","malformed_tsv","timeout","failed_spawn","interrupted_without_receipt"),"OCR receipt identity")
    b=base64.b64decode(r["stdout_b64"],validate=True);need(sha(b)==r["stdout_sha256"],"OCR output digest")
    w=r["wall_seconds"]
    need((w is None and r["status"]=="interrupted_without_receipt") or
         (type(w) in (int,float) and math.isfinite(w) and w>=0 and r["status"]!="interrupted_without_receipt"),"OCR time accounting")
    if r["status"]=="generated":
        need(r["returncode"]==0,"OCR return identity");return parse_tsv(b,it["input_size"])
    return dict(word_rows=0,retained_words=0,words=[])

def overlap(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return (w*h)/((a[2]-a[0])*(a[3]-a[1]))

def route_question(question,geometry,words):
    q=normalized(question);boxes=geometry["boxes"]
    if GLOBAL.search(q):return dict(region=None,reason="global_compare_count_guard",spatial_candidates=[],ocr_matched_words=0,ocr_candidates=[])
    spatial=[r for r in REGIONS if QUADS[r].search(q)] if ANCHOR.search(q) else []
    if len(spatial)>1:return dict(region=None,reason="multiple_spatial_cues",spatial_candidates=spatial,ocr_matched_words=0,ocr_candidates=[])
    ts=terms(q);hits=[w for w in words if ts.intersection(terms(w["text"]))]
    candidates=[k for k in REGIONS if hits and all(overlap(w["box"],boxes[k])>=CONTAIN for w in hits)]
    base=dict(spatial_candidates=spatial,ocr_matched_words=len(hits),ocr_candidates=candidates)
    if hits and not candidates:return dict(region=None,reason="fragmented_ocr_anchors",**base)
    if spatial:
        if hits and spatial[0] not in candidates:return dict(region=None,reason="spatial_ocr_conflict",**base)
        return dict(region=spatial[0],reason="spatial_ocr_agree" if hits else "explicit_spatial",**base)
    if not candidates:return dict(region=None,reason="no_reliable_anchor",**base)
    ux=(min(w["box"][0] for w in hits)+max(w["box"][2] for w in hits))/2
    uy=(min(w["box"][1] for w in hits)+max(w["box"][3] for w in hits))/2
    def dist(k):
        a=boxes[k];return ((a[0]+a[2])/2-ux)**2+((a[1]+a[3])/2-uy)**2,REGIONS.index(k)
    region=min(candidates,key=dist)
    return dict(region=region,reason="ocr_all_anchors_contained",**base)

def hashed_region(which,key):
    return REGIONS[int(sha(enc(["step50b",which,key])),16)%4]

def route_data(x,b,ix):
    out={}
    for q,r in sorted(b.rows.items()):
        ep=r["episode_id"];g=x.index[ep]["geometry"]
        if r["binding_status"]!="bound":z=dict(region=None,reason="native_unbound",spatial_candidates=[],ocr_matched_words=0,ocr_candidates=[])
        else:
            # The only display value handed to the selector is the question.
            z=route_question(b.d4[q]["question"],g,ix[ep]["words"])
        out[q]=dict(query_id=q,episode_id=ep,domain=r["domain"],**z,
                   query_hash_region=hashed_region("query_hash",q) if z["region"] else None,
                   fixed_image_hash_region=hashed_region("image_hash",ep) if z["region"] else None)
    return out

def aggregate_routes(ids,rr,x):
    rows=[rr[q] for q in ids];positive=[r for r in rows if r["region"] is not None]
    cost=dict(M=0,L=0,P_selector=0,U_same_coverage=0,P_query_hash_same_coverage=0,P_image_hash_same_coverage=0,P_random_expected_same_coverage=0.)
    for r in rows:
        sz=x.index[r["episode_id"]]["sizes"];p=r["region"];cost["M"]+=sz["M"];cost["L"]+=sz["L"]
        cost["P_selector"]+=sz[p] if p else sz["M"]
        cost["U_same_coverage"]+=sz["U"] if p else sz["M"]
        cost["P_query_hash_same_coverage"]+=sz[r["query_hash_region"]] if p else sz["M"]
        cost["P_image_hash_same_coverage"]+=sz[r["fixed_image_hash_region"]] if p else sz["M"]
        cost["P_random_expected_same_coverage"]+=sum(sz[k] for k in REGIONS)/4 if p else sz["M"]
    return dict(questions=len(rows),routed_P_questions=len(positive),fallback_M_questions=len(rows)-len(positive),
       routed_P_episodes=len({r["episode_id"] for r in positive}),
       routed_P_domains=len({r["domain"] for r in positive}),
       coverage_fraction=len(positive)/len(rows) if rows else None,
       route_reasons=dict(Counter(r["reason"] for r in rows)),
       by_domain={d:{"questions":sum(r["domain"]==d for r in rows),"routed_P":sum(r["domain"]==d for r in positive)} for d in DOMAINS},
       selected_regions=dict(Counter(r["region"] for r in positive)),
       JPEG_payload_bytes=cost,JPEG_payload_saving_fraction={k:1-v/cost["M"] if cost["M"] else None for k,v in cost.items()})

def summarize(x,b,receipt,ix,rr,bp,e):
    bound=set(b.d4);complete={q for q in bound if rr[q]["episode_id"] in b.complete}
    raw=aggregate_routes(sorted(bound),rr,x);c=aggregate_routes(sorted(complete),rr,x)
    status=Counter(r["status"] for r in receipt.values());cost_known=all(z["wall_seconds"] is not None for z in receipt.values())
    total=math.fsum(z["wall_seconds"] for z in receipt.values() if z["wall_seconds"] is not None)
    checks=dict(route_question_gate=c["routed_P_questions"]>=MIN_ROUTED,distinct_episode_gate=c["routed_P_episodes"]>=MIN_ROUTED_EP,
       distinct_domain_gate=c["routed_P_domains"]>=MIN_ROUTE_DOMAINS,
       estimated_JPEG_payload_gate=(c["JPEG_payload_saving_fraction"]["P_selector"] or 0)>=MIN_PAYLOAD_SAVING,
       complete_ocr_cost_observed=cost_known)
    gate=all(checks.values())
    return dict(status="step50b_atlas_query_routes_complete_blind_verifier_pending" if gate else "step50b_atlas_query_coverage_gate_failed_stop",
       **pins(),binding_manifest_sha256=bp,route_protocol_sha256=sha(enc(protocol())),key_member_sha256=b.key_member_sha256,
       locked_images=N,locked_questions=N*H,complete_bound_episodes=len(b.complete),bound_native_questions=len(bound),
       OCR_engine=public_engine(e),ocr_attempt_slots_consumed=len(receipt),ocr_calls=len(receipt),
       ocr_status_counts=dict(status),ocr_images_with_retained_words=sum(z["retained_words"]>0 for z in ix.values()),
       ocr_retained_word_count=sum(z["retained_words"] for z in ix.values()),
       ocr_wall_seconds_known_sum=total,ocr_wall_seconds_all_attempts=total if cost_known else None,
       ocr_wall_scope="Once-per-image subprocess duration including startup; no new OCR calls for a question. Unknown interrupted cost not imputed. Retained word text/bboxes private, additional index storage counted.",
       private_ocr_index_canonical_bytes=len(enc(ix)),option_text_values_used_by_selector=0,
       key_member_values_decoded_by_selector=0,semantic_verification_completed=False,
       all_bound_routes=raw,complete_native_episode_routes=c,
       all_locked_question_route_dispositions=dict(Counter(z["reason"] for z in rr.values())),
       coverage_gate_checks=checks,route_coverage_gate_met=gate,no_replacement=True,no_expansion_this_design=True,
       future_blind_verification_jobs_prepared=len(b.jobs) if gate else 0,
       **SCOPE)

def auth(bp,e):
    return dict(**pins(),binding_manifest_sha256=bp,authorized_local_ocr_attempt_slots=N,authorized_VLM_calls=0,
                engine_identity=e,protocol_sha256=sha(enc(protocol())))

def route_members(x):
    return {"authorization.json","summary.json","route_protocol.json","ocr_index_private.json","routes_private.json"}|{stage+"/"+r["episode_id"]+".json" for r in x.sel for stage in ("intents","receipts")}

def run(root,x,bp,resume,cap):
    need(cap==N,"Exact 36 once-per-image OCR attempt authorization")
    m=x.m;b=read_binding(root,x,bp);need(b.summary["binding_sample_gate_met"],"Native binding gate failed; no OCR")
    engine=engine_preflight();authorization=auth(bp,engine);out=root/ROUTE;guard=root/BASE/".step50b_atlas_ocr_guard"
    need(not guard.is_symlink(),"Unsafe journal guard")
    with guard.open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not out.is_symlink() and not (out/"manifest.json").exists(),"Existing seal; refuse rerun")
        if not resume:
            need(not out.exists(),"Existing route run; resume only");out.mkdir();m.a.journal(out/"authorization.json",authorization)
        else:
            need(out.is_dir() and read_json(out/"authorization.json")==authorization,"Resume engine/authorization changed")
        rec={};indexes={}
        for s in x.sel:
            ep=s["episode_id"];it=intent(ep,x.index[ep]);ip=out/"intents"/(ep+".json");rp=out/"receipts"/(ep+".json")
            if ip.exists():
                need(read_json(ip)==it,"Existing OCR intent changed")
                if not rp.exists():m.a.journal(rp,interrupted(it))
            else:
                need(not rp.exists(),"Receipt without intent");m.a.journal(ip,it)
                z=invoke(engine,it,x.media[ep+"_M.jpg"]);m.a.journal(rp,z)
            rec[ep]=read_json(rp);indexes[ep]=receipt_index(it,rec[ep])
            if len(rec)%6==0:print(json.dumps(dict(phase="ocr_index",attempt_slots_consumed=len(rec),total=N,model_calls=0)),flush=True)
        rr=route_data(x,b,indexes);s=summarize(x,b,rec,indexes,rr,bp,engine)
        for name,v in (("summary.json",s),("route_protocol.json",protocol()),("ocr_index_private.json",indexes),("routes_private.json",rr)):
            m.a.save_equal(out/name,v)
        need({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==route_members(x)
            and not any(p.is_symlink() for p in out.rglob("*")),"OCR seal member coverage")
        pin=m.a.seal(out)
        return dict(s,route_manifest_sha256=pin)

def replay_route(root,x,bp,rp):
    m=x.m;b=read_binding(root,x,bp);d,r=m.old.tree_reader(root/ROUTE,rp)
    need(set(d)==route_members(x) and r("route_protocol.json")==protocol(),"Route protocol/coverage")
    a=r("authorization.json");e=a["engine_identity"]
    need(a==auth(bp,e),"Route authorization identity")
    rec={};ix={}
    for z in x.sel:
        ep=z["episode_id"];it=intent(ep,x.index[ep])
        need(r("intents/"+ep+".json")==it,"OCR intent replay")
        rec[ep]=r("receipts/"+ep+".json");ix[ep]=receipt_index(it,rec[ep])
    rr=route_data(x,b,ix);s=summarize(x,b,rec,ix,rr,bp,e)
    need(ix==r("ocr_index_private.json") and rr==r("routes_private.json") and s==r("summary.json"),"Exact route replay")
    return b,s,rr

def export(root,x,bp,rp):
    b,s,rr=replay_route(root,x,bp,rp)
    files={"binding_summary.json":enc(b.summary),"route_summary.json":enc(s),"route_protocol.json":enc(protocol()),
       "provenance.json":enc(dict(**pins(),binding_manifest_sha256=bp,route_manifest_sha256=rp))}
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    target=root/ZIP;need(not target.exists() and not target.is_symlink(),"Refuse overwrite")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):z.writestr(k,v)
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(k)==v for k,v in files.items()),"Aggregate ZIP seal")
    return dict(status="step50b_atlas_query_routes_aggregate_export_complete",path=str(ZIP),
                archive_sha256=sha(target.read_bytes()),aggregate_manifest_sha256=sha(files["manifest.json"]),
                binding_manifest_sha256=bp,route_manifest_sha256=rp,model_calls=0,new_ocr_calls=0)

def self_test():
    g=dict(boxes={"TL":[0,0,288,288],"TR":[224,0,512,288],"BL":[0,224,288,512],"BR":[224,224,512,512]})
    words=[dict(text="INVOICE",box=[20,30,80,50],confidence=90),dict(text="TOTAL",box=[400,400,440,420],confidence=90),
           dict(text="ALPHA",box=[20,350,80,370],confidence=90),dict(text="ALPHA",box=[400,350,450,370],confidence=90)]
    need(route_question("What appears in the top-right corner of the image?",g,words)["region"]=="TR","Spatial cue")
    need(route_question("What is printed beside INVOICE?",g,words)["region"]=="TL","OCR anchor")
    need(route_question("What does ALPHA say?",g,words)["region"] is None,"Fragmented anchor fallback")
    need(route_question("What appears in the top-right corner of the image beside INVOICE?",g,words)["reason"]=="spatial_ocr_conflict","Conflict fallback")
    need(route_question("How many INVOICE entries are there?",g,words)["region"] is None,"Global guard")
    need(route_question("What is the color of the object?",g,words)["region"] is None,"Absent anchor")
    need(route_question("What is at the top-left corner and bottom-right corner?",g,words)["region"] is None,"Multiple cues")
    need(route_question("What is printed beside invoice?",g,words)==route_question("What is printed beside INVOICE?",g,words),"Normalization")
    raw=(HEADER+"\n5\t1\t1\t1\t1\t1\t20\t30\t60\t20\t95\tINVOICE\n"+
         "5\t1\t1\t1\t1\t2\t50\t50\t10\t10\t30\tbad\n").encode()
    p=parse_tsv(raw,[512,512]);need(p["word_rows"]==2 and p["retained_words"]==1,"TSV confidence filter")
    it=dict(episode_id="A001",input_size=[512,512])
    r=dict(intent=it,status="generated",returncode=0,wall_seconds=1.,stdout_b64=base64.b64encode(raw).decode(),stdout_sha256=sha(raw))
    need(receipt_index(it,r)==p and receipt_index(it,interrupted(it))["words"]==[],"Receipt and interrupted guard")
    # Simulated route protocol sees questions and OCR only; changing options does not affect routes.
    x=NS(index={"A001":dict(geometry=g,sizes=dict(M=100,L=10,U=48,TL=40,TR=41,BL=42,BR=43))})
    b=NS(rows={"A001_Q1":dict(episode_id="A001",domain="document",binding_status="bound")},
         d4={"A001_Q1":dict(question="What is printed beside INVOICE?",options=dict(A="answer",B="other"))})
    z=route_data(x,b,{"A001":{"words":words}});b.d4["A001_Q1"]["options"]={"A":"unrelated"}
    need(route_data(x,b,{"A001":{"words":words}})==z,"Option isolation")
    a=aggregate_routes(["A001_Q1"],z,x)
    need(a["JPEG_payload_bytes"]["P_selector"]==40 and a["JPEG_payload_bytes"]["U_same_coverage"]==48 and a["routed_P_questions"]==1,"Same-coverage controls")
    return dict(status="step50b_atlas_query_route_self_test_passed",synthetic_only=True,explicit_spatial_route=True,OCR_word_containment=True,
       conflict_fragmented_global_fallback=True,option_isolation=True,matched_coverage_controls=True,
       durable_interrupted_receipt_no_ocr=True,model_calls=0,ocr_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","preflight","bind","route","resume-route","export"))
    p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--media-manifest");p.add_argument("--binding-manifest");p.add_argument("--route-manifest")
    p.add_argument("--authorize-native-questions",type=int);p.add_argument("--authorize-ocr-attempts",type=int)
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    if a.action=="self-test":return self_test()
    need(os.environ.get("HF_HUB_OFFLINE")=="1" and a.confirm_local_noncommercial_research,"Offline local noncommercial research confirmation")
    if a.action=="preflight":return dict(status="step50b_local_ocr_preflight_passed",engine=public_engine(engine_preflight()),ocr_calls=0,model_calls=0)
    need(a.media_manifest==MP,"Exact Step50A media manifest required")
    if a.action!="bind":need(a.authorize_native_questions in (None,0),"Unexpected new native projection")
    if a.action not in ("route","resume-route"):need(a.authorize_ocr_attempts in (None,0),"Unexpected OCR authorization")
    root=a.root.resolve();x=parent(root)
    if a.action=="bind":return bind(root,x,a.authorize_native_questions)
    if a.action=="export":return export(root,x,a.binding_manifest,a.route_manifest)
    return run(root,x,a.binding_manifest,a.action=="resume-route",a.authorize_ocr_attempts)

if __name__=="__main__":
    os.umask(0o077)
    print(json.dumps(main(),indent=2,ensure_ascii=False,allow_nan=False),flush=True)
