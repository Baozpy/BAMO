#!/usr/bin/env python3
"""Step52B.2B: private LOCAL blinded two-human label-quality pilot.
60 fixed images, 4 original structurally valid questions per image. No inference,
no source rewriting, no uploads, no calibration/test allocation.
Review pages contain licensed source media/QA: do not upload or redistribute.
"""
import argparse,base64,collections,hashlib,io,json,math,os,random,struct,sys,tempfile,unicodedata,warnings,zipfile
from pathlib import Path,PurePosixPath

BASE=Path("results/step33")
SOURCE=BASE/"seed_bench2plus_step52b0d_metadata_source_v1"
MEDIA=BASE/"seed_bench2plus_step52b1a_media_screen_v1"
INTAKE=BASE/"seed_bench2plus_step52b1a_media_intake_v1"
HISTORY=BASE/"bamo_step52b1b_recoverable_history_dhash_v1"
TELEMETRY=BASE/"bamo_step52b2a_synthetic_confidence_run_v1"
OUT=BASE/"bamo_step52b2b_seed_human_quality_lock_v1"
COLLECT=BASE/"bamo_step52b2b_seed_human_quality_collect_v1"
PINS={SOURCE:"e20dcae2461d845b319f7d7116dc4fef3431655de726c25ac2f117535ef181f7",
      MEDIA:"5c083ef9700b45e2b4002d58df507ffc39f8292b1468aa91c7d0b6928dc801d3",
      INTAKE:"6b60c03648cfcbd91e4d102b7912eb93e3904d7cdc7cf095997becc7623ddd84",
      HISTORY:"e7fe439a146f4bdf6cad32ef8f2f04ce60345e1297850b54242b28171dc2329e",
      TELEMETRY:"788c3c50f77ea9e50ce42e575d204211978cb6a07fab0f74b690b90421caf7ad"}
MEDIA_SHA="a536b33da4f9b027c8aaaa2ab82499b036c7fee3f5165f00d818dcf4d5b75c2e"
MEDIA_BYTES=217497637
REV="e8d1c82117180837f921604d827ad148efa63999"
DOMAINS=("chart","map","web");COUNTS={"chart":155,"map":146,"web":122}
PER=20;H=4;N=60;Q=240;LABELS=("A","B","C","D")
DECISIONS=LABELS+("ambiguous","neither","unverifiable")
SALT="BAMO-Step52B.2B-quality-pilot-v1-2026-12-21"
MAX_PIXELS=20_000_000;MAX_MEMBER=32*1024**2;MAX_HTML=512*1024**2
FLAGS=dict(model_calls=0,judge_calls=0,endpoint_model_calls=0,network_requests=0,network_downloads=0,
           prior_endpoint_values_read=0,new_sketch_writes=0,original_results_changed=False,original_labels_changed=False,
           source_dataset_modified=False,raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
           source_license_certified=False,complete_prior_exposure_certified=False,historical_independence_certified=False,
           pretraining_exposure_certified=False,independent_human_gold_certified=False,samples_assigned_to_calibration=0,
           samples_assigned_to_test=0,large_sample_collection_authorized=False,endpoint_inference_authorized=False,
           calibration_authorized=False,evaluation_authorized=False,prospective_evidence=False,
           primary_evaluated=False,primary_positive_evidence=False,risk_guarantee_claimed=False)
def need(v,s):
    if not v:raise ValueError(s)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def dec(x):return json.loads(x)
def sha(x):return hashlib.sha256(x).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def pr(x):print(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing/link member: "+p.name)
    return p.read_bytes()
def put(p,b):
    with p.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
def seal(d,files):
    d.parent.mkdir(parents=True,exist_ok=True);d.mkdir(mode=0o700)
    for k,v in files.items():put(d/k,v)
    b=enc({k:sha(v) for k,v in files.items()});put(d/"manifest.json",b);return sha(b)
def verify(d,pin):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed receipt: "+d.name)
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest mismatch: "+d.name)
    m=dec(b);need(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir()}-{"manifest.json"},"Seal coverage mismatch: "+d.name)
    out={}
    for k,h in m.items():
        need(Path(k).name==k and k not in (".",".."),"Unsafe member")
        b=read(d/k);need(sha(b)==h,"Member hash mismatch: "+k);out[k]=b
    return out
def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()
def protocol():
    return dict(stage="Step52B.2B",source_revision=REV,upstream_manifest_sha256={str(k):v for k,v in PINS.items()},
                scope="Development-only source-label quality pilot; not endpoint accuracy, prospective test, risk guarantee, or independent replication.",
                domain_frame_counts=COUNTS,episodes_per_domain=PER,H=H,episodes=N,questions=Q,
                selection_rule="Hash order within each known-screened source domain; fixed salt; first 20 images and first four structurally valid native questions by separate hash. No semantic prefilter, answer balancing, outcome reading, replacements or expansion.",
                salt=SALT,review_rule="Two independently completed human-only reviews on exact same 240 original questions, in independently hashed episode orders. Original choices preserved; no native keys or model answers displayed. Choose A/B/C/D/ambiguous/neither/unverifiable; concise visual evidence required, including uncertainty. Self-attested humans, not independently authenticated.",
                quarantine_rule="Every selected image, exact component and its raw/RGB/M/dHash fingerprints permanently development-exposed. All selected images excluded from future calibration and test even if rejected, not reviewed or abandoned. Later screens must consume this lock.",
                decision_rule="Descriptive pilot: report each review, concordance, both match native, same alternative, ambiguity, full four-question concordance with native by domain. No adjudication or native key correction, no source-certified pass based on this pilot. A large-sample acquisition gate requires a separately locked protocol and source/rights review.",
                display_rule="Original-size EXIF-transposed RGB PNG; no resizing or inference. Local HTML only, keys separated. Do not upload review pages, source media, QA, or individual responses; upload aggregate only.",
                **FLAGS)
def norm(x):return " ".join(unicodedata.normalize("NFKC",x).casefold().split()) if isinstance(x,str) else ""
def domain(x):return {"chart":"chart","charts":"chart","map":"map","maps":"map","web":"web","webs":"web"}.get(norm(x))
def row_id(x):
    if isinstance(x,str) and x.strip():return x
    if type(x) is int and x>=0:return str(x)
    return None
def valid_questions(doc):
    rows=doc["questions"] if isinstance(doc,dict) else doc
    need(isinstance(rows,list) and all(isinstance(r,dict) for r in rows),"Unexpected annotation")
    ids=collections.Counter(row_id(r.get("question_id")) for r in rows)
    domains=collections.defaultdict(set);qtexts=collections.Counter()
    for r in rows:
        im=r.get("data_id");d=domain(r.get("question_image_type"));q=norm(r.get("question"))
        if isinstance(im,str) and im.strip():
            domains[im].add(d)
            if q:qtexts[(im,q)]+=1
    out=collections.defaultdict(list)
    for r in rows:
        d=domain(r.get("question_image_type"));im=r.get("data_id");q=norm(r.get("question"));qid=row_id(r.get("question_id"))
        low=["choice_"+x for x in "abcd"];upper=["choice_"+x for x in "ABCD"]
        choices=None
        if all(k in r for k in low) and not any(k in r for k in upper):choices=[r[k] for k in low]
        elif all(k in r for k in upper) and not any(k in r for k in low):choices=[r[k] for k in upper]
        if d is None or not isinstance(im,str) or not im.strip() or domains[im]!={d}:continue
        if any(x in norm(r.get("data_type")) for x in ("multiple image","interleaved","video","image generation")):continue
        if qid is None or ids[qid]!=1 or not q or qtexts[(im,q)]!=1:continue
        if choices is None or any(not norm(x) for x in choices) or len(set(map(norm,choices)))!=4:continue
        if not isinstance(r.get("answer"),str) or r["answer"] not in LABELS:continue
        out[im].append(dict(native_question_id=qid,question=r["question"],choices=choices,native_key=r["answer"]))
    return out,len(rows)
def rank(kind,*vals):return sha(enc([SALT,kind,*vals]))
def select(records,details,groups,per):
    pool={d:[] for d in DOMAINS}
    for im,r in records.items():
        need(len(groups.get(im,[]))==r["structural_questions"],"Per-image structural replay mismatch")
        if r["structural_questions"]<H or r["disposition"]!="exact_screen_singleton":continue
        e=details[im]
        if r["within_source_near_flag"] or e["supplement_exact_component_hit"] or e["recoverable_history_dhash_flag"]:continue
        pool[r["domain"]].append(im)
    result=[]
    for d in DOMAINS:
        need(len(pool[d])>=per,"Insufficient fixed pilot pool")
        for im in sorted(pool[d],key=lambda x:rank("image",d,x))[:per]:
            rows=sorted(groups[im],key=lambda x:rank("question",im,x["native_question_id"]))[:H]
            eid=rank("episode-id",im)[:24]
            qq=[{**x,"id":rank("review-question-id",im,x["native_question_id"])[:24]} for x in rows]
            result.append(dict(episode_id=eid,domain=d,source_image_id=im,archive_member=records[im]["archive_member"],
                               fingerprints=records[im]["fingerprints"],dhash64=records[im]["dhash64"],
                               exact_component_sha256=records[im]["exact_component_sha256"],questions=qq))
    need(len({r["episode_id"] for r in result})==len(result) and len({q["id"] for r in result for q in r["questions"]})==len(result)*H,
         "Opaque identity collision")
    return result,{d:len(x) for d,x in pool.items()}
def parents():
    src,med,hin,intake,tel=[verify(p,PINS[p]) for p in (SOURCE,MEDIA,HISTORY,INTAKE,TELEMETRY)]
    ts=dec(tel["summary.json"]);need(ts["status"]=="step52b2a_synthetic_confidence_run_complete" and
        ts["charged_synthetic_attempts"]==6 and ts["complete_four_label_score_count"]==4 and
        ts["real_endpoint_model_calls"]==0,"Synthetic capability receipt drift")
    hs=dec(hin["summary.json"]);need(hs["overall"]["conservative_H4_without_recovered_history_dhash_flag"]==423 and
        hs["historical_independence_certified"] is False,"Historical screen drift")
    ss=dec(src["summary.json"]);need(ss["source_revision"]==REV,"Native source revision drift")
    ms=dec(med["summary.json"]);need(ms["archive_identity"]=={"bytes":MEDIA_BYTES,"sha256":MEDIA_SHA} and
        ms["intake_manifest_sha256"]==PINS[INTAKE],"Media identity drift")
    c=dec(intake["cache_receipt_private.json"])
    need(c["bytes"]==MEDIA_BYTES and c["sha256"]==MEDIA_SHA,"Archive receipt mismatch")
    path=Path(c["cache_path"])
    need(path.is_file() and path.stat().st_size==MEDIA_BYTES and file_sha(path)==MEDIA_SHA,"Cached source archive missing or changed; no fetching")
    records=dec(med["image_dispositions_private.json"]);details=dec(hin["seed_screen_private.json"])
    groups,n=valid_questions(dec(src["annotations_private.json"]))
    need(n==2277 and sum(map(len,groups.values()))==2271 and len(records)==554,"Structural counts changed")
    need(set(groups)<=set(records),"Question/media join mismatch")
    chosen,counts=select(records,details,groups,PER)
    need(counts==COUNTS and len(chosen)==N and sum(len(x["questions"]) for x in chosen)==Q,"Fixed cohort mismatch")
    return chosen,path,n
def media_png(z,e):
    from PIL import Image,ImageOps
    member=e["archive_member"];p=PurePosixPath(member)
    need(p.as_posix()==member and not p.is_absolute() and ".." not in p.parts,"Unsafe archive path")
    matches=[i for i in z.infolist() if i.filename==member]
    need(len(matches)==1,"Missing/nonunique native image")
    info=matches[0];f=e["fingerprints"]
    need(info.file_size==f["bytes"] and 0<info.file_size<=MAX_MEMBER,"Unexpected image byte length")
    with z.open(info) as fp:raw=fp.read(MAX_MEMBER+1)
    need(len(raw)==f["bytes"] and sha(raw)==f["raw_sha256"],"Source image drift")
    with warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as im:
            need(getattr(im,"n_frames",1)==1 and im.width*im.height<=MAX_PIXELS,"Unexpected source image dimensions")
            rgb=ImageOps.exif_transpose(im).convert("RGB");w,h=rgb.size
            need((w,h)==(f["width"],f["height"]) and sha(b"RGBv1\0"+struct.pack(">QQ",w,h)+rgb.tobytes())==f["rgb_sha256"],"RGB drift")
            buf=io.BytesIO();rgb.save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"),w,h

HTML=r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BAMO blind source-quality review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f8fa;color:#202933;font:16px system-ui,sans-serif}
header{position:sticky;top:0;background:#fff;padding:14px 24px;border-bottom:1px solid #d9e0e6;z-index:2}
main{max-width:1280px;margin:auto;padding:24px}h1{font-size:21px;margin:0 0 10px}h2{font-size:18px}
button,input,textarea,select{font:inherit}button{padding:9px 13px;border:1px solid #bac5d0;border-radius:6px;background:white;cursor:pointer}
button.primary{background:#12466a;color:white;border-color:#12466a}button:disabled{opacity:.45;cursor:default}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}progress{width:160px}.panel{padding:18px;background:#fff;border:1px solid #d9e0e6;border-radius:8px;margin:0 0 16px}
#imagebox{overflow:auto;border:1px solid #d9e0e6;max-height:66vh;background:white;padding:8px}
#imagebox img{display:block;margin:auto;max-width:100%;height:auto}.question{border-top:1px solid #dde3e9;padding:16px 0}
.choice{display:block;padding:6px 4px;white-space:pre-wrap}textarea{display:block;width:100%;min-height:58px;padding:8px;border:1px solid #b9c6d1;border-radius:5px}#who{padding:8px;max-width:100%}
small{color:#586779}label{cursor:pointer}.warning{background:#fff6e6;padding:12px;border-radius:6px}#jump{max-width:200px}
</style></head><body><header><h1>Independent visual label review / 独立视觉标签质检</h1>
<div class="bar"><strong id="role"></strong><progress id="progress"></progress><span id="counter"></span>
<button id="back">Previous</button><button id="next">Next</button><select id="jump"></select>
<button id="save">Save draft JSON</button><button id="finish" class="primary">Export completed review</button>
<label>Resume draft <input id="restore" type="file" accept=".json" style="max-width:180px"></label></div></header>
<main><div class="panel"><p class="warning"><strong>Local only.</strong> Do not upload, share or redistribute the page, images, questions or individual decisions. Use only the image shown. No AI, web searches, dataset answer keys, consultation with the other reviewer, or guessing. If insufficient, select ambiguous, neither, or unverifiable as appropriate. All native choices are unchanged; labels are not disclosed. / 仅依据当前原图独立作答；不要查标准答案、使用 AI 或与另一位评审讨论；无法判断时标明不确定。请及时保存草稿。</p>
<label>Reviewer pseudonym / 独立评审代号: <input id="who" maxlength="80" autocomplete="off"></label>
<p><label><input type="checkbox" id="attest"> I am a human reviewer, used no AI assistance or native answer key, did not see the other review, and completed my decisions independently. / 本人独立人工审阅，未使用 AI、标准答案或另一评审结果。</label></p></div>
<div class="panel"><div class="bar"><h2 id="epi"></h2><button id="zoom">Actual pixel size / 原始像素</button><small id="dims"></small></div>
<div id="imagebox"><img id="image" alt="Original-resolution evidence"></div></div>
<div class="panel" id="questions"></div>
<p><button id="previous2">Previous</button> <button id="next2">Next</button></p></main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const P=JSON.parse(document.getElementById("payload").textContent), $=id=>document.getElementById(id);
const choices=["A","B","C","D","ambiguous","neither","unverifiable"], state={};let index=0,actual=false;
const questionIds=new Set(P.episodes.flatMap(e=>e.questions.map(q=>q.id)));
function count(){return Object.values(state).filter(x=>choices.includes(x.decision)&&x.evidence.trim().length>0).length}
function update(){ $("progress").max=questionIds.size;$("progress").value=count();$("counter").textContent=count()+" / "+questionIds.size+" completed";$("finish").disabled=count()!==questionIds.size; }
function node(tag,txt){const n=document.createElement(tag);if(txt!==undefined)n.textContent=txt;return n}
function draw(){const e=P.episodes[index];$("epi").textContent="Episode "+(index+1)+" / "+P.episodes.length;$("dims").textContent=e.width+" × "+e.height;$("image").src="data:image/png;base64,"+e.png;
$("image").style.maxWidth=actual?"none":"100%";$("imagebox").scrollTop=0;$("jump").value=index;$("back").disabled=$("previous2").disabled=index===0;$("next").disabled=$("next2").disabled=index===P.episodes.length-1;
const box=$("questions");box.replaceChildren();e.questions.forEach((q,i)=>{
  if(!state[q.id])state[q.id]={decision:"",evidence:""};
  const div=node("div");div.className="question";div.append(node("h2",(i+1)+". "+q.question));
  choices.forEach((k,j)=>{const label=node("label");label.className="choice";const radio=node("input");radio.type="radio";radio.name=q.id;radio.value=k;radio.checked=state[q.id].decision===k;radio.onchange=()=>{state[q.id].decision=k;update()};label.append(radio,document.createTextNode(" "+k+(j<4?": "+q.choices[j]:k==="ambiguous"?" — multiple plausible or unclear":k==="neither"?" — no correct choice":" — image/evidence inaccessible or insufficient")));div.append(label)});
  const t=node("textarea");t.placeholder="Brief visual evidence or reason for uncertainty / 简明视觉依据或不确定原因";t.maxLength=2000;t.value=state[q.id].evidence;t.oninput=()=>{state[q.id].evidence=t.value;update()};div.append(t);box.append(div);
});update()}
function move(i){index=Math.max(0,Math.min(P.episodes.length-1,i));draw();window.scrollTo({top:0,behavior:"instant"})}
function save(finished){if(finished && (count()!==questionIds.size||!$("who").value.trim()||!$("attest").checked)){alert("Complete all decisions and evidence, give a reviewer pseudonym, and attest independence.");return}
const value={schema:"step52b2b-human-review-v1",role:P.role,packet_sha256:P.packet_sha256,
reviewer_pseudonym:$("who").value.trim(),independent_human_attestation:$("attest").checked,complete:finished,responses:state};
const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}));const a=node("a");a.href=url;a.download="step52b2b_"+P.role+(finished?"_review.json":"_draft.json");a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$("role").textContent="Review "+P.role;
P.episodes.forEach((e,i)=>{const o=node("option","Episode "+(i+1));o.value=i;$("jump").append(o)});
$("jump").onchange=()=>move(Number($("jump").value));$("back").onclick=$("previous2").onclick=()=>move(index-1);$("next").onclick=$("next2").onclick=()=>move(index+1);
$("zoom").onclick=()=>{actual=!actual;$("image").style.maxWidth=actual?"none":"100%";$("zoom").textContent=actual?"Fit width / 适合宽度":"Actual pixel size / 原始像素"};
$("save").onclick=()=>save(false);$("finish").onclick=()=>save(true);
$("restore").onchange=async()=>{try{const x=JSON.parse(await $("restore").files[0].text());if(x.schema!=="step52b2b-human-review-v1"||x.role!==P.role||x.packet_sha256!==P.packet_sha256||!x.responses||typeof x.responses!=="object")throw Error("Wrong packet");
for(const [k,v] of Object.entries(x.responses)){if(!questionIds.has(k)||!v||(!choices.includes(v.decision)&&v.decision!=="")||typeof v.evidence!=="string"||v.evidence.length>2000)throw Error("Invalid item")}
Object.keys(state).forEach(k=>delete state[k]);Object.assign(state,x.responses);$("who").value=x.reviewer_pseudonym||"";$("attest").checked=x.independent_human_attestation===true;move(0)}catch(e){alert("Cannot restore: "+e.message)}};
window.addEventListener("beforeunload",e=>{if(count()){e.preventDefault();e.returnValue=""}});draw();
</script></body></html>"""
def make_packet(chosen,images,role):
    # Opaque IDs, original question strings/options. Never expose native IDs or keys.
    eps=[]
    for e in sorted(chosen,key=lambda x:rank("review-order",role,x["episode_id"])):
        b,w,h=images[e["episode_id"]]
        eps.append(dict(episode_id=e["episode_id"],width=w,height=h,png=b,
                        questions=[{k:q[k] for k in ("id","question","choices")} for q in e["questions"]]))
    payload=dict(role=role,episodes=eps)
    pin=sha(enc(payload));payload["packet_sha256"]=pin
    # Escape all less-than characters so annotation text cannot end the JSON script element.
    j=enc(payload).decode().replace("<","\\u003c").replace("\u2028","\\u2028").replace("\u2029","\\u2029")
    html=HTML.replace("__PAYLOAD__",j).encode()
    need(len(html)<=MAX_HTML,"Local review page byte budget exceeded")
    return html,pin
def lock(auth):
    need(auth==N,"Exact 60 episode authorization required")
    need(not OUT.exists(),"Lock already exists; no reselection")
    chosen,path,n=parents()
    import PIL
    need(PIL.__version__=="13.0.0","Pillow differs from media screen")
    images={}
    with zipfile.ZipFile(path) as z:
        for i,e in enumerate(chosen,1):
            images[e["episode_id"]]=media_png(z,e)
            if i%10==0:pr(dict(phase="local_review_projection",images=i,model_calls=0))
    pages={};pins={}
    for role in ("R1","R2"):
        pages[role],pins[role]=make_packet(chosen,images,role)
    p=protocol()
    selection=[{k:v for k,v in e.items() if k!="questions"}|{"question_ids":[q["id"] for q in e["questions"]]} for e in chosen]
    quarantine=[{k:e[k] for k in ("episode_id","domain","source_image_id","fingerprints","dhash64","exact_component_sha256")} for e in chosen]
    keys={q["id"]:dict(episode_id=e["episode_id"],domain=e["domain"],native_key=q["native_key"],native_question_id=q["native_question_id"]) for e in chosen for q in e["questions"]}
    s=dict(status="step52b2b_human_quality_pilot_locked_two_blind_reviews_pending",script_sha256=own(),
           protocol_sha256=sha(enc(p)),candidate_pool=COUNTS,selected_episodes=N,selected_questions=Q,
           selected_by_domain={d:PER for d in DOMAINS},excluded_from_future_calibration_and_test=N,
           known_screened_unselected_capacity={d:COUNTS[d]-PER for d in DOMAINS},
           source_native_annotation_rows_structurally_parsed=n,native_key_values_in_local_private_key_file=Q,
           packet_sha256_by_role=pins,local_review_page_bytes={k:len(v) for k,v in pages.items()},
           local_only_review_artifacts=True,reviewer_identity_self_attested_only=True,
           human_review_completed=False,no_replacement=True,**FLAGS)
    files={k:enc(v) for k,v in {"summary.json":s,"protocol.json":p,"selection_private.json":selection,
          "quarantine_private.json":quarantine,"native_keys_private.json":keys}.items()}
    files.update({"review_R1_LOCAL_ONLY.html":pages["R1"],"review_R2_LOCAL_ONLY.html":pages["R2"]})
    pin=seal(OUT,files)
    pr({**s,"pilot_lock_manifest_sha256":pin,"local_review_directory":str(OUT)})
def lock_read(pin):
    b=verify(OUT,pin);s=dec(b["summary.json"])
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(enc(protocol())) and dec(b["protocol.json"])==protocol(),"Pilot protocol drift")
    sel=dec(b["selection_private.json"]);expected={q for e in sel for q in e["question_ids"]}
    need(len(sel)==N and len(expected)==Q,"Selection coverage mismatch")
    return b,s,expected
def parse_review(path,role,packet,expected):
    # No key access is necessary for validation.
    need(path.stat().st_size<=4*1024**2,"Review JSON too large")
    x=dec(read(path))
    need(x["schema"]=="step52b2b-human-review-v1" and x["role"]==role and x["packet_sha256"]==packet,"Wrong reviewer packet")
    need(x["complete"] is True and x["independent_human_attestation"] is True,"Review incomplete or missing human independence attestation")
    who=x["reviewer_pseudonym"]
    need(isinstance(who,str) and who.strip()==who and 0<len(who)<=80,"Missing reviewer pseudonym")
    r=x["responses"];need(isinstance(r,dict) and set(r)==expected,"Missing or unexpected question IDs")
    for item in r.values():
        need(isinstance(item,dict) and set(item)=={"decision","evidence"} and item["decision"] in DECISIONS
             and isinstance(item["evidence"],str) and 0<len(item["evidence"].strip())<=2000 and len(item["evidence"])<=2000,
             "Invalid decision or missing evidence")
    return x
def validate(pin,role,path):
    _,s,ids=lock_read(pin)
    parse_review(path,role,s["packet_sha256_by_role"][role],ids)
    pr(dict(status="step52b2b_review_structure_validated_keys_not_scored",role=role,questions=len(ids),
            review_sha256=file_sha(path),reviewer_independence_self_attested=True,**FLAGS))
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    a=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,a-h),min(1.,a+h)]
def metrics(keys,r1,r2):
    def scope(d):
        qids=[q for q,k in keys.items() if d is None or k["domain"]==d];episodes=collections.defaultdict(list)
        n=len(qids);c=collections.Counter()
        for q in qids:
            a=r1[q]["decision"];b=r2[q]["decision"];key=keys[q]["native_key"]
            c["R1_matches_native"]+=a==key;c["R2_matches_native"]+=b==key
            c["exact_decision_agreement"]+=a==b
            c["both_match_native"]+=a==b==key
            c["both_same_alternative_letter"]+=a==b and a in LABELS and a!=key
            c["at_least_one_nonletter"]+=a not in LABELS or b not in LABELS
            episodes[keys[q]["episode_id"]].append(a==b==key)
        c["episodes_all_four_both_match_native"]=sum(len(v)==H and all(v) for v in episodes.values())
        ep=len(episodes)
        return dict(questions=n,episodes=ep,**c,
                    R1_decisions={k:sum(r1[q]["decision"]==k for q in qids) for k in DECISIONS},
                    R2_decisions={k:sum(r2[q]["decision"]==k for q in qids) for k in DECISIONS},
                    fully_supported_episode_fraction=c["episodes_all_four_both_match_native"]/ep if ep else None,
                    approximate_episode_wilson_95=wilson(c["episodes_all_four_both_match_native"],ep) if d is not None else None)
    return {"overall_equal_domain_sample":scope(None),"by_domain":{d:scope(d) for d in DOMAINS}}
def collect(pin,r1p,r2p):
    need(not COLLECT.exists(),"Already collected; no overwrite")
    b,s,ids=lock_read(pin)
    x=parse_review(r1p,"R1",s["packet_sha256_by_role"]["R1"],ids)
    y=parse_review(r2p,"R2",s["packet_sha256_by_role"]["R2"],ids)
    need(norm(x["reviewer_pseudonym"])!=norm(y["reviewer_pseudonym"]),"Distinct reviewer pseudonyms required")
    keys=dec(b["native_keys_private.json"]);need(set(keys)==ids,"Private key binding mismatch")
    a=metrics(keys,x["responses"],y["responses"])
    p=protocol()
    summary=dict(status="step52b2b_dual_human_label_quality_pilot_complete_development_only",script_sha256=own(),
                 protocol_sha256=sha(enc(p)),pilot_lock_manifest_sha256=pin,review_count=2,review_decisions=Q*2,
                 human_provenance="two self-attested independent human reviewers; identity and claims not independently authenticated",
                 quality_scope="Equal-domain development sample, no extrapolation to other sources. Per-domain Wilson intervals are approximate episode-level diagnostics, not pooled or question-IID inference.",
                 results=a,excluded_from_future_calibration_and_test=N,human_review_completed=True,
                 source_quality_gate_passed=False,source_quality_gate_evaluated=False,no_native_key_correction=True,**FLAGS)
    outpin=seal(COLLECT,{"summary.json":enc(summary),"protocol.json":enc(p),
                         "R1_review_private.json":enc(x),"R2_review_private.json":enc(y)})
    pr({**summary,"pilot_collect_manifest_sha256":outpin})
def export(pin):
    b=verify(COLLECT,pin);s=dec(b["summary.json"])
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(b["protocol.json"])
         and all(s[k]==v for k,v in FLAGS.items()),"Collect protocol mismatch")
    parts={"summary.json":enc({**s,"pilot_collect_manifest_sha256":pin}),"protocol.json":b["protocol.json"]}
    parts["manifest.json"]=enc({k:sha(v) for k,v in parts.items()})
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in parts.items():z.writestr(k,v)
    data=mem.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:need(z.testzip() is None and set(z.namelist())==set(parts),"Aggregate ZIP guard")
    path=Path(str(COLLECT)+"_aggregate.zip");put(path,data)
    pr(dict(status="step52b2b_aggregate_export_complete",path=str(path),archive_sha256=sha(data),
            aggregate_manifest_sha256=sha(parts["manifest.json"]),pilot_collect_manifest_sha256=pin,model_calls=0))
def self_test():
    rows=[];rec={};det={}
    for i,d in enumerate(DOMAINS):
        im=d+"/synthetic.png"
        for j in range(5):
            rows.append(dict(data_id=im,question_image_type=d,question_id=i*10+j,question=f"Synthetic question {j} </script>",choice_a="one",choice_b="two",choice_c="three",choice_d="four",answer="A"))
        rec[im]=dict(domain=d,structural_questions=5,disposition="exact_screen_singleton",within_source_near_flag=False,
                     archive_member=im,fingerprints={},dhash64="0"*16,exact_component_sha256=rank("component",im))
        det[im]=dict(supplement_exact_component_hit=False,recoverable_history_dhash_flag=False)
    g,n=valid_questions(rows);ch,c=select(rec,det,g,1)
    need(n==15 and len(ch)==3 and c=={d:1 for d in DOMAINS},"Synthetic selection")
    html,pin=make_packet(ch,{e["episode_id"]:("AA==",1,1) for e in ch},"R1")
    need(b"native_key" not in html and b"native_question_id" not in html and b"\\u003c/script>" in html,"Blind packet injection guard")
    key={q["id"]:dict(episode_id=e["episode_id"],domain=e["domain"],native_key=q["native_key"]) for e in ch for q in e["questions"]}
    r={q:dict(decision="A",evidence="synthetic") for q in key}
    need(metrics(key,r,r)["overall_equal_domain_sample"]["episodes_all_four_both_match_native"]==3,"Metric fixture")
    first=next(iter(r));other={**r,first:dict(decision="ambiguous",evidence="synthetic")}
    need(metrics(key,r,other)["overall_equal_domain_sample"]["episodes_all_four_both_match_native"]==2,"Episode failure fixture")
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/"seal";p=seal(d,{"x":b"test"});need(verify(d,p)["x"]==b"test","Seal replay")
        f=Path(tmp)/"review.json";put(f,enc(dict(schema="step52b2b-human-review-v1",role="R1",packet_sha256=pin,reviewer_pseudonym="synthetic",independent_human_attestation=True,complete=True,responses=r)))
        need(parse_review(f,"R1",pin,set(key))["complete"],"Review parser")
        try:parse_review(f,"R2",pin,set(key))
        except ValueError:pass
        else:raise ValueError("Role binding guard")
        (d/"x").write_bytes(b"changed")
        try:verify(d,p)
        except ValueError:pass
        else:raise ValueError("Tamper guard")
    pr(dict(status="step52b2b_human_quality_pilot_self_test_passed",script_sha256=own(),synthetic_episodes=3,
            synthetic_questions=12,blind_packet_guard=True,role_binding_guard=True,episode_metric_guard=True,
            seal_replay_tamper_guard=True,real_source_opened=False,**FLAGS))
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True);s.add_parser("self-test")
    for name in ("lock","validate","collect","export"):
        a=s.add_parser(name);a.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if name=="lock":
            a.add_argument("--authorize-pilot-episodes",type=int,required=True)
            a.add_argument("--confirm-local-human-review-only",action="store_true")
        if name in ("validate","collect"):a.add_argument("--lock-manifest",required=True)
        if name=="validate":a.add_argument("--role",choices=("R1","R2"),required=True);a.add_argument("--review-file",type=Path,required=True)
        if name=="collect":a.add_argument("--reviewer1",type=Path,required=True);a.add_argument("--reviewer2",type=Path,required=True)
        if name=="export":a.add_argument("--collect-manifest",required=True)
    a=p.parse_args()
    if a.cmd=="self-test":self_test();return
    need(a.confirm_local_noncommercial_research and os.environ.get("HF_HUB_OFFLINE")=="1","Require offline local noncommercial research")
    if a.cmd=="lock":
        need(a.confirm_local_human_review_only,"Require local-only human review, no external distribution")
        lock(a.authorize_pilot_episodes)
    elif a.cmd=="validate":validate(a.lock_manifest,a.role,a.review_file)
    elif a.cmd=="collect":collect(a.lock_manifest,a.reviewer1,a.reviewer2)
    else:export(a.collect_manifest)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile) as e:sys.exit("STEP52B2B STOPPED: "+(str(e) if isinstance(e,ValueError) and not isinstance(e,json.JSONDecodeError) else type(e).__name__))
