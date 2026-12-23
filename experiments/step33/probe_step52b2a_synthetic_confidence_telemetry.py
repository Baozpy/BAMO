#!/usr/bin/env python3
"""Step52B.2A: six fixed, entirely invented local Ollama requests.
Capability diagnostic only; no real candidate, history QA, or endpoint outcome access.
No retries, no model downloads, no calibration, no test-set allocation.
"""
from __future__ import annotations
import argparse, base64, hashlib, importlib.util, io, json, math, os, struct, sys, time, urllib.request, zipfile
from pathlib import Path

BASE=Path("results/step33")
HISTORY=BASE/"bamo_step52b1b_recoverable_history_dhash_v1"
HP="e7fe439a146f4bdf6cad32ef8f2f04ce60345e1297850b54242b28171dc2329e"
LOCK=BASE/"bamo_step52b2a_synthetic_confidence_lock_v1"
RUN=BASE/"bamo_step52b2a_synthetic_confidence_run_v1"
RENDERER=Path("experiments/step31/prepare_step31_context_plan_v3.py")
RP="00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594"
MODEL="qwen3.5:27b"
DIGEST="7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
VERSION="0.40.18"
OPTIONS=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026)
N=6
LABELS=("A","B","C","D")
URL="http://127.0.0.1:11434"
MAX_RESPONSE=8*1024**2
TIMEOUT=600
FLAGS=dict(real_candidate_images_opened=0,real_question_values_read=0,prior_endpoint_values_read=0,
           real_endpoint_model_calls=0,judge_calls=0,network_downloads=0,external_network_requests=0,
           samples_locked=0,samples_assigned_to_splits=0,source_dataset_modified=False,
           original_results_changed=False,original_labels_changed=False,
           raw_or_derived_real_qa_exported=False,raw_or_rendered_real_images_exported=False,
           complete_prior_exposure_certified=False,historical_independence_certified=False,
           source_license_certified=False,independent_human_gold=False,large_sample_collection_authorized=False,
           endpoint_inference_authorized=False,calibration_authorized=False,evaluation_authorized=False,
           prospective_evidence=False,primary_evaluated=False,primary_positive_evidence=False,
           risk_guarantee_claimed=False)

def need(x,msg):
    if not x: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def enc(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def dec(b): return json.loads(b)
def own(): return sha(Path(__file__).read_bytes())
def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing or linked file: "+str(p))
    return p.read_bytes()
def put(p,b):
    with p.open("xb") as f:
        f.write(b); f.flush(); os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def new(d):
    d.parent.mkdir(parents=True,exist_ok=True); d.mkdir()
def seal(d):
    m={p.name:sha(read(p)) for p in sorted(d.iterdir())}
    b=enc(m);put(d/"manifest.json",b);return sha(b)
def verify(d,pin):
    need(d.is_dir() and not d.is_symlink(),"Missing sealed directory")
    b=read(d/"manifest.json");need(sha(b)==pin,"Manifest mismatch")
    m=dec(b)
    need(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir()}-{"manifest.json"},"Seal coverage mismatch")
    data={}
    for k,h in m.items():
        need(Path(k).name==k and k not in (".",".."),"Unsafe member")
        z=read(d/k);need(sha(z)==h,"Tamper detected: "+k);data[k]=z
    return data
def pr(x): print(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
def protocol():
    return dict(stage="Step52B.2A",scope="Purely synthetic local API capability; not signal feasibility or accuracy evidence",
        history_manifest_sha256=HP,renderer_sha256=RP,model=MODEL,digest=DIGEST,ollama_version=VERSION,
        options=OPTIONS,stream=False,think=False,truncate=False,shift=False,keep_alive="5m",
        slot_order=["text_on","coarse_L_off","coarse_L_on","detail_L_off","detail_L_on","detail_M_on"],
        telemetry=dict(logprobs=True,top_logprobs=20),maximum_synthetic_calls=N,
        strict_rule="Exact one-character answer; exactly one aligned selected token with finite nonpositive logprob. Exact labels only, no strip/normalization. Missing alternatives stay missing; four-label conditional scores only when all available and consistent.",
        cost_rule="Record complete local request wall including telemetry. Single paired runs are diagnostics, not timing estimates.",
        failure_rule="Before each POST persist its irrevocable intent. No retry or resume. HTTP/transport/invalid response failures stop remaining slots; report charged attempt and summary if possible.",
        **FLAGS)

def parent():
    m=read(HISTORY/"manifest.json");need(sha(m)==HP,"Step52B.1B manifest mismatch")
    h=dec(m); b=read(HISTORY/"summary.json")
    need(sha(b)==h["summary.json"],"Step52B.1B summary mismatch")
    s=dec(b)
    need(s["status"]=="step52b1b_recoverable_history_dhash_screen_complete_gaps_retained" and
         s["overall"]["conservative_H4_without_recovered_history_dhash_flag"]==423 and
         s["historical_independence_certified"] is False and s["large_sample_collection_authorized"] is False,
         "Unexpected Step52B.1B state")
def synthetic_images():
    from PIL import Image,ImageDraw,__version__
    need(__version__=="13.0.0","Pillow version differs from historical renderer")
    need(sha(read(RENDERER))==RP,"Pinned renderer mismatch")
    spec=importlib.util.spec_from_file_location("_step52b2a_renderer",RENDERER)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    result={}
    for name in ("coarse","detail"):
        im=Image.new("RGB",(512,512),"white"); d=ImageDraw.Draw(im)
        if name=="coarse":
            d.rectangle((60,100,220,410),fill=(220,0,0));d.rectangle((292,100,452,410),fill=(0,0,220))
        else:
            for y in range(64,450,64):
                d.line((32,y,480,y),fill=(190,190,190),width=1)
            d.rectangle((373,118,380,125),fill=(0,0,0))
        b=io.BytesIO();im.save(b,format="PNG");raw=b.getvalue()
        expected=dict(bytes=len(raw),raw_sha256=sha(raw),width=512,height=512,
            rgb_sha256=sha(b"RGBv1\0"+struct.pack(">QQ",512,512)+im.tobytes()))
        result[name]=m.encode(raw,expected)
    return result
def requests(images):
    text="Choose the letter of the number equal to 2 + 2. A: 3; B: 4; C: 5; D: 6."
    coarse="What color is the large rectangle on the left? A: red; B: blue; C: green; D: yellow."
    detail="Which quadrant contains the tiny black square? A: upper left; B: lower left; C: upper right; D: lower right."
    rows=[("text_on",None,None,text,"B",True),
          ("coarse_L_off","coarse","L",coarse,"A",False),("coarse_L_on","coarse","L",coarse,"A",True),
          ("detail_L_off","detail","L",detail,"C",False),("detail_L_on","detail","L",detail,"C",True),
          ("detail_M_on","detail","M",detail,"C",True)]
    out=[]
    for name,img,level,q,key,on in rows:
        msg={"role":"user","content":q+" Return exactly one uppercase letter A, B, C, or D. No other text."}
        if img:msg["images"]=[base64.b64encode(images[img][level]).decode("ascii")]
        r=dict(model=MODEL,messages=[msg],options=OPTIONS,stream=False,think=False,truncate=False,shift=False,keep_alive="5m")
        if on:r.update(logprobs=True,top_logprobs=20)
        out.append(dict(slot=name,expected_synthetic_letter=key,telemetry_requested=on,level=level,request=r))
    need(len(out)==N,"Slot mismatch");return out
def lock():
    parent()
    p=protocol(); rows=requests(synthetic_images());new(LOCK)
    s=dict(status="step52b2a_synthetic_confidence_locked_run_pending",script_sha256=own(),
        protocol_sha256=sha(enc(p)),history_manifest_sha256=HP,synthetic_slots=N,
        generation_authorization_required=N,model_calls=0,synthetic_model_calls=0,local_metadata_requests=0,**FLAGS)
    for k,v in {"summary.json":s,"protocol.json":p,"requests_private.json":rows}.items(): put(LOCK/k,enc(v))
    pin=seal(LOCK);pr({**s,"synthetic_lock_manifest_sha256":pin})

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k): return None
def http(path,body=None):
    need(path in ("/api/version","/api/tags","/api/chat"),"Endpoint outside allow-list")
    need((path=="/api/chat")== (body is not None),"Unexpected method")
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    h={"Accept":"application/json"}
    if body is not None:h["Content-Type"]="application/json"
    req=urllib.request.Request(URL+path,data=body,headers=h,method="POST" if body is not None else "GET")
    with opener.open(req,timeout=TIMEOUT) as f:
        b=f.read(MAX_RESPONSE+1)
        need(len(b)<=MAX_RESPONSE,"Response size exceeded")
        return b
def identity():
    v=dec(http("/api/version"));need(v.get("version")==VERSION,"Ollama version mismatch")
    tags=dec(http("/api/tags"))
    found=[m for m in tags.get("models",[]) if m.get("name")==MODEL and m.get("digest")==DIGEST]
    need(len(found)==1,"Pinned installed model not found; do not pull")
    return dict(tag=MODEL,digest=DIGEST,ollama_version=VERSION)
def number(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and x<=0
def token_matches(t,label):
    return isinstance(t,dict) and t.get("token")==label and ("bytes" not in t or t["bytes"]==list(label.encode()))
def telemetry(obj):
    msg=obj.get("message") if isinstance(obj,dict) else None
    content=msg.get("content") if isinstance(msg,dict) else None
    label=content if isinstance(content,str) and content in LABELS else None
    logs=obj.get("logprobs") if isinstance(obj,dict) else None
    location="root"
    if logs is None and isinstance(msg,dict):
        logs=msg.get("logprobs");location="message"
    out=dict(exact_answer=label,logprobs_present=isinstance(logs,list) and len(logs)>0,
             logprobs_location=location if logs is not None else None,aligned_selected_logprob=None,
             observed_exact_label_logprobs={},missing_exact_labels=list(LABELS),four_label_conditional_probabilities=None,
             unnormalized_four_label_mass=None,status="no_aligned_selected_token")
    if label is None or not isinstance(logs,list) or len(logs)!=1:
        return out
    t=logs[0]
    if not token_matches(t,label) or not number(t.get("logprob")):return out
    selected=float(t["logprob"]);out["aligned_selected_logprob"]=selected
    scores={label:selected}; top=t.get("top_logprobs")
    if isinstance(top,list):
        seen=set()
        for e in top:
            if not isinstance(e,dict) or not isinstance(e.get("token"),str) or e["token"] not in LABELS:continue
            k=e["token"]
            if not token_matches(e,k) or not number(e.get("logprob")) or k in seen or (k in scores and abs(scores[k]-e["logprob"])>1e-6):
                out["status"]="conflicting_or_invalid_exact_label_alternative";return out
            seen.add(k);scores[k]=float(e["logprob"])
    out.update(observed_exact_label_logprobs=scores,missing_exact_labels=[k for k in LABELS if k not in scores],
               status="selected_only_or_partial_label_scores")
    if set(scores)==set(LABELS):
        high=max(scores.values()); ratios={k:math.exp(x-high) for k,x in scores.items()};den=sum(ratios.values())
        logmass=high+math.log(den)
        if logmass>1e-6:out["status"]="inconsistent_probability_mass";return out
        out.update(four_label_conditional_probabilities={k:v/den for k,v in ratios.items()},
                   unnormalized_four_label_mass=math.exp(logmass),status="complete_exact_label_scores")
    return out
def run(pin,authorize):
    need(authorize==N,"Exactly six synthetic attempts must be authorized")
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Require HF_HUB_OFFLINE=1")
    b=verify(LOCK,pin);s=dec(b["summary.json"]);p=protocol()
    need(s["script_sha256"]==own() and dec(b["protocol.json"])==p and s["protocol_sha256"]==sha(enc(p)),"Lock identity changed")
    need(not RUN.exists(),"Run directory already exists; never retry or resume")
    rows=dec(b["requests_private.json"]);need(rows==requests(synthetic_images()),"Synthetic request replay mismatch")
    idn=identity();new(RUN)
    put(RUN/"protocol.json",enc(p));put(RUN/"identity.json",enc(idn))
    attempts=0;receipts=[];stopped=False
    start=time.perf_counter()
    for i,row in enumerate(rows):
        body=enc(row["request"]);slot=row["slot"];prefix=f"{i+1:02d}_{slot}"
        put(RUN/(prefix+"_intent.json"),enc(dict(slot=slot,request_sha256=sha(body),request_bytes=len(body),charged_attempt=1)))
        attempts+=1;t0=time.perf_counter()
        rr=dict(slot=slot,level=row["level"],telemetry_requested=row["telemetry_requested"],request_bytes=len(body))
        try:
            raw=http("/api/chat",body);wall=time.perf_counter()-t0
            put(RUN/(prefix+"_response.json"),raw)
            obj=dec(raw);need(isinstance(obj,dict) and obj.get("done") is True and isinstance(obj.get("message"),dict) and
                               isinstance(obj["message"].get("content"),str),"Incomplete/malformed local response")
            tel=telemetry(obj)
            rr.update(result="generated",wall_seconds=wall,response_sha256=sha(raw),telemetry=tel,
                      synthetic_correct=tel["exact_answer"]==row["expected_synthetic_letter"])
            for k in ("prompt_eval_count","eval_count","total_duration","load_duration","prompt_eval_duration","eval_duration"):
                x=obj.get(k);rr[k]=x if isinstance(x,int) and not isinstance(x,bool) and x>=0 else None
        except Exception as e:
            rr.update(result="stopped_no_retry",wall_seconds=time.perf_counter()-t0,error_type=type(e).__name__,
                      http_status=getattr(e,"code",None));stopped=True
        put(RUN/(prefix+"_receipt.json"),enc(rr));receipts.append(rr)
        pr(dict(phase="synthetic_probe",slot=slot,charged_attempts=attempts,
                result=rr["result"],telemetry_status=rr.get("telemetry",{}).get("status")))
        if stopped:break
    by={r["slot"]:r for r in receipts}
    pairs={}
    for name in ("coarse","detail"):
        a=by.get(name+"_L_off",{});z=by.get(name+"_L_on",{})
        if a.get("result")==z.get("result")=="generated":
            x=a["telemetry"]["exact_answer"];y=z["telemetry"]["exact_answer"]
            pairs[name]=dict(exact_answers_match=(x==y) if x is not None and y is not None else None,
                wall_off=a["wall_seconds"],wall_on=z["wall_seconds"],wall_delta=z["wall_seconds"]-a["wall_seconds"])
    tel=[r["telemetry"] for r in receipts if r["telemetry_requested"] and r["result"]=="generated"]
    scores=[x["aligned_selected_logprob"] for x in tel if x["aligned_selected_logprob"] is not None]
    s=dict(status="step52b2a_synthetic_confidence_run_stopped" if stopped else "step52b2a_synthetic_confidence_run_complete",
        script_sha256=own(),protocol_sha256=sha(enc(p)),synthetic_lock_manifest_sha256=pin,
        model_identity=idn,authorized_synthetic_slots=N,charged_synthetic_attempts=attempts,unattempted_slots=N-attempts,
        model_calls=attempts,synthetic_model_calls=attempts,local_metadata_requests=2,
        local_metadata_requests_exclude_generation=True,wall_seconds_including_local_bookkeeping=time.perf_counter()-start,
        telemetry_requests_generated=len(tel),aligned_selected_logprob_count=len(scores),
        complete_four_label_score_count=sum(x["status"]=="complete_exact_label_scores" for x in tel),
        selected_scores_all_zero=all(x==0 for x in scores) if scores else None,
        selected_scores_distinct=len(set(scores)),on_off_pairs=pairs,receipts=receipts,
        synthetic_only=True,confidence_calibration_certified=False,real_signal_predictiveness_measured=False,**FLAGS)
    put(RUN/"summary.json",enc(s));rpin=seal(RUN);pr({**s,"synthetic_run_manifest_sha256":rpin})
def export(pin):
    b=verify(RUN,pin);s=dec(b["summary.json"])
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(b["protocol.json"]) and dec(b["protocol.json"])==protocol()
         and all(s[k]==v for k,v in FLAGS.items()),"Run identity mismatch")
    need(len(s["receipts"])==s["model_calls"]==s["charged_synthetic_attempts"]<=N,"Attempt accounting")
    files={"summary.json":enc({**s,"synthetic_run_manifest_sha256":pin}),"protocol.json":b["protocol.json"]}
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():z.writestr(k,v)
    raw=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:need(z.testzip() is None and set(z.namelist())==set(files),"Archive check")
    path=Path(str(RUN)+"_aggregate.zip");put(path,raw)
    pr(dict(status="step52b2a_aggregate_export_complete",path=str(path),archive_sha256=sha(raw),
        aggregate_manifest_sha256=sha(files["manifest.json"]),synthetic_run_manifest_sha256=pin,model_calls=0))
def self_test():
    def t(k,p):return dict(token=k,bytes=list(k.encode()),logprob=math.log(p))
    good=dict(message=dict(content="A"),logprobs=[{**t("A",.5),"top_logprobs":[t("A",.5),t("B",.2),t("C",.1),t("D",.05)]}])
    x=telemetry(good);need(x["status"]=="complete_exact_label_scores" and abs(x["unnormalized_four_label_mass"]-.85)<1e-9,"Complete scores")
    need(abs(sum(x["four_label_conditional_probabilities"].values())-1)<1e-9,"Conditional sum")
    need(telemetry(dict(message=dict(content="A")))["aligned_selected_logprob"] is None,"Absent telemetry")
    need(telemetry(dict(message=dict(content=" A"),logprobs=good["logprobs"]))["exact_answer"] is None,"Strict alignment")
    partial=dict(message=dict(content="A"),logprobs=[{**t("A",.5),"top_logprobs":[t("B",.1)]}])
    y=telemetry(partial);need(y["missing_exact_labels"]==["C","D"] and y["four_label_conditional_probabilities"] is None,"Missing alternatives")
    invalid=dict(message=dict(content="A"),logprobs=[dict(token="A",logprob=float("nan"))])
    need(telemetry(invalid)["aligned_selected_logprob"] is None,"Nonfinite guard")
    conflict=dict(message=dict(content="A"),logprobs=[{**t("A",.5),"top_logprobs":[t("A",.25)]}])
    need(telemetry(conflict)["status"]=="conflicting_or_invalid_exact_label_alternative","Conflict guard")
    mass=dict(message=dict(content="A"),logprobs=[{**t("A",.5),"top_logprobs":[t(k,.5) for k in LABELS]}])
    need(telemetry(mass)["status"]=="inconsistent_probability_mass","Mass guard")
    need(len(requests({k:{v:b"synthetic" for v in ("L","M")} for k in ("coarse","detail")}))==N,"Fixed slots")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/"seal";new(d);put(d/"x",b"abc");pin=seal(d)
        need(verify(d,pin)["x"]==b"abc","Replay")
        try:put(d/"x",b"foo")
        except FileExistsError:pass
        else:raise ValueError("Overwrite guard failed")
        (d/"x").write_bytes(b"tampered")
        try:verify(d,pin)
        except ValueError:pass
        else:raise ValueError("Tamper guard failed")
    pr(dict(status="step52b2a_synthetic_confidence_self_test_passed",script_sha256=own(),
        strict_alignment=True,missing_label_guard=True,duplicate_conflict_guard=True,
        probability_mass_guard=True,nonfinite_guard=True,seal_replay_tamper_guard=True,
        no_overwrite_guard=True,real_history_opened=False,model_calls=0,synthetic_model_calls=0,**FLAGS))
def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    for name in ("lock","run","export"):
        a=sub.add_parser(name);a.add_argument("--confirm-synthetic-only",action="store_true")
        a.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if name=="run":
            a.add_argument("--lock-manifest",required=True);a.add_argument("--authorize-synthetic-calls",required=True,type=int)
        if name=="export":a.add_argument("--run-manifest",required=True)
    a=parser.parse_args()
    if a.cmd=="self-test":self_test();return
    need(a.confirm_synthetic_only and a.confirm_local_noncommercial_research,"Require both confirmations")
    if a.cmd=="lock":lock()
    elif a.cmd=="run":run(a.lock_manifest,a.authorize_synthetic_calls)
    else:export(a.run_manifest)
if __name__=="__main__":
    try:main()
    except Exception as e:
        print("STEP52B2A STOPPED: "+str(e),file=sys.stderr);sys.exit(1)
