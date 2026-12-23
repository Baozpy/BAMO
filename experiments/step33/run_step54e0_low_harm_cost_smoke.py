#!/usr/bin/env python3
"""Post-result ICML sprint: new procedural instrument only, 48 loopback attempts max.
No prior results, real benchmark, outcome key, logprob, or calibration/test access.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, http.client, importlib.util, io, json
import math, os, statistics, sys, tempfile, time
from pathlib import Path

GEN_SHA="9d444f1d4203c4220002979863967e8be9d69f1b872f642989e30ae22bc55440"
GEN=Path("experiments/step33/prepare_step53a_programmatic_gold_development.py")
SALT="BAMO-Step54E0-2026-12-23-NEW-COST-INSTRUMENT-v1"
MODEL="qwen3.5:27b"
DIGEST="7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
VERSION="0.40.18"
SIDES=(512,256,192,128)
DOMAINS=("table","chart","spatial_grid")
OPTIONS=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026)
CAP=48
BASE=Path("results/step33")
LOCK=BASE/"bamo_step54e0_low_harm_cost_smoke_lock_v1"
RUN=BASE/"bamo_step54e0_low_harm_cost_smoke_run_v1"
P={
 "status":"post_result_new_procedural_instrument_only",
 "salt":SALT,"scenes":6,"scenes_per_domain":2,"sides":list(SIDES),
 "calls":CAP,"repeat_per_fixture_tier":2,"generator_sha256":GEN_SHA,
 "model":MODEL,"digest":DIGEST,"ollama_version":VERSION,"options":OPTIONS,
 "logprobs":False,"order":"hash order of 24 unique prompt/image pairs in round 1; same order rotated by 12 in round 2; minimum 12 intervening positions by index difference",
 "scope":"new synthetic fixtures only; exact single current question; no gold used in endpoint or smoke analysis; no inference of harm or accuracy",
 "reason":"Post-result prospective smoke for inexpensive, potentially lower-harm tiers at 256/192 pixels. Not a reopening of the failed high-harm Step54B2.0 slice.",
 "cost":"Pure loopback request-wall seconds; record server timings, prompt counts, request/image bytes, and lock-side render/body costs. Cache, warm-up and load not assumed controlled. Total receipt cost is not complete production lifecycle cost.",
 "stop":"No automatic pilot. If no tier has summed receipt-wall ratio <=0.90 in both rounds and pooled, stop expansion of these tiers at this instrument. Threshold is only optimistic arithmetic screen for 10% saving before switching costs and harm, not population inference.",
 "no_retries":True,"no_real_data":True,"no_new_calibration_test":True
}

def need(ok,msg):
    if not ok: raise ValueError(msg)
def encode(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def filehash(p):return sha(p.read_bytes())
def put(p,b):
    with p.open("xb") as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def dump(p,x):put(p,encode(x)+b"\n")
def load(p):return json.loads(p.read_bytes())
def seal(d):
    m={p.name:filehash(p) for p in sorted(d.iterdir()) if p.name!="manifest.json"}
    dump(d/"manifest.json",m);return filehash(d/"manifest.json")
def verify(d,pin):
    need(d.is_dir() and not d.is_symlink() and filehash(d/"manifest.json")==pin,"lock manifest mismatch")
    m=load(d/"manifest.json")
    need(set(m)=={p.name for p in d.iterdir() if p.name!="manifest.json"},"manifest coverage mismatch")
    for n,h in m.items():
        p=d/n
        need(Path(n).name==n and p.is_file() and not p.is_symlink() and filehash(p)==h,"tampered member: "+n)
    return m
def generator(path):
    need(filehash(path)==GEN_SHA,"Step53A generator SHA mismatch")
    spec=importlib.util.spec_from_file_location("step54e0_pinned_generator",path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    from PIL import __version__
    need(__version__=="13.0.0","Pillow 13.0.0 required")
    return mod
def order_key(slot):return sha(encode([SALT,slot["fixture_id"],slot["side"]]))
def create_lock(out,genpath):
    from PIL import Image
    need(not out.exists() and out.parent.is_dir(),"lock already exists or parent missing")
    g=generator(genpath)
    blobs={}; unique=[]; raw_hashes=set()
    scenes=[]
    for domain in DOMAINS:
        for i in (1,2):
            eid=f"p54e0-{domain}-{i}"
            s=g.scene_for(eid,domain,SALT);raw=g.render_scene(s)
            need(sha(raw) not in raw_hashes,"duplicate fixture; no replacement")
            raw_hashes.add(sha(raw));scenes.append((eid,domain,s,raw))
    # Generate all images before questions; generator internally verifies procedural truth.
    # Only first fixed direct-lookup family is used; do not save or decode subsequent gold in run.
    for eid,domain,s,raw in scenes:
        items,_keys=g.queries(s,SALT)
        prefix={"table":"What value is in row","chart":"What is the value of bar","spatial_grid":"What color is the shape"}[domain]
        q=next(q for q in items if q["question"].startswith(prefix))
        prompt=q["question"]+"\n"+"\n".join(k+". "+q["choices"][k] for k in "ABCD")+"\nReturn exactly one uppercase letter: A, B, C, or D. No explanation."
        for side in SIDES:
            start=time.perf_counter()
            with Image.open(io.BytesIO(raw)) as im:
                im=im.convert("RGB");im.thumbnail((side,side),Image.Resampling.LANCZOS)
                buf=io.BytesIO();im.save(buf,format="JPEG",quality=90);jpeg=buf.getvalue()
            render=time.perf_counter()-start
            start=time.perf_counter()
            body=encode(dict(model=MODEL,messages=[dict(role="user",content=prompt,images=[base64.b64encode(jpeg).decode("ascii")])],stream=False,think=False,truncate=False,shift=False,keep_alive="5m",options=OPTIONS))
            prep=time.perf_counter()-start
            filename=f"{eid}_{side}.request.json"
            blobs[filename]=body
            unique.append(dict(fixture_id=eid,domain=domain,side=side,request_file=filename,request_sha256=sha(body),jpeg_sha256=sha(jpeg),jpeg_bytes=len(jpeg),request_bytes=len(body),render_seconds=render,body_seconds=prep))
    unique.sort(key=order_key)
    seq=unique+unique[12:]+unique[:12]
    slots=[dict(x,slot=i+1,round=i//24+1) for i,x in enumerate(seq)]
    needschedule(slots)
    out.mkdir(mode=0o700,exist_ok=False)
    dump(out/"protocol.json",P)
    dump(out/"slots.json",slots)
    for n,b in blobs.items():put(out/n,b)
    dump(out/"summary.json",dict(status="step54e0_smoke_locked_unauthorized",script_sha256=filehash(Path(__file__)),protocol_sha256=filehash(out/"protocol.json"),slots=CAP,new_procedural_fixtures=6,model_calls=0,answer_key_values_stored=0,endpoint_inference_authorized=False,prior_results_changed=False))
    return seal(out)
def needschedule(slots):
    need(len(slots)==CAP and [s["slot"] for s in slots]==list(range(1,CAP+1)),"slot count/order")
    for side in SIDES:
        for rnd in (1,2):
            need(sum(s["side"]==side and s["round"]==rnd for s in slots)==6,"imbalance")
    h={}
    for s in slots:h.setdefault(s["request_sha256"],[]).append(s["slot"])
    need(len(h)==24 and all(len(v)==2 and v[1]-v[0]>=12 for v in h.values()),"repeat spacing/duplicate guard")
def api(path,body=None):
    c=http.client.HTTPConnection("127.0.0.1",11434,timeout=240)
    try:
        c.request("POST" if body is not None else "GET",path,body=body,headers={"Content-Type":"application/json"} if body is not None else {})
        r=c.getresponse();b=r.read(8*1024*1024+1)
        need(r.status==200 and len(b)<=8*1024*1024,"local HTTP/size failure")
        return json.loads(b)
    finally:c.close()
def identity(provider):
    v=provider("/api/version");t=provider("/api/tags")
    m=[x for x in t.get("models",[]) if x.get("name")==MODEL or x.get("model")==MODEL]
    need(v.get("version")==VERSION and len(m)==1 and m[0].get("digest")==DIGEST,"Ollama/model version mismatch")
def parse(r):
    need(r.get("done") is True and r.get("model")==MODEL and isinstance(r.get("message"),dict),"incomplete/wrong model response")
    msg=r["message"];a=msg.get("content")
    need(isinstance(a,str),"missing content")
    valid=len(a)==1 and a in "ABCD" and not msg.get("thinking") and r.get("done_reason")!="length"
    vals={}
    for k in ("total_duration","load_duration","prompt_eval_count","prompt_eval_duration","eval_count","eval_duration"):
        v=r.get(k);vals[k]=v if type(v) is int and v>=0 else None
    return dict(answer=a if valid else None,valid=valid,**vals)
def summarize(slots,rows):
    need(len(rows)==CAP and all(r["status"]=="generated" for r in rows),"incomplete run snapshot")
    byside={}
    for side in SIDES:
        rr=[r for r in rows if r["side"]==side]
        rr1=[r for r in rr if r["round"]==1];rr2=[r for r in rr if r["round"]==2]
        sums=[sum(r["wall_seconds"] for r in q) for q in (rr,rr1,rr2)]
        need(all(v>0 for v in sums),"invalid wall time")
        base=[r for r in rows if r["side"]==512]
        den=[sum(r["wall_seconds"] for r in q) for q in (base,[r for r in base if r["round"]==1],[r for r in base if r["round"]==2])]
        pairs={}
        for r in rr:pairs.setdefault(r["fixture_id"],[]).append(r["parsed"]["answer"])
        agree=sum(len(v)==2 and v[0] is not None and v[0]==v[1] for v in pairs.values())
        count=[r["parsed"]["prompt_eval_count"] for r in rr]
        byside[str(side)]=dict(calls=12,valid=sum(r["parsed"]["valid"] for r in rr),repeat_pairs_exact_valid_agreement=agree,
          wall_seconds_sum=sums[0],wall_seconds_mean=sums[0]/12,wall_seconds_round1=sums[1],wall_seconds_round2=sums[2],
          rho_pooled=sums[0]/den[0],rho_round1=sums[1]/den[1],rho_round2=sums[2]/den[2],
          mean_prompt_eval_count=statistics.mean(count) if all(v is not None for v in count) else None,
          jpeg_bytes_sum=sum(r["jpeg_bytes"] for r in rr),request_bytes_sum=sum(r["request_bytes"] for r in rr),
          fixture_render_seconds_sum_once=sum(s["render_seconds"] for s in slots if s["side"]==side and s["round"]==1),
          fixture_body_seconds_sum_once=sum(s["body_seconds"] for s in slots if s["side"]==side and s["round"]==1))
    candidates=[side for side in SIDES[1:] if all(byside[str(side)][k]<=.90 for k in ("rho_pooled","rho_round1","rho_round2"))]
    return dict(by_side=byside,tiers_not_rejected_by_optimistic_cost_screen=candidates,cost_action="separate_pilot_review_only" if candidates else "stop_instrument_tiers",valid_accuracy_not_measured=True,episode_harm_not_measured=True,gate_is_not_population_inference=True)
def execute(lock,out,pin,approval,provider=api):
    verify(lock,pin)
    need(load(lock/"protocol.json")==P and load(lock/"summary.json")["script_sha256"]==filehash(Path(__file__)),"protocol/script changed")
    need(approval["authorized_calls"]==CAP and approval["scope"]=="48 synthetic smoke attempts only" and all(approval[k].strip() for k in ("reviewer","date","reference")),"approval missing/incomplete")
    datetime.date.fromisoformat(approval["date"])
    need(not out.exists() and out.parent.is_dir(),"run exists; no retry or resume")
    slots=load(lock/"slots.json");needschedule(slots)
    # Verify all bodies before reserving any slot. No external endpoints.
    bodies={s["request_file"]:(lock/s["request_file"]).read_bytes() for s in slots}
    need(all(sha(bodies[s["request_file"]])==s["request_sha256"] for s in slots),"body hash mismatch")
    identity(provider)
    out.mkdir(mode=0o700,exist_ok=False)
    dump(out/"authorization.json",dict(approval,lock_manifest_sha256=pin,script_sha256=filehash(Path(__file__))))
    rows=[];stop=None
    for s in slots:
        i=s["slot"];dump(out/f"intent_{i:03}.json",s)
        start=time.perf_counter();parsed=None
        try:parsed=parse(provider("/api/chat",bodies[s["request_file"]]));status="generated"
        except Exception as e:status="failed";stop=type(e).__name__
        rec=dict(s,status=status,wall_seconds=time.perf_counter()-start,parsed=parsed)
        dump(out/f"receipt_{i:03}.json",rec);rows.append(rec)
        if i%8==0 or stop:print(json.dumps(dict(finalized=i,total=CAP,status=status)),flush=True)
        if stop:break
    if stop is None:
        try:identity(provider)
        except Exception as e:stop=type(e).__name__
    complete=stop is None and len(rows)==CAP
    summary=dict(status="step54e0_cost_smoke_complete" if complete else "step54e0_cost_smoke_stopped_no_analysis",
       charged_attempt_slots=len(rows),authorized_attempt_slots=CAP,model_calls=len(rows),judge_calls=0,external_network_requests=0,
       development_only=True,source_data_opened=False,prior_endpoint_values_read=0,answer_key_values_decoded_in_run=0,
       previous_stop_changed=False,independent_test=False,primary_positive_evidence=False,
       pilot_authorized=False,calibration_authorized=False,complete=complete,stop_reason=stop,**(summarize(slots,rows) if complete else {}))
    dump(out/"summary.json",summary)
    print(json.dumps(dict(summary,run_manifest_sha256=seal(out)),indent=2))
def self_test(genpath):
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)/"lock";pin=create_lock(d,genpath);verify(d,pin)
        slots=load(d/"slots.json")
        need(len(slots)==48,"synthetic slot check")
        rows=[dict(s,status="generated",wall_seconds=s["side"]/512+1,parsed=dict(answer="A",valid=True,prompt_eval_count=10)) for s in slots]
        x=summarize(slots,rows);need(x["tiers_not_rejected_by_optimistic_cost_screen"]==[256,192,128],"cost formula")
        first=d/slots[0]["request_file"];first.write_bytes(b"tamper")
        try:verify(d,pin)
        except ValueError:pass
        else:raise ValueError("tamper guard failed")
    print(json.dumps(dict(status="step54e0_smoke_self_test_passed",synthetic_slots=48,repeat_spacing_guard=True,cost_arithmetic_guard=True,tamper_guard=True,model_calls=0),indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for c in ("self-test","lock"):
        q=sub.add_parser(c);q.add_argument("--generator",type=Path,default=GEN)
    q=sub.add_parser("run");q.add_argument("--lock-manifest",required=True)
    q.add_argument("--authorize-calls",required=True,type=int);q.add_argument("--reviewer",required=True);q.add_argument("--approval-date",required=True);q.add_argument("--approval-reference",required=True)
    q.add_argument("--confirm-written-approval-48-synthetic-smoke-calls",action="store_true")
    a=p.parse_args()
    if a.cmd=="self-test":self_test(a.generator)
    elif a.cmd=="lock":print(json.dumps(dict(status="step54e0_smoke_locked_unauthorized",lock_manifest_sha256=create_lock(LOCK,a.generator),authorized_calls=0,required_calls=CAP,model_calls=0),indent=2))
    else:
        need(a.confirm_written_approval_48_synthetic_smoke_calls,"actual written approval confirmation required")
        execute(LOCK,RUN,a.lock_manifest,dict(authorized_calls=a.authorize_calls,reviewer=a.reviewer,date=a.approval_date,reference=a.approval_reference,scope="48 synthetic smoke attempts only"))
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError) as e:raise SystemExit("STEP54E0 STOPPED: "+str(e))
