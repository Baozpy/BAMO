#!/usr/bin/env python3
"""Step53B: sealed acquisition and predeclared development-only analysis.
480 maximum local Ollama POST attempts; no retry/resume, no gold decoding in lock/run.
Run from BAMO root. Only aggregate export is shareable.
"""
from __future__ import annotations
import argparse, base64, collections, hashlib, http.client, io, itertools, json, math, os
from pathlib import Path
import random, re, statistics, struct, sys, tempfile, time, zipfile
from PIL import Image, ImageOps, __version__ as PILLOW

BASE=Path("results/step33")
A=BASE/"bamo_step53a_programmatic_gold_development_lock_v1"
LOCK=BASE/"bamo_step53b_confidence_lock_v1"
RUN=BASE/"bamo_step53b_confidence_run_v1"
AN=BASE/"bamo_step53b_confidence_analysis_v1"
AP="78357082d453d92db75a669555a8c4dd4286812f381f95d35e6f948b1370652a"
APP="2f7be99c3664cdcb1287d3fcfbddb7e1f5cd920ad3e60c1226ac54434460e53a"
ASCRIPT="9d444f1d4203c4220002979863967e8be9d69f1b872f642989e30ae22bc55440"
RENDERER="00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594"
A_GOLD="d61eeb03c7150bb77adab46460b76398e497b3dc7638c9f0304f06cacdfeeb9e"
A_Q="2836cf9a24b20f2e147ef18ad89bc927a1c459f7dd3665c10ed97ecd0e1ddd74"
MODEL="qwen3.5:27b"
DIGEST="7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
VERSION="0.40.18"
OPTIONS=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026)
DOMAINS=("chart","spatial_grid","table")
N=60; Q=240; CAP=480
SALT="BAMO-Step53B-2026-12-22-confidence-v1"
LABELS="ABCD"
THRESHOLDS=(0.,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.925,.95,.975,.99,.995,.999,1.)
BUDGETS=(0.,.05,.10,.15,.20)
BOOT=2000
SCOPE=dict(development_only=True,post_development_pivot=True,synthetic_procedural_only=True,
           prior_60_seed_episodes_quarantined=True,prior_failed_gates_preserved=True,
           large_sample_collection_authorized=False,calibration_authorized=False,
           method_frozen_for_new_test=False,prospective_evidence=False,primary_evaluated=False,
           primary_positive_evidence=False,risk_guarantee_claimed=False,independent_replication=False,
           independent_human_gold=False,real_data_qualification=False,
           historical_independence_certified=False,pretraining_exposure_certified=False,
           context_truncation_certified=False,runtime_fit_verified=False,
           original_results_changed=False,original_labels_changed=False,source_dataset_modified=False,
           raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,individual_endpoint_rows_or_predictions_exported=False,
           prior_endpoint_values_read=0,judge_calls=0,network_downloads=0,external_network_requests=0,
           repeatability_certified=False,additional_generation_authorized=False)
PROTOCOL=dict(stage="Step53B",parent_lock_manifest_sha256=AP,parent_protocol_sha256=APP,
    salt=SALT,model=MODEL,digest=DIGEST,ollama_version=VERSION,options=OPTIONS,
    num_episodes=N,questions=Q,authorized_attempt_ceiling=CAP,one_L_one_M_per_question=True,
    no_image_model_calls=0,repeat_calls=0,
    L_telemetry=dict(logprobs=True,top_logprobs=20),M_telemetry="omitted (ordinary baseline)",
    request_rule="Stateless one question and four exact labeled choices, one sealed image. No scene, gold, previous answers, other queries, or model metadata in prompt. Exact letter A/B/C/D, no strip or normalizing.",
    order_rule="Hash-order questions globally. Within each domain, balance L-first/M-first exactly (40 each), identical question pairs adjacent. No warmup or retry. Serial pair costs may remain cache/order-dependent.",
    receipt_rule="Durable intent before each POST; abort on first transport/protocol/identity failure, never retry or resume. Invalid generated letters and missing confidence retained; all completed receipts charged. Stop after first 40 slots if none of first 20 L has aligned confidence. No analysis for incomplete acquisition.",
    cost_rule="Per-query L/M costs = measured body preparation + loopback HTTP wall including response parsing. One-time per-episode separately measured raw-file read/decode/resize/JPEG rendering for each used tier; exact pinned JPEG verified. Paid cascade charges all L, plus actual M fallback wall and M rendering if any fallback. Additional fixed 1ms per-query policy overhead for either router (conservative planning charge, not measured production latency). Exclude synthetic scene generation, lock/research journal/analysis I/O. Timing is retrospective observed serial trace, not prospective runtime. All L cost estimates use telemetry-on L; ordinary telemetry-off direct L/pre-router cost could differ. Single cold-start and prompt-cache effects may remain; report load durations and pair-order strata.",
    harm_rule="Worst-case new harm: a routed L answer is wrong/invalid and M is correct OR M invalid/unknown; if L correct no harm. Episode harm max over four. Invalid accuracy counted incorrect. Paid missing/invalid L confidence always falls back. No harm from unchanged M.",
    primary_signal="Raw aligned exact selected token probability exp(logprob); finite nonpositive logprob, exact one-character answer, unique alignment. No imputation. Four-label conditional probability/observed mass secondary only if all four exact consistent alternatives observed.",
    pre_signal="Model-free 12 question-template classes inferred from displayed question text only; Laplace-smoothed training harm rate, score 1-risk. No image, endpoint answer, key, future query at runtime. Same threshold grid.",
    answer_only_control="Cross-fitted train majority choice letter, and family-specific choice rank (numeric order if all integers, otherwise casefold lexicographic). Not a no-image VLM call. Answer-only prediction diagnostic.",
    folds_rule="Five fixed stratified folds by hash of episode ID, four per domain per fold. Threshold training on other four folds only, choose feasible min full observed cost subject to integer floor training episode harm budget; direct M bypass included; ties prefer bypass then stricter threshold. Held-out scores/threshold decisions aggregate once. Not independent calibration/test.",
    thresholds=list(THRESHOLDS),risk_budgets=list(BUDGETS),bootstrap_draws=BOOT,
    bootstrap_rule="Stratified resampling entire episodes with replacement, 2000 fixed seed draws, percentile 95% intervals for observed AUC (complete-score subset), cost saving and harm fraction. Keep cross-fit thresholds/predictions fixed, no re-fit; descriptive conditional intervals, not calibrated guarantees.",
    oracle_rule="Enumerate all 16 choices per episode, using worst-case harm above and actual cost. Optimize zero harm and at most floor(60*budget) harmed episodes. Paid oracle always pays L; pre-inference oracle omits probes. No deployability claim.",
    random_rule="For paid policy active cross-fit folds, random independent acceptance of eligible L (valid exact label, aligned raw score), common probability p chosen by bisection matching observed full cost including expected shared M render. Inactive folds direct M. Analytic expected harm/accuracy, not significance test or sampled-realization equality.",
    continuation_rule="Primary pilot check at 10% observed episode harm: paid oracle full-cost saving >=10%; OOF paid policy saving >=10%, harm <=10%, L aligned-score availability >=90%, and >=1 harmed episode less than equal-expected-cost random. If direct L itself meets risk and cost, diagnose whether routing is necessary rather than claim routing success. Otherwise stop this paid confidence variant's expansion. 5% budget secondary; report all. These are post-development pilot triage thresholds, not ICML acceptance or inferential results.",
    repeatability_rule="This lock authorizes no repetitions or extra calls. Before any proposed large collection, separate new lock required for fixed hashed 12-episode subset (four/domain; 96 L/M attempts if authorized) and reversed within-pair arm order; report run-to-run label/score disagreement, paired latency/order sensitivity and re-evaluate policy with worst-case union harms. No expansion unless repeat diagnostic supports the same 10% risk/10% full-cost target; separate no-image model test if later justified. No future authorization implied.",
    **SCOPE)

def need(ok,msg):
    if not ok: raise ValueError(msg)

def enc(x): return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def own(): return sha(Path(__file__).read_bytes())
def dig(p): return sha(p.read_bytes())
def load(p): return json.loads(p.read_bytes())
def put(p,x):
    # Exclusive durable creation.
    with p.open("xb") as f:
        f.write(enc(x)+b"\n");f.flush();os.fsync(f.fileno())
    fd=os.open(str(p.parent),os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def seed(*x):return int(sha(enc([SALT,*x])),16)
def sortkey(*x):return sha(enc([SALT,*x]))
def seal(d):
    m={p.name:dig(p) for p in sorted(d.iterdir()) if p.name!="manifest.json"}
    put(d/"manifest.json",m);return dig(d/"manifest.json")
def verify(d,pin):
    need(re.fullmatch("[0-9a-f]{64}",pin) is not None,"Invalid manifest pin")
    mp=d/"manifest.json";need(d.is_dir() and not d.is_symlink() and mp.is_file() and not mp.is_symlink() and dig(mp)==pin,"Missing/changed manifest")
    m=load(mp);need(set(m)=={p.name for p in d.iterdir() if p.name!="manifest.json"},"Manifest coverage mismatch")
    for n,h in m.items():
        p=d/n;need(Path(n).name==n and n not in (".","..") and p.is_file() and not p.is_symlink() and dig(p)==h,"Member mismatch: "+n)
    return m
def check_a(pin):
    need(pin==AP,"Wrong Step53A manifest")
    m=verify(A,pin);s=load(A/"summary.json")
    need(dig(A/"protocol.json")==APP and s["protocol_sha256"]==APP and s["script_sha256"]==ASCRIPT and s["renderer_sha256"]==RENDERER,"A protocol/script changed")
    need(s["status"]=="step53a_programmatic_gold_development_locked_visual_review_pending" and s["fixture"] is False and s["episodes"]==N and s["questions"]==Q and s["exact_program_reference_agreement"]==Q and s["future_endpoint_slots_ceiling"]==CAP and s["future_endpoint_slots_authorized"]==0 and s["by_domain"]=={d:20 for d in DOMAINS} and s["prior_60_seed_episodes_remain_quarantined"] and not s["predecessor_source_quality_gate_passed"],"A scope/count mismatch")
    need(m["private_gold.json"]==A_GOLD and m["questions.json"]==A_Q,"Gold/questions hash mismatch")
    need(PILLOW=="13.0.0","Pillow 13.0.0 required")
    return m
def family(q):
    # Dispatch purely by visible wording, not programs/keys.
    tests=(("what value is in row","cell_value"),("which column has the largest","row_max_column"),
        ("which row has the smallest","column_min_row"),("which of these numbers","column_membership"),
        ("what is the value of bar","bar_value"),("among bars","subset_extreme"),
        ("what is the absolute difference","absolute_difference"),("what color is the shape","cell_color"),
        ("what shape is at cell","cell_shape"),("what is the shape in the cell immediately","neighbor_shape"),
        ("which of these cells contains","matching_position"))
    low=q.casefold()
    for start,f in tests:
        if low.startswith(start):
            if f=="subset_extreme":return "subset_max_label" if "largest" in low else "subset_min_label"
            return f
    raise ValueError("Unknown visible question template")
def body(q,jpeg,arm):
    p=q["question"]+"\n"+"\n".join(k+". "+q["choices"][k] for k in LABELS)+"\nReturn exactly one uppercase letter: A, B, C, or D. No explanation."
    b=dict(model=MODEL,messages=[dict(role="user",content=p,images=[base64.b64encode(jpeg).decode("ascii")])],
           stream=False,think=False,truncate=False,shift=False,keep_alive="5m",options=OPTIONS)
    if arm=="L":b.update(logprobs=True,top_logprobs=20)
    return enc(b)
def render_timed(d,x,arm):
    t=time.perf_counter()
    raw=(d/x["files"]["raw"]).read_bytes()
    need(sha(raw)==x["sha256"]["raw"],"Original media mismatch")
    with Image.open(io.BytesIO(raw)) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB");w,h=rgb.size
        need((w,h)==(1024,1024) and sha(b"RGBv1\0"+struct.pack(">QQ",w,h)+rgb.tobytes())==x["sha256"]["rgb"],"RGB mismatch")
        side=128 if arm=="L" else 512
        rgb.thumbnail((side,side),Image.Resampling.LANCZOS)
        buf=io.BytesIO();rgb.save(buf,format="JPEG",quality=90)
        data=buf.getvalue()
    dt=time.perf_counter()-t
    need(sha(data)==x["sha256"][arm] and data==(d/x["files"][arm]).read_bytes(),"Timed tier render does not reproduce sealed bytes")
    return dt
def folds(index):
    f={}
    for d in DOMAINS:
        e=sorted([x["episode_id"] for x in index if x["domain"]==d],key=lambda x:sortkey("fold",x))
        need(len(e)%5==0,"Unbalanced fold count")
        f.update({ep:i%5 for i,ep in enumerate(e)})
    return f
def create_lock(out,src,questions,index,fixture=False):
    out.mkdir(mode=0o700)
    md={x["episode_id"]:x for x in index};fm=folds(index)
    by=collections.defaultdict(list)
    for q in questions:
        need(set(q)=={"question_id","episode_id","position","question","choices"} and set(q["choices"])==set(LABELS) and len(set(q["choices"].values()))==4,"Question shape invalid")
        need(q["episode_id"] in md,"Missing image")
        by[q["episode_id"]].append(q)
    need(set(by)==set(md) and all(len(v)==4 and {x["position"] for x in v}=={1,2,3,4} for v in by.values()),"Episode H mismatch")
    need(len({q["question_id"] for q in questions})==len(questions),"Duplicate question ID")
    first={}
    for d in DOMAINS:
        qq=sorted([q for q in questions if md[q["episode_id"]]["domain"]==d],key=lambda q:sortkey("arm-order",q["question_id"]))
        need(len(qq)%2==0,"Unbalanced order")
        first.update({q["question_id"]:("L" if i%2==0 else "M") for i,q in enumerate(qq)})
    render={}
    for ep in sorted(md,key=lambda x:sortkey("render",x)):
        x=md[ep];order=("L","M") if seed(ep,"render")%2 else ("M","L")
        render[ep]={arm:render_timed(src,x,arm) for arm in order}
    slots=[];qmeta=[];family_counts=collections.Counter()
    for q in sorted(questions,key=lambda x:sortkey("request-order",x["question_id"])):
        ep=q["episode_id"];qid=q["question_id"];x=md[ep];f=family(q["question"]);family_counts[f]+=1
        qmeta.append(dict(question_id=qid,episode_id=ep,domain=x["domain"],fold=fm[ep],family=f,choices=q["choices"],first_arm=first[qid]))
        for arm in (first[qid],"M" if first[qid]=="L" else "L"):
            st=time.perf_counter()
            jpeg=(src/x["files"][arm]).read_bytes();need(sha(jpeg)==x["sha256"][arm],"Image changed")
            b=body(q,jpeg,arm);prep=time.perf_counter()-st
            i=len(slots)+1;name=f"request_{i:04d}.json"
            (out/name).write_bytes(b)
            slots.append(dict(slot=i,question_id=qid,episode_id=ep,arm=arm,request_file=name,
                              request_sha256=sha(b),request_bytes=len(b),prepare_seconds=prep))
    need(len(slots)==len(questions)*2,"Slot count mismatch")
    put(out/"protocol.json",dict(PROTOCOL,fixture=fixture));put(out/"slots_private.json",slots)
    put(out/"question_meta_private.json",qmeta);put(out/"render_private.json",render)
    s=dict(SCOPE,status="step53b_confidence_pilot_locked_generation_pending",fixture=fixture,
        script_sha256=own(),protocol_sha256=dig(out/"protocol.json"),parent_lock_manifest_sha256=AP,
        episodes=len(index),questions=len(questions),physical_slots=len(slots),generation_authorization_required=len(slots),
        endpoint_model_calls=0,model_calls=0,endpoint_inference_authorized=False,evaluation_authorized=False,
        preview_review_self_attested=not fixture,preview_review_independently_verified=False,
        answer_key_values_decoded=0,folds_by_domain={d:{str(i):sum(1 for x in index if x["domain"]==d and fm[x["episode_id"]]==i) for i in range(5)} for d in DOMAINS},
        first_arm_counts=dict(collections.Counter(first.values())),visible_families=dict(family_counts),
        rendering_seconds={a:sum(x[a] for x in render.values()) for a in ("L","M")})
    put(out/"summary.json",s);return s,seal(out)
def take_lock(pin,preview,confirm):
    need(preview and confirm,"After actually viewing the six local previews, confirm review and local research")
    check_a(pin)
    need(not LOCK.exists(),"Step53B lock already exists; do not overwrite")
    with tempfile.TemporaryDirectory(dir=BASE,prefix=".step53b-") as t:
        d=Path(t)/"lock"
        s,h=create_lock(d,A,load(A/"questions.json"),load(A/"media_index.json"))
        need(s["physical_slots"]==CAP and s["visible_families"]=={k:20 for k in s["visible_families"]} and len(s["visible_families"])==12,"Panel count/family mismatch")
        need(not LOCK.exists(),"Lock appeared during build");d.rename(LOCK)
    return dict(s,lock_manifest_sha256=h)
def check_lock(d,pin,fixture=False):
    verify(d,pin);s=load(d/"summary.json");p=load(d/"protocol.json")
    need(p==dict(PROTOCOL,fixture=fixture) and s["protocol_sha256"]==dig(d/"protocol.json") and s["script_sha256"]==own() and s["fixture"]==fixture,"Lock protocol/script changed")
    slots=load(d/"slots_private.json");meta=load(d/"question_meta_private.json");render=load(d/"render_private.json")
    need(len(slots)==s["physical_slots"]==len(meta)*2 and (fixture or len(slots)==CAP),"Invalid locked slots")
    need([x["slot"] for x in slots]==list(range(1,len(slots)+1)),"Slot order mismatch")
    for a,b in zip(slots[::2],slots[1::2]):
        need(a["question_id"]==b["question_id"] and {a["arm"],b["arm"]}=={"L","M"},"Bad pair")
    return slots,meta,render
def num(v):return type(v) in (int,float) and math.isfinite(v)
def parse(response,arm):
    need(type(response) is dict and response.get("done") is True and response.get("model")==MODEL,"Response protocol/model mismatch")
    msg=response.get("message");need(isinstance(msg,dict),"Missing message")
    a=msg.get("content");need(isinstance(a,str),"Missing textual content");valid=len(a)==1 and a in LABELS
    # Unexpected thinking or truncation stays invalid.
    if msg.get("thinking") or response.get("done_reason")=="length":valid=False
    result=dict(answer=a if valid else None,valid=valid,selected_logprob=None,confidence=None,
                four_label_conditional=None,observed_label_mass=None,logprob_status="not_requested" if arm=="M" else "missing_or_unaligned")
    if arm=="L" and valid:
        lp=response.get("logprobs")
        if lp is None:lp=msg.get("logprobs")
        def exact_token(x,k):
            return isinstance(x,dict) and x.get("token")==k and ("bytes" not in x or x["bytes"]==list(k.encode()))
        # Same strict single-token alignment used by Step52B.2A.
        if isinstance(lp,list) and len(lp)==1 and exact_token(lp[0],a):
            x=lp[0];v=x.get("logprob")
            if num(v) and v<=0:
                result.update(selected_logprob=float(v),confidence=math.exp(v),logprob_status="aligned_selected")
                values={a:float(v)};good=True;t=x.get("top_logprobs");seen=set()
                if isinstance(t,list):
                    for z in t:
                        if not isinstance(z,dict):continue
                        label=z.get("token");ll=z.get("logprob")
                        if isinstance(label,str) and len(label)==1 and label in LABELS:
                            if not exact_token(z,label) or not num(ll) or ll>0 or label in seen or (label in values and abs(values[label]-ll)>1e-6):good=False
                            else:values[label]=float(ll)
                            seen.add(label)
                if good and set(values)==set(LABELS):
                    high=max(values.values());ratios={k:math.exp(vv-high) for k,vv in values.items()};den=sum(ratios.values())
                    logmass=high+math.log(den)
                    if logmass<=1e-6:
                        result.update(four_label_conditional=ratios[a]/den,observed_label_mass=math.exp(logmass),logprob_status="complete_exact_label_scores")
    for k in ("total_duration","load_duration","prompt_eval_count","prompt_eval_duration","eval_count","eval_duration"):
        v=response.get(k);result[k]=v if type(v) is int and v>=0 else None
    return result
def api(path,data=None):
    # Direct localhost HTTP, no redirects, proxies, retries, or network discovery.
    c=http.client.HTTPConnection("127.0.0.1",11434,timeout=240)
    try:
        c.request("POST" if data is not None else "GET",path,body=data,
                  headers={"Content-Type":"application/json"} if data is not None else {})
        r=c.getresponse();raw=r.read(8*1024*1024+1)
        need(r.status==200 and len(raw)<=8*1024*1024,"Local API HTTP/size failure: "+str(r.status))
        return raw
    finally:c.close()
def identity(provider):
    v=json.loads(provider("/api/version"));t=json.loads(provider("/api/tags"))
    need(v.get("version")==VERSION,"Ollama version changed")
    matches=[m for m in t.get("models",[]) if m.get("name")==MODEL or m.get("model")==MODEL]
    need(len(matches)==1 and matches[0].get("digest")==DIGEST,"Local model digest mismatch")
    return dict(tag=MODEL,digest=DIGEST,ollama_version=VERSION)
def execute(lock,out,lp,cap,provider=api,fixture=False,verbose=True):
    slots,meta,render=check_lock(lock,lp,fixture)
    need(cap==len(slots),"Exact authorization count required")
    need(not out.exists(),"Run exists. No retry or resume.")
    ident=identity(provider) # before first intent; no POST yet
    out.mkdir(mode=0o700)
    put(out/"authorization.json",dict(lock_manifest_sha256=lp,script_sha256=own(),attempt_slots=cap,model_identity=ident))
    done=0;charged=0;aligned_L=0;counts=collections.Counter();stop=None;batch=time.perf_counter()
    for slot in slots:
        i=slot["slot"];b=(lock/slot["request_file"]).read_bytes()
        need(sha(b)==slot["request_sha256"],"Locked request tampered")
        put(out/f"intent_{i:04d}.json",dict(slot=i,request_sha256=sha(b),arm=slot["arm"],question_id=slot["question_id"]))
        charged+=1;start=time.perf_counter();raw=None
        try:
            raw=provider("/api/chat",b)
            parsed=parse(json.loads(raw),slot["arm"]);state="generated"
        except (OSError,TimeoutError,http.client.HTTPException,ValueError,TypeError,KeyError) as e:
            # No exception message from payload in exported summary.
            parsed=None;state="failed";stop=type(e).__name__
        wall=time.perf_counter()-start
        rec=dict(slot=i,request_sha256=sha(b),status=state,wall_seconds=wall,
                 response_sha256=sha(raw) if raw is not None else None,parsed=parsed)
        # Raw responses private, sealed only if accessible; no export.
        if raw is not None:(out/f"response_{i:04d}.json").write_bytes(raw)
        put(out/f"receipt_{i:04d}.json",rec);counts[state]+=1
        if state=="generated":
            done+=1
            if slot["arm"]=="L" and parsed["confidence"] is not None:aligned_L+=1
        if charged==40 and aligned_L==0 and stop is None:stop="no_aligned_L_confidence_in_first_20"
        if verbose and (charged%20==0 or state!="generated"):
            print(json.dumps(dict(phase="paired_generation",charged=charged,generated=done,total=cap,answer_key_values_decoded=0)),flush=True)
        if stop:break
    if stop is None:
        try:need(identity(provider)==ident,"Post-run identity changed")
        except (ValueError,OSError,TimeoutError,http.client.HTTPException,TypeError,KeyError) as e:stop=type(e).__name__
    complete=charged==done==cap and stop is None
    s=dict(SCOPE,status="step53b_paired_generation_complete_evaluation_pending" if complete else "step53b_paired_generation_stopped_no_analysis",
        fixture=fixture,script_sha256=own(),lock_manifest_sha256=lp,protocol_sha256=dig(lock/"protocol.json"),
        model_identity=ident,authorized_attempt_slots=cap,charged_attempt_slots=charged,generated=done,
        unattempted_slots=cap-charged,result_counts=dict(counts),complete=complete,stop_reason=stop,aligned_L_confidence=aligned_L,
        wall_seconds_including_bookkeeping=time.perf_counter()-batch,answer_key_values_decoded=0,
        endpoint_inference_authorized=True,evaluation_authorized=False,model_calls=charged,endpoint_model_calls=charged)
    put(out/"summary.json",s);return dict(s,run_manifest_sha256=seal(out))
def boolwrong(arm,key):return arm["answer"]!=key
def rows_from(lock,run,lp,rp,gold,fixture=False):
    slots,meta,render=check_lock(lock,lp,fixture);verify(run,rp);rs=load(run/"summary.json")
    need(rs["complete"] is True and rs["generated"]==rs["charged_attempt_slots"]==len(slots) and rs["lock_manifest_sha256"]==lp and rs["script_sha256"]==own(),"Incomplete or changed run; evaluation prohibited")
    got={}
    for s in slots:
        i=s["slot"];r=load(run/f"receipt_{i:04d}.json");it=load(run/f"intent_{i:04d}.json")
        need(r["slot"]==it["slot"]==i and r["request_sha256"]==it["request_sha256"]==s["request_sha256"] and r["status"]=="generated","Receipt/intent mismatch")
        raw=(run/f"response_{i:04d}.json").read_bytes()
        need(sha(raw)==r["response_sha256"] and parse(json.loads(raw),s["arm"])==r["parsed"],"Response parse/replay mismatch")
        need(num(r["wall_seconds"]) and r["wall_seconds"]>0 and num(s["prepare_seconds"]) and s["prepare_seconds"]>=0,"Missing cost receipt")
        got[s["question_id"],s["arm"]]=dict(r["parsed"],cost=r["wall_seconds"]+s["prepare_seconds"],
                                            wall=r["wall_seconds"],prepare=s["prepare_seconds"],request_bytes=s["request_bytes"])
    key={x["question_id"]:x["answer"] for x in gold}
    need(len(key)==len(gold)==len(meta) and set(key)=={q["question_id"] for q in meta},"Gold join mismatch")
    eps={}
    for q in meta:
        k=key[q["question_id"]];need(isinstance(k,str) and len(k)==1 and k in LABELS,"Bad gold label")
        L=got[q["question_id"],"L"];M=got[q["question_id"],"M"]
        lc=L["answer"]==k;mc=M["answer"]==k
        # M invalid could be correct; L invalid could be wrong. No optimistic loss.
        h=(not lc) and (mc or not M["valid"])
        r=dict(q,L=L,M=M,key=k,Lcorrect=lc,Mcorrect=mc,harm=h,repair=(lc and M["valid"] and not mc),
               confidence=L["confidence"])
        ep=q["episode_id"];e=eps.setdefault(ep,dict(episode_id=ep,domain=q["domain"],fold=q["fold"],rows=[],render=render[ep]))
        e["rows"].append(r)
    need(all(len(e["rows"])==4 for e in eps.values()),"Incomplete episode")
    return list(eps.values())
def outcome(ep,mask,mode):
    # Mode direct has no extra routing overhead. pre has choice before any endpoint.
    rs=ep["rows"];render=ep["render"]
    anyL=any(mask);anyM=not all(mask)
    if mode=="paid":
        c=sum(r["L"]["cost"] for r in rs)+render["L"]+sum(r["M"]["cost"] for r,m in zip(rs,mask) if not m)+(render["M"] if anyM else 0)+.004
    else:
        c=sum(r["L" if m else "M"]["cost"] for r,m in zip(rs,mask))+(render["L"] if anyL else 0)+(render["M"] if anyM else 0)+(.004 if mode=="pre" else 0)
    return dict(cost=c,harm=int(any(m and r["harm"] for r,m in zip(rs,mask))),
        newly_wrong=sum(m and r["harm"] for r,m in zip(rs,mask)),
        correct=sum(r["Lcorrect"] if m else r["Mcorrect"] for r,m in zip(rs,mask)),
        accepted=sum(mask),base_cost=sum(r["M"]["cost"] for r in rs)+render["M"],
        direct_M_correct=sum(r["Mcorrect"] for r in rs))
def summarize(xs):
    n=len(xs);cost=sum(x["cost"] for x in xs);base=sum(x["base_cost"] for x in xs)
    return dict(episodes=n,correct=sum(x["correct"] for x in xs),direct_M_correct=sum(x["direct_M_correct"] for x in xs),
        harmed_episodes=sum(x["harm"] for x in xs),episode_harm_fraction=sum(x["harm"] for x in xs)/n,
        newly_wrong_worst_case=sum(x["newly_wrong"] for x in xs),L_answers=sum(x["accepted"] for x in xs),
        full_cost_seconds=cost,direct_M_cost_seconds=base,wall_saving_fraction=1-cost/base)
def choice(ep,t,mode,fams):
    if t is None:return [False]*4,"direct"
    if mode=="paid":return [r["L"]["valid"] and r["confidence"] is not None and r["confidence"]>=t for r in ep["rows"]],"paid"
    return [fams.get(r["family"],.5)>=t for r in ep["rows"]],"pre"
def family_fit(eps):
    n=collections.Counter();h=collections.Counter()
    for e in eps:
        for r in e["rows"]:n[r["family"]]+=1;h[r["family"]]+=r["harm"]
    return {f:1-(h[f]+1)/(v+2) for f,v in n.items()}
def oof(eps,budget,mode):
    allout=[];th={};active=set();scores={}
    for f in range(5):
        train=[e for e in eps if e["fold"]!=f];test=[e for e in eps if e["fold"]==f]
        need(train and test,"Empty cross-fit split")
        fams=family_fit(train);limit=math.floor(len(train)*budget+1e-9)
        choices=[]
        for t in (None,)+THRESHOLDS:
            xs=[outcome(e,*choice(e,t,mode,fams)) for e in train]
            if sum(x["harm"] for x in xs)<=limit:
                choices.append((sum(x["cost"] for x in xs),0 if t is None else 1,-(t or 0),t))
        _,_,_,t=min(choices,key=lambda x:x[:3]);th[str(f)]=t
        if t is not None:active.add(f)
        for e in test:
            for r in e["rows"]:scores[r["question_id"]]=fams.get(r["family"],.5)
            z=outcome(e,*choice(e,t,mode,fams));allout.append((e,z))
    return allout,th,active,scores
def oracle(eps,budget,mode):
    # At most k harmed episodes: compare cheapest safe and cheapest unrestricted within each episode.
    best=[];up=[]
    for i,e in enumerate(eps):
        opts=[outcome(e,m,mode) for m in itertools.product((False,True),repeat=4)]
        safe=min((x for x in opts if not x["harm"]),key=lambda x:(x["cost"],-x["correct"]))
        anybest=min(opts,key=lambda x:(x["cost"],x["harm"],-x["correct"]))
        best.append(safe);up.append((safe["cost"]-anybest["cost"],i,anybest))
    for delta,i,z in sorted(up,key=lambda x:(-x[0],x[1]))[:math.floor(len(eps)*budget+1e-9)]:
        if delta>0:best[i]=z
    return summarize(best)
def random_match(eps,active,target):
    def f(p):
        cost=0.;harm=0.;correct=0.;new=0.;accepted=0.
        for e in eps:
            if e["fold"] not in active:
                z=outcome(e,[False]*4,"direct");cost+=z["cost"];correct+=z["correct"];continue
            rs=e["rows"];elig=[r["L"]["valid"] and r["confidence"] is not None for r in rs]
            probs=[p if v else 0. for v in elig]
            cost+=e["render"]["L"]+sum(r["L"]["cost"] for r in rs)+.004
            cost+=sum((1-q)*r["M"]["cost"] for q,r in zip(probs,rs))+e["render"]["M"]*(1-math.prod(probs))
            harm+=1-math.prod(1-q for q,r in zip(probs,rs) if r["harm"])
            correct+=sum(q*r["Lcorrect"]+(1-q)*r["Mcorrect"] for q,r in zip(probs,rs))
            new+=sum(q for q,r in zip(probs,rs) if r["harm"])
            accepted+=sum(probs)
        return dict(cost=cost,expected_harmed_episodes=harm,expected_correct=correct,expected_newly_wrong=new,expected_L_answers=accepted)
    lo,hi=0.,1.
    if not f(hi)["cost"]-1e-8<=target<=f(lo)["cost"]+1e-8:return dict(available=False,reason="outside_same_active_fold_random_cost_range")
    for _ in range(65):
        p=(lo+hi)/2
        if f(p)["cost"]>target:lo=p
        else:hi=p
    p=(lo+hi)/2;z=f(p);need(abs(z["cost"]-target)<=max(1e-8,1e-10*target),"Random cost match failed");return dict(available=True,probability_L=p,**z)
def auc(pairs):
    # Higher score = predicted harm; average ranks handle ties.
    if not pairs:return None
    p=sorted(pairs);pos=sum(y for _,y in p);neg=len(p)-pos
    if not pos or not neg:return None
    i=0;rank_sum=0.
    while i<len(p):
        j=i+1
        while j<len(p) and p[j][0]==p[i][0]:j+=1
        rank_sum+=sum(y for _,y in p[i:j])*(i+1+j)/2
        i=j
    return (rank_sum-pos*(pos+1)/2)/(pos*neg)
def quantile(xs,p):
    if not xs:return None
    a=sorted(xs);i=(len(a)-1)*p;j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
def ci(xs):return [quantile(xs,.025),quantile(xs,.975)]
def bootstrap(eps,outmap,scoremap,draws=BOOT):
    groups=[[e for e in eps if e["domain"]==d] for d in DOMAINS]
    r=random.Random(seed("bootstrap",draws));saves=[];harm=[];aa=[]
    for _ in range(draws):
        es=[r.choice(g) for g in groups for _ in g];zs=[outmap[e["episode_id"]] for e in es]
        k=summarize(zs);saves.append(k["wall_saving_fraction"]);harm.append(k["episode_harm_fraction"])
        a=auc([(scoremap[x["question_id"]],x["harm"]) for e in es for x in e["rows"] if x["question_id"] in scoremap])
        if a is not None:aa.append(a)
    return dict(saving_percentile95=ci(saves),harm_percentile95=ci(harm),auc_percentile95=ci(aa),valid_auc_draws=len(aa),draws=draws)
def answer_only(eps):
    majority=rank=0
    def ranks(q):
        c=q["choices"];numeric=all(re.fullmatch(r"-?\d+",v) for v in c.values())
        return sorted(c,key=lambda k:(int(c[k]) if numeric else c[k].casefold(),k))
    for f in range(5):
        train=[r for e in eps if e["fold"]!=f for r in e["rows"]];test=[r for e in eps if e["fold"]==f for r in e["rows"]]
        cnt=collections.Counter(r["key"] for r in train);fam=collections.defaultdict(collections.Counter)
        for r in train:fam[r["family"]][ranks(r).index(r["key"])]+=1
        label=max(LABELS,key=lambda x:cnt[x])
        for r in test:
            majority+=r["key"]==label
            j=max(range(4),key=lambda i:fam[r["family"]][i]);rank+=ranks(r)[j]==r["key"]
    return dict(majority_choice_letter_correct=majority,family_option_rank_correct=rank,total_questions=sum(len(e["rows"]) for e in eps),no_image_vlm_calls=0,model_free=True)
def report(eps,draws=BOOT):
    m=summarize([outcome(e,[False]*4,"direct") for e in eps])
    l=summarize([outcome(e,[True]*4,"direct") for e in eps])
    rows=[r for e in eps for r in e["rows"]];total=len(rows)
    scores={r["question_id"]:1-r["confidence"] for r in rows if r["confidence"] is not None}
    cov=len(scores)/total
    out=dict(direct_M=m,direct_L=l,confidence_coverage=cov,valid_L=sum(r["L"]["valid"] for r in rows),valid_M=sum(r["M"]["valid"] for r in rows),
             four_label_scores=sum(r["L"]["four_label_conditional"] is not None for r in rows),
             adverse_questions=sum(r["harm"] for r in rows),adverse_episodes=sum(any(r["harm"] for r in e["rows"]) for e in eps),
             repair_questions=sum(r["repair"] for r in rows),answer_only=answer_only(eps),curves={},
             by_domain={},by_pair_order={},raw_aligned_confidence_harm_auc=auc([(scores[r["question_id"]],r["harm"]) for r in rows if r["question_id"] in scores]))
    for dom in DOMAINS:
        ee=[e for e in eps if e["domain"]==dom];rr=[r for e in ee for r in e["rows"]]
        out["by_domain"][dom]=dict(direct_M=summarize([outcome(e,[False]*4,"direct") for e in ee]),
            direct_L=summarize([outcome(e,[True]*4,"direct") for e in ee]),
            harm_auc=auc([(scores[r["question_id"]],r["harm"]) for r in rr if r["question_id"] in scores]),
            confidence_coverage=sum(r["confidence"] is not None for r in rr)/len(rr))
    out["cost_components"]={a:dict(
        receipt_wall_seconds=sum(r[a]["wall"] for r in rows),
        request_prepare_seconds=sum(r[a]["prepare"] for r in rows),
        once_per_episode_render_seconds=sum(e["render"][a] for e in eps),
        server_load_duration_seconds=sum(r[a]["load_duration"] or 0 for r in rows)/1e9,
        server_load_duration_missing=sum(r[a]["load_duration"] is None for r in rows),
        request_bytes=sum(r[a]["request_bytes"] for r in rows),
        prompt_eval_count=sum(r[a]["prompt_eval_count"] or 0 for r in rows),
        prompt_eval_count_missing=sum(r[a]["prompt_eval_count"] is None for r in rows)) for a in ("L","M")}
    for arm in ("L","M"):
        rr=[r for r in rows if r["first_arm"]==arm]
        out["by_pair_order"][arm+"_first"]=dict(questions=len(rr),mean_L_request_wall=statistics.mean(r["L"]["wall"] for r in rr),mean_M_request_wall=statistics.mean(r["M"]["wall"] for r in rr))
    for b in BUDGETS:
        k=str(round(100*b));pair,th,active,_=oof(eps,b,"paid");z=summarize([x for _,x in pair])
        pre,pt,_,ps=oof(eps,b,"pre");pz=summarize([x for _,x in pre])
        rnd=random_match(eps,active,z["full_cost_seconds"])
        row=dict(paid_oracle=oracle(eps,b,"paid"),pre_oracle=oracle(eps,b,"pre"),
                 paid_confidence=z,paid_thresholds_by_fold=th,active_folds=len(active),pre_family=pz,pre_thresholds_by_fold=pt,
                 paid_same_cost_random=rnd,paid_minus_random_expected_harm=(z["harmed_episodes"]-rnd["expected_harmed_episodes"]) if rnd["available"] else None)
        if k in ("5","10"):
            row["paid_bootstrap"]=bootstrap(eps,{e["episode_id"]:x for e,x in pair},scores,draws)
            row["pre_bootstrap"]=bootstrap(eps,{e["episode_id"]:x for e,x in pre},{q:1-v for q,v in ps.items()},draws)
            row["pre_family_harm_auc"]=auc([(1-ps[r["question_id"]],r["harm"]) for r in rows])
        out["curves"][k]=row
    a=out["curves"]["10"];r=a["paid_same_cost_random"];z=a["paid_confidence"]
    checks=dict(oracle_saving_at_least_10pct=a["paid_oracle"]["wall_saving_fraction"]>=.10,
      candidate_saving_at_least_10pct=z["wall_saving_fraction"]>=.10,
      candidate_harm_at_most_10pct=z["episode_harm_fraction"]<=.10,
      confidence_coverage_at_least_90pct=cov>=.90,
      random_gap_at_least_one_episode=r["available"] and r["expected_harmed_episodes"]-z["harmed_episodes"]>=1)
    direct=l["wall_saving_fraction"]>=.10 and l["episode_harm_fraction"]<=.10
    out["triage"]=dict(checks=checks,paid_candidate_all_checks_pass=all(checks.values()),direct_L_meets_observed_target=direct,
      decision="diagnose_direct_L_before_routing_claim" if direct else "repeatability_diagnostic_only_pending_separate_authorization" if all(checks.values()) else "stop_paid_confidence_variant_no_expansion",
      repeatability_pending=True,large_sample_authorized=False)
    return out
def collect(lp,rp,confirm):
    need(confirm,"Confirm separate local development evaluation")
    check_a(AP);check_lock(LOCK,lp);verify(RUN,rp)
    rs=load(RUN/"summary.json")
    need(rs["complete"] and rs["lock_manifest_sha256"]==lp and rs["generated"]==CAP,"No evaluation of incomplete run")
    need(not AN.exists(),"Analysis already exists")
    # Only now decode the sealed programmatic answer key.
    gold=load(A/"private_gold.json")
    eps=rows_from(LOCK,RUN,lp,rp,gold)
    results=report(eps)
    AN.mkdir(mode=0o700)
    put(AN/"protocol.json",dict(PROTOCOL,fixture=False))
    put(AN/"analysis.json",results)
    s=dict(SCOPE,status="step53b_confidence_pilot_analysis_complete",script_sha256=own(),protocol_sha256=dig(AN/"protocol.json"),
        parent_lock_manifest_sha256=AP,lock_manifest_sha256=lp,run_manifest_sha256=rp,
        episodes=len(eps),questions=sum(len(e["rows"]) for e in eps),answer_key_values_decoded=len(gold),
        source_acquisition_model_calls=CAP,model_calls=0,endpoint_model_calls=0,endpoint_inference_authorized=False,
        evaluation_authorized=True,analysis_sha256=dig(AN/"analysis.json"),triage=results["triage"])
    put(AN/"summary.json",s);return dict(s,analysis_manifest_sha256=seal(AN),primary_diagnostic=results["curves"]["10"],direct_M=results["direct_M"],direct_L=results["direct_L"])
def export(pin,confirm):
    need(confirm,"Confirm aggregate export")
    verify(AN,pin);s=load(AN/"summary.json");need(s["script_sha256"]==own() and s["analysis_sha256"]==dig(AN/"analysis.json"),"Analysis binding mismatch")
    p=BASE/(AN.name+"_aggregate.zip");need(not p.exists(),"Aggregate exists")
    data={k:(AN/k).read_bytes() for k in ("protocol.json","analysis.json")}
    data["summary.json"]=enc(dict(s,exported_source_manifest_sha256=pin))+b"\n"
    data["manifest.json"]=enc({k:sha(v) for k,v in data.items()})+b"\n"
    with p.open("xb") as f,zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in data.items():z.writestr(k,v)
    return dict(status="step53b_aggregate_export_complete",path=str(p),archive_sha256=dig(p),aggregate_manifest_sha256=sha(data["manifest.json"]),analysis_manifest_sha256=pin,model_calls=0)
def self_test():
    # Pure mocked endpoint; no A panel, network, or real results read.
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);src=root/"fixture";src.mkdir()
        index=[];questions=[];gold=[]
        for d in DOMAINS:
            for i in range(5):
                ep=f"fixture-{d}-{i}"
                im=Image.new("RGB",(1024,1024),(i*20+3,len(d)*10,100))
                raw=io.BytesIO();im.save(raw,format="PNG");raw=raw.getvalue();(src/f"{ep}.png").write_bytes(raw)
                x=dict(episode_id=ep,domain=d,files={"raw":f"{ep}.png"},sha256={"raw":sha(raw),"rgb":sha(b"RGBv1\0"+struct.pack(">QQ",1024,1024)+im.tobytes())})
                for a,side in (("L",128),("M",512)):
                    y=im.copy();y.thumbnail((side,side),Image.Resampling.LANCZOS);b=io.BytesIO();y.save(b,format="JPEG",quality=90);b=b.getvalue()
                    name=f"{ep}-{a}.jpg";(src/name).write_bytes(b);x["files"][a]=name;x["sha256"][a]=sha(b)
                index.append(x)
                for j in range(1,5):
                    qid=f"{ep}-q{j}";questions.append(dict(question_id=qid,episode_id=ep,position=j,question=f"What value is in row A, column W? Fixture {ep} {j}",choices=dict(zip(LABELS,("10","20","30","40")))))
                    gold.append(dict(question_id=qid,answer="A"))
        lk=root/"lock";s,lp=create_lock(lk,src,questions,index,True)
        slots=load(lk/"slots_private.json");mapping={(x["request_sha256"]):x for x in slots};posts=set()
        def mock(path,b=None):
            if path=="/api/version":return enc({"version":VERSION})
            if path=="/api/tags":return enc({"models":[{"name":MODEL,"digest":DIGEST}]})
            h=sha(b);need(path=="/api/chat" and h in mapping and h not in posts,"Unplanned/repeated mock POST");posts.add(h)
            a=mapping[h]["arm"];qid=mapping[h]["question_id"];bad=qid.endswith("q1") and a=="L";answer="B" if bad else "A"
            lpv=-3 if bad else -.02
            res=dict(model=MODEL,done=True,done_reason="stop",message=dict(content=answer),eval_count=2)
            if a=="L":res["logprobs"]=[dict(token=answer,logprob=lpv,top_logprobs=[dict(token=x,logprob=lpv if x==answer else -6.) for x in LABELS])]
            return enc(res)
        run=root/"run";r=execute(lk,run,lp,len(slots),mock,True,False)
        ep=rows_from(lk,run,lp,r["run_manifest_sha256"],gold,True);o=report(ep,20)
        need(r["complete"] and len(posts)==120 and o["adverse_episodes"]==15 and o["adverse_questions"]==15 and o["raw_aligned_confidence_harm_auc"]==1,"Mock truth/signal mismatch")
        need(auc([(0,True),(0,False)])==.5,"Ties AUC bug")
        # Hand-computed one-episode cost fixture: four L at 2 seconds,
        # four M at 5 seconds, 1 second L and 2 seconds M rendering.
        e=dict(episode_id="analytical",domain="table",fold=0,render=dict(L=1.,M=2.),
            rows=[dict(L=dict(cost=2.,valid=True),M=dict(cost=5.),confidence=.9,
                Lcorrect=not(i==0),Mcorrect=True,harm=i==0) for i in range(4)])
        z=oracle([e],0.,"paid")
        need(abs(z["full_cost_seconds"]-16.004)<1e-9 and z["harmed_episodes"]==0 and z["L_answers"]==3,"Paid oracle exact cost")
        target=9.004+4*5*.5+2*(1-.5**4)
        rr0=random_match([e],{0},target)
        need(rr0["available"] and abs(rr0["probability_L"]-.5)<1e-9 and abs(rr0["expected_harmed_episodes"]-.5)<1e-9,"Analytic random cost/episode harm")
        need(o["direct_M"]["correct"]==60 and o["direct_L"]["correct"]==45,"Accuracy bug")
        need(o["curves"]["0"]["paid_oracle"]["harmed_episodes"]==0 and o["curves"]["10"]["paid_oracle"]["harmed_episodes"]<=1,"Oracle risk budget bug")
        # exact token and malformed telemetry guards
        need(parse(dict(model=MODEL,done=True,message=dict(content="A "),logprobs=[]),"L")["valid"] is False,"Normalized invalid letter")
        need(parse(dict(model=MODEL,done=True,message=dict(content="A"),logprobs=[dict(token=" A",logprob=-.1)]),"L")["confidence"] is None,"Accepted nonexact token")
        need(parse(dict(model=MODEL,done=True,message=dict(content="A"),logprobs=[dict(token="A",bytes=[66],logprob=-.1)]),"L")["confidence"] is None,"Token bytes mismatch")
        need(parse(dict(model=MODEL,done=True,message=dict(content="A"),logprobs=[dict(token="A",logprob=-.1),dict(token="EOS",logprob=-.1)]),"L")["confidence"] is None,"Multiple token guard")
        def reject(f):
            try:f()
            except ValueError:return
            raise AssertionError("Expected guard rejection")
        reject(lambda:execute(lk,run,lp,len(slots),mock,True,False))
        f=lk/"request_0001.json";orig=f.read_bytes();f.write_bytes(orig+b" ");reject(lambda:check_lock(lk,lp,True));f.write_bytes(orig)
        # One transport failure consumes an intent, does not retry or continue.
        failed_posts=[]
        def broken(path,b=None):
            if path!="/api/chat":return mock(path,b)
            failed_posts.append(sha(b));raise TimeoutError()
        rr=execute(lk,root/"failed",lp,len(slots),broken,True,False)
        need(not rr["complete"] and rr["charged_attempt_slots"]==len(failed_posts)==1 and rr["unattempted_slots"]==119,"No-retry guard")
        reject(lambda:rows_from(lk,root/"failed",lp,rr["run_manifest_sha256"],gold,True))
    return dict(status="step53b_confidence_pilot_self_test_passed",script_sha256=own(),fixture_episodes=15,fixture_questions=60,mock_posts=120,
           failed_mock_attempts=1,exact_answer_and_token_guards=True,episode_crossfit=True,paired_cost_oracle=True,
           equal_cost_random_comparator=True,bootstrap=True,tamper_no_overwrite_guard=True,no_retry_guard=True,
           real_panel_opened=False,model_calls=0,judge_calls=0,network_requests=0)
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    a=sub.add_parser("lock");a.add_argument("--development-lock-manifest",required=True);a.add_argument("--confirm-preview-reviewed",action="store_true");a.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=sub.add_parser("run");a.add_argument("--lock-manifest",required=True);a.add_argument("--authorize-generation-calls",type=int,required=True);a.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=sub.add_parser("collect");a.add_argument("--lock-manifest",required=True);a.add_argument("--run-manifest",required=True);a.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=sub.add_parser("export");a.add_argument("--analysis-manifest",required=True);a.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    try:
        if a.cmd=="self-test":o=self_test()
        elif a.cmd=="lock":o=take_lock(a.development_lock_manifest,a.confirm_preview_reviewed,a.confirm_local_noncommercial_research)
        elif a.cmd=="run":
            need(a.confirm_local_noncommercial_research,"Independent explicit generation authorization required")
            need(os.environ.get("HF_HUB_OFFLINE")=="1","Require HF_HUB_OFFLINE=1")
            check_a(AP);o=execute(LOCK,RUN,a.lock_manifest,a.authorize_generation_calls)
        elif a.cmd=="collect":o=collect(a.lock_manifest,a.run_manifest,a.confirm_local_noncommercial_research)
        else:o=export(a.analysis_manifest,a.confirm_local_noncommercial_research)
        print(json.dumps(o,indent=2,allow_nan=False))
        return 0 if o.get("complete",True) else 2
    except (ValueError,KeyError,TypeError,OSError,AssertionError) as e:
        print("STEP53B STOPPED: "+str(e),file=sys.stderr);return 1
if __name__=="__main__":sys.exit(main())
