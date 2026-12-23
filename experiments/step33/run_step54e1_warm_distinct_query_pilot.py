#!/usr/bin/env python3
"""BAMO 54E.1: one bounded post-result development pilot, distinct future queries.
Preserves E0 stop; no WMA, old outcome reads, routing training or calibration/test.
"""
from __future__ import annotations
import argparse, base64, collections, datetime, importlib.util, io, json, math, random, statistics, sys, tempfile, time
from pathlib import Path

BASE=Path("results/step33")
LOCK=BASE/"bamo_step54e1_warm_distinct_query_lock_v1"
RUN=BASE/"bamo_step54e1_warm_distinct_query_run_v1"
AN=BASE/"bamo_step54e1_warm_distinct_query_analysis_v1"
E0=Path("experiments/step33/run_step54e0_low_harm_cost_smoke.py")
E0SHA="bd195ee79991c9ad0e98bbe63995c496eacde11a9ff0fe623a76e6e0fc1d5a69"
E0LOCK="15e194536410cd88739521caeda34035e2176555d80699dfaa713fbe718748e1"
E0RUN="49292648b876a0dc6d50a29dab9284ef9f9a16bdbaf2a9577f823dcd2dd590c9"
SALT="BAMO-Step54E1-2026-12-23-distinct-query-warm-post-result-v1"
SIDES=(512,256,192,128)
DOMAINS=("table","chart","spatial_grid")
N=16 # per domain, 48 scenes total
H=4
WARMUP=4
CAP=N*3*H*len(SIDES)+WARMUP
BOOT=2000
EPS=.10
SAVING=.10

def mod(path):
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest()!=E0SHA:raise ValueError("E0 helper hash mismatch")
    spec=importlib.util.spec_from_file_location("step54e1_e0_helper",path)
    x=importlib.util.module_from_spec(spec);sys.modules[spec.name]=x;spec.loader.exec_module(x)
    return x

# Keep all experimental settings explicit, pinned to E0 model/options.
def protocol(e,n,fixture):
    return dict(stage="54E.1",status="new_post_result_development_only",parent_E0_lock_manifest_sha256=E0LOCK,
      parent_E0_run_manifest_sha256=E0RUN,parent_E0_stop_preserved=True,helper_sha256=E0SHA,
      generator_sha256=e.GEN_SHA,salt=SALT+("-SELFTEST-ONLY" if fixture else ""),domains=list(DOMAINS),scenes_per_domain=n,H=H,
      sides=list(SIDES),warmup_slots=WARMUP,attempt_slots=3*n*H*4+WARMUP,
      model=e.MODEL,digest=e.DIGEST,ollama_version=e.VERSION,options=e.OPTIONS,logprobs=False,
      fixture_self_test=fixture,source="New deterministic procedural scenes, no historical media/data; not independent real-world data",
      purpose="Estimate whether fixed 256/192/128 tiers provide low observed episode harm with meaningful cost savings in warm distinct-query reads; no claim of dependence mechanism or deployable router.",
      order="Four unique non-scored warmup scenes (one per tier); then hash-ordered episodes. For each episode, tier blocks of four different stateless questions, same question order at every tier. Within each domain, a rotating Latin order balances tier positions exactly. No exact duplicate request bytes. Shared image within tier intentional; cache is not disabled or certified.",
      accounting="All recorded receipt wall time by tier plus measured one-time JPEG render and per-request body serialization. Equal common cost of all four warmup calls plus their render/body prep added in full to EVERY standalone arm as conservative shared startup charge. Report warm-only/with-common-startup and wall-only separately; no subtraction of returned load time. Synthetic generation, research logging and unrelated retention/write costs excluded; not production lifecycle cost.",
      reference="512px exact programmatic gold; M invalid and L wrong charged as potential harm, M valid wrong and L wrong not newly wrong. All invalid answers incorrect. Episode harm any new wrong in four questions.",
      integrity="No answer-key value parsing during run; byte hashing for lock integrity allowed. Evaluate only after entire run sealed; no retries/resume or replacing scenes.",
      triage="Require >=90% M accuracy overall and no post-warmup slot reporting load_duration >1s or missing load_duration, otherwise instrument/reference inadequate. A tier is not rejected only if observed episode harm <=10% and measured total saving including full common startup >=10%. Report every tier; no selection for test and no positive empirical gate. If none qualify, stop this low-harm fixed-tier premise at this pilot; if any qualify, fixed-tier saving alone is not a method contribution. No automatic further experiment.",
      statistical="Descriptive paired stratified episode bootstrap (2000 draws, fixed seed); one-sided 95% binomial upper bound only as illustrative under independent episodes, not a deployment guarantee. No confidence-based confirmation gate.",
      no_real_source=True,no_prior_endpoint_values=True,no_new_sketch=True,calibration_authorized=False,
      independent_test=False,primary_positive_evidence=False,further_endpoint_inference_authorized=False)

def keyhash(e,*x):return e.sha(e.encode([SALT,*x]))
def checked_schedule(e,slots,n):
    cap=3*n*H*4+WARMUP
    e.need(len(slots)==cap and [s["slot"] for s in slots]==list(range(1,cap+1)),"schedule count")
    e.need(len({s["request_sha256"] for s in slots})==cap,"duplicate body")
    e.need(all(s["warmup"]==(s["slot"]<=4) for s in slots),"warmup order")
    e.need({s["side"] for s in slots[:4]}==set(SIDES),"warmup coverage")
    byep=collections.defaultdict(list)
    for s in slots[4:]:byep[s["episode_id"]].append(s)
    e.need(len(byep)==3*n,"episode count")
    pos=collections.Counter()
    for ep,ss in byep.items():
        e.need(len(ss)==16 and len({x["question_id"] for x in ss})==4,"episode coverage")
        blocks=[ss[i:i+4] for i in range(0,16,4)]
        e.need({b[0]["side"] for b in blocks}==set(SIDES),"tier coverage")
        for j,b in enumerate(blocks):
            e.need(len({x["side"] for x in b})==1 and [x["question_id"] for x in b]==[x["question_id"] for x in blocks[0]],"block mismatch")
            pos[(b[0]["domain"],b[0]["side"],j)]+=1
    e.need(len(pos)==48 and set(pos.values())=={n//4},"Latin tier balance")

def create_lock(e,out,genpath,n=N,fixture=False):
    from PIL import Image
    e.need(n%4==0 and n>0,"scene count must balance Latin order")
    e.need(not out.exists() and out.parent.is_dir(),"lock exists or parent missing")
    g=e.generator(genpath)
    scene_salt=SALT+("-SELFTEST-ONLY" if fixture else "")
    blobs={};slots=[];keys={};render_rows=[];scenes=[]
    for d in DOMAINS:
        for i in range(n):
            ep=f"p54e1-{d}-{i+1:02d}"
            s=g.scene_for(ep,d,scene_salt)
            scenes.append((ep,d,s,g.render_scene(s),False))
    for i,side in enumerate(SIDES):
        ep=f"p54e1-warm-{side}";d=DOMAINS[i%3]
        s=g.scene_for(ep,d,scene_salt)
        scenes.append((ep,d,s,g.render_scene(s),True))
    e.need(len({e.sha(x[3]) for x in scenes})==len(scenes),"raw scene duplicate; no replacement")
    episode_meta={}
    for ep,d,s,raw,warm in scenes:
        qs,ks=g.queries(s,scene_salt)
        if not warm:
            e.need(len(qs)==len(ks)==4,"gold count")
            for q,k in zip(qs,ks):
                e.need(q["question_id"]==k["question_id"] and k["answer"] in "ABCD","gold pairing")
                keys[q["question_id"]]=k["answer"]
        qs=qs[:1] if warm else qs
        arms=(int(ep.rsplit("-",1)[-1]),) if warm else SIDES
        for side in arms:
            t=time.perf_counter()
            with Image.open(io.BytesIO(raw)) as im:
                im=im.convert("RGB");im.thumbnail((side,side),Image.Resampling.LANCZOS)
                buf=io.BytesIO();im.save(buf,format="JPEG",quality=90);jpeg=buf.getvalue()
            render=time.perf_counter()-t
            render_rows.append(dict(episode_id=ep,domain=d,side=side,warmup=warm,render_seconds=render,jpeg_bytes=len(jpeg),jpeg_sha256=e.sha(jpeg)))
            block=[]
            for q in qs:
                prompt=q["question"]+"\n"+"\n".join(k+". "+q["choices"][k] for k in "ABCD")+"\nReturn exactly one uppercase letter: A, B, C, or D. No explanation."
                t=time.perf_counter()
                body=e.encode(dict(model=e.MODEL,messages=[dict(role="user",content=prompt,images=[base64.b64encode(jpeg).decode("ascii")])],stream=False,think=False,truncate=False,shift=False,keep_alive="5m",options=e.OPTIONS))
                prep=time.perf_counter()-t
                name=f"{q['question_id']}_{side}.request.json"
                e.need(name not in blobs,"duplicate filename")
                blobs[name]=body
                block.append(dict(episode_id=ep,domain=d,side=side,warmup=warm,question_id=q["question_id"],request_file=name,
                    request_sha256=e.sha(body),request_bytes=len(body),body_seconds=prep))
            episode_meta.setdefault(ep,{})[side]=block
    for side in SIDES:slots.extend(episode_meta[f"p54e1-warm-{side}"][side])
    # Hash assign within-domain balanced cyclic order; hash order for actual episode sequence.
    ranks={}
    for d in DOMAINS:
        eps=sorted([ep for ep,dd,*r in scenes if dd==d and not r[-1]],key=lambda x:keyhash(e,"tier_rank",x))
        e.need(len(eps)==n,"domain balance")
        ranks.update({ep:i for i,ep in enumerate(eps)})
    for ep in sorted(ranks,key=lambda x:keyhash(e,"episode_order",x)):
        j=ranks[ep]%4
        for side in SIDES[j:]+SIDES[:j]:slots.extend(episode_meta[ep][side])
    slots=[dict(s,slot=i+1) for i,s in enumerate(slots)]
    checked_schedule(e,slots,n)
    e.need(len(keys)==3*n*4,"private key count")
    out.mkdir(mode=0o700,exist_ok=False)
    e.dump(out/"protocol.json",protocol(e,n,fixture))
    e.dump(out/"slots.json",slots)
    e.dump(out/"gold_private.json",keys)
    e.dump(out/"render_private.json",render_rows)
    for name,b in blobs.items():e.put(out/name,b)
    e.dump(out/"summary.json",dict(status="step54e1_locked_unauthorized",script_sha256=e.filehash(Path(__file__)),protocol_sha256=e.filehash(out/"protocol.json"),episodes=3*n,questions=3*n*4,attempt_slots=len(slots),warmup_slots=WARMUP,model_calls=0,endpoint_inference_authorized=False,parent_E0_stop_preserved=True,fixture=fixture))
    return e.seal(out)

def prior_stop(e):
    d=BASE/"bamo_step54e0_low_harm_cost_smoke_run_v1"
    # Only original manifest/aggregate summary; no individual historical receipts.
    e.need(e.filehash(d/"manifest.json")==E0RUN,"wrong E0 run pin")
    m=e.load(d/"manifest.json")
    e.need(e.filehash(d/"summary.json")==m["summary.json"],"E0 summary changed")
    s=e.load(d/"summary.json")
    e.need(s["complete"] is True and s["cost_action"]=="stop_instrument_tiers" and s["charged_attempt_slots"]==48,"E0 stop not preserved")

def validate_lock(e,lock,pin,n=N,fixture=False):
    e.verify(lock,pin)
    e.need(e.load(lock/"protocol.json")==protocol(e,n,fixture),"protocol mismatch")
    meta=e.load(lock/"summary.json");e.need(meta["script_sha256"]==e.filehash(Path(__file__)) and meta["fixture"]==fixture,"script/fixture mismatch")
    slots=e.load(lock/"slots.json");checked_schedule(e,slots,n);return slots

def execute(e,lock,out,pin,approval,n=N,fixture=False,provider=None):
    provider=provider or e.api
    slots=validate_lock(e,lock,pin,n,fixture)
    e.need(approval["authorized_calls"]==len(slots) and all(approval[k].strip() for k in ("reviewer","date","reference")),"authorization mismatch")
    datetime.date.fromisoformat(approval["date"])
    e.need(not out.exists() and out.parent.is_dir(),"run exists; no resume")
    bodies={s["request_file"]:(lock/s["request_file"]).read_bytes() for s in slots}
    e.need(all(e.sha(bodies[s["request_file"]])==s["request_sha256"] for s in slots),"body mismatch")
    e.identity(provider)
    out.mkdir(mode=0o700,exist_ok=False)
    e.dump(out/"authorization.json",dict(approval,lock_manifest_sha256=pin,script_sha256=e.filehash(Path(__file__))))
    done=0;stop=None
    for s in slots:
        i=s["slot"];e.dump(out/f"intent_{i:04d}.json",s)
        start=time.perf_counter();parsed=None
        try:
            parsed=e.parse(provider("/api/chat",bodies[s["request_file"]]));status="generated"
        except Exception as x:
            status="failed";stop=type(x).__name__
        r=dict(s,status=status,wall_seconds=time.perf_counter()-start,parsed=parsed)
        e.dump(out/f"receipt_{i:04d}.json",r);done+=1
        if (i%32)==0 or i==len(slots) or stop:
            print(json.dumps(dict(phase="warm_distinct_query",finalized=i,total=len(slots),status=status)),flush=True)
        if stop:break
    if stop is None:
        try:e.identity(provider)
        except Exception as x:stop=type(x).__name__
    complete=stop is None and done==len(slots)
    s=dict(status="step54e1_generation_complete_evaluation_pending" if complete else "step54e1_generation_stopped_no_evaluation",
        complete=complete,stop_reason=stop,lock_manifest_sha256=pin,script_sha256=e.filehash(Path(__file__)),fixture=fixture,
        charged_attempt_slots=done,authorized_attempt_slots=len(slots),answer_key_values_decoded_in_run=0,
        model_calls=done,judge_calls=0,external_network_requests=0,parent_E0_stop_preserved=True,
        calibration_authorized=False,independent_test=False,further_endpoint_inference_authorized=False)
    e.dump(out/"summary.json",s);rp=e.seal(out)
    print(json.dumps(dict(s,run_manifest_sha256=rp),indent=2))
    return complete,rp

def binomial_upper(k,n):
    if k==n:return 1.
    lo=0.;hi=1.
    for _ in range(80):
        m=(lo+hi)/2
        cdf=sum(math.comb(n,i)*m**i*(1-m)**(n-i) for i in range(k+1))
        if cdf>.05:lo=m
        else:hi=m
    return (lo+hi)/2
def percentile(x,p):
    z=sorted(x);j=(len(z)-1)*p;a=int(j);b=min(a+1,len(z)-1)
    return z[a]+(j-a)*(z[b]-z[a])

def evaluate(e,lock,run,out,lp,rp,n=N,fixture=False):
    slots=validate_lock(e,lock,lp,n,fixture)
    e.verify(run,rp);s=e.load(run/"summary.json")
    e.need(s["complete"] is True and s["lock_manifest_sha256"]==lp and s["script_sha256"]==e.filehash(Path(__file__)) and s["charged_attempt_slots"]==len(slots),"incomplete/wrong run")
    e.need(not out.exists() and out.parent.is_dir(),"analysis exists")
    rows=[]
    for slot in slots:
        r=e.load(run/f"receipt_{slot['slot']:04d}.json")
        e.need(all(r[k]==v for k,v in slot.items()) and r["status"]=="generated","receipt binding/status")
        e.need(math.isfinite(r["wall_seconds"]) and r["wall_seconds"]>0,"invalid receipt cost")
        rows.append(r)
    # Only here do we decode private keys, after a verified sealed complete run.
    keys=e.load(lock/"gold_private.json")
    render=e.load(lock/"render_private.json")
    rend={(r["episode_id"],r["side"]):r["render_seconds"] for r in render}
    e.need(len(keys)==3*n*4 and all(k in "ABCD" for k in keys.values()),"gold scope")
    warm=rows[:WARMUP];data=rows[WARMUP:]
    shared=sum(r["wall_seconds"]+r["body_seconds"]+rend[(r["episode_id"],r["side"])] for r in warm)
    loadbad=[r for r in data if r["parsed"]["load_duration"] is None or r["parsed"]["load_duration"]>1_000_000_000]
    qref={r["question_id"]:r for r in data if r["side"]==512}
    e.need(set(qref)==set(keys),"M coverage")
    eps=sorted({r["episode_id"] for r in data});domains={r["episode_id"]:r["domain"] for r in data}
    byep=collections.defaultdict(list)
    for r in data:byep[(r["episode_id"],r["side"])].append(r)
    metrics={}
    for ep in eps:
        for side in SIDES:
            rr=byep[(ep,side)]
            e.need(len(rr)==4,"four visit coverage")
            cor=harm=repair=invalid=0
            for r in rr:
                k=keys[r["question_id"]];a=r["parsed"]["answer"];m=qref[r["question_id"]]["parsed"]["answer"]
                cor+=a==k;invalid+=a is None
                if side!=512:
                    harm+=a!=k and (m==k or m is None)
                    repair+=a==k and m!=k
            w=sum(r["wall_seconds"] for r in rr)
            full=w+sum(r["body_seconds"] for r in rr)+rend[(ep,side)]
            metrics[(ep,side)]=dict(correct=cor,new_harm=harm,repair=repair,invalid=invalid,episode_harm=int(harm>0),wall=w,cost=full)
    mcor=sum(metrics[(ep,512)]["correct"] for ep in eps)
    reference_ok=mcor/(len(eps)*4)>=.90
    rng=random.Random(20261223)
    strata=[[ep for ep in eps if domains[ep]==d] for d in DOMAINS]
    samples=[[rng.choice(group) for group in strata for _ in group] for _ in range(BOOT)]
    summ={}
    for side in SIDES:
        rec=[metrics[(ep,side)] for ep in eps]
        total=lambda f:sum(x[f] for x in rec)
        m_cost=sum(metrics[(ep,512)]["cost"] for ep in eps)
        m_wall=sum(metrics[(ep,512)]["wall"] for ep in eps)
        savings=1-(total("cost")+shared)/(m_cost+shared)
        h=total("episode_harm");rate=h/len(eps)
        bs=[];bh=[]
        for sample in samples:
            mc=sum(metrics[(ep,512)]["cost"] for ep in sample)
            sc=sum(metrics[(ep,side)]["cost"] for ep in sample)
            bs.append(1-(sc+shared)/(mc+shared))
            bh.append(sum(metrics[(ep,side)]["episode_harm"] for ep in sample)/len(sample))
        def by_domain(d):
            r=[metrics[(ep,side)] for ep in eps if domains[ep]==d]
            return dict(episodes=len(r),correct=sum(x["correct"] for x in r),harmed_episodes=sum(x["episode_harm"] for x in r),newly_wrong=sum(x["new_harm"] for x in r))
        summ[str(side)]=dict(correct=total("correct"),questions=4*len(eps),invalid=total("invalid"),newly_wrong=total("new_harm"),repaired=total("repair"),harmed_episodes=h,episodes=len(eps),observed_episode_harm=rate,
          upper95_binomial_illustrative=binomial_upper(h,len(eps)),episode_harm_bootstrap_95_descriptive=[percentile(bh,.025),percentile(bh,.975)],
          wall_seconds=total("wall"),warm_render_body_and_wall_seconds=total("cost"),cost_with_common_startup=total("cost")+shared,
          wall_only_saving=1-total("wall")/m_wall,warm_saving=1-total("cost")/m_cost,full_saving_with_common_startup=savings,
          paired_episode_bootstrap_95_descriptive=[percentile(bs,.025),percentile(bs,.975)],
          by_domain={d:by_domain(d) for d in DOMAINS},
          triage_not_rejected=side!=512 and reference_ok and not loadbad and rate<=EPS and savings>=SAVING)
    candidates=[int(k) for k,v in summ.items() if v["triage_not_rejected"]]
    result=dict(status="step54e1_warm_distinct_query_analysis_complete",source_lock_manifest_sha256=lp,source_run_manifest_sha256=rp,
      script_sha256=e.filehash(Path(__file__)),new_model_calls=0,original_run_model_calls=len(rows),warmup_calls=4,scored_calls=len(data),
      procedural_development_episodes=len(eps),questions=len(keys),warmup_common_cost_seconds=shared,
      reference_quality_check_passed=reference_ok,unexpected_load_slots=len(loadbad),unexpected_load_guard_passed=not loadbad,
      by_side=summ,tiers_not_rejected=candidates,post_result_management_action="separate_method_justification_required_fixed_tier_not_novel" if candidates else "stop_new_low_harm_fixed_tier_premise_at_this_pilot",
      parent_E0_stop_preserved=True,prospective_independent_test=False,primary_positive_evidence=False,population_risk_guarantee=False,
      no_more_inference_authorized=True,calibration_authorized=False,read_only_existing_receipts=True,
      interpretation="Finite synthetic development panel, not independent real-world validity. Bootstrap conditional descriptive, binomial upper illustrative only. No new route or dependence model tested. No tier selected for a test.")
    out.mkdir(mode=0o700,exist_ok=False)
    e.dump(out/"summary.json",result);pin=e.seal(out)
    print(json.dumps(dict(result,analysis_manifest_sha256=pin),indent=2));return result

def self_test(e,genpath):
    with tempfile.TemporaryDirectory() as tmp:
        from contextlib import redirect_stdout
        d=Path(tmp);n=4
        lp=create_lock(e,d/"lock",genpath,n,True)
        # Simulate only receipts; never contact the local model. Use deterministic fake answer and timing.
        def provider(path,body=None):
            if path=="/api/version":return {"version":e.VERSION}
            if path=="/api/tags":return {"models":[{"name":e.MODEL,"digest":e.DIGEST}]}
            # Response answers intentionally unknown relative to key; do not read gold here.
            return dict(model=e.MODEL,done=True,message={"content":"A"},load_duration=0,prompt_eval_count=10)
        # Use a synthetic completed journal to verify end-to-end lock and guarded evaluation.
        with redirect_stdout(io.StringIO()):
            ok,rp=execute(e,d/"lock",d/"run",lp,dict(authorized_calls=196,reviewer="synthetic-only",date="2026-12-23",reference="self-test"),n,True,provider)
            e.need(ok,"synthetic receipt pipeline")
            res=evaluate(e,d/"lock",d/"run",d/"analysis",lp,rp,n,True)
        e.need(res["scored_calls"]==192 and res["warmup_calls"]==4 and not res["reference_quality_check_passed"],"synthetic quality guard")
        e.need(abs(binomial_upper(0,48)-(1-.05**(1/48)))<1e-10,"binomial crosscheck")
        e.need(res["tiers_not_rejected"]==[],"inadequate reference falsely passed")
    print(json.dumps(dict(status="step54e1_self_test_passed",synthetic_slots=196,balanced_schedule=True,sealed_run_then_gold_evaluation=True,reference_quality_guard=True,binomial_crosscheck=True,actual_model_calls=0),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--smoke-helper",type=Path,default=E0)
    sub=p.add_subparsers(dest="cmd",required=True)
    for name in ("self-test","lock"):
        a=sub.add_parser(name);a.add_argument("--generator",type=Path,default=Path("experiments/step33/prepare_step53a_programmatic_gold_development.py"))
    a=sub.add_parser("run");a.add_argument("--lock-manifest",required=True);a.add_argument("--authorize-calls",type=int,required=True);a.add_argument("--reviewer",required=True);a.add_argument("--approval-date",required=True);a.add_argument("--approval-reference",required=True);a.add_argument("--confirm-written-approval-772-synthetic-pilot-calls-and-programmatic-evaluation",action="store_true")
    a=sub.add_parser("analyze");a.add_argument("--lock-manifest",required=True);a.add_argument("--run-manifest",required=True)
    args=p.parse_args();e=mod(args.smoke_helper)
    if args.cmd=="self-test":self_test(e,args.generator)
    elif args.cmd=="lock":
        prior_stop(e)
        pin=create_lock(e,LOCK,args.generator)
        print(json.dumps(dict(status="step54e1_locked_unauthorized",lock_manifest_sha256=pin,new_scenes=48,questions=192,warmup_slots=4,scored_slots=768,required_calls=CAP,model_calls=0,endpoint_inference_authorized=False),indent=2))
    elif args.cmd=="run":
        prior_stop(e)
        e.need(args.confirm_written_approval_772_synthetic_pilot_calls_and_programmatic_evaluation and args.authorize_calls==CAP,"actual written approval of exactly 772 slots and evaluation required")
        ok,rp=execute(e,LOCK,RUN,args.lock_manifest,dict(authorized_calls=args.authorize_calls,reviewer=args.reviewer,date=args.approval_date,reference=args.approval_reference,programmatic_evaluation_approved=True))
        if ok:evaluate(e,LOCK,RUN,AN,args.lock_manifest,rp)
    else:
        prior_stop(e)
        e.need(e.load(RUN/"authorization.json").get("programmatic_evaluation_approved") is True,"evaluation not previously authorized")
        evaluate(e,LOCK,RUN,AN,args.lock_manifest,args.run_manifest)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError) as e:raise SystemExit("STEP54E1 STOPPED: "+str(e))
