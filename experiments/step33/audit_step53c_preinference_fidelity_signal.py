#!/usr/bin/env python3
"""BAMO Step53C: one final retrospective procedural pre-inference signal diagnostic.
NO endpoint calls or new sample creation. Separate feature lock and evaluation.
Read Step53A sealed L/M JPEGs, Step53B sealed request metadata and paired receipts.
Never decode private scene programs. Preserve failed paid cascade gate.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, itertools, json, math, os
from pathlib import Path
import random, sys, tempfile, time, zipfile
import numpy as np
from PIL import Image, __version__ as PILLOW

BASE=Path("results/step33")
A=BASE/"bamo_step53a_programmatic_gold_development_lock_v1"
BL=BASE/"bamo_step53b_confidence_lock_v1"
BR=BASE/"bamo_step53b_confidence_run_v1"
BA=BASE/"bamo_step53b_confidence_analysis_v1"
LOCK=BASE/"bamo_step53c_preinference_fidelity_lock_v1"
OUT=BASE/"bamo_step53c_preinference_fidelity_analysis_v1"
B_SRC=Path("experiments/step33/run_step53b_programmatic_confidence_pilot.py")
B_SHA="640c6e10855107d8537c9055b43c4d7393281f976535aab1d6665d838d40d585"
A_PIN="78357082d453d92db75a669555a8c4dd4286812f381f95d35e6f948b1370652a"
BL_PIN="3e07dfc5e95a56f5358b382ce83253099550e3ea012b4a993173041bef091236"
BR_PIN="7a1b1e38f7a8a2d17e53786a6cd21ff167b8f4b63361ae6a54d84c57c38af01e"
BA_PIN="a4d5fb2ff1d486677ecf455ca18c43d80714d12d00c8794b69b4edbfc144c724"
BA_ANALYSIS_SHA="bff08f4700f53458d6f4bc567666c8607962c87023718ede3b654552014cfb0c"
DOMAINS=("chart","spatial_grid","table")
FAMILIES=("absolute_difference","bar_value","cell_color","cell_shape","cell_value","column_membership",
          "column_min_row","matching_position","neighbor_shape","row_max_column","subset_max_label","subset_min_label")
FEATURES=("rgb_mae","gradient_mae","strong_edge_lost_fraction","log_L_over_M_jpeg_bytes")
THRESHOLDS=tuple(i/40 for i in range(41))
BUDGETS=(0.,.05,.10,.15,.20)
L2=.05; ITER=1000; BOOT=2000
SALT="BAMO-Step53C-preinference-fidelity-final-procedural-development-2026-12-22-v1"
FLAGS=dict(development_only=True,retrospective=True,post_development_pivot=True,synthetic_procedural_only=True,
    paid_confidence_variant_failed_stop_preserved=True,prior_failed_gates_preserved=True,
    prior_60_seed_episodes_quarantined=True,no_further_procedural_routing_tuning=True,
    model_calls=0,endpoint_model_calls=0,judge_calls=0,network_requests=0,network_downloads=0,
    new_endpoint_inference_authorized=False,endpoint_inference_authorized=False,
    large_sample_collection_authorized=False,additional_generation_authorized=False,
    calibration_authorized=False,primary_evaluated=False,primary_positive_evidence=False,
    prospective_evidence=False,risk_guarantee_claimed=False,method_frozen_for_new_test=False,
    independent_replication=False,independent_human_gold=False,real_data_qualification=False,
    historical_independence_certified=False,pretraining_exposure_certified=False,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
    individual_features_or_predictions_exported=False,private_scene_programs_decoded=False,
    original_results_changed=False,original_labels_changed=False,source_dataset_modified=False,
    new_samples_selected=0,new_sketch_writes=0,other_historical_endpoint_values_read=0)
PROTOCOL=dict(stage="Step53C",scope="One final user-approved no-call procedural development diagnostic; no new samples, no test or independent calibration. Features designed after Step53B aggregate results were known.",
    stage53a_manifest=A_PIN,stage53b_lock_manifest=BL_PIN,stage53b_run_manifest=BR_PIN,
    stage53b_analysis_manifest=BA_PIN,stage53b_script_sha256=B_SHA,stage53b_analysis_sha256=BA_ANALYSIS_SHA,
    feature_names=list(FEATURES),question_families=list(FAMILIES),salt=SALT,
    feature_rule="Use only exact sealed L and M JPEGs and byte counts. Decode M RGB 512x512, enlarge L RGB 128x128 to 512x512 via Pillow LANCZOS. RGB absolute error mean /255; grayscale horizontal and vertical first-difference magnitude residual mean /255; pooled fraction of M gradients >=24 for which L gradients <12 (zero if no strong gradients); log(L JPEG bytes/M JPEG bytes). No scene program, gold, OCR, query-specific known layout, endpoint output or model call. Store all four scalars once per image before evaluation.",
    model_rule="Two fixed models: family-only ridge logistic control and family plus all four media features additive primary. One-hot 12 visible question families; media means/std computed only on unique training episodes, zero-variance std becomes 1, clip z to [-5,5]. Average logistic loss with L2=0.05 on nonintercept coefficients, fixed 1000 full-batch gradient steps, deterministic safe step 1/(0.25*mean squared design row norm + L2). No feature/model/hyperparameter search, no domain-only gate.",
    risk_rule="Reuse exact Step53B worst-case harm: L wrong/invalid and M correct or M unknown/invalid. Episode harmed if any routed L question harmed. Pre-inference route cannot inspect L outcome, no fallback or confidence probe; observed invalid counts as incorrect.",
    split_rule="Reuse the five existing stratified episode folds. Each outer fold: inner four leave-one-fold-out fits on the other four folds produce training OOF risks; choose exact threshold on those inner risks only, then fit all outer train folds, predict held-out fold once. No test fold in standardization, fitting or threshold selection. Direct M bypass is candidate. Choose least observed training full cost with harmed episodes <=floor(budget*n_train), ties prefer direct M then stricter threshold. Thresholds on harm probability <=t.",
    threshold_grid=list(THRESHOLDS),risk_budgets=list(BUDGETS),ridge_L2=L2,gradient_steps=ITER,
    cost_rule="Replay Step53B measured request wall+body prep; family-only active pre-route pays used tier render(s) once and 1ms/question overhead. Fidelity-active pre-route pays BOTH L/M render costs once for its metadata plus measured feature extraction (reads/verifies/decodes JPEGs), even if only one representation used; 1ms/question decision overhead also charged. A fold-level direct M bypass pays only M. No extra inference. L receipts telemetry-on, actual no-telemetry L cost unknown. Timing reconstructed on observed serial trace, not production or measured repeated runtime. Excludes offline training/journal I/O and original procedural scene generation.",
    comparator_rule="Primary fixed fidelity model vs same-fit family-only and previous Step53B family policy. Analytic matched expected full cost random pre-routing on same active folds; random per-question L probability p independent, M otherwise. Charge each used render in expectation; random has no fidelity features or feature cost. Inactive folds direct M. Expected harmed episodes 1-product(1-p) over observed harmful questions; not significance. If monotonic cost bracket unavailable mark unavailable.",
    oracle_rule="Report previous optimistic pre-inference Oracle unchanged and additional all-active fidelity-cost Oracle: enumerate all 16 masks per episode with both renders+feature overhead always charged, then best safe vs unrestricted cost under integer episode harm budget.",
    auc_rule="Nested out-of-fold risk score AUC for each model; paired AUC difference, full-cost saving/harm difference, 95% stratified episode bootstrap with 2000 deterministic draws, fixed OOF predictions/thresholds not refit; descriptive conditional intervals only.",
    continuation_rule="At 10% observed episode harm budget, require fidelity strategy saving >=10%, harm <=10%, and >=1 fewer harmed episode than equal expected cost random. Also require incremental observed feasibility vs nested family-only (strictly smaller full cost, no higher episode harm), otherwise no claim of incremental fidelity value. 5% secondary; report all. Even on success NO more procedural routing tuning, no large sample authorization: independently qualify real data and design new prospective protocol. On failure stop both current paid and pre-inference procedural variants; do not change thresholds or mine further features on this panel.",
    real_data_track="Visual7W or other real data remains separately unqualified; no license, overlap, gold or pretraining claim. Original image access needed to prepare both tiers. This is not irreversible query-blind storage selection or a novel calibrated method.",**FLAGS)

def need(x,m):
    if not x:raise ValueError(m)
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def dig(p):return sha(p.read_bytes())
def own():return dig(Path(__file__))
def read(p):return json.loads(p.read_bytes())
def put(p,x):
    with p.open("xb") as f:
        f.write(enc(x)+b"\n");f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def seal(d):
    put(d/"manifest.json",{p.name:dig(p) for p in sorted(d.iterdir()) if p.name!="manifest.json"})
    return dig(d/"manifest.json")
def verify(d,pin):
    mp=d/"manifest.json"
    need(d.is_dir() and not d.is_symlink() and mp.is_file() and not mp.is_symlink() and dig(mp)==pin,"Missing/changed manifest "+str(d))
    m=read(mp);need(set(m)=={p.name for p in d.iterdir() if p.name!="manifest.json"},"Manifest coverage")
    for k,v in m.items():
        p=d/k;need(Path(k).name==k and p.is_file() and not p.is_symlink() and dig(p)==v,"Bad member "+k)
    return m
def load_b():
    need(B_SRC.is_file() and not B_SRC.is_symlink() and dig(B_SRC)==B_SHA,"Exact Step53B script required")
    spec=importlib.util.spec_from_file_location("_bamo53c_b",B_SRC)
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);return b
def lineage(b,pin):
    need(pin==BA_PIN,"Wrong Step53B analysis manifest")
    verify(BA,pin);s=read(BA/"summary.json");a=read(BA/"analysis.json")
    need(s["status"]=="step53b_confidence_pilot_analysis_complete" and s["script_sha256"]==B_SHA and
         s["parent_lock_manifest_sha256"]==A_PIN and s["lock_manifest_sha256"]==BL_PIN and s["run_manifest_sha256"]==BR_PIN and
         s["source_acquisition_model_calls"]==480 and s["episodes"]==60 and s["questions"]==240 and
         dig(BA/"analysis.json")==s["analysis_sha256"]==BA_ANALYSIS_SHA and
         s["triage"]==a["triage"] and a["triage"]["decision"]=="stop_paid_confidence_variant_no_expansion" and
         a["triage"]["paid_candidate_all_checks_pass"] is False,"Previous failure/scope not preserved")
    b.check_a(A_PIN);_,meta,render=b.check_lock(BL,BL_PIN)
    # Bind run manifest + summary without opening per-item generation receipts at feature lock.
    mp=BR/"manifest.json";need(mp.is_file() and not mp.is_symlink() and dig(mp)==BR_PIN,"Run manifest mismatch")
    m=read(mp);need(dig(BR/"summary.json")==m["summary.json"],"Run summary mismatch")
    rs=read(BR/"summary.json");need(rs["complete"] and rs["charged_attempt_slots"]==rs["generated"]==480 and rs["lock_manifest_sha256"]==BL_PIN,"Run incomplete")
    return a,meta,render
def feature_pair(lb,mb):
    with Image.open(io.BytesIO(lb)) as l,Image.open(io.BytesIO(mb)) as m:
        need(l.format==m.format=="JPEG" and l.size==(128,128) and m.size==(512,512),"Wrong JPEG geometry")
        l=l.convert("RGB").resize((512,512),Image.Resampling.LANCZOS);m=m.convert("RGB")
        x=np.asarray(l,dtype=np.float64);y=np.asarray(m,dtype=np.float64)
        rgb=float(np.abs(x-y).mean()/255)
        x=np.asarray(l.convert("L"),dtype=np.float64);y=np.asarray(m.convert("L"),dtype=np.float64)
        xa=[np.abs(np.diff(x,axis=i)) for i in (0,1)]
        ya=[np.abs(np.diff(y,axis=i)) for i in (0,1)]
        gradient=float(sum(np.abs(u-v).sum() for u,v in zip(xa,ya))/sum(u.size for u in xa)/255)
        strong=sum(int((v>=24).sum()) for v in ya)
        lost=sum(int(((v>=24)&(u<12)).sum()) for u,v in zip(xa,ya))
        return [rgb,gradient,lost/strong if strong else 0.,math.log(len(lb)/len(mb))]
def extract(index):
    out={}
    for x in sorted(index,key=lambda x:x["episode_id"]):
        t=time.perf_counter()
        lb=(A/x["files"]["L"]).read_bytes();mb=(A/x["files"]["M"]).read_bytes()
        need(sha(lb)==x["sha256"]["L"] and sha(mb)==x["sha256"]["M"],"Media hash mismatch")
        f=feature_pair(lb,mb);dt=time.perf_counter()-t
        need(all(math.isfinite(v) for v in f) and dt>0,"Nonfinite feature or missing time")
        ep=x["episode_id"];need(ep not in out,"Duplicate media")
        out[ep]=dict(domain=x["domain"],values=f,feature_seconds=dt)
    return out
def feature_lock(pin,confirm):
    need(confirm,"Confirm one final no-inference developmental analysis")
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Require HF_HUB_OFFLINE=1")
    need(PILLOW=="13.0.0","Pillow 13.0.0 required")
    b=load_b();_,meta,_=lineage(b,pin)
    need(not LOCK.exists(),"Lock exists: no repeat or feature retuning")
    index=read(A/"media_index.json");out=extract(index)
    need(len(out)==60 and len(meta)==240 and set(out)=={x["episode_id"] for x in meta},"Panel mismatch")
    need(all(out[x["episode_id"]]["domain"]==x["domain"] and x["family"] in FAMILIES for x in meta),"Media/family join")
    with tempfile.TemporaryDirectory(dir=BASE,prefix=".step53c-features-") as td:
        d=Path(td)/"lock";d.mkdir(mode=0o700)
        put(d/"protocol.json",PROTOCOL)
        put(d/"features_private.json",out)
        s=dict(FLAGS,status="step53c_preinference_fidelity_features_locked_evaluation_pending",script_sha256=own(),
            protocol_sha256=dig(d/"protocol.json"),stage53b_analysis_manifest_sha256=pin,
            features_sha256=dig(d/"features_private.json"),episodes=60,questions=240,feature_dimension=4,
            feature_compute_seconds=sum(x["feature_seconds"] for x in out.values()),
            pillow_version=PILLOW,numpy_version=np.__version__,step53b_individual_receipts_decoded=0,
            answer_key_values_decoded=0,evaluation_authorized=False)
        put(d/"summary.json",s);h=seal(d)
        need(not LOCK.exists(),"Lock appeared during extraction");d.rename(LOCK)
    return dict(s,feature_lock_manifest_sha256=h)
def check_lock(pin):
    verify(LOCK,pin);s=read(LOCK/"summary.json");p=read(LOCK/"protocol.json")
    need(s["script_sha256"]==own() and s["protocol_sha256"]==dig(LOCK/"protocol.json") and p==PROTOCOL and s["stage53b_analysis_manifest_sha256"]==BA_PIN and s["features_sha256"]==dig(LOCK/"features_private.json") and s["numpy_version"]==np.__version__ and s["pillow_version"]==PILLOW,"Feature lock changed")
    return read(LOCK/"features_private.json")
def flatten(eps):
    return [(e,r) for e in eps for r in e["rows"]]
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))
def train_predict(train,test,features,mode):
    # Feature scaling by unique training episode only, not evaluation distribution.
    if mode=="fidelity":
        vals=np.array([features[e["episode_id"]]["values"] for e in train],dtype=np.float64)
        mean=vals.mean(axis=0);sd=vals.std(axis=0);sd[sd<1e-12]=1
    def design(eps):
        x=[]
        for e,r in flatten(eps):
            z=[1.]+[float(r["family"]==f) for f in FAMILIES]
            if mode=="fidelity":
                v=np.array(features[e["episode_id"]]["values"],dtype=np.float64)
                z+=np.clip((v-mean)/sd,-5.,5.).tolist()
            x.append(z)
        return np.array(x,dtype=np.float64)
    xt=design(train);yt=np.array([float(r["harm"]) for e,r in flatten(train)])
    xv=design(test)
    need(len(xt)>0 and len(xv)>0 and set(e["episode_id"] for e in train).isdisjoint(e["episode_id"] for e in test),"Train/test episode leakage")
    w=np.zeros(xt.shape[1],dtype=np.float64)
    step=1/(.25*float((xt*xt).sum(axis=1).mean())+L2)
    for _ in range(ITER):
        g=xt.T@(sigmoid(xt@w)-yt)/len(yt)
        g[1:]+=L2*w[1:]
        w-=step*g
    score=sigmoid(xv@w)
    need(np.isfinite(score).all(),"Nonfinite prediction")
    return {r["question_id"]:float(v) for (_,r),v in zip(flatten(test),score)}
def nested_predictions(eps,features,mode):
    outer={};inner_by_fold={}
    for f in range(5):
        train=[e for e in eps if e["fold"]!=f];test=[e for e in eps if e["fold"]==f]
        need(train and test,"Empty fold")
        inner={}
        for g in range(5):
            if g==f:continue
            tr=[e for e in train if e["fold"]!=g];te=[e for e in train if e["fold"]==g]
            p=train_predict(tr,te,features,mode)
            need(set(inner).isdisjoint(p),"Repeated inner prediction");inner.update(p)
        need(len(inner)==len(flatten(train)),"Missing inner predictions")
        inner_by_fold[f]=inner
        p=train_predict(train,test,features,mode)
        need(set(outer).isdisjoint(p),"Repeated outer prediction");outer.update(p)
    need(len(outer)==len(flatten(eps)),"Missing held-out predictions")
    return outer,inner_by_fold
def outcome(b,e,mask,mode,features):
    if mode=="bypass":return b.outcome(e,[False]*4,"direct")
    x=b.outcome(e,mask,"pre")
    if mode=="fidelity":
        x["cost"]+=features[e["episode_id"]]["feature_seconds"]
        if not any(mask):x["cost"]+=e["render"]["L"]
        if all(mask):x["cost"]+=e["render"]["M"]
    return x
def choose(b,e,score,t,mode,features):
    if t is None:return outcome(b,e,[False]*4,"bypass",features)
    mask=[score[r["question_id"]]<=t for r in e["rows"]]
    return outcome(b,e,mask,mode,features)
def policy(b,eps,feature,mode,outer,inner,budget):
    result={};threshold={};active=set()
    for f in range(5):
        train=[e for e in eps if e["fold"]!=f];test=[e for e in eps if e["fold"]==f]
        limit=math.floor(len(train)*budget+1e-9)
        opts=[]
        for t in (None,)+THRESHOLDS:
            xs=[choose(b,e,inner[f],t,mode,feature) for e in train]
            if sum(x["harm"] for x in xs)<=limit:
                opts.append((sum(x["cost"] for x in xs),0 if t is None else 1,t if t is not None else -1,t))
        _,_,_,t=min(opts,key=lambda a:a[:3]);threshold[str(f)]=t
        if t is not None:active.add(f)
        for e in test:result[e["episode_id"]]=choose(b,e,outer,t,mode,feature)
    return result,threshold,active
def random_match(b,eps,active,target):
    es=[e for e in eps if e["fold"] in active]
    slope=sum(r["L"]["cost"]-r["M"]["cost"] for e in es for r in e["rows"])
    max_derivative=slope+4*sum(e["render"]["L"] for e in es)
    if es and max_derivative>=0:return dict(available=False,reason="random_cost_monotonicity_not_certified")
    def expected(p):
        cost=harm=correct=new=accept=0.
        for e in eps:
            if e["fold"] not in active:
                x=b.outcome(e,[False]*4,"direct");cost+=x["cost"];correct+=x["correct"];continue
            rr=e["rows"]
            cost+=sum(p*r["L"]["cost"]+(1-p)*r["M"]["cost"] for r in rr)
            cost+=e["render"]["L"]*(1-(1-p)**4)+e["render"]["M"]*(1-p**4)+.004
            k=sum(r["harm"] for r in rr)
            harm+=1-(1-p)**k;new+=p*k
            correct+=sum(p*r["Lcorrect"]+(1-p)*r["Mcorrect"] for r in rr);accept+=4*p
        return dict(full_cost_seconds=cost,expected_harmed_episodes=harm,expected_correct=correct,expected_newly_wrong=new,expected_L_answers=accept)
    lo,hi=0.,1.
    if not expected(hi)["full_cost_seconds"]-1e-8<=target<=expected(lo)["full_cost_seconds"]+1e-8:
        return dict(available=False,reason="outside_equal_expected_full_cost_range")
    for _ in range(65):
        p=(lo+hi)/2
        if expected(p)["full_cost_seconds"]>target:lo=p
        else:hi=p
    p=(lo+hi)/2;z=expected(p)
    need(abs(z["full_cost_seconds"]-target)<=max(1e-8,target*1e-10),"Random cost match error")
    return dict(available=True,p_L=p,**z)
def oracle(b,eps,features,budget):
    safe=[];improvements=[]
    for i,e in enumerate(eps):
        vals=[outcome(b,e,m,"fidelity",features) for m in itertools.product((False,True),repeat=4)]
        z=min((x for x in vals if not x["harm"]),key=lambda x:(x["cost"],-x["correct"]))
        zz=min(vals,key=lambda x:(x["cost"],x["harm"],-x["correct"]))
        safe.append(z);improvements.append((z["cost"]-zz["cost"],i,zz))
    for delta,i,z in sorted(improvements,key=lambda x:(-x[0],x[1]))[:math.floor(len(eps)*budget+1e-9)]:
        if delta>0:safe[i]=z
    return b.summarize(safe)
def seed(*args):return int(sha(enc([SALT,*args])),16)
def auc(b,eps,score):return b.auc([(score[r["question_id"]],r["harm"]) for e,r in flatten(eps)])
def bootstrap(b,eps,pf,pc,of,oc,draws=BOOT):
    groups=[[e for e in eps if e["domain"]==d] for d in DOMAINS]
    need(all(groups),"Domain empty")
    rng=random.Random(seed("bootstrap",draws))
    vals=collections.defaultdict(list)
    for _ in range(draws):
        es=[rng.choice(g) for g in groups for _ in g]
        af=auc(b,es,pf);ac=auc(b,es,pc)
        if af is not None and ac is not None:
            vals["auc_family"].append(af);vals["auc_fidelity"].append(ac);vals["auc_difference"].append(ac-af)
        f=b.summarize([of[e["episode_id"]] for e in es]);c=b.summarize([oc[e["episode_id"]] for e in es])
        vals["family_saving"].append(f["wall_saving_fraction"]);vals["fidelity_saving"].append(c["wall_saving_fraction"])
        vals["saving_difference"].append(c["wall_saving_fraction"]-f["wall_saving_fraction"])
        vals["family_harm"].append(f["episode_harm_fraction"]);vals["fidelity_harm"].append(c["episode_harm_fraction"])
        vals["harm_difference"].append(c["episode_harm_fraction"]-f["episode_harm_fraction"])
    return dict(draws=draws,valid_auc_draws=len(vals["auc_difference"]),percentile95={k:b.ci(v) for k,v in vals.items()})
def report(b,eps,features,old,draws=BOOT):
    need(set(features)=={e["episode_id"] for e in eps},"Feature/episode join")
    need(all(len(e["rows"])==4 and e["domain"]==features[e["episode_id"]]["domain"] for e in eps),"Feature/media join")
    pred={}
    for mode in ("family","fidelity"):pred[mode]=nested_predictions(eps,features,mode)
    pf,inf=pred["family"];pc,inc=pred["fidelity"]
    af=auc(b,eps,pf);ac=auc(b,eps,pc)
    out=dict(episodes=len(eps),questions=len(flatten(eps)),
        nested_family_harm_auc=af,nested_fidelity_harm_auc=ac,paired_auc_difference=ac-af if af is not None and ac is not None else None,
        by_domain_auc={d:{m:auc(b,[e for e in eps if e["domain"]==d],p) for m,p in (("family",pf),("fidelity",pc))} for d in DOMAINS},
        cost_components=dict(once_per_episode_feature_seconds=sum(x["feature_seconds"] for x in features.values()),policy_overhead_seconds_per_query=.001,
            both_tier_render_seconds_for_all_episodes=sum(e["render"]["L"]+e["render"]["M"] for e in eps)),
        direct_M=b.summarize([outcome(b,e,[False]*4,"bypass",features) for e in eps]),
        feature_distribution={k:dict(mean=float(np.mean([v["values"][i] for v in features.values()])),std=float(np.std([v["values"][i] for v in features.values()]))) for i,k in enumerate(FEATURES)},
        curves={})
    for budget in BUDGETS:
        key=str(round(100*budget))
        f,ft,fa=policy(b,eps,features,"family",pf,inf,budget)
        c,ct,ca=policy(b,eps,features,"fidelity",pc,inc,budget)
        fs=b.summarize(list(f.values()));cs=b.summarize(list(c.values()))
        rand=random_match(b,eps,ca,cs["full_cost_seconds"])
        row=dict(nested_family=fs,nested_fidelity=cs,thresholds_family=ft,thresholds_fidelity=ct,
            family_active_folds=len(fa),fidelity_active_folds=len(ca),paid_confidence_previous=old["curves"][key]["paid_confidence"],
            pre_family_previous=old["curves"][key]["pre_family"],pre_oracle_previous=old["curves"][key]["pre_oracle"],
            all_active_fidelity_cost_oracle=oracle(b,eps,features,budget),
            same_cost_pre_random=rand,
            fidelity_minus_random_expected_harm=cs["harmed_episodes"]-rand["expected_harmed_episodes"] if rand["available"] else None,
            incremental_wall_saving_fraction=cs["wall_saving_fraction"]-fs["wall_saving_fraction"],
            incremental_harmed_episodes=cs["harmed_episodes"]-fs["harmed_episodes"],
            by_domain={d:{m:b.summarize([z[e["episode_id"]] for e in eps if e["domain"]==d]) for m,z in (("family",f),("fidelity",c))} for d in DOMAINS})
        if key in ("5","10"):row["bootstrap"]=bootstrap(b,eps,pf,pc,f,c,draws)
        out["curves"][key]=row
    a=out["curves"]["10"];c=a["nested_fidelity"];f=a["nested_family"];r=a["same_cost_pre_random"]
    checks=dict(candidate_saving_at_least_10pct=c["wall_saving_fraction"]>=.10,
        candidate_harm_at_most_10pct=c["episode_harm_fraction"]<=.10,
        same_cost_random_gap_at_least_one_episode=r["available"] and r["expected_harmed_episodes"]-c["harmed_episodes"]>=1,
        incremental_cost_lower_than_nested_family=c["full_cost_seconds"]<f["full_cost_seconds"],
        incremental_harm_no_higher_than_nested_family=c["harmed_episodes"]<=f["harmed_episodes"])
    out["triage"]=dict(checks=checks,all_checks_pass=all(checks.values()),no_more_procedural_routing_tuning=True,
        decision="new_real_data_qualification_and_prospective_protocol_required_no_expansion_yet" if all(checks.values()) else "stop_current_procedural_routing_variants_no_expansion",
        paid_confidence_failure_preserved=True,large_sample_authorized=False)
    return out
def analyze(lp,confirm):
    need(confirm,"Confirm one final no-inference development evaluation")
    need(not OUT.exists(),"Analysis already exists; no rerun")
    b=load_b();old,_,_=lineage(b,BA_PIN);features=check_lock(lp)
    # Only after feature/protocol lock verification, replay B analysis pairs and decode programmatic keys.
    b.verify(BR,BR_PIN)
    need(dig(A/"private_gold.json")==b.A_GOLD,"Key mismatch")
    gold=b.load(A/"private_gold.json")
    eps=b.rows_from(BL,BR,BL_PIN,BR_PIN,gold)
    need(len(eps)==60 and len(flatten(eps))==240,"Incomplete evaluation")
    o=report(b,eps,features,old)
    with tempfile.TemporaryDirectory(dir=BASE,prefix=".step53c-eval-") as td:
        d=Path(td)/"analysis";d.mkdir(mode=0o700)
        put(d/"protocol.json",PROTOCOL);put(d/"analysis.json",o)
        s=dict(FLAGS,status="step53c_preinference_fidelity_analysis_complete",script_sha256=own(),
            protocol_sha256=dig(d/"protocol.json"),analysis_sha256=dig(d/"analysis.json"),
            feature_lock_manifest_sha256=lp,stage53b_analysis_manifest_sha256=BA_PIN,stage53b_run_manifest_sha256=BR_PIN,
            episodes=60,questions=240,answer_key_values_decoded=240,step53b_source_acquisition_model_calls=480,
            step53b_individual_endpoint_receipts_replayed=480,other_historical_endpoint_values_read=0,
            evaluation_authorized=True,triage=o["triage"])
        put(d/"summary.json",s);pin=seal(d)
        need(not OUT.exists(),"Analysis appeared during operation");d.rename(OUT)
    return dict(s,analysis_manifest_sha256=pin,primary_10pct=o["curves"]["10"],
                nested_family_harm_auc=o["nested_family_harm_auc"],nested_fidelity_harm_auc=o["nested_fidelity_harm_auc"])
def export(pin,confirm):
    need(confirm,"Confirm aggregate-only export")
    verify(OUT,pin);s=read(OUT/"summary.json");need(s["script_sha256"]==own() and s["analysis_sha256"]==dig(OUT/"analysis.json"),"Analysis binding mismatch")
    p=BASE/(OUT.name+"_aggregate.zip");need(not p.exists(),"Export exists")
    data={k:(OUT/k).read_bytes() for k in ("protocol.json","analysis.json")}
    data["summary.json"]=enc(dict(s,exported_source_manifest_sha256=pin))+b"\n"
    data["manifest.json"]=enc({k:sha(v) for k,v in data.items()})+b"\n"
    with p.open("xb") as f,zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in data.items():z.writestr(k,v)
    with zipfile.ZipFile(p) as z:need(z.testzip() is None and set(z.namelist())==set(data),"Aggregate ZIP verification")
    return dict(status="step53c_aggregate_export_complete",path=str(p),archive_sha256=dig(p),analysis_manifest_sha256=pin,
                aggregate_manifest_sha256=sha(data["manifest.json"]),model_calls=0)
def self_test():
    # Uses helper code locally only, no real panel, keys, or endpoint receipts.
    b=load_b()
    def jpeg(size):
        im=Image.new("RGB",(size,size),"white");q=io.BytesIO();im.save(q,format="JPEG",quality=90);return q.getvalue()
    f=feature_pair(jpeg(128),jpeg(512))
    need(f[:3]==[0.,0.,0.] and f[3]<0,"Constant-image feature guard")
    # Full size synthetic fixture. Strong media risk, fixed family distribution, exact costs.
    eps=[];features={}
    for d in DOMAINS:
        for fold in range(5):
            for i in range(4):
                ep=f"mock-{d}-{fold}-{i}";bad=i>=2
                features[ep]=dict(domain=d,values=[float(bad)]*4,feature_seconds=.01)
                rows=[]
                for j in range(4):
                    rows.append(dict(question_id=f"{ep}-{j}",family=FAMILIES[j],L=dict(cost=1.),M=dict(cost=5.),
                        Lcorrect=not bad,Mcorrect=True,harm=bad))
                eps.append(dict(episode_id=ep,domain=d,fold=fold,rows=rows,render=dict(L=.01,M=.02)))
    used=[e for e in eps if e["fold"]!=0];held=[e for e in eps if e["fold"]==0]
    z=train_predict(used,held,features,"fidelity")
    need(auc(b,held,z)==1,"Risk ordering")
    bad_guard=False
    try:train_predict(used,used,features,"fidelity")
    except ValueError:bad_guard=True
    need(bad_guard,"Episode overlap guard")
    e=eps[0];base=outcome(b,e,[False]*4,"bypass",features)
    allL=outcome(b,e,[True]*4,"fidelity",features)
    need(abs(base["cost"]-20.02)<1e-9 and abs(allL["cost"]-4.044)<1e-9,"Full upfront feature cost guard")
    p=.5;cost=4*(p*1+(1-p)*5)+.01*(1-(1-p)**4)+.02*(1-p**4)+.004
    rr=random_match(b,[eps[2]],{0},cost)
    need(rr["available"] and abs(rr["p_L"]-.5)<1e-9 and abs(rr["expected_harmed_episodes"]-.9375)<1e-9,"Expected full cost/episode risk")
    old=dict(curves={str(round(100*x)):dict(paid_confidence=base,pre_family=base,pre_oracle=base) for x in BUDGETS})
    o=report(b,eps,features,old,draws=20)
    need(o["nested_fidelity_harm_auc"]==1 and o["nested_family_harm_auc"]==.5 and o["triage"]["all_checks_pass"],"Nested diagnostic fixture failure")
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);put(d/"x.json",dict(ok=True));pin=seal(d);verify(d,pin)
        (d/"x.json").write_text("changed")
        stopped=False
        try:verify(d,pin)
        except ValueError:stopped=True
        need(stopped,"Tamper guard")
    return dict(status="step53c_preinference_fidelity_self_test_passed",script_sha256=own(),
        fixture_episodes=60,fixture_questions=240,nested_episode_isolation=True,full_feature_cost=True,
        exact_expected_cost_random=True,paired_bootstrap=True,tamper_guard=True,real_panel_opened=False,**FLAGS)
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    a=sub.add_parser("lock");a.add_argument("--step53b-analysis-manifest",required=True);a.add_argument("--confirm-final-procedural-development-diagnostic",action="store_true")
    a=sub.add_parser("analyze");a.add_argument("--feature-lock-manifest",required=True);a.add_argument("--confirm-final-procedural-development-diagnostic",action="store_true")
    a=sub.add_parser("export");a.add_argument("--analysis-manifest",required=True);a.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args()
    try:
        if a.cmd=="self-test":o=self_test()
        elif a.cmd=="lock":o=feature_lock(a.step53b_analysis_manifest,a.confirm_final_procedural_development_diagnostic)
        elif a.cmd=="analyze":o=analyze(a.feature_lock_manifest,a.confirm_final_procedural_development_diagnostic)
        else:o=export(a.analysis_manifest,a.confirm_local_noncommercial_research)
        print(json.dumps(o,indent=2,allow_nan=False));return 0
    except (ValueError,KeyError,TypeError,OSError,AssertionError) as e:
        print("STEP53C STOPPED: "+str(e),file=sys.stderr);return 1
if __name__=="__main__":sys.exit(main())
