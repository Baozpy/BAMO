#!/usr/bin/env python3
"""Step48C.8: frozen CaptionQA paired option-set mechanism analysis.

Replays the exact C6 lock and C7 receipts offline. No new model/QA calls,
sample replacement, refitting, re-routing, or outcome-dependent null draws.
Primary: H=G2-G4, shared image bootstrap, frozen MC allowance. Local
noncommercial research only; no raw or derived QA/media export.
"""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

BASE=Path("results/step33")
OUT=BASE/"captionqa_step48c8_paired_mechanism_analysis_v1"
PARENT=Path("experiments/step33/run_step48c7_captionqa_endpoints.py")
PARENT_SHA="343c0a84bccad18e3e03ceade6fb8209e166f60fe9da763575d9fa5e396b7d0d"
DEC="c6341fa58add3959a57acf3e249965946adb37cde4e6a5a88b1c7bda65548701"
ROUTE="3b3f1503fc612c867fa76fb3e7619d90751d2da7705a46be406103a2535a872f"
RUN="e093d00d2f4ecae583d40a96273a656715953fc656ea94593be311e4121e66bd"
LOCKED=100; N=89; MIN=80; MIN_ACCEPTED=10000
BOOT_SEED=2026122008; BOOT_DRAWS=20000; ALPHA=.01
FORMATS=("2","4"); ARMS=("D","S","M")
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,
    new_source_qa_projection=False,prior_endpoint_values_read=0,test_qa_read=0,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,source_dataset_modified=False,
    original_results_changed=False,original_labels_changed=False,method_frozen_for_new_test=True,
    inference_authorized=False,endpoint_inference_authorized=False,evaluation_authorized=False,
    independent_replication=False,independent_human_gold=False,complete_prior_exposure_certified=False,
    official_evaluator_reproduced=False,calibration_authorized=False,risk_guarantee_claimed=False,
    context_truncation_certified=False,runtime_fit_verified=False)
METRICS=("attempts","serialized_body_bytes","image_payload_bytes","prompt_eval_count",
         "prompt_eval_cached_count","conservative_prompt_count_upper","eval_count","total_duration_ns","wall_seconds")
HORIZONS=(1,2,3,5,10,20)


def need(ok,msg):
    if not ok:raise ValueError(msg)

def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())

def deps(root):
    p=root/PARENT
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==PARENT_SHA,"Pinned C7 script mismatch")
    s=importlib.util.spec_from_file_location("_captionqa48c8_parent",p)
    g=importlib.util.module_from_spec(s);sys.modules[s.name]=g;s.loader.exec_module(g)
    f,m=g.deps(root)
    need((g.DEC,g.RP,g.N,g.LOCKED,g.CAP)==(DEC,ROUTE,N,LOCKED,528) and
         m.c.BOOTSTRAP_SEED==BOOT_SEED and m.c.BOOTSTRAP_DRAWS==BOOT_DRAWS and
         m.c.MC_ALPHA==ALPHA and m.c.MIN==MIN and m.c.MIN_ACCEPTED==MIN_ACCEPTED,
         "Frozen analysis protocol")
    return g,f,m

def guard(root,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Confirm local noncommercial research; HF_HUB_OFFLINE=1")
    need(not any((root/BASE).glob("captionqa_step48c9_*")),"Preserve later evidence artifacts")

def load(root,g,f,m,dp,rp,runpin):
    need((dp,rp,runpin)==(DEC,ROUTE,RUN),"Exact sealed C5/C6/C7 pins required")
    s,scores,x,rs=g.replay_run(root,f,m,dp,rp,runpin)
    need(s["status"]=="step48c7_captionqa_paired_endpoints_complete_primary_analysis_pending" and
         s["script_sha256"]==PARENT_SHA and s["complete_verified_pairs"]==N and s["locked_components"]==LOCKED and
         s["excluded_pairs"]==11 and s["logical_arm_cells"]==s["logical_endpoint_cells_scored"]==534 and
         s["logical_S_D_alias_cells"]==6 and s["unavailable_M_cells"]==0 and
         s["generation_attempt_slots"]==s["authorized_generation_attempt_slots"]==s["model_calls"]==
           s["scoreable_generation_receipts"]==s["endpoint_result_records_scored"]==528 and
         s["physical_generation_status_counts"]=={"generated":528} and
         s["physical_scoring_status_counts"]=={"correct":264,"wrong":27,"abstain":237} and
         s["interval_counts"]=={"correct":264,"incorrect":264,"uncertain":0} and
         s["logical_interval_counts"]=={"correct":264,"incorrect":270,"uncertain":0} and
         s["logical_scoring_status_counts"]=={"correct":264,"wrong":27,"abstain":243} and
         s["interrupted_without_receipt"]==s["judge_calls"]==s["new_sketch_writes"]==s["network_downloads"]==0 and
         s["conditional_draws_accepted"]=={"2":51441,"4":28713} and
         s["combined_mc_allowance"]==0.02373285376673113 and
         s["private_answer_keys_decoded_after_all_attempts"] and s["all_preinference_gates_met"] and
         not s["primary_evaluated"] and s["answer_key_values_decoded"]==178,
         "Exact actual endpoint run receipt")
    for k in FORMATS:
        for arm,num,n in (("D",0,89),("S",54,86),("M",78,89)):
            e=s["endpoints"][k][arm]
            need(e["questions"]==n and e["correct_bounds"]==[num,num],"Actual arm aggregate")
    print(json.dumps(dict(phase="sealed_lock_receipts_and_scores_replayed",physical_records=len(rs),
                          pairs=N,model_calls=0)),flush=True)
    ledger=json.loads(x.files["writer_cost_bindings_private.json"])
    disp=json.loads(x.files["dispositions_private.json"])
    # C6 full replay already verifies C4 writer lock/run. Join old receipts
    # to the immutable ledger for costs only; no new writer call.
    wl_data=m.scout.read_seal(root/m.writer.LOCK,f.WL,
        {"summary.json","protocol.json","jobs_private.json"}|{m.writer.image_name(h) for h in ledger})
    wjobs=json.loads(wl_data["jobs_private.json"])
    data,r=m.old.tree_reader(root/m.writer.RUN,f.WR)
    rec=r("write_results_private.json")
    writers={}
    for j in wjobs:
        h=j["M_sha256"];g0=j["group"];l=ledger[h];z=r("write/receipts/"+g0+".json")
        i=r("write/intents/"+g0+".json")
        need(i==z["intent"]==dict(cell=g0,model=m.d.MODEL["tag"],digest=m.d.MODEL["digest"],
                                 request_sha256=j["request_sha256"]) and
             l["writer_request_body_bytes"]==j["serialized_body_bytes"] and
             l["writer_status"]==rec[h]["status"] and h not in writers,"Writer cost binding")
        writers[h]=dict(status=rec[h]["status"],metrics=metric(m.old.validate_result(z["result"]),j["serialized_body_bytes"],j["M_bytes"]))
    need(set(writers)==set(ledger) and len(writers)==100 and
         sum(v["metrics"]["serialized_body_bytes"] for v in writers.values())==6596492 and
         Counter(v["status"] for v in writers.values())=={"stored":97,"over_byte_cap":3},"Complete original writer ledger")
    return s,x,scores,rs,writers,disp


def bound(terms,iv):
    # Exact rational coefficients. Repeated/aliased physical groups cancel
    # BEFORE computing lower/upper, not as independent unknown score draws.
    c=defaultdict(Fraction)
    for g,w in terms:c[g]+=Fraction(w)
    lo=hi=Fraction(0)
    for g,w in c.items():
        if not w:continue
        a,b=iv[g];lo+=w*(a if w>0 else b);hi+=w*(b if w>0 else a)
    return lo,hi

def minus(a,b):return a+[(g,-w) for g,w in b]
def total(a):return tuple(sum((z[i] for z in a),Fraction(0)) for i in (0,1))
def mean(a):
    need(len(a)>0,"Nonempty mean")
    return tuple(x/len(a) for x in total(a))
def plain(z):
    if isinstance(z,Fraction):return float(z)
    if isinstance(z,dict):return {k:plain(v) for k,v in z.items()}
    if isinstance(z,(list,tuple)):return [plain(v) for v in z]
    return z

def paired_rows(x,scores):
    iv={g:tuple(z["interval"]) for g,z in scores.items()}
    need(all(z in ((0,0),(0,1),(1,1)) for z in iv.values()),"Valid physical score intervals")
    by={k:{r["panel_id"]:r for r in x.routes[k]} for k in FORMATS}
    need(set(by["2"])==set(by["4"]) and len(by["2"])==len(x.routes["2"])==len(x.routes["4"]),"Complete paired image IDs")
    rows=[];seen=set()
    for pid in sorted(by["2"]):
        pair={};gt={};uts={}
        for k in FORMATS:
            r=by[k][pid];ep=r["endpoints"];logical=r["logical_groups"];nu=x.nulls[k]
            for a,j in ep.items():
                g=j["group"];s=scores[g]
                need(g not in seen and s["panel_id"]==pid and s["format"]==k and s["arm"]==a and
                     s["M_sha256"]==r["M_sha256"] and s["domain"]==r["domain"] and
                     all(s[q]==v for q,v in j.items()),"Exact physical score-route join")
                seen.add(g)
            def t(a,w=1):return [(logical[a],Fraction(w))]
            ct=t(r["candidate"]);dt=t(r["direct"])
            if r["movable"]:
                p=Fraction(nu["accepted_S_selection_counts"][pid],nu["accepted_draws"])
                need(0<=p<=1 and r["direct"]=="M" and r["candidate"] in ("S","M") and
                     logical["D"]!=logical["S"] and logical["M"] is not None,"Genuine movable S/M")
                nt=t("S",p)+t("M",1-p)
                ut=minus(t("S"),t("M"))
                a=Fraction(r["candidate"]=="S")-p
                gt[k]=[(g,a*w) for g,w in ut];uts[k]=ut
                need(bound(gt[k],iv)==bound(minus(ct,nt),iv),"Exact marginal gain algebra")
            else:
                need(r["candidate"]==r["direct"] and pid not in nu["accepted_S_selection_counts"],"Fixed comparator route")
                p=Fraction(r["candidate"]=="S");nt=dt;gt[k]=[]
            # Store private aggregate score/route IDs, never text or keys.
            pair[k]=dict(movable=r["movable"],candidate=r["candidate"],direct=r["direct"],
                S_probability=p,candidate_accuracy=bound(ct,iv),direct_accuracy=bound(dt,iv),
                random_expected_accuracy=bound(nt,iv),candidate_minus_direct=bound(minus(ct,dt),iv),
                gain=bound(gt[k],iv),endpoint_intervals={a:iv[g] for a,g in logical.items() if g is not None},
                endpoint_statuses={a:scores[g]["status"] for a,g in logical.items() if g is not None},
                genuine_S_feasible=r["S_feasible"],genuine_M_feasible=r["M_feasible"],
                S_minus_M=bound(uts[k],iv) if k in uts else None,
                candidate_bytes=ep[r["candidate"]]["serialized_body_bytes"],
                direct_bytes=ep[r["direct"]]["serialized_body_bytes"],
                conditional_expected_bytes=(p*ep["S"]["serialized_body_bytes"]+(1-p)*ep["M"]["serialized_body_bytes"]
                    if r["movable"] else ep[r["direct"]]["serialized_body_bytes"]))
        r2,r4=by["2"][pid],by["4"][pid]
        need(all(r2[q]==r4[q] for q in ("domain","M_sha256","movable","S_feasible","M_feasible")),"Paired feasibility")
        h=bound(minus(gt["2"],gt["4"]),iv)
        interaction=bound(minus(uts["2"],uts["4"]),iv) if set(uts)==set(FORMATS) else None
        rows.append(dict(panel_id=pid,domain=r2["domain"],M_sha256=r2["M_sha256"],movable=r2["movable"],
                         route_flip=r2["candidate"]+"->"+r4["candidate"],formats=pair,H=h,endpoint_interaction=interaction))
    need(seen==set(scores),"No missing or duplicate physical outcomes")
    return rows

def bootstrap(rows,draws=BOOT_DRAWS,seed=BOOT_SEED):
    # Fixed accepted marginals; same resampled image index for H and both G.
    # Array order by panel id, percentile linear interpolation (NumPy 1.26).
    rr=sorted(rows,key=lambda r:r["panel_id"]);n=len(rr)
    a=np.array([[*r["H"],*r["formats"]["2"]["gain"],*r["formats"]["4"]["gain"]] for r in rr],dtype=np.float64)
    rng=np.random.Generator(np.random.PCG64(seed))
    indices=rng.integers(0,n,size=(draws,n))
    z=a[indices].mean(axis=1)
    return dict(draws=draws,seed=seed,numpy_version=np.__version__,unit="complete paired image, sorted panel_id",
        H_outer_95=[float(np.percentile(z[:,0],2.5)),float(np.percentile(z[:,1],97.5))],
        G2_outer_95=[float(np.percentile(z[:,2],2.5)),float(np.percentile(z[:,3],97.5))],
        G4_outer_95=[float(np.percentile(z[:,4],2.5)),float(np.percentile(z[:,5],97.5))],
        resample_indices_sha256=sha(indices.astype("<i8").tobytes()),
        method="PCG64 shared paired image indices; 2.5th percentile of lower and 97.5th of upper means; fixed p_i; approximate outer interval, not finite-sample/population guarantee")

def rank(x,scores,rows,k):
    # Score ONLY the assignment masks from the pre-outcome sealed draw stream.
    nu=x.nulls[k];ids=nu["movable_panel_ids"];draws=nu["draws"];n=len(ids)
    b=x.files["conditional_"+k+"_draws_packed.bin"];m=x.files["conditional_"+k+"_accept_mask.bin"]
    need(sha(b)==nu["packed_draws_sha256"] and sha(m)==nu["packed_accept_mask_sha256"],"Packed draw digests")
    a=np.unpackbits(np.frombuffer(b,dtype=np.uint8).reshape(draws,nu["packed_row_bytes"]),axis=1,bitorder="little")[:,:n].astype(np.int64)
    accepted=np.unpackbits(np.frombuffer(m,dtype=np.uint8),bitorder="little")[:draws].astype(bool)
    rr={r["panel_id"]:r for r in x.routes[k]};need(set(ids)=={p for p,r in rr.items() if r["movable"]},"Exact movable IDs")
    idx={p:i for i,p in enumerate(ids)}
    for st in nu["stratum_rows"]:
        need(np.all(a[:,[idx[p] for p in st["panel_ids"]]].sum(axis=1)==st["candidate_voluntary_S"]),"Every draw respects domain quota")
    delta=np.array([rr[p]["endpoints"]["S"]["serialized_body_bytes"]-rr[p]["endpoints"]["M"]["serialized_body_bytes"] for p in ids],dtype=np.int64)
    costs=nu["direct_query_body_bytes"]+a@delta
    need(np.array_equal(accepted,costs<=nu["candidate_query_body_bytes"]),"Every byte acceptance decision")
    a=a[accepted];c=costs[accepted];nac=len(a)
    need(nac==nu["accepted_draws"] and dict(zip(ids,map(int,a.sum(axis=0))))==nu["accepted_S_selection_counts"] and
         int(c.sum())==nu["accepted_sum_bytes"] and int(c.min())==nu["accepted_min_bytes"] and int(c.max())==nu["accepted_max_bytes"],"Accepted count/marginal/cost replay")
    iv={g:tuple(z["interval"]) for g,z in scores.items()}
    sm=[];mm=[]
    for p in ids:
        r=rr[p];g=r["logical_groups"];candidate=[(g[r["candidate"]],1)]
        sm.append(bound(minus([(g["S"],1)],candidate),iv));mm.append(bound(minus([(g["M"],1)],candidate),iv))
    s=np.asarray(sm,dtype=np.int64);m0=np.asarray(mm,dtype=np.int64)
    dif=m0.sum(axis=0)+a@(s-m0)
    need(np.all(dif[:,0]<=dif[:,1]),"Random-candidate paired rank bounds")
    gain=mean([r["formats"][k]["gain"] for r in rows])
    need(gain==(Fraction(-int(dif[:,1].sum()),nac*len(rows)),Fraction(-int(dif[:,0].sum()),nac*len(rows))),"Independent draw expectation equals marginal gain")
    hist=Counter(str(int(l))+","+str(int(u)) for l,u in dif)
    return dict(accepted_draws=nac,conditional_expected_query_body_bytes=int(c.sum())/nac,
        random_at_least_candidate_fraction_bounds=[float(np.mean(dif[:,0]>=0)),float(np.mean(dif[:,1]>=0))],
        random_strictly_better_fraction_bounds=[float(np.mean(dif[:,0]>0)),float(np.mean(dif[:,1]>0))],
        random_minus_candidate_net_correct_interval_histogram=dict(hist),
        candidate_minus_random_mean_gain_bounds=gain,
        scope="Descriptive conditional assignment rank on fixed observed endpoints; not a population p-value or replacement primary")

def gap_sign(z):
    if z[0]!=z[1]:return "unknown"
    return "win" if z[0]>0 else "loss" if z[0]<0 else "tie"

def sign(z):
    if z is None:return "not_feasible"
    if z[0]!=z[1]:return "unknown"
    return "S_better" if z[0]>0 else "M_better" if z[0]<0 else "tie"

def policy_stats(rows,k):
    rs=[r["formats"][k] for r in rows]
    fields=("candidate_accuracy","direct_accuracy","random_expected_accuracy","candidate_minus_direct","gain")
    c=sum(r["candidate_bytes"] for r in rs);d=sum(r["direct_bytes"] for r in rs)
    return dict(images=len(rs),movable=sum(r["movable"] for r in rs),
        candidate_routes=dict(Counter(r["candidate"] for r in rs)),direct_routes=dict(Counter(r["direct"] for r in rs)),
        **{q+"_bounds":mean([r[q] for r in rs]) for q in fields},
        candidate_correct_bounds=total([r["candidate_accuracy"] for r in rs]),
        direct_correct_bounds=total([r["direct_accuracy"] for r in rs]),
        random_expected_correct_bounds=total([r["random_expected_accuracy"] for r in rs]),
        candidate_minus_direct_sign_counts=dict(Counter(gap_sign(r["candidate_minus_direct"]) for r in rs)),
        candidate_query_body_bytes=c,direct_query_body_bytes=d,
        conditional_expected_query_body_bytes=sum((r["conditional_expected_bytes"] for r in rs),Fraction(0)),
        warm_query_body_byte_saving_ratio=1-c/d)

def diagnostics(rows):
    movable=[r for r in rows if r["movable"]]
    joint=defaultdict(Counter);changes=defaultdict(Counter)
    for r in movable:
        a=r["formats"]["2"]["S_minus_M"];b=r["formats"]["4"]["S_minus_M"]
        joint[r["route_flip"]][sign(a)+"->"+sign(b)]+=1
        q="unknown" if a[0]!=a[1] or b[0]!=b[1] else ("gain_increases_2_to_4" if b[0]>a[0] else "gain_decreases_2_to_4" if b[0]<a[0] else "unchanged")
        changes[r["route_flip"]][q]+=1
    # Endpoint interaction on the actual intersection of genuine feasible S/M.
    feasible=[r for r in rows if r["endpoint_interaction"] is not None]
    same={k:mean([r["formats"][k]["S_minus_M"] for r in feasible]) for k in FORMATS} if feasible else {}
    return dict(all_route_flips=dict(Counter(r["route_flip"] for r in rows)),
        fixed_route_flips=dict(Counter(r["route_flip"] for r in rows if not r["movable"])),
        movable_route_flips=dict(Counter(r["route_flip"] for r in movable)),
        movable_joint_route_and_utility_sign_transition={k:dict(v) for k,v in joint.items()},
        movable_joint_route_and_utility_change={k:dict(v) for k,v in changes.items()},
        endpoint_interaction_feasible_images=len(feasible),endpoint_interaction_denominator_total=len(rows),
        endpoint_S_minus_M_common_feasible_bounds=same,
        endpoint_interaction_2_minus_4_bounds=mean([r["endpoint_interaction"] for r in feasible]) if feasible else None,
        D_shortcut_control={k:dict(images=len(rows),correct_bounds=total([r["formats"][k]["endpoint_intervals"]["D"] for r in rows]),
             status_counts=dict(Counter(r["formats"][k]["endpoint_statuses"]["D"] for r in rows))) for k in FORMATS},
        scope="Utility sign uses genuine S/M only; fixed routes listed separately. D control includes every verified image; does not filter primary.")

def metric(z,body,image):
    t=z.get("telemetry") or {}
    a=dict(attempts=1,serialized_body_bytes=body,image_payload_bytes=image,
        **{k:t.get(k) for k in METRICS if k not in ("attempts","serialized_body_bytes","image_payload_bytes","wall_seconds")},
        wall_seconds=z.get("wall_seconds"))
    for k,v in a.items():
        need(v is None or (type(v) in ((int,float) if k=="wall_seconds" else (int,)) and math.isfinite(v) and v>=0),"Invalid telemetry "+k)
    return a

def weighted_total(items):
    # A missing positive-weight measurement stays missing, never imputed zero.
    ret={}
    for k in METRICS:
        a=[(v[k],w) for v,w in items if w>0]
        known=[(v,w) for v,w in a if v is not None]
        weight=sum((w for v,w in a),Fraction(0));kw=sum((w for v,w in known),Fraction(0))
        s=math.fsum(float(w)*v for v,w in known) if k=="wall_seconds" else sum((Fraction(w)*v for v,w in known),Fraction(0))
        ret[k]=dict(expected_weight=weight,known_weight=kw,known_sum=s,complete_total=s if kw==weight else None)
    return ret

def amortized(c,d,wc,wd):
    out={}
    for k in METRICS:
        qa,qb,wa,wb=(v[k]["complete_total"] for v in (c,d,wc,wd))
        if None in (qa,qb,wa,wb):out[k]=dict(complete=False);continue
        diff=qb-qa;extra=wa-wb
        threshold=max(1,math.floor(Fraction(extra)/Fraction(diff))+1) if diff>0 else (1 if diff==0 and extra<0 else None)
        out[k]=dict(complete=True,candidate_query_per_pass=qa,direct_query_per_pass=qb,
            candidate_writer_once=wa,direct_writer_once=wb,
            warm_saving_ratio=1-qa/qb if qb else None,
            minimum_integer_passes_for_sustained_strict_saving=threshold,
            horizons={str(h):dict(candidate=wa+h*qa,direct=wb+h*qb,
                 saving_ratio=1-(wa+h*qa)/(wb+h*qb) if wb+h*qb else None) for h in HORIZONS})
    return out

def costs(x,rs,writers,rows):
    rowmap={r["panel_id"]:r for r in rows};q={}
    for k in FORMATS:
        p={"candidate":[],"direct":[],"conditional_random":[]};notes={a:set() for a in ("candidate","direct")}
        for r in x.routes[k]:
            ep=r["endpoints"];pid=r["panel_id"];z=rowmap[pid]["formats"][k]
            def get(a):
                j=ep[a];return metric(rs[j["group"]],j["serialized_body_bytes"],j["image_bytes"])
            for name in notes:
                a=r[name];p[name].append((get(a),Fraction(1)))
                if a=="S":notes[name].add(r["M_sha256"])
            if r["movable"]:
                prob=z["S_probability"];p["conditional_random"].extend([(get("S"),prob),(get("M"),1-prob)])
            else:p["conditional_random"].append((get(r["direct"]),Fraction(1)))
        q[k]=(p,notes)
    q["joint"] = ({a:q["2"][0][a]+q["4"][0][a] for a in q["2"][0]},
                  {a:q["2"][1][a]|q["4"][1][a] for a in q["2"][1]})
    wc=weighted_total([(v["metrics"],Fraction(1)) for v in writers.values()])
    out={}
    for k,(p,notes) in q.items():
        ts={a:weighted_total(z) for a,z in p.items()}
        wd=weighted_total([(writers[h]["metrics"],Fraction(1)) for h in sorted(notes["direct"])])
        used=weighted_total([(writers[h]["metrics"],Fraction(1)) for h in sorted(notes["candidate"])])
        out[k]=dict(query_totals=ts,candidate_distinct_notes_used=len(notes["candidate"]),
                    direct_distinct_notes_used=len(notes["direct"]),
                    candidate_all_actual_writer_once=wc,direct_required_writer_once=wd,
                    candidate_selected_note_writer_only_optimistic=used,
                    cold_all_actual_writer=amortized(ts["candidate"],ts["direct"],wc,wd))
    return dict(by_format_and_joint=out,actual_writer_attempts=len(writers),
        actual_endpoint_attempts=len(rs),writer_plus_endpoint_attempts=len(writers)+len(rs),
        actual_separate_verifier_attempts=99,
        all_local_attempts_including_verification=len(writers)+len(rs)+99,
        scope="Counterfactual additive replay of recorded receipts; all 100 actual writer attempts charged once to candidate, including excluded/unused notes. Joint 2+4 pass counts writer once, not twice. Used-note-only figures optimistic attribution, not feasible prewrite policy. No excluded query cost imputation, no measured future latency, runtime-memory, or all-cost dominance.")

def analyze(x,scores,rs,writers,disp,s,locked=LOCKED,draws=BOOT_DRAWS,seed=BOOT_SEED):
    rows=paired_rows(x,scores);n=len(rows);miss=locked-n
    need(n>0 and miss>=0 and len(disp)==locked and len([v for v in disp.values() if v["disposition"]=="eligible"])==n,"Locked denominator")
    need({p for p,v in disp.items() if v["disposition"]=="eligible"}=={r["panel_id"] for r in rows},"Exact attrition coverage")
    h=mean([r["H"] for r in rows]);gg={k:mean([r["formats"][k]["gain"] for r in rows]) for k in FORMATS}
    need(h==(gg["2"][0]-gg["4"][1],gg["2"][1]-gg["4"][0]),"Separated format physical groups; paired H interval")
    b=bootstrap(rows,draws,seed);eps={}
    for k in FORMATS:
        a=x.nulls[k]["accepted_draws"]
        need(a>0,"Accepted conditional draws")
        eps[k]=math.sqrt(math.log(4*locked/ALPHA)/(2*a))
        need(abs(eps[k]-x.nulls[k]["mc_allowance"])<1e-15,"Frozen MC allowance")
    e=eps["2"]+eps["4"];adjusted=[b["H_outer_95"][0]-e,b["H_outer_95"][1]+e]
    gates=dict(sample_count=n>=MIN,conditional_draws_per_format={k:x.nulls[k]["accepted_draws"]>=MIN_ACCEPTED for k in FORMATS},
               conditional_nondegenerate_per_format={k:x.nulls[k]["nondegenerate"] for k in FORMATS},
               H_lower_outer_95_minus_MC_strictly_positive=adjusted[0]>0)
    positive=gates["sample_count"] and all(gates["conditional_draws_per_format"].values()) and all(gates["conditional_nondegenerate_per_format"].values()) and gates["H_lower_outer_95_minus_MC_strictly_positive"]
    byfmt={k:policy_stats(rows,k) for k in FORMATS}
    ranks={k:rank(x,scores,rows,k) for k in FORMATS}
    for k in FORMATS:
        need(byfmt[k]["candidate_query_body_bytes"]==x.nulls[k]["candidate_query_body_bytes"] and
             byfmt[k]["direct_query_body_bytes"]==x.nulls[k]["direct_query_body_bytes"] and
             abs(float(byfmt[k]["conditional_expected_query_body_bytes"])-x.nulls[k]["accepted_mean_bytes"])<1e-7,"Frozen policy costs")
    missing=dict(locked_components=locked,verified_pairs=n,excluded_pairs=miss,
        H_identification_bounds_all_locked=((h[0]*n-2*miss)/locked,(h[1]*n+2*miss)/locked),
        G_identification_bounds_all_locked={k:((v[0]*n-miss)/locked,(v[1]*n+miss)/locked) for k,v in gg.items()},
        scope="Identification only; excluded H in [-2,2], G in [-1,1]. Missing costs not imputed. MC and bootstrap intervals separate.")
    summary=dict(locked_components=locked,complete_verified_pairs=n,excluded_pairs=miss,
         H_identification_bounds=h,G_by_format_identification_bounds=gg,
         bootstrap=b,mc_allowance_by_format=eps,combined_mc_allowance=e,
         H_outer_95_MC_adjusted=adjusted,criterion_gates=gates,primary_positive_evidence=positive,
         missing_pair_sensitivity=missing,by_format=byfmt,route_and_endpoint_diagnostics=diagnostics(rows),
         conditional_random_ranks=ranks,by_domain={d:dict(images=len(rr),H_identification_bounds=mean([r["H"] for r in rr]),
             by_format={k:policy_stats(rr,k) for k in FORMATS}) for d in sorted({r["domain"] for r in rows})
             for rr in [[r for r in rows if r["domain"]==d]]},
         cost_accounting=costs(x,rs,writers,rows),
         endpoint_marginals=s["endpoints"],logical_endpoint_marginals=s["logical_endpoints"],
         dispositions=s["dispositions"],attrition_by_domain=s["by_domain"],
         interpretation="Option-set intervention changes content, order, guess chance and endpoint difficulty. Not pure cardinality causation, official evaluation, independent replication or population guarantee. Primary threshold not altered; secondary diagnostics descriptive.")
    return plain(summary),plain(rows)


def run(root,g,f,m,dp,rp,runpin,confirm,replay_pin=None):
    guard(root,confirm)
    if replay_pin is None:m.scout.empty_out(root/OUT)
    s,x,scores,rs,writers,disp=load(root,g,f,m,dp,rp,runpin)
    report,rows=analyze(x,scores,rs,writers,disp,s)
    need(report["combined_mc_allowance"]==s["combined_mc_allowance"],"Actual frozen combined MC allowance")
    report.update(status="step48c8_captionqa_paired_mechanism_analysis_complete",
        script_sha256=own(),endpoint_script_sha256=PARENT_SHA,decision_manifest_sha256=dp,
        route_lock_manifest_sha256=rp,endpoint_run_manifest_sha256=runpin,design_manifest_sha256=f.DP,
        write_lock_manifest_sha256=f.WL,write_run_manifest_sha256=f.WR,
        primary_evaluated=True,primary_positive_evidence=report["primary_positive_evidence"],
        prospective_mechanism_evidence=report["primary_positive_evidence"],policy_analysis_executed=True,
        independent_receipt_rescore=True,verified_endpoint_attempts=528,verified_writer_attempts=100,
        analysis_scope="Frozen 89 verified image pairs only. All 100 locked-image missing sensitivity retained. No new model call or method tuning.",**FLAGS)
    files={"summary.json":enc(report),"paired_metrics_private.json":enc(rows)}
    # Aggregate-only JSON (no displayed question, key, note, image, or response text).
    if replay_pin is not None:
        need(m.scout.read_seal(root/OUT,replay_pin,set(files))==files,"Exact analysis replay")
        return dict(report,analysis_manifest_sha256=replay_pin,offline_analysis_replayed=True)
    return dict(report,analysis_manifest_sha256=m.scout.seal(root/OUT,files))


def selftest(g,f,m):
    iv={"a":(0,1),"b":(1,1)}
    need(bound([("a",1),("a",-1)],iv)==(0,0) and bound([("b",1),("a",-1)],iv)==(0,1),"Shared unknown cancellation")
    x,keys,pr=g.synthetic(f,m,8,{7})
    # Populate both formats with deliberately asymmetric gate choices and
    # outcome patterns; re-render real parent request schedule unchanged.
    for k in FORMATS:
        for i,r in enumerate(x.routes[k]):
            if r["movable"]:
                r["candidate"]="S" if (i+(k=="4"))%3==0 else "M"
        nu,b,mask=f.conditional_null(x.routes[k],f.SEEDS[k],10000)
        x.nulls[k]=nu
        if not hasattr(x,"files"):x.files={}
        x.files["conditional_"+k+"_draws_packed.bin"]=b
        x.files["conditional_"+k+"_accept_mask.bin"]=mask
    scores={};rs={}
    for j in x.jobs:
        i=int(j["panel_id"][1:]);ok=(i+(j["format"]=="4")+(j["arm"]=="M"))%3!=0 if j["arm"]!="D" else False
        v=[int(ok),int(ok)]
        if i==2 and j["arm"]=="S" and j["format"]=="2":v=[0,1]
        scores[j["group"]]=dict(j,interval=v,status="malformed" if v==[0,1] else "correct" if ok else "abstain")
        rs[j["group"]]=dict(scoreable=True,telemetry=dict(prompt_eval_count=10,eval_count=1),wall_seconds=1.0)
    writers={h:dict(status="stored",metrics=metric({},1000,400)) for h in {j["M_sha256"] for j in x.jobs}}
    disp={p:dict(disposition="eligible",domain="d") for p in keys}
    # Keep frozen N=100 for MC formula during synthetic tests.
    for i in range(92):disp["excluded"+str(i)]=dict(disposition="verifier_neither",domain="d")
    s=dict(endpoints={},logical_endpoints={},dispositions={"eligible":8,"verifier_neither":92},by_domain={})
    z,rows=analyze(x,scores,rs,writers,disp,s,locked=100,draws=2000)
    need(z["complete_verified_pairs"]==8 and not z["primary_positive_evidence"] and
         z["route_and_endpoint_diagnostics"]["endpoint_interaction_feasible_images"]==7 and
         sum(z["route_and_endpoint_diagnostics"]["all_route_flips"].values())==8,"Full synthetic analysis")
    need(bootstrap(paired_rows(x,scores),2000)==bootstrap(list(reversed(paired_rows(x,scores))),2000),"Deterministic paired bootstrap")
    need(z["cost_accounting"]["by_format_and_joint"]["joint"]["candidate_all_actual_writer_once"]["attempts"]["complete_total"]==8 and
         z["cost_accounting"]["by_format_and_joint"]["joint"]["query_totals"]["candidate"]["attempts"]["complete_total"]==16,
         "Once-per-image writer cost")
    need(z["cost_accounting"]["by_format_and_joint"]["joint"]["candidate_all_actual_writer_once"]["prompt_eval_count"]["complete_total"] is None,"Missing writer telemetry retained")
    # Explicit closed-form bootstrap with constant positive difference.
    rr=[dict(panel_id=str(i),H=(Fraction(1,4),Fraction(1,4)),formats={"2":{"gain":(Fraction(1,2),Fraction(1,2))},"4":{"gain":(Fraction(1,4),Fraction(1,4))}}) for i in range(5)]
    v=bootstrap(rr,2000);need(v["H_outer_95"]==[.25,.25],"Constant exact paired bootstrap")
    # Full-size synthetic case: all movable format-2 choices favor the
    # candidate, all format-4 endpoints tied. Verify the conjunctive gate
    # can actually pass, rather than only exercising the failure path.
    full,fkeys,_=g.synthetic(f,m,N,{4,57,88})
    full.files={}
    for k in FORMATS:
        for i,r in enumerate(full.routes[k]):
            if r["movable"]:r["candidate"]="S" if i%4<2 else "M"
        nu,bits,mask=f.conditional_null(full.routes[k],f.SEEDS[k])
        full.nulls[k]=nu
        full.files["conditional_"+k+"_draws_packed.bin"]=bits
        full.files["conditional_"+k+"_accept_mask.bin"]=mask
    fullscores={};fullrs={}
    by={k:{r["panel_id"]:r for r in full.routes[k]} for k in FORMATS}
    for j in full.jobs:
        r=by[j["format"]][j["panel_id"]]
        ok=j["format"]=="2" and r["movable"] and j["arm"]==r["candidate"]
        fullscores[j["group"]]=dict(j,interval=[int(ok),int(ok)],status="correct" if ok else "abstain")
        fullrs[j["group"]]=dict(scoreable=True,telemetry=dict(prompt_eval_count=10,eval_count=1))
    fw={h:dict(status="stored",metrics=metric({},1000,400)) for h in {j["M_sha256"] for j in full.jobs}}
    fd={p:dict(disposition="eligible",domain="d") for p in fkeys}
    for i in range(11):fd["excluded"+str(i)]=dict(disposition="verifier_neither",domain="d")
    fs=dict(s,dispositions={"eligible":89,"verifier_neither":11})
    q,_=analyze(full,fullscores,fullrs,fw,fd,fs)
    need(q["primary_positive_evidence"] and q["H_outer_95_MC_adjusted"][0]>0 and
         q["G_by_format_identification_bounds"]["4"]==[0,0],"Full synthetic positive criterion")
    with TemporaryDirectory() as td:
        p=Path(td)/"seal";files={"summary.json":enc(z),"paired_metrics_private.json":enc(rows)}
        h=m.scout.seal(p,files);need(m.scout.read_seal(p,h,files)==files,"Analysis seal")
        try:m.scout.seal(p,files)
        except ValueError:pass
        else:raise ValueError("Overwrite guard")
    return dict(status="step48c8_captionqa_paired_mechanism_self_test_passed",
        synthetic_pairs=8,synthetic_full_scale_pairs=89,synthetic_positive_criterion=True,shared_unknown_cancellation=True,exact_fraction_marginal_gain=True,
        sealed_draw_rank_and_cost_replay=True,paired_PCG64_bootstrap=True,frozen_MC_allowance=True,
        excluded_pair_bounds=True,fixed_route_zero_gain=True,writer_once_joint_cost=True,
        missing_telemetry_preserved=True,synthetic_sample_gate_blocks_positive_result=True,
        manifest_roundtrip_and_overwrite_guard=True,primary_evaluated=False,primary_positive_evidence=False,**FLAGS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","analyze","replay"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--decision-manifest");p.add_argument("--route-lock-manifest");p.add_argument("--run-manifest")
    p.add_argument("--analysis-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();root=a.root.resolve();g,f,m=deps(root)
    if a.action=="self-test":z=selftest(g,f,m)
    else:
        need((a.analysis_manifest is not None)==(a.action=="replay"),"Analysis manifest only for replay")
        z=run(root,g,f,m,a.decision_manifest,a.route_lock_manifest,a.run_manifest,a.confirm_local_noncommercial_research,a.analysis_manifest)
    if a.action!="self-test":
        # Preserve full sealed metrics locally; return enough aggregate
        # evidence for the next research decision without emitting every
        # receipt-telemetry field or per-image row to the terminal.
        c=z["cost_accounting"];r=z["conditional_random_ranks"]
        v={k:w for k,w in z.items() if k not in ("cost_accounting","conditional_random_ranks","endpoint_marginals","logical_endpoint_marginals","by_domain")}
        v["conditional_random_ranks"]={k:{q:w for q,w in vv.items() if q!="random_minus_candidate_net_correct_interval_histogram"} for k,vv in r.items()}
        v["endpoint_correct_and_abstain"]={k:{arm:{q:e[q] for q in ("questions","correct_bounds","accuracy_bounds","exact_UNKNOWN")} for arm,e in z["endpoint_marginals"][k].items()} for k in FORMATS}
        v["cost_accounting"]={q:w for q,w in c.items() if q!="by_format_and_joint"}
        v["cost_accounting"]["by_format_and_joint"]={k:dict(
            candidate_distinct_notes_used=w["candidate_distinct_notes_used"],
            direct_distinct_notes_used=w["direct_distinct_notes_used"],
            serialized_body_bytes=w["cold_all_actual_writer"]["serialized_body_bytes"],
            attempts=w["cold_all_actual_writer"]["attempts"],
            conditional_random_expected_query_body_bytes=w["query_totals"]["conditional_random"]["serialized_body_bytes"]["complete_total"]
            ) for k,w in c["by_format_and_joint"].items()}
        v["full_local_summary"]=str(OUT/"summary.json")
        z=v
    print(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
