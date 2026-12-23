#!/usr/bin/env python3
"""Read-only BAMO closeout: E.1 telemetry, descriptive dependence, trace oracle.
No model/runtime/network interface. No rendering, source-data access, or new gates.
Local procedural gold and previously sealed answers are decoded solely to
reconstruct aggregate paired losses. No raw question/answer/image is exported.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, itertools, json, math, random, statistics, sys, zipfile
from pathlib import Path

PINS = {
    "lock": "eec0752895ec46486d44193dd9efc4a57520ad368c211b60c8fc344b5e974723",
    "run": "b4f57f3972b7a7f8e49a4f9f514240cbd920fbebf8d0590484e1246ccc198b10",
    "analysis": "82f2db43e3fb210bc0e88a7fc7fb99ff98b2bd0243451e30eb8c898d22ccf8e5",
}
NAMES = {k:"bamo_step54e1_warm_distinct_query_"+k+"_v1" for k in PINS}
E1SCRIPT="7508026b356693c3fb000730dff70bd0b7fa9ef29790c01bc8b0700cfb9937b8"
GEN_SHA="9d444f1d4203c4220002979863967e8be9d69f1b872f642989e30ae22bc55440"
SALT="BAMO-Step54E1-2026-12-23-distinct-query-warm-post-result-v1"
DOMAINS=("table","chart","spatial_grid")
SIDES=(512,256,192,128)
TELS=("total_duration","load_duration","prompt_eval_count","prompt_eval_duration","eval_count","eval_duration")
BOOT=10000
SEED=20261230
H=4
CAP=772
BUDGET=4
OVERHEAD=.04

def need(x,msg):
    if not x: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(x):return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
def close(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8)
def number(x):return type(x) in (int,float) and math.isfinite(x) and x>=0
def pct(x,p):
    z=sorted(x);j=(len(z)-1)*p;a=int(j);b=min(a+1,len(z)-1)
    return z[a]+(j-a)*(z[b]-z[a])
def ci(x):return [pct(x,.025),pct(x,.975)]

class Source:
    def __init__(self,path,pin):
        need(path.is_dir() and not path.is_symlink(),"source missing or symbolic link: "+str(path))
        self.path=path
        b=(path/"manifest.json").read_bytes()
        need(sha(b)==pin,"manifest mismatch: "+str(path))
        self.pin=pin;self.m=json.loads(b);self.checked={}
        need(type(self.m) is dict and set(self.m)=={p.name for p in path.iterdir() if p.name!="manifest.json"},"manifest membership")
    def get(self,name):
        need(Path(name).name==name and name in self.m,"unexpected member")
        p=self.path/name
        need(p.is_file() and not p.is_symlink(),"missing or aliased member")
        b=p.read_bytes();need(sha(b)==self.m[name],"tampered member: "+name)
        self.checked[name]=self.m[name]
        return json.loads(b)
    def inventory(self):
        # Include only common artifact hashes and counts; no reviewer name, id, QA or media.
        return {"manifest_sha256":self.pin,"declared_members":len(self.m),"verified_members_read":len(self.checked),
                "selected_document_hashes":{k:self.checked[k] for k in ("summary.json","protocol.json","slots.json","render_private.json","gold_private.json","authorization.json") if k in self.checked},
                "all_declared_members_verified_as_read":len(self.checked)==len(self.m),
                "source_receipts_read":sum(k.startswith("receipt_") for k in self.checked),
                "request_bodies_read_without_decoding_image_pixels":sum(k.endswith(".request.json") for k in self.checked)}

def generator(path):
    need(sha(path.read_bytes())==GEN_SHA,"generator pin mismatch")
    spec=importlib.util.spec_from_file_location("pinned_closeout_generator",path)
    g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
    return g

def support(p):
    # Conservative sufficient semantic support (not a certified minimal atom set).
    op=p["op"]
    if op=="cell_value":return {(p["r"],p["c"])}
    if op=="row_max_column":return {(p["r"],c) for c in range(4)}
    if op in ("column_min_row","column_membership"):return {(r,p["c"]) for r in range(4)}
    if op=="bar_value":return {p["i"]}
    if op in ("subset_max_label","subset_min_label","matching_position"):return set(p["indices"])
    if op=="absolute_difference":return {p["a"],p["b"]}
    if op in ("cell_color","cell_shape"):return {p["i"]}
    if op=="neighbor_shape":return {p["i"]+{"left":-1,"right":1,"above":-4,"below":4}[p["direction"]]}
    raise ValueError("unknown operation")

def structure_summary(epqs,domains,programs):
    by={}
    for d in DOMAINS:
        hist=collections.Counter();size=collections.Counter();pair_overlap=0;all_disjoint=0
        for ep,qs in epqs.items():
            if domains[ep]!=d:continue
            ss=[support(programs[q]) for q in qs]
            n=sum(bool(a&b) for a,b in itertools.combinations(ss,2))
            hist[n]+=1;size[len(set().union(*ss))]+=1;pair_overlap+=n;all_disjoint+=n==0
        by[d]={"episodes":sum(hist.values()),"overlap_pairs_histogram_0_to_6":[hist[i] for i in range(7)],
               "pairs_with_overlapping_support":pair_overlap,"pairs_total":6*sum(hist.values()),
               "episodes_with_all_four_support_sets_pairwise_disjoint":all_disjoint,
               "union_support_size_histogram":dict(sorted(size.items()))}
    return {"definition":"Conservative sufficient data-coordinate sets: table row/column cells, chart bars, spatial cells. Color/shape at same cell counted as shared. Does not certify minimal causal evidence or independent errors; layout/axes/labels are not counted.",
            "distinct_question_text_not_disjoint_support":True,"by_domain":by}

def collect(root,genpath):
    lock,run,an=[Source(root/NAMES[k],PINS[k]) for k in PINS]
    ls,rs,a=[x.get("summary.json") for x in (lock,run,an)]
    need(ls["script_sha256"]==rs["script_sha256"]==a["script_sha256"]==E1SCRIPT,"script mismatch")
    need(ls["episodes"]==48 and ls["questions"]==192 and ls["attempt_slots"]==CAP and ls["fixture"] is False,"wrong lock")
    need(rs["complete"] is True and rs["charged_attempt_slots"]==rs["authorized_attempt_slots"]==rs["model_calls"]==CAP and rs["lock_manifest_sha256"]==PINS["lock"],"run incomplete")
    need(a["post_result_management_action"]=="stop_new_low_harm_fixed_tier_premise_at_this_pilot" and a["tiers_not_rejected"]==[] and a["primary_positive_evidence"] is False and a["no_more_inference_authorized"] is True,"original stop mismatch")
    need(a["source_lock_manifest_sha256"]==PINS["lock"] and a["source_run_manifest_sha256"]==PINS["run"],"analysis lineage")
    prot=lock.get("protocol.json");auth=run.get("authorization.json")
    need(prot["salt"]==SALT and prot["generator_sha256"]==GEN_SHA and prot["sides"]==list(SIDES) and prot["H"]==4 and prot["scenes_per_domain"]==16 and prot["fixture_self_test"] is False,"protocol mismatch")
    need(auth["authorized_calls"]==CAP and auth["programmatic_evaluation_approved"] is True and auth["lock_manifest_sha256"]==PINS["lock"] and auth["script_sha256"]==E1SCRIPT,"authorization record mismatch")
    need(all(isinstance(auth.get(k),str) and auth[k].strip() for k in ("reviewer","date","reference")),"incomplete recorded approval")
    slots=lock.get("slots.json");gold=lock.get("gold_private.json");render=lock.get("render_private.json")
    need(len(slots)==CAP and [s["slot"] for s in slots]==list(range(1,CAP+1)) and len(gold)==192 and all(v in ("A","B","C","D") for v in gold.values()),"slot/key scope")
    rend={(r["episode_id"],r["side"]):r for r in render}
    need(len(rend)==len(render)==196 and all(number(r["render_seconds"]) for r in render),"render scope")
    rows=[];counts=collections.Counter();epqs={};domains={};per={}
    for s in slots:
        r=run.get(f"receipt_{s['slot']:04d}.json")
        need(all(r.get(k)==v for k,v in s.items()) and r["status"]=="generated","receipt/slot binding")
        need(r["warmup"]==(r["slot"]<=4) and r["side"] in SIDES and r["domain"] in DOMAINS,"slot family/warmup")
        need(number(r["wall_seconds"]) and r["wall_seconds"]>0 and number(r["body_seconds"]),"wall/body")
        p=r["parsed"];need(p["valid"] is True and p["answer"] in ("A","B","C","D"),"unexpected invalid answer")
        need(all(p.get(k) is None or type(p[k]) is int and p[k]>=0 for k in TELS),"telemetry schema")
        # Check render identity. Below, verify and parse only the reference-tier
        # request bodies needed to bind reconstructed programs; no pixel decoding.
        rr=rend[(r["episode_id"],r["side"])]
        need(rr["domain"]==r["domain"] and rr["warmup"]==r["warmup"],"render binding")
        rows.append(r)
        if r["warmup"]:continue
        ep=r["episode_id"];d=r["domain"];q=r["question_id"];side=r["side"]
        need(q in gold and domains.setdefault(ep,d)==d,"episode/gold identity")
        need((ep,side,q) not in per,"duplicate pairing")
        per[(ep,side,q)]=r
        if side==512:epqs.setdefault(ep,[]).append(q)
    need(len(domains)==48 and collections.Counter(domains.values())==dict.fromkeys(DOMAINS,16),"domain count")
    need(set(q for qs in epqs.values() for q in qs)==set(gold) and all(len(qs)==4 for qs in epqs.values()),"complete reference")
    # Verify order and assign actual within-episode block positions, not cache labels.
    for j in range(4,CAP,16):
        ss=rows[j:j+16];ep=ss[0]["episode_id"]
        need(len(ss)==16 and all(r["episode_id"]==ep for r in ss),"episode block")
        seen=set()
        for b in range(4):
            block=ss[b*4:(b+1)*4];side=block[0]["side"];seen.add(side)
            need(all(r["side"]==side for r in block) and [r["question_id"] for r in block]==epqs[ep],"question/block ordering")
            for i,r in enumerate(block):r["block_position"]=b+1;r["within_tier_position"]=i+1
            counts[(domains[ep],side,b)]+=1
        need(seen==set(SIDES),"tier coverage")
    need(len(counts)==48 and set(counts.values())=={4},"tier balance")
    shared=sum(r["wall_seconds"]+r["body_seconds"]+rend[(r["episode_id"],r["side"])]["render_seconds"] for r in rows[:4])
    need(close(shared,a["warmup_common_cost_seconds"]),"startup mismatch")
    programs={}
    g=generator(genpath)
    for ep,qs in epqs.items():
        qrows,krows=g.queries(g.scene_for(ep,domains[ep],SALT),SALT)
        need([q["question_id"] for q in qrows]==qs and [k["question_id"] for k in krows]==qs,"reconstructed question ordering")
        for q,k in zip(qrows,krows):
            qid=q["question_id"];need(k["answer"]==gold[qid],"reconstructed answer binding")
            r=per[(ep,512,qid)];b=lock.get(r["request_file"])
            need(lock.checked[r["request_file"]]==r["request_sha256"],"request/slot hash")
            expected=q["question"]+"\n"+"\n".join(x+". "+q["choices"][x] for x in "ABCD")+"\nReturn exactly one uppercase letter: A, B, C, or D. No explanation."
            need(len(b["messages"])==1 and b["messages"][0]["content"]==expected,"reconstructed prompt mismatch")
            programs[qid]=k["program"]
    for (ep,side,q),r in per.items():
        key=gold[q];m=per[(ep,512,q)]["parsed"]["answer"];ans=r["parsed"]["answer"]
        r["correct"]=int(ans==key);r["harm"]=int(side!=512 and m==key and ans!=key)
        r["cost"]=r["wall_seconds"]+r["body_seconds"]
    for d,s in itertools.product(DOMAINS,SIDES):
        es=[ep for ep in epqs if domains[ep]==d]
        rr=[per[(ep,s,q)] for ep in es for q in epqs[ep]]
        cc=a["by_side"][str(s)]["by_domain"][d]
        need(len(es)==cc["episodes"]==16 and sum(r["correct"] for r in rr)==cc["correct"] and sum(r["harm"] for r in rr)==cc["newly_wrong"] and sum(any(per[(ep,s,q)]["harm"] for q in epqs[ep]) for ep in es)==cc["harmed_episodes"],"original domain outcome mismatch")
    for s in SIDES:
        cost=sum(per[(ep,s,q)]["cost"] for ep in epqs for q in epqs[ep])+sum(rend[(ep,s)]["render_seconds"] for ep in epqs)+shared
        need(close(cost,a["by_side"][str(s)]["cost_with_common_startup"]),"original cost mismatch")
    inv={k:x.inventory() for k,x in zip(PINS,(lock,run,an))}
    inv["approval_record_present_and_hash_matched"]=True
    inv["approval_authenticity_independently_certified"]=False
    return rows,per,rend,epqs,domains,shared,programs,inv

def tele(rr):
    out={"calls":len(rr),"wall_seconds_sum":sum(r["wall_seconds"] for r in rr),
         "wall_seconds_mean":statistics.mean(r["wall_seconds"] for r in rr),
         "wall_seconds_median":statistics.median(r["wall_seconds"] for r in rr),
         "wall_seconds_p10_p90":[pct([r["wall_seconds"] for r in rr],.1),pct([r["wall_seconds"] for r in rr],.9)]}
    for k in TELS:
        vs=[r["parsed"][k] for r in rr if r["parsed"].get(k) is not None]
        scale=1e9 if k.endswith("duration") else 1
        out[k]={"available":len(vs),"missing":len(rr)-len(vs),"sum":sum(vs)/scale if vs else None,"mean":statistics.mean(vs)/scale if vs else None,"median":statistics.median(vs)/scale if vs else None}
    out["load_over_1s_count"]=sum(r["parsed"].get("load_duration") is not None and r["parsed"]["load_duration"]>1e9 for r in rr)
    return out

def telemetry(rows):
    result={}
    for s in SIDES:
        rr=[r for r in rows[4:] if r["side"]==s]
        first=[r for r in rr if r["within_tier_position"]==1];later=[r for r in rr if r["within_tier_position"]>1]
        result[str(s)]={"all_scored":tele(rr),"startup_single_call":tele([r for r in rows[:4] if r["side"]==s]),
           "first_in_tier_block":tele(first),"later_three_in_tier_block":tele(later),
           "first_minus_later_mean_wall_seconds":statistics.mean(r["wall_seconds"] for r in first)-statistics.mean(r["wall_seconds"] for r in later),
           "by_tier_block_position":{str(i):tele([r for r in rr if r["block_position"]==i]) for i in range(1,5)},
           "by_question_position":{str(i):tele([r for r in rr if r["within_tier_position"]==i]) for i in range(1,5)},
           "by_run_half":{str(i):tele([r for r in rr if (1 if r["slot"]<=388 else 2)==i]) for i in (1,2)},
           "by_domain":{d:tele([r for r in rr if r["domain"]==d]) for d in DOMAINS}}
    a=result["192"]["all_scored"];b=result["256"]["all_scored"];x=a["prompt_eval_count"]["mean"] if a["prompt_eval_count"]["missing"]==0 else None;y=b["prompt_eval_count"]["mean"] if b["prompt_eval_count"]["missing"]==0 else None
    return {"by_side":result,"192_minus_256_wall_seconds":a["wall_seconds_sum"]-b["wall_seconds_sum"],
       "192_minus_256_prompt_count_mean":None if x is None or y is None else x-y,
       "192_minus_256_server_duration_sums":{k:(a[k]["sum"]-b[k]["sum"] if a[k]["missing"]==b[k]["missing"]==0 else None) for k in TELS if k.endswith("duration")},
       "192_total_prompt_count_higher_than_256":None if x is None or y is None else x>y,
       "visual_token_count_available":False,"cache_hit_and_true_cold_status_available":False,
       "timing_units":"seconds; count fields in server-reported total prompt/decode tokens, not isolated visual tokens",
       "interpretation":"First and later reads are observed position strata, not certified cold/hot cache states. Different questions/timing and runtime can confound differences. Warmup separately reported. No causal decomposition or controlled repeat."}

def binomhist(n,p):return [n*math.comb(4,i)*p**i*(1-p)**(4-i) for i in range(5)]
def dep_stat(groups):
    obs=[0]*5;pred=[0.]*5;by={}
    for d,hh in groups.items():
        n=len(hh);p=sum(hh)/(4*n);h=[hh.count(i) for i in range(5)];b=binomhist(n,p)
        for i in range(5):obs[i]+=h[i];pred[i]+=b[i]
        by[d]={"harm_reads":sum(hh),"p":p,"obs_hist_0_to_4":h,"expected_hist_0_to_4":b,"observed_harmed":n-h[0],"expected_harmed":n-b[0]}
    n=sum(obs);p=sum(i*x for i,x in enumerate(obs))/(4*n)
    pooled=binomhist(n,p)
    return {"observed_hist_0_to_4":obs,"domain_conditioned_expected_hist_0_to_4":pred,
            "observed_harmed":n-obs[0],"domain_conditioned_expected_harmed":n-pred[0],
            "pooled_expected_harmed":n-pooled[0],"observed_minus_domain_expected":pred[0]-obs[0],
            "pooled_read_harm":p,"by_domain":by}

def dependency(per,epqs,domains):
    rr={};eps={d:sorted(ep for ep in epqs if domains[ep]==d) for d in DOMAINS}
    rng=random.Random(SEED)
    resampling=[{d:[rng.choice(ee) for _ in ee] for d,ee in eps.items()} for _ in range(BOOT)]
    for s in SIDES:
        harms={ep:sum(per[(ep,s,q)]["harm"] for q in epqs[ep]) for ep in epqs}
        abswrong={ep:sum(not per[(ep,s,q)]["correct"] for q in epqs[ep]) for ep in epqs}
        base=dep_stat({d:[harms[ep] for ep in ee] for d,ee in eps.items()})
        distributions=collections.defaultdict(list)
        obs_h=[[] for _ in range(5)];exp_h=[[] for _ in range(5)];diff_h=[[] for _ in range(5)]
        for sample in resampling:
            b=dep_stat({d:[harms[ep] for ep in ee] for d,ee in sample.items()})
            for k in ("observed_harmed","domain_conditioned_expected_harmed","observed_minus_domain_expected"):
                distributions[k].append(b[k])
            for i in range(5):
                o=b["observed_hist_0_to_4"][i];e=b["domain_conditioned_expected_hist_0_to_4"][i]
                obs_h[i].append(o);exp_h[i].append(e);diff_h[i].append(o-e)
        base["absolute_wrong_hist_0_to_4"]=[sum(v==i for v in abswrong.values()) for i in range(5)]
        base["domain_abs_wrong_hist"]={d:[sum(abswrong[ep]==i for ep in ee) for i in range(5)] for d,ee in eps.items()}
        base["stratified_scene_bootstrap_95_descriptive"]={k:ci(v) for k,v in distributions.items()}
        base["histogram_bootstrap_95_descriptive"]={"observed":[ci(v) for v in obs_h],"expected":[ci(v) for v in exp_h],"difference":[ci(v) for v in diff_h]}
        rr[str(s)]=base
    return {"by_side":rr,"bootstrap_draws":BOOT,"seed":SEED,"scope":"Post-result descriptive plug-in Binomial(4,p_domain) reference. Whole scene resampling within each domain; refit p_domain in each resample; percentile intervals conditional on this panel, no p-value, no new gate. Four distinct questions need not be exchangeable or disjoint; family/scene heterogeneity and shared evidence can affect fit."}

def best_oracle(per,rend,epqs,domains,shared,budget=BUDGET):
    eps=sorted(epqs);outcomes={};m=shared
    domain_cost=shared;domain_h=domain_correct=0
    mapping=dict(zip(DOMAINS,(512,256,256)))
    def evaluate(ep,choice):
        rs=[per[(ep,s,q)] for q,s in zip(epqs[ep],choice)]
        return (sum(r["cost"] for r in rs)+sum(rend[(ep,s)]["render_seconds"] for s in set(choice)),
                int(any(r["harm"] for r in rs)),sum(r["correct"] for r in rs),choice)
    for ep in eps:
        m+=evaluate(ep,(512,)*4)[0]
        c,h,cor,_=evaluate(ep,(mapping[domains[ep]],)*4);domain_cost+=c;domain_h+=h;domain_correct+=cor
        opts=[evaluate(ep,ch) for ch in itertools.product(SIDES,repeat=4)]
        outcomes[ep]={h:min((x for x in opts if x[1]==h),key=lambda x:(x[0],-x[2],x[3])) for h in (0,1) if any(x[1]==h for x in opts)}
    # Exact finite optimization for each harm count; reconstruction no output of assignments.
    dp={0:(0.,0,collections.Counter())}
    for ep in eps:
        new={}
        for k,(cost,correct,cnt) in dp.items():
            for h,(c,_,cor,ch) in outcomes[ep].items():
                kk=k+h
                if kk>budget:continue
                cand=(cost+c,correct+cor,cnt+collections.Counter(ch))
                if kk not in new or (cand[0],-cand[1])<(new[kk][0],-new[kk][1]):new[kk]=cand
        dp=new
    need(0 in dp,"all-M feasibility")
    r=min(dp,key=lambda h:(dp[h][0],h,-dp[h][1]));cost,correct,cnt=dp[r];cost+=shared
    gross=1-cost/m;base=1-domain_cost/m
    need(gross+1e-10>=base or domain_h>budget,"oracle dominance")
    def describe(h):
        c,cor,ct=dp[h];c+=shared
        return {"harmed_episodes":h,"correct":cor,"cost_seconds":c,"saving":1-c/m,
                "selected_read_counts_by_tier":{str(s):ct[s] for s in SIDES}}
    return {"episode_count":len(eps),"harm_budget_count":budget,"baseline_M_seconds":m,
        "domain_hindsight_512_256_256":{"cost_seconds":domain_cost,"saving":base,"harmed_episodes":domain_h,"correct":domain_correct},
        "optimal_at_observed_budget":describe(r),"optimal_zero_observed_harm":describe(0),
        "gross_increment_vs_domain_pp":100*(gross-base),
        "hypothetical_overhead_fraction_of_M":OVERHEAD,"net_saving_after_hypothetical_overhead":gross-OVERHEAD,
        "net_increment_vs_domain_pp":100*(gross-OVERHEAD-base),
        "trace_gross_gap_below_10pp":gross-base<.10,
        "scope":"Hindsight same-panel cost optimization, 256 tier sequences per scene, exact DP across scenes, 4/48 observed harm. Charges selected-tier JPEG render once per scene/tier, each selected receipt wall/body, all common warmup. Constant 4% overhead is hypothetical extra cost relative to M; no measured selector cost. Switching/cache timing is NOT remeasured and recorded fixed-tier receipts are not counterfactual mixed-tier runtimes. Gap not a population bound or proof routing cannot outperform."}

def self_test():
    need(support({"op":"column_min_row","c":1})&support({"op":"row_max_column","r":2})=={(2,1)},"overlap")
    z=dep_stat({"x":[0,1,2,0]})
    need(z["observed_hist_0_to_4"]==[2,1,1,0,0] and close(sum(z["domain_conditioned_expected_hist_0_to_4"]),4),"histogram")
    per={};rend={};eps={"e":list("abcd")};ds={"e":"table"}
    for s in SIDES:
        rend[("e",s)]={"render_seconds":1.}
        for i,q in enumerate(eps["e"]):
            per[("e",s,q)]={"cost":(10 if s==512 else 2 if s==256 else 20),"harm":int(s==256 and i==0),"correct":int(not(s==256 and i==0))}
    a=best_oracle(per,rend,eps,ds,3.,1)
    need(close(a["optimal_at_observed_budget"]["cost_seconds"],12.) and close(a["optimal_zero_observed_harm"]["cost_seconds"],21.),"oracle exact shared-render test")
    print(json.dumps({"status":"step54e1_closeout_synthetic_self_test_passed","source_data_opened":False,"model_calls":0,"overlapping_support_test":True,"histogram_test":True,"oracle_shared_render_and_budget_test":True},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="cmd",required=True)
    subs.add_parser("self-test")
    a=subs.add_parser("audit");a.add_argument("--source-root",type=Path,default=Path("results/step33"));a.add_argument("--generator",type=Path,default=Path("experiments/step33/prepare_step53a_programmatic_gold_development.py"));a.add_argument("--out",type=Path,required=True);a.add_argument("--confirm-readonly-e1-receipts-and-procedural-keys",action="store_true")
    q=p.parse_args()
    if q.cmd=="self-test":self_test();return
    need(q.confirm_readonly_e1_receipts_and_procedural_keys,"explicit local existing receipt/key read authorization required")
    root=q.source_root.resolve(strict=True);out=q.out.parent.resolve(strict=True)/q.out.name
    need(not out.exists() and not out.is_symlink() and out.suffix==".zip","output exists/wrong suffix")
    need(all(out!=root/name and root/name not in out.parents for name in NAMES.values()),"output inside source")
    rows,per,rend,epqs,domains,shared,programs,inv=collect(root,q.generator)
    result={"status":"step54e1_closeout_readonly_descriptive_complete","post_result":True,"original_stop_preserved":True,"read_only":True,
        "model_calls":0,"judge_calls":0,"network_requests":0,"raw_qa_or_images_exported":False,"private_procedural_keys_decoded_locally":192,
        "new_scenes":0,"no_new_inference_authorized":True,"primary_positive_evidence":False,"source_manifest_pins":PINS,"script_sha256":sha(Path(__file__).read_bytes()),
        "telemetry":telemetry(rows),"evidence_support":structure_summary(epqs,domains,programs),"dependency":dependency(per,epqs,domains),
        "oracle":best_oracle(per,rend,epqs,domains,shared),"receipt_inventory":inv}
    need(abs(result["oracle"]["baseline_M_seconds"]-773.2523841)<1e-5,"source replay M cost")
    need(abs(result["oracle"]["domain_hindsight_512_256_256"]["cost_seconds"]-601.62078684)<1e-5 and result["oracle"]["domain_hindsight_512_256_256"]["harmed_episodes"]==1,"source replay domain baseline")
    payload={"summary.json":encode(result),"README.md":b"One post-result read-only audit of sealed E.1 development outputs. No raw QA, images, per-scene predictions, or reviewer details exported. All original gates and stop decisions retained. Visual token counts and cache hit state unavailable. No causal runtime inference.\n"}
    mb=encode({k:sha(v) for k,v in payload.items()});payload["manifest.json"]=mb
    with out.open("xb") as f,zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in payload.items():z.writestr(k,v)
    with zipfile.ZipFile(out) as z:need(z.testzip() is None and all(sha(z.read(k))==sha(v) for k,v in payload.items()),"export integrity")
    print(json.dumps({k:result[k] for k in ("status","model_calls","original_stop_preserved","source_manifest_pins","oracle")} | {"path":str(out),"archive_sha256":sha(out.read_bytes()),"manifest_sha256":sha(mb)},indent=2))
if __name__=="__main__":
    try:main()
    except (ValueError,KeyError,TypeError,OSError) as e:raise SystemExit("CLOSEOUT STOPPED: "+str(e))
