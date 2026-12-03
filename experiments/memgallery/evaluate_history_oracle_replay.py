#!/usr/bin/env python3
"""H6 development-only replay on an immutable H5b checkpoint100 ZIP.
Requires NumPy; no inference, no benchmark QA access. Costs are recorded per-cell
costs reused counterfactually, not fresh timing measurements.
"""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np

EPS = 1e-10
RHO = 0.5
ONLINE = "results/memgallery/history_probe_online_dev_v1/"
POOL = "results/memgallery/history_probe_pool_dev_v1/"

def canon(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()

def sha(x):
    return hashlib.sha256(x).hexdigest()

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def load_archive(path):
    with zipfile.ZipFile(path) as z:
        def j(name): return json.loads(z.read(name))
        s=j(ONLINE+"state.json")
        cfg=j(POOL+"config.json")
        require(s["pool_config_sha256"]==sha(z.read(POOL+"config.json")),"Pool hash")
        for name,digest in cfg["manifest_hashes"].items():
            require(sha(z.read(POOL+name))==digest,"Manifest hash "+name)
        arms=j(POOL+"allocations.json")
        probes=j(POOL+"probes.json")
        cells={c["cell_id"]:c for c in j(POOL+"cells.json")}
        require(len(arms)==20 and len(probes)==5 and len(cells)==100,"Pool shape")
        ids=[a["arm_id"] for a in arms]
        qs=[q["probe_id"] for q in probes]
        require(ids==[f"A{i:02d}" for i in range(20)] and qs==[f"Q{i:02d}" for i in range(1,6)],"Pool order")
        require(s["rho"]==RHO and s["tie_policy"]=="cheapest_feasible_then_core_order","Policy")
        R=np.full((20,5),np.nan); tokens=R.copy(); seconds=R.copy()
        batches=[]
        require(len(s["batches"])==20,"Batch count")
        for b in s["batches"]:
            k=b["number"]; bd=ONLINE+f"batch_{k:03d}/"
            p=j(bd+"scoring_packet.json"); d=j(bd+"score_decisions.json")
            mp=j(bd+"scoring_mapping_private.json")
            require(b["status"]=="closed" and k==len(batches)+1,"Batch status")
            require(sha(canon({a:v for a,v in p.items() if a!="packet_id"}))==p["packet_id"]==d["packet_id"]==b["packet_id"],"Packet hash")
            require(sha(z.read(bd+"score_decisions.json"))==b["scores_sha256"],"Score hash")
            require(set(mp.values())==set(b["selected"]) and len(mp)==5,"Mapping")
            require(len(d["rows"])==5 and {r["response_id"] for r in d["rows"]}==set(mp),"Score inventory")
            answers={a["response_id"]:a for a in p["answers"]}
            for row in d["rows"]:
                cid=mp[row["response_id"]]; c=s["cells"][cid]
                i=ids.index(cells[cid]["arm_id"]); q=qs.index(cells[cid]["probe_id"])
                require(np.isnan(R[i,q]) and c["batch"]==k and c["status"]=="scored","Duplicate or unscored cell")
                ans=answers[row["response_id"]]; pr=probes[q]
                for a,v in [("probe_id","probe_id"),("question","question"),("reference_answer","reference_answer"),("rubric","rubric"),("original_scoring_key","scoring_key")]:
                    require(ans[a]==pr[v],"Changed rubric/question")
                require(set(row["judgments"])==set(pr["rubric"]) and set(row["judgments"].values())<={"yes","no"},"Nonexact judgment")
                r=sum(v=="yes" for v in row["judgments"].values())/2
                require(c["interval"]==[r,r] and c["judgments"]==row["judgments"],"Score/state mismatch")
                raw=j(bd+"raw/"+cid+".json")
                require(raw["done"] and raw["done_reason"]=="stop" and raw["message"]["content"]==ans["answer"]==c["answer"],"Raw answer mismatch")
                require(raw["prompt_eval_count"]==c["prompt_tokens"] and raw["eval_count"]==c["generated_tokens"],"Token mismatch")
                R[i,q]=r; tokens[i,q]=c["prompt_tokens"]+c["generated_tokens"]; seconds[i,q]=c["seconds"]
            batches.append(b)
        require(np.isfinite(R).all(),"Missing rewards")
        require(np.isfinite(tokens).all() and np.isfinite(seconds).all() and (tokens>0).all() and (seconds>0).all(),"Invalid recorded costs")
        return arms,probes,R,tokens,seconds,batches,s

def domain(cost):
    b=sorted(set(map(int,cost)))
    return [(x,np.flatnonzero(cost<=x),(b[k+1]-x)/b[-1] if k+1<len(b) else 0.,0) for k,x in enumerate(b)]

# Same contrast, tie, and witness formulas as the H5b certificate core.
def contrast(L,H):
    d=H[None,:,:]-L[:,None,:]
    ii=np.arange(len(L)); d[ii,ii,:]=0.
    return (1-RHO)*d.mean(2)+RHO*d.max(2),d

def state(L,H,dom):
    upper,ud=contrast(L,H); lower,ld=contrast(H,L)
    st=[]
    for b,f,w,base in dom:
        ix=np.ix_(f,f); u=upper[ix].max(1); l=lower[ix].max(1)
        ties=f[u<=u.min()+EPS]; a=int(base if base in ties else ties[0])
        U=float(u.min()); V=float(l.min())
        require(U+EPS>=V,"Inverted certificate")
        st.append((b,f,w,base,a,U,V,u,l))
    return st,upper,lower,ud,ld

def witness_row(score,matrix,diffs,i,f,w):
    vals=matrix[i,f]; ties=f[vals>=vals.max()-EPS]
    for j in ties:
        if i==j: continue
        d=diffs[i,j]; qs=d>=d.max()-EPS
        weight=((1-RHO)/len(qs)+RHO*qs.astype(float)/qs.sum())*w/len(ties)
        score[i]+=weight; score[j]+=weight

def choose_batch(L,H,dom,mask,k,method,rng):
    unavailable=mask.copy(); selected=[]
    if method=="witness":
        st,upper,lower,ud,ld=state(L,H,dom)
        score=np.zeros_like(L)
        for _,f,w,_,a,U,V,_,l in st:
            if len(f)<2 or U-V<=EPS or w<=0: continue
            witness_row(score,upper,ud,a,f,w)
            opt=f[l<=V+EPS]
            for i in opt: witness_row(score,lower,ld,int(i),f,w/len(opt))
        score*=H-L
    for _ in range(k):
        eligible=~unavailable
        if not eligible.any(): break
        if method=="random":
            choices=np.argwhere(eligible)
            ij=tuple(choices[rng.integers(len(choices))])
        elif method=="balanced":
            # Row-first coverage, then column coverage, random tie-breaking.
            choices=np.argwhere(eligible)
            rows=unavailable.sum(1)[choices[:,0]]
            choices=choices[rows==rows.min()]
            cols=unavailable.sum(0)[choices[:,1]]
            choices=choices[cols==cols.min()]
            ij=tuple(choices[rng.integers(len(choices))])
        else:
            mx=score[eligible].max()
            if mx<=EPS:
                ij=min(map(tuple,np.argwhere(eligible)),key=lambda x:(int(unavailable[x[0]].sum()),int(unavailable[:,x[1]].sum()),x))
            else:
                ij=tuple(np.argwhere(eligible&(score>=mx-EPS))[0])
        unavailable[ij]=True; selected.append(tuple(map(int,ij)))
    return selected

def metrics(st,exact):
    w=np.array([x[2] for x in st])
    g=np.array([max(0,x[5]-x[6]) for x in st])
    e=np.array([max(0,y[7][np.flatnonzero(y[1]==x[4])[0]]-y[5]) for x,y in zip(st,exact)])
    require(np.all(e<=g+EPS),"Certificate violation")
    return dict(gap=float(w@g),max_gap=float(g.max()),excess=float(w@e),max_excess=float(e.max()))

def replay(R,tokens,seconds,dom,method,bsize,seed,recorded=None):
    rng=np.random.default_rng(seed)
    L=np.zeros_like(R); H=np.ones_like(R); mask=np.zeros_like(R,dtype=bool)
    exact=state(R,R,dom)[0]
    trace=[dict(calls=0,tokens=0,seconds=0.,**metrics(state(L,H,dom)[0],exact))]
    count=0; tok=0; sec=0.; batch=0
    while count<R.size:
        selected=choose_batch(L,H,dom,mask,min(bsize,R.size-count),method,rng)
        if recorded is not None:
            actual=[f"A{i:02d}_Q{q+1:02d}" for i,q in selected]
            require(actual==recorded[batch]["selected"],"H5b selection mismatch")
        for ij in selected:
            L[ij]=H[ij]=R[ij]; mask[ij]=True
            tok+=int(tokens[ij]); sec+=float(seconds[ij])
        count+=len(selected); batch+=1
        m=metrics(state(L,H,dom)[0],exact)
        if recorded is not None:
            require(abs(m["gap"]-recorded[batch-1]["gap_after"])<EPS,"H5b gap mismatch")
        require(m["gap"]<=trace[-1]["gap"]+EPS and m["max_gap"]<=trace[-1]["max_gap"]+EPS,"Nonmonotonic certificate")
        trace.append(dict(calls=count,tokens=tok,seconds=sec,**m))
    return trace

def first(trace,field):
    return next(r for r in trace if r[field]<=EPS)

def at(trace,axis,budget):
    return next(r for r in reversed(trace) if r[axis]<=budget+EPS)

def auc(trace,field):
    # Left-held metric between completed batches, normalized by 100 calls.
    return sum((b["calls"]-a["calls"])*a[field] for a,b in zip(trace,trace[1:]))/trace[-1]["calls"]

def summarize(trace,ref):
    c=first(trace,"max_gap"); a=first(trace,"max_excess")
    d=dict(cert_calls=c["calls"],cert_tokens=c["tokens"],cert_seconds=c["seconds"],
           first_exact_calls=a["calls"],gap_auc=auc(trace,"gap"),excess_auc=auc(trace,"excess"))
    for n in (25,50,75):
        r=at(trace,"calls",n); d[f"gap_{n}"]=r["gap"]; d[f"excess_{n}"]=r["excess"]
    for axis in ("tokens","seconds"):
        r=at(trace,axis,ref[axis]); d[f"gap_at_ref_{axis}"]=r["gap"]; d[f"excess_at_ref_{axis}"]=r["excess"]
        d[f"max_gap_at_ref_{axis}"]=r["max_gap"]
    return d

def writecsv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=100)
    args=p.parse_args()
    require(args.seeds>0,"seeds must be positive")
    args.output.mkdir(parents=True,exist_ok=True)
    arms,probes,R,T,S,batches,source=load_archive(args.checkpoint)
    dom=domain(np.array([a["memory_bytes"] for a in arms]))
    allrows=[]; runs=[]; oracles=[]
    for scenario,Rt in [("answer",R),("q05_target_image_gate",R.copy())]:
        if scenario!="answer":
            # Independent sensitivity: target image 2 must be retained for Q05.
            for i,a in enumerate(arms):
                if a["allocation"].split(":")[1][1]=="D": Rt[i,4]=0.
        exact=state(Rt,Rt,dom)[0]
        for b,f,w,_,a,U,V,u,l in exact:
            oracles.append(dict(scenario=scenario,budget_bytes=b,weight=w,selected_arm=arms[a]["arm_id"],optimal_regret=U))
        reftrace=replay(Rt,T,S,dom,"witness",5,0,batches if scenario=="answer" else None)
        ref=first(reftrace,"max_gap")
        for method,bs,ns in [("witness",1,1),("witness",2,1),("witness",5,1),("witness",10,1),("random",5,args.seeds),("balanced",5,args.seeds)]:
            for seed in range(ns):
                trace=reftrace if method=="witness" and bs==5 else replay(Rt,T,S,dom,method,bs,seed)
                ident=dict(scenario=scenario,method=method,batch_size=bs,seed=seed)
                runs.append(dict(**ident,**summarize(trace,ref)))
                allrows.extend(dict(**ident,**r) for r in trace)
    writecsv(args.output/"trajectories.csv",allrows)
    writecsv(args.output/"runs.csv",runs)
    writecsv(args.output/"oracle_by_budget.csv",oracles)
    writecsv(args.output/"reward_matrix.csv",[dict(arm=a["arm_id"],allocation=a["allocation"],memory_bytes=a["memory_bytes"],**{q["probe_id"]:float(R[i,j]) for j,q in enumerate(probes)}) for i,a in enumerate(arms)])
    groups=[]
    for key in dict.fromkeys((r["scenario"],r["method"],r["batch_size"]) for r in runs):
        rows=[r for r in runs if (r["scenario"],r["method"],r["batch_size"])==key]
        out=dict(scenario=key[0],method=key[1],batch_size=key[2],n=len(rows))
        for m in [k for k in rows[0] if k not in ("scenario","method","batch_size","seed")]:
            v=np.array([r[m] for r in rows])
            out[m+"_mean"]=float(v.mean())
            out[m+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else None
            out[m+"_median"]=float(np.median(v))
        out["cert_by_75_rate"]=float(np.mean([r["cert_calls"]<=75 for r in rows]))
        groups.append(out)
    (args.output/"summary.json").write_text(json.dumps(dict(
        protocol="bamo-h6-development-replay-v1",archive_sha256=sha(args.checkpoint.read_bytes()),
        seeds=args.seeds,rho=RHO,scope="one selected development episode; replay of fixed observed outcomes; not independent evaluation",
        groups=groups),indent=2)+"\n")
    for g in groups:
        print(g["scenario"],g["method"],g["batch_size"],"cert",round(g["cert_calls_mean"],3),"AUC",round(g["gap_auc_mean"],6),"gap50",round(g["gap_50_mean"],6))
    print("Saved:",args.output)

if __name__=="__main__":
    main()
