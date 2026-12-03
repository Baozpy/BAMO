#!/usr/bin/env python3
"""Lock H9c reviewed visual probes; no inference or target QA access."""
import argparse, collections, hashlib, importlib.util, json, tempfile, zipfile
from pathlib import Path
from fractions import Fraction

GEN_SHA="f81313fa611c8e46cb5acc353c61f82e2d048db27d763b0ade2376c5b3899786"
ARCHIVE_SHA="efe08ed0f733a830a6184c76f811442173a081c0e2bc9778de5d98c79a159954"
DEC_SHA="dfe6fed71569da30c796ea5af2846421986dc1d07c1a8a204250ad867b01c64b"
PID="7619c6bbaa6306c71da3fe3c71be2a0e8b8f13f3b398e645fd0a96007260bf07"
PROTOCOL="bamo-h9-visual-semantic-lock-v1"
CRITERIA=["question_valid","answer_correct","scoring_key_valid","image_sufficient","distinct_proposition"]
DIAGNOSTICS=["text_alone_sufficient","other_images_plus_text_sufficient"]
EPISODES={f"h9ep{i:02d}":m for i,m in enumerate((2,3,2,2,2),1)}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(path): return sha(path.read_bytes())
def canonical(obj): return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def load(path): return json.loads(path.read_bytes())
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\\n",encoding="utf-8")
def validate_review(archive,decisions):
    require(digest(archive)==ARCHIVE_SHA,"Review archive hash mismatch")
    require(digest(decisions)==DEC_SHA,"Review decisions hash mismatch")
    with zipfile.ZipFile(archive) as z:
        names=z.namelist(); require(len(names)==len(set(names))==13,"ZIP inventory")
        m=json.loads(z.read("manifest.json"))
        require(len(m)==12 and set(m)==set(names)-{"manifest.json"},"Manifest inventory")
        require(all(sha(z.read(k))==v for k,v in m.items()),"Archive file hash mismatch")
        p=json.loads(z.read("review_packet.json"))
        require(p["packet_id"]==PID==sha(canonical({k:v for k,v in p.items() if k!="packet_id"})),"Packet ID")
        require(p["protocol"]=="bamo-h9-visual-probes-v1" and p["review_protocol"]=="bamo-h9-visual-semantic-review-v1","Packet protocol")
        require(p["criteria"]==CRITERIA and p["diagnostics"]==DIAGNOSTICS and p["requested_slots"]==22 and p["structural_accepted"]==15,"Packet contract")
        require({e["episode_alias"]:len(e["images"]) for e in p["episodes"]}==EPISODES and sum(len(e["rounds"]) for e in p["episodes"])==64,"Episode inventory")
        ims={(e["episode_alias"],im["image_id"]):im for e in p["episodes"] for im in e["images"]}
        require(len(ims)==11 and set(m)=={"review_packet.json"}|{im["asset"] for im in ims.values()},"Original image inventory")
        require(all(m[im["asset"]]==im["sha256"] for im in ims.values()),"Image lock mismatch")
    d=load(decisions)
    require(set(d)=={"protocol","packet_id","reviewer","rows"} and d["protocol"]==p["review_protocol"] and d["packet_id"]==PID and d["reviewer"]=="chatgpt_model_assisted_single_reviewer","Decision contract")
    ids=[f"B{i:03d}" for i in range(1,16)]
    require([c["review_id"] for c in p["candidates"]]==ids and [r["review_id"] for r in d["rows"]]==ids,"Review IDs/order")
    audit=[];locked=[]
    for c,r in zip(p["candidates"],d["rows"]):
        require((c["episode_alias"],c["image_id"]) in ims,"Candidate image missing")
        require(set(r)=={"review_id","judgments","notes","rubric_type","rubric"} and isinstance(r["notes"],str) and r["notes"].strip(),"Decision fields")
        j=r["judgments"];require(set(j)==set(CRITERIA+DIAGNOSTICS) and all(v in ("yes","no","uncertain") for v in j.values()),"Judgment inventory")
        passed=all(j[k]=="yes" for k in CRITERIA) and all(j[k]=="no" for k in DIAGNOSTICS)
        if passed:
            require(r["rubric_type"] in ("atomic","content") and isinstance(r["rubric"],dict) and set(r["rubric"])=={"criterion_1","criterion_2"} and all(isinstance(v,str) and v.strip() for v in r["rubric"].values()),"Missing rubric")
        else:require(r["rubric"] is None and r["rubric_type"] is None,"Excluded rubric")
        row={**c,**r,"passed":passed}
        audit.append(row)
        if passed:
            qk=sha(canonical([c["episode_alias"],c["question"],c["reference_answer"],r["rubric_type"],r["rubric"]]))
            locked.append({**row,"query_key":qk})
    require(len(locked)==13 and len({r["query_key"] for r in locked})==13,"Locked probe count")
    return p,d,audit,locked

def metrics(p,locked):
    out=[]
    for ep,m in EPISODES.items():
        qs=[r for r in locked if r["episode_alias"]==ep]; n=len(qs);a=3**m
        out.append(dict(episode_alias=ep,images=m,covered_images=len({r["image_id"] for r in qs}),requested=2*m,structural=sum(r["episode_alias"]==ep for r in p["candidates"]),validated=n,allocations=a,reward_cells=a*n,common_calibration_cells=3*n,remaining_cells=(a-3)*n))
        for r in qs:r["weight"]={"numerator":1,"denominator":n}
    return out, {k:sum(r[k] for r in out) for k in ("images","covered_images","requested","structural","validated","allocations","reward_cells","common_calibration_cells","remaining_cells")}

def verify_local(root,archive,p,locked,helper_dir):
    gp=Path(__file__).resolve().parent/"run_h9_visual_probes.py"
    require(digest(gp)==GEN_SHA,"Generation script hash mismatch")
    spec=importlib.util.spec_from_file_location("h9gen",gp); G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G)
    G.setup(helper_dir)
    pool=root/"results/memgallery/h9_quality_pool_v1";src=root/"results/memgallery/h9_visual_probes_v1"
    req=G.load_pool(pool)
    with G.H.mutex(src):
        state=G.state(src,req)
        require(all(x["status"] in G.TERMINAL for x in state["calls"].values()),"Generation not terminal")
        summary=load(src/"summary.json")
        require(summary["status"]=="generation_finished_semantic_review_pending" and summary["recorded_slots"]==22 and summary["structural_accepted"]==15,"Generation summary")
        require(summary["script_sha256"]==GEN_SHA and summary["pool_summary_sha256"]==G.POOL_SHA and summary["requests_sha256"]==G.REQUESTS_SHA,"Generation summary locks")
        require(summary["reward_calls"]==summary["target_qa_fields_used"]==summary["validation_test_dialogue_files_opened"]==0,"Generation scope")
        require(all(digest(src/k)==v for k,v in summary["output_hashes"].items()),"Generation summary output hash")
        slots=[]
        for key in state["order"]:
            ep,iid=key.split("__")
            for x in state["calls"][key]["slots"]:
                slots.append(dict(request_id=key,episode_alias=ep,image_id=iid,probe_id=key+"__"+x["slot"],**x))
        accepted=[x for x in slots if x["status"]=="structural_accept"]
        require(slots==load(src/"slot_records.json") and accepted==load(src/"probes.json"),"Slot/accepted ledger mismatch")
        require(len(slots)==22 and len(accepted)==15,"Rebuilt ledger count")
        ordered=sorted(accepted,key=lambda x:sha(("BAMO-H9-blind-v1|"+x["probe_id"]).encode()))
        candidates=[]; mapping={}
        for i,x in enumerate(ordered,1):
            rid=f"B{i:03d}";v=x["proposal"];mapping[rid]=x["probe_id"]
            candidates.append(dict(review_id=rid,episode_alias=x["episode_alias"],image_id=x["image_id"],question=v["question"],reference_answer=v["reference_answer"],scoring_key=v["scoring_key"],visual_detail=v["visual_detail"]))
        require(candidates==p["candidates"],"Rebuilt candidate mismatch")
        require(load(src/"review_packet.json")==p,"Local review packet mismatch")
        require(load(src/"review_mapping_private.json")==dict(packet_id=PID,generation_state_sha256=digest(src/"state.json"),mapping=mapping),"Private mapping mismatch")
        histories=[]
        with zipfile.ZipFile(archive) as z:
            for ep in sorted(EPISODES):
                h=load(pool/ep/"history.json");ims=[]
                for im in h["images"]:
                    name=f"images/{ep}/{Path(im['asset']).name}"
                    require((pool/ep/im["asset"]).read_bytes()==z.read(name),"Original image byte mismatch")
                    ims.append(dict(image_id=im["image_id"],asset=name,sha256=im["sha256"],round_ids=im["round_ids"]))
                histories.append(dict(episode_alias=ep,rounds=h["rounds"],images=ims))
        require(histories==p["episodes"] and p["rules"]==G.REVIEW_RULES,"Rebuilt histories/rules mismatch")
        for r in locked:r["probe_id"]=mapping[r["review_id"]]
        return dict(pool_summary_sha256=G.POOL_SHA,generation_summary_sha256=digest(src/"summary.json"),generation_state_sha256=digest(src/"state.json"),generation_script_sha256=GEN_SHA,slot_status=dict(collections.Counter(x["status"] for x in slots)),call_status=summary["call_status"],cost=summary["cost"],context_flagged_calls=summary["context_flagged_calls"])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--root",type=Path,default=Path("."));ap.add_argument("--archive",type=Path,default=Path.home()/"Downloads/bamo_h9_visual_semantic_review_v1.zip");ap.add_argument("--decisions",type=Path,default=Path.home()/"Downloads/h9_visual_semantic_review_decisions_v1.json");ap.add_argument("--helper-dir",type=Path);ap.add_argument("--output",type=Path);ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    p,d,audit,locked=validate_review(a.archive,a.decisions);by,totals=metrics(p,locked)
    require(totals["reward_cells"]==153 and totals["common_calibration_cells"]==39 and totals["remaining_cells"]==114 and totals["covered_images"]==8,"Accounting mismatch")
    if a.self_test:
        print(json.dumps(dict(packet_id=PID,totals=totals,by_episode=by,model_calls=0),indent=2))
        print("H9c review self-test passed (actual archive and decisions; local generation ledger not checked).");return
    sources=verify_local(a.root,a.archive,p,locked,a.helper_dir)
    out=a.output or a.root/"results/memgallery/h9_visual_semantic_lock_v1"
    require(not out.exists(),"Output already exists; preserve it or use --output")
    out.parent.mkdir(parents=True,exist_ok=True)
    # Construct in a temporary sibling before publishing the new directory.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/"lock";dest.mkdir()
        protocol=dict(protocol=PROTOCOL,weighting="uniform over validated distinct probes within episode; equal episode macro",quality_states=["D","L","M"],calibration="per probe DDD... plus target-image L and M with all other images dropped",budget_weighting="locked pool interval widths",replacement=False,reward_calls_authorized=0,target_qa_access=False)
        for name,obj in [("review_decisions.json",d),("semantic_audit.json",audit),("locked_probes.json",locked),("episode_metrics.json",by),("evaluation_protocol.json",protocol)]:dump(dest/name,obj)
        manifest={f.name:digest(f) for f in sorted(dest.iterdir())}
        dump(dest/"manifest.json",manifest)
        summary=dict(protocol=PROTOCOL,status="h9_visual_semantic_review_locked_reward_plan_pending",packet_id=PID,archive_sha256=ARCHIVE_SHA,decisions_sha256=DEC_SHA,script_sha256=digest(Path(__file__)),sources=sources,totals=totals,by_episode=by,manifest_files=len(manifest),manifest_sha256=digest(dest/"manifest.json"),model_calls=0,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,context_certified=False,scope="original-train session-disjoint development; one model-assisted reviewer; no reward acquisition or target transfer")
        dump(dest/"summary.json",summary);dest.rename(out)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":main()
