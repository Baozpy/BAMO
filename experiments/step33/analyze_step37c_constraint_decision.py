#!/usr/bin/env python3
"""BAMO Step37C. Offline sensitivity analysis of the exact reviewed Step37B design."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import tempfile

SCRIPT = "007e3f82bbc8582cb8ab6db94de6be90f6dbf450e2bd22d9f8746443f99b4091"
DESIGN = "a63447b7a376a5a0f51ec04b08d08bca04b421e241455f3788646e23b237ed40"
REVIEW = "18d7f9c894fed2b2316d5491559acc04c2b3cfcefa8effe143536a0bf2cb394d"
SUB = "9666b972a1b8753be7e7fbb6896642c4039f97d6e24befd5cf839e380742bb4b"
R = Path("results/step33/yanami_step37_constraint_semantic_review_v1")
OUT = Path("results/step33/yanami_step37_constraint_decision_v1")
MODES = ("recent","first_recent","max_notes","shortest_first")
CAPS = (128,256,384,512)

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def hash_bytes(blob):
    return sha256(blob).hexdigest()

def load_b():
    path=Path(__file__).resolve().with_name("audit_step37_constraint_design.py")
    require(path.is_file() and not path.is_symlink() and hash_bytes(path.read_bytes())==SCRIPT,
            "Place the original audit_step37_constraint_design.py beside this script.")
    spec=importlib.util.spec_from_file_location("step37b_pinned",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def locate(root,provided):
    if provided is not None:
        options=[provided]
    else:
        options=[root/R/"submission_private.json"]
        options+=sorted((Path.home()/"Downloads").glob("step37b_semantic_review_submission*.json"))
    for p in options:
        if p.is_file() and not p.is_symlink():
            raw=p.read_bytes()
            if hash_bytes(raw)==SUB:
                return raw
    raise ValueError("Exact Step37B review not found. Supply --submission with the original JSON (SHA-256 "+SUB+").")

def replay_b(b,root,raw):
    require(hash_bytes(raw)==SUB,"submission hash")
    data=b.prior(root)
    summary,design=b.analyze(data)
    require(b.sha(b.manifest(design))==DESIGN,"design replay mismatch")
    review,review_files=b.collect(raw,DESIGN)
    require(b.sha(b.manifest(review_files))==REVIEW,"review replay mismatch")
    require(b.seal(root/b.B,design)==DESIGN and b.seal(root/R,review_files)==REVIEW,"output mismatch")
    return summary,review,b.decode(design["design_private.json"]),b.decode(raw)

def shortest(lengths,cap):
    # Match Step37B tie handling: prefer a later index at equal byte cost.
    kept=[]
    for i in sorted(range(len(lengths)),key=lambda j:(lengths[j],-j)):
        if lengths[i]>cap:
            break
        cap-=lengths[i]
        kept.append(i)
    return tuple(sorted(kept))

def group_and_map(b,docs,submission):
    packet,_,key,_=b.reviewer()
    verdicts={x["id"]:x["verdict"] for x in submission["judgments"]}
    lookup={(x["commission"],x["change"],x["surviving_rule"]):x["id"] for x in packet["items"]}
    require(len(lookup)==len(verdicts)==36,"review lookup")
    title_to_topic={v[0]:k for k,v in b.ITEMS.items()}
    groups=defaultdict(list)
    freq=Counter()
    usage=Counter()
    for doc in docs.values():
        notes=doc["notes"]
        topics=tuple(title_to_topic[s.splitlines()[0]] for s in notes)
        lengths=tuple(map(b.utf,notes))
        freq[lengths,topics]+=1
        for q in doc["queries"]:
            i=q["target"]
            update,proposal,_=q["query"].splitlines()
            title,change=proposal.split(" — ")
            etitle,*clauses=notes[i].splitlines()
            require(title==etitle,"target mismatch")
            rules=[x.split(": ",1) for x in clauses]
            remain,=[text for version,text in rules if " "+version.lower()+" version" not in update]
            rid=lookup[title,change,remain]
            usage[rid]+=1
            source=key[rid]
            require(source["topic"]==topics[i],"review topic mismatch")
            require((source["expected"]=="blocked")==(q["expected"]=="HOLD"),"label mismatch")
            masked=(i,tuple(notes[:i]+notes[i+1:]),tuple(x[0] for x in rules),q["query"])
            groups[masked].append((topics[i],q["expected"],verdicts[rid],source["expected"],topics))
    require(len(groups)==864 and len(usage)==36 and set(usage.values())=={48},"coverage")
    counts=Counter()
    affected=Counter()
    for pair in groups.values():
        require(len(pair)==2 and {x[1] for x in pair}=={"HOLD","APPLY"} and pair[0][4]==pair[1][4],"pair")
        for e,expected,v,old,topics in pair:
            counts[v]+=1
        if any(v!=old for _,_,v,old,_ in pair):
            affected[pair[0][0]]+=1
    require(dict(affected)=={"D005":48,"D006":48} and counts["ambiguous"]==96,"review scope")
    return freq,counts,affected

def sweep(b,freq,issues):
    scopes=("original","drop_affected_targets","drop_affected_blocks")
    grid={k:{} for k in scopes}
    hits=0
    agrees=0
    for cap in range(128,513):
        counts={s:Counter() for s in scopes}
        for (lens,topics),n in freq.items():
            idx={m:b.choose(lens,cap,m) for m in MODES[:-1]}
            idx["shortest_first"]=shortest(lens,cap)
            hits+=n
            agrees+=n*(idx["max_notes"]==idx["shortest_first"])
            if cap not in CAPS:
                continue
            for s in scopes:
                if s=="drop_affected_blocks" and issues.intersection(topics):
                    continue
                # Select on the original three notes, even for target-only sensitivity.
                eligible={j for j,e in enumerate(topics) if s!="drop_affected_targets" or e not in issues}
                counts[s]["pairs"]+=n*len(eligible)
                for m,ids in idx.items():
                    require(sum(lens[j] for j in ids)<=cap,"byte cap")
                    counts[s][m]+=n*len(eligible.intersection(ids))
        if cap in CAPS:
            for s,c in counts.items():
                grid[s][str(cap)]=dict(pairs=c["pairs"],slots=2*c["pairs"],
                    retained={m:c[m] for m in MODES},
                    deterministic_upper_correct={m:c["pairs"]+c[m] for m in MODES})
    require(hits==agrees==385*288,"selection mismatch")
    require([grid[s]["128"]["pairs"] for s in scopes]==[864,768,576],"sensitivity denominators")
    return grid,hits

def analyze(b,root,raw):
    original,review,docs,submission=replay_b(b,root,raw)
    freq,counts,affected=group_and_map(b,docs,submission)
    grid,hits=sweep(b,freq,set(affected))
    for cap,v in grid["original"].items():
        for m in MODES[:-1]:
            z=original["new_design"]["whole_note_budget"][m+"_"+cap]
            require(v["deterministic_upper_correct"][m]==z["upper_correct_of_1728"],"replay")
    summary=dict(status="step37c_constraint_decision_complete_no_inference",
        design_manifest_sha256=DESIGN,review_manifest_sha256=REVIEW,submission_sha256=SUB,
        script_sha256=hash_bytes(Path(__file__).read_bytes()),agreement_of_36=review["agreement_of_36"],
        review_provenance=review["provenance"],transitions=review["transitions"],
        logical_verdict_counts=counts,affected_pairs_by_topic=affected,
        unaffected_pairs=864-sum(affected.values()),whole_block_exclusion_pairs=grid["drop_affected_blocks"]["128"]["pairs"],
        budget_points=385,histories=288,shortest_first_exact_subset_matches=hits,
        comparisons=385*288,labels_changed=False,**b.FLAGS)
    protocol=dict(
        scope="Post hoc development analysis. No source QA, calibration or test reads. Model-assisted review only.",
        original="Uses the original labels even for disputed items. Never interpreted as adjudication.",
        drop_affected_targets="Withhold all queries targeting D005 or D006. Preserve all notes and original allocation. No partial pair deletion.",
        drop_affected_blocks="Exclude both three-topic blocks containing D005 or D006. Four blocks remain.",
        bound="For length and position selectors on this balanced design, an omitted target yields equal conflicting labels. Upper correct = eligible pairs + retained eligible notes, aggregated across histories. These are optimistic limits, not measured performance.",
        comparison="Each original note has equal unit value for the count objective. Shortest-first, breaking ties by later index, maximizes cardinality then minimizes cost. No claims about true QA utility or other representations.",
        decision="Archive as a binding diagnostic. No bulk run. Use heterogeneous marginal QA values and a byte-matched shortest-first control in future development.")
    files={"summary.json":b.enc(summary),"sensitivity.json":b.enc(grid),"protocol.json":b.enc(protocol)}
    return dict(summary,decision_manifest_sha256=b.seal(root/OUT,files))

def selftest(b):
    n=0
    for lens in product((1,2,3,5),repeat=3):
        for cap in range(16):
            require(shortest(lens,cap)==b.choose(lens,cap,"max_notes"),"synthetic greedy mismatch")
            n+=1
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)/"bad.json"
        p.write_bytes(b"{}")
        try:
            locate(Path(t),p)
        except ValueError:
            pass
        else:
            raise AssertionError("bad submission accepted")
    return dict(status="step37c_self_test_passed",synthetic_subsets_checked=n,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","replay"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--submission",type=Path)
    a=p.parse_args()
    b=load_b()
    root=a.root.resolve()
    result=selftest(b) if a.action=="self-test" else analyze(b,root,locate(root,a.submission))
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
