#!/usr/bin/env python3
"""BAMO Step36C.4 / C.5. Offline replay of a single frozen, selected review.
Python 3.9+. Uses only the standard library. Never edits evaluation data.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

BASE = Path("results/step33")
REVIEW = BASE / "yanami_prospective_blind_review_v1"
RUN = BASE / "yanami_prospective_representation_qa_run_v1"
ALLOC = BASE / "yanami_prospective_representation_allocation_v1"
OUT = BASE / "yanami_prospective_blind_review_analysis_v1"
PINS = {
    REVIEW: "a9cc3b7f651ab4848957be7bb96a1453de46799f717d740753bf88b26b997ef2",
    RUN: "1d2ae30e0b2f1599a7b0d9ad310dc7dd4f28f3940369d62930dd020a5babacd0",
    ALLOC: "e7e10add6844b2e2a31697d97388c9c433a1c7a5961e7867a324da82d9835a85",
}
SUB_SHA = "815c02e5c1ba2811ba2248fcb6b32b331e46d06a72ff3bad5c579d29963143cc"
PACKET = "cbd9ab08a2e2ff48377fdc03ae1867d0fc85c6734b95c310eb39ab7fb78b6634"
H, C = "hybrid", "matched_bytes_pixels"
B = (1,2,3)
LABEL = {(0,0):"no", (1,1):"yes", (0,1):"uncertain"}
VALUE = {v:k for k,v in LABEL.items()}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(x):
    return hashlib.sha256(x).hexdigest()

def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',',':'), allow_nan=False).encode()

def nodup(pairs):
    obj = dict(pairs)
    check(len(obj)==len(pairs), "duplicate JSON key")
    return obj

def decode(raw):
    obj = json.loads(raw, object_pairs_hook=nodup)
    dump(obj)
    return obj

def source(root, folder, names):
    d = root / folder
    mp = d / "manifest.json"
    check(d.is_dir() and not d.is_symlink() and not mp.is_symlink(), "invalid directory or manifest")
    raw = mp.read_bytes()
    check(sha(raw)==PINS[folder], "manifest mismatch " + str(folder))
    manifest = decode(raw)
    out = {}
    for name in names:
        path = d / name
        check(not path.is_symlink(), "symlink " + name)
        data = path.read_bytes()
        check(sha(data)==manifest[name], "changed member " + name)
        out[name] = data if name.endswith(".zip") else decode(data)
    return out

def by_id(entries, field):
    result = {v[field]:v for v in entries}
    check(len(entries)==len(result), "duplicate " + field)
    return result

def nonempty(s):
    return isinstance(s,str) and bool(s.strip())

def validate(sub, template):
    check(set(sub)==set(template) and sub["packet_sha256"]==template["packet_sha256"]==PACKET, "packet schema or SHA mismatch")
    check(nonempty(sub["reviewer"]) and sub["provenance"]=="model_assisted", "provenance mismatch")
    refs = by_id(sub["references"], "question_id")
    ans = by_id(sub["responses"], "review_id")
    for section,field,items,size in (("references","question_id",refs,11),("responses","review_id",ans,69)):
        original = by_id(template[section],field)
        check(len(items)==size and set(items)==set(original), "missing or unknown "+field)
        for k,x in items.items():
            check(set(x)==set(original[k]) and nonempty(x["reason"]), "schema or reason "+k)
    for x in refs.values():
        check(x["status"] in ("supported","ambiguous","unsupported","not_verifiable"), "bad reference verdict")
    for x in ans.values():
        check(x["verdict"] in VALUE and isinstance(x["image_evidence"],str), "bad response verdict")
    return refs,ans

def gid(e,arm,i):
    return sha(dump(["step36_prospective_representation_QA_v1",e,arm,i]))

def gap(v,a,b):
    if a==b:
        return (0,0)
    return (v[a][0]-v[b][1],v[a][1]-v[b][0])

def bounds(v,pairs):
    coeff = Counter()
    for a,b in pairs:
        coeff[a]+=1
        coeff[b]-=1
    lo=hi=0
    for k,w in coeff.items():
        a,b=v[k]
        lo+=min(w*a,w*b)
        hi+=max(w*a,w*b)
    return {"n":len(pairs),"net_correct":[lo,hi],"gap":[lo/len(pairs),hi/len(pairs)]}

def sign(x):
    return "win" if x[0]>0 else "loss" if x[1]<0 else "tie" if x==(0,0) else "ambiguous"

def counts(v,pairs):
    tally=Counter(sign(gap(v,*p)) for p in pairs)
    return {k:tally[k] for k in ("win","loss","tie","ambiguous")}

def analyze(root,submission):
    review = source(root,REVIEW,["summary.json","review_packet.json","submission_template.json","private_binding.json","reviewer_only.zip"])
    run = source(root,RUN,["group_results_private.json","summary.json"])
    rows = source(root,ALLOC,["decisions_private.json"])["decisions_private.json"]
    packet=review["review_packet.json"]
    template=review["submission_template.json"]
    private=review["private_binding.json"]
    meta=review["summary.json"]
    check(sha(dump(packet))==private["packet_sha256"]==meta["review_packet_sha256"]==PACKET, "review packet")
    check(meta["run_manifest_sha256"]==PINS[RUN] and meta["allocation_manifest_sha256"]==PINS[ALLOC], "source links")
    rawzip=review["reviewer_only.zip"]
    check(sha(rawzip)==meta["reviewer_archive_sha256"], "archive SHA")
    with zipfile.ZipFile(io.BytesIO(rawzip)) as z:
        members=decode(z.read("reviewer_manifest.json"))
        check(z.testzip() is None and len(z.namelist())==55 and set(z.namelist())==set(members)|{"reviewer_manifest.json"}, "archive coverage")
        check(len(members)==54 and all(sha(z.read(k))==v for k,v in members.items()),"archive member")
        check(z.read("review_packet.json")==dump(packet) and z.read("submission_template.json")==dump(template),"archive packet")
        images=[a["image_file"] for ep in packet["episodes"] for a in ep["image_identity_table"]]
        check(len(images)==len(set(images))==52 and set(images)=={k for k in members if k.startswith("images/")},"image coverage")
    raw=submission.read_bytes()
    sub=decode(raw)
    refs,answers=validate(sub,template)
    check(sha(raw)==SUB_SHA, "submission SHA mismatch. Use the exact original JSON bytes reviewed in this session.")
    by={(r["episode"],r["budget_index"]):r["allocations"] for r in rows}
    eps=sorted({e for e,b in by})
    check(len(rows)==len(by)==120 and len(eps)==40,"decision coverage")
    results=run["group_results_private.json"]
    old={g:tuple(x["interval"]) for g,x in results.items()}
    allkeys={(e,i):{gid(e,arm,i) for b in B for arm in by[e,b].values()} for e in eps for i in range(4)}
    check(set.union(*allkeys.values())==set(old) and len(old)==932, "physical groups")
    def pair(e,i,b,other=C):
        return gid(e,by[e,b][H],i),gid(e,by[e,b][other],i)
    cases={(e,i,b):pair(e,i,b) for e,i in allkeys for b in B}
    critical={p for p in cases.values() if gap(old,*p)!=(0,0)}
    chosen={(e,i) for (e,i,b),p in cases.items() if p in critical}
    selected=set.union(*(allkeys[k] for k in chosen))
    unknown={g for g in selected if results[g]["status"]=="context_flagged"}
    check((len(critical),len(chosen),len(selected),len(unknown))==(13,11,74,5),"review scope")
    check(sorted(selected)==private["selected_groups"] and sorted(unknown)==private["unscoreable_groups"],"selection mismatch")
    check(all(old[g]==(0,1) for g in unknown) and all(old[g] in ((0,0),(1,1)) for g in selected-unknown),"unscoreable scope")
    check({g:list(old[g]) for g in selected}==private["original_intervals"],"original interval mismatch")
    qids={sha(dump(["step36-audit-question",e,i]))[:24]:(e,i) for e,i in chosen}
    questions=by_id([q for ep in packet["episodes"] for q in ep["questions"]],"question_id")
    check(set(questions)==set(refs)==set(qids),"question IDs")
    cp=private["critical_pairs"]
    check(len(cp)==13 and {(x["hybrid_group"],x["control_group"]) for x in cp}==critical,"critical coverage")
    caps={}
    for x in cp:
        k=x["episode"],x["qa_index"]
        p=(x["hybrid_group"],x["control_group"])
        check(x["budgets"]==[b for b in B if cases[k+(b,)]==p] and tuple(x["interval"])==gap(old,*p),"pair mismatch")
        check(caps.setdefault(k,x["capability"])==x["capability"],"capability")
    binding=private["bindings"]
    check(set(answers)==set(binding),"response IDs")
    reviewed=old.copy()
    guard=old.copy()
    transitions=Counter()
    by_cap={}
    changed=[]
    visited=set()
    cues=0
    for qid,q in questions.items():
        k=qids[qid]
        for a in q["candidate_responses"]:
            rid=a["review_id"]
            check(rid==sha(dump(["step36-audit-response",*k,a["candidate_answer"]]))[:24],"response identity")
            x=binding[rid]
            check(x["question_id"]==qid and (x["episode"],x["qa_index"])==k and len(x["groups"])==1,"response binding")
            g=x["groups"][0]
            check(g in allkeys[k] and g not in visited|unknown,"duplicate or wrong group")
            visited.add(g)
            cues+=int(bool(re.search(r"\bsketch(?:es)?\b",a["candidate_answer"],re.I)))
            verdict=answers[rid]["verdict"]
            reviewed[g]=VALUE[verdict]
            guard[g]=reviewed[g] if refs[qid]["status"]=="supported" else (0,1)
            trans=LABEL[old[g]]+"->"+verdict
            transitions[trans]+=1
            by_cap.setdefault(caps[k],Counter())[trans]+=1
            if reviewed[g]!=old[g]:
                changed.append(dict(episode=k[0],qa_index=k[1],capability=caps[k],transition=trans,review_id=rid,group=g))
    check(visited==selected-unknown and len(visited)==69,"selected scoreable coverage")
    local={k:p for k,p in cases.items() if k[:2] in chosen}
    distinct=set(local.values())
    check(len(distinct)==22 and len(local)==33,"budget pairing")
    scenarios={"original":old,"review":reviewed,"ambiguity_guard":guard}
    metrics={}
    for name,v in scenarios.items():
        check(all(v[g]==(0,1) for g in unknown),"unscoreable modified")
        metrics[name]=dict(
            critical_13=counts(v,critical),
            originally_tied_9=counts(v,distinct-critical),
            all_selected_distinct_22=counts(v,distinct),
            selected_logical_33=bounds(v,list(local.values())),
            by_capability_distinct={cap:counts(v,{p for k,p in local.items() if caps[k[:2]]==cap}) for cap in sorted(set(caps.values()))},
            frozen_480_partial_relabel_sensitivity=bounds(v,list(cases.values())))
    check(metrics["original"]["frozen_480_partial_relabel_sensitivity"]["net_correct"]==[-3,2],"frozen gap")
    check(run["summary.json"]["primary_positive_evidence"] is False,"frozen primary")
    pair_rows=[]
    for p in sorted(distinct):
        slots=sorted(k for k,y in local.items() if y==p)
        e,i=slots[0][:2]
        pair_rows.append(dict(episode=e,qa_index=i,capability=caps[e,i],budgets=[k[2] for k in slots],
                              originally_critical=p in critical,intervals={name:gap(v,*p) for name,v in scenarios.items()}))
    summary=dict(status="step36_prospective_blind_review_analysis_complete",
                 reviewer=sub["reviewer"],provenance=sub["provenance"],submission_sha256=sha(raw),packet_sha256=PACKET,
                 source_manifests={str(k):v for k,v in PINS.items()},script_sha256=sha(Path(__file__).read_bytes()),
                 validation_scope="Pinned manifests and all consumed members. Generation and judge journals not reverified.",
                 reference_status_counts=Counter(x["status"] for x in refs.values()),response_verdict_counts=Counter(x["verdict"] for x in answers.values()),
                 selected_groups=len(selected),reviewed=len(visited),unscoreable_preserved=len(unknown),exact_agreement=len(visited)-len(changed),
                 transitions=transitions,transitions_by_capability=by_cap,answers_mentioning_sketch_or_sketches=cues,
                 diagnostic=metrics,model_calls=0,network_downloads=0,original_results_changed=False,
                 independent_human_gold=False,overall_reliability_estimate=False,risk_guarantee_claimed=False,
                 limitations=["Outcome-conditioned sample. Candidate wording may reveal strategy.",
                              "The 480-slot diagnostic changes only reviewed questions and assumes unchanged unreviewed labels.",
                              "Ambiguity guard sets all selected groups for unsupported or ambiguous references to unknown.",
                              "Physical pairs are clustered by episode. Raw counts do not imply independent observations."])
    return summary,sorted(pair_rows,key=lambda x:(x["episode"],x["qa_index"],x["budgets"])),changed,raw

def collect(root,path):
    summary,pairs,changed,raw=analyze(root,path)
    out=root/OUT
    files={"summary.json":dump(summary),"paired_diagnostics.json":dump(pairs),"changes_private.json":dump(changed),"submission_private.json":raw}
    files["manifest.json"]=dump({n:sha(x) for n,x in files.items()})
    if out.exists():
        check(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(files)
              and all(not (out/n).is_symlink() and (out/n).read_bytes()==x for n,x in files.items()),"preserve existing output, contents differ")
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            d=Path(temp)/"out"
            d.mkdir()
            for n,x in files.items():
                (d/n).write_bytes(x)
            d.rename(out)
    return dict(summary,analysis_manifest_sha256=sha(files["manifest.json"]))

def self_test():
    def rejects(fn):
        try:
            fn()
        except ValueError:
            return
        raise RuntimeError("expected rejection")
    rejects(lambda:decode(b'{"a":1,"a":2}'))
    v={"a":(0,1),"b":(1,1),"c":(0,0)}
    check(gap(v,"a","a")== (0,0) and gap(v,"a","b")==(-1,0),"unknown cancellation")
    check(bounds(v,[("a","b"),("c","a")])["net_correct"]==[-1,-1],"paired cancellation")
    check(counts(v,[("a","b"),("b","c")])==dict(win=1,loss=0,tie=0,ambiguous=1),"sign counts")
    example=dict(packet_sha256=PACKET,reviewer="fixture",provenance="model_assisted",
        references=[dict(question_id=str(i),status="supported",reason="mock") for i in range(11)],
        responses=[dict(review_id=str(i),verdict="yes",reason="mock",image_evidence="") for i in range(69)])
    validate(example,example)
    rejects(lambda:validate(dict(example,responses=example["responses"][:-1]),example))
    rejects(lambda:validate(dict(example,responses=example["responses"][:-1]+example["responses"][:1]),example))
    rejects(lambda:validate(dict(example,packet_sha256="changed"),example))
    return dict(status="step36_prospective_blind_review_self_test_passed",model_calls=0)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["self-test","collect"])
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--submission",type=Path)
    args=parser.parse_args()
    if args.action=="collect" and args.submission is None:
        parser.error("--submission is required")
    print(json.dumps(self_test() if args.action=="self-test" else collect(args.root.resolve(),args.submission),indent=2,ensure_ascii=False))
