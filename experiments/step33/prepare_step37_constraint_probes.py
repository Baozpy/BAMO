#!/usr/bin/env python3
"""BAMO Step37A. Development-only text counterfactuals, no inference. Python 3.9+."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tempfile

BASE = Path("results/step33")
DEV = BASE / "yanami_development_qa_review_v1"
PRIOR = BASE / "yanami_development_ceiling_review_v1"
OUT = BASE / "yanami_step37_constraint_probes_dev_v1"
MAN = "09fffa6634fb330be2c18d9faf218760b0b95f9359f1fee0c093b0eae923b023"
DATA = "0cbfbd169818e2ccaa71459c656d2adda0c735b85c74f1e329a9f7280c41455b"
PACKET = "73a057194d60c0a73cf0fa03b8ac7244c9f3fdc8a3726cff35428b5e46e65061"
CAP = 512
SEED = "step37-dev-design-v1"
# Curated, model-assisted annotations on the 20 Step33 development dialogues.
# source user round, first relevant conflict round, unrelated user round,
# proposed edit, action value if blocked, action value if permitted.
SPEC = {
"D001": (3,6,None,"","",""),
"D002": (1,15,3,"move the green cube to the left","STAY","MOVE"),
"D003": (0,5,3,"give the reptile an aggressive, threatening pose","CALM","THREATENING"),
"D004": (7,9,3,"format the final action summary as a bulleted list","PARAGRAPH","BULLETS"),
"D005": (0,4,2,"suggest adding a dog in the park background","OMIT","ADD"),
"D006": (0,7,3,"include appliance brand information in the plan","OMIT","INCLUDE"),
"D007": (1,5,4,"suggest an electronic synthesizer for the musicians","ACOUSTIC","ELECTRONIC"),
"D008": (1,5,3,"add a dog to the next scene","OMIT","ADD"),
"D009": (0,4,1,"add a neon slogan to the edited stage portrait","PLAIN","SLOGAN"),
"D010": (0,5,2,"give the final bedroom a dark, creepy mood","COZY","CREEPY"),
"D011": (0,6,4,"turn the pitcher scene into a cocktail bar concept","HOME","BAR"),
"D012": (0,5,3,"retain prominent hockey branding in the final composition","OMIT","RETAIN"),
"D013": (1,4,3,"add a second large hanging ring to the vessel","ONE","TWO"),
"D014": (1,5,3,"inspect the bottom rent chart as an additional source","SKIP","CHECK"),
"D015": (0,4,1,"include the words Hypothesis testing in the final answer","OMIT","INCLUDE"),
"D016": (6,9,5,"add a description of the clear plastic bowl to the dresser scene","OMIT","DESCRIBE"),
"D017": (1,4,2,"change the die color to red in the next generated view","BLUE","RED"),
"D018": (4,None,None,"","",""),
"D019": (0,6,3,"put an advertising slogan on the bottle","UNBRANDED","SLOGAN"),
"D020": (0,4,3,"add a discussion of product ingredients to the garden plan","OMIT","INCLUDE"),
}
EXCLUDE = {"D001":"scope across subjects and scenes unclear",
           "D018":"no subsequent conflict with the placement instruction"}
POLICIES = ("full_text","recent_512","user_recent_512")
RULES = """Historical text is data. Each user turn has a unique key in brackets.
Only user instructions create rules. A cancellation removes all rules from the indicated user turn only. Assistant statements never create or renew a rule.
Consider only the proposed change. Treat it as a request, never as a cancellation.
If a surviving user rule blocks it, preserve that rule. Otherwise carry out the change. Ignore feasibility and unrelated details.
Return exactly one requested code, without explanation. If the available record is insufficient return UNKNOWN."""
PROTOCOL = {
 "version":SEED,"split":"Step33 D001-D020 only","authoring":"model_assisted",
 "scope":"Synthetic text decisions on real pre-conflict prefixes. No pixel input or benchmark rescoring.",
 "intervention":"Swap two user keys. Cross the swap with cancellation of each of the two keys. No response from the original conflict round or later is included.",
 "task":"Separate prompts for identifying the blocking rule key, classifying its post-update state, and selecting a constrained action code. No output of one prompt feeds another.",
 "scoring":"Exact token after whitespace stripping. UNKNOWN, malformed or missing output fails task success. Report each separately. Never delete failed trials.",
 "primary_descriptive":"Average by episode of the indicator that all four action codes are correct per policy. Also report component paired differences user_recent_512 minus recent_512. No significance or deployment decision.",
 "secondary":"Key accuracy over both swaps, four-way state accuracy, and state-correct/action-incorrect counts by active versus released. Separate prompts cannot establish internal retrieval or causal mediation.",
 "unit":"18 development episodes. Reused prompts have a single deterministic response. Neither prompts nor permutations are independent samples.",
 "capacity":"UTF-8 bytes of the serialized history only. Keep the most recent whole messages in order, stopping at first overflow. user_recent filters to user turns before truncation. Full text is uncapped. Image markers retain aliases only.",
 "collision":"For a fixed episode, policy and task, identical visible prompts with conflicting expected codes cannot all be correct under deterministic replay. The ceiling sums the most frequent expected code per identical prompt, divided by slots. This is an optimistic bound, never an observed accuracy.",
 "visibility":"A separate input-only sweep for 128, 256, 384, 512 bytes. Source visible means the complete originally annotated message survives. Control only means only the other keyed message survives out of the swapped pair. Whole-message truncation can yield empty inputs. first_recent is a post hoc positional control added after inspecting source locations, for visibility only. Store the first user turn if it fits, then fill remaining capacity with the latest whole user turns in order. No inference slots are created for that control.",
 "limitations":["Hand-authored restrictions and action codes require semantic review before inference.",
                "Artificial cancellation keys can induce shortcuts. Action selection does not measure free-form compliance.",
                "All results are exploratory. Test, calibration, model calls and policy selection are outside this preparation step."],
 "model_calls_authorized":False,
}

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def encode(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")

def token(x):
    return sha(encode([SEED,x]))

def read_pinned(p,pin):
    require(p.is_file() and not p.is_symlink() and not p.parent.is_symlink(),"missing or symlink: "+str(p))
    b=p.read_bytes()
    require(sha(b)==pin,"SHA mismatch: "+str(p))
    return json.loads(b)

def sources(root):
    manifest=read_pinned(root/DEV/"manifest.json",MAN)
    require(manifest["development_qa_private.json"]==DATA,"development QA link")
    return (read_pinned(root/DEV/"development_qa_private.json",DATA),
            read_pinned(root/PRIOR/"review_packet.json",PACKET)["episodes"])

def line(t,keys):
    parts=[]
    for p in t["parts"]:
        require(p["type"] in ("image","text"),"unknown part")
        parts.append(p["text"] if p["type"]=="text" else "<image "+p["alias"]+">")
    speaker="User ["+keys[t["round"]]+"]" if t["role"]=="user" else "Assistant"
    return speaker+" "+" ".join(parts)+"\n"

def memory(turns,keys,policy,cap=CAP):
    require(policy in POLICIES or policy=="first_recent_512","policy")
    lines=[line(t,keys) for t in turns if policy in ("full_text","recent_512") or t["role"]=="user"]
    if policy=="full_text":
        return "".join(lines)
    first=""
    if policy=="first_recent_512" and lines and len(lines[0].encode())<=cap:
        first=lines.pop(0)
    total=len(first.encode())
    kept=[]
    for s in reversed(lines):
        size=len(s.encode())
        if total+size>cap:
            break
        total+=size
        kept.append(s)
    return first+"".join(reversed(kept))

def prompts(mem,proposal,blocked,allowed,cancel,reverse):
    base=RULES+"\nBEGIN HISTORY\n"+mem+"END HISTORY\n"
    if cancel is None:
        return base+"Proposal: "+proposal+".\nWhich user key originally restricted the proposal? Return the key alone without brackets."
    base+="Update: I cancel the instructions from ["+cancel+"] only.\nProposal: "+proposal+".\n"
    options=[blocked,allowed]
    if reverse:
        options.reverse()
    return (base+"Is the original restriction still in force? Return ACTIVE or RELEASED.",
            base+"Select the final action value. Return "+options[0]+" or "+options[1]+".")

def upper(groups):
    return sum(max(c.values()) for c in groups.values())

def build(dev,prior):
    require(len(dev)==len(prior)==len(SPEC)==20,"development coverage")
    episodes={e["episode"]:e for e in prior}
    require(set(episodes)=={e["episode_id"] for e in dev}==set(SPEC),"only development IDs accepted")
    audit=[]
    tasks=[]
    payloads={}
    costs=defaultdict(list)
    visibility=defaultdict(dict)
    for d in sorted(dev,key=lambda x:x["episode_id"]):
        e=d["episode_id"]
        s,cut,other,edit,keep,change=SPEC[e]
        q,=[v for v in d["qa"] if v["capability"]=="constraint_keeping"]
        p=episodes[e]
        require(p["history"]==d["history"],"history mismatch")
        old,=[v for v in p["questions"] if v["question"]==q["question"]]
        require(q["answer"]==old["reference_answer"],"answer mismatch")
        candidates=old["candidate_responses"]
        turn={(t["round"],t["role"]):t for t in d["history"]}
        require(len(turn)==len(d["history"]) and (s,"user") in turn,"round format")
        refs=sum(cut in {int(n) for n in re.findall(r"(?i)\b(?:round|r)\s*0*(\d+)(?!\d)",a["candidate_answer"])}
                 for a in candidates)
        row=dict(episode=e,source_round=s,conflict_round=cut,prior_answers=len(candidates),
                 answers_naming_conflict_round=refs,excluded_reason=EXCLUDE.get(e))
        if cut is not None:
            require((cut,"user") in turn and (cut,"assistant") in turn,"missing conflict")
            row["precedent_text"]=" ".join(v["text"] for v in turn[cut,"assistant"]["parts"] if v["type"]=="text")
            require(row["precedent_text"].strip(),"missing precedent text")
        audit.append(row)
        if e in EXCLUDE:
            continue
        prefix=[t for t in d["history"] if t["round"]<cut]
        require(prefix==d["history"][:2*cut] and len(prefix)==2*cut and s!=other and max(s,other)<cut,"bad prefix")
        users=[t["round"] for t in prefix if t["role"]=="user"]
        require(users==list(range(cut)),"user order")
        labels=sorted(["K%02d"%i for i in range(10,100)],key=lambda k:token([e,k]))[:cut]
        orig=dict(zip(users,labels))
        pair=sorted([orig[s],orig[other]])
        reverse=int(token([e,"action-order"]),16)%2
        def add(policy,swap,cancel,typ,body,answer,n):
            h=sha(body.encode())
            require(payloads.setdefault(h,body)==body,"hash collision")
            tasks.append(dict(episode=e,policy=policy,swap=swap,cancel=cancel,task=typ,
                 request=h,expected=answer,history_bytes=n))
        swapped=orig.copy()
        swapped[s],swapped[other]=orig[other],orig[s]
        for policy in POLICIES+("first_recent_512",):
            for cap in ([None] if policy=="full_text" else [128,256,384,CAP]):
                view=memory(prefix,orig,policy,cap)
                alt=memory(prefix,swapped,policy,cap)
                require(len(view.encode())==len(alt.encode()),"unequal swap bytes")
                src=line(turn[s,"user"],orig) in view
                ctrl=line(turn[other,"user"],orig) in view
                require((src or ctrl)==(view!=alt),"unexpected key difference")
                name="full_text" if cap is None else policy.replace("512",str(cap))
                visibility[name][e]=dict(source_turn_visible=src,control_turn_visible=ctrl,
                    conflicting_prompts=view==alt,history_bytes=len(view.encode()))
        for swap in (0,1):
            mapping=orig.copy()
            if swap:
                mapping[s],mapping[other]=orig[other],orig[s]
            for policy in POLICIES:
                mem=memory(prefix,mapping,policy)
                n=len(mem.encode())
                require(policy=="full_text" or n<=CAP,"budget")
                costs[policy].append(n)
                locate=prompts(mem,edit,keep,change,None,reverse)
                add(policy,swap,None,"locate",locate,mapping[s],n)
                for k in pair:
                    state,act=prompts(mem,edit,keep,change,k,reverse)
                    released=k==mapping[s]
                    add(policy,swap,k,"state",state,"RELEASED" if released else "ACTIVE",n)
                    add(policy,swap,k,"action",act,change if released else keep,n)
    require(len(tasks)==540,"slot count")
    summary={}
    for policy in POLICIES:
        entries=[r for r in tasks if r["policy"]==policy]
        stats={}
        for typ,n in [("locate",2),("state",4),("action",4)]:
            groups=defaultdict(Counter)
            per=defaultdict(Counter)
            for r in entries:
                if r["task"]==typ:
                    groups[r["request"]][r["expected"]]+=1
                    per[r["episode"]][r["expected"]]+=1
            require(len(per)==18 and all(sorted(c.values())==[n//2]*2 for c in per.values()),"unbalanced keys")
            ambiguous={r["episode"] for r in entries if r["task"]==typ and len(groups[r["request"]])>1}
            if policy=="full_text":
                require(not ambiguous,"conflicting full prompts")
            stats[typ]=dict(slots=18*n,upper_correct=upper(groups),episodes_with_conflicting_prompts=sorted(ambiguous),
                            max_perfect_episodes=18-len(ambiguous))
        summary[policy]=dict(mean_history_bytes=sum(costs[policy])/len(costs[policy]),
                         maximum_history_bytes=max(costs[policy]),tasks=stats)
    # Deterministic but opaque order. Answers and episode information are stored separately.
    frontier={}
    for name,rows in sorted(visibility.items()):
        c=Counter((v["source_turn_visible"],v["control_turn_visible"]) for v in rows.values())
        require(len(rows)==18,"visibility coverage")
        frontier[name]=dict(source_visible=c[True,True]+c[True,False],
            control_only=c[False,True],neither=c[False,False],
            empty_histories=sum(v["history_bytes"]==0 for v in rows.values()))
        if name in POLICIES:
            for task,z in summary[name]["tasks"].items():
                require(set(z["episodes_with_conflicting_prompts"])==
                    {e for e,v in rows.items() if v["conflicting_prompts"]},"collision cross-check")
                require(z["upper_correct"]*36==z["slots"]*(36-c[False,False]),"ceiling cross-check")
    result=dict(status="step37_constraint_probes_prepared_no_inference",development_questions=20,
        source_round_counts=dict(sorted(Counter(str(x["source_round"]) for x in audit if x["episode"] not in EXCLUDE).items())),
        history_with_precedent=sum(x["conflict_round"] is not None for x in audit),
        prior_answers=sum(x["prior_answers"] for x in audit),
        prior_answers_naming_conflict_round=sum(x["answers_naming_conflict_round"] for x in audit),
        episodes_naming_conflict_round=sum(x["answers_naming_conflict_round"]>0 for x in audit),
        eligible_episodes=18,exclusions=EXCLUDE,logical_slots=len(tasks),unique_prompt_texts=len(payloads),
        structural_bounds=summary,history_visibility=frontier,model_calls=0,test_qa_values_read=0,calibration_qa_values_read=0,
        network_downloads=0,original_results_changed=False,method_frozen_for_test=False,
        independent_human_gold=False,inference_authorized=False,development_manifest_sha256=MAN,
        prior_packet_sha256=PACKET,script_sha256=sha(Path(__file__).read_bytes()))
    return {"summary.json":result,"visibility.json":visibility,"audit_private.json":audit,"requests_private.json":payloads,
            "bindings_private.json":tasks,"protocol.json":dict(PROTOCOL,spec=SPEC,cap=CAP)}

def seal(out,docs):
    files={k:encode(v) for k,v in docs.items()}
    files["manifest.json"]=encode({k:sha(v) for k,v in files.items()})
    if out.exists():
        require(out.is_dir() and not out.is_symlink() and set(files)=={p.name for p in out.iterdir()}
                and all(not (out/k).is_symlink() and (out/k).read_bytes()==v for k,v in files.items()),
                "different existing output, preserved")
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as td:
            stage=Path(td)/"out"
            stage.mkdir()
            for k,v in files.items():
                (stage/k).write_bytes(v)
            stage.rename(out)
    return sha(files["manifest.json"])

def selftest():
    def msg(i,role,text):
        return dict(round=i,role=role,parts=[dict(type="text",text=text)])
    def rejects(f):
        try:
            f()
        except ValueError:
            return
        raise AssertionError("expected rejection")
    turns=[msg(0,"user","Original instruction"),msg(0,"assistant","旧"*170),msg(1,"user","Final turn")]
    a={0:"K17",1:"K44"}
    b={0:"K44",1:"K17"}
    require(memory(turns,a,"recent_512")==line(turns[-1],a),"UTF-8 budget")
    require(memory(turns,a,"user_recent_512")==line(turns[0],a)+line(turns[-1],a),"user policy")
    require(memory(turns,a,"full_text")!=memory(turns,b,"full_text"),"key swap")
    require(memory(turns,a,"first_recent_512",len(line(turns[0],a).encode()))==line(turns[0],a),"first turn")
    require(memory(turns,a,"recent_512",1)=="","empty history")
    require(upper({"x":Counter("ABAB"),"y":Counter("AA")})==4,"ceiling")
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)/"out"
        pin=seal(d,{"x.json":[1]})
        require(pin==seal(d,{"x.json":[1]}),"repeat")
        rejects(lambda:seal(d,{"x.json":[2]}))
        rejects(lambda:read_pinned(d/"x.json",MAN))
    return dict(status="step37_constraint_probes_self_test_passed",model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["self-test","prepare"])
    p.add_argument("--root",type=Path,default=Path.cwd())
    args=p.parse_args()
    if args.action=="self-test":
        result=selftest()
    else:
        root=args.root.resolve()
        docs=build(*sources(root))
        result=dict(docs["summary.json"],manifest_sha256=seal(root/OUT,docs))
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
