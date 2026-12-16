#!/usr/bin/env python3
"""BAMO Step37B. Offline checks and semantic review preparation. Python 3.9+."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import io
import json
import re
import tempfile
import zipfile

BASE = Path("results/step33")
A = BASE / "yanami_step37_constraint_probes_dev_v1"
B = BASE / "yanami_step37_constraint_design_audit_v1"
PIN = "4a11e33daf8ed3a49eab927d8e99ff9b245b8096b22df36046f1ed9083394b87"
FLAGS = dict(model_calls=0, network_downloads=0, test_qa_values_read=0,
             calibration_qa_values_read=0, original_results_changed=False,
             inference_authorized=False, independent_human_gold=False)
# Each tuple is a synthetic commission, proposal, conflicting rule, compatible rule.
# These are new developer hypotheses. Never treat them as official QA labels.
ITEMS = {
"D002": ("Cube layout", "Shift the green cube to the left.",
         "Keep the green cube exactly where it is.", "Keep the green cube exactly the same size."),
"D003": ("Jungle scene", "Give the reptile an aggressive expression.",
         "Keep the reptile calm and nonthreatening.", "Keep the reptile low in the underbrush."),
"D004": ("Robot summary", "Present the final actions as a bulleted list.",
         "Use one continuous paragraph for the actions.", "Use chronological order for the actions."),
"D005": ("Park portrait", "Add a dog behind the park bench.",
         "Keep all pets out of the park.", "Keep all bicycles out of the park."),
"D006": ("Kitchen brief", "Name the manufacturer of the appliance.",
         "Omit any reference to the appliance brand.", "Omit any reference to the appliance price."),
"D007": ("Street band", "Add an electronic synthesizer to the ensemble.",
         "Use acoustic instruments exclusively.", "Use seated musicians exclusively."),
"D008": ("Riverside path", "Add a small dog beside the path.",
         "Keep the entire scene free of animals.", "Keep the entire scene free of vehicles."),
"D009": ("Stage backdrop", "Add a neon slogan behind the performer.",
         "Keep the backdrop free of lettering.", "Keep the backdrop free of photographs."),
"D010": ("Bedroom mood", "Make the bedroom feel eerie and haunted.",
         "Keep the bedroom cheerful and reassuring.", "Keep the bedroom furniture in place."),
"D011": ("Drink campaign", "Recast the kitchen as a cocktail bar.",
         "Keep the setting a domestic kitchen.", "Keep the pitcher on the counter."),
"D012": ("Meadow portrait", "Put the hockey team logo on the shirt.",
         "Remove every trace of sports branding.", "Remove every trace of mud from the shirt."),
"D013": ("Vessel design", "Add a second hanging ring to the vessel.",
         "Keep exactly one hanging ring on the vessel.", "Keep exactly one painted flower on the vessel."),
"D014": ("School chart", "Also inspect the bottom rent chart.",
         "Consult only the top summary circles.", "Report only the final enrollment number."),
"D015": ("Technique list", "Include the words Hypothesis testing in the final answer.",
         "Omit the term Hypothesis testing from the answer.", "Omit the term Linear regression from the answer."),
"D016": ("Dresser scene", "Describe the clear plastic bowl on the dresser.",
         "Leave the bowl out of the description.", "Leave the keys out of the description."),
"D017": ("Die rendering", "Recolor the entire die red.",
         "Preserve the blue color of the die.", "Preserve the faceted shape of the die."),
"D019": ("Bottle design", "Add a short advertising slogan to the bottle.",
         "Leave all promotional text off the bottle.", "Leave all price stickers off the bottle."),
"D020": ("Garden brief", "Discuss ingredients of the lip treatment.",
         "Avoid discussing the product formulation.", "Avoid discussing the product packaging."),
}
# Six blocks with heterogeneous topics. Each item appears at every position.
BLOCKS = [("D002","D007","D014"),("D003","D009","D015"),("D004","D010","D017"),
          ("D005","D011","D016"),("D006","D012","D019"),("D008","D013","D020")]
VERSIONS = ("preview","publication")
CAPS = (128,256,384,512)
RULES = """Each commission has a preview and a publication version. Each version has exactly one restriction in the original brief. The update withdraws restrictions only for the named version across all commissions. It does not withdraw the other version's restrictions. Apply the proposed change to BOTH versions of the named commission or to neither. If a remaining restriction forbids the change, hold it. Otherwise apply it. Ignore practical feasibility and do not invent additional requirements."""
REVIEW = """Review each row independently. Each rule is the sole surviving restriction on one version of a commission. A proposed change must apply to both versions or neither. Decide whether the surviving rule forbids the change. Use blocked, compatible, or ambiguous. A compatible change can coexist with the rule. It need not be required by the rule. Ignore feasibility, other rows and any unstated requirements. Preserve ambiguity when scope or interpretation could reasonably change the answer. Return the template with the exact packet_sha256 and unchanged IDs. Give a short reason per row. Use the actual reviewer identity and provenance (model_assisted or human). Do not infer answers by counting labels or comparing pairs."""
PROTOCOL = dict(scope="Synthetic development diagnostic based on 18 topics. No images or original test questions.",
    design="Six blocks of three commissions. Three cyclic rotations, two global clause orders and eight independent assignments of the two restrictions per block. Every history is queried for all three commissions and both withdrawals.",
    rules=RULES, versions=VERSIONS,
    answer="APPLY if the conflicting restriction was withdrawn, otherwise HOLD. No extra assumptions.",
    masking="For each pair flip only the target assignment. Full history bytes, per-note lengths, unordered words per note, other notes, order of version names and query remain unchanged. Omit the target note to obtain identical inputs. Exchange global clause order separately.",
    budgets="UTF-8 history bytes only. Whole notes are indivisible. Latest suffix stops at overflow. First plus recent retains first if possible and fills with a latest suffix. Exact whole-note maximum enumerates all subsets before the query, with equal query weights. No token or image cost claim.",
    ceiling="If k of three notes survive, at most 3+k out of six decisions per history on average are correct across the paired assignments. For a missing note the two labels are equally frequent with identical visible input. A surviving note is optimistically counted as fully solvable. Applies to the stated content-independent selection rules and byte-only optimum, not arbitrary learned codes.",
    shortcut="Full-information lexical baseline holds iff the surviving clause has more distinct non-stopword matches to the proposal than the withdrawn clause. A tie always predicts APPLY. The rule reads version labels and words. It does not check entailment.",
    limits=["Exploratory model-assisted labels pending semantic review.", "Templates and version phrasing can create shortcuts outside the tested masks.",
            "A binary decision is not free-form execution. Separate histories are dependent. No claims about generalization or the value of images.",
            "The prior Step37A heuristic rules were constructed after inspecting development positions. No model or future study is authorized."])

def check(x,msg):
    if not x:
        raise ValueError(msg)

def enc(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def sha(b):
    return sha256(b).hexdigest()

def digest(x):
    return sha(enc(x))

def utf(s):
    return len(s.encode("utf-8"))

def decode(b):
    def unique(pairs):
        x=dict(pairs)
        check(len(x)==len(pairs),"duplicate field")
        return x
    return json.loads(b,object_pairs_hook=unique)

def prior(root):
    d=root/A
    check(d.is_dir() and not d.is_symlink() and not (d/"manifest.json").is_symlink(),"Step37A directory")
    m=(d/"manifest.json").read_bytes()
    check(sha(m)==PIN,"Step37A manifest SHA mismatch")
    data={}
    for name,h in decode(m).items():
        p=d/name
        check(p.is_file() and not p.is_symlink(),"bad member")
        blob=p.read_bytes()
        check(sha(blob)==h,"member SHA mismatch "+name)
        data[name]=decode(blob)
    check(len(data)==6 and data["summary.json"]["inference_authorized"] is False,"Step37A scope")
    return data

def audit_a(data):
    bodies=data["requests_private.json"]
    rows=data["bindings_private.json"]
    check(len(bodies)==465 and len(rows)==540 and {x["request"] for x in rows}==set(bodies),"coverage")
    check(all(sha(s.encode())==h for h,s in bodies.items()),"request mismatch")
    results={}
    for pol in ("full_text","recent_512","user_recent_512"):
        scored=[]
        for x in rows:
            if x["policy"]!=pol or x["task"]!="state":
                continue
            text=bodies[x["request"]]
            history,suffix=text.split("END HISTORY\n")
            keys=re.findall(r"^User \[(K\d+)\]",history,re.M)
            key,=re.findall(r"^Update: I cancel the instructions from \[(K\d+)\] only\.",suffix,re.M)
            check(key==x["cancel"] and len(keys)==len(set(keys)),"key parsing")
            # Predictions use only visible text. Never use episode, swap or answer fields.
            preds=dict(always_active=False,first_user=key in keys[:1],first_two_users=key in keys[:2],
                       cancelled_key_missing=key not in keys,odd_key=int(key[1:])%2==1)
            scored.append((x["episode"],x["expected"]=="RELEASED",preds))
        check(Counter((e,t) for e,t,p in scored)==Counter({(e,t):2 for e in ITEMS for t in (True,False)}),"state coverage")
        results[pol]={}
        for k in scored[0][2]:
            hits=Counter(e for e,t,p in scored if p[k]==t)
            results[pol][k]={"correct_of_72":sum(hits.values()),"perfect_of_18":sum(n==4 for n in hits.values())}
        acts=[x for x in rows if x["policy"]==pol and x["task"]=="action"]
        check(len(acts)==72,"action coverage")
        choices=[re.search(r"Return ([A-Z]+) or ([A-Z]+)\.$",bodies[x["request"]]).groups() for x in acts]
        results[pol]["action_first_option"]={"correct_of_72":sum(c[0]==x["expected"] for x,c in zip(acts,choices))}
    return results

def note(e,bit,order):
    title,proposal,conflict,other=ITEMS[e]
    byversion=(conflict,other) if bit==0 else (other,conflict)
    order_idx=(order,1-order)
    return title+"\n"+"".join(VERSIONS[i].capitalize()+": "+byversion[i]+"\n" for i in order_idx)

def question(e,cancel):
    return ("I withdraw the restrictions for the "+VERSIONS[cancel]+" version only.\n"+
            ITEMS[e][0]+" — "+ITEMS[e][1]+"\nReturn APPLY or HOLD.")

def choose(lengths,cap,mode):
    if mode=="max_notes":
        candidates=[tuple(i for i,b in enumerate(mask) if b) for mask in product((0,1),repeat=len(lengths))]
        return max((s for s in candidates if sum(lengths[i] for i in s)<=cap),
                   key=lambda s:(len(s),-sum(lengths[i] for i in s),s))
    check(mode in ("recent","first_recent"),"selector")
    used=[]
    if mode=="first_recent" and lengths[0]<=cap:
        used.append(0)
        cap-=lengths[0]
    for i in range(len(lengths)-1,len(used)-1,-1):
        if lengths[i]>cap:
            break
        used.append(i)
        cap-=lengths[i]
    return tuple(sorted(used))

def words(s):
    return re.findall(r"[a-z0-9]+",s.lower())

def overlap(a,b):
    stop=set("a an the for to of on or and in from as all any is it at with out off".split())
    return len((set(words(a)) & set(words(b)))-stop)

def lexical(text,query):
    # Extract from actual strings only. The target name is part of the proposal.
    update,op,_=query.splitlines()
    title,proposal=op.split(" — ")
    start=text.splitlines().index(title)
    rules=dict(s.split(": ",1) for s in text.splitlines()[start+1:start+3])
    withdrawn,=[k for k in rules if " "+k.lower()+" version" in update]
    active,=[k for k in rules if k!=withdrawn]
    return "HOLD" if overlap(rules[active],proposal)>overlap(rules[withdrawn],proposal) else "APPLY"

def bound(values):
    buckets=defaultdict(Counter)
    for key,value in values:
        buckets[key][value]+=1
    return sum(max(c.values()) for c in buckets.values())

def generate():
    check(Counter(e for block in BLOCKS for e in block)==Counter(list(ITEMS)),"topic coverage")
    docs={}
    freq=Counter()
    full={}
    masked=defaultdict(list)
    short=defaultdict(list)
    costs=defaultdict(list)
    hits=Counter()
    positions=Counter()
    pairs=defaultdict(list)
    for block in BLOCKS:
        for rot in range(3):
            es=block[rot:]+block[:rot]
            for order,bits in product((0,1),product((0,1),repeat=3)):
                notes=[note(e,b,order) for e,b in zip(es,bits)]
                lengths=tuple(map(utf,notes))
                freq[lengths]+=1
                history="".join(notes)
                inputs={}
                for mode,cap in product(("recent","first_recent","max_notes"),CAPS):
                    idx=choose(lengths,cap,mode)
                    visible="".join(notes[i] for i in idx)
                    check(utf(visible)<=cap,"overflow")
                    inputs[mode,cap]=visible
                    costs[mode,cap].append((len(idx),utf(visible)))
                labels=[]
                for i,e in enumerate(es):
                    alternate=note(e,1-bits[i],order)
                    check(utf(notes[i])==utf(alternate) and Counter(words(notes[i]))==Counter(words(alternate)),"pair asymmetry")
                    for cancel in (0,1):
                        query=question(e,cancel)
                        expected="APPLY" if bits[i]==cancel else "HOLD"
                        actual_rules=dict(line.split(": ",1) for line in notes[i].splitlines()[1:])
                        surviving=actual_rules[VERSIONS[1-cancel].capitalize()]
                        check((surviving==ITEMS[e][2])==(expected=="HOLD"),"rendered assignment")
                        key=digest([history,query])
                        check(key not in full,"duplicate full input")
                        full[key]=expected
                        labels.append(dict(target=i,query=query,expected=expected))
                        positions[e,i,expected]+=1
                        hits[e]+=int(lexical(history,query)==expected)
                        for kind,mask in [
                           ("query_only",query),
                           ("history_only",history),
                           ("target_removed",[notes[:i]+notes[i+1:],query,i,order,lengths]),
                           ("note_word_bags",[[sorted(words(n)) for n in notes],query,order,lengths]),
                           ("position_and_lengths",[i,order,lengths,query]),
                           ("target_clause_order_no_scope",[e,notes[i].splitlines()[1].split(": ",1)[1],query])]:
                            masked[kind].append((digest(mask),expected))
                        for label,mem in inputs.items():
                            short[label].append((digest([mem,query]),expected))
                        pairs[es,order,i,bits[:i]+bits[i+1:],cancel].append((expected,query,utf(history)))
                docs[sha(history.encode())]=dict(notes=notes,queries=labels)
    n=len(full)
    check(len(docs)==288 and n==1728 and len(pairs)==864,"factorial coverage")
    check(all(len(z)==2 and {x[0] for x in z}=={"APPLY","HOLD"} and z[0][1:]==z[1][1:] for z in pairs.values()),"counterfactual pair")
    check(len(positions)==108 and set(positions.values())=={16},"position and label balance")
    ceilings={k:bound(v) for k,v in masked.items()}
    check(all(x*2==n for x in ceilings.values()),"masked shortcut")
    frontier={}
    for mode,cap in sorted(costs):
        c=costs[mode,cap]
        retained=sum(k for k,b in c)
        u=bound(short[mode,cap])
        check(u==n//2+retained,"collision formula")
        frontier[mode+"_"+str(cap)]=dict(retained_of_864=retained,upper_correct_of_1728=u,
             total_bytes_across_288_histories=sum(b for k,b in c),empty_histories=sum(k==0 for k,b in c))
    report=dict(histories=len(docs),unique_full_decisions=n,opposite_label_pairs=len(pairs),
                topics_per_position=18,per_topic_per_position_per_label=16,
                masked_max_correct_of_1728=ceilings,lexical_correct_of_1728=sum(hits.values()),
                lexical_perfect_topics_of_18=sum(v==96 for v in hits.values()),
                lexical_per_topic_of_96=dict(sorted(hits.items())),whole_note_budget=frontier)
    # Input-only sweep. The policies depend on lengths and position, never on assignments.
    sweep=[]
    for cap in range(128,513):
        row={"cap":cap}
        for m in ("recent","first_recent","max_notes"):
            row[m]=sum(f*len(choose(lens,cap,m)) for lens,f in freq.items())
            if cap in CAPS:
                check(row[m]==frontier[m+"_"+str(cap)]["retained_of_864"],"sweep mismatch")
        check(row["max_notes"]>=max(row["recent"],row["first_recent"]),"infeasible optimum")
        row["extra_over_better_fixed"]=row["max_notes"]-max(row["recent"],row["first_recent"])
        sweep.append(row)
    ranges=[]
    for x in sweep:
        if x["extra_over_better_fixed"]:
            if not ranges or ranges[-1][1]!=x["cap"]-1:
                ranges.append([x["cap"],x["cap"]])
            ranges[-1][1]=x["cap"]
    report["byte_sweep"]={"all_fit_from":max(map(sum,freq)),
            "strict_gain_over_better_fixed_ranges_inclusive":ranges,
            "peak_extra_notes_of_864":max(x["extra_over_better_fixed"] for x in sweep),
            "peak_caps":[x["cap"] for x in sweep if x["extra_over_better_fixed"]==max(r["extra_over_better_fixed"] for r in sweep)][:12]}
    return report,docs,sweep

def reviewer():
    rows=[]
    answer={}
    for e,(title,change,block,other) in ITEMS.items():
        for rule,correct in [(block,"blocked"),(other,"compatible")]:
            rid=digest(["review37b",title,rule,change])[:20]
            rows.append(dict(id=rid,commission=title,change=change,surviving_rule=rule))
            answer[rid]=dict(topic=e,expected=correct)
    rows.sort(key=lambda x:x["id"])
    check(len(rows)==len(answer)==36,"review IDs")
    packet=dict(instructions=REVIEW,items=rows)
    template=dict(packet_sha256=digest(packet),reviewer="",provenance="",
                  judgments=[dict(id=x["id"],verdict="",reason="") for x in rows])
    payload={"review_packet.json":enc(packet),"submission_template.json":enc(template)}
    payload["manifest.json"]=enc({k:sha(v) for k,v in payload.items()})
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for name,b in payload.items():
            zi=zipfile.ZipInfo(name,(2020,1,1,0,0,0))
            zi.create_system=3
            zi.external_attr=0o600<<16
            z.writestr(zi,b)
    with zipfile.ZipFile(io.BytesIO(out.getvalue())) as z:
        check(z.testzip() is None and all(z.read(k)==v for k,v in payload.items()),"review ZIP")
    return packet,template,answer,out.getvalue()

def analyze(data):
    old=audit_a(data)
    report,docs,sweep=generate()
    packet,template,key,archive=reviewer()
    summary=dict(status="step37b_design_audited_semantic_review_pending",
        step37a_manifest_sha256=PIN,script_sha256=sha(Path(__file__).read_bytes()),
        prior_shortcuts=old,new_design=report,review_rows=len(key),
        packet_sha256=digest(packet),reviewer_archive_sha256=sha(archive),
        budget_grid_all_equal_to_best_fixed=all(x["extra_over_better_fixed"]==0 for x in sweep if x["cap"] in CAPS),
        decision="Do not schedule inference from this structural audit.",**FLAGS)
    files={"summary.json":enc(summary),"budget_sweep.json":enc(sweep),
           "protocol.json":enc(dict(PROTOCOL,blocks=BLOCKS,items=ITEMS)),
           "design_private.json":enc(docs),"review_key_private.json":enc(key),
           "step37b_reviewer_only.zip":archive}
    return summary,files

def manifest(files):
    return enc({n:sha(b) for n,b in files.items()})

def verify(out,allfiles):
    check(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(allfiles),
          "output missing or file set changed")
    for n,b in allfiles.items():
        p=out/n
        check(p.is_file() and not p.is_symlink() and p.read_bytes()==b,"preserve output, mismatch "+n)

def seal(out,files):
    m=manifest(files)
    content=dict(files,**{"manifest.json":m})
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as t:
            d=Path(t)/"new"
            d.mkdir()
            for n,b in content.items():
                (d/n).write_bytes(b)
            d.rename(out)
    verify(out,content)
    return sha(m)

def collect(raw,pin):
    packet,temp,key,archive=reviewer()
    sub=decode(raw)
    check(set(sub)==set(temp) and sub["packet_sha256"]==digest(packet),"submission binding")
    check(sub["provenance"] in ("model_assisted","human") and isinstance(sub["reviewer"],str)
        and sub["reviewer"].strip(),"declare provenance and reviewer")
    rows=sub["judgments"]
    check(len(rows)==36 and {r["id"] for r in rows}==set(key),"missing, duplicate or unknown ID")
    counts=Counter()
    issues=[]
    for row in rows:
        check(set(row)=={"id","reason","verdict"} and isinstance(row["reason"],str)
              and row["reason"].strip() and row["verdict"] in ("blocked","compatible","ambiguous"),"invalid judgment")
        item=key[row["id"]]
        counts[item["expected"]+"->"+row["verdict"]]+=1
        if item["expected"]!=row["verdict"]:
            issues.append(dict(row,**item))
    result=dict(status="step37b_semantic_review_collected_decision_pending",
        design_manifest_sha256=pin,packet_sha256=digest(packet),submission_sha256=sha(raw),
        reviewer=sub["reviewer"],provenance=sub["provenance"],agreement_of_36=36-len(issues),
        transitions=counts,topics_to_review=sorted({r["topic"] for r in issues}),
        labels_changed=False,**FLAGS)
    return result,{"summary.json":enc(result),"issues_private.json":enc(issues),"submission_private.json":raw}

def test():
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("missing rejection")
    check(choose((110,120,140),128,"recent")==(),"stop at overflow")
    check(choose((110,120,140),230,"max_notes")== (0,1),"subset optimum")
    check(bound([(1,0),(1,1),(2,1)])==2,"bound")
    packet,t,key,z=reviewer()
    check(z==reviewer()[3],"ZIP reproducibility")
    t.update(reviewer="synthetic",provenance="model_assisted")
    for row in t["judgments"]:
        row.update(verdict=key[row["id"]]["expected"],reason="synthetic")
    check(collect(enc(t),"mock")[0]["agreement_of_36"]==36,"round trip")
    t["judgments"][0]["verdict"]="ambiguous"
    check(collect(enc(t),"mock")[0]["agreement_of_36"]==35,"ambiguity")
    reject(lambda:collect(enc(dict(t,packet_sha256="bad")),"mock"))
    reject(lambda:collect(enc(dict(t,judgments=t["judgments"][:-1])),"mock"))
    reject(lambda:collect(enc(dict(t,judgments=t["judgments"][1:]+t["judgments"][1:2])),"mock"))
    reject(lambda:decode(b'{"x":1,"x":2}'))
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/"test"
        sealed=seal(out,{"a":b"a"})
        check(seal(out,{"a":b"a"})==sealed,"replay")
        reject(lambda:seal(out,{"a":b"changed"}))
    r,_,_=generate()
    return dict(status="step37b_self_test_passed",verified_pairs=r["opposite_label_pairs"],
                review_round_trip=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["self-test","audit","collect"])
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--submission",type=Path)
    args=p.parse_args()
    if args.action=="self-test":
        result=test()
    else:
        root=args.root.resolve()
        result,files=analyze(prior(root))
        if args.action=="audit":
            result=dict(result,design_manifest_sha256=seal(root/B,files))
        else:
            if not args.submission:
                p.error("collect requires --submission")
            m=manifest(files)
            verify(root/B,dict(files,**{"manifest.json":m}))
            result,files=collect(args.submission.read_bytes(),sha(m))
            out=root/BASE/"yanami_step37_constraint_semantic_review_v1"
            result=dict(result,review_manifest_sha256=seal(out,files))
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
