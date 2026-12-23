#!/usr/bin/env python3
"""Step45D: blind visual verification of the frozen Step45C authored panel.
No model API, notes, source QA, previous outcome scores, or evaluation.
Run from the BAMO repository root beside the pinned Step45C/41C scripts.
"""
import argparse
from collections import Counter
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

BASE = Path("results/step33")
OUT = BASE / "yanami_step45d_onepass_visual_verification_v1"
DECISION = BASE / "yanami_step45d_onepass_visual_decision_v1"
AUTHOR_PIN = "32d27b80fd8e983f94b634f76a36542e8c9508fad6ae66ce0ba461e40cef846c"
SUBMISSION_PIN = "7a1125775b0f272e71ba4c38e5e728bca66c52e51b57934b7a890c4528c0aebf"
AUTHOR_SCRIPT = "5b55a658a2a6d5567e08cecf095d1b8717ed66c78d5a15ad92aeae91bf903187"
RULES_SCRIPT = "8ec7e3c61bf393e46f5fa84b8cbe5eacc6436d44f43575e8dd24c16540178690"
AUTHOR_REL = "experiments/step33/prepare_step45c_onepass_visual_authoring.py"
RULES_REL = "experiments/step33/review_step41c_visual_pairs.py"
AUTHOR_SHA = {
    "A01":"6a89a77157cc241c6eea7c1a7739ad44e729b7369a76ea1f66add595144241d8",
    "A02":"d14b6ee49d28656bfa693d8ea3ac2f71f7492e9c7cd5650f90c3582d97998c88",
    "A03":"ee1d18dd23809229e8d8d898eef01b490077bf45034fb578bea561ffda08fac1",
    "A04":"d94dc268904499c613d5dd4f830d9cb380de0d8257bc0f0d68119765227b9e04",
    "A05":"480df6bddb4872851e6c007af87af81a1763d09d6a84b8969f21393821cce12a",
    "A06":"4ecf188eee63e6512500e9059dfc3a24b798c0faa8caf669225d938f1e82d5f5",
    "B01":"d0ddc8137018f14e848fa8ad8493a8eef690f4578ecc8c61e8be6935fc675060",
    "B02":"3ffb4f23ce180e8635ef4f3ecf7c323d71d80d5117ddbb10401fcb6606bd9636",
    "B03":"daef914e0d71f14e1da7e5ab0301a59d64787f2bea34c962c0d55e4a0e78dbed",
    "B04":"ea6823e9494dce5850f22b593425f3ab11c89fd8bbae89ab79ed50c3fa7f1c1c",
    "B05":"481757f10b3e84a862e87fe5071b677c8a29eb60fecdac5b9eb7c913632fb678",
    "B06":"2a26af0aa092f3d225df252721316b8fec5addd647e810e440b81d70ac38ba14"}
AUTHOR_FAMILY = {**{f"A{i:02d}":"claude" for i in range(1,6)}, "A06":"gpt",
                 **{f"B{i:02d}":"gemini" for i in range(1,7)}}
N, K = 150, 25
MIN_PAIRS = 135
MAX_ENDPOINTS = 596
VS = tuple(f"V{i:02d}" for i in range(1,13))
# Six pair blocks, two distinct packets per block. A Claude-authored
# targets are in blocks 1-5; the 25 A GPT-authored targets form block 6.
REVIEW_FAMILY = {v:("claude" if i in (5,11) else "gpt") for i,v in enumerate(VS)}
ROLES = ("A","B")
CHOICES = ("A","B","ambiguous","neither","unverifiable")
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0,
    network_downloads=0, source_qa_values_read=0, test_qa_read=0,
    new_pool_histories_decoded=0, sketch_values_decoded=0,
    step43_outcome_artifacts_read=0, primary_evaluated=False,
    per_query_routes_locked=False, endpoint_inference_authorized=False,
    sketch_values_exported=0, prior_score_values_exported=0,
    original_results_changed=False, method_frozen_for_new_test=True,
    inference_authorized=False, evaluation_authorized=False,
    prospective_evidence=False, independent_human_gold=False,
    calibration_authorized=False, risk_guarantee_claimed=False,
    context_truncation_certified=False, complete_prior_exposure_certified=False)
SEED = "BAMO-STEP45D-ONEPASS-PROSPECTIVE-VERIFIER-V1-20261217"
PROTOCOL = dict(
    version="step45d_prospective_visual_verification_v1",
    scope="Frozen 150-component Step45A panel; exact Step45C M pixels and authored wording.",
    split="Before any verification or endpoint result, stratify by declared A author family only: "
          "125 Claude components into five hash-ranked groups of 25; 25 GPT components into one "
          "group of 25. B author family is Gemini for all. In each group alternate A/B roles "
          "across two distinct packets, then hash-shuffle display order. No use of question text, "
          "answer key, semantic quality, sketch, or outcomes in grouping. The abstention leaves "
          "its preassigned slot empty; no rebalancing. Full planned packets have 25 unique components.",
    reviewer_plan="Recommend GPT for the 10 Claude/Gemini mixed packets; Claude for the 2 GPT/Gemini "
                  "mixed packets. Private author provenance and recommendation are not in ZIPs. "
                  "Record actual declared family and same-family overlap; no semantic item excluded "
                  "or retried because a family differs from recommendation.",
    options="Hash-order the two original phrases independently of which was authored correct. "
            "Retain the preassigned Step45A evaluation answer position privately.",
    blind="Only image, question, shuffled options and opaque verifier ID. No author key, "
          "rationale, author ID, identity, scenario, alias, history, sketch, previous scores, "
          "or experimental arm. Separate fresh contexts for each verifier packet.",
    gate="Exact author-key agreement with verifier A/B means pass. Other choices or disagreement "
         "exclude the item. Both items must pass for the component to enter evaluation. "
         "No rewrite, replacement, review retry, majority vote, or threshold change.",
    primary_minimum_complete_pairs=MIN_PAIRS,
    limits="Fresh chat contexts do not establish statistical independence or human gold. "
           "Authors and verifiers may share model family and systematic errors. "
           "A passing question is model-assisted visual verification, not a correctness guarantee. "
           "No evaluation authorization or positive efficacy claim.")

def need(c, why):
    if not c:
        raise ValueError(why)
def enc(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"),
                      allow_nan=False).encode()
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def own():
    return sha(Path(__file__).read_bytes())
def key(*parts):
    return sha(enc([SEED,*parts]))
def module(root, rel, pin):
    p = root / rel
    need(p.is_file() and not p.is_symlink(), "Missing dependency: "+str(p))
    raw = p.read_bytes()
    need(sha(raw)==pin, "Dependency hash: "+str(p))
    ns = dict(__name__="pinned_step45d_dependency", __file__=str(p))
    exec(compile(raw,str(p),"exec"),ns)
    return SimpleNamespace(**ns)
def deps(root):
    a = module(root, AUTHOR_REL, AUTHOR_SCRIPT)
    v = module(root, RULES_REL, RULES_SCRIPT)
    need(a.N==N and a.K==K and a.ROLES==ROLES and
         set(a.BATCHES)==set(AUTHOR_SHA), "Pinned parent schema")
    return a,v.RULES
def vzip(v):
    return "step45d_verify_"+v+"_only.zip"
def vjson(v):
    return "step45d_verify_"+v+".json"

def join_authors(a, data, refs, submissions):
    """Rebind exact author source bytes, original item IDs, and exact M images."""
    rows, by_id, hashes, paths = {}, {}, set(), set()
    for batch in a.BATCHES:
        raw = submissions[a.submission_name(batch)]
        form = a.strict_json(raw)
        answers = a.validate(form, refs[batch])
        with zipfile.ZipFile(io.BytesIO(data[a.archive_name(batch)])) as z:
            for rid, item in answers.items():
                t = refs[batch]["bindings"][rid]
                e,r = t["episode"],t["role"]
                image = z.read("images/"+rid+".jpg")
                need((e,r) not in rows and rid not in by_id and
                     t["M_sha256"] not in hashes and t["path"] not in paths,
                     "Duplicate source identity")
                need(sha(image)==t["M_sha256"] and len(image)==t["M_bytes"] and
                     image[:2]==b"\xff\xd8" and r==batch[0],
                     "Original image and role binding")
                hashes.add(t["M_sha256"]);paths.add(t["path"])
                by_id[rid] = dict(author_batch=batch, **item, binding=t)
                rows[e,r] = dict(author_id=rid, author_batch=batch,
                                 binding=t, question=item, image=image)
    need(set(rows)=={(f"R{i:03d}",r) for i in range(1,N+1) for r in ROLES},
         "Complete locked target identity set")
    for i in range(1,N+1):
        e=f"R{i:03d}"
        ta,tb=rows[e,"A"]["binding"],rows[e,"B"]["binding"]
        need(ta["alias"]!=tb["alias"] and ta["scenario"]==tb["scenario"],
             "Pair alias or scenario inconsistency")
    return rows,by_id

def load_sources(root, a, submission_pin):
    need(os.environ.get("HF_HUB_OFFLINE")=="1", "Set HF_HUB_OFFLINE=1")
    need(submission_pin==SUBMISSION_PIN, "Exact Step45C submission manifest required")
    data,refs=a.open_author(root, AUTHOR_PIN)
    sub=a.read_stage(root/a.SUBMITTED,submission_pin)
    need(set(sub)=={a.submission_name(b) for b in a.BATCHES} |
         {"summary.json","authored_items_private.json"}, "Submission coverage")
    s=a.strict_json(sub["summary.json"])
    need(s["status"]=="step45c_author_submissions_locked_verification_pending"
         and s["author_manifest_sha256"]==AUTHOR_PIN
         and s["design_manifest_sha256"]==a.DESIGN_PIN
         and s["write_run_manifest_sha256"]==a.WRITE_RUN_PIN
         and s["script_sha256"]==AUTHOR_SCRIPT
         and s["semantic_verification_completed"] is False
         and s["inference_authorized"] is False
         and s["evaluation_authorized"] is False
         and s["no_rewriting_or_replacement"] is True
         and s["method_frozen_for_new_test"] is True
         and s["endpoint_inference_authorized"] is False
         and s["per_query_routes_locked"] is False
         and s["primary_evaluated"] is False
         and s["later_generation_slots_upper"]==MAX_ENDPOINTS
         and s["frozen_design_generation_ceiling"]==4*N
         and all(s[k]==0 for k in ("model_calls","judge_calls","source_qa_values_read",
                                   "test_qa_read","sketch_values_decoded","network_downloads","step43_outcome_artifacts_read")),
         "Source collection gate")
    need((s["author_batches"],s["author_submissions_read"],s["planned_items"],
          s["authored_questions"],s["author_abstentions"],s["components"],
          s["author_complete_pairs"],s["author_incomplete_pairs"],
          s["verification_items_required"])==(12,12,300,299,1,150,149,1,299)
         and s["item_status_counts"]=={"ok":299,"abstain":1}, "Actual frozen collection summary")
    need(set(s["reviewers"])==set(a.BATCHES),"Reviewer coverage")
    for b in a.BATCHES:
        raw=sub[a.submission_name(b)]
        form=a.strict_json(raw)
        t=s["reviewers"][b]
        need(sha(raw)==AUTHOR_SHA[b]==t["sha256"] and
             form["reviewer"]==t["reviewer"] and form["provenance"]==t["provenance"] and
             t["provenance"]=="model_assisted" and
             declared_family(t["reviewer"])==AUTHOR_FAMILY[b], "Pinned author submission/provenance")
    rows,joined=join_authors(a,data,refs,sub)
    need(joined==a.strict_json(sub["authored_items_private.json"]),
         "Exact authored item replay")
    need(Counter(x["question"]["status"] for x in rows.values())=={"ok":299,"abstain":1},
         "Frozen authorship count")
    return rows

def declared_family(reviewer):
    # Family labels are declarations, not external model/version attestations.
    t=reviewer.casefold()
    hits={f for f,terms in {
        "gpt":("chatgpt","openai","gpt-","gpt "),
        "claude":("claude","anthropic"),
        "gemini":("gemini","google"),
    }.items() if any(x in t for x in terms)}
    return next(iter(hits)) if len(hits)==1 else "unclassified"

def split(rows):
    es={e for e,r in rows}
    need(len(es)==N and set(rows)=={(e,r) for e in es for r in ROLES},"Pair split coverage")
    by_family={f:[] for f in ("claude","gpt")}
    for e in es:
        af=AUTHOR_FAMILY[rows[e,"A"]["author_batch"]]
        bf=AUTHOR_FAMILY[rows[e,"B"]["author_batch"]]
        need(af in by_family and bf=="gemini","Pinned family assignment")
        by_family[af].append(e)
    need({f:len(es0) for f,es0 in by_family.items()}=={"claude":125,"gpt":25},"Frozen family strata")
    # Grouping is solely a function of IDs and pinned author batch assignments.
    es=sorted(by_family["claude"],key=lambda e:(key("split",e),e))+sorted(
        by_family["gpt"],key=lambda e:(key("split",e),e))
    s={v:[] for v in VS}
    for i,e in enumerate(es):
        group=i//K
        r=ROLES[i%2]
        s[VS[group]].append((e,r))
        s[VS[group+N//K]].append((e,ROLES[1-i%2]))
    need(all(len(g)==K and len({e for e,r in g})==K and
             abs(sum(r=="A" for e,r in g)-sum(r=="B" for e,r in g))==1
             for g in s.values()),"Disjoint counterpart and role balance")
    flat=[t for g in s.values() for t in g]
    need(len(flat)==len(set(flat))==len(rows) and set(flat)==set(rows),"Unique split coverage")
    for v,g in s.items():
        families={AUTHOR_FAMILY[rows[t]["author_batch"]] for t in g}
        need(REVIEW_FAMILY[v] not in families,"Recommended cross-family review")
    return s

def packet_options(v,uid,item):
    # Rank each phrase, not the correct/foil position. Swapping private keys
    # leaves all exported question/option bytes unchanged.
    phrases=sorted([item["correct"],item["foil"]],key=lambda p:(key("options",v,uid,p),p))
    need(len(set(phrases))==2,"Duplicate option")
    return dict(zip(ROLES,phrases))

def build(a,rows,rules):
    split_rows=split(rows)
    archives,refs,ids={}, {}, set()
    for v,planned in split_rows.items():
        items,blobs,bindings={}, {}, {}
        ordered=sorted(planned,key=lambda t:(key("display",v,*t),t))
        for e,r in ordered:
            row=rows[e,r]
            x=row["question"]
            if x["status"]=="abstain":
                continue
            need(x["status"]=="ok","Unexpected author status")
            uid=key("id",v,row["author_id"])[:24]
            need(uid not in ids,"Repeated verifier ID")
            ids.add(uid)
            image=row["image"]
            t=row["binding"]
            need(sha(image)==t["M_sha256"] and len(image)==t["M_bytes"],"Exact M payload")
            fn=f"images/{uid}.jpg"
            options=packet_options(v,uid,x)
            items[uid]=dict(id=uid,image=fn,question=x["question"],options=options)
            bindings[uid]=dict(episode=e,role=r,author_id=row["author_id"],
                               M_sha256=t["M_sha256"],M_bytes=t["M_bytes"],
                               expected="A" if options["A"]==x["correct"] else "B")
            blobs[fn]=image
        packet=enc(dict(instructions=rules,return_filename=vjson(v),items=list(items.values())))
        template=dict(packet_sha256=sha(packet),reviewer="",provenance="model_assisted",
                      items=[dict(id=uid,choice="",reason="") for uid in items])
        blobs.update({"review_packet.json":packet,"submission_template.json":enc(template)})
        raw=a.archive(blobs)
        refs[v]=dict(packet_sha256=sha(packet),archive_sha256=sha(raw),bindings=bindings)
        verify_archive(a,v,raw,refs[v],rows,rules)
        archives[v]=raw
    need(len(ids)==sum(x["question"]["status"]=="ok" for x in rows.values()),
         "Verify all authored, non-abstained questions once")
    return archives,refs

def verify_archive(a,v,raw,ref,rows,rules):
    need(sha(raw)==ref["archive_sha256"],"Verifier ZIP hash")
    binds=ref["bindings"]
    files={f"images/{uid}.jpg" for uid in binds}|{"review_packet.json","submission_template.json"}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        need(len(z.namelist())==len(files) and set(z.namelist())==files and z.testzip() is None,
             "Exact public member scope")
        p=z.read("review_packet.json")
        x=a.strict_json(p)
        need(sha(p)==ref["packet_sha256"] and set(x)=={"instructions","return_filename","items"}
             and x["instructions"]==rules and x["return_filename"]==vjson(v)
             and isinstance(x["items"],list) and len(x["items"])==len(binds),
             "Public packet schema")
        ids=[]
        for item in x["items"]:
            uid=item["id"]; b=binds[uid]; row=rows[b["episode"],b["role"]]
            ids.append(uid)
            fn=f"images/{uid}.jpg"
            options=packet_options(v,uid,row["question"])
            need(item==dict(id=uid,image=fn,question=row["question"]["question"],options=options),
                 "No answer key, rationale, or private binding in public item")
            need(b["author_id"]==row["author_id"] and
                 b["expected"] in ROLES and options[b["expected"]]==row["question"]["correct"],
                 "Private true-choice binding")
            need(z.read(fn)==row["image"] and sha(z.read(fn))==b["M_sha256"],
                 "Original image bytes")
        need(len(set(ids))==len(ids) and set(ids)==set(binds),"ID coverage")
        need(a.strict_json(z.read("submission_template.json"))==dict(
             packet_sha256=sha(p),reviewer="",provenance="model_assisted",
             items=[dict(id=i,choice="",reason="") for i in ids]),"Template fields")

def assemble(a, rows, rules):
    archives,refs=build(a,rows,rules)
    files={vzip(v):raw for v,raw in archives.items()}
    counts={v:len(refs[v]["bindings"]) for v in VS}
    family_counts={v:dict(Counter(AUTHOR_FAMILY[rows[b["episode"],b["role"]]["author_batch"]]
                    for b in refs[v]["bindings"].values())) for v in VS}
    report=dict(status="step45d_blind_verification_packets_ready",
        author_manifest_sha256=AUTHOR_PIN,author_submission_manifest_sha256=SUBMISSION_PIN,
        design_manifest_sha256=a.DESIGN_PIN,write_run_manifest_sha256=a.WRITE_RUN_PIN,
        script_sha256=own(),author_script_sha256=AUTHOR_SCRIPT,
        verifier_rules_script_sha256=RULES_SCRIPT,
        components=N,author_questions=sum(counts.values()),
        author_abstentions=2*N-sum(counts.values()),verifier_packets=len(VS),
        packet_item_counts=counts,exported_images=sum(counts.values()),
        recommended_verifier_families=REVIEW_FAMILY,packet_author_family_counts=family_counts,
        recommended_plan_is_cross_family=True,reviewer_plan_not_exported_in_zip=True,
        all_planned_components_preserved=True,distinct_pair_packets=True,
        original_M_payloads_verified=sum(counts.values()),
        author_rationale_exported=False,author_key_exported=False,
        evaluation_key_positions_preserved=True,verification_export_authorized=True,
        verifier_archives={v:refs[v]["archive_sha256"] for v in VS},
        packet_hashes={v:refs[v]["packet_sha256"] for v in VS},
        semantic_verification_completed=False,
        later_generation_slots_upper=MAX_ENDPOINTS,frozen_design_generation_ceiling=4*N,**FLAGS)
    protocol=dict(PROTOCOL,seed=SEED,script_sha256=own(),
        author_manifest_sha256=AUTHOR_PIN,author_submission_manifest_sha256=SUBMISSION_PIN,
        design_manifest_sha256=a.DESIGN_PIN,write_run_manifest_sha256=a.WRITE_RUN_PIN,
        rules_sha256=sha(rules.encode()),rules_script_sha256=RULES_SCRIPT)
    files.update({"bindings_private.json":enc(refs),"protocol.json":enc(protocol),
                  "summary.json":enc(report)})
    return files,refs,report

def prepare(root,a,rules,submission_pin,limit):
    need(limit==299,"Explicit authorization for exact 299 image exports")
    need(not (root/DECISION).exists() and not any(any((root/BASE).glob(f"yanami_step45{x}_*")) for x in "efghi"),"Later artifacts already exist")
    rows=load_sources(root,a,submission_pin)
    files,refs,report=assemble(a,rows,rules)
    need(sorted(report["packet_item_counts"].values())==[24]+[25]*11 and report["exported_images"]==limit,"Frozen packet sizes")
    return dict(report,review_manifest_sha256=a.seal(root/OUT,files))

def validate(a,raw,ref):
    form=a.strict_json(raw)
    need(isinstance(form,dict) and set(form)=={"packet_sha256","reviewer","provenance","items"}
         and form["packet_sha256"]==ref["packet_sha256"]
         and isinstance(form["reviewer"],str) and form["reviewer"].strip()
         and form["provenance"]=="model_assisted"
         and isinstance(form["items"],list),"Verifier packet/schema/identity")
    records={}
    for x in form["items"]:
        need(isinstance(x,dict) and set(x)=={"id","choice","reason"}
             and all(isinstance(y,str) and y.strip() for y in x.values()),
             "Decision schema or missing evidence")
        uid=x["id"]
        need(uid in ref["bindings"] and uid not in records and x["choice"] in CHOICES,
             "Unexpected/duplicate verifier ID or invalid choice")
        records[uid]=x
    need(set(records)==set(ref["bindings"]),"Missing verifier item")
    return form,records

def locate(a,folder,v,ref):
    pattern=re.compile(re.escape(Path(vjson(v)).stem)+r"(?: ?\(\d+\))?\.json")
    candidates,invalid={},[]
    for p in sorted(folder.iterdir()):
        if not pattern.fullmatch(p.name):
            continue
        try:
            need(p.is_file() and not p.is_symlink(),"Unsafe submission")
            raw=p.read_bytes()
            validate(a,raw,ref)
            candidates.setdefault(sha(raw),(p,raw))
        except (ValueError,TypeError,KeyError,OSError) as ex:
            invalid.append(f"{p.name}: {ex}")
    need(len(candidates)==1,f"{v}: expected one distinct valid submission, found "
         f"{len(candidates)}; rejected={invalid}. Keep exactly the intended valid file.")
    return next(iter(candidates.values()))

def decide(a,rows,refs,verdicts):
    records,reviewers={},{}
    family_audit=Counter();by_author=Counter();author_outcomes={}
    need(set(verdicts)==set(VS),"All verifier batches required")
    for v in VS:
        raw=verdicts[v];form,items=validate(a,raw,refs[v])
        fam=declared_family(form["reviewer"])
        reviewers[v]=dict(reviewer=form["reviewer"],provenance=form["provenance"],sha256=sha(raw),
                          declared_family=fam,recommended_family=REVIEW_FAMILY[v],
                          recommendation_matches=fam==REVIEW_FAMILY[v])
        for uid,x in items.items():
            b=refs[v]["bindings"][uid];t=(b["episode"],b["role"])
            need(t not in records and rows[t]["author_id"]==b["author_id"] and
                 rows[t]["binding"]["M_sha256"]==b["M_sha256"] and
                 rows[t]["question"]["status"]=="ok","Review row binding")
            af=AUTHOR_FAMILY[rows[t]["author_batch"]]
            relation="unclassified" if fam=="unclassified" else ("same" if fam==af else "different")
            family_audit[relation]+=1
            by_author[af]+=1
            c=x["choice"]
            outcome="pass" if c==b["expected"] else ("disagree" if c in ROLES else c)
            records[t]=dict(verifier=v,id=uid,choice=c,reason=x["reason"],outcome=outcome)
            author_outcomes.setdefault(af,Counter())[outcome]+=1
    need(set(records)=={t for t,row in rows.items() if row["question"]["status"]=="ok"},
         "Exact reviewed coverage")
    for t,row in rows.items():
        if row["question"]["status"]=="abstain":
            records[t]=dict(outcome="author_abstain",reason="Preserved author abstention")
            af=AUTHOR_FAMILY[row["author_batch"]]
            author_outcomes.setdefault(af,Counter())["author_abstain"]+=1
    need(set(records)==set(rows),"Complete target disposition")
    pairs={}
    scenario_counts={}
    for e in sorted({e for e,r in rows}):
        items={}
        scenario=rows[e,"A"]["binding"]["scenario"]
        for r in ROLES:
            row=rows[e,r];q=row["question"];b=row["binding"]
            pos=b["correct_position"]
            options={pos:q["correct"],("B" if pos=="A" else "A"):q["foil"]} if q["status"]=="ok" else None
            items[r]=dict(author_id=row["author_id"],author_batch=row["author_batch"],
                alias=b["alias"],M_sha256=b["M_sha256"],M_bytes=b["M_bytes"],
                question=q["question"],options=options,correct_position=pos,
                author_status=q["status"],review=records[e,r])
        exclusions={r:x["review"]["outcome"] for r,x in items.items() if x["review"]["outcome"]!="pass"}
        pairs[e]=dict(eligible=not exclusions,scenario=scenario,exclusions=exclusions,items=items)
        counts=scenario_counts.setdefault(scenario,{"locked":0,"eligible":0,"excluded":0,"item_exclusions":{}})
        counts["locked"]+=1
        counts["eligible" if not exclusions else "excluded"]+=1
        for reason in exclusions.values():
            reasons=counts["item_exclusions"]
            reasons[reason]=reasons.get(reason,0)+1
    n=sum(x["eligible"] for x in pairs.values())
    item_counts=dict(Counter(x["outcome"] for x in records.values()))
    report=dict(status="step45d_verification_complete_no_inference",verifiers=reviewers,
        locked_components=N,planned_items=2*N,verified_items=len(records)-item_counts.get("author_abstain",0),
        item_counts=item_counts,complete_verified_pairs=n,excluded_pairs=N-n,
        excluded_by_episode={e:x["exclusions"] for e,x in pairs.items() if not x["eligible"]},
        by_scenario=scenario_counts,eligible_questions=2*n,later_generation_slots_upper=min(4*n,MAX_ENDPOINTS),
        frozen_design_generation_ceiling=4*N,
        reviewer_author_family_relation_counts=dict(family_audit),
        reviewer_recommendations_matched=sum(x["recommendation_matches"] for x in reviewers.values()),
        reviewed_item_counts_by_author_family=dict(by_author),
        item_dispositions_by_author_family={f:dict(c) for f,c in author_outcomes.items()},
        family_labels_self_reported=True,family_mismatch_not_a_semantic_exclusion=True,
        primary_minimum_complete_pairs=MIN_PAIRS,primary_sample_count_gate_met=n>=MIN_PAIRS,
        primary_positive_evidence=False,semantic_verification_completed=True,
        no_rewriting_or_replacement=True,all_dispositions_preserved=True,**FLAGS)
    return pairs,report

def collect(root,a,rules,submission_pin,review_pin,folder):
    need(a.is_hash(review_pin) and folder.is_dir() and not folder.is_symlink(),
         "Review manifest and submissions directory required")
    existing=a.read_stage(root/OUT,review_pin)
    rows=load_sources(root,a,submission_pin)
    files,refs,source=assemble(a,rows,rules)
    need(existing==files,"Exact verification packet replay mismatch")
    verdicts={}
    for v in VS:
        _,raw=locate(a,folder,v,refs[v]);verdicts[v]=raw
    pairs,report=decide(a,rows,refs,verdicts)
    report.update(author_manifest_sha256=AUTHOR_PIN,
        author_submission_manifest_sha256=SUBMISSION_PIN,review_manifest_sha256=review_pin,
        design_manifest_sha256=a.DESIGN_PIN,write_run_manifest_sha256=a.WRITE_RUN_PIN,script_sha256=own())
    out={vjson(v):b for v,b in verdicts.items()}
    out.update({"pairs_private.json":enc(pairs),"summary.json":enc(report)})
    pin=a.seal(root/DECISION,out)
    return dict(report,decision_manifest_sha256=pin)

def selftest(a,rules):
    from PIL import Image
    rows={}
    for i in range(N):
        e=f"R{i+1:03d}"
        for ri,r in enumerate(ROLES):
            n=2*i+ri;buf=io.BytesIO()
            Image.new("RGB",(8,8),((n%8)*32,((n//8)%8)*32,((n//64)%8)*32)).save(buf,format="JPEG",quality=100)
            img=buf.getvalue()
            uid=key("fixture",e,r)[:24]
            rows[e,r]=dict(author_id=uid,author_batch=f"{r}{i//K+1:02d}",image=img,
                binding=dict(episode=e,role=r,alias=f"I{ri+1}",M_sha256=sha(img),
                             M_bytes=len(img),scenario=f"mock-{i%4}",correct_position=ROLES[i%2]),
                question=dict(id=uid,status="ok",question="What color is the object?",
                              correct="red",foil="blue",evidence="PRIVATE author rationale"))
    need(len({sha(row["image"]) for row in rows.values()})==2*N,"Unique fixture JPEGs")
    # Exercise the real Step45C packet builder and validator, then the
    # exact author-submission join used on the Mac.
    sel,images={},{}
    for i in range(N):
        e=f"R{i+1:03d}";targets={}
        for r in ROLES:
            row=rows[e,r];t=row["binding"]
            targets[r]=dict(t,path=f"synthetic/{e}/{r}.jpg",
                author_batch=row["author_batch"],author_position=i%K,
                author_id=row["author_id"],L_sha256=key("L",e,r),
                raw_sha256=key("raw",e,r),rgb_sha256=key("rgb",e,r))
            images[t["M_sha256"]]=row["image"]
        sel[e]=dict(episode=e,plan=dict(component_id=key("comp",e),
                 scenario=rows[e,"A"]["binding"]["scenario"]),targets=targets)
    adata,arefs=a.make_packets(sel,images,"synthetic author instructions")
    sources={}
    byid={row["author_id"]:row["question"] for row in rows.values()}
    for batch in a.BATCHES:
        sources[a.submission_name(batch)]=enc(dict(
            reviewer="Synthetic author",provenance="model_assisted",
            packet_sha256=arefs[batch]["packet_sha256"],
            items=[byid[rid] for rid in arefs[batch]["bindings"]]))
    joined,private=join_authors(a,adata,arefs,sources)
    need(len(private)==2*N and all(joined[t]["question"]==rows[t]["question"]
          and joined[t]["image"]==rows[t]["image"] for t in rows),"Author join replay")
    archives,refs=build(a,rows,rules)
    need(build(a,joined,rules)==(archives,refs),"Packet join replay")
    need(build(a,dict(reversed(list(rows.items()))),rules)==(archives,refs),"Deterministic replay")
    # Changing author key/evidence/evaluation option order cannot change public bytes.
    modified=copy.deepcopy(rows)
    for row in modified.values():
        q=row["question"];q["correct"],q["foil"]=q["foil"],q["correct"];q["evidence"]="Other private rationale"
        t=row["binding"];t["correct_position"]="B" if t["correct_position"]=="A" else "A"
    need(build(a,modified,rules)[0]==archives,"Author-key or rationale leak")
    def forms(rs):
        return {v:dict(packet_sha256=refs0["packet_sha256"],reviewer="ChatGPT mock" if REVIEW_FAMILY[v]=="gpt" else "Claude mock",
                       provenance="model_assisted",items=[
                       dict(id=i,choice=b["expected"],reason="Visible evidence.")
                       for i,b in refs0["bindings"].items()])
                for v,refs0 in rs.items()}
    def packed(fs):
        return {v:enc(f) for v,f in fs.items()}
    f=forms(refs)
    pairs,report=decide(a,rows,refs,packed(f))
    need(report["complete_verified_pairs"]==150 and report["primary_sample_count_gate_met"],
         "All-pass pairs")
    need(report["reviewer_author_family_relation_counts"]=={"different":300}
         and report["reviewer_recommendations_matched"]==12,"Cross-family recommendation audit")
    mismatch=forms(refs)
    mismatch["V01"]["reviewer"]="Gemini mock"
    _,mis=decide(a,rows,refs,packed(mismatch))
    need(mis["complete_verified_pairs"]==150 and mis["reviewer_author_family_relation_counts"]["same"]>0
         and mis["reviewer_recommendations_matched"]==11,"Provenance audit without changed semantic gate")
    # Four distinct rejection paths; each affects a different episode.
    chosen=set()
    for failure in ("ambiguous","neither","unverifiable","disagree"):
        found=False
        for v in VS:
            if found:break
            for x in f[v]["items"]:
                b=refs[v]["bindings"][x["id"]]
                if b["episode"] in chosen:continue
                chosen.add(b["episode"])
                x["choice"]=failure if failure!="disagree" else ("B" if b["expected"]=="A" else "A")
                found=True;break
    pairs,report=decide(a,rows,refs,packed(f))
    need(report["complete_verified_pairs"]==146 and report["excluded_pairs"]==4
         and report["item_counts"]=={"pass":296,"ambiguous":1,"neither":1,"unverifiable":1,"disagree":1},
         "Pair exclusion and all rejection reasons")
    for e in pairs:
        for r in ROLES:
            x=pairs[e]["items"][r]
            need(x["options"][x["correct_position"]]==rows[e,r]["question"]["correct"],
                 "Preserve frozen evaluation key")
    def rejected(fn):
        try:fn()
        except ValueError:return
        raise AssertionError("Expected rejection")
    bad=copy.deepcopy(f["V01"]);bad["items"].pop()
    rejected(lambda:validate(a,enc(bad),refs["V01"]))
    bad=copy.deepcopy(f["V01"]);bad["items"][1]["id"]=bad["items"][0]["id"]
    rejected(lambda:validate(a,enc(bad),refs["V01"]))
    bad=copy.deepcopy(f["V01"]);bad["items"][0]["choice"]="pass"
    rejected(lambda:validate(a,enc(bad),refs["V01"]))
    bad=copy.deepcopy(f["V01"]);bad["packet_sha256"]="0"*64
    rejected(lambda:validate(a,enc(bad),refs["V01"]))
    # Preserve an author abstention without replacement or moving any target.
    ab=copy.deepcopy(rows)
    ab["R001","A"]["question"].update(status="abstain",question="",correct="",foil="")
    ar,rr=build(a,ab,rules)
    _,s=decide(a,ab,rr,packed(forms(rr)))
    need(s["complete_verified_pairs"]==149 and s["item_counts"]["author_abstain"]==1
         and sum(len(v["bindings"]) for v in rr.values())==299
         and sorted(len(v["bindings"]) for v in rr.values())==[24]+[25]*11,
         "Author abstention")
    need(split(ab)==split(rows),"Abstention must not rebalance packet assignment")
    # Check the minimum-sample gate, independent from any efficacy outcome.
    # Exactly 135 passes meets the gate; 134 does not.
    many=forms(refs)
    drop={f"R{i:03d}" for i in range(1,17)}
    for v in VS:
        for x in many[v]["items"]:
            b=refs[v]["bindings"][x["id"]]
            if b["episode"] in drop and b["role"]=="A":x["choice"]="ambiguous"
    _,s=decide(a,rows,refs,packed(many))
    need(s["complete_verified_pairs"]==134 and not s["primary_sample_count_gate_met"]
         and not s["primary_positive_evidence"],"Frozen sample gate")
    for v in VS:
        for item in many[v]["items"]:
            b=refs[v]["bindings"][item["id"]]
            if b["episode"]=="R016" and b["role"]=="A":item["choice"]=b["expected"]
    _,s=decide(a,rows,refs,packed(many))
    need(s["complete_verified_pairs"]==135 and s["primary_sample_count_gate_met"]
         and not s["primary_positive_evidence"],"Exact minimum count boundary")
    with TemporaryDirectory() as td:
        d=Path(td)
        p=d/vjson("V01");p.write_bytes(enc(f["V01"]))
        dup=d/"step45d_verify_V01 (1).json";dup.write_bytes(p.read_bytes())
        need(locate(a,d,"V01",refs["V01"])[1]==p.read_bytes(),"Identical browser copy")
        alter=copy.deepcopy(f["V01"]);alter["reviewer"]="Different"
        dup.write_bytes(enc(alter))
        rejected(lambda:locate(a,d,"V01",refs["V01"]))
        files,_,_=assemble(a,rows,rules)
        pin=a.seal(d/"stage",files)
        need(a.read_stage(d/"stage",pin)==files,"Manifest replay")
        rejected(lambda:a.seal(d/"stage",{"changed":b"new"}))
        # Replay full prepare/collect on synthetic source rows, with real archive
        # bytes, manifest sealing, submission files and the actual decision gate.
        old_loader=globals()["load_sources"]
        try:
            globals()["load_sources"]=lambda root,a,pin: ab
            fake=d/"mock_root";(fake/BASE).mkdir(parents=True)
            outdir=d/"submissions";outdir.mkdir()
            rejected(lambda:prepare(fake,a,rules,SUBMISSION_PIN,300))
            pr=prepare(fake,a,rules,SUBMISSION_PIN,299)
            need(pr["exported_images"]==299,"Mock prepare exact count")
            for v,raw in packed(forms(rr)).items():
                (outdir/vjson(v)).write_bytes(raw)
            cr=collect(fake,a,rules,SUBMISSION_PIN,pr["review_manifest_sha256"],outdir)
            need(cr["complete_verified_pairs"]==149 and cr["verified_items"]==299
                 and cr["reviewer_author_family_relation_counts"]=={"different":299},
                 "Mock end-to-end verification")
            need(collect(fake,a,rules,SUBMISSION_PIN,pr["review_manifest_sha256"],outdir)==cr,
                 "Mock idempotent replay")
            rejected(lambda:prepare(fake,a,rules,SUBMISSION_PIN,299))
        finally:
            globals()["load_sources"]=old_loader
    return dict(status="step45d_visual_verification_self_test_passed",synthetic_components=N,
        synthetic_images=2*N,synthetic_packets=12,items_per_packet=K,
        distinct_pair_packets=True,role_balance=True,deterministic_archives=True,
        mock_prepare_collect_replay=True,cross_family_plan_checked=True,family_mismatch_audit_without_exclusion=True,
        original_M_binding=True,author_packet_submission_join_replayed=True,private_author_key_invariance=True,
        author_rationale_isolation=True,exact_evaluation_key_preservation=True,
        all_rejection_paths=True,author_abstention_preserved=True,
        pair_exclusion=True,frozen_minimum_sample_gate=True,
        missing_duplicate_invalid_decisions_rejected=True,
        conflicting_submission_copies_rejected=True,overwrite_guard=True,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","prepare","collect"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--author-submission-manifest")
    p.add_argument("--authorize-export-images",type=int)
    p.add_argument("--review-manifest")
    p.add_argument("--submissions-dir",type=Path)
    x=p.parse_args();root=x.root.resolve()
    a,rules=deps(root)
    if x.action=="self-test":
        result=selftest(a,rules)
    elif x.action=="prepare":
        result=prepare(root,a,rules,x.author_submission_manifest,x.authorize_export_images)
    else:
        need(x.submissions_dir is not None,"Submission directory required")
        result=collect(root,a,rules,x.author_submission_manifest,x.review_manifest,
                       x.submissions_dir.expanduser().resolve())
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":
    main()
