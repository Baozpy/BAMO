#!/usr/bin/env python3
"""Step47C: offline path-schema/qualified binding audit on sealed Step47B.

No downloads, image decoding, answer/option/question-text decoding, old
outcomes, or inference. Replays the old projection before a new conservative
namespace-aware path projection. Never rewrites Step47A/B outputs.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import urlsplit, unquote

BASE=Path("results/step33")
SCHEMA=BASE/"memeye_step47b_schema_intake_v1"
OUT=BASE/"memeye_step47c_path_binding_v1"
SCHEMA_PIN="31c2e9e14e0ffbec19450fd48243a591ccbcf8443a3f6c96ba9be80ccea8fd84"
META_PIN="0656f55520e9590277aaf39d8c9bf188d437abf31ca290672ac39482ee5683e1"
PRE_SCRIPT=Path("experiments/step33/prepare_step47b_memeye_schema_intake.py")
PRE_SCRIPT_PIN="e7674988511348622301549565b91936635ecc7b758587573e7dce07e13bfc78"

def need(ok,why):
    if not ok:raise ValueError(why)
def sha(b):return sha256(b).hexdigest()
def enc(o):return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def pin_script(root,local_fixture=False):
    p=(Path(__file__).resolve().parent/PRE_SCRIPT.name) if local_fixture else root/PRE_SCRIPT
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==PRE_SCRIPT_PIN,"Missing or altered Step47B script")
    name="_step47b_pinned_path_audit"
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
def checked_tree(root,m,pin):
    d=root/SCHEMA;need(d.is_dir() and not d.is_symlink(),"Missing Step47B source directory")
    p=d/"manifest.json";need(p.is_file() and not p.is_symlink(),"Missing Step47B manifest")
    raw=p.read_bytes();need(sha(raw)==pin==SCHEMA_PIN,"Step47B manifest mismatch")
    manifest=m.read_json(raw)
    expected={"summary.json","structural_rows_private.json"}|{"source_private/"+m.canonical(s) for s in m.SCENARIOS}
    need(set(manifest)==expected,"Unexpected Step47B manifest members")
    actual=set()
    for p in d.rglob("*"):
        need(not p.is_symlink(),"Symlink in Step47B sealed tree")
        if p.is_file():actual.add(p.relative_to(d).as_posix())
        else:need(p.is_dir(),"Unexpected sealed filesystem entry")
    need(actual==expected|{"manifest.json"},"Step47B member coverage")
    out={}
    for k,v in manifest.items():
        m.checkpath(k);b=(d/k).read_bytes()
        need(sha(b)==v,"Step47B member digest mismatch")
        out[k]=b
    return out

def path_parts(v):
    # Structural references only. Reject control chars and network paths.
    # Do not normalize case, punctuation or individual image filenames.
    if not isinstance(v,str) or not v or any(ord(c)<32 for c in v):
        return None,"invalid"
    if "\\" in v:return None,"backslash"
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:",v) or v.startswith("//"):
        return None,"uri_or_network_path"
    return v.split("/"),"absolute" if v.startswith("/") else "relative"

def valid_suffix(s):
    return bool(s) and all(x not in ("",".","..") for x in s)

def exact_namespace_candidates(v,scenario,images,old_resolver):
    """Only documented namespace or exact POSIX repository-relative paths.

    A qualified image/<exact scenario>/<full file subpath> can be remapped
    from a local root to the pinned repository's data/image namespace.
    There is no basename substitution, fuzzy matching or case conversion.
    """
    p,kind=path_parts(v)
    if p is None:return {},kind
    for i in range(len(p)-1):
        if p[i] in ("image",scenario) and ".." in p[i+1:]:
            return {}, "namespace_traversal"
    out=defaultdict(set)
    def add(path,rule):
        if path.startswith("data/image/"+scenario+"/") and path in images:
            out[path].add(rule)
    old=old_resolver(v,scenario,images)
    if old:add(old,"original")
    # Repo-root-relative and relative to the documented data/dialog directory.
    if kind=="relative":
        for base,rule in (("","repo_relative_norm"),("data/dialog","dialog_relative_norm"),("data","data_relative_norm"),("data/image","image_root_relative_norm")):
            x=posixpath.normpath(posixpath.join(base,v))
            add(x,rule)
    # Explicit full path namespace. Only the prefix before image/ may vary.
    # A suffix containing .. or empty components is never repaired.
    for i in range(len(p)-2):
        if p[i]=="image" and p[i+1]==scenario and valid_suffix(p[i+2:]):
            add("data/"+"/".join(p[i:]),"qualified_image_namespace")
    return dict(out),kind

def diagnostic_candidates(v,scenario,images):
    """No diagnostic matches from these relaxed rules can become bindings."""
    if not isinstance(v,str) or not v or any(ord(c)<32 for c in v):return {},{}
    normalized=unicodedata.normalize("NFC",v.replace("\\","/"))
    if re.match(r"^https?://",normalized):
        # Lexical path only, never access the URL.
        normalized=urlsplit(normalized).path
    parts=normalized.split("/")
    proposed=defaultdict(set)
    def add(p,r):
        if p in images and p.startswith("data/image/"+scenario+"/"):
            proposed[r].add(p)
    for i,a in enumerate(parts[:-1]):
        if a==scenario and valid_suffix(parts[i+1:]):
            add("data/image/"+"/".join(parts[i:]),"scenario_full_suffix")
        # Directory convention only, not an automatic binding.
        if a.replace(" ","_")==scenario and valid_suffix(parts[i+1:]):
            add("data/image/"+scenario+"/"+"/".join(parts[i+1:]),"scenario_space_underscore_suffix")
        if a.casefold()==scenario.casefold() and valid_suffix(parts[i+1:]):
            add("data/image/"+scenario+"/"+"/".join(parts[i+1:]),"scenario_casefold_suffix")
    # Percent encoding is also diagnostic only; no path separator may arise.
    dec=[unquote(x) for x in parts]
    if all("/" not in a and "\\" not in a and a not in (".","..") for a in dec if a not in (".","..")):
        for i,a in enumerate(dec[:-1]):
            if a==scenario and valid_suffix(dec[i+1:]):
                add("data/image/"+"/".join(dec[i:]),"percent_decoded_scenario_suffix")
    # Basename and extension variants ONLY diagnose why exact namespace failed.
    # Never output these paths and never use them to select or bind QA.
    basename=parts[-1] if parts else ""
    candidates=[k for k in images if k.startswith("data/image/"+scenario+"/")]
    stem=PurePosixPath(basename).stem if basename else ""
    for k in candidates:
        f=PurePosixPath(k).name
        if f==basename and basename:
            proposed["basename_only"].add(k)
        if unicodedata.normalize("NFC",f).casefold()==unicodedata.normalize("NFC",basename).casefold() and basename:
            proposed["basename_nfc_casefold"].add(k)
        if stem and PurePosixPath(f).stem==stem:
            proposed["basename_stem_only"].add(k)
    # Controlled redacted path shape only, never raw path/filename.
    known={"data","image","images","dialog",".",".."}
    safe=[]
    for a in parts[:-1]:
        if a==scenario:safe.append("<scenario>")
        elif a.replace(" ","_")==scenario:safe.append("<scenario_spaces>")
        elif a.casefold()==scenario.casefold():safe.append("<scenario_case_variant>")
        elif a in known:safe.append(a)
        elif not a:safe.append("<root>")
        else:safe.append("<segment>")
    ext=PurePosixPath(basename).suffix.lower()
    ext=ext if ext in {".png",".jpg",".jpeg",".webp",".gif",".bmp",".tif",".tiff"} else "<other>"
    # Collapse consecutive unknown prefix segments without leaking values.
    compact=[]
    for z in safe:
        if z=="<segment>" and compact and compact[-1]=="<segment>":continue
        compact.append(z)
    return {k:len(v) for k,v in proposed.items()},dict(redacted_shape="/".join(compact+["<file>"+ext]),
             has_backslash="\\" in v,
             uri_or_network=bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:",v) or v.startswith("//")),
             raw_path_depth=len(parts),has_percent="%" in v)

def analyze_refs(obj,scenario,images,m,old_resolver):
    stats=Counter();form=Counter();rules=Counter();diag=Counter();unmapped_diag=Counter()
    strict_targets=defaultdict(set);target_to_raw=defaultdict(set)
    rows=[]
    for si,s in enumerate(obj[m.SKEY]):
        for ri,r in enumerate(s["dialogues"]):
            vals=m.ls_strings(r.get("input_image"),allow_scalar=True)
            if not vals:continue
            for ii,v in enumerate(vals):
                stats["references"]+=1
                old=old_resolver(v,scenario,images)
                cand,kind=exact_namespace_candidates(v,scenario,images,old_resolver)
                # No silent priority selection when exact rules disagree.
                target=next(iter(cand)) if len(cand)==1 else None
                t="resolved" if target else "conflicting_exact_targets" if cand else "unresolved"
                stats[t]+=1
                if old:stats["originally_resolved"]+=1
                if target and old is None:stats["newly_resolved"]+=1
                dc,shape=diagnostic_candidates(v,scenario,images)
                form[shape.get("redacted_shape","<invalid>")]+=1
                for k,n in dc.items():
                    diag[k+(":unique" if n==1 else ":multiple")]+=1
                    if not target:unmapped_diag[k+(":unique" if n==1 else ":multiple")]+=1
                if target:
                    for rule in cand[target]:rules[rule]+=1
                    strict_targets[sha(v.encode())].add(target);target_to_raw[target].add(sha(v.encode()))
                rows.append(dict(scenario=scenario,session_index_zero_based=si,round_index_zero_based=ri,
                                 image_index_zero_based=ii,reference_sha256=sha(v.encode()),
                                 disposition=t,exact_target=target,
                                 exact_candidate_count=len(cand),rule_names=sorted(cand.get(target,())),
                                 relaxed_diagnostic_counts=dc))
    need(all(len(x)==1 for x in strict_targets.values()),"Same reference mapped to different target")
    return dict(stats=dict(stats),redacted_path_shapes=dict(form),exact_resolution_rule_hits=dict(rules),
                diagnostic_rule_hits=dict(diag),unresolved_diagnostic_rule_hits=dict(unmapped_diag),
                distinct_resolved_paths=len(target_to_raw),
                targets_with_multiple_reference_strings=sum(len(v)>1 for v in target_to_raw.values())),rows

def option_types(obj,m):
    ct=Counter();answer_types=Counter()
    for q in obj[m.QKEY]:
        x=q.get("options")
        if isinstance(x,list):
            sig=str(len(x))+":"+ ",".join(m.type_of(v) for v in x)
        else:sig=m.type_of(x)
        ct[sig]+=1;answer_types[m.type_of(q.get("answer"))]+=1
    return dict(ct),dict(answer_types)

def replay(root,manifest):
    need(manifest==SCHEMA_PIN,"Exact Step47B pin required")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Do not overwrite Step47C")
    m=pin_script(root)
    selected,images=m.inventory(root,META_PIN)
    tree=checked_tree(root,m,manifest)
    original=m.read_json(tree["summary.json"]);original_rows=m.read_json(tree["structural_rows_private.json"])
    need(original["metadata_manifest_sha256"]==META_PIN and original["revision"]==m.REV
         and original["qa_items"]==371 and original["strict_candidate_questions"]==0
         and original["global_round_metadata"]["image_references"]==438
         and original["global_round_metadata"]["unresolved_image_references"]==438
         and original["global_explicit_option_field_shapes"]=={"options:array:4":371},
         "Unexpected real Step47B checkpoint")
    per0={};rows0=[];per={};rows=[];pstats={};refrows=[];option_shapes=Counter();answer_shapes=Counter()
    old=m.path_resolve
    for scenario,e in zip(m.SCENARIOS,selected):
        raw=tree["source_private/"+e["path"]];m.verify_payload(raw,e)
        z,q=m.inspect(raw,scenario,images);per0[scenario]=z;rows0.extend(q)
        obj=m.ProjectionParser(raw).parse()
        pstats[scenario],refs=analyze_refs(obj,scenario,images,m,old);refrows.extend(refs)
        o,a=option_types(obj,m);option_shapes.update(o);answer_shapes.update(a)
        # Reuse the unchanged projection except for the new qualified path rule.
        def resolver(v,s,im):
            candidates,_=exact_namespace_candidates(v,s,im,old)
            return next(iter(candidates)) if len(candidates)==1 else None
        m.path_resolve=resolver
        try:z2,q2=m.inspect(raw,scenario,images)
        finally:m.path_resolve=old
        allowed_before={"clue_image_path_unresolved"}
        for x,y in zip(q,q2):
            need(x["qa_index_zero_based"]==y["qa_index_zero_based"] and x["scenario"]==y["scenario"],
                 "QA structural identity changed")
            need(x["y_metadata"]==y["y_metadata"] and x["explicit_option_shapes"]==y["explicit_option_shapes"],
                 "Non-path metadata changed")
            if x["structural_disposition"] not in allowed_before:
                need(x==y,"Previously unaffected row changed")
        per[scenario]=z2;rows.extend(q2)
    need(enc(rows0)==enc(original_rows),"Original Step47B structural rows did not replay exactly")
    need(enc(per0)==enc(original["by_scenario"]),"Original scenario summaries did not replay exactly")
    def merge(key):
        c=Counter()
        for v in pstats.values():c.update(v[key])
        return dict(c)
    origbad=original["global_structural_dispositions"].get("clue_image_path_unresolved",0)
    cur=Counter(r["structural_disposition"] for r in rows)
    elig=[r for r in rows if r["structural_disposition"]=="strict_structural_candidate"]
    four=[r for r in elig if r["explicit_option_shapes"]=={"options":{"type":"array","count":4}}]
    fixed=[r for r in rows if r["structural_disposition"]=="strict_structural_candidate"]
    groups=Counter((r["scenario"],r["target_session_id_sha256"]) for r in fixed)
    img=Counter(r["target_encoded_metadata_key"] for r in fixed)
    pathstats=merge("stats")
    need(pathstats["references"]==438 and pathstats.get("originally_resolved",0)==0,"Reference coverage")
    need(pathstats.get("resolved",0)+pathstats.get("unresolved",0)+pathstats.get("conflicting_exact_targets",0)==438,"Reference disposition coverage")
    need(sum(cur.values())==371 and len(elig)<=origbad,"Candidate population guard")
    # Check scenario-level counts and global encoded reference collisions.
    anyqualified=defaultdict(set)
    for x in refrows:
        if x["exact_target"]:anyqualified[x["reference_sha256"]].add(x["exact_target"])
    need(all(len(v)==1 for v in anyqualified.values()),"Cross-scenario identical reference collision")
    summary=dict(status="step47c_memeye_path_binding_complete_protocol_pending",
        schema_manifest_sha256=manifest,metadata_manifest_sha256=META_PIN,revision=m.REV,
        script_sha256=sha(Path(__file__).read_bytes()),pinned_step47b_script_sha256=PRE_SCRIPT_PIN,
        original_step47b_rows_exact_replay=True,original_step47b_scenario_summaries_exact_replay=True,
        canonical_source_jsons_verified=8,qa_items=371,
        native_explicit_four_option_structures=371,native_option_element_shapes=dict(option_shapes),
        answer_field_types=dict(answer_shapes),Y1_questions=119,
        Y1_exact_one_clue_before_path_audit=origbad,
        image_reference_dispositions=pathstats,
        redacted_reference_path_shapes=merge("redacted_path_shapes"),
        exact_resolution_rule_hits=merge("exact_resolution_rule_hits"),
        relaxed_diagnostic_rule_hits=merge("diagnostic_rule_hits"),
        unresolved_relaxed_diagnostic_rule_hits=merge("unresolved_diagnostic_rule_hits"),
        structural_dispositions=dict(cur),strict_candidates_after_qualified_repair=len(elig),
        strict_explicit_four_option_candidates=len(four),
        distinct_target_paths=len({r["target_image_path"] for r in fixed}),
        distinct_target_encoded_metadata_keys=len(img),repeated_target_encoded_metadata_keys=sum(v>1 for v in img.values()),
        largest_target_group=max(img.values(),default=0),
        scenario_session_groups=len(groups),largest_session_group=max(groups.values(),default=0),
        scenarios_with_candidates=len({r["scenario"] for r in fixed}),
        by_scenario={s:dict(path=pstats[s],strict_candidates=per[s]["strict_candidates"],
                            structural_dispositions=per[s]["structural_dispositions"],
                            strict_target_session_groups=per[s]["strict_target_session_groups"],
                            strict_unique_target_paths=per[s]["strict_unique_target_paths"])
                     for s in m.SCENARIOS},
        binding_scope="Documented image/<exact scenario>/<full subpath> namespace and exact normalized repository-relative paths only; ambiguity rejected. Qualified remapping is a repository metadata binding, not decoded-pixel provenance. Relaxed candidates are diagnostic only and never selected.",
        option_scope="Count explicit options array and element structural types. No option text, correct key, semantic validation, or native evaluator reproduction.",
        dependence_scope="Scenario/session/image groups are descriptive; do not treat all questions as independent.",
        source_payload_downloads=0,image_payload_downloads=0,network_downloads=0,
        model_calls=0,judge_calls=0,new_sketch_writes=0,
        question_text_values_decoded=0,option_text_values_decoded=0,answer_key_values_decoded=0,
        history_text_values_decoded=0,raw_question_or_answer_values_exported=0,
        image_pixels_decoded=0,old_endpoint_outcomes_read=0,original_results_changed=False,
        exact_media_overlap_checked=False,method_frozen_for_new_test=False,
        native_answer_keys_verified=False,native_options_semantically_verified=False,
        independent_replication=False,independent_human_gold=False,
        inference_authorized=False,evaluation_authorized=False,prospective_evidence=False,
        new_split_locked=False,calibration_authorized=False,risk_guarantee_claimed=False,
        context_truncation_certified=False)
    pin=m.publish(root/OUT,{"summary.json":enc(summary),"reference_bindings_private.json":enc(refrows),
                            "structural_rows_private.json":enc(rows)})
    return dict(summary,path_binding_manifest_sha256=pin)

def selftest():
    m=pin_script(Path.cwd(),local_fixture=not (Path.cwd()/PRE_SCRIPT).is_file())
    scenario=m.SCENARIOS[0];p=f"data/image/{scenario}/a/b.jpg";images={p:{"git_blob_id":"a"*40,"lfs_sha256":None}}
    old=m.path_resolve
    def c(v):return exact_namespace_candidates(v,scenario,images,old)[0]
    need(set(c("../image/"+scenario+"/a/b.jpg"))=={p},"Documented relative")
    need(set(c("/mnt/archive/data/image/"+scenario+"/a/b.jpg"))=={p},"Qualified namespace")
    need(set(c("./data/image/"+scenario+"/a/b.jpg"))=={p},"Repo relative")
    need(not c("b.jpg") and not c("image/"+scenario+"/B.jpg") and not c("image/"+scenario+"/a/../b.jpg"),
         "Reject basename, case and nonmatching traversal")
    need(not c("/somewhere/"+scenario+"/a/b.jpg"),"Non-image namespace diagnostic only")
    need(diagnostic_candidates("b.jpg",scenario,images)[0].get("basename_only")==1,"Basename diagnostic")
    need(diagnostic_candidates("/somewhere/"+scenario+"/a/b.jpg",scenario,images)[0].get("scenario_full_suffix")==1,
         "Qualified scenario suffix diagnostic")
    need("b.jpg" not in enc(diagnostic_candidates("/somewhere/"+scenario+"/a/b.jpg",scenario,images)[1]).decode(),
         "No raw filename in summary")
    raw=m.enc({m.SKEY:[{"session_id":"D1","dialogues":[{"round":"D1:1","input_image":["/legacy/data/image/"+scenario+"/a/b.jpg"],"user":"PRIVATE"}]}],
              m.QKEY:[{"question":"Private question","options":["secret A","secret B","secret C","secret D"],"answer":"C",
                       "point":[["X2"],["Y1"]],"session_id":["D1"],"clue":["D1:1"]}]})
    obj=m.ProjectionParser(raw).parse();s,rows=analyze_refs(obj,scenario,images,m,old)
    need(s["stats"]["newly_resolved"]==1 and rows[0]["exact_target"]==p,"Reference audit")
    need(option_types(obj,m)[0]=={"4:string,string,string,string":1},"Native choice shape")
    a0,q0=m.inspect(raw,scenario,images)
    m.path_resolve=lambda v,s,im:next(iter(c(v)),None)
    try:a1,q1=m.inspect(raw,scenario,images)
    finally:m.path_resolve=old
    need(a0["strict_candidates"]==0 and a1["strict_candidates"]==1,"Offline path-only projection")
    need("secret" not in enc(q1).decode() and "Private" not in enc(s).decode(),"Semantic content masking")
    return dict(status="step47c_memeye_path_binding_self_test_passed",
                original_path_failure_reproduced=True,qualified_namespace_repair=True,
                exact_repo_relative_resolution=True,basename_never_bound=True,
                redacted_path_diagnostic=True,native_four_option_shape=True,
                private_semantic_values_masked=True,no_inference=True,network_downloads=0,model_calls=0)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","audit"));p.add_argument("--schema-manifest")
    args=p.parse_args()
    print(json.dumps(selftest() if args.action=="self-test" else replay(Path.cwd(),args.schema_manifest),
                     ensure_ascii=False,indent=2,allow_nan=False))
