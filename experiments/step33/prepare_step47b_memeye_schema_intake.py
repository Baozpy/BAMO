#!/usr/bin/env python3
"""Step47B -- pinned MemEye JSON intake and structural capacity audit.

Fetch exactly eight canonical JSON files, never image files. A selective JSON
parser decodes only structural metadata. Raw question string tokens are scanned
for line-anchored option labels; the question/option/answer texts and dialogue
text are not decoded into values. The original bytes are retained locally in a
sealed private directory, so this is NOT a claim that no QA bytes were accessed.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256, sha1
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
PRE=BASE/"memeye_step47a_source_metadata_v1"
OUT=BASE/"memeye_step47b_schema_intake_v1"
PRE_PIN="0656f55520e9590277aaf39d8c9bf188d437abf31ca290672ac39482ee5683e1"
REV="f139f89d08bf0f66986153b5ff010cac24ba383d"
REPO="MemEyeBench/MemEye"
COUNT=8
BYTES=944215
SCENARIOS=("Brand_Memory_Test","Card_Playlog_Test","Cartoon_Entertainment_Companion",
           "Home_Renovation_Interior_Design","Multi-Scene_Visual_Case_Archive_Assistant",
           "Outdoor_Navigation_Route_Memory_Assistant","Personal_Health_Dashboard_Assistant",
           "Social_Chat_Memory_Test")
SKEY="multi_session_dialogues"
QKEY="human-annotated QAs"
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,
           image_payload_downloads=0,image_pixels_decoded=0,
           question_text_values_decoded=0,option_text_values_decoded=0,
           answer_key_values_decoded=0,history_text_values_decoded=0,
           question_text_values_exported=0,answer_key_values_exported=0,
           old_endpoint_outcomes_read=0,original_results_changed=False,
           native_options_semantically_verified=False,native_answer_keys_verified=False,
           exact_media_overlap_checked=False,complete_prior_exposure_certified=False,
           new_split_locked=False,method_frozen_for_new_test=False,
           independent_replication=False,independent_human_gold=False,
           inference_authorized=False,evaluation_authorized=False,
           prospective_evidence=False,calibration_authorized=False,
           risk_guarantee_claimed=False,context_truncation_certified=False,
           runtime_fit_verified=False)

def need(c,m):
    if not c: raise ValueError(m)
def enc(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b): return sha256(b).hexdigest()
def read_json(b):
    def pairs(p):
        d={}
        for k,v in p:
            need(k not in d,"Duplicate JSON key")
            d[k]=v
        return d
    return json.loads(b,object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Invalid JSON constant")))
def checkpath(s):
    need(isinstance(s,str) and s and not any(ord(c)<32 for c in s),"Unsafe repository path")
    p=PurePosixPath(s)
    need(p.as_posix()==s and not p.is_absolute() and s!="." and ".." not in p.parts and "\\" not in s,
         "Unsafe repository path")
    return p
def manifest_tree(d,pin):
    need(d.is_dir() and not d.is_symlink(),"Missing prior metadata directory")
    f=d/"manifest.json"; need(f.is_file() and not f.is_symlink(),"Missing prior manifest")
    raw=f.read_bytes(); need(sha(raw)==pin,"Prior manifest hash mismatch")
    m=read_json(raw)
    need(set(m)=={"summary.json","repository_files.json","intake_protocol.json"},"Unexpected Step47A members")
    need(set(x.name for x in d.iterdir())==set(m)|{"manifest.json"},"Unexpected Step47A directory contents")
    result={}
    for k,h in m.items():
        p=d/k; need(p.is_file() and not p.is_symlink(),"Unsafe prior member")
        b=p.read_bytes(); need(sha(b)==h,"Prior member hash mismatch")
        result[k]=read_json(b)
    return result
def canonical(s): return f"data/dialog/{s}.json"
def inventory(root,manifest):
    need(manifest==PRE_PIN,"Exact Step47A manifest required")
    t=manifest_tree(root/PRE,manifest)
    inv=t["repository_files.json"]; sum0=t["summary.json"]
    need(inv["revision"]==sum0["revision"]==REV and inv["repo_id"]==sum0["source"]==REPO,
         "Repository/immutable revision mismatch")
    need(sum0["prior_path_scout"]["path_signal"] is False,"Prior exposure path signal needs review")
    files={}
    for e in inv["files"]:
        p=e["path"];checkpath(p)
        need(p not in files and type(e["size_bytes"]) is int and e["size_bytes"]>=0,"Bad file metadata")
        files[p]=e
    selected=[files[canonical(s)] for s in SCENARIOS]
    need(len(selected)==COUNT and all(e["kind"]=="canonical_dialog_candidate" for e in selected),
         "Canonical source selection")
    need(sum(e["size_bytes"] for e in selected)==BYTES,"Canonical byte count changed")
    need(sum(e["kind"]=="canonical_dialog_candidate" for e in files.values())==COUNT,
         "Additional canonical dialog")
    images={p:e for p,e in files.items() if e["kind"]=="image_candidate"}
    need(len(images)==495 and sum(e["size_bytes"] for e in images.values())==263008028,
         "Image metadata capacity changed")
    return selected,images
def verify_payload(raw,e):
    need(len(raw)==e["size_bytes"],"File size differs from pinned repository metadata")
    h=e.get("lfs_sha256")
    if h is not None:
        need(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) and sha(raw)==h,
             "LFS content hash mismatch")
        return "LFS_SHA256"
    oid=e.get("git_blob_id")
    need(isinstance(oid,str) and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})",oid),
         "Missing pinned Git blob id")
    b=b"blob "+str(len(raw)).encode()+b"\0"+raw
    need((sha1(b).hexdigest() if len(oid)==40 else sha(b))==oid,"Git blob hash mismatch")
    return "Git_blob_SHA1" if len(oid)==40 else "Git_blob_SHA256"

# A value may be structurally identified without materializing its content.
@dataclass(frozen=True)
class Mask:
    typ:str

@dataclass(frozen=True)
class QuestionShape:
    layout:str
    markers:int

STRING=re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
NUMBER=re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')
WS=re.compile(r'[ \t\r\n]*')
# Match raw JSON escapes representing a line break, not literal backslash-n.
# No actual option text is decoded; label matching is a layout heuristic only.
MARK=re.compile(r'(?:^|(?<!\\)\\(?:n|r|u000[aA]|u000[dD]))(?:[ \t]|\\t)*(?:(?:\(([A-H])\))|(?:([A-H])[.):、．]))(?:[ \t]|\\t)*')
def shape_of_question(token):
    hits=[m.group(1) or m.group(2) for m in MARK.finditer(token[1:-1])]
    if not hits:return QuestionShape("no_line_markers",0)
    uniq=set(hits);n=len(uniq)
    if len(hits)!=n:return QuestionShape("duplicate_line_markers",len(hits))
    if hits==[chr(65+i) for i in range(n)] and 2<=n<=8:
        return QuestionShape(f"sequential_{n}_line_markers",n)
    return QuestionShape("nonstandard_line_markers",len(hits))

def wild(path): return tuple("*" if isinstance(x,int) else x for x in path)
# Only these metadata fields (and their array members) may be decoded.
ALLOWED={
    (SKEY,"*","session_id"),
    (SKEY,"*","dialogues","*","round"),
    (SKEY,"*","dialogues","*","input_image"),
    (SKEY,"*","dialogues","*","input_image","*"),
    (QKEY,"*","session_id"),(QKEY,"*","session_id","*"),
    (QKEY,"*","clue"),(QKEY,"*","clue","*"),
    (QKEY,"*","point","*"),(QKEY,"*","point","*","*"),
}
QUESTION=(QKEY,"*","question")

class ProjectionParser:
    def __init__(self,raw):
        # Decode UTF-8 transport once; do not interpret JSON-escaped semantic
        # string values. Input bytes themselves contain QAs and histories.
        self.s=raw.decode("utf-8");self.i=0
        self.metadata_strings=0;self.question_tokens_scanned=0;self.masked_strings=0
    def ws(self):self.i=WS.match(self.s,self.i).end()
    def fail(self,reason):raise ValueError(f"{reason} at JSON offset {self.i}")
    def tok(self):
        m=STRING.match(self.s,self.i)
        if not m:self.fail("Invalid JSON string")
        self.i=m.end();return m.group(0)
    def value(self,p=()):
        self.ws()
        if self.i>=len(self.s):self.fail("Unexpected EOF")
        c=self.s[self.i];w=wild(p)
        if c=='"':
            t=self.tok()
            if w in ALLOWED:
                self.metadata_strings+=1
                return json.loads(t)
            if w==QUESTION:
                self.question_tokens_scanned+=1
                return shape_of_question(t)
            self.masked_strings+=1;return Mask("string")
        if c=="{":
            self.i+=1;self.ws();out={}
            if self.i<len(self.s) and self.s[self.i]=="}":
                self.i+=1;return out
            while True:
                self.ws();k=json.loads(self.tok())
                need(k not in out,"Duplicate key in source JSON")
                self.ws()
                if self.i>=len(self.s) or self.s[self.i]!=":":self.fail("Missing colon")
                self.i+=1;out[k]=self.value(p+(k,));self.ws()
                if self.i>=len(self.s):self.fail("Unclosed object")
                c=self.s[self.i];self.i+=1
                if c=="}":return out
                if c!=",":self.fail("Missing comma")
        if c=="[":
            self.i+=1;self.ws();out=[]
            if self.i<len(self.s) and self.s[self.i]=="]":
                self.i+=1;return out
            while True:
                out.append(self.value(p+(len(out),)));self.ws()
                if self.i>=len(self.s):self.fail("Unclosed array")
                c=self.s[self.i];self.i+=1
                if c=="]":return out
                if c!=",":self.fail("Missing comma")
        for t,typ in (("null","null"),("true","boolean"),("false","boolean")):
            if self.s.startswith(t,self.i):
                self.i+=len(t);return Mask(typ)
        m=NUMBER.match(self.s,self.i)
        if m:
            self.i=m.end();return Mask("number")
        self.fail("Invalid JSON value")
    def parse(self):
        v=self.value();self.ws()
        if self.i!=len(self.s):self.fail("Extra JSON data")
        need(isinstance(v,dict),"Root not object")
        return v

def type_of(x):
    if isinstance(x,Mask):return x.typ
    if isinstance(x,QuestionShape):return "string_question_layout_only"
    if x is None:return "missing"
    if isinstance(x,str):return "metadata_string"
    if isinstance(x,dict):return "object"
    if isinstance(x,list):return "array"
    return "other"

def ls_strings(v,allow_scalar=False):
    if allow_scalar and isinstance(v,str):
        return [v] if v else None
    if isinstance(v,list) and all(isinstance(s,str) and s for s in v):
        return v
    return None

def path_resolve(v,scenario,images):
    if not isinstance(v,str):return None
    # Only exact documented conventions; no basename guesses or suffix search.
    if v.startswith("../image/"): p="data/"+v[3:]
    elif v.startswith("./image/"):p="data/"+v[2:]
    elif v.startswith("image/"):p="data/"+v
    elif v.startswith("data/image/"):p=v
    else:return None
    if not p.startswith("data/image/"+scenario+"/"):return None
    return p if p in images else None

def media_key(e):
    return ("lfs:"+e["lfs_sha256"]) if e.get("lfs_sha256") else ("git:"+e["git_blob_id"])

def option_shapes(q):
    r={}
    for f in ("options","choices","answer_options"):
        if f in q:
            v=q[f]
            r[f]=dict(type=type_of(v),count=len(v) if isinstance(v,(list,dict)) else None)
    return r

def inspect(raw,scenario,images):
    parser=ProjectionParser(raw);obj=parser.parse()
    sessions=obj.get(SKEY);qas=obj.get(QKEY)
    need(isinstance(sessions,list) and isinstance(qas,list),"Documented top-level arrays missing")
    rindex=defaultdict(list);sess_counts=Counter();stats=Counter()
    for s in sessions:
        need(isinstance(s,dict),"Session not object")
        sid=s.get("session_id");rd=s.get("dialogues")
        need(isinstance(rd,list),"Session dialogues not array")
        if isinstance(sid,str) and sid:sess_counts[sid]+=1
        else:stats["sessions_invalid_id"]+=1
        for r in rd:
            need(isinstance(r,dict),"Round not object")
            stats["rounds"]+=1
            rid=r.get("round");v=r.get("input_image")
            if v is None or isinstance(v,Mask) and v.typ=="null":
                iv=[]
            else:
                iv=ls_strings(v,allow_scalar=True)
                if isinstance(v,str):stats["scalar_image_fields"]+=1
            if iv is None:stats["invalid_image_fields"]+=1
            else:
                stats["image_references"]+=len(iv)
            if iv:
                stats["rounds_with_image_references"]+=1
            resolved=[path_resolve(p,scenario,images) for p in iv] if iv is not None else None
            if resolved is not None:stats["unresolved_image_references"]+=sum(p is None for p in resolved)
            if not isinstance(rid,str) or not rid:
                stats["rounds_invalid_id"]+=1;continue
            rindex[rid].append((sid if isinstance(sid,str) else None,resolved))
    stats["duplicate_round_ids"]=sum(len(v)>1 for v in rindex.values())
    stats["duplicate_session_ids"]=sum(v>1 for v in sess_counts.values())
    states=Counter();layouts=Counter();ytypes=Counter();extra_options=Counter()
    qshapes=Counter();ashapes=Counter();clue_hist=Counter();strict_layouts=Counter()
    loose_layouts=Counter();qkeys=Counter();rows=[]
    for i,q in enumerate(qas):
        need(isinstance(q,dict),"QA item not object")
        # Known schema key names only; do not export arbitrary dynamic keys.
        for k in ("question","answer","point","session_id","clue","options","choices","answer_options"):
            if k in q:qkeys[k]+=1
        qt=q.get("question");ans=q.get("answer");pt=q.get("point")
        cs=ls_strings(q.get("clue"))
        sid=ls_strings(q.get("session_id"),allow_scalar=True)
        ys=pt[1] if isinstance(pt,list) and len(pt)==2 and isinstance(pt[1],list) else None
        y=ys[0] if isinstance(ys,list) and len(ys)==1 and isinstance(ys[0],str) and ys[0] in ("Y1","Y2","Y3") else "other_or_multiple"
        ytypes[y]+=1
        layout=qt.layout if isinstance(qt,QuestionShape) else "question_not_string"
        layouts[layout]+=1;qshapes[type_of(qt)]+=1;ashapes[type_of(ans)]+=1
        opts=option_shapes(q)
        for k,v in opts.items():extra_options[f'{k}:{v["type"]}:{v["count"]}']+=1
        clue_hist[str(len(cs)) if cs is not None else "invalid"]+=1
        target=None;target_sid=None
        if y!="Y1":state="not_exact_Y1"
        elif cs is None or len(cs)!=1:state="not_exact_one_clue"
        elif len(rindex.get(cs[0],[]))!=1:state="clue_round_missing_or_nonunique"
        else:
            target_sid,rr=rindex[cs[0]][0]
            if rr is None or len(rr)!=1:state="clue_round_not_exact_one_image_reference"
            elif rr[0] is None:state="clue_image_path_unresolved"
            else:
                target=rr[0]
                loose_layouts[layout]+=1
                if not isinstance(target_sid,str) or sess_counts.get(target_sid)!=1:
                    state="target_session_missing_or_nonunique"
                elif sid is None or sid!=[target_sid]:
                    state="qa_session_metadata_not_exact_target_session"
                elif not isinstance(qt,QuestionShape) or type_of(ans)!="string":
                    state="question_or_answer_not_string"
                else:
                    state="strict_structural_candidate"
                    strict_layouts[layout]+=1
        states[state]+=1
        row=dict(scenario=scenario,qa_index_zero_based=i,y_metadata=y,
                 clue_count=len(cs) if cs is not None else None,
                 question_type=type_of(qt),answer_type=type_of(ans),
                 line_marker_layout=layout,explicit_option_shapes=opts,
                 structural_disposition=state)
        if state=="strict_structural_candidate":
            row.update(target_image_path=target, target_session_id_sha256=sha(target_sid.encode()),
                       target_round_id_sha256=sha(cs[0].encode()), target_encoded_metadata_key=media_key(images[target]))
        rows.append(row)
    eligible=[r for r in rows if r["structural_disposition"]=="strict_structural_candidate"]
    def grouped_size(vals):
        return dict(sorted(Counter(Counter(vals).values()).items()))
    result=dict(qa_items=len(qas),sessions=len(sessions),round_metadata=dict(stats),
                qa_known_field_presence=dict(qkeys),question_field_types=dict(qshapes),answer_field_types=dict(ashapes),
                y_axis_metadata=dict(ytypes),clue_list_cardinalities=dict(clue_hist),
                layout_heuristic=dict(layouts),explicit_option_field_shapes=dict(extra_options),
                structural_dispositions=dict(states),Y1_one_resolved_image_layouts=dict(loose_layouts),
                strict_candidate_layouts=dict(strict_layouts),strict_candidates=len(eligible),
                strict_unique_target_paths=len({r["target_image_path"] for r in eligible}),
                strict_unique_target_encoded_metadata_keys=len({r["target_encoded_metadata_key"] for r in eligible}),
                strict_target_session_groups=len({r["target_session_id_sha256"] for r in eligible}),
                target_path_group_size_histogram=grouped_size([r["target_image_path"] for r in eligible]),
                metadata_strings_decoded=parser.metadata_strings,
                question_tokens_scanned_for_line_labels=parser.question_tokens_scanned,
                nonmetadata_string_tokens_masked=parser.masked_strings)
    return result,rows

def build_summary(per,rows,raw_bytes,verify_modes):
    eligible=[r for r in rows if r["structural_disposition"]=="strict_structural_candidate"]
    def sumc(key):
        c=Counter()
        for x in per.values():c.update(x[key])
        return dict(c)
    grouped=Counter((r["scenario"],r["target_session_id_sha256"]) for r in eligible)
    imagegroups=Counter(r["target_encoded_metadata_key"] for r in eligible)
    # These are dependence signals, NOT independent clusters certified.
    cross=defaultdict(set)
    for r in eligible:cross[r["target_encoded_metadata_key"]].add(r["scenario"])
    by_layout=sumc("strict_candidate_layouts")
    return dict(canonical_scenarios=len(per),raw_source_json_bytes=raw_bytes,
                source_integrity_check_modes=dict(Counter(verify_modes)),
                qa_items=sum(x["qa_items"] for x in per.values()),
                sessions=sum(x["sessions"] for x in per.values()),
                global_round_metadata=sumc("round_metadata"),
                global_y_axis_metadata=sumc("y_axis_metadata"),
                global_question_field_types=sumc("question_field_types"),
                global_answer_field_types=sumc("answer_field_types"),
                global_clue_cardinalities=sumc("clue_list_cardinalities"),
                global_layout_heuristic=sumc("layout_heuristic"),
                global_explicit_option_field_shapes=sumc("explicit_option_field_shapes"),
                global_structural_dispositions=sumc("structural_dispositions"),
                strict_candidate_layouts=by_layout,strict_candidate_questions=len(eligible),
                strict_binary_layout_candidates=by_layout.get("sequential_2_line_markers",0),
                strict_three_choice_layout_candidates=by_layout.get("sequential_3_line_markers",0),
                distinct_target_image_paths=len({r["target_image_path"] for r in eligible}),
                distinct_target_encoded_metadata_keys=len(imagegroups),
                repeated_target_encoded_metadata_keys=sum(c>1 for c in imagegroups.values()),
                largest_target_image_group=max(imagegroups.values(),default=0),
                scenario_session_group_count=len(grouped),
                largest_scenario_session_group=max(grouped.values(),default=0),
                encoded_target_keys_shared_across_scenarios=sum(len(v)>1 for v in cross.values()),
                scenarios_with_strict_candidates=len({r["scenario"] for r in eligible}),
                question_tokens_scanned_for_line_labels=sum(x["question_tokens_scanned_for_line_labels"] for x in per.values()),
                metadata_strings_decoded=sum(x["metadata_strings_decoded"] for x in per.values()),
                nonmetadata_string_tokens_masked=sum(x["nonmetadata_string_tokens_masked"] for x in per.values()),
                by_scenario=per)

def publish(out,blobs):
    need(not out.exists() and not out.is_symlink(),"Do not overwrite Step47B")
    out.parent.mkdir(parents=True,exist_ok=True)
    manifest=enc({k:sha(v) for k,v in blobs.items()})
    with TemporaryDirectory(prefix=".step47b-",dir=out.parent) as td:
        stage=Path(td)/"sealed";stage.mkdir()
        for k,v in {**blobs,"manifest.json":manifest}.items():
            checkpath(k);p=stage/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v)
        need(not out.exists() and not out.is_symlink(),"Output already exists")
        stage.rename(out)
    return sha(manifest)

def intake(root,manifest,n,cap):
    need(n==COUNT and cap==BYTES,"Require exact 8 canonical files / 944215 bytes authorization")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(),"Step47B already sealed")
    need(os.environ.get("HF_HUB_OFFLINE","").upper() not in {"1","TRUE","YES","ON"},
         "Set HF_HUB_OFFLINE=0 for this explicitly authorized intake")
    selected,images=inventory(root,manifest)
    from huggingface_hub import hf_hub_download
    per={};rows=[];blobs={};modes=[];total=0
    for scenario,e in zip(SCENARIOS,selected):
        # Exactly one file API invocation per canonical path. Cache/transport
        # status and retries depend on the Hub client. No images requested.
        p=hf_hub_download(repo_id=REPO,repo_type="dataset",revision=REV,
                          filename=e["path"],token=False,endpoint="https://huggingface.co",
                          force_download=False,etag_timeout=30)
        raw=Path(p).read_bytes()
        modes.append(verify_payload(raw,e));total+=len(raw)
        need(total<=cap,"Payload budget exceeded")
        s,r=inspect(raw,scenario,images);per[scenario]=s;rows.extend(r)
        blobs["source_private/"+e["path"]]=raw
        print(json.dumps(dict(phase="canonical_schema_projection",completed=len(per),total=COUNT,
                              scenario=scenario,qa_items=s["qa_items"],
                              strict_candidates=s["strict_candidates"]),ensure_ascii=False),flush=True)
    need(total==BYTES,"Canonical sources not completely acquired")
    summary=dict(status="step47b_memeye_schema_intake_complete_protocol_pending",
                 metadata_manifest_sha256=manifest,source=REPO,revision=REV,
                 script_sha256=sha(Path(__file__).read_bytes()),
                 authorized_canonical_file_fetches=n,authorized_expected_source_bytes=cap,
                 canonical_file_api_invocations=len(per),
                 source_payload_file_count=len(per),
                 raw_qa_and_history_bytes_present_in_private_source=True,
                 source_values_scope="Whole UTF-8 JSON payloads are accessed and sealed. Only whitelisted structural metadata strings and structural JSON keys are interpreted; question string tokens are inspected for line-label layout, answer and option contents are not decoded as JSON values. No semantic question/answer inspection, no raw content printed/exported.",
                 file_api_count_scope="File retrieval API invocations, not guaranteed network transfer or HTTP-request count. Byte cap is expected verified payload size, not a transport bandwidth cap.",
                 strict_candidate_definition="Y1 only, exactly one clue round, exactly one image reference exactly bound to scenario metadata, unique round and session, QA session metadata matches that session, native question/answer fields structurally strings. Layout labels are heuristic, not proof of MCQ cardinality or valid answerability.",
                 clustering_scope="Scenario/session and encoded-metadata image grouping are dependence diagnostics only, not proof of independent units. Exact downloaded media/old-benchmark overlap and full-context dependence not audited.",
                 payload_download_authorized=True,**build_summary(per,rows,total,modes),**FLAGS)
    blobs["summary.json"]=enc(summary)
    blobs["structural_rows_private.json"]=enc(rows)
    pin=publish(root/OUT,blobs)
    return dict(summary,schema_manifest_sha256=pin)

def rejects(fn,kind=ValueError):
    try:fn()
    except kind:return True
    raise AssertionError("Expected rejection")

def selftest():
    s=SCENARIOS[0];im=f"data/image/{s}/I.jpg";images={im:{"lfs_sha256":"e"*64,"git_blob_id":"f"*40}}
    d={SKEY:[{"session_id":"D1","dialogues":[{"round":"D1:1","input_image":[f"../image/{s}/I.jpg"],
                    "user":"PRIVATE USER TEXT","assistant":"PRIVATE ANSWER TEXT"}]}],
       QKEY:[{"question":"PRIVATE QUESTION?\nA. Secret first\nB. Secret second\nC. Secret third",
              "answer":"B","point":[["X2"],["Y1"]],"session_id":["D1"],"clue":["D1:1"]},
             {"question":"PRIVATE Q?\n(A) Secret A\n(B) Secret B","answer":"A",
              "point":[["X2"],["Y1"]],"session_id":["D9"],"clue":["D1:1"]},
             {"question":"PRIVATE Q?","answer":"C","point":[["X2"],["Y2"]],"session_id":["D1"],"clue":["D1:1"]}]}
    raw=enc(d);obj=ProjectionParser(raw).parse()
    need(isinstance(obj[QKEY][0]["answer"],Mask) and isinstance(obj[SKEY][0]["dialogues"][0]["user"],Mask),
         "Semantic value masking")
    need(obj[QKEY][0]["question"].layout=="sequential_3_line_markers","Raw layout detection")
    a,r=inspect(raw,s,images)
    need(a["strict_candidates"]==1 and a["strict_candidate_layouts"]=={"sequential_3_line_markers":1},
         "Strict structural eligibility")
    need(a["structural_dispositions"]=={"strict_structural_candidate":1,
           "qa_session_metadata_not_exact_target_session":1,"not_exact_Y1":1},"Exclusions")
    need("PRIVATE" not in enc(r).decode() and "Secret" not in enc(a).decode(),"No semantic content serialization")
    need(path_resolve(f"image/{s}/I.jpg",s,images)==im and
         path_resolve("I.jpg",s,images) is None,"Exact path/no basename guessing")
    need(shape_of_question(json.dumps("Q\\nA. text")).layout=="no_line_markers","Literal backslash control")
    for v,expected in [("Q\nA: x\nB: y","sequential_2_line_markers"),("Q\nA. x\nA. y","duplicate_line_markers"),("Q\nA. x\nC. y","nonstandard_line_markers")]:
        need(shape_of_question(json.dumps(v)).layout==expected,"Layout test")
    rejects(lambda:ProjectionParser(b'{"a":1,"a":2}').parse())
    rejects(lambda:ProjectionParser(b'{"a":"bad\\x"}').parse())
    rejects(lambda:ProjectionParser(b'{"a":[1,]}').parse())
    d[SKEY][0]["dialogues"].append(d[SKEY][0]["dialogues"][0].copy())
    b,_=inspect(enc(d),s,images)
    need(b["strict_candidates"]==0 and b["round_metadata"]["duplicate_round_ids"]==1,"Duplicate round guard")
    e={"size_bytes":len(raw),"lfs_sha256":None,"git_blob_id":sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()}
    need(verify_payload(raw,e)=="Git_blob_SHA1","Git blob integrity")
    rejects(lambda:verify_payload(b"X"+raw[1:],e))
    need(verify_payload(raw,dict(e,lfs_sha256=sha(raw)))=="LFS_SHA256","LFS payload integrity")
    with TemporaryDirectory() as td:
        p=Path(td)/"sealed";h=publish(p,{"a.json":b"{}","source_private/raw.json":raw})
        need(sha((p/"manifest.json").read_bytes())==h,"Manifest seal")
        rejects(lambda:publish(p,{"other":b"{}"}))
    return dict(status="step47b_memeye_schema_self_test_passed",synthetic_qa_items=3,
                strict_structural_candidates=1,question_layout_scanner=True,
                answer_and_history_content_masking=True,private_content_export_guard=True,
                exact_image_path_binding=True,duplicate_round_exclusion=True,
                duplicate_JSON_key_rejected=True,invalid_string_rejected=True,
                git_blob_and_lfs_checks=True,overwrite_guard=True,source_payload_file_count=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","intake"))
    p.add_argument("--metadata-manifest")
    p.add_argument("--authorize-source-files",type=int,default=0)
    p.add_argument("--authorize-source-bytes",type=int,default=0)
    x=p.parse_args()
    if x.action=="self-test":
        need(not x.authorize_source_files and not x.authorize_source_bytes,"No download in self-test")
        r=selftest()
    else:r=intake(Path.cwd(),x.metadata_manifest,x.authorize_source_files,x.authorize_source_bytes)
    print(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=="__main__":main()
