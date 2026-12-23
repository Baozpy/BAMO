#!/usr/bin/env python3
"""Step52B.0D SEED-Bench-2-Plus official annotation-only source scout.
Fetch only the pinned repository tree, original JSON annotation and README.
No image/zip/parquet download, no inference, no sample selection or split.
Question/option/key text is mechanically parsed, never exported or printed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request
import zipfile

BASE = Path("results/step33")
PARENT = BASE / "bamo_step52b0c_known_media_quarantine_v1"
PARENT_PIN = "010d1bb4885cfe1c66d96e52a95245381658d025c45a7fcbad0209296340538b"
SOURCE = BASE / "seed_bench2plus_step52b0d_metadata_source_v1"
OUT = BASE / "seed_bench2plus_step52b0d_metadata_scout_v1"
REPO = "AILab-CVC/SEED-Bench-2-plus"
REV = "e8d1c82117180837f921604d827ad148efa63999"
HOST = "https://huggingface.co"
TREE = f"{HOST}/api/datasets/{REPO}/tree/{REV}"
QA = "SEED-Bench-2-plus-text-rich.json"
README = "README.md"
FILES = {QA: 8*1024**2, README: 64*1024}
MAX_TREE = 512*1024
PUBLISHED_Q = 2277
DOMAINS = ("chart", "map", "web")
SOURCE_MEMBERS = {"summary.json","protocol.json","tree_private.json","annotations_private.json","readme_private.txt"}
SCOUT_MEMBERS = {"summary.json","protocol.json"}
FLAGS = dict(
    model_calls=0,judge_calls=0,endpoint_model_calls=0,new_sketch_writes=0,
    images_downloaded=0,images_decoded=0,image_archive_opened=False,
    source_data_selected=False,samples_locked=0,samples_assigned_to_splits=0,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
    sample_identifiers_exported=False,actual_image_overlap_checked=False,
    semantic_or_near_duplicate_overlap_checked=False,historical_independence_certified=False,
    complete_prior_exposure_certified=False,pretraining_exposure_certified=False,
    independent_human_gold=False,source_license_certified=False,
    source_dataset_modified=False,original_results_changed=False,
    large_sample_collection_authorized=False,endpoint_inference_authorized=False,
    calibration_authorized=False,evaluation_authorized=False,prospective_evidence=False,
    primary_evaluated=False,risk_guarantee_claimed=False,
)

def need(x,msg):
    if not x: raise ValueError(msg)

def sha(b): return hashlib.sha256(b).hexdigest()
def enc(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def own(): return sha(Path(__file__).read_bytes())
def hexhash(x): return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None

def unique(pairs):
    out={}
    for k,v in pairs:
        need(k not in out,"Duplicate JSON object key")
        out[k]=v
    return out

def dec(b): return json.loads(b,object_pairs_hook=unique)

def read(p):
    need(p.is_file() and not p.is_symlink(),"Missing or unsafe file: "+str(p))
    return p.read_bytes()

def load_seal(d,pin,names):
    need(d.is_dir() and not d.is_symlink(),"Missing or unsafe sealed directory")
    manifest=read(d/"manifest.json")
    need(hexhash(pin) and sha(manifest)==pin,"Manifest pin mismatch")
    m=dec(manifest)
    need(isinstance(m,dict) and set(m)==names and {p.name for p in d.iterdir()}==names|{"manifest.json"},
         "Unexpected sealed members")
    out={}
    for k in names:
        b=read(d/k)
        need(hexhash(m[k]) and sha(b)==m[k],"Member pin mismatch: "+k)
        out[k]=b
    return out

def seal(d,items):
    need(not d.exists() and not d.is_symlink(),"Output already exists; no overwrite")
    d.parent.mkdir(parents=True,exist_ok=True)
    manifest=enc({k:sha(v) for k,v in sorted(items.items())})
    with tempfile.TemporaryDirectory(prefix=".seed52b0d-",dir=d.parent) as t:
        q=Path(t)/"sealed";q.mkdir(mode=0o700)
        for k,b in {**items,"manifest.json":manifest}.items():
            p=q/k
            with p.open("xb") as f: f.write(b)
            p.chmod(0o600)
        load_seal(q,sha(manifest),set(items))
        need(not d.exists() and not d.is_symlink(),"Output appeared")
        q.rename(d)
    return sha(manifest)

def parent_guard(root,pin):
    need(pin==PARENT_PIN,"Expected Step52B.0C quarantine pin")
    d=root/PARENT
    need(d.is_dir() and not d.is_symlink(),"Missing quarantine registry")
    b=read(d/"manifest.json");need(sha(b)==pin,"Quarantine manifest changed")
    m=dec(b);s=read(d/"summary.json")
    need(sha(s)==m["summary.json"],"Quarantine summary hash mismatch")
    s=dec(s)
    need(s["status"]=="step52b0c_known_media_quarantine_sealed_independence_pending"
         and s["known_quarantine_unique_hashes"]=={"raw":16139,"rgb":16052,"M":2539}
         and s["captionqa_union_locked_components"]==160
         and s["complete_prior_exposure_certified"] is False
         and s["evaluation_authorized"] is False,"Quarantine identity mismatch")

def protocol():
    return dict(
        stage="Step52B.0D",repo=REPO,revision=REV,tree_url=TREE,
        annotation_file=QA,readme_file=README,
        release_license_reference="Official pinned dataset card declares CC BY-NC 4.0; image-level rights not certified; additional terms on card require review.",
        original_label_provenance="Paper: GPT-4V generated QA, human annotators enhanced questions/options; not independently verified human gold.",
        paper="https://arxiv.org/abs/2404.16790",
        parent_quarantine_manifest_sha256=PARENT_PIN,
        source_request_budget=3,source_body_byte_budget=MAX_TREE+sum(FILES.values()),
        no_redirect=True,no_retry=True,metadata_only=True,
        grouped_by="Exact original data_id string; domain labels only casefolded and singular/plural mapped. No image record or actual uniqueness verified.",
        structural_rule="Nonblank question, exactly four nonblank distinct native choice texts (NFKC/casefold/whitespace normalization for checking only), one exact native A/B/C/D label, unique native question ID. Exclude all duplicate normalized questions within image. Reject cross-domain image IDs and multi-image/invalid metadata; no rewrite, no replacement.",
        h_values=[1,2,3,4],official_question_total_reference=PUBLISHED_Q,
        domain_rule="Report chart, map, web separately. Do not count question subtypes as independent domains or multiple sources. No split allocation.",
        **FLAGS)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        raise ValueError("Unexpected HTTP redirect; stopped without following")

def get(url,limit):
    # Never use ambient Hugging Face credentials or HF clients.
    req=urllib.request.Request(url,headers={"User-Agent":"BAMO-metadata-scout/1.0","Accept-Encoding":"identity"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=45) as r:
        need(r.status==200 and r.geturl()==url,"Unexpected response identity")
        need(r.headers.get("Content-Encoding","identity").lower()=="identity","Unexpected encoded response")
        cl=r.headers.get("Content-Length")
        if cl is not None: need(cl.isdecimal() and int(cl)<=limit,"Declared response exceeds budget")
        b=r.read(limit+1);need(len(b)<=limit,"Response byte cap exceeded")
        if cl is not None: need(len(b)==int(cl),"Truncated response")
        return b

def git_blob_pin(entry,b):
    need(entry["type"]=="file" and type(entry["size"]) is int and entry["size"]==len(b),
         "Git source size/type mismatch")
    oid=entry["oid"]
    need(isinstance(oid,str) and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}",oid) is not None,"Bad Git blob ID")
    need(not entry.get("lfs"),"Expected ordinary Git metadata file, not LFS")
    h=(hashlib.sha1 if len(oid)==40 else hashlib.sha256)()
    h.update(f"blob {len(b)}".encode()+b"\0"+b)
    need(h.hexdigest()==oid,"Pinned Git blob digest mismatch")
    return {"git_blob_id":oid,"size_bytes":len(b),"sha256":sha(b)}

def tree_entries(b):
    doc=dec(b);need(isinstance(doc,list),"Unexpected repo tree schema")
    out={}
    for e in doc:
        p=e["path"]
        need(p not in out,"Repeated repository path")
        out[p]=e
    for fn,lim in FILES.items():
        need(fn in out and out[fn]["type"]=="file" and type(out[fn]["size"]) is int
             and 0<out[fn]["size"]<=lim and not out[fn].get("lfs"),"Unapproved metadata source shape: "+fn)
    return out

def license_record(b):
    text=b.decode("utf-8").casefold()
    return dict(release_cc_by_nc_4_0_declared=("cc-by-nc-4.0" in text),
                image_cc_by_declared=("cc-by licenses" in text),
                additional_openai_terms_reference=("openai.com/policies/terms-of-use" in text))

def fetch(root,pin,n,confirm,local):
    parent_guard(root,pin)
    need(confirm and local and n==3 and os.environ.get("HF_HUB_OFFLINE")=="0",
         "Require exactly three metadata requests, confirmations and HF_HUB_OFFLINE=0")
    need(not (root/SOURCE).exists(),"Source already sealed; do not refetch")
    b=get(TREE,MAX_TREE);entries=tree_entries(b)
    payloads={};identities={}
    for fn,lim in FILES.items():
        url=f"{HOST}/datasets/{REPO}/raw/{REV}/{fn}"
        body=get(url,lim)
        identities[fn]=git_blob_pin(entries[fn],body);payloads[fn]=body
    li=license_record(payloads[README])
    need(li["release_cc_by_nc_4_0_declared"],"Expected license declaration not found")
    s=dict(status="step52b0d_seed_bench2plus_metadata_fetched_offline_scout_pending",
           script_sha256=own(),protocol_sha256=sha(enc(protocol())),parent_quarantine_manifest_sha256=pin,
           source_revision=REV,tree_sha256=sha(b),source_file_identities=identities,
           network_requests=3,total_response_bytes=len(b)+sum(map(len,payloads.values())),
           license_declarations=li,source_license_manual_review_pending=True,**FLAGS)
    out=seal(root/SOURCE,{"summary.json":enc(s),"protocol.json":enc(protocol()),
                         "tree_private.json":b,"annotations_private.json":payloads[QA],
                         "readme_private.txt":payloads[README]})
    print(json.dumps({**s,"source_manifest_sha256":out},indent=2))

def norm(x):
    return " ".join(unicodedata.normalize("NFKC",x).casefold().split()) if isinstance(x,str) else ""

def category(x):
    return {"chart":"chart","charts":"chart","map":"map","maps":"map",
            "web":"web","webs":"web"}.get(norm(x))

def row_id(x):
    if isinstance(x,str) and x.strip(): return x
    if type(x) is int and x>=0: return str(x)
    return None

def hist(groups):
    h=Counter(len(q) for q in groups.values())
    return dict(images=len(groups),histogram={str(k):h[k] for k in sorted(h)},
                at_least_H={str(i):sum(v for k,v in h.items() if k>=i) for i in range(1,5)})

def stats(doc):
    if isinstance(doc,dict):
        need(isinstance(doc.get("questions"),list),"Expected original questions list")
        rows=doc["questions"]
    else: rows=doc
    need(isinstance(rows,list) and 0<len(rows)<=5000 and all(isinstance(r,dict) for r in rows),
         "Unexpected annotation row count/schema")
    ids=Counter(row_id(r.get("question_id")) for r in rows)
    image_domains=defaultdict(set);qtexts=Counter()
    for r in rows:
        im=r.get("data_id");d=category(r.get("question_image_type"));q=norm(r.get("question"))
        if isinstance(im,str) and im.strip():
            image_domains[im].add(d)
            if q: qtexts[(im,q)]+=1
    native={d:defaultdict(list) for d in DOMAINS}
    valid={d:defaultdict(list) for d in DOMAINS}
    subtypes={d:defaultdict(set) for d in DOMAINS}
    rejected=Counter();by_domain_rejected={d:Counter() for d in DOMAINS}
    native_domain_count=Counter();choice_field_modes=Counter()
    for r in rows:
        d=category(r.get("question_image_type"));im=r.get("data_id");q=norm(r.get("question"))
        qid=row_id(r.get("question_id"))
        low=["choice_"+x for x in "abcd"];upper=["choice_"+x for x in "ABCD"]
        choices=None
        if all(k in r for k in low) and not any(k in r for k in upper):
            choices=[r[k] for k in low];choice_field_modes["lowercase"]+=1
        elif all(k in r for k in upper) and not any(k in r for k in low):
            choices=[r[k] for k in upper];choice_field_modes["uppercase"]+=1
        if d: native_domain_count[d]+=1
        valid_image=isinstance(im,str) and bool(im.strip())
        same_domain=valid_image and d is not None and image_domains[im]=={d}
        if same_domain: native[d][im].append(1)
        dt=norm(r.get("data_type"))
        if d is None: reason="unknown_domain"
        elif not valid_image: reason="invalid_single_image_reference"
        elif not same_domain: reason="cross_domain_image_identifier"
        elif any(x in dt for x in ("multiple image","interleaved","video","image generation")): reason="explicit_non_single_image_type"
        elif qid is None or ids[qid]!=1: reason="missing_or_nonunique_question_id"
        elif not q: reason="blank_question"
        elif qtexts[(im,q)]!=1: reason="duplicate_normalized_question"
        elif choices is None or any(not norm(x) for x in choices): reason="missing_or_blank_native_choice"
        elif len(set(map(norm,choices)))!=4: reason="duplicate_normalized_choice"
        elif not isinstance(r.get("answer"),str) or r["answer"] not in "ABCD" or len(r["answer"])!=1:
            reason="invalid_native_answer_label"
        else:
            valid[d][im].append(1)
            st=norm(r.get("question_image_subtype"))
            if st: subtypes[d][im].add(st)
            continue
        rejected[reason]+=1
        if d: by_domain_rejected[d][reason]+=1
    out_domains={}
    all_native={};all_valid={}
    for d in DOMAINS:
        n,v=native[d],valid[d]
        all_native.update(n);all_valid.update(v)
        # One image identifier counts in at most one subtype bin only if unique.
        subtype_counts=Counter()
        for im,qs in v.items():
            if len(qs)>=4:
                st=subtypes[d][im]
                if len(st)==1: subtype_counts[next(iter(st))]+=1
        h4=hist(v)["at_least_H"]["4"]
        out_domains[d]=dict(native_questions=native_domain_count[d],native_single_domain_groups=hist(n),
            structural_questions=sum(map(len,v.values())),structural_groups=hist(v),
            question_rejections=dict(by_domain_rejected[d]),
            H4_distinct_unambiguous_subtype_count=len(subtype_counts),
            H4_unambiguous_subtype_coverage=sum(subtype_counts.values()),
            H4_largest_unambiguous_subtype_count=max(subtype_counts.values(),default=0),
            H4_largest_unambiguous_subtype_share=(max(subtype_counts.values(),default=0)/h4 if h4 else None))
    structural=sum(map(len,all_valid.values()))
    need(structural+sum(rejected.values())==len(rows),"Disposition partition mismatch")
    return dict(parsed_native_questions=len(rows),published_question_count_reference=PUBLISHED_Q,
        published_question_count_matches=len(rows)==PUBLISHED_Q,
        native_nonblank_image_identifiers=len(image_domains),
        cross_or_unknown_domain_image_identifiers=sum(len(v)!=1 or None in v for v in image_domains.values()),
        native_before_checks=hist(all_native),valid_structural_native_four_choice_questions=structural,
        structurally_eligible=hist(all_valid),by_domain=out_domains,question_rejections=dict(rejected),
        choice_field_modes=dict(choice_field_modes),
        question_values_mechanically_parsed=True,answer_values_mechanically_parsed=True)

def scout(root,pin,sourcepin,confirm,local):
    parent_guard(root,pin)
    need(confirm and local and os.environ.get("HF_HUB_OFFLINE")=="1",
         "Require offline metadata-only confirmations")
    need(not (root/OUT).exists(),"Scout output already sealed")
    b=load_seal(root/SOURCE,sourcepin,SOURCE_MEMBERS);s=dec(b["summary.json"])
    p=protocol()
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(enc(p))
         and dec(b["protocol.json"])==p and s["parent_quarantine_manifest_sha256"]==pin
         and s["source_revision"]==REV,"Source protocol identity mismatch")
    entries=tree_entries(b["tree_private.json"])
    need(sha(b["tree_private.json"])==s["tree_sha256"],"Tree mismatch")
    for fn,name in ((QA,"annotations_private.json"),(README,"readme_private.txt")):
        need(git_blob_pin(entries[fn],b[name])==s["source_file_identities"][fn],"Source identity mismatch")
    li=license_record(b["readme_private.txt"])
    need(li==s["license_declarations"] and li["release_cc_by_nc_4_0_declared"],"License metadata mismatch")
    result=dict(status="step52b0d_seed_bench2plus_metadata_scout_complete_permission_and_independence_pending",
        script_sha256=own(),protocol_sha256=sha(enc(p)),parent_quarantine_manifest_sha256=pin,
        source_manifest_sha256=sourcepin,source_revision=REV,source_file_identities=s["source_file_identities"],
        license_declarations=li,source_license_manual_review_pending=True,
        new_network_requests_during_scout=0,images_verified_against_image_files=False,
        **stats(dec(b["annotations_private.json"])),**FLAGS)
    out=seal(root/OUT,{"summary.json":enc(result),"protocol.json":enc(p)})
    print(json.dumps({**result,"scout_manifest_sha256":out},indent=2))

def export(root,pin,local):
    need(local,"Require local noncommercial research confirmation")
    b=load_seal(root/OUT,pin,SCOUT_MEMBERS)
    s=dec(b["summary.json"])
    need(s["script_sha256"]==own() and dec(b["protocol.json"])==protocol()
         and all(s[k]==v for k,v in FLAGS.items()),"Scout scope changed")
    path=root/Path(str(OUT)+"_aggregate.zip")
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in {**b,"manifest.json":read(root/OUT/"manifest.json")}.items(): z.writestr(k,v)
    data=mem.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and set(z.namelist())==SCOUT_MEMBERS|{"manifest.json"},"Export validation failure")
    with path.open("xb") as f: f.write(data)
    print(json.dumps(dict(status="step52b0d_aggregate_export_complete",path=str(path.relative_to(root)),
                          archive_sha256=sha(data),scout_manifest_sha256=pin,model_calls=0),indent=2))

def self_test():
    def row(i,im,d,q=None):
        return dict(question_id=str(i),data_id=im,question_image_type=d,question_image_subtype="synthetic",
                    question=q or f"Question {i}?",choice_a="alpha",choice_b="beta",choice_c="gamma",
                    choice_d="delta",answer="A",data_type="Single Image")
    rows=[row(i,"i1","Charts") for i in range(4)]+[row(i,"i2","Maps") for i in range(4,8)]
    rows += [row(8,"i3","Web","Duplicate"),row(9,"i3","Web"," duplicate "),
             dict(row(10,"i3","Web"),choice_b="")]
    r=stats({"questions":rows})
    need(r["structurally_eligible"]["at_least_H"]["4"]==2 and r["valid_structural_native_four_choice_questions"]==8
         and r["question_rejections"]=={"duplicate_normalized_question":2,"missing_or_blank_native_choice":1},"Synthetic counts")
    shared=stats([row(0,"same","chart"),row(1,"same","map")])
    need(shared["question_rejections"]=={"cross_domain_image_identifier":2},"Cross-domain guard")
    b=b"synthetic";entry={"type":"file","size":len(b),"oid":hashlib.sha1(f"blob {len(b)}".encode()+b"\0"+b).hexdigest()}
    need(git_blob_pin(entry,b)["sha256"]==sha(b),"Git identity test")
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)/"seal";pin=seal(out,{"summary.json":enc(r),"protocol.json":enc(protocol())})
        load_seal(out,pin,SCOUT_MEMBERS);(out/"summary.json").write_bytes(b"tamper")
        try: load_seal(out,pin,SCOUT_MEMBERS)
        except ValueError: pass
        else: raise ValueError("Tamper not detected")
    print(json.dumps(dict(status="step52b0d_seed_bench2plus_metadata_self_test_passed",
        synthetic_H4_groups=2,native_choice_filter=True,duplicate_question_filter=True,
        cross_domain_identity_guard=True,git_blob_identity_guard=True,sealed_tamper_guard=True,
        real_source_opened=False,script_sha256=own(),**FLAGS),indent=2))

def main():
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
    for action in ("fetch","scout"):
        p=sub.add_parser(action);p.add_argument("--quarantine-manifest",required=True)
        p.add_argument("--confirm-metadata-only-source-scout",action="store_true")
        p.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if action=="fetch": p.add_argument("--authorize-metadata-requests",type=int,required=True)
        else: p.add_argument("--source-manifest",required=True)
    p=sub.add_parser("export");p.add_argument("--scout-manifest",required=True)
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    x=a.parse_args();root=Path.cwd()
    if x.action=="self-test": self_test()
    elif x.action=="fetch": fetch(root,x.quarantine_manifest,x.authorize_metadata_requests,x.confirm_metadata_only_source_scout,x.confirm_local_noncommercial_research)
    elif x.action=="scout": scout(root,x.quarantine_manifest,x.source_manifest,x.confirm_metadata_only_source_scout,x.confirm_local_noncommercial_research)
    else: export(root,x.scout_manifest,x.confirm_local_noncommercial_research)

if __name__=="__main__":
    try: main()
    except (ValueError,OSError,KeyError,TypeError,urllib.error.URLError) as e:
        # Never echo arbitrary annotation values or source content.
        sys.exit("SCOUT STOPPED: "+(str(e) if isinstance(e,ValueError) and not isinstance(e,json.JSONDecodeError) else type(e).__name__))
