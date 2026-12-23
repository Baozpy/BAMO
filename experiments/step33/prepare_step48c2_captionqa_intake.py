#!/usr/bin/env python3
"""Step48C.2: bounded CaptionQA source intake and private structural/media audit.

Academic, noncommercial local research only. No source redistribution, no
source edits, no model, judge, writer, native question or reference answer
column read. The 'prefetch' action verifies four pinned Parquets in the
Hub cache and inspects their footers only. The 'audit' action projects just
embedded image bytes and choice-list leaves. Choice strings ARE materialized
by Arrow for list lengths, but their text is not examined or exported.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

BASE=Path("results/step33")
SCOUT=Path("experiments/step33/scout_step48c1_captionqa_source.py")
SCOUT_SHA="1a529142db82d194f9da2ed6d72b87f4135718c53ca25ce9950bb4771546760f"
SOURCE_PIN="8d0fee92f98b02cb7002496501fa98299b4e32f948b9a0857fbbf7510c6eb59f"
DOC_PIN="cbc6f8422347d96c514d63f7fa5e68a0f4f148b9314de8e6340b1a0e53c48073"
LICENSE_SHA="94aea2ecefc0f67f94e54faf98662c0d4db2579923247f4da419bd995543fbd0"
README_SHA="e41cf86d679b40298da1880d04c482a38e825ef2d4062d5df7608735ce513f6f"
REV="fda115fd4056f7486e59b62a1244e93014bb14bf"
REPO="Borise/CaptionQA"
FILES={
 "natural":("data/natural-00000-of-00001.parquet",232752170,158),
 "document":("data/document-00000-of-00001.parquet",46404965,178),
 "ecommerce":("data/ecommerce-00000-of-00001.parquet",27965725,121),
 "embodiedai":("data/embodiedai-00000-of-00001.parquet",148297759,200)}
N_BYTES=455420619
FOOTER=BASE/"captionqa_step48c2_parquet_intake_v1"
OUT=BASE/"captionqa_step48c2_structure_media_audit_v1"
PREV=Path("experiments/step33/prepare_step47d_memeye_transfer_design.py")
PREV_SHA="8e69dc0e7b50b16991d3196a88092135ca6906fc8ff6d2a8876ad0a9cff4b5f8"
MEMEYE_PIN="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
SAFE_FIELDS=set("id domain images image_paths questions answer category choices question source bytes path list element item".split())
FLAGS=dict(model_calls=0,judge_calls=0,new_sketch_writes=0,
           question_text_values_decoded=0,answer_key_values_decoded=0,test_qa_read=0,
           prior_endpoint_values_read=0,original_results_changed=False,
           original_labels_changed=False,source_dataset_modified=False,
           raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
           new_split_locked=False,method_frozen_for_new_test=False,
           native_semantic_validity_verified=False,native_answer_keys_verified=False,
           complete_prior_exposure_certified=False,independent_human_gold=False,
           inference_authorized=False,evaluation_authorized=False,
           prospective_evidence=False,primary_evaluated=False,
           primary_positive_evidence=False,calibration_authorized=False,
           risk_guarantee_claimed=False,official_evaluator_reproduced=False,
           context_truncation_certified=False,runtime_fit_verified=False)


def need(x,msg):
    if not x: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def enc(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def own(): return sha(Path(__file__).read_bytes())
def module(p,pin,name):
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned dependency mismatch: "+str(p))
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
def source(root):
    m=module(root/SCOUT,SCOUT_SHA,"_captionqa_c1")
    m.parent_guard(root)
    a=m.read_seal(root/m.OUT,SOURCE_PIN,{"summary.json","repository_files.json","intake_protocol.json"})
    d=m.read_seal(root/m.DOC_OUT,DOC_PIN,{"README.md","LICENSE","summary.json"})
    s=json.loads(a["summary.json"]); inv=json.loads(a["repository_files.json"]); ds=json.loads(d["summary.json"])
    need(sha(d["LICENSE"])==LICENSE_SHA and sha(d["README.md"])==README_SHA,"Documentation digest")
    need(s["revision"]==inv["revision"]==ds["revision"]==REV and inv["repo_id"]==REPO
         and s["script_sha256"]==ds["script_sha256"]==SCOUT_SHA and
         ds["metadata_manifest_sha256"]==SOURCE_PIN and not s["prior_path_scout"]["path_signal"],
         "Source, documentation or prior-path gate mismatch")
    rows={r["path"]:r for r in inv["files"]}
    need(len(rows)==len(inv["files"]),"Duplicate file rows")
    files={}
    for k,(name,num,nrows) in FILES.items():
        e=rows[name]
        need(e["kind"]=="canonical_split_parquet_candidate" and e["size_bytes"]==num,"Pinned split metadata mismatch")
        files[k]=e
    need({r["path"] for r in inv["files"] if r["kind"]=="canonical_split_parquet_candidate"}==
         {x[0] for x in FILES.values()} and sum(x["size_bytes"] for x in files.values())==N_BYTES,
         "Canonical set mismatch")
    return m,files


def verify_payload(p,row):
    # Hash entire compressed payload, not individual QA values. Do not
    # rely on cache names or HF ETags alone.
    need(p.is_file(),"Missing cached Parquet")
    n=p.stat().st_size
    need(n==row["size_bytes"],"Payload size mismatch")
    h=hashlib.sha256()
    oid=row["git_blob_id"]; lf=row["lfs_sha256"]
    need((isinstance(lf,str) and re.fullmatch("[0-9a-f]{64}",lf)) or
         (lf is None and isinstance(oid,str) and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}",oid)),"Missing verified content identity")
    g=hashlib.sha1() if len(oid)==40 else hashlib.sha256()
    g.update(f"blob {n}".encode()+b"\x00")
    seen=0
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            seen+=len(b);h.update(b)
            if lf is None:g.update(b)
    digest=h.hexdigest()
    need(seen==n and (digest==lf if lf is not None else g.hexdigest()==oid),"Payload digest mismatch")
    return dict(size_bytes=n,sha256=digest,integrity_mode="lfs_sha256" if lf else "git_blob")


def arrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for the real nested Parquet self-test and audit; install it in bamo-real first.") from exc
    return pa,pq


def safe_name(s):
    return s if s in SAFE_FIELDS else "<name_sha256:"+sha(s.encode())+">"


def list_type(pa,t):
    return pa.types.is_list(t) or pa.types.is_large_list(t)


def text_type(pa,t):
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def byte_type(pa,t):
    return pa.types.is_binary(t) or pa.types.is_large_binary(t)


def footer(p):
    pa,pq=arrow()
    # Only footer schema and row / row-group counts; deliberately do
    # not access column statistics, key_value_metadata contents or data pages.
    with pq.ParquetFile(p) as f:
        sc=f.schema_arrow
        paths=[f.schema.column(i).path for i in range(len(f.schema))]
        leaves=[".".join(safe_name(x) for x in v.split(".")) for v in paths]
        result=dict(rows=f.metadata.num_rows,row_groups=f.metadata.num_row_groups,
                    top_level_names=[safe_name(x) for x in sc.names],
                    leaf_paths=leaves,projection_compatible=False)
        try:
            need(len(sc.names)==len(set(sc.names)) and set(sc.names)=={"id","images","questions","domain","image_paths"},"Top-level schema mismatch")
            for name in ("id","domain"):
                need(text_type(pa,sc.field(name).type),"Expected text field")
            pt=sc.field("image_paths").type
            need(list_type(pa,pt) and text_type(pa,pt.value_type),"Expected image path list")
            it,qt=sc.field("images").type,sc.field("questions").type
            need(list_type(pa,it) and list_type(pa,qt),"Expected nested image/question lists")
            im,qu=it.value_type,qt.value_type
            need(pa.types.is_struct(im) and set(x.name for x in im)=={"bytes","path"} and len(im)==2,"Unexpected image struct")
            need(byte_type(pa,im.field("bytes").type) and text_type(pa,im.field("path").type),"Unexpected image leaf type")
            need(pa.types.is_struct(qu) and set(x.name for x in qu)=={"answer","category","choices","question","source"} and len(qu)==5,"Unexpected question struct")
            for name in ("answer","question","source"):
                need(text_type(pa,qu.field(name).type),"Unexpected question leaf type")
            for name in ("choices","category"):
                t=qu.field(name).type
                need(list_type(pa,t) and text_type(pa,t.value_type),"Unexpected list leaf type")
            ql=[x for x in paths if re.fullmatch(r"questions\.list\.(element|item)\.choices\.list\.(element|item)",x)]
            il=[x for x in paths if re.fullmatch(r"images\.list\.(element|item)\.bytes",x)]
            need(len(ql)==len(il)==1,"Exact nested projection leaves not found")
            need(not any(x!=y and x.startswith(y+".") for y in ql+il for x in paths),"Projection leaf is a prefix")
            result.update(projection_compatible=True,projected_choice_leaf=ql[0],projected_image_leaf=il[0])
        except (ValueError,KeyError,IndexError) as exc:
            result["projection_incompatibility_type"]=type(exc).__name__
            result["projection_incompatibility_reason"]=str(exc)
    return result


def prefetch(root,count,cap,confirm):
    need(count==4 and cap==N_BYTES and confirm,"Exact four-file/byte authorization and local noncommercial research confirmation required")
    need(os.environ.get("HF_HUB_OFFLINE")=="0","Set HF_HUB_OFFLINE=0")
    m,files=source(root);m.empty_out(root/FOOTER)
    pa,_=arrow()
    from huggingface_hub import hf_hub_download
    private={};per={};total=0
    for domain in FILES:
        e=files[domain]
        p=Path(hf_hub_download(repo_id=REPO,repo_type="dataset",filename=e["path"],
                 revision=REV,token=False,endpoint="https://huggingface.co",force_download=False)).resolve()
        info=verify_payload(p,e);total+=info["size_bytes"]
        need(total<=cap,"Authorized verified byte cap exceeded")
        f=footer(p)
        private[domain]=dict(cache_path=str(p),source_path=e["path"],**info)
        per[domain]=dict(size_bytes=info["size_bytes"],integrity_mode=info["integrity_mode"],**f,
                         published_card_rows=FILES[domain][2],row_count_matches_card=f["rows"]==FILES[domain][2])
        print(json.dumps(dict(phase="prefetch_and_footer",domain=domain,verified_bytes=total,
                   rows=f["rows"],projection_compatible=f["projection_compatible"],model_calls=0)),flush=True)
    need(total==cap and len(private)==4,"Incomplete payload scope")
    compatible=all(x["projection_compatible"] and x["row_count_matches_card"] for x in per.values())
    result=dict(status="step48c2_captionqa_parquet_intake_complete_structure_audit_pending" if compatible else
                "step48c2_captionqa_parquet_intake_complete_schema_review_required",
                source_revision=REV,source_manifest_sha256=SOURCE_PIN,documentation_manifest_sha256=DOC_PIN,
                pinned_license_sha256=LICENSE_SHA,script_sha256=own(),noncommercial_local_research_confirmed=True,
                file_retrieval_invocations=4,verified_payload_bytes=total,
                dataset_payload_files_acquired=4,network_transfer_bytes_measured=False,
                payload_cache_only=True,source_payloads_redistributed=False,
                pyarrow_version=pa.__version__,by_domain=per,source_rows=sum(x["rows"] for x in per.values()),
                footer_schema_projection_compatible=compatible,parquet_data_pages_decoded=False,
                footer_may_contain_statistics_not_accessed=True,option_text_arrow_slots_materialized=0,
                image_pixels_decoded=0,exact_overlap_checked=False,structural_capacity_verified=False,**FLAGS)
    h=m.seal(root/FOOTER,{"summary.json":enc(result),"cached_payloads_private.json":enc(private)})
    return dict(result,intake_manifest_sha256=h)


def projected_rows(p,meta):
    pa,pq=arrow()
    need(meta["projection_compatible"],"Incompatible footer")
    # Exact full leaves validated against footer; never project a parent
    # prefix like 'questions' or use read_table with all columns.
    cols=[meta["projected_choice_leaf"],meta["projected_image_leaf"]]
    with pq.ParquetFile(p) as f:
        for batch in f.iter_batches(batch_size=8,columns=cols,use_threads=False,use_pandas_metadata=False):
            need(set(batch.schema.names)=={"questions","images"} and len(batch.schema.names)==2,"Unexpected projected columns")
            q=batch.column(batch.schema.get_field_index("questions"))
            im=batch.column(batch.schema.get_field_index("images"))
            for a,k in ((q,"choices"),(im,"bytes")):
                need(list_type(pa,a.type) and pa.types.is_struct(a.type.value_type)
                     and [x.name for x in a.type.value_type]==[k],"Unexpected nested projection; stop")
            for i in range(batch.num_rows):
                qs=q[i];images=im[i];native_n=None;four=[];nslots=0
                if qs.is_valid:
                    v=qs.values
                    native_n=len(v)
                    choices=v.field("choices")
                    for j in range(native_n):
                        ch=choices[j]
                        if ch.is_valid:
                            # Arrow has materialized the underlying choice strings.
                            # Never call as_py() on these strings or inspect contents.
                            arr=ch.values;nslots+=len(arr)
                            if v[j].is_valid and len(arr)==4 and arr.null_count==0:
                                four.append(j)
                num_images=len(images.values) if images.is_valid else None
                b=None
                if num_images==1 and four and images.values[0].is_valid:
                    scalar=images.values.field("bytes")[0]
                    if scalar.is_valid:b=scalar.as_py()
                yield dict(native_question_count=native_n,image_count=num_images,
                           structurally_four_choice_indices=four,option_string_slots_materialized=nslots),b


def known_prior(root):
    d=module(root/PREV,PREV_SHA,"_captionqa_c2_prior")
    mp=module(root/d.PARENT,d.B_SCRIPT,"_captionqa_c2_memeye_schema")
    r=module(root/d.RENDER,d.RENDER_PIN,"_captionqa_c2_renderer")
    hashes=d.prior(root,mp)
    mg,mt=d.reader(root,d.MEDIA,MEMEYE_PIN,mp)
    old=mp.read_json(mg("media_fingerprints_private.json"))
    ms=mp.read_json(mg("summary.json"))
    need(len(old)==81 and ms["target_files"]==81,"MemEye target fingerprint count")
    for v in old.values():
        for kind,key in (("raw","raw_sha256"),("rgb","rgb_sha256"),("M","M_sha256")):
            if key in v:
                need(isinstance(v[key],str) and re.fullmatch("[0-9a-f]{64}",v[key]),"Prior hash format")
                hashes[kind].add(v[key])
    import PIL
    need(PIL.__version__==hashes["pillow_version"]==ms["pillow_version"],"Pillow version drift relative to prior renderer")
    return d,r,hashes,dict(pillow_version=PIL.__version__,
        prior_sources={**{k:pin for k,(_,pin) in d.OLD.items()},"memeye_target_media":MEMEYE_PIN},
        prior_unique_hashes={k:len(hashes[k]) for k in ("raw","rgb","M")})


def groups(rows):
    # Connect every fingerprinted candidate (including prior hits), so a
    # transitive exact collision with any prior-hit row blocks its component.
    n=len(rows);parent=list(range(n));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    ids=[]
    for i,x in enumerate(rows):
        if "M_sha256" not in x: continue
        ids.append(i)
        for k in ("raw_sha256","rgb_sha256","M_sha256"):
            tag=(k,x[k])
            if tag in seen:union(i,seen[tag])
            else:seen[tag]=i
    g=defaultdict(list)
    for i in ids:g[find(i)].append(i)
    out=[]
    for v in sorted(g.values(),key=lambda ids:ids[0]):
        prior_hit=any(rows[i]["prior_overlap_keys"] for i in v)
        status="known_prior_overlap_component" if prior_hit else "eligible_structural_component"
        # Stable component ID from row identity, no content or answer value.
        ident=sha(enc([[rows[i]["domain"],rows[i]["row_index_zero_based"]] for i in v]))
        for i in v: rows[i].update(component_sha256=ident,status=status)
        out.append(dict(component_sha256=ident,status=status,row_count=len(v),
                        domains=sorted({rows[i]["domain"] for i in v})))
    return out


def audit(root,pin,confirm,auth_rows):
    need(confirm and auth_rows==657,"Confirm local academic research and authorize projection of all 657 expected source rows")
    need(os.environ.get("HF_HUB_OFFLINE")=="1","Set HF_HUB_OFFLINE=1")
    m,files=source(root);m.empty_out(root/OUT)
    raw=m.read_seal(root/FOOTER,pin,{"summary.json","cached_payloads_private.json"})
    s=json.loads(raw["summary.json"]);private=json.loads(raw["cached_payloads_private.json"])
    need(s["script_sha256"]==own() and s["source_revision"]==REV and
         s["source_manifest_sha256"]==SOURCE_PIN and s["documentation_manifest_sha256"]==DOC_PIN and
         s["footer_schema_projection_compatible"] and s["source_rows"]==auth_rows and set(private)==set(FILES),
         "Intake identity or schema/row-count gate not met")
    pa,_=arrow();need(pa.__version__==s["pyarrow_version"],"PyArrow version drift")
    d,r,prior,provenance=known_prior(root)
    from PIL import Image
    rows=[];counts={};image_attempts=0;slots=0
    for domain in FILES:
        e=private[domain]
        p=Path(e["cache_path"])
        need(p.is_absolute() and e["source_path"]==files[domain]["path"],"Cached identity mismatch")
        verified=verify_payload(p,files[domain])
        need(all(e[k]==v for k,v in verified.items()),"Intake cache changed")
        f=footer(p)
        need(all(s["by_domain"][domain].get(k)==v for k,v in f.items()),"Footer replay mismatch")
        c=Counter();n=0
        for idx,(shape,b) in enumerate(projected_rows(p,f)):
            n+=1;slots+=shape["option_string_slots_materialized"]
            x=dict(domain=domain,row_index_zero_based=idx,**shape)
            c["rows"]+=1;c["question_slots"]+=shape["native_question_count"] or 0
            c["structurally_four_choice_questions"]+=len(shape["structurally_four_choice_indices"])
            c["option_slots_materialized"]+=shape["option_string_slots_materialized"]
            if shape["image_count"]==1:c["single_image_rows"]+=1
            if shape["image_count"]!=1:
                x["status"]="not_single_image"
            elif not shape["structurally_four_choice_indices"]:
                x["status"]="no_structural_four_choice_question"
            elif not b:
                x["status"]="missing_embedded_image_bytes"
            else:
                image_attempts+=1
                try:
                    fp,_=d.fp(b,r)
                    x.update(fp,prior_overlap_keys=[k for k,h in (("raw",fp["raw_sha256"]),("rgb",fp["rgb_sha256"]),("M",fp["M_sha256"])) if h in prior[k]],
                             status="fingerprinted_pending_group")
                except (ValueError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
                    x.update(status="decode_or_render_failed",error_type=type(exc).__name__)
            rows.append(x)
        need(n==f["rows"],"Projection row count mismatch")
        counts[domain]=dict(c)
        print(json.dumps(dict(phase="structural_projection_and_image_fingerprints",domain=domain,**dict(c),model_calls=0)),flush=True)
    need(len(rows)==auth_rows,"Exact source-row coverage")
    components=groups(rows)
    for domain in FILES:
        counts[domain]["row_dispositions"]=dict(Counter(x["status"] for x in rows if x["domain"]==domain))
    eligible=[g for g in components if g["status"]=="eligible_structural_component"]
    result=dict(status="step48c2_captionqa_structure_media_audit_complete_no_inference",
                source_revision=REV,source_manifest_sha256=SOURCE_PIN,documentation_manifest_sha256=DOC_PIN,
                intake_manifest_sha256=pin,script_sha256=own(),source_rows=len(rows),
                pyarrow_version=pa.__version__,**provenance,
                dataset_payload_file_retrievals=0,network_downloads=0,by_domain=counts,
                logical_option_slots_materialized=slots,option_text_semantically_examined=False,
                question_and_answer_columns_projected=False,exact_nested_projection_verified=True,
                projection_contract="Only choices list leaves and embedded image byte leaves; Arrow materializes choice strings to measure cardinality/nulls, but code never inspects their text; reported count is logical list slots, not physical decoder operations.",
                structural_candidate_definition="One embedded image and at least one non-null native choice list of length 4 without null slot; substantive distinctness and key validity remain pending.",
                image_decode_attempts=image_attempts,fingerprinted_candidate_rows=sum("M_sha256" in x for x in rows),
                prior_hash_component_overlap_checked=True,
                exact_overlap_scope="Previously sealed known raw/RGB and M payload hashes plus MemEye target images, on structural single-image candidates only; not semantic independence, training exposure or complete prior exposure.",
                row_dispositions=dict(Counter(x["status"] for x in rows)),
                within_source_exact_image_components=len(components),
                eligible_structural_image_components=len(eligible),
                duplicate_candidate_components=sum(g["row_count"]>1 for g in components),
                prior_overlap_components=sum(g["status"]=="known_prior_overlap_component" for g in components),
                cross_domain_components=sum(len(g["domains"])>1 for g in components),
                eligible_structural_questions=sum(len(x["structurally_four_choice_indices"]) for x in rows if x["status"]=="eligible_structural_component"),
                suggested_minimum_80_structural_component_gate_met=len(eligible)>=80,
                final_semantic_capacity_verified=False,structural_capacity_verified=True,
                no_row_or_question_selected_yet=True,**FLAGS)
    h=m.seal(root/OUT,{"summary.json":enc(result),"structural_rows_private.json":enc(rows),"image_components_private.json":enc(components)})
    return dict(result,audit_manifest_sha256=h)


def reject(fn):
    try: fn()
    except ValueError:return
    raise AssertionError("Expected rejection")


def coretest():
    with TemporaryDirectory() as td:
        p=Path(td)/"f";b=b"synthetic parquet bytes";p.write_bytes(b)
        row=dict(size_bytes=len(b),git_blob_id="a"*40,lfs_sha256=sha(b))
        need(verify_payload(p,row)["sha256"]==sha(b),"LFS check")
        reject(lambda:verify_payload(p,dict(row,lfs_sha256="f"*64)))
        reject(lambda:verify_payload(p,dict(row,size_bytes=1)))
        row.update(lfs_sha256=None,git_blob_id=hashlib.sha1(f"blob {len(b)}".encode()+b"\x00"+b).hexdigest())
        need(verify_payload(p,row)["integrity_mode"]=="git_blob","Git check")
    rows=[]
    for i,keys in enumerate([("a","b","c"),("d","b","e"),("f","g","e"),("h","i","j")]):
        rows.append(dict(domain="natural",row_index_zero_based=i,raw_sha256=keys[0],
            rgb_sha256=keys[1],M_sha256=keys[2],prior_overlap_keys=["raw"] if i==0 else []))
    g=groups(rows)
    need(len(g)==2 and g[0]["row_count"]==3 and g[0]["status"]=="known_prior_overlap_component"
         and g[1]["status"]=="eligible_structural_component","Transitive grouping")
    return dict(status="step48c2_core_self_test_passed",payload_digest_guards=True,
                transitive_duplicate_and_overlap_guard=True,parquet_projection_test_run=False,model_calls=0)


def selftest():
    result=coretest()
    pa,pq=arrow()
    t=pa.schema([
        ("id",pa.string()),("images",pa.list_(pa.struct([("bytes",pa.binary()),("path",pa.string())]))),
        ("questions",pa.list_(pa.struct([("answer",pa.string()),("category",pa.list_(pa.string())),
          ("choices",pa.list_(pa.string())),("question",pa.string()),("source",pa.string())]))),
        ("domain",pa.string()),("image_paths",pa.list_(pa.string()))])
    def q(cs):
        return dict(answer="SYNTHETIC SECRET KEY",category=["synthetic"],choices=cs,
                    question="SYNTHETIC SECRET QUESTION",source="synthetic")
    def img(b):return dict(bytes=b,path="synthetic")
    data=[
        dict(id="1",images=[img(b"fake")],questions=[q(["a","b","c","d"]),q(["a","b"])],domain="natural",image_paths=["unused"]),
        dict(id="2",images=[img(b"fake"),img(b"other")],questions=[q(["a","b","c","d"])],domain="natural",image_paths=["unused","unused"]),
        dict(id="3",images=[img(b"fake")],questions=[q(["a","b",None,"d"])],domain="natural",image_paths=["unused"]),
        dict(id="4",images=None,questions=None,domain="natural",image_paths=None)]
    with TemporaryDirectory() as td:
        p=Path(td)/"shape.parquet"
        pq.write_table(pa.Table.from_pylist(data,schema=t),p,row_group_size=2)
        m=footer(p);need(m["projection_compatible"] and m["rows"]==4,"Synthetic footer")
        rows=list(projected_rows(p,m))
        need(rows[0][0]["structurally_four_choice_indices"]==[0] and rows[0][1]==b"fake"
             and rows[1][0]["image_count"]==2 and rows[1][1] is None
             and rows[2][0]["structurally_four_choice_indices"]==[] and rows[3][0]["image_count"] is None
             and sum(x[0]["option_string_slots_materialized"] for x in rows)==14,"Synthetic projection")
        need("SYNTHETIC SECRET" not in json.dumps([x[0] for x in rows]),"No synthetic semantic leak")
    return dict(result,status="step48c2_captionqa_intake_self_test_passed",
                parquet_projection_test_run=True,synthetic_rows=4,pyarrow_version=pa.__version__,
                model_calls=0,network_downloads=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("core-test","self-test","prefetch","audit"))
    p.add_argument("--authorize-parquet-files",type=int,default=0)
    p.add_argument("--authorize-parquet-bytes",type=int,default=0)
    p.add_argument("--authorize-structural-rows",type=int,default=0)
    p.add_argument("--intake-manifest")
    p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    a=p.parse_args();root=Path.cwd().resolve()
    if a.action in ("core-test","self-test"):
        need(not any((a.authorize_parquet_files,a.authorize_parquet_bytes,a.authorize_structural_rows,a.intake_manifest,a.confirm_local_noncommercial_research)),"No authorization in test")
        r=coretest() if a.action=="core-test" else selftest()
    elif a.action=="prefetch":
        need(not a.intake_manifest and a.authorize_structural_rows==0,"Separate prefetch authorization")
        selftest()  # Require real local nested projection fixture before any retrieval.
        r=prefetch(root,a.authorize_parquet_files,a.authorize_parquet_bytes,a.confirm_local_noncommercial_research)
    else:
        need(a.authorize_parquet_files==a.authorize_parquet_bytes==0 and bool(a.intake_manifest),"Separate offline audit authorization")
        selftest()  # Re-verify the local Arrow projection adapter before real column access.
        r=audit(root,a.intake_manifest,a.confirm_local_noncommercial_research,a.authorize_structural_rows)
    print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
