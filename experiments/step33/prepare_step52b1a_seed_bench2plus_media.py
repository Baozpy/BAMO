#!/usr/bin/env python3
"""Step52B.1A: one pinned SEED media archive, local integrity/overlap screen.
All 554 annotated image IDs are considered before any endpoint outcome.
No QA/image export, source rewrite, labels, model call, sample selection or split.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import warnings
import zipfile

BASE=Path("results/step33")
SCOUT_SCRIPT=Path("experiments/step33/scout_step52b0d_seed_bench2plus_metadata.py")
SCOUT_SHA="43bc5b3dc85538255993512f2cd8fab2b2441826a0b5dc2f17dc2409b871f1df"
SCOUT_PIN="b1ba1e48bd3e89ca4d677ab86467563b0c827d8bfdb5a65d2016a40d2f55631b"
SOURCE_PIN="e20dcae2461d845b319f7d7116dc4fef3431655de726c25ac2f117535ef181f7"
PARENT_PIN="010d1bb4885cfe1c66d96e52a95245381658d025c45a7fcbad0209296340538b"
MEDIA="text_rich.zip"
MEDIA_SHA="a536b33da4f9b027c8aaaa2ab82499b036c7fee3f5165f00d818dcf4d5b75c2e"
MEDIA_MAX=256*1024**2
RENDER=Path("experiments/step31/prepare_step31_context_plan_v3.py")
RENDER_SHA="00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594"
FP_SCRIPT=Path("experiments/step33/prepare_step47d_memeye_transfer_design.py")
FP_SHA="8e69dc0e7b50b16991d3196a88092135ca6906fc8ff6d2a8876ad0a9cff4b5f8"
INTAKE=BASE/"seed_bench2plus_step52b1a_media_intake_v1"
OUT=BASE/"seed_bench2plus_step52b1a_media_screen_v1"
INTAKE_MEMBERS={"summary.json","protocol.json","cache_receipt_private.json"}
OUT_MEMBERS={"summary.json","protocol.json","image_dispositions_private.json","near_pairs_private.json"}
QUARANTINE_MEMBERS={"summary.json","protocol.json","hash_index_private.json","captionqa_components_private.json"}
DOMAINS=("chart","map","web")
KINDS=("raw","rgb","M")
FP={k:k+"_sha256" for k in KINDS}
H4={"chart":159,"map":149,"web":128}
MAX_MEMBER=32*1024**2
MAX_TOTAL=1024**3
MAX_PIXELS=20_000_000
NEAR_DISTANCE=4
FLAGS=dict(model_calls=0,judge_calls=0,endpoint_model_calls=0,new_sketch_writes=0,
    raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
    sample_identifiers_exported=False,source_dataset_modified=False,original_results_changed=False,
    source_data_selected=False,samples_locked=0,samples_assigned_to_splits=0,
    historical_independence_certified=False,complete_prior_exposure_certified=False,
    cross_history_near_duplicate_checked=False,pretraining_exposure_certified=False,
    independent_human_gold=False,source_license_certified=False,
    large_sample_collection_authorized=False,endpoint_inference_authorized=False,
    calibration_authorized=False,evaluation_authorized=False,prospective_evidence=False,
    primary_evaluated=False,risk_guarantee_claimed=False)

def need(x,msg):
    if not x: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def enc(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def own(): return sha(Path(__file__).read_bytes())
def loadmod(root,p,pin,name):
    p=root/p;need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned script mismatch: "+p.name)
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def protocol():
    return dict(stage="Step52B.1A",scout_manifest_sha256=SCOUT_PIN,source_manifest_sha256=SOURCE_PIN,
        quarantine_manifest_sha256=PARENT_PIN,scout_script_sha256=SCOUT_SHA,
        archive_file=MEDIA,archive_sha256=MEDIA_SHA,max_authorized_file_bytes=MEDIA_MAX,
        renderer_sha256=RENDER_SHA,fingerprint_script_sha256=FP_SHA,
        license_scope="Local noncommercial study only, user reviews the official source card, no redistribution. Image-level rights and additional terms still pending.",
        grouping="Exact native data_id or one text_rich/ prefix addition/removal against safe archive paths; no basename/fuzzy matching; one member per ID.",
        exact_screen="Same raw/RGBv1/M namespaces as quarantine; union exact image collisions transitively within source, flag all components intersecting known historical hashes. Exclude all within-source multi-ID exact components conservatively; no representative selected.",
        near_screen="Within-source grayscale horizontal dHash 64-bit, 9x8 LANCZOS, <=4 bit Hamming distance, distinct exact components only. Flags are review candidates; conservative flag-free capacity reported as sensitivity, not semantic or historical near-duplicate certification.",
        max_member_bytes=MAX_MEMBER,max_total_annotated_uncompressed_bytes=MAX_TOTAL,max_image_pixels=MAX_PIXELS,
        no_QA_semantic_review=True,**FLAGS)

def upstream(root):
    m=loadmod(root,SCOUT_SCRIPT,SCOUT_SHA,"_seed52b1a_scout")
    m.parent_guard(root,PARENT_PIN)
    a=m.load_seal(root/m.OUT,SCOUT_PIN,m.SCOUT_MEMBERS);s=m.dec(a["summary.json"])
    need(s["script_sha256"]==SCOUT_SHA and s["source_manifest_sha256"]==SOURCE_PIN
         and s["valid_structural_native_four_choice_questions"]==2271 and s["native_nonblank_image_identifiers"]==554
         and s["structurally_eligible"]["at_least_H"]["4"]==436
         and {d:s["by_domain"][d]["structural_groups"]["at_least_H"]["4"] for d in DOMAINS}==H4,
         "Unexpected source scout summary")
    b=m.load_seal(root/m.SOURCE,SOURCE_PIN,m.SOURCE_MEMBERS);ss=m.dec(b["summary.json"])
    need(ss["script_sha256"]==SCOUT_SHA and ss["source_revision"]==m.REV
         and m.dec(b["protocol.json"])==m.protocol() and m.dec(a["protocol.json"])==m.protocol(),
         "Source pin/protocol mismatch")
    tree=m.tree_entries(b["tree_private.json"])
    for fn,key in ((m.QA,"annotations_private.json"),(m.README,"readme_private.txt")):
        need(m.git_blob_pin(tree[fn],b[key])==s["source_file_identities"][fn]==ss["source_file_identities"][fn],
             "Pinned source identity mismatch")
    need(m.license_record(b["readme_private.txt"])==s["license_declarations"],"License declaration mismatch")
    e=tree[MEDIA];lfs=e.get("lfs")
    need(e["type"]=="file" and isinstance(lfs,dict) and type(e["size"]) is int and
         0<e["size"]<=MEDIA_MAX and lfs.get("size")==e["size"]
         and str(lfs.get("oid","")).removeprefix("sha256:")==MEDIA_SHA,
         "Official media archive identity differs from observed public LFS SHA256")
    return m,s,b,e["size"]

def plan(root):
    m,s,_,n=upstream(root)
    print(json.dumps(dict(status="step52b1a_seed_media_plan_complete",script_sha256=own(),
        source_revision=m.REV,archive_file=MEDIA,archive_bytes=n,archive_sha256=MEDIA_SHA,
        official_card=f"https://huggingface.co/datasets/{m.REPO}/blob/{m.REV}/README.md",
        native_image_identifiers=554,H4_candidates_before_media_checks=436,
        license_declarations=s["license_declarations"],media_authorization_required_files=1,
        media_authorization_required_bytes=n,network_requests=0,**FLAGS),indent=2))

def file_identity(p,n):
    need(p.is_file() and p.stat().st_size==n,"Archive file size missing/mismatch")
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""): h.update(b)
    need(h.hexdigest()==MEDIA_SHA,"Archive SHA256 mismatch")
    return {"bytes":n,"sha256":MEDIA_SHA}

def fetch(root,nfiles,nbytes,confirm,reviewed):
    m,_,_,n=upstream(root)
    need(confirm and reviewed and nfiles==1 and nbytes==n and os.environ.get("HF_HUB_OFFLINE")=="0",
         "Require exact one-file/byte authorization, explicit source-card review and local noncommercial confirmation")
    need(not (root/INTAKE).exists(),"Intake already sealed")
    from huggingface_hub import hf_hub_download
    p=Path(hf_hub_download(repo_id=m.REPO,repo_type="dataset",filename=MEDIA,revision=m.REV,
                           token=False,force_download=False,endpoint="https://huggingface.co")).resolve()
    ident=file_identity(p,n)
    pcol=protocol()
    s=dict(status="step52b1a_seed_media_archive_verified_screen_pending",script_sha256=own(),
           protocol_sha256=sha(enc(pcol)),archive_identity=ident,logical_media_files_authorized=1,
           authorized_verified_archive_bytes=n,network_request_count_certified=False,
           network_wire_bytes_certified=False,actual_media_screen_pending=True,**FLAGS)
    pin=m.seal(root/INTAKE,{"summary.json":enc(s),"protocol.json":enc(pcol),
                          "cache_receipt_private.json":enc({"cache_path":str(p),**ident})})
    print(json.dumps({**s,"intake_manifest_sha256":pin},indent=2))

def path_ok(s):
    p=PurePosixPath(s)
    return bool(s) and p.as_posix()==s and not p.is_absolute() and ".." not in p.parts and "\\" not in s and ":" not in s

def archive_images(z):
    files={}
    for info in z.infolist():
        name=info.filename.rstrip("/")
        need(path_ok(name),"Unsafe ZIP member name")
        if info.is_dir(): continue
        need(not stat.S_ISLNK(info.external_attr>>16) and not (info.flag_bits&1),"Symlink or encrypted ZIP member")
        need(name not in files,"Duplicate ZIP member name")
        files[name]=info
    images={k:v for k,v in files.items() if PurePosixPath(k).suffix.casefold() in
            {".png",".jpg",".jpeg",".webp",".bmp",".gif",".tif",".tiff"} and
            not any(x.startswith("._") or x=="__MACOSX" for x in PurePosixPath(k).parts)}
    return files,images

def bind(groups,images):
    matched={};bad={}
    for im in groups:
        if not path_ok(im):
            bad[im]="unsafe_or_noncanonical_native_id";continue
        alt=im[len("text_rich/"):] if im.startswith("text_rich/") else "text_rich/"+im
        hits={k for k in (im,alt) if k in images}
        if len(hits)!=1: bad[im]="missing_archive_member" if not hits else "ambiguous_archive_member"
        else: matched[im]=next(iter(hits))
    inverse=defaultdict(list)
    for im,p in matched.items(): inverse[p].append(im)
    for ids in inverse.values():
        if len(ids)>1:
            for im in ids:
                bad[im]="multiple_image_ids_same_member";del matched[im]
    return matched,bad

def groups_from_annotation(m,s,b):
    doc=m.dec(b);full=m.stats(doc)
    need(all(s[k]==v for k,v in full.items()),"Structural metadata replay mismatch")
    rows=doc["questions"] if isinstance(doc,dict) else doc
    gr=defaultdict(list)
    for r in rows:
        need(isinstance(r.get("data_id"),str) and bool(r["data_id"].strip()),"Unexpected image reference")
        gr[r["data_id"]].append(r)
    groups={}
    for im,rs in gr.items():
        local=m.stats(rs);ds={m.category(r["question_image_type"]) for r in rs}
        need(len(ds)==1 and next(iter(ds)) in DOMAINS,"Cross-domain group")
        groups[im]={"domain":next(iter(ds)),"native_questions":len(rs),
                    "structural_questions":local["valid_structural_native_four_choice_questions"]}
    need(len(groups)==554 and sum(r["structural_questions"] for r in groups.values())==2271
         and dict(Counter(r["domain"] for r in groups.values() if r["structural_questions"]>=4))==H4,
         "Image-level eligibility replay mismatch")
    return groups

def dhash(raw):
    from PIL import Image,ImageOps
    with warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as im:
            need(getattr(im,"n_frames",1)==1 and im.width*im.height<=MAX_PIXELS,"Unsupported image shape")
            small=ImageOps.exif_transpose(im).convert("L").resize((9,8),Image.Resampling.LANCZOS)
            vals=list(small.getdata())
            h=0
            for y in range(8):
                for x in range(8): h=(h<<1)|int(vals[y*9+x]>vals[y*9+x+1])
            return f"{h:016x}"

def screen(records,prior):
    valid={i:r for i,r in records.items() if r.get("fingerprints") is not None}
    parent={i:i for i in valid}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    seen={}
    for im,r in sorted(valid.items()):
        hashes=r["fingerprints"]
        r["historical_hit_namespaces"]=[k for k in KINDS if hashes[FP[k]] in prior[k]]
        for k in KINDS:
            tag=(k,hashes[FP[k]])
            if tag in seen: union(im,seen[tag])
            else: seen[tag]=im
    components=defaultdict(list)
    for i in valid: components[find(i)].append(i)
    for g in components.values():
        hit=any(valid[i]["historical_hit_namespaces"] for i in g)
        for i in g:
            r=valid[i]
            r["exact_component_sha256"]=sha(enc(sorted(g)))
            r["exact_component_ids"]=len(g)
            r["historical_component_overlap"]=hit
            r["disposition"]="known_historical_exact_overlap" if hit else ("within_source_exact_multi_id" if len(g)>1 else "exact_screen_singleton")
    near=[];flag=set();ids=sorted(valid)
    for pos,a in enumerate(ids):
        for b in ids[pos+1:]:
            if find(a)==find(b): continue
            d=(int(valid[a]["dhash64"],16)^int(valid[b]["dhash64"],16)).bit_count()
            if d<=NEAR_DISTANCE:
                near.append({"image_id_a":a,"image_id_b":b,"hamming_distance":d});flag.update((a,b))
    for i in valid: valid[i]["within_source_near_flag"]=i in flag
    return near,components

def summarize(records,near,components):
    def scope(rows):
        good=[r for r in rows if r["structural_questions"]>=4]
        single=[r for r in good if r["disposition"]=="exact_screen_singleton"]
        return dict(annotated_image_ids=len(rows),structural_H4_candidates=len(good),
                    H4_exact_screen_singletons=len(single),
                    H4_exact_screen_singletons_without_within_source_dhash_flag=sum(not r["within_source_near_flag"] for r in single),
                    dispositions=dict(Counter(r["disposition"] for r in rows)),
                    H4_dispositions=dict(Counter(r["disposition"] for r in good)))
    return dict(overall=scope(list(records.values())),by_domain={d:scope([r for r in records.values() if r["domain"]==d]) for d in DOMAINS},
                within_source_exact_components=len(components),within_source_multi_id_exact_components=sum(len(v)>1 for v in components.values()),
                within_source_dhash_flagged_pairs=len(near),within_source_dhash_flagged_ids=len({p[k] for p in near for k in ("image_id_a","image_id_b")}),
                within_source_near_duplicate_is_diagnostic_only=True)

def audit(root,pin,confirm):
    m,s,b,n=upstream(root)
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Require offline local research confirmation")
    need(not (root/OUT).exists(),"Media audit already sealed")
    a=m.load_seal(root/INTAKE,pin,INTAKE_MEMBERS);si=m.dec(a["summary.json"]);crec=m.dec(a["cache_receipt_private.json"])
    need(si["script_sha256"]==own() and si["protocol_sha256"]==sha(enc(protocol())) and m.dec(a["protocol.json"])==protocol(),
         "Intake protocol mismatch")
    p=Path(crec["cache_path"]);ident=file_identity(p,n)
    need(ident==si["archive_identity"]=={k:crec[k] for k in ("bytes","sha256")},"Intake archive receipt mismatch")
    q=m.load_seal(root/m.PARENT,PARENT_PIN,QUARANTINE_MEMBERS);ix=m.dec(q["hash_index_private.json"])
    prior={k:set(ix[k]) for k in KINDS}
    need({k:len(prior[k]) for k in KINDS}=={"raw":16139,"rgb":16052,"M":2539},"Historical index mismatch")
    import PIL
    need(PIL.__version__=="13.0.0","Pillow version differs from historical fingerprints")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS=MAX_PIXELS
    d=loadmod(root,FP_SCRIPT,FP_SHA,"_seed52b1a_fp");r=loadmod(root,RENDER,RENDER_SHA,"_seed52b1a_render")
    groups=groups_from_annotation(m,s,b["annotations_private.json"])
    records={im:{**g,"disposition":"not_bound"} for im,g in groups.items()}
    with zipfile.ZipFile(p) as z:
        files,images=archive_images(z);matched,bad=bind(groups,images)
        need(sum(images[v].file_size for v in matched.values())<=MAX_TOTAL,"Uncompressed annotated image budget exceeded")
        for im,reason in bad.items(): records[im]["disposition"]=reason
        for pos,(im,name) in enumerate(sorted(matched.items()),1):
            x=records[im];info=images[name]
            x["archive_member"]=name
            if not 0<info.file_size<=MAX_MEMBER:
                x["disposition"]="member_size_out_of_bounds";continue
            try:
                with z.open(info) as f: raw=f.read(MAX_MEMBER+1)
                need(len(raw)==info.file_size,"Image member length mismatch")
                dh=dhash(raw)
                fp,_=d.fp(raw,r)
                x.update(fingerprints=fp,dhash64=dh,disposition="fingerprinted")
            except (ValueError,OSError,zipfile.BadZipFile,Image.DecompressionBombError,Image.DecompressionBombWarning):
                x["disposition"]="decode_render_or_member_integrity_failed"
            if pos%100==0: print(json.dumps({"phase":"media_screen","processed":pos,"bound":len(matched),"model_calls":0}),flush=True)
    near,comps=screen(records,prior)
    result=dict(status="step52b1a_seed_media_exact_screen_complete_independence_and_semantics_pending",
                script_sha256=own(),protocol_sha256=sha(enc(protocol())),intake_manifest_sha256=pin,
                source_scout_manifest_sha256=SCOUT_PIN,quarantine_manifest_sha256=PARENT_PIN,
                archive_identity=ident,archive_file_members=len(files),archive_image_members=len(images),
                annotated_path_bindings=len(matched),annotated_binding_failures=len(bad),
                unreferenced_archive_image_members=len(set(images)-set(matched.values())),
                fingerprinted_image_ids=sum("fingerprints" in x for x in records.values()),
                prior_exact_overlap_checked_for_fingerprinted_ids=True,
                new_network_requests_during_audit=0,pillow_version=PIL.__version__,
                **summarize(records,near,comps),**FLAGS)
    om=m.seal(root/OUT,{"summary.json":enc(result),"protocol.json":enc(protocol()),
                  "image_dispositions_private.json":enc(records),"near_pairs_private.json":enc(near)})
    print(json.dumps({**result,"media_screen_manifest_sha256":om},indent=2))

def export(root,pin,confirm):
    need(confirm,"Require local noncommercial research confirmation")
    m=loadmod(root,SCOUT_SCRIPT,SCOUT_SHA,"_seed52b1a_export")
    b=m.load_seal(root/OUT,pin,OUT_MEMBERS);s=m.dec(b["summary.json"])
    need(s["script_sha256"]==own() and m.dec(b["protocol.json"])==protocol()
         and all(s[k]==v for k,v in FLAGS.items()),"Screen identity/scope drift")
    stuff={"summary.json":enc({**s,"media_screen_manifest_sha256":pin}),"protocol.json":b["protocol.json"]}
    stuff["manifest.json"]=enc({k:sha(v) for k,v in stuff.items()})
    path=root/Path(str(OUT)+"_aggregate.zip")
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in stuff.items():z.writestr(k,v)
    data=mem.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and set(z.namelist())==set(stuff),"Aggregate ZIP guard")
    with path.open("xb") as f:f.write(data)
    print(json.dumps(dict(status="step52b1a_seed_media_aggregate_export_complete",
        path=str(path.relative_to(root)),archive_sha256=sha(data),media_screen_manifest_sha256=pin,model_calls=0),indent=2))

def self_test():
    ids={"chart/a.png":{},"text_rich/map/b.png":{},"missing.png":{}}
    matches,bad=bind(ids,{"text_rich/chart/a.png":1,"map/b.png":2})
    need(len(matches)==2 and bad=={"missing.png":"missing_archive_member"},"Path binding test")
    def h(v):return sha(v.encode())
    def row(d,q,raw,rgb,m,dh):return dict(domain=d,structural_questions=q,fingerprints={"raw_sha256":h(raw),"rgb_sha256":h(rgb),"M_sha256":h(m)},dhash64=dh)
    rr={"a":row("chart",4,"r1","g1","m1","0000000000000000"),"b":row("chart",4,"r1","g2","m2","0000000000000001"),
        "c":row("map",4,"r3","g2","m3","0000000000000002"),"d":row("web",4,"r4","g4","m4","0000000000000003"),
        "e":row("web",4,"r5","g5","m5","ffffffffffffffff")}
    near,comps=screen(rr,{"raw":{h("r1")},"rgb":set(),"M":set()})
    need(all(rr[i]["disposition"]=="known_historical_exact_overlap" for i in "abc") and rr["d"]["within_source_near_flag"]
         and not rr["e"]["within_source_near_flag"] and len(comps)==3,"Transitive exact/near screen test")
    out=summarize(rr,near,comps)
    need(out["overall"]["H4_exact_screen_singletons"]==2 and out["overall"]["H4_exact_screen_singletons_without_within_source_dhash_flag"]==1,"Capacity test")
    print(json.dumps(dict(status="step52b1a_seed_media_self_test_passed",archive_binding_guard=True,
        transitive_historical_exact_guard=True,within_source_dhash_diagnostic=True,
        synthetic_capacity_replay=True,real_archive_opened=False,script_sha256=own(),**FLAGS),indent=2))

def main():
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test");sub.add_parser("plan")
    f=sub.add_parser("fetch");f.add_argument("--authorize-media-files",type=int,required=True)
    f.add_argument("--authorize-media-bytes",type=int,required=True);f.add_argument("--confirm-release-terms-reviewed",action="store_true")
    for p in (f,):p.add_argument("--confirm-local-noncommercial-research",action="store_true")
    g=sub.add_parser("audit");g.add_argument("--intake-manifest",required=True);g.add_argument("--confirm-local-noncommercial-research",action="store_true")
    e=sub.add_parser("export");e.add_argument("--media-screen-manifest",required=True);e.add_argument("--confirm-local-noncommercial-research",action="store_true")
    x=a.parse_args();root=Path.cwd()
    if x.action=="self-test":self_test()
    elif x.action=="plan":plan(root)
    elif x.action=="fetch":fetch(root,x.authorize_media_files,x.authorize_media_bytes,x.confirm_local_noncommercial_research,x.confirm_release_terms_reviewed)
    elif x.action=="audit":audit(root,x.intake_manifest,x.confirm_local_noncommercial_research)
    else:export(root,x.media_screen_manifest,x.confirm_local_noncommercial_research)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile) as e:
        sys.exit("MEDIA SCREEN STOPPED: "+(str(e) if isinstance(e,ValueError) and not isinstance(e,json.JSONDecodeError) else type(e).__name__))
