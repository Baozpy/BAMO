#!/usr/bin/env python3
"""Step52B.1B: offline recoverable historical-media dHash index and SEED screen.
Known hash inventories only; no QA, outcomes, network, inference or splitting.
All recoverable verified original bytes are screened, not claimed complete.
CaptionQA image-only projection supplements previously unfingerprinted rows.
"""
import argparse
from collections import Counter
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import zipfile

BASE=Path("results/step33")
OUT=BASE/"bamo_step52b1b_recoverable_history_dhash_v1"
SEED_SCREEN=BASE/"seed_bench2plus_step52b1a_media_screen_v1"
SEED_PIN="5c083ef9700b45e2b4002d58df507ffc39f8292b1468aa91c7d0b6928dc801d3"
MEDIA_SCRIPT=Path("experiments/step33/prepare_step52b1a_seed_bench2plus_media.py")
MEDIA_SHA="91647158fd6db77fb3f8d52d3ffb0c8e2877fe6de855833d5a988006102b2ea9"
C2=Path("experiments/step33/prepare_step48c2_captionqa_intake.py")
C2_SHA="f39d696435b22a4d46e816f101f3c2796c092ada5a2a4a137c433f393e922e5d"
C2_FOOTER=BASE/"captionqa_step48c2_parquet_intake_v1"
C2_FOOTER_PIN="3af7606a5f8f46cc93e6f03d66715cb21c7a217d91ce7ec41bdd01a82fa96864"
C2_AUDIT=BASE/"captionqa_step48c2_structure_media_audit_v1"
C2_AUDIT_PIN="5a23673a25eaaafb749f857089f19d90bd5ec6b432bbeba72e300c3262e44316"
MEMEYE_MEDIA=BASE/"memeye_step47d_target_media_v1"
MEMEYE_PIN="0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9"
MEMBERS={"summary.json","protocol.json","historical_dhash_private.json",
         "supplement_hashes_private.json","seed_screen_private.json"}
KINDS=("raw","rgb","M")
FP={k:k+"_sha256" for k in KINDS}
DOMAINS=("chart","map","web")
DISTANCE=4
MAX_RAW_BYTES=32*1024**2
FLAGS=dict(model_calls=0,judge_calls=0,network_requests=0,network_downloads=0,
           endpoint_model_calls=0,new_sketch_writes=0,question_text_values_read=0,
           answer_key_values_decoded=0,prior_endpoint_values_read=0,
           raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,
           sample_identifiers_exported=False,source_dataset_modified=False,original_results_changed=False,
           complete_prior_exposure_certified=False,historical_independence_certified=False,
           cross_history_near_duplicate_certified=False,pretraining_exposure_certified=False,
           source_license_certified=False,independent_human_gold=False,
           source_data_selected=False,samples_locked=0,samples_assigned_to_splits=0,
           large_sample_collection_authorized=False,endpoint_inference_authorized=False,
           calibration_authorized=False,evaluation_authorized=False,prospective_evidence=False,
           primary_evaluated=False,risk_guarantee_claimed=False)

def need(v,msg):
    if not v:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def own():return sha(Path(__file__).read_bytes())
def mod(root,p,pin,name):
    p=root/p;need(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned script mismatch: "+p.name)
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()

def get_member(root,rel,pin,name):
    d=root/rel
    p=d/"manifest.json"
    need(d.is_dir() and not d.is_symlink() and p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin,"Pinned inventory manifest mismatch")
    t=json.loads(p.read_bytes());f=d/name
    need(name in t and f.is_file() and not f.is_symlink() and sha(f.read_bytes())==t[name],"Pinned metadata member mismatch")
    return json.loads(f.read_bytes())

def protocol(m,d):
    return dict(stage="Step52B.1B",seed_media_screen_manifest_sha256=SEED_PIN,
        quarantine_manifest_sha256=m.PARENT_PIN,seed_media_script_sha256=MEDIA_SHA,
        captionqa_intake_manifest_sha256=C2_FOOTER_PIN,captionqa_audit_manifest_sha256=C2_AUDIT_PIN,
        history_sources={**{k:v[1] for k,v in d.OLD.items()},"memeye_target_media":MEMEYE_PIN},
        history_rule="Only pinned raw media inventory paths or local cache blobs named by known raw SHA256; verify original bytes. Unrecoverable/oversize/undecodable retained as coverage gaps. No file retrieval requiring network.",
        captionqa_rule="Verify pinned parquet receipt and project only images.bytes, not question/choice/answer leaves. Include all available previous source-row images conservatively, including previously unfingerprinted rows if recoverable.",
        near_rule="Same 64-bit original-image horizontal dHash as Step52B.1A, Hamming <=4. Approximate flags against recovered historical originals, not semantic duplication certificate. No replacement or selected split.",
        max_raw_image_bytes=MAX_RAW_BYTES,**FLAGS)

def recover_bytes(p,h,size=None):
    p=Path(p)
    if not p.is_file():return None
    n=p.stat().st_size
    if not 0<n<=MAX_RAW_BYTES or (size is not None and n!=size):return None
    b=p.read_bytes()
    return b if sha(b)==h else None

def compare(records,index,supplement):
    history=[(h,int(v,16)) for h,v in sorted(index.items()) if v is not None]
    exact_components=set()
    for im,r in records.items():
        f=r.get("fingerprints")
        if f and any(f[FP[k]] in supplement[k] for k in KINDS):exact_components.add(r["exact_component_sha256"])
    details={}
    for im,r in records.items():
        if "dhash64" not in r:continue
        h=int(r["dhash64"],16);n=0;best=65;nearest=None
        for raw,v in history:
            dist=(h^v).bit_count()
            if dist<best:best=dist;nearest=raw
            if dist<=DISTANCE:n+=1
        details[im]=dict(supplement_exact_component_hit=r["exact_component_sha256"] in exact_components,
            recoverable_history_dhash_flag=bool(n),recoverable_history_matches=n,
            min_hamming_distance=best if nearest is not None else None,nearest_history_raw_sha256=nearest)
    def scope(domain):
        rs=[(i,r) for i,r in records.items() if (domain is None or domain==r["domain"]) and r["structural_questions"]>=4]
        initial=[(i,r) for i,r in rs if r["disposition"]=="exact_screen_singleton"]
        a=[(i,r) for i,r in initial if not details[i]["supplement_exact_component_hit"]]
        b=[(i,r) for i,r in a if not r["within_source_near_flag"]]
        c=[(i,r) for i,r in b if not details[i]["recoverable_history_dhash_flag"]]
        return dict(structural_H4=len(rs),prior_exact_screen_singletons=len(initial),
                    after_supplement_exact_screen=len(a),after_within_source_dhash_flag_exclusion=len(b),
                    conservative_H4_without_recovered_history_dhash_flag=len(c),
                    H4_recovered_history_dhash_flagged=sum(details.get(i,{}).get("recoverable_history_dhash_flag",False) for i,_ in rs))
    return details,dict(overall=scope(None),by_domain={d:scope(d) for d in DOMAINS})

def run(root,confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE")=="1","Require offline and local noncommercial research confirmation")
    need(not (root/OUT).exists(),"Output already sealed")
    m=mod(root,MEDIA_SCRIPT,MEDIA_SHA,"_history52b1b_seed");sc=mod(root,m.SCOUT_SCRIPT,m.SCOUT_SHA,"_history52b1b_scout")
    d=mod(root,m.FP_SCRIPT,m.FP_SHA,"_history52b1b_fp");r=mod(root,m.RENDER,m.RENDER_SHA,"_history52b1b_renderer")
    c2=mod(root,C2,C2_SHA,"_history52b1b_captionqa")
    mp=mod(root,d.PARENT,d.B_SCRIPT,"_history52b1b_memeye")
    import PIL
    need(PIL.__version__=="13.0.0","Historical Pillow version mismatch")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS=m.MAX_PIXELS
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE
    hub=Path(HF_HUB_CACHE).expanduser().resolve()
    q=sc.load_seal(root/sc.PARENT,m.PARENT_PIN,m.QUARANTINE_MEMBERS);idx=sc.dec(q["hash_index_private.json"])
    prior={k:set(idx[k]) for k in KINDS}
    need({k:len(prior[k]) for k in KINDS}=={"raw":16139,"rgb":16052,"M":2539},"Prior registry count mismatch")
    a=sc.load_seal(root/SEED_SCREEN,SEED_PIN,m.OUT_MEMBERS);ss=sc.dec(a["summary.json"])
    need(ss["script_sha256"]==MEDIA_SHA and ss["overall"]["H4_exact_screen_singletons_without_within_source_dhash_flag"]==427,"Seed screen pin/count")
    records=sc.dec(a["image_dispositions_private.json"]);need(len(records)==554,"SEED record count")
    history={};supplement={k:set() for k in KINDS};fail=Counter();by_source={};bytes_verified=0
    def add(raw,h):
        nonlocal bytes_verified
        need(sha(raw)==h,"Raw SHA256 mismatch")
        if h in history:return
        bytes_verified+=len(raw)
        try:history[h]=m.dhash(raw)
        except (ValueError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
            history[h]=None;fail["verified_raw_dhash_failed"]+=1
    sources=[
      ("worldmemarena",d.OLD["wma_media"],"media_hashes_private.json","LCZZZZ/WorldMemArena",r.REV,15595),
      ("yanami",d.OLD["yanami_history"],"media_fingerprints_private.json","wsy-w1k/YANAMI_Bench","7ebf2b96517472bc16da0ad255b060873d21514c",1883),
      ("memeye",(MEMEYE_MEDIA,MEMEYE_PIN),"media_fingerprints_private.json",mp.REPO,mp.REV,81)]
    for label,(rel,pin),member,repo,rev,n in sources:
        table=get_member(root,rel,pin,member);need(len(table)==n,"Historical inventory count")
        want=set()
        for i,(path,f) in enumerate(sorted(table.items()),1):
            h=f["raw_sha256"];need(h in prior["raw"],"Known raw hash omitted from registry");want.add(h)
            if h not in history:
                size=f.get("bytes",f.get("raw_bytes"))
                if size is not None and size>MAX_RAW_BYTES:fail["raw_size_cap"]+=1;continue
                try:
                    if label=="worldmemarena":
                        snap=hub/"datasets--LCZZZZ--WorldMemArena"/"snapshots"/rev
                        with contextlib.redirect_stdout(io.StringIO()):
                            raw=r.cached(snap,path,expected=f)
                        if len(raw)>MAX_RAW_BYTES:raw=None
                    else:
                        p=hf_hub_download(repo_id=repo,filename=path,repo_type="dataset",revision=rev,local_files_only=True,token=False)
                        raw=recover_bytes(p,h,size)
                    if raw is None:fail["missing_or_changed_cache_entry"]+=1
                    else:add(raw,h)
                except (ValueError,OSError,RuntimeError):
                    fail["missing_or_changed_cache_entry"]+=1
                except Exception as exc:
                    # HF LocalEntryNotFoundError may inherit HTTP error rather than OSError.
                    if type(exc).__name__ in ("LocalEntryNotFoundError","EntryNotFoundError","OfflineModeIsEnabled"):
                        fail["missing_or_changed_cache_entry"]+=1
                    else:raise
            if i%2000==0:print(json.dumps({"phase":"recover_history","source":label,"source_files_considered":i,"model_calls":0}),flush=True)
        by_source[label]=dict(inventory_entries=n,unique_raw_hashes=len(want),
                               raw_recovered=sum(h in history for h in want),
                               dhash_recovered=sum(history.get(h) is not None for h in want))
    # Image-only projection across all CaptionQA source rows, including the 84 previously unfingerprinted.
    receipt=sc.load_seal(root/C2_FOOTER,C2_FOOTER_PIN,{"summary.json","cached_payloads_private.json"})
    fs=sc.dec(receipt["summary.json"]);cache=sc.dec(receipt["cached_payloads_private.json"])
    old=get_member(root,C2_AUDIT,C2_AUDIT_PIN,"structural_rows_private.json")
    oldmap={(x["domain"],x["row_index_zero_based"]):x for x in old};need(len(oldmap)==657,"CaptionQA source coverage")
    pa,pq=c2.arrow();need(pa.__version__==fs["pyarrow_version"],"PyArrow version drift")
    caprows=Counter();capimg=Counter();capraw=set()
    for dom,e in sorted(cache.items()):
        p=Path(e["cache_path"]);need(p.is_file() and p.stat().st_size==e["size_bytes"] and file_sha(p)==e["sha256"],"Pinned CaptionQA parquet unavailable/changed")
        leaf=fs["by_domain"][dom]["projected_image_leaf"];i=0
        with pq.ParquetFile(p) as pf:
            for batch in pf.iter_batches(batch_size=8,columns=[leaf],use_threads=False,use_pandas_metadata=False):
                need(batch.schema.names==["images"],"Image-only projection violated")
                arr=batch.column(0)
                need(c2.list_type(pa,arr.type) and pa.types.is_struct(arr.type.value_type)
                     and [x.name for x in arr.type.value_type]==["bytes"],"Image-only nested schema")
                for cell in arr:
                    oldrow=oldmap[(dom,i)];i+=1;caprows["rows_read"]+=1
                    oldhash=oldrow.get("raw_sha256")
                    if not oldhash:caprows["previously_unfingerprinted_rows_examined"]+=1
                    found=False
                    for b in (cell.values.field("bytes") if cell.is_valid else []):
                        if not b.is_valid:capimg["missing_bytes"]+=1;continue
                        raw=b.as_py()
                        if not isinstance(raw,bytes) or not raw:capimg["missing_bytes"]+=1;continue
                        h=sha(raw);capraw.add(h);capimg["nonempty_image_values"]+=1;found|=h==oldhash
                        if h not in prior["raw"]:supplement["raw"].add(h)
                        if len(raw)>MAX_RAW_BYTES:capimg["oversize_image_values"]+=1;continue
                        add(raw,h)
                        if oldhash is None:
                            try:
                                fp,_=d.fp(raw,r)
                                for k in KINDS:
                                    if fp[FP[k]] not in prior[k]:supplement[k].add(fp[FP[k]])
                                capimg["supplement_fingerprint_success"]+=1
                            except (ValueError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
                                capimg["supplement_fingerprint_failed"]+=1
                    if oldhash is not None:need(found,"Previously pinned CaptionQA image not recovered from row")
        need(i==fs["by_domain"][dom]["rows"],"CaptionQA row count mismatch")
    need(caprows["rows_read"]==657 and caprows["previously_unfingerprinted_rows_examined"]==84,"CaptionQA 657/84 coverage mismatch")
    by_source["captionqa"]=dict(unique_raw_hashes=len(capraw),dhash_recovered=sum(history.get(h) is not None for h in capraw),**dict(caprows),**dict(capimg))
    # Digest-only fallback for earlier known raw hashes not linked to available pinned paths.
    missing=prior["raw"]-set(history);folders=[hub/"blobs"]+[p/"blobs" for p in hub.glob("datasets--*") if p.is_dir()]
    for h in sorted(missing):
        for p in [hub/"blobs"/h[:2]/h]+[f/h for f in folders]:
            try:
                if not p.is_file() or not p.resolve().is_relative_to(hub):continue
                raw=recover_bytes(p,h)
                if raw is not None:add(raw,h);break
            except OSError:continue
    details,result=compare(records,history,supplement)
    recovered=prior["raw"]&set(history)
    dhash_ok={h for h in prior["raw"] if history.get(h) is not None}
    pcol=protocol(m,d)
    s=dict(status="step52b1b_recoverable_history_dhash_screen_complete_gaps_retained",
           script_sha256=own(),protocol_sha256=sha(enc(pcol)),known_prior_raw_hashes=len(prior["raw"]),
           known_prior_raw_recovered=len(recovered),known_prior_raw_dhash_recovered=len(dhash_ok),
           known_prior_raw_dhash_unavailable=len(prior["raw"])-len(dhash_ok),
           known_prior_raw_dhash_coverage_fraction=len(dhash_ok)/len(prior["raw"]),
           all_recovered_unique_raw_hashes=len(history),all_recovered_unique_dhash_values=sum(v is not None for v in history.values()),
           verified_unique_raw_bytes_processed=bytes_verified,by_historical_source=by_source,
           recovery_failure_events=dict(fail),new_supplement_unique_hashes={k:len(supplement[k]) for k in KINDS},
           captionqa_projection="images.bytes only",seed_media_screen_manifest_sha256=SEED_PIN,
           recoverable_history_dhash_screen_performed=True,**result,**FLAGS)
    pin=sc.seal(root/OUT,{"summary.json":enc(s),"protocol.json":enc(pcol),"historical_dhash_private.json":enc(history),
                          "supplement_hashes_private.json":enc({k:sorted(v) for k,v in supplement.items()}),
                          "seed_screen_private.json":enc(details)})
    print(json.dumps({**s,"history_dhash_manifest_sha256":pin},indent=2))

def export(root,pin,confirm):
    need(confirm,"Require local noncommercial research confirmation")
    m=mod(root,MEDIA_SCRIPT,MEDIA_SHA,"_history52b1b_export_media");sc=mod(root,m.SCOUT_SCRIPT,m.SCOUT_SHA,"_history52b1b_export")
    b=sc.load_seal(root/OUT,pin,MEMBERS);s=sc.dec(b["summary.json"])
    need(s["script_sha256"]==own() and s["protocol_sha256"]==sha(b["protocol.json"])
         and all(s[k]==v for k,v in FLAGS.items()),"Screen identity mismatch")
    files={"summary.json":enc({**s,"history_dhash_manifest_sha256":pin}),"protocol.json":b["protocol.json"]}
    files["manifest.json"]=enc({k:sha(v) for k,v in files.items()})
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():z.writestr(k,v)
    data=mem.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:need(z.testzip() is None and set(z.namelist())==set(files),"Aggregate archive guard")
    path=root/Path(str(OUT)+"_aggregate.zip")
    with path.open("xb") as f:f.write(data)
    print(json.dumps(dict(status="step52b1b_aggregate_export_complete",path=str(path.relative_to(root)),archive_sha256=sha(data),model_calls=0),indent=2))

def self_test():
    def rr(d,hashv,dh,flag=False):
        return dict(domain=d,structural_questions=4,disposition="exact_screen_singleton",within_source_near_flag=flag,
                    fingerprints={k:hashv for k in FP.values()},exact_component_sha256=hashv,dhash64=dh)
    rec={"a":rr("web","a","0000000000000000"),"b":rr("chart","b","ffffffffffffffff"),
         "c":rr("map","c","fffffffffffffffe",True)}
    x,s=compare(rec,{"old":"0000000000000001","missing":None},{"raw":{"b"},"rgb":set(),"M":set()})
    need(x["a"]["recoverable_history_dhash_flag"] and x["b"]["supplement_exact_component_hit"]
         and s["overall"]["conservative_H4_without_recovered_history_dhash_flag"]==0,"Synthetic flags/capacity")
    print(json.dumps(dict(status="step52b1b_recoverable_history_dhash_self_test_passed",
        synthetic_exact_supplement_guard=True,synthetic_dhash_distance_guard=True,unavailable_history_retained=True,
        real_history_opened=False,script_sha256=own(),**FLAGS),indent=2))

def main():
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
    for name in ("run","export"):
        p=sub.add_parser(name);p.add_argument("--confirm-local-noncommercial-research",action="store_true")
        if name=="export":p.add_argument("--history-dhash-manifest",required=True)
    x=a.parse_args();root=Path.cwd()
    if x.action=="self-test":self_test()
    elif x.action=="run":run(root,x.confirm_local_noncommercial_research)
    else:export(root,x.history_dhash_manifest,x.confirm_local_noncommercial_research)
if __name__=="__main__":
    try:main()
    except (ValueError,OSError,KeyError,TypeError) as e:sys.exit("HISTORY SCREEN STOPPED: "+type(e).__name__ + (": "+str(e) if isinstance(e,ValueError) else ""))
