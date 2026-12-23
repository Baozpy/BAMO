#!/usr/bin/env python3
"""Step48C.1: CaptionQA metadata pin and optional pinned documentation intake.

Run from BAMO root. No dataset rows, images, QA/answer values, model calls,
or prior endpoint outcomes. The scout invokes dataset_info once. The docs
action retrieves only README.md and LICENSE at the sealed revision, after
separate explicit authorization. Neither action approves payload intake.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

BASE = Path("results/step33")
OUT = BASE / "captionqa_step48c1_source_metadata_v1"
DOC_OUT = BASE / "captionqa_step48c1_documentation_v1"
PARENT = BASE / "memeye_step47i_evidence_v1/manifest.json"
PARENT_SHA = "3276adb2502840562eb17dd7b207ca5562f9739c1a6c44477ad8fb8074b7d9ef"
STEP48B_REPORT_SHA = "ceac54639ad63dbb529bd7d72a618113e00e826fa86ca47c0088ccd9f88d9f25"
REPO = "Borise/CaptionQA"
URLS = dict(paper="https://arxiv.org/abs/2511.21025",
            dataset="https://huggingface.co/datasets/Borise/CaptionQA",
            official_code="https://github.com/bronyayang/CaptionQA",
            benchmark="https://captionqa.github.io/website/")
DOMAINS = ("natural", "document", "ecommerce", "embodiedai")
SPLIT_PATHS = {s: f"data/{s}-00000-of-00001.parquet" for s in DOMAINS}
COMBINED = "data/all-00000-of-00001.parquet"
DOCS = ("README.md", "LICENSE")
PUBLIC_CARD_ROWS = dict(natural=158, document=178, ecommerce=121, embodiedai=200)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0,
             dataset_payload_downloads=0, source_qa_values_read=0,
             question_values_decoded=0, option_values_decoded=0, answer_key_values_decoded=0,
             test_qa_read=0, image_pixels_decoded=0, prior_endpoint_values_read=0,
             original_results_changed=False, license_review_completed=False,
             native_qa_schema_verified=False, native_exact_four_choice_capacity_verified=False,
             exact_overlap_checked=False, complete_prior_exposure_certified=False,
             method_frozen_for_new_test=False, new_split_locked=False,
             independent_replication=False, independent_human_gold=False,
             inference_authorized=False, payload_download_authorized=False,
             evaluation_authorized=False, prospective_evidence=False,
             primary_evaluated=False, primary_positive_evidence=False,
             calibration_authorized=False, risk_guarantee_claimed=False,
             official_evaluator_reproduced=False, context_truncation_certified=False,
             runtime_fit_verified=False)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def enc(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hexhash(s, n):
    return isinstance(s, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", s) is not None


def get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def safe_file(s):
    need(isinstance(s, str) and bool(s), "Missing repository path")
    p = PurePosixPath(s)
    need(not p.is_absolute() and p.as_posix() == s and s != "."
         and ".." not in p.parts and "\\" not in s
         and not any(ord(c) < 32 or ord(c) == 127 for c in s), "Unsafe repository path")
    return p


def own():
    return sha(Path(__file__).read_bytes())


def prepare_metadata(info):
    # Only inspect named metadata attributes, never dataset rows or the viewer.
    need(get(info, "id") == REPO, "Unexpected repository identity")
    rev = get(info, "sha")
    need(hexhash(rev, 40), "Require immutable Git revision")
    need(get(info, "private") is False and get(info, "gated") in (False, None),
         "Repository not verified public/ungated; stop")
    fs = get(info, "siblings")
    need(fs is not None, "Missing file inventory")
    rows, seen = [], set()
    for f in fs:
        name = get(f, "rfilename")
        p = safe_file(name)
        need(name not in seen, "Duplicate repository path")
        seen.add(name)
        size, oid, lfs = get(f, "size"), get(f, "blob_id"), get(f, "lfs")
        need(type(size) is int and size >= 0, f"Missing/invalid file size: {name}")
        need(hexhash(oid, 40) or hexhash(oid, 64), f"Missing Git blob id: {name}")
        lfs_sha = None
        if lfs is not None:
            lfs_sha = get(lfs, "sha256")
            need(hexhash(lfs_sha, 64) and get(lfs, "size") == size,
                 f"Invalid LFS metadata: {name}")
        if name in SPLIT_PATHS.values():
            kind = "canonical_split_parquet_candidate"
        elif name == COMBINED:
            kind = "combined_parquet_excluded"
        elif p.suffix.lower() == ".parquet":
            kind = "unexpected_parquet_excluded"
        elif name in DOCS:
            kind = "documentation"
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            kind = "raw_image_excluded"
        elif p.suffix.lower() in {".json", ".jsonl"}:
            kind = "raw_annotation_or_other_json_excluded"
        else:
            kind = "other_excluded"
        rows.append(dict(path=name, size_bytes=size, git_blob_id=oid,
                         lfs_sha256=lfs_sha, kind=kind))
    rows.sort(key=lambda r: r["path"])
    by_path = {r["path"]: r for r in rows}
    required = set(SPLIT_PATHS.values()) | set(DOCS) | {COMBINED}
    need(required <= seen, "Expected four split files, combined file and documentation not found; review source layout")
    need(not any(r["kind"] == "unexpected_parquet_excluded" for r in rows),
         "Unexpected Parquet layout; stop and review rather than guessing")
    for p in required:
        need(by_path[p]["size_bytes"] > 0, f"Empty required file: {p}")
    for p in DOCS:
        need(by_path[p]["size_bytes"] <= 128 * 1024, "Documentation unexpectedly large; stop")
    split = {s: dict(path=p, size_bytes=by_path[p]["size_bytes"],
                     public_card_rows_unverified_at_pinned_revision=PUBLIC_CARD_ROWS[s])
             for s, p in SPLIT_PATHS.items()}
    totals = dict(file_count=len(rows), total_repo_bytes=sum(x["size_bytes"] for x in rows),
                  by_kind=dict(sorted(Counter(x["kind"] for x in rows).items())),
                  canonical_split_files=len(split),
                  canonical_split_parquet_bytes=sum(x["size_bytes"] for x in split.values()),
                  combined_mirror_parquet_bytes=by_path[COMBINED]["size_bytes"],
                  raw_images_excluded=sum(x["kind"] == "raw_image_excluded" for x in rows),
                  raw_annotations_and_other_json_excluded=sum(
                      x["kind"] == "raw_annotation_or_other_json_excluded" for x in rows),
                  documentation_bytes=sum(by_path[x]["size_bytes"] for x in DOCS),
                  by_domain=split,
                  public_card_rows_total_unverified_at_pinned_revision=sum(PUBLIC_CARD_ROWS.values()),
                  public_card_row_count_is_not_verified_single_image_capacity=True)
    return dict(repo_id=REPO, revision=rev, source_urls=URLS, files=rows), totals


def looks(name):
    return "captionqa" in re.sub(r"[^a-z0-9]", "", name.lower())


def prior_path_scout(root, home=None, environ=None, own_path=None):
    # Names and directory metadata only, no contents or symlink traversal.
    home = Path.home() if home is None else Path(home)
    env = os.environ if environ is None else environ
    own_path = Path(__file__).resolve() if own_path is None else own_path
    hits, checked, skipped = [], [], []
    skipdirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache"}
    for sub in ("data", "datasets", "results", "experiments", "artifacts", "cache",
                ".cache", "benchmarks"):
        base = root / sub
        if base.is_symlink():
            skipped.append(sub)
            continue
        if not base.is_dir():
            continue
        checked.append(sub)
        for d, ds, fs in os.walk(base, followlinks=False):
            p = Path(d)
            ds[:] = sorted(n for n in ds if n not in skipdirs
                           and not (p/n).is_symlink()
                           and p/n not in {root/OUT, root/DOC_OUT})
            for name in sorted(ds + fs):
                q = p/name
                if q != own_path and looks(name):
                    hits.append(q.relative_to(root).as_posix())
    hf_home = Path(env["HF_HOME"]).expanduser() if env.get("HF_HOME") else (
        Path(env["XDG_CACHE_HOME"]).expanduser()/"huggingface" if env.get("XDG_CACHE_HOME")
        else home/".cache/huggingface")
    dirs = {hf_home/"hub", hf_home/"datasets"}
    dirs.update(Path(env[k]).expanduser() for k in
                ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE") if env.get(k))
    cache_hits, cache_skipped = [], []
    for p in sorted(dirs):
        if p.is_symlink():
            cache_skipped.append(str(p))
        elif p.is_dir():
            cache_hits.extend(str(q) for q in p.iterdir() if looks(q.name))
    return dict(project_directory_names_checked=checked,
                skipped_symlink_roots=skipped,
                matching_project_paths=sorted(set(hits)),
                hub_and_dataset_cache_locations_checked=len(dirs),
                skipped_cache_symlink_roots=cache_skipped,
                matching_cache_paths=sorted(set(cache_hits)),
                files_opened_for_exposure_scout=0,
                path_signal=bool(hits or cache_hits),
                scope="Name-only signal; not content overlap, semantic independence, or comprehensive prior exposure.")


def empty_out(out):
    need(not out.exists() and not out.is_symlink(), f"Output exists; refusing overwrite: {out}")


def seal(out, members):
    empty_out(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    need("manifest.json" not in members, "Reserved member")
    for k in members:
        need(len(safe_file(k).parts) == 1, "Only flat manifest members")
    manifest = enc({k: sha(v) for k, v in members.items()})
    with TemporaryDirectory(prefix=".step48c1-", dir=out.parent) as td:
        stage = Path(td)/"sealed"
        stage.mkdir()
        for k, v in {**members, "manifest.json": manifest}.items():
            (stage/k).write_bytes(v)
        empty_out(out)
        stage.rename(out)
    return sha(manifest)


def read_file(p):
    need(p.is_file() and not p.is_symlink(), f"Missing or unsafe file: {p}")
    return p.read_bytes()


def read_seal(out, pin, expected):
    need(hexhash(pin, 64) and out.is_dir() and not out.is_symlink(), "Invalid sealed root or pin")
    m = read_file(out/"manifest.json")
    need(sha(m) == pin, "Manifest digest mismatch")
    manifest = json.loads(m)
    need(isinstance(manifest, dict) and set(manifest) == set(expected), "Manifest members mismatch")
    need({p.name for p in out.iterdir()} == set(expected) | {"manifest.json"}, "Unexpected sealed members")
    raw = {}
    for k in expected:
        raw[k] = read_file(out/k)
        need(sha(raw[k]) == manifest[k], f"Member tampered: {k}")
    return raw


def parent_guard(root):
    need(sha(read_file(root/PARENT)) == PARENT_SHA, "Step47I parent manifest mismatch")


def online_guard():
    need(os.environ.get("HF_HUB_OFFLINE", "").upper() not in {"1","TRUE","YES","ON"},
         "Use HF_HUB_OFFLINE=0 for authorized metadata/documentation access")


def protocol():
    return dict(
        stage="Source reconnaissance only; no data split, question selection or experimental policy frozen.",
        proposed_mechanism="Within one native four-choice question, hold target image, question, correct text and prewritten note fixed; construct two-choice by one seeded uniformly chosen native incorrect choice. Do not use notes or endpoint outputs to select.",
        candidate_scope="Single-image source rows with exactly four distinct native substantive options and one unambiguous key; no artificial extra options, multi-image substitution, or rewriting. Actual capacity and semantic validity not yet established.",
        exclusions="Only four named domain Parquets are candidate payloads; combined mirror, raw images, annotations and alternatives excluded from any later intake unless separately justified and authorized.",
        scoring="Future BAMO strict exact letter scoring with UNKNOWN incorrect; not the published CaptionQA partial-credit scoring.",
        statistical_unit="One question per independently eligible unique image/component; check exact prior raw/RGB/encoded overlap before split lock. No independent exposure claim.",
        budget_planning_only="80-100 images; at most 1 query-blind write and 6 D/S/M endpoints per image; 560-700 future local attempts, not authorized.",
        next_gate="Pin and review LICENSE/README. Then separately authorize bounded payload/shape intake, exact overlap and feasibility audit; no inference.")


def scout(root, authorized, fetch=None):
    need(authorized == 1, "Require exactly one authorized metadata API invocation")
    parent_guard(root)
    empty_out(root/OUT)
    online_guard()
    prior = prior_path_scout(root)
    if fetch is None:
        from huggingface_hub import HfApi
        def fetch():
            return HfApi(endpoint="https://huggingface.co", token=False).dataset_info(
                repo_id=REPO, revision="main", files_metadata=True, token=False, timeout=60)
    inv, counts = prepare_metadata(fetch())
    result = dict(status="step48c1_captionqa_source_metadata_pinned_no_inference",
                  source=REPO, revision=inv["revision"], source_urls=URLS,
                  parent_step47i_manifest_sha256=PARENT_SHA,
                  step48b_report_sha256_reference_only=STEP48B_REPORT_SHA,
                  script_sha256=own(), metadata_api_calls=1,
                  metadata_api_authorized=True, documentation_file_retrievals=0,
                  network_downloads=0,
                  metadata_api_call_scope="One HfApi.dataset_info invocation; possible transport retries excluded; no file download API.",
                  metadata_scope=counts, prior_path_scout=prior,
                  method_and_source_gate=dict(pinned_source_revision=True,
                       prior_path_signal_requires_review=prior["path_signal"],
                       documentation_pinned_by_file_metadata=True,
                       documentation_content_verified=False,
                       license_review_required=True),
                  **FLAGS)
    pin = seal(root/OUT, {"summary.json":enc(result), "repository_files.json":enc(inv),
                          "intake_protocol.json":enc(protocol())})
    return dict(result, metadata_manifest_sha256=pin)


def verify_doc(raw, row):
    need(len(raw) == row["size_bytes"], "Documentation size mismatch")
    if row["lfs_sha256"]:
        need(sha(raw) == row["lfs_sha256"], "Documentation LFS digest mismatch")
    else:
        oid = row["git_blob_id"]
        content = f"blob {len(raw)}".encode() + b"\x00" + raw
        actual = hashlib.sha1(content).hexdigest() if len(oid) == 40 else sha(content)
        need(actual == oid, "Documentation Git blob digest mismatch")
    # Check textual encoding without interpreting usage terms or dataset values.
    need(b"\x00" not in raw, "Unexpected binary documentation")
    raw.decode("utf-8")


def docs(root, pin, authorized, fetch=None):
    need(authorized == 2, "Require exactly two authorized documentation file retrievals")
    parent_guard(root)
    empty_out(root/DOC_OUT)
    online_guard()
    sealed = read_seal(root/OUT, pin, {"summary.json","repository_files.json","intake_protocol.json"})
    inv = json.loads(sealed["repository_files.json"])
    summary = json.loads(sealed["summary.json"])
    need(summary["script_sha256"] == own(), "Source scout script mismatch")
    rev = inv["revision"]
    need(inv["repo_id"] == REPO and hexhash(rev, 40) and summary["revision"] == rev,
         "Source identity or revision mismatch")
    by_path = {r["path"]: r for r in inv["files"]}
    need(len(by_path) == len(inv["files"]), "Duplicate pinned paths")
    for n in DOCS:
        r = by_path[n]
        need(r["kind"] == "documentation" and 0 < r["size_bytes"] <= 128*1024,
             "Only bounded documentation files allowed")
    if fetch is None:
        from huggingface_hub import hf_hub_download
        def fetch(name, revision):
            # Cache hits permitted. No dataset files, no gated-token access.
            p = Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=name,
                                     revision=revision, token=False, endpoint="https://huggingface.co"))
            return p.read_bytes()
    raw = {}
    for n in DOCS:
        raw[n] = fetch(n, rev)
        verify_doc(raw[n], by_path[n])
    result = dict(status="step48c1_captionqa_documentation_pinned_license_review_pending",
                  source=REPO, revision=rev, metadata_manifest_sha256=pin,
                  script_sha256=own(), metadata_api_calls=0,
                  metadata_api_call_scope="No HfApi.dataset_info invocation in docs; file retrievals may make metadata/HEAD requests.",
                  documentation_file_retrievals=2, documentation_retrievals_authorized=True,
                  network_downloads_scope="Two hf_hub_download file-retrieval invocations; cache hits and transport retries mean not an exact network transfer count.",
                  documentation_file_hashes={n:sha(b) for n,b in raw.items()},
                  documentation_file_bytes={n:len(b) for n,b in raw.items()},
                  directory=DOC_OUT.as_posix(),
                  license_gate="Review pinned LICENSE text and any underlying-source restrictions before payload intake; no automatic approval.",
                  **FLAGS)
    d_pin = seal(root/DOC_OUT, {**raw, "summary.json":enc(result)})
    return dict(result, documentation_manifest_sha256=d_pin)


def reject(fn):
    try:
        fn()
    except (ValueError, UnicodeError):
        return
    raise AssertionError("Expected rejection")


def fixture(docbytes):
    fs=[]
    for name in list(SPLIT_PATHS.values()) + [COMBINED]:
        fs.append(NS(rfilename=name, size=1000, blob_id="a"*40,
                     lfs=NS(sha256="b"*64, size=1000)))
    for n, b in docbytes.items():
        oid = hashlib.sha1(f"blob {len(b)}".encode()+b"\x00"+b).hexdigest()
        fs.append(NS(rfilename=n,size=len(b),blob_id=oid,lfs=None))
    fs.extend([NS(rfilename="natural/example.jpg",size=100,blob_id="c"*40,lfs=None),
               NS(rfilename="annotations.jsonl",size=200,blob_id="e"*40,lfs=None)])
    return NS(id=REPO, sha="f"*40, private=False, gated=False, siblings=fs)


def selftest():
    db = {"README.md":b"synthetic README", "LICENSE":b"synthetic LICENSE"}
    f=fixture(db); inv,c=prepare_metadata(f)
    need(c["canonical_split_parquet_bytes"]==4000 and c["combined_mirror_parquet_bytes"]==1000
         and c["raw_images_excluded"]==1 and c["raw_annotations_and_other_json_excluded"]==1,
         "Split/mirror/raw separation")
    f.siblings.reverse()
    need(prepare_metadata(f)==(inv,c), "Deterministic sort")
    for mutate in (
        lambda x:x.siblings.append(x.siblings[0]),
        lambda x:setattr(x,"sha","main"),
        lambda x:setattr(x,"private",True),
        lambda x:setattr(x,"gated","auto"),
        lambda x:setattr(x.siblings[0],"rfilename","../evil"),
        lambda x:setattr(x.siblings[0],"size",None),
        lambda x:setattr(x.siblings[0].lfs,"size",999),
        lambda x:x.siblings.pop(0),
        lambda x:x.siblings.append(NS(rfilename="data/unexpected.parquet",size=1,blob_id="a"*40,lfs=None)),
    ):
        f=fixture(db);mutate(f);reject(lambda:prepare_metadata(f))
    table={r["path"]:r for r in inv["files"]}
    for n,b in db.items():
        verify_doc(b,table[n])
        reject(lambda:verify_doc(b+b"!",table[n]))
        reject(lambda:verify_doc(b"z"*len(b),table[n]))
    with TemporaryDirectory() as td:
        root=Path(td)
        (root/"data/CaptionQA-old").mkdir(parents=True)
        (root/"data/CaptionQA-old/questions.json").write_text("Synthetic; never opened by scout")
        (root/"hf/hub/datasets--Borise--CaptionQA").mkdir(parents=True)
        pp=prior_path_scout(root,home=root,environ={"HF_HOME":str(root/"hf")})
        need(pp["path_signal"] and pp["matching_project_paths"]==["data/CaptionQA-old"]
             and len(pp["matching_cache_paths"])==1,"Path scout")
        # Mock complete scout and document intake; no network or real parent content.
        global PARENT_SHA
        saved=PARENT_SHA
        old_offline=os.environ.get("HF_HUB_OFFLINE")
        try:
            (root/PARENT).parent.mkdir(parents=True,exist_ok=True)
            (root/PARENT).write_bytes(b"synthetic parent")
            PARENT_SHA=sha(b"synthetic parent")
            os.environ["HF_HUB_OFFLINE"]="0"
            metadata_calls=[]
            def metadata():
                metadata_calls.append(REPO)
                return fixture(db)
            reject(lambda:scout(root,0,fetch=metadata))
            need(not metadata_calls,"Unauthorized metadata call")
            res=scout(root,1,fetch=metadata)
            need(metadata_calls==[REPO],"Metadata call count")
            pin=res["metadata_manifest_sha256"]
            out=root/OUT
            raw=read_seal(out,pin,{"summary.json","repository_files.json","intake_protocol.json"})
            need(json.loads(raw["repository_files.json"])==inv,"Sealed replay")
            reject(lambda:scout(root,1,fetch=metadata))
            need(metadata_calls==[REPO],"No repeated metadata calls")
            reject(lambda:seal(out,{"summary.json":b"no"}))
            reject(lambda:read_seal(out,"0"*64,set(raw)))
            calls=[]
            def grab(n,rev):
                need(rev=="f"*40 and n in DOCS,"Pinned docs-only fetch")
                calls.append(n)
                return db[n]
            reject(lambda:docs(root,pin,1,fetch=grab))
            need(not calls,"Unauthorized download")
            res=docs(root,pin,2,fetch=grab)
            need(calls==list(DOCS) and not res["license_review_completed"],"Docs guard")
            reject(lambda:docs(root,pin,2,fetch=grab))
            need(calls==list(DOCS),"No re-retrieval on existing output")
        finally:
            PARENT_SHA=saved
            if old_offline is None: os.environ.pop("HF_HUB_OFFLINE",None)
            else: os.environ["HF_HUB_OFFLINE"]=old_offline
        (out/"summary.json").write_bytes(b"tampered")
        reject(lambda:read_seal(out,pin,set(raw)))
    return dict(status="step48c1_captionqa_source_self_test_passed",
                synthetic_canonical_splits=4, combined_exclusion=True, raw_payload_exclusion=True,
                deterministic_inventory=True, immutable_revision_guard=True, public_repo_guard=True,
                duplicate_and_unsafe_path_guard=True, missing_and_extra_parquet_guard=True,
                metadata_and_lfs_guard=True, prior_path_signal=True, exact_document_digest=True,
                metadata_only_mock_retrieval=True, documentation_only_mock_retrieval=True, separate_authorization_guard=True,
                manifest_tamper_guard=True, overwrite_guard=True,
                metadata_api_calls=0, documentation_file_retrievals=0, network_downloads=0, **FLAGS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","scout","docs"))
    p.add_argument("--authorize-metadata-api-calls",type=int,default=0)
    p.add_argument("--authorize-documentation-files",type=int,default=0)
    p.add_argument("--metadata-manifest")
    a=p.parse_args()
    if a.action=="self-test":
        need(a.authorize_metadata_api_calls==a.authorize_documentation_files==0 and not a.metadata_manifest,
             "No external authorization for synthetic tests")
        result=selftest()
    elif a.action=="scout":
        need(a.authorize_documentation_files==0 and not a.metadata_manifest,"Metadata-only action")
        result=scout(Path.cwd().resolve(),a.authorize_metadata_api_calls)
    else:
        need(a.authorize_metadata_api_calls==0 and a.metadata_manifest,"Docs require pinned scout manifest")
        result=docs(Path.cwd().resolve(),a.metadata_manifest,a.authorize_documentation_files)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
