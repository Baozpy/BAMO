#!/usr/bin/env python3
"""BAMO Step47A: public MemEye repository metadata intake only.

No dataset payloads (including JSON), model requests, question/option/key
decoding, or prior endpoint outcome access. One explicitly authorized Hub
metadata API invocation. A manifest pin freezes the returned revision and
file metadata for a subsequent, separately authorized intake.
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

REPO = "MemEyeBench/MemEye"
PARENT = Path("results/step33/yanami_step46f_followup_evidence_v1/manifest.json")
PARENT_SHA = "692c9193de4c4c4545112376a575af6cba8209baa5e80eb2c198b6c0b5f2b3e9"
OUT = Path("results/step33/memeye_step47a_source_metadata_v1")
SCENARIOS = (
    "Brand_Memory_Test",
    "Card_Playlog_Test",
    "Cartoon_Entertainment_Companion",
    "Home_Renovation_Interior_Design",
    "Multi-Scene_Visual_Case_Archive_Assistant",
    "Outdoor_Navigation_Route_Memory_Assistant",
    "Personal_Health_Dashboard_Assistant",
    "Social_Chat_Memory_Test",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
SOURCE_URLS = {
    "paper": "https://arxiv.org/abs/2605.15128",
    "dataset": "https://huggingface.co/datasets/MemEyeBench/MemEye",
    "official_code": "https://github.com/MinghoKwok/MemEye",
}
FLAGS = dict(
    model_calls=0, judge_calls=0, new_sketch_writes=0,
    dataset_payload_downloads=0, network_downloads=0,
    source_qa_values_read=0, question_values_read=0, option_values_read=0,
    answer_key_values_read=0, test_qa_read=0, histories_decoded=0,
    image_pixels_decoded=0, prior_endpoint_values_read=0,
    original_results_changed=False, new_split_locked=False,
    method_frozen_for_new_test=False, complete_prior_exposure_certified=False,
    independent_replication=False, independent_human_gold=False,
    inference_authorized=False, payload_download_authorized=False,
    evaluation_authorized=False, prospective_evidence=False,
    calibration_authorized=False, risk_guarantee_claimed=False,
    context_truncation_certified=False, runtime_fit_verified=False,
)

def need(ok, why):
    if not ok:
        raise ValueError(why)

def enc(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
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
    need(not p.is_absolute() and p.as_posix() == s and
         s != "." and ".." not in p.parts and "\\" not in s and
         not any(ord(c) < 32 for c in s), "Unsafe repository path")
    return p

def canonical_dialog(s):
    return f"data/dialog/{s}.json"

def prepare_metadata(info):
    # Deliberately do NOT serialize DatasetInfo or read cardData, README,
    # viewer rows, file contents, or any question-related data.
    need(get(info, "id") == REPO, "Unexpected repository identity")
    commit = get(info, "sha")
    need(hexhash(commit, 40), "Expected a pinned immutable Git commit")
    need(get(info, "private") is False, "Expected public repository")
    need(get(info, "gated") in (False, None), "Unexpected gated repository")
    siblings = get(info, "siblings")
    need(siblings is not None, "No Hub file metadata")
    seen, records = set(), []
    for f in siblings:
        name = get(f, "rfilename")
        p = safe_file(name)
        need(name not in seen, "Duplicate repository path")
        seen.add(name)
        size, oid, lfs = get(f, "size"), get(f, "blob_id"), get(f, "lfs")
        need(type(size) is int and size >= 0, f"Missing file size: {name}")
        # Git blob IDs describe Git blobs, NOT SHA256 of downloaded content.
        need(hexhash(oid, 40) or hexhash(oid, 64), f"Missing Git blob id: {name}")
        lfshash = get(lfs, "sha256")
        lfssize = get(lfs, "size")
        if lfs is not None:
            need(hexhash(lfshash, 64) and lfssize == size, f"Invalid LFS metadata: {name}")
        if name in {canonical_dialog(s) for s in SCENARIOS}:
            kind = "canonical_dialog_candidate"
        elif len(p.parts) >= 3 and p.parts[:2] == ("data", "dialog") and p.suffix.lower() == ".json":
            kind = "other_dialog_json_excluded"
        elif len(p.parts) >= 4 and p.parts[:2] == ("data", "image") and p.suffix.lower() in IMAGE_SUFFIXES:
            kind = "image_candidate"
        else:
            kind = "other"
        records.append(dict(path=name, size_bytes=size, git_blob_id=oid,
                            lfs_sha256=lfshash, kind=kind))
    records.sort(key=lambda r:r["path"])
    dialogs = [r for r in records if r["kind"] == "canonical_dialog_candidate"]
    images = [r for r in records if r["kind"] == "image_candidate"]
    need(len(dialogs) == len(SCENARIOS), "Published canonical layout changed; stop and review")
    by = {}
    for s in SCENARIOS:
        prefix = f"data/image/{s}/"
        im = [r for r in images if r["path"].startswith(prefix)]
        need(bool(im), f"No media inventory for {s}; stop and review")
        by[s] = dict(dialog_path=canonical_dialog(s),
                     dialog_bytes=next(r["size_bytes"] for r in dialogs if r["path"] == canonical_dialog(s)),
                     image_path_count=len(im), image_bytes=sum(r["size_bytes"] for r in im))
    unassigned = [r["path"] for r in images if PurePosixPath(r["path"]).parts[2] not in SCENARIOS]
    totals = dict(file_count=len(records), total_repo_bytes=sum(r["size_bytes"] for r in records),
                  by_kind=dict(Counter(r["kind"] for r in records)),
                  canonical_dialog_candidates=len(dialogs),
                  canonical_dialog_bytes=sum(r["size_bytes"] for r in dialogs),
                  images_in_canonical_scenario_dirs=sum(x["image_path_count"] for x in by.values()),
                  image_bytes_in_canonical_scenario_dirs=sum(x["image_bytes"] for x in by.values()),
                  other_dialog_json_files_excluded=sum(r["kind"] == "other_dialog_json_excluded" for r in records),
                  unassigned_image_paths=unassigned, by_scenario=by)
    return dict(repo_id=REPO, revision=commit, source_urls=SOURCE_URLS, files=records), totals

def name_looks_like_memeye(name):
    return "memeye" in re.sub(r"[^a-z0-9]", "", name.lower())

def prior_path_scout(root, home=None, environ=None, own_path=None):
    """Names/stat metadata only. Never open a file or follow symlinks."""
    home = Path.home() if home is None else Path(home)
    env = os.environ if environ is None else environ
    own_path = Path(__file__).resolve() if own_path is None else Path(own_path)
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
            # The current script and its prospective output are not prior exposure.
            ds[:] = sorted(x for x in ds if x not in skipdirs and
                           not (p / x).is_symlink() and p / x != root / OUT)
            for n in sorted(ds + fs):
                q = p / n
                if q == own_path:
                    continue
                if name_looks_like_memeye(n):
                    hits.append(q.relative_to(root).as_posix())
    # Only check known Hub cache locations; do not traverse cache content.
    hub_dirs = set()
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if env.get(k):
            hub_dirs.add(Path(env[k]).expanduser())
    hf_home = Path(env["HF_HOME"]).expanduser() if env.get("HF_HOME") else (
        Path(env["XDG_CACHE_HOME"]).expanduser() / "huggingface" if env.get("XDG_CACHE_HOME") else home / ".cache/huggingface")
    hub_dirs.add(hf_home / "hub")
    cached = [str(p / "datasets--MemEyeBench--MemEye") for p in sorted(hub_dirs)
              if (p / "datasets--MemEyeBench--MemEye").exists()]
    return dict(project_directory_names_checked=checked,
                skipped_symlink_roots=skipped, matching_project_paths=sorted(set(hits)),
                hub_cache_locations_checked=len(hub_dirs), matching_hub_cache_paths=cached,
                files_opened_for_exposure_scout=0,
                path_signal=bool(hits or cached),
                scope="Filename and cache-directory signal only; no claim of unseen content or complete exposure coverage.")

def seal(out, objects):
    need(not out.exists() and not out.is_symlink(), "Output already exists; do not overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    members={k:enc(v) for k,v in objects.items()}
    manifest = enc({k:sha(v) for k,v in members.items()})
    # Create exclusively and publish only from a complete staged directory.
    with TemporaryDirectory(prefix=".step47a-",dir=out.parent) as td:
        stage=Path(td)/"sealed"
        stage.mkdir()
        for k,v in {**members,"manifest.json":manifest}.items():
            (stage/k).write_bytes(v)
        need(not out.exists() and not out.is_symlink(), "Output already exists; stop")
        stage.rename(out)
    return sha(manifest)

def scout(root, authorized):
    need(authorized == 1, "Exactly one explicitly authorized metadata API invocation required")
    need((root/PARENT).is_file() and not (root/PARENT).is_symlink(), "Missing sealed Step46F manifest; run from BAMO root")
    need(sha((root/PARENT).read_bytes()) == PARENT_SHA, "Step46F manifest digest mismatch")
    need(not (root/OUT).exists() and not (root/OUT).is_symlink(), "Do not overwrite Step47A output")
    need(os.environ.get("HF_HUB_OFFLINE","").upper() not in {"1","TRUE","YES","ON"},
         "This one metadata-only step requires HF_HUB_OFFLINE=0")
    prior=prior_path_scout(root)
    from huggingface_hub import HfApi
    # One public metadata API invocation; no token, no download API.
    # Transport-level retries are library-dependent and are not counted as calls.
    info=HfApi(endpoint="https://huggingface.co",token=False).dataset_info(
        repo_id=REPO, revision="main", files_metadata=True, token=False, timeout=60)
    inventory, counts=prepare_metadata(info)
    protocol=dict(
        scope="Public repository metadata reconnaissance only. Native MCQ schema and model-compatible capacity are not verified.",
        canonical_dialog_policy="Use eight uncombined scenario MCQ candidate paths; exclude mirrored open and concatenated variants at intake. Validate actual schema later; no question or key values opened in Step47A.",
        target_binding="Later require native historical clue metadata to identify one image without selecting by endpoints. No question rewriting, no synthetic distractors. Known-target evaluation must be distinguished from full benchmark retrieval.",
        binary_rule="Reuse Step46 binary exclusive-support rule only if native binary MCQs are available. Any multi-option extension is a separate protocol decision to freeze before outcomes or feature examination.",
        grouping="Eight source scenario files are not 371 independent units. Audit shared clue images, sessions, scenario chains and duplicate media before selecting a statistical unit. If independent capacity is insufficient, report descriptive transfer.",
        feasibility="No assumptions about native QA cardinality, target specificity, model context fit or cap2 compatibility yet.",
        prior_scope="Filename/cache signals are not a complete prior exposure audit. Review a hit before source admission; subsequently audit overlap by exact content hashes under a separate lock.",
        next_gate="Review pinned revision, complete file metadata and path signals; separately authorize metadata/schema intake and any source payload downloads. No writer or endpoint authorization.",
    )
    result=dict(status="step47a_memeye_source_metadata_pinned_no_inference",
                source=REPO, revision=inventory["revision"], source_urls=SOURCE_URLS,
                parent_step46f_manifest_sha256=PARENT_SHA,
                script_sha256=sha(Path(__file__).read_bytes()),
                metadata_api_calls=1, metadata_api_authorized=True,
                metadata_api_call_scope="One HfApi.dataset_info invocation; excludes possible transport retries; no dataset file downloads",
                metadata_scope=counts, prior_path_scout=prior,
                method_and_source_gate=dict(pinned_source_revision=True,
                     native_qa_schema_verified=False, exact_overlap_checked=False,
                     candidate_capacity_verified=False, native_binary_capacity_verified=False,
                     prior_path_signal_requires_review=prior["path_signal"]),
                **FLAGS)
    pin=seal(root/OUT, {"summary.json":result,"repository_files.json":inventory,
                        "intake_protocol.json":protocol})
    return dict(result,metadata_manifest_sha256=pin)

def reject(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("Expected rejection")

def fixture():
    fs=[]
    for s in SCENARIOS:
        fs.extend([
            NS(rfilename=canonical_dialog(s),size=20,blob_id="a"*40,lfs=None),
            NS(rfilename=f"data/dialog/{s}_Open.json",size=30,blob_id="b"*40,lfs=None),
            NS(rfilename=f"data/image/{s}/round01.jpg",size=40,blob_id="c"*40,lfs=NS(sha256="d"*64,size=40)),
        ])
    fs.append(NS(rfilename="data/dialog/concat_demo.json",size=60,blob_id="e"*40,lfs=None))
    return NS(id=REPO,sha="f"*40,private=False,gated=False,siblings=fs)

def selftest():
    x=fixture(); a,b=prepare_metadata(x)
    need(b["canonical_dialog_candidates"]==8 and b["other_dialog_json_files_excluded"]==9 and
         b["canonical_dialog_bytes"]==160 and b["images_in_canonical_scenario_dirs"]==8,
         "Canonical/alternate separation failed")
    x.siblings.reverse()
    need(prepare_metadata(x)==(a,b),"Metadata sorting failed")
    x=fixture();x.siblings.append(x.siblings[0]);reject(lambda:prepare_metadata(x))
    x=fixture();x.sha="main";reject(lambda:prepare_metadata(x))
    x=fixture();x.siblings[0].rfilename="../escape";reject(lambda:prepare_metadata(x))
    x=fixture();x.siblings[0].size=None;reject(lambda:prepare_metadata(x))
    x=fixture();x.siblings[2].lfs.size=999;reject(lambda:prepare_metadata(x))
    x=fixture();x.siblings.pop(0);reject(lambda:prepare_metadata(x))
    with TemporaryDirectory() as d:
        r=Path(d)
        (r/"data/memeye-old").mkdir(parents=True)
        (r/"data/memeye-old/questions.json").write_text("Never read")
        (r/"cache").mkdir()
        (r/"cache"/"datasets--MemEyeBench--MemEye").mkdir()
        p=prior_path_scout(r,home=r,environ={"HF_HUB_CACHE":str(r/"cache")})
        need(p["path_signal"] and len(p["matching_hub_cache_paths"])==1 and
             p["files_opened_for_exposure_scout"]==0,"Prior path scan")
        pin=seal(r/"sealed",{"summary.json":{"test":1}})
        need(sha((r/"sealed/manifest.json").read_bytes())==pin,"Manifest pin")
        reject(lambda:seal(r/"sealed",{"summary.json":{}}))
    return dict(status="step47a_memeye_metadata_self_test_passed",
                synthetic_canonical_scenarios=8, synthetic_excluded_dialog_json=9,
                stable_order=True, immutable_revision_guard=True,
                duplicate_path_guard=True, traversal_guard=True,
                missing_metadata_guard=True, missing_canonical_guard=True,
                lfs_metadata_guard=True, prior_filename_signal=True,
                overwrite_guard=True, metadata_api_calls=0, **FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","scout"))
    p.add_argument("--authorize-metadata-api-calls",type=int,default=0)
    args=p.parse_args()
    if args.action=="self-test":
        need(args.authorize_metadata_api_calls==0,"Self-test must not authorize network")
        r=selftest()
    else:
        r=scout(Path.cwd(),args.authorize_metadata_api_calls)
    print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
