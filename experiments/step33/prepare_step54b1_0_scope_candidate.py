#!/usr/bin/env python3
"""Step54B1.0 v3 pre-run private scope candidate; metadata receipts ONLY.

No WMA source JSON bytes are opened or hashed by this helper. The only
source-file operations are path resolution and stat, using the old pinned
inventory's expected size and hash. It never grants approval or runs v3.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile

REV = "e2148757921fc7e2d66d8ed899823b763227c341"
V3_ZIP = "c46c05629f587aa7faecb1dfd1f1c46ce4d06b0de315b79b629acc88e8a61a2b"
V3_SCRIPT = "2a1b9675d5e68f51b2b40bea374afd50ece801fa76be0aa19b20502b4f6e647b"
PINS = {
    "worldmemarena_eligibility_lock_v1":
        "2dcbcb3d7d619e1374c1f04d8adfe8af64f273e5701b549af65ce096f708c29c",
    "worldmemarena_inventory_v2":
        "e0f7c802f5ba6f112a76aee5e6a182864955e49c512b3e9a18e2fac8d00398e9",
    "worldmemarena_context_plan_v1":
        "736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd",
}
SCRIPT = "audit_step54b1_0_wma_structure.py"
PROTOCOL = "step54b1_0_protocol_candidate.json"
FLAGS = dict(
    source_json_files_opened=0, source_json_bytes_read=0,
    source_json_content_hashes_recomputed=0, question_text_values_read=0,
    answer_key_values_decoded=0, image_pixels_decoded=0,
    prior_endpoint_values_read=0, model_calls=0, judge_calls=0,
    network_requests=0, endpoint_inference_authorized=False,
    evaluation_authorized=False, structure_run_authorized=False,
    holdout_exclusion_attested=False, complete_prior_exposure_certified=False,
    source_license_review_completed=False, mentor_review_completed=False,
    B0_clearance=False, prospective_evidence=False,
)

def need(cond, message):
    if not cond:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(p):
    return sha(p.read_bytes())

def id_ok(v):
    return isinstance(v, str) and bool(v.strip())

def hex64(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{64}", v))

def dump(p, value):
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    p.chmod(0o600)

def verify_bundle(review_dir, archive):
    need(digest(archive) == V3_ZIP, "v3 archive digest mismatch; stop")
    with zipfile.ZipFile(archive) as z:
        # Check reviewed extracted files against the known exact package.
        for f in (SCRIPT, PROTOCOL, "step54b1_0_scope_TEMPLATE.json",
                  "step54b1_0_approval_TEMPLATE.json", "Step54B1_0_PreLock_Review.md",
                  "README.md", "SHA256SUMS", "synthetic_self_test.json",
                  "synthetic_numerical_crosscheck.json", "historical_step53b_aggregate_planning_reference.json"):
            need((review_dir/f).is_file() and not (review_dir/f).is_symlink()
                 and (review_dir/f).read_bytes() == z.read(f),
                 "review package member mismatch: "+f)
    sh = digest(review_dir/SCRIPT)
    need(sh == V3_SCRIPT, "not the locally tested v3 script")
    p = json.loads((review_dir/PROTOCOL).read_bytes())
    need(p["schema"] == "bamo-step54b1-0-protocol-v3", "v3 protocol schema mismatch")
    return sh, digest(review_dir/PROTOCOL)

def pinned_member(root, role, name):
    d = root/"results"/"step31"/role
    m = d/"manifest.json"
    need(not d.is_symlink() and m.is_file() and not m.is_symlink(),
         "missing historical receipt: "+role)
    mb = m.read_bytes()
    need(sha(mb) == PINS[role], "historical manifest pin mismatch: "+role)
    manifest = json.loads(mb)
    expected = manifest.get(name)
    need(hex64(expected), "historical member pin missing: "+name)
    p = d/name
    need(p.is_file() and not p.is_symlink(), "missing historical metadata member: "+name)
    raw = p.read_bytes()
    need(sha(raw) == expected, "historical metadata member altered: "+name)
    return json.loads(raw), expected

def relative_source(v):
    need(id_ok(v) and "\\" not in v and "\0" not in v, "invalid source path")
    p = PurePosixPath(v)
    need(not p.is_absolute() and str(p) == v and ".." not in p.parts
         and p.parts[:2] == ("agent","gui") and p.suffix == ".json",
         "source is outside historical GUI scope")
    return p

def file_identity(hub, rel, size):
    repo = hub/"datasets--LCZZZZ--WorldMemArena"
    path = repo/"snapshots"/REV/relative_source(rel)
    need(path.is_file(), "pinned snapshot source unavailable; no download or repair")
    final = path.resolve(strict=True)
    repo_canon = repo.resolve(strict=True)
    hub_canon = hub.resolve(strict=True)
    inside = final.is_relative_to(repo_canon)
    if not inside:
        # Historic Step31 supports the repository blob alias -> shared Hub blob
        # sharded layout. No arbitrary external target.
        shared = hub_canon/"blobs"
        need(final.is_relative_to(shared), "snapshot link outside allowed cache")
        parts = final.relative_to(shared).parts
        need(len(parts)==2 and re.fullmatch(r"[0-9a-f]{64}",parts[1])
             and parts[0]==parts[1][:2], "unrecognized shared blob target")
        need(path.is_symlink(), "shared target must come from snapshot symlink")
        alias = Path(os.path.abspath(os.path.join(path.parent, os.readlink(path))))
        need(alias.parent.resolve()==repo_canon/"blobs" and alias.is_symlink()
             and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", alias.name)
             and alias.resolve(strict=True)==final, "shared alias chain not verified")
    need(final.is_file() and final.stat().st_size==size, "pinned source size mismatch")
    # Preserve snapshot .json path; v3 binds the content digest at actual approved read.
    return str(path), str(final)

def build_entries(rows, inventory, plans, old_summary, hub):
    need(isinstance(rows,list) and len(rows)==82, "historical candidate checkpoint count")
    need(isinstance(plans,list) and len(plans)==82, "historical context plan count")
    need(isinstance(inventory,list) and len(inventory)==461, "historical inventory count")
    keys = {}
    components, samples, source_paths, path_components = set(), {}, {}, {}
    for r in rows:
        sid,cid,comp,rel,h = (r[k] for k in ("sample_id","checkpoint_id","component_id","source_path","history_sha256"))
        need(all(id_ok(x) for x in (sid,cid,comp)) and hex64(h), "bad historical candidate metadata")
        relative_source(rel)
        key=(sid,cid)
        need(key not in keys, "duplicate historical checkpoint")
        keys[key]=(comp,h)
        components.add(comp)
        need(samples.setdefault(sid,(rel,comp))==(rel,comp), "sample has multiple components or source paths")
        need(source_paths.setdefault(rel,sid)==sid, "source has multiple sample IDs")
        need(path_components.setdefault(rel,comp)==comp, "source shared across components")
    need(len(components)==52 and len(samples)==53, "historical component/file count not as expected")
    need(sum(len(r["visual_question_indices"]) for r in rows)==320, "historical visual-index count mismatch")
    pk={}
    for r in plans:
        key=(r["sample_id"],r["checkpoint_id"])
        need(key not in pk, "duplicate historical context checkpoint")
        pk[key]=(r["component_id"],r["history_sha256"])
    need(pk==keys, "historical eligibility and context identity mismatch")
    need(old_summary.get("candidate_checkpoints")==82
         and old_summary.get("candidate_components")==52
         and old_summary.get("source_json_files_read")==53, "historical context summary mismatch")
    by_path={}
    for r in inventory:
        rel=r["path"]
        need(isinstance(rel,str) and rel not in by_path, "duplicate inventory path")
        by_path[rel]=r
    entries=[]
    seen_targets=set()
    total_bytes=0
    for sid,(rel,comp) in sorted(samples.items()):
        need(rel in by_path,"candidate source missing from pinned inventory")
        r=by_path[rel]; size=r["bytes"]; expected=r["sha256"]
        need(type(size)==int and 0<size<=256*1024*1024 and hex64(expected),"invalid source inventory receipt")
        path,final=file_identity(hub,rel,size)
        need(final not in seen_targets,"duplicate canonical source target")
        seen_targets.add(final)
        entries.append(dict(path=path, sha256=expected, sample_id=sid, component_id=comp,
                            domain="agent/gui",prior_status="known_development"))
        total_bytes+=size
    # The proposed prior_status is based on a known historical component,
    # not a certificate that all source checkpoints were scored previously.
    return entries, total_bytes

def run(args):
    need(os.environ.get("HF_HUB_OFFLINE")=="1","set HF_HUB_OFFLINE=1")
    root=Path(args.repo).expanduser().resolve(strict=True)
    review=Path(args.review_dir).expanduser().resolve(strict=True)
    if args.hub_cache:
        hub=Path(args.hub_cache).expanduser().resolve(strict=True)
    else:
        from huggingface_hub.constants import HF_HUB_CACHE
        hub=Path(HF_HUB_CACHE).expanduser().resolve(strict=True)
    out=root/"results"/"step33"/"bamo_step54b1_0_scope_candidate_v1"
    target=(root/"results"/"step33"/"bamo_step54b1_0_wma_structure_v1").resolve()
    need(not out.exists() and not target.exists(),"candidate/actual output already exists; preserve it")
    sh,ph=verify_bundle(review,Path(args.review_zip).expanduser())
    er,eh=pinned_member(root,"worldmemarena_eligibility_lock_v1","candidate_checkpoints_private.json")
    inv,ih=pinned_member(root,"worldmemarena_inventory_v2","source_files.json")
    plans,ch=pinned_member(root,"worldmemarena_context_plan_v1","requests_private.json")
    cs,shist=pinned_member(root,"worldmemarena_context_plan_v1","summary.json")
    entries,bytes_total=build_entries(er,inv,plans,cs,hub)
    evidence={
        "historical_manifest_pins":PINS,
        "metadata_member_pins":{"candidate_checkpoints_private.json":eh,
          "source_files.json":ih,"requests_private.json":ch,"context_summary.json":shist},
        "restriction":"All 53 source trajectories in the previous 52-component GUI panel are proposed as wholly development-only; v3 would read all checkpoints in those JSON sources, not only previously scored checkpoints. Existing independent holdouts must be excluded by scope steward; no assumption of complete prior exposure. Candidate only.",
        "actual_source_hashes_not_recomputed":True
    }
    scope={
        "schema":"bamo-step54b1-0-scope-v1","source_revision":REV,
        "license":"CC BY-NC 4.0",
        "prior_exposure_provenance":json.dumps(evidence,sort_keys=True,separators=(",",":")),
        "entries":entries,
    }
    out.mkdir(parents=False,exist_ok=False)
    out.chmod(0o700)
    scope_path=out/"scope_candidate_private.json"
    dump(scope_path,scope)
    scope_sha=digest(scope_path)
    approval=json.loads((review/"step54b1_0_approval_TEMPLATE.json").read_bytes())
    approval.update(protocol_sha256=ph,script_sha256=sh,scope_sha256=scope_sha,
                    output_directory=str(target))
    need(approval.get("reviewer_record") is None and all(
        approval.get(k) is False for k in ("mentor_review_completed","known_development_only_attested",
            "holdout_excluded_attested","local_revision_and_noncommercial_permission_reviewed",
            "question_hash_only_decode_authorized","single_structure_run_authorized")),
         "template unexpectedly grants authority")
    dump(out/"approval_UNAUTHORIZED_TEMPLATE.json",approval)
    summary=dict(status="step54b1_0_scope_candidate_prepared_review_pending",
        script_sha256=sh,protocol_sha256=ph,scope_candidate_sha256=scope_sha,
        scope_builder_sha256=digest(Path(__file__)),source_revision=REV,
        historical_receipt_manifest_pins=PINS,
        historical_candidate_checkpoints=82,historical_panel_components=52,
        proposed_complete_source_trajectories=len(entries),historical_visual_question_indices=320,
        source_stat_checks=len(entries),source_expected_bytes_total=bytes_total,
        all_trajectory_checkpoints_in_proposed_scope=True,
        actual_number_of_WMA_checkpoints_unknown=True,
        prior_status_is_candidate_only=True, prior_hashes_copied_from_pinned_inventory=True,
        approval_all_attestations_false=True, scope_private=True,
        **FLAGS)
    dump(out/"summary.json",summary)
    dump(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})
    return {**summary,"candidate_manifest_sha256":digest(out/"manifest.json")}

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        hub=Path(tmp).resolve()
        root=hub/"datasets--LCZZZZ--WorldMemArena"/"snapshots"/REV
        inv=[];rows=[];plans=[]
        for i in range(53):
            rel=f"agent/gui/s{i}.json"
            p=root/rel
            p.parent.mkdir(parents=True,exist_ok=True)
            # Never decoded; only stat used by build_entries.
            p.write_bytes(b"opaque synthetic source")
            inv.append(dict(path=rel,bytes=23,sha256="a"*64))
        inv.extend(dict(path=f"unused/{i}.json",bytes=1,sha256="b"*64) for i in range(408))
        for i in range(82):
            sid=i%53
            r=dict(sample_id=f"s{sid}",checkpoint_id=f"c{i}",component_id=f"g{min(sid,51)}",
                   source_path=f"agent/gui/s{sid}.json",history_sha256="c"*64,
                   visual_question_indices=list(range(4 if i<74 else 3)))
            rows.append(r)
            plans.append({k:r[k] for k in ("sample_id","checkpoint_id","component_id","history_sha256")})
        old=dict(candidate_checkpoints=82,candidate_components=52,source_json_files_read=53)
        entries,n=build_entries(rows,inv,plans,old,hub)
        need(len(entries)==53 and n==53*23,"synthetic size or count failure")
        bad=[dict(p) for p in plans]
        bad[0]["component_id"]="wrong"
        try:build_entries(rows,inv,bad,old,hub)
        except ValueError:pass
        else:raise ValueError("bad historical identity accepted")
        inv[0]["bytes"]=24
        try:build_entries(rows,inv,plans,old,hub)
        except ValueError:pass
        else:raise ValueError("bad source stat accepted")
        try:relative_source("agent/gui/../outside.json")
        except ValueError:pass
        else:raise ValueError("unsafe source path accepted")
    return dict(status="step54b1_0_scope_candidate_self_test_passed",
                synthetic_components=52,synthetic_source_files=53,
                historical_identity_guard=True,source_size_guard=True,path_guard=True,
                **FLAGS)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["self-test","prepare"])
    ap.add_argument("--repo",default="~/Documents/GitHub/BAMO")
    ap.add_argument("--review-dir",default="~/Downloads/BAMO_Step54B1_0_Review_v3")
    ap.add_argument("--review-zip",default="~/Downloads/BAMO_Step54B1_0_PreLock_Review_v3.zip")
    ap.add_argument("--hub-cache",default=None)
    a=ap.parse_args()
    try:
        result=self_test() if a.command=="self-test" else run(a)
        print(json.dumps(result,indent=2,ensure_ascii=False))
    except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as e:
        raise SystemExit("STEP54B1.0 SCOPE STOPPED: "+str(e))

if __name__=="__main__":
    main()
