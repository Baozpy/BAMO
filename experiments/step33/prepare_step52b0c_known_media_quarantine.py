#!/usr/bin/env python3
"""Step52B.0C: seal a conservative known-media quarantine, locally.
No image/QA payload, endpoint outcome, model, or network access. The
historical hash coverage is deliberately incomplete and never certifies
future independence. All 573 fingerprinted CaptionQA components are blocked,
including the 160 previously locked components and 413 structural-only ones.
Run from BAMO root; do not upload the private registry members.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

BASE = Path("results/step33")
OUT = BASE / "bamo_step52b0c_known_media_quarantine_v1"
SCRIPTS = Path("experiments/step33")
C2 = SCRIPTS / "prepare_step48c2_captionqa_intake.py"
C3 = SCRIPTS / "prepare_step48c3_captionqa_panel_lock.py"
C2_SHA = "f39d696435b22a4d46e816f101f3c2796c092ada5a2a4a137c433f393e922e5d"
C3_SHA = "7558e1e29f9a53d6f9e1b99da306cfe688ee95545d804d62f936233d31263bc4"
AUDIT = BASE / "captionqa_step48c2_structure_media_audit_v1"
AUDIT_PIN = "5a23673a25eaaafb749f857089f19d90bd5ec6b432bbeba72e300c3262e44316"
PANELS = {
    "step48c3": (BASE / "captionqa_step48c3_panel_lock_v1",
                 "78255794e29e90dee482692c54687b4b56369dfac8f1f7e2ee6df30b719da69d", 100),
    "step49c": (BASE / "captionqa_step49c_joint_write_development_v1",
                "e4b4ac4e3085389103f5a3ffd49262bfc8fa40a917c23944e05b5eda573c6ec5", 24),
    "step49d2": (BASE / "captionqa_step49d2_joint_write_development_v1",
                 "d9cc1e8e90d26c6357ffff0becbc27305c700435f4996e27b1730e6a74ecccd5", 36),
}
PRIOR_PINS = {
    "yanami_history": "77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91",
    "yanami_context": "590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8",
    "wma_media": "9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0",
    "wma_prior": "667e4372e738eb2518afef5934ff923b7ef46cc4a137474cf878329d0fddd370",
    "wma_context": "736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd",
    "memeye_target_media": "0c85a2a8c51cfa13a04aeab63a6a7302244371d76c8b283a01dd02b3cd6edff9",
}
EXPECTED_PRIOR = {"raw": 15566, "rgb": 15479, "M": 1966}
EXPECTED_ADDED = 573
EXPECTED_LOCKED = 160
KINDS = ("raw", "rgb", "M")
FIELDS = dict(raw="raw_sha256", rgb="rgb_sha256", M="M_sha256")
AUDIT_MEMBERS = {"summary.json", "structural_rows_private.json", "image_components_private.json"}
PANEL_MEMBERS = {"summary.json", "selection_private.json", "protocol.json"}
MEMBERS = {"summary.json", "protocol.json", "hash_index_private.json", "captionqa_components_private.json"}
FLAGS = dict(
    model_calls=0, judge_calls=0, network_requests=0, network_downloads=0,
    new_sketch_writes=0, endpoint_model_calls=0, prior_endpoint_values_read=0,
    answer_key_values_decoded=0, question_text_values_read=0,
    image_pixels_decoded=0, raw_or_rendered_images_exported=False,
    raw_or_derived_qa_exported=False, original_results_changed=False,
    original_labels_changed=False, source_dataset_modified=False,
    source_data_selected=False, samples_assigned_to_splits=0,
    complete_prior_exposure_certified=False, historical_independence_certified=False,
    semantic_or_near_duplicate_overlap_checked=False, pretraining_exposure_certified=False,
    source_license_certified=False, independent_human_gold=False,
    large_sample_collection_authorized=False, endpoint_inference_authorized=False,
    calibration_authorized=False, evaluation_authorized=False, prospective_evidence=False,
    primary_evaluated=False, risk_guarantee_claimed=False,
)

def need(value, msg):
    if not value:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def enc(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def unique_pairs(pairs):
    d = {}
    for k, v in pairs:
        need(k not in d, "Duplicate JSON key")
        d[k] = v
    return d

def dec(b):
    return json.loads(b, object_pairs_hook=unique_pairs)

def hexhash(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None

def read(p):
    need(p.is_file() and not p.is_symlink(), "Missing/unsafe file: " + str(p))
    return p.read_bytes()

def checked_member_set(folder, pin, names):
    need(folder.is_dir() and not folder.is_symlink(), "Missing/unsafe directory: " + str(folder))
    manifest = read(folder / "manifest.json")
    need(hexhash(pin) and sha(manifest) == pin, "Manifest pin mismatch: " + str(folder))
    m = dec(manifest)
    need(isinstance(m, dict) and set(m) == names and
         {p.name for p in folder.iterdir()} == names | {"manifest.json"},
         "Unexpected members: " + str(folder))
    out = {}
    for name in sorted(names):
        b = read(folder / name)
        need(hexhash(m[name]) and sha(b) == m[name], "Member pin mismatch: " + name)
        out[name] = b
    return out

def pinned_module(root, rel, pin, name):
    p = root / rel
    need(sha(read(p)) == pin, "Source script pin mismatch: " + str(rel))
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def counts(sets):
    return {k: len(sets[k]) for k in KINDS}

def combine(prior, by_id, selections, expected_counts):
    """Validate metadata joins, distinguish locked from structural-only, union hash namespaces."""
    need(set(prior) == set(KINDS), "Prior hash namespaces mismatch")
    for k in KINDS:
        need(isinstance(prior[k], set) and all(hexhash(h) for h in prior[k]), "Invalid prior hash")
    need(set(selections) == set(expected_counts), "Panel names mismatch")
    membership = {}
    for step in sorted(selections):
        rows = selections[step]
        need(isinstance(rows, list) and len(rows) == expected_counts[step], "Panel count: " + step)
        for item in rows:
            cid = item["component_sha256"]
            need(cid in by_id and cid not in membership, "Unknown or repeated locked component")
            r = by_id[cid]
            need(all(item[k] == r[k] for k in
                     ("domain", "row_index_zero_based", *FIELDS.values())), "Locked fingerprint join mismatch")
            membership[cid] = step
    fresh = {k: set() for k in KINDS}
    private = []
    for cid, r in sorted(by_id.items()):
        need(hexhash(cid) and r["component_sha256"] == cid, "Invalid component identity")
        hashes = {k: r[field] for k, field in FIELDS.items()}
        for k, h in hashes.items():
            need(hexhash(h) and h not in fresh[k], "Duplicate or invalid CaptionQA fingerprint")
            fresh[k].add(h)
        private.append(dict(component_sha256=cid, domain=r["domain"], hashes=hashes,
                            exposure_scope=membership.get(cid, "structural_only_conservative_quarantine")))
    # Original C2 audit certified zero exact overlap for the fingerprinted subset.
    need(not any(prior[k] & fresh[k] for k in KINDS), "Unexpected overlap with pinned C2 prior")
    union = {k: sorted(prior[k] | fresh[k]) for k in KINDS}
    return union, private, membership

def protocol():
    return dict(
        stage="Step52B.0C",
        scope="Known historical exact fingerprints, not a complete history or clean-test certificate.",
        source_scripts={str(C2): C2_SHA, str(C3): C3_SHA},
        prior_source_manifests=PRIOR_PINS,
        captionqa_audit_manifest=AUDIT_PIN,
        captionqa_locked_panel_manifests={k: v[1] for k, v in PANELS.items()},
        conservative_policy="Quarantine all 573 fingerprinted CaptionQA structural components; all 160 previously locked retained even if rejected or never evaluated. Remaining 413 were structural-only within these locks, not proven never observed.",
        uncovered="84 other CaptionQA rows without fingerprints, unrecorded historical exposures, other metadata-only sources, re-encoded/cropped/rescaled near duplicates not caught by existing exact keys, model pretraining.",
        fingerprint_namespaces={"raw": "SHA256 original bytes",
            "rgb": "existing RGBv1 SHA256 (EXIF transpose, RGB conversion, dimensions plus pixels)",
            "M": "exact SHA256 pinned Step31 encoded M JPEG"},
        next_screening="Match in respective namespaces; quarantine any hit and all joined components. Later add source identity, near-duplicate screening and exposure reconciliation before certifying a test split.",
        output_policy="Private hashes and component records stay local; summary counts and manifest digest only may be shared.",
        all_splits_pending=True, **FLAGS)

def publish(folder, files):
    need(not folder.exists() and not folder.is_symlink(), "Output already exists; use verify, no overwrite")
    need(set(files) == MEMBERS, "Unexpected output membership")
    folder.parent.mkdir(parents=True, exist_ok=True)
    manifest = enc({k: sha(v) for k, v in sorted(files.items())})
    with tempfile.TemporaryDirectory(prefix=".step52b0c-", dir=folder.parent) as temp:
        staging = Path(temp) / "sealed"
        staging.mkdir(mode=0o700)
        for name, b in {**files, "manifest.json": manifest}.items():
            p = staging / name
            with p.open("xb") as f:
                f.write(b)
                f.flush()
                os.fsync(f.fileno())
            p.chmod(0o600)
        checked_member_set(staging, sha(manifest), MEMBERS)
        need(not folder.exists() and not folder.is_symlink(), "Output appeared during build")
        staging.rename(folder)
    return sha(manifest)

def build(root, confirm):
    need(confirm and os.environ.get("HF_HUB_OFFLINE") == "1", "Require local noncommercial confirmation and HF_HUB_OFFLINE=1")
    need(not (root / OUT).exists(), "Output already exists; use verify")
    c2 = pinned_module(root, C2, C2_SHA, "_bamo52b0c_c2")
    c3 = pinned_module(root, C3, C3_SHA, "_bamo52b0c_c3")
    _, _, old, provenance = c2.known_prior(root)
    prior = {k: old[k] for k in KINDS}
    need(counts(prior) == EXPECTED_PRIOR and provenance["prior_unique_hashes"] == EXPECTED_PRIOR
         and provenance["prior_sources"] == PRIOR_PINS and provenance["pillow_version"] == "13.0.0",
         "Known prior inventory differs from previous terminal output")
    a = checked_member_set(root / AUDIT, AUDIT_PIN, AUDIT_MEMBERS)
    by_id = c3.validate(dec(a["structural_rows_private.json"]), dec(a["image_components_private.json"]),
                        dec(a["summary.json"]))
    need(len(by_id) == EXPECTED_ADDED, "Unexpected fingerprinted component count")
    selections = {}
    for k, (rel, pin, n) in PANELS.items():
        b = checked_member_set(root / rel, pin, PANEL_MEMBERS)
        selections[k] = dec(b["selection_private.json"])
    index, private, members = combine(prior, by_id, selections, {k: v[2] for k, v in PANELS.items()})
    need(len(members) == EXPECTED_LOCKED and counts(index) ==
         {k: EXPECTED_PRIOR[k] + EXPECTED_ADDED for k in KINDS}, "Registry counts mismatch")
    proto = protocol()
    summary = dict(
        status="step52b0c_known_media_quarantine_sealed_independence_pending",
        script_sha256=sha(Path(__file__).read_bytes()), protocol_sha256=sha(enc(proto)),
        prior_provenance=provenance, prior_unique_hashes=counts(prior),
        captionqa_source_rows=657, captionqa_fingerprinted_components=len(by_id),
        captionqa_rows_without_fingerprints=84,
        captionqa_locked_components_by_stage={k: len(v) for k, v in selections.items()},
        captionqa_union_locked_components=len(members),
        captionqa_structural_only_conservatively_blocked=len(by_id)-len(members),
        added_unique_hashes_by_namespace={k: len(index[k])-len(prior[k]) for k in KINDS},
        known_quarantine_unique_hashes=counts(index),
        raw_rgb_M_counts_are_not_additive_image_counts=True,
        private_output=True, **FLAGS)
    files = {"summary.json": enc(summary), "protocol.json":enc(proto),
             "hash_index_private.json":enc(index), "captionqa_components_private.json":enc(private)}
    pin = publish(root / OUT, files)
    print(json.dumps({**summary, "quarantine_manifest_sha256": pin}, indent=2))

def verify(root, pin):
    b = checked_member_set(root / OUT, pin, MEMBERS)
    s, p, ix, rows = (dec(b[n]) for n in
                      ("summary.json", "protocol.json", "hash_index_private.json", "captionqa_components_private.json"))
    need(s["script_sha256"] == sha(Path(__file__).read_bytes()) and p == protocol()
         and s["protocol_sha256"] == sha(b["protocol.json"]), "Registry protocol/script mismatch")
    need(set(ix) == set(KINDS) and all(isinstance(ix[k], list) and ix[k] == sorted(set(ix[k]))
         and all(hexhash(v) for v in ix[k]) for k in KINDS), "Registry index malformed")
    expected = {k: EXPECTED_PRIOR[k]+EXPECTED_ADDED for k in KINDS}
    need(counts(ix) == s["known_quarantine_unique_hashes"] == expected, "Registry size mismatch")
    need(len(rows)==EXPECTED_ADDED and len({r["component_sha256"] for r in rows}) == EXPECTED_ADDED,
         "Registry component count")
    lookup = {k:set(ix[k]) for k in KINDS}
    for r in rows:
        need(all(r["hashes"][k] in lookup[k] for k in KINDS), "Component omitted from registry")
    seen = {step:sum(r["exposure_scope"]==step for r in rows) for step in PANELS}
    need(seen == {k:v[2] for k,v in PANELS.items()} and
         sum(r["exposure_scope"]=="structural_only_conservative_quarantine" for r in rows)==413,
         "Exposure partition mismatch")
    need(all(s.get(k)==v for k,v in FLAGS.items()), "Registry scope flag changed")
    print(json.dumps({"status":"step52b0c_quarantine_replay_verified",
                      "quarantine_manifest_sha256":pin, "known_quarantine_unique_hashes":counts(ix),
                      "captionqa_locked_components":sum(seen.values()), **FLAGS}, indent=2))

def self_test():
    def h(x): return sha(x.encode())
    prior = {k:{h("prior"+k)} for k in KINDS}
    rows = {}
    for i in range(2):
        cid = h(str(i))
        rows[cid] = dict(component_sha256=cid, domain="synthetic", row_index_zero_based=i,
                         **{f:h(k+str(i)) for k,f in FIELDS.items()})
    chosen = list(rows.values())[0]
    ix, private, ids = combine(prior, rows, {"test":[chosen]}, {"test":1})
    need(counts(ix)=={k:3 for k in KINDS} and len(private)==2 and len(ids)==1, "Synthetic union")
    def rejects(fn):
        try: fn()
        except ValueError: return
        raise ValueError("Tamper/collision was accepted")
    rejects(lambda:combine(prior, rows, {"a":[chosen],"b":[chosen]}, {"a":1,"b":1}))
    bad = dict(chosen, raw_sha256=h("wrong"))
    rejects(lambda:combine(prior, rows, {"test":[bad]}, {"test":1}))
    collision = {k:set(v) for k,v in prior.items()}
    collision["raw"].add(chosen["raw_sha256"])
    rejects(lambda:combine(collision, rows, {"test":[chosen]}, {"test":1}))
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)/"fixture"
        files={k:enc([k]) for k in MEMBERS}
        pin = publish(out, files)
        need(checked_member_set(out,pin,MEMBERS)==files, "Synthetic seal replay")
        rejects(lambda:publish(out, files))
        (out/"summary.json").write_bytes(b"tampered")
        rejects(lambda:checked_member_set(out,pin,MEMBERS))
    print(json.dumps(dict(status="step52b0c_known_media_quarantine_self_test_passed",
                          synthetic_component_count=2, disjoint_lock_guard=True,
                          fingerprint_join_guard=True, prior_collision_guard=True,
                          sealed_replay_and_tamper_guard=True, no_overwrite_guard=True,
                          real_history_opened=False, script_sha256=sha(Path(__file__).read_bytes()),
                          **FLAGS), indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action", required=True)
    sub.add_parser("self-test")
    lock=sub.add_parser("build")
    lock.add_argument("--confirm-local-noncommercial-research", action="store_true")
    check=sub.add_parser("verify")
    check.add_argument("--quarantine-manifest", required=True)
    args=ap.parse_args()
    if args.action=="self-test": self_test()
    elif args.action=="build": build(Path.cwd(), args.confirm_local_noncommercial_research)
    else: verify(Path.cwd(), args.quarantine_manifest)

if __name__=="__main__":
    try: main()
    except (ValueError, OSError, KeyError, TypeError) as e:
        sys.exit("QUARANTINE STOPPED: "+str(e))
