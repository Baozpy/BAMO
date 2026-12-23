#!/usr/bin/env python3
"""Step45C: lock image-only author packets after the sealed Step45B write run.
Collect all author submissions without reading notes, source QA or evaluating memory.
A separate blind image-only verifier must accept each item before inference.
"""
import argparse
import copy
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

BASE = Path("results/step33")
AUTHOR = BASE / "yanami_step45c_author_packets_v1"
SUBMITTED = BASE / "yanami_step45c_author_submissions_v1"
DESIGN = BASE / "yanami_step45a_onepass_prospective_design_v1"
WRITE_LOCK = BASE / "yanami_step45b_onepass_sketch_write_lock_v1"
WRITE_RUN = BASE / "yanami_step45b_onepass_sketch_write_run_v1"
DESIGN_PIN = "97f51ac6407215447e88dafbb4e47ab3660ffd9978f197320910d10b5041ac5a"
SELECTION_PIN = "48a2172577e70ccc326828c5c32be0275133b9ca176a53bd19677b5587c7a7c2"
WRITE_LOCK_PIN = "d98144cb9b6d06eb3d61a8a5df5a99ee19b81a624cc3856e8623ccd99fe4bc09"
WRITE_RUN_PIN = "39d6d3be1e4ea492a2db4ec86d28ad60b4e70f5960e39e7cd86742cd5ad78ba6"
WRITER_SCRIPT = "b48e62bbe7249c7b374cab55d27cf39fda9b0f3a7af3b9a0b7e13c44c0954cb8"
PARENT_AUTHOR_SCRIPT = "c7c12dcda26387cdd97893134bb69f2d367fd9ef25e252efeec67bba3bca0fca"
WRITER_REL = "experiments/step33/run_step45b_onepass_sketch_write.py"
AUTHOR_REL = "experiments/step33/prepare_step41a_visual_pairs.py"
ROLES = ("A", "B")
BATCHES = tuple(f"{r}{i:02d}" for r in ROLES for i in range(1, 7))
N, K = 150, 25
MAX_ENDPOINTS = 596
M_PAYLOAD_BYTES = 12594692
WRITER_BODY_BYTES = 16948416
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0,
             network_downloads=0, source_qa_values_read=0, test_qa_read=0,
             new_pool_histories_decoded=0, sketch_values_decoded=0,
             step43_outcome_artifacts_read=0, primary_evaluated=False,
             primary_positive_evidence=False, per_query_routes_locked=False, endpoint_inference_authorized=False,
             sketch_values_exported=0, prior_score_values_exported=0,
             original_results_changed=False, method_frozen_for_new_test=True,
             inference_authorized=False, evaluation_authorized=False,
             prospective_evidence=False, independent_human_gold=False,
             calibration_authorized=False, risk_guarantee_claimed=False,
             context_truncation_certified=False,
             complete_prior_exposure_certified=False)
HEX = re.compile(r"[0-9a-f]{64}")

def need(condition, message):
    if not condition:
        raise ValueError(message)

def enc(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def own():
    return sha(Path(__file__).read_bytes())

def is_hash(h):
    return isinstance(h, str) and HEX.fullmatch(h) is not None

def strict_json(raw):
    def pairs(xs):
        out = {}
        for k, v in xs:
            need(k not in out, "Duplicate JSON key: " + k)
            out[k] = v
        return out
    def bad_constant(s):
        raise ValueError("Invalid JSON constant: " + s)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)

def checked(path, pin):
    need(path.is_file() and not path.is_symlink(), "Missing or unsafe " + str(path))
    raw = path.read_bytes()
    need(sha(raw) == pin, "SHA mismatch: " + str(path))
    return raw

def module(root, rel, pin):
    p = root / rel
    ns = dict(__name__="pinned_step45c_dependency", __file__=str(p))
    exec(compile(checked(p, pin), str(p), "exec"), ns)
    return SimpleNamespace(**ns)

def archive_name(batch):
    return "step45c_author_" + batch + "_only.zip"

def submission_name(batch):
    return "step45c_author_" + batch + ".json"

def archive(blobs):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, raw in sorted(blobs.items()):
            z.writestr(zipfile.ZipInfo(n), raw)
    return out.getvalue()

def seal(dest, blobs):
    need(not dest.is_symlink() and "manifest.json" not in blobs, "Unsafe stage")
    need(all(Path(n).name == n for n in blobs), "Unsafe member")
    data = dict(blobs)
    data["manifest.json"] = enc({n: sha(raw) for n, raw in blobs.items()})
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as td:
            p = Path(td) / "stage"
            p.mkdir()
            for n, raw in data.items():
                (p / n).write_bytes(raw)
            p.rename(dest)
    need(dest.is_dir() and {p.name for p in dest.iterdir()} == set(data)
         and all((dest/n).is_file() and not (dest/n).is_symlink()
                 and (dest/n).read_bytes() == raw for n, raw in data.items()),
         "Existing stage differs; preserved")
    return sha(data["manifest.json"])

def read_stage(dest, pin):
    need(is_hash(pin) and dest.is_dir() and not dest.is_symlink(), "Invalid stage or pin")
    manifest = strict_json(checked(dest / "manifest.json", pin))
    need(isinstance(manifest, dict) and "manifest.json" not in manifest
         and all(Path(n).name == n and n not in (".", "..") and is_hash(h)
                 for n, h in manifest.items()), "Manifest schema")
    need({p.name for p in dest.iterdir()} == set(manifest) | {"manifest.json"},
         "Unsealed or missing stage member")
    return {n: checked(dest/n, h) for n, h in manifest.items()}

def layout(selection):
    """One preassigned target per component per author role, no substitution."""
    need(set(selection) == {f"R{i:03d}" for i in range(1, N+1)}, "Component IDs")
    need(len({x["plan"]["component_id"] for x in selection.values()}) == N,
         "Component uniqueness")
    groups = {b: {} for b in BATCHES}
    ids, paths = set(), set()
    hashes = {f: set() for f in ("M_sha256", "L_sha256", "raw_sha256", "rgb_sha256")}
    for ep, x in sorted(selection.items()):
        need(x["episode"] == ep and set(x["targets"]) == set(ROLES), "Target pair")
        for role in ROLES:
            t = x["targets"][role]
            b, pos, rid = t["author_batch"], t["author_position"], t["author_id"]
            need(b in groups and b.startswith(role) and type(pos) is int and 0 <= pos < K
                 and pos not in groups[b], "Locked author position")
            need(isinstance(rid, str) and re.fullmatch(r"[a-f0-9]{24}", rid)
                 and rid not in ids and t["path"] not in paths, "Duplicate target/ID")
            ids.add(rid)
            paths.add(t["path"])
            for h, seen in hashes.items():
                need(is_hash(t[h]) and t[h] not in seen, "Duplicate or invalid " + h)
                seen.add(t[h])
            need(t["correct_position"] in ("A", "B")
                 and type(t["M_bytes"]) is int and t["M_bytes"] > 0, "Target fields")
            groups[b][pos] = dict(
                id=rid, episode=ep, role=role, alias=t["alias"], path=t["path"],
                M_sha256=t["M_sha256"], M_bytes=t["M_bytes"],
                correct_position=t["correct_position"], author_position=pos,
                scenario=x["plan"]["scenario"])
    need(len(ids) == 2*N and all(set(g) == set(range(K)) for g in groups.values()),
         "Incomplete planned packet")
    for r in ROLES:
        keys = Counter(t["correct_position"] for b, g in groups.items()
                       if b.startswith(r) for t in g.values())
        need(keys == {"A": N//2, "B": N//2}, "Locked option position imbalance")
    pair_batches = {}
    for b, rows in groups.items():
        for t in rows.values():
            need(b not in pair_batches.setdefault(t["episode"], set()), "Pair shares author packet")
            pair_batches[t["episode"]].add(b)
    need(len(pair_batches) == N and all(len(bs) == 2 for bs in pair_batches.values()), "Pair packet separation")
    return {b: [g[i] for i in range(K)] for b, g in groups.items()}

def make_packets(selection, images, rules):
    groups = layout(selection)
    need(set(images) == {t["M_sha256"] for g in groups.values() for t in g},
         "Exact M image coverage")
    files, refs = {}, {}
    for batch, targets in groups.items():
        items, blobs, binds = [], {}, {}
        for t in targets:
            rid = t["id"]
            raw = images[t["M_sha256"]]
            need(raw[:2] == b"\xff\xd8" and len(raw) == t["M_bytes"]
                 and sha(raw) == t["M_sha256"], "Exact M image payload")
            path = f"images/{rid}.jpg"
            items.append(dict(id=rid, image=path))
            blobs[path] = raw
            binds[rid] = {k:v for k,v in t.items() if k != "id"}
        packet = enc(dict(instructions=rules, return_filename=submission_name(batch),
                          items=items))
        psha = sha(packet)
        template = dict(reviewer="", provenance="model_assisted", packet_sha256=psha,
                        items=[dict(id=x["id"], status="", question="", correct="",
                                    foil="", evidence="") for x in items])
        blobs["review_packet.json"] = packet
        blobs["submission_template.json"] = enc(template)
        zipped = archive(blobs)
        files[archive_name(batch)] = zipped
        refs[batch] = dict(packet_sha256=psha, archive_sha256=sha(zipped), bindings=binds)
        verify_archive(zipped, batch, refs[batch], rules)
    return files, refs

def verify_archive(zipped, batch, ref, rules):
    need(sha(zipped) == ref["archive_sha256"], "Archive hash")
    ordered = sorted(ref["bindings"], key=lambda r:ref["bindings"][r]["author_position"])
    expected = {f"images/{r}.jpg" for r in ordered} | {
        "review_packet.json", "submission_template.json"}
    with zipfile.ZipFile(io.BytesIO(zipped)) as z:
        need(z.testzip() is None and len(z.namelist()) == K+2
             and set(z.namelist()) == expected, "Image-only archive member coverage")
        raw = z.read("review_packet.json")
        packet = strict_json(raw)
        need(sha(raw) == ref["packet_sha256"] and packet == {
            "instructions": rules, "return_filename": submission_name(batch),
            "items": [dict(id=r, image=f"images/{r}.jpg") for r in ordered]},
            "Public packet leaked or changed")
        expected_template = dict(
            reviewer="", provenance="model_assisted", packet_sha256=sha(raw),
            items=[dict(id=r, status="", question="", correct="", foil="", evidence="")
                   for r in ordered])
        need(strict_json(z.read("submission_template.json")) == expected_template,
             "Public template leaked or changed")
        for r in ordered:
            image = z.read(f"images/{r}.jpg")
            t = ref["bindings"][r]
            need(len(image) == t["M_bytes"] and sha(image) == t["M_sha256"],
                 "Archive image binding")

def sealed_writer(root, b):
    """Validate all writer files by hash, NOT by parsing note/response values."""
    data, r = b.tree_reader(root / WRITE_RUN, WRITE_RUN_PIN)
    s = r("summary.json")
    need(s["status"] == "step45b_onepass_sketch_write_complete_authoring_pending"
         and s["design_manifest_sha256"] == DESIGN_PIN
         and s["write_lock_manifest_sha256"] == WRITE_LOCK_PIN
         and s["script_sha256"] == WRITER_SCRIPT
         and (s["components"], s["target_images"], s["write_attempts"],
              s["stored_sketches"]) == (N, 2*N, 2*N, 298)
         and s["write_status_counts"] == {"stored": 298, "over_byte_cap": 2}
         and s["generation_status_counts"] == {"generated": 300}
         and s["components_two_notes"] == 149 and s["components_one_note"] == 0
         and s["components_no_notes"] == 1 and s["interrupted_without_receipt"] == 0
         and s["future_S_feasible_targets_by_budget"] == [298, 298, 298]
         and s["exact_cap2_M_fit_targets"] == 298 and s["exact_cap2_M_infeasible_targets"] == 2
         and s["forced_BASE_note_status_counts"] == {"stored": 2}
         and s["cap2_movable_S_M_targets"] == 296 and s["cap_index"] == 2
         and s["writer_request_M_payload_bytes"] == M_PAYLOAD_BYTES
         and s["writer_request_serialized_body_bytes"] == WRITER_BODY_BYTES
         and s["model_calls"] == s["new_sketch_writes"] == 2*N
         and s["endpoint_inference_authorized"] is False and s["primary_evaluated"] is False
         and s["note_failures_preserved_without_replacement"] is True
         and s["write_authorized"] is True and s["evaluation_authorized"] is False
         and s["author_export_authorized"] is False
         and all(s[field] == 0 for field in (
             "new_question_values_read", "new_answer_keys_read", "author_submissions_read",
             "source_qa_values_read", "test_qa_read", "network_downloads", "step43_outcome_artifacts_read")),
         "Writer-before-author gate")
    need(r("authorization.json") == b.auth(DESIGN_PIN, WRITE_LOCK_PIN, 2*N),
         "Writer authorization")
    ld, lr = b.tree_reader(root / WRITE_LOCK, WRITE_LOCK_PIN)
    jobs = lr("jobs_private.json")
    need(set(ld) == {"protocol.json", "jobs_private.json", "summary.json"}
         and len(jobs) == 2*N and len({j["group"] for j in jobs}) == 2*N,
         "Writer job coverage")
    wanted = {"authorization.json", "summary.json", "sketches_private.json",
              "write_results_private.json"}
    for j in jobs:
        key = j["group"]
        ip, rp = f"write/intents/{key}.json", f"write/receipts/{key}.json"
        wanted.update((ip, rp))
        need(r(ip) == dict(cell=key, model=b.TAG, digest=b.DIGEST,
                           request_sha256=j["request_sha256"]), "Writer intent")
        # Receipt bytes are hash-checked above; candidate answers are not decoded.
    need(set(data) == wanted and len(wanted) == 4+4*N, "Writer journal coverage")
    return jobs

def prepare(root, limit):
    need(os.environ.get("HF_HUB_OFFLINE") == "1", "Set HF_HUB_OFFLINE=1")
    need(limit == 2*N, "Explicit authorization to export 300 images required")
    need(not (root/SUBMITTED).exists() and not any(
        any((root/BASE).glob(f"yanami_step45{stage}_*")) for stage in "defghi"),
        "Later artifacts already exist; preserve prior author lock")
    b = module(root, WRITER_REL, WRITER_SCRIPT)
    a = module(root, AUTHOR_REL, PARENT_AUTHOR_SCRIPT)
    jobs = sealed_writer(root, b)
    # Recreate writer-lock M/L bytes from cached historical pixels; no API calls.
    m = b.dependencies(root)
    x = b.check_lock(root, m, DESIGN_PIN, WRITE_LOCK_PIN)
    need(jobs == x.jobs, "Writer lock replay")
    _, read = b.tree_reader(root / DESIGN, DESIGN_PIN)
    selection = read("selection_private.json")
    need(sha(enc(selection)) == SELECTION_PIN, "Frozen selection")
    images = {}
    for j in x.jobs:
        t = selection[j["episode"]]["targets"][j["role"]]
        need(all(j[k] == t[k] for k in ("alias", "path", "M_sha256", "M_bytes",
                                        "L_sha256", "L_bytes", "raw_sha256", "rgb_sha256")),
             "Target/locked writer join")
        images[j["M_sha256"]] = b.verify_body(m, x.bodies[j["group"]], j)
    need(len(images) == 2*N and sum(len(v) for v in images.values()) == M_PAYLOAD_BYTES, "Exact writer M payload total")
    files, refs = make_packets(selection, images, a.RULES)
    protocol = dict(
        version="step45c_image_only_authoring_v1", design_manifest_sha256=DESIGN_PIN,
        write_lock_manifest_sha256=WRITE_LOCK_PIN, write_run_manifest_sha256=WRITE_RUN_PIN,
        selection_sha256=SELECTION_PIN, script_sha256=own(), writer_script_sha256=WRITER_SCRIPT,
        author_rules_source_sha256=PARENT_AUTHOR_SCRIPT, rules_sha256=sha(a.RULES.encode()),
        author_batches=list(BATCHES), slots_per_batch=K,
        scope="All locked M images including failed sketch. No note contents, history, "
              "source QA, paired image identity, alias, key position, or earlier scores exported.",
        next_gate="Independent-session image-only verification. Author abstention is preserved. "
                  "Complete accepted pairs only; no rewriting, replacement, or inference.")
    summary = dict(status="step45c_image_only_author_packets_ready",
        design_manifest_sha256=DESIGN_PIN, write_lock_manifest_sha256=WRITE_LOCK_PIN,
        write_run_manifest_sha256=WRITE_RUN_PIN, selection_sha256=SELECTION_PIN,
        script_sha256=own(), components=N, target_images=2*N, author_packets=len(BATCHES),
        images_per_packet=K, exported_images=2*N, all_locked_targets_preserved=True,
        writer_m_payload_bytes_verified=sum(len(v) for v in images.values()),
        target_image_pixels_reencoded=2*N,
        writer_run_members_hash_verified=4+4*N, writer_run_note_values_semantically_replayed=False,
        author_export_authorized=True, new_answer_keys_read=0, author_submissions_read=0,
        author_archives={b:r["archive_sha256"] for b,r in refs.items()},
        packet_hashes={b:r["packet_sha256"] for b,r in refs.items()},
        later_generation_slots_upper=MAX_ENDPOINTS,
        frozen_design_generation_ceiling=4*N, **FLAGS)
    files.update({"bindings_private.json": enc(refs), "protocol.json": enc(protocol),
                  "summary.json": enc(summary)})
    pin = seal(root / AUTHOR, files)
    return dict(summary, author_manifest_sha256=pin)

def open_author(root, pin):
    data = read_stage(root / AUTHOR, pin)
    protocol = strict_json(data["protocol.json"])
    refs = strict_json(data["bindings_private.json"])
    summary = strict_json(data["summary.json"])
    a = module(root, AUTHOR_REL, PARENT_AUTHOR_SCRIPT)
    need(set(data) == {archive_name(b) for b in BATCHES} |
         {"protocol.json", "bindings_private.json", "summary.json"}
         and set(refs) == set(BATCHES)
         and protocol["design_manifest_sha256"] == DESIGN_PIN
         and protocol["write_lock_manifest_sha256"] == WRITE_LOCK_PIN
         and protocol["write_run_manifest_sha256"] == WRITE_RUN_PIN
         and protocol["selection_sha256"] == SELECTION_PIN
         and protocol["script_sha256"] == own()
         and protocol["rules_sha256"] == sha(a.RULES.encode())
         and summary["status"] == "step45c_image_only_author_packets_ready"
         and summary["author_export_authorized"] is True, "Author protocol binding")
    b = module(root, WRITER_REL, WRITER_SCRIPT)
    sealed_writer(root, b)
    _, read = b.tree_reader(root / DESIGN, DESIGN_PIN)
    sel = read("selection_private.json")
    need(sha(enc(sel)) == SELECTION_PIN, "Frozen selection")
    groups = layout(sel)
    for batch in BATCHES:
        expected = {t["id"]:{k:v for k,v in t.items() if k != "id"}
                    for t in groups[batch]}
        need(refs[batch]["bindings"] == expected
             and summary["packet_hashes"][batch] == refs[batch]["packet_sha256"]
             and summary["author_archives"][batch] == refs[batch]["archive_sha256"],
             "Author mapping replay")
        verify_archive(data[archive_name(batch)], batch, refs[batch], a.RULES)
    return data, refs

def validate(form, ref):
    need(isinstance(form, dict) and set(form) ==
         {"reviewer", "provenance", "packet_sha256", "items"}, "Submission schema")
    need(form["packet_sha256"] == ref["packet_sha256"]
         and isinstance(form["reviewer"], str) and form["reviewer"].strip()
         and form["provenance"] in ("model_assisted", "independent_human")
         and isinstance(form["items"], list), "Packet/reviewer/provenance")
    items = {}
    for row in form["items"]:
        need(isinstance(row, dict) and set(row) ==
             {"id", "status", "question", "correct", "foil", "evidence"}
             and all(isinstance(v, str) for v in row.values())
             and row["id"] not in items and row["evidence"].strip(), "Invalid item fields")
        q, c, f = (row[k].strip() for k in ("question", "correct", "foil"))
        if row["status"] == "abstain":
            need(not any((q,c,f)), "Abstention fields must be empty")
        else:
            need(row["status"] == "ok" and q.endswith("?") and c and f
                 and " ".join(c.casefold().split()) != " ".join(f.casefold().split()),
                 "Invalid question/choices")
        items[row["id"]] = row
    need(len(items) == K and set(items) == set(ref["bindings"]), "Missing or unexpected IDs")
    return items

def locate(folder, batch, ref):
    """Accept browser suffix copies only if exactly one distinct valid submission."""
    stem = Path(submission_name(batch)).stem
    regex = re.compile(re.escape(stem) + r"(?: ?\(\d+\))?\.json")
    candidates, rejected = {}, []
    for p in sorted(folder.iterdir()):
        if not regex.fullmatch(p.name):
            continue
        try:
            need(p.is_file() and not p.is_symlink(), "Unsafe candidate")
            raw = p.read_bytes()
            form = strict_json(raw)
            validate(form, ref)
            candidates.setdefault(sha(raw), (p, raw, form))
        except (ValueError, TypeError, KeyError, OSError) as ex:
            rejected.append(f"{p.name}: {ex}")
    need(len(candidates) == 1, f"{batch}: expected one distinct valid submission; "
         f"found {len(candidates)}; rejected={rejected}. Keep exactly the intended file.")
    return next(iter(candidates.values()))

def collect(root, pin, folder):
    need(os.environ.get("HF_HUB_OFFLINE") == "1", "Set HF_HUB_OFFLINE=1")
    need(folder.is_dir() and not folder.is_symlink(), "Submission folder")
    _, refs = open_author(root, pin)
    out, items, reviewers, pairs = {}, {}, {}, {}
    for batch in BATCHES:
        p, raw, form = locate(folder, batch, refs[batch])
        rows = validate(form, refs[batch])
        out[submission_name(batch)] = raw
        reviewers[batch] = dict(reviewer=form["reviewer"], provenance=form["provenance"],
                                sha256=sha(raw), file=p.name)
        for rid, row in rows.items():
            binding = refs[batch]["bindings"][rid]
            ep, role = binding["episode"], binding["role"]
            need(rid not in items and role not in pairs.setdefault(ep, {}),
                 "Repeated authored target")
            items[rid] = dict(author_batch=batch, **row, binding=binding)
            pairs[ep][role] = row["status"]
    need(len(items) == 2*N and len(pairs) == N
         and all(set(p) == set(ROLES) for p in pairs.values()), "Pair coverage")
    counts = dict(Counter(row["status"] for row in items.values()))
    complete = sum(all(v == "ok" for v in p.values()) for p in pairs.values())
    summary = dict(status="step45c_author_submissions_locked_verification_pending",
        author_manifest_sha256=pin, design_manifest_sha256=DESIGN_PIN,
        write_run_manifest_sha256=WRITE_RUN_PIN, script_sha256=own(), author_batches=len(BATCHES),
        author_submissions_read=len(BATCHES), planned_items=2*N,
        authored_questions=counts.get("ok", 0), author_abstentions=counts.get("abstain", 0),
        item_status_counts=counts, components=N, author_complete_pairs=complete,
        author_incomplete_pairs=N-complete, later_generation_slots_upper=min(4*complete, MAX_ENDPOINTS),
        frozen_design_generation_ceiling=4*N,
        verification_items_required=counts.get("ok", 0), reviewers=reviewers,
        semantic_verification_completed=False, author_answers_parsed=counts.get("ok", 0),
        no_rewriting_or_replacement=True, **FLAGS)
    # Original submission bytes plus canonical ID-joined private table.
    out.update({"authored_items_private.json":enc(items), "summary.json":enc(summary)})
    return dict(summary, author_submission_manifest_sha256=seal(root/SUBMITTED, out))

def writer_gate_selftest():
    summary = dict(status="step45b_onepass_sketch_write_complete_authoring_pending",
        design_manifest_sha256=DESIGN_PIN,write_lock_manifest_sha256=WRITE_LOCK_PIN,
        script_sha256=WRITER_SCRIPT,components=N,target_images=2*N,write_attempts=2*N,
        stored_sketches=298,write_status_counts={"stored":298,"over_byte_cap":2},
        generation_status_counts={"generated":300},components_two_notes=149,
        components_one_note=0,components_no_notes=1,interrupted_without_receipt=0,
        future_S_feasible_targets_by_budget=[298,298,298],exact_cap2_M_fit_targets=298,
        exact_cap2_M_infeasible_targets=2,forced_BASE_note_status_counts={"stored":2},
        cap2_movable_S_M_targets=296,cap_index=2,writer_request_M_payload_bytes=M_PAYLOAD_BYTES,
        writer_request_serialized_body_bytes=WRITER_BODY_BYTES,model_calls=2*N,new_sketch_writes=2*N,
        endpoint_inference_authorized=False,primary_evaluated=False,note_failures_preserved_without_replacement=True,
        write_authorized=True,evaluation_authorized=False,author_export_authorized=False,
        **{k:0 for k in ("new_question_values_read","new_answer_keys_read","author_submissions_read",
                         "source_qa_values_read","test_qa_read","network_downloads","step43_outcome_artifacts_read")})
    tag="mock-tag";digest="mock-digest"
    jobs=[dict(group=sha(enc(["group",i])),request_sha256=sha(enc(["request",i]))) for i in range(2*N)]
    authorization=dict(design_manifest_sha256=DESIGN_PIN,write_lock_manifest_sha256=WRITE_LOCK_PIN,
                       authorized_write_calls=2*N,authorized_judge_calls=0)
    decoded={"summary.json":summary,"authorization.json":authorization}
    members={**decoded,"sketches_private.json":None,"write_results_private.json":None}
    for j in jobs:
        k=j["group"]
        name=f"write/intents/{k}.json"
        decoded[name]=members[name]=dict(cell=k,model=tag,digest=digest,request_sha256=j["request_sha256"])
        members[f"write/receipts/{k}.json"]=None
    def tree(folder,pin):
        if folder==WRITE_RUN:
            need(pin==WRITE_RUN_PIN,"Mock writer pin")
            # All private note/receipt members are present, but decoding any
            # would raise here. Summary and intents are the only parsed values.
            return members,lambda n:decoded[n]
        need(folder==WRITE_LOCK and pin==WRITE_LOCK_PIN,"Mock lock pin")
        return {"protocol.json":None,"summary.json":None,"jobs_private.json":None},lambda n:{"jobs_private.json":jobs}[n]
    b=SimpleNamespace(tree_reader=tree,auth=lambda *args:authorization,TAG=tag,DIGEST=digest)
    need(sealed_writer(Path("."),b)==jobs,"Writer-before-author metadata gate")
    summary["new_answer_keys_read"]=1
    try:sealed_writer(Path("."),b)
    except ValueError:pass
    else:raise AssertionError("Writer question-order violation accepted")
    summary["new_answer_keys_read"]=0
    removed=next(k for k in members if k.startswith("write/receipts/"))
    del members[removed]
    try:sealed_writer(Path("."),b)
    except ValueError:pass
    else:raise AssertionError("Missing writer receipt accepted")
    return True

def selftest():
    # Actual JPEGs, 150 synthetic components, no model/real data.
    from PIL import Image
    selection, images = {}, {}
    for i in range(N):
        ep = f"R{i+1:03d}"
        targets = {}
        for ri, role in enumerate(ROLES):
            n = 2*i+ri
            buf = io.BytesIO()
            Image.new("RGB", (8,8), ((n%8)*32, ((n//8)%8)*32, ((n//64)%8)*32)).save(buf, format="JPEG", quality=100)
            raw = buf.getvalue()
            h = sha(raw)
            images[h] = raw
            targets[role] = dict(
                author_batch=f"{role}{i//K+1:02d}", author_position=i%K,
                author_id=sha(enc(["id",ep,role]))[:24], alias=f"I{ri+1}",
                path=f"PRIVATE/{ep}/{role}.jpg", M_sha256=h, M_bytes=len(raw),
                L_sha256=sha(enc(["L",ep,role])), raw_sha256=sha(enc(["raw",ep,role])),
                rgb_sha256=sha(enc(["rgb",ep,role])), correct_position="A" if i%2==0 else "B")
        selection[ep] = dict(episode=ep, plan=dict(component_id=f"PRIVATE_{ep}",scenario="mock"),
                             targets=targets)
    rules = "One image only; synthetic rules"
    files, refs = make_packets(selection, images, rules)
    need(make_packets(selection, images, rules) == (files, refs), "Deterministic archives")
    # Option key and alias mutations cannot affect any public archive.
    changed = copy.deepcopy(selection)
    for x in changed.values():
        for t in x["targets"].values():
            t["correct_position"] = "B" if t["correct_position"] == "A" else "A"
            t["alias"] = "PRIVATE_ALIAS"
    need(make_packets(changed, images, rules)[0] == files, "Private key/alias leaked")
    def rejected(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected rejection")
    bad = copy.deepcopy(images)
    k = next(iter(bad))
    bad[k] += b"bad"
    rejected(lambda:make_packets(selection,bad,rules))
    def form(batch):
        r = refs[batch]
        return dict(reviewer="Synthetic verifier",provenance="model_assisted",
            packet_sha256=r["packet_sha256"], items=[
            dict(id=k,status="ok",question="What color is the object?",
                 correct="red",foil="blue",evidence="Visible color.")
            for k in r["bindings"]])
    with TemporaryDirectory() as td:
        d = Path(td)
        s = form("A01")
        s["items"][0].update(status="abstain",question="",correct="",foil="",evidence="Unclear.")
        need(sum(r["status"]=="abstain" for r in validate(s,refs["A01"]).values())==1,
             "Abstention retained")
        t = copy.deepcopy(s);t["items"].pop()
        rejected(lambda:validate(t,refs["A01"]))
        t = copy.deepcopy(s);t["items"][1]["id"]=t["items"][0]["id"]
        rejected(lambda:validate(t,refs["A01"]))
        rejected(lambda:strict_json(b'{"x":1,"x":2}'))
        p = d/submission_name("A01")
        p.write_bytes(enc(s))
        q = d/"step45c_author_A01 (1).json"
        q.write_bytes(enc(s))
        need(locate(d,"A01",refs["A01"])[1]==enc(s),"Identical copy guard")
        t=copy.deepcopy(s);t["reviewer"]="Different reviewer"
        q.write_bytes(enc(t))
        rejected(lambda:locate(d,"A01",refs["A01"]))
        out=d/"output"
        pin=seal(out,files)
        need(read_stage(out,pin)==files,"Manifest replay")
        rejected(lambda:seal(out,{"changed":b"other"}))
        t=copy.deepcopy(s);t["packet_sha256"]="0"*64
        rejected(lambda:validate(t,refs["A01"]))
        # Mock only the already-tested sealed input loader; exercise real
        # collect, twelve complete packet joins and preservation of an abstention.
        root=d/"repo";(root/BASE).mkdir(parents=True);download=d/"downloads";download.mkdir()
        for batch in BATCHES:
            f=form(batch)
            if batch=="A01":
                f["items"][0].update(status="abstain",question="",correct="",foil="",evidence="Unclear.")
            (download/submission_name(batch)).write_bytes(enc(f))
        original=collect.__globals__["open_author"]
        old_offline=os.environ.get("HF_HUB_OFFLINE")
        try:
            collect.__globals__["open_author"]=lambda root,pin: (files,refs)
            os.environ["HF_HUB_OFFLINE"]="1"
            result=collect(root,"a"*64,download)
            need(result["author_batches"]==12 and result["author_submissions_read"]==12
                and result["authored_questions"]==299 and result["author_abstentions"]==1
                and result["author_complete_pairs"]==149 and result["author_incomplete_pairs"]==1
                and result["later_generation_slots_upper"]==596,
                "Full mock collect scope")
            raw=read_stage(root/SUBMITTED,result["author_submission_manifest_sha256"])
            need(len(strict_json(raw["authored_items_private.json"]))==300,"Sealed full mock collect")
            need(result==collect(root,"a"*64,download),"Idempotent submission lock")
        finally:
            collect.__globals__["open_author"]=original
            if old_offline is None:os.environ.pop("HF_HUB_OFFLINE",None)
            else:os.environ["HF_HUB_OFFLINE"]=old_offline
    need(writer_gate_selftest(),"Writer gate self-test")
    return dict(status="step45c_visual_author_self_test_passed",
        no_note_or_receipt_value_decoding=True, writer_before_author_gate=True, missing_writer_receipt_rejected=True,
        synthetic_components=N, synthetic_images=2*N, synthetic_packets=len(BATCHES),
        images_per_packet=K, key_alias_isolation=True, disjoint_pair_packets=True,
        exact_M_payload_guard=True, deterministic_archives=True, missing_duplicate_ID_rejected=True,
        duplicate_JSON_key_rejected=True, abstention_preserved=True,
        conflicting_submission_copies_rejected=True, overwrite_guard=True,
        full_12_batch_collection_replayed=True, pair_exclusion_count_preserved=True, wrong_packet_hash_rejected=True,
        **FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","prepare","collect"))
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--authorize-export-images",type=int)
    p.add_argument("--author-manifest")
    p.add_argument("--submissions-dir",type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    if args.action=="self-test":
        summary=selftest()
    elif args.action=="prepare":
        summary=prepare(root,args.authorize_export_images)
    else:
        need(args.submissions_dir is not None and is_hash(args.author_manifest),
             "Explicit author manifest and submission directory required")
        summary=collect(root,args.author_manifest,args.submissions_dir.expanduser().resolve())
    print(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
