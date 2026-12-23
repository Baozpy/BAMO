#!/usr/bin/env python3
"""Step43C: lock image-only author packets after the sealed Step43B write run.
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
AUTHOR = BASE / "yanami_step43c_author_packets_v1"
SUBMITTED = BASE / "yanami_step43c_author_submissions_v1"
DESIGN = BASE / "yanami_step43a_prospective_design_v1"
WRITE_LOCK = BASE / "yanami_step43b_sketch_write_lock_v1"
WRITE_RUN = BASE / "yanami_step43b_sketch_write_run_v1"
DESIGN_PIN = "c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef"
SELECTION_PIN = "d4c9e3d9cc7f4db9b27dffa42b6524fc00e530ad6be81a7a0319feda2fa6172d"
WRITE_LOCK_PIN = "7f4f4221f187e829504b75f95aa12cb2156c6d1818c0637013eda217f9db0444"
WRITE_RUN_PIN = "0b38a57afe0be28991a88a6521d6c1497f948165672163b71b1e6370e1179ef6"
WRITER_SCRIPT = "9287cf16bbcb6eb436b19aa04e182b61d248e484b03a9e84d593d4cf8f93fbcd"
PARENT_AUTHOR_SCRIPT = "c7c12dcda26387cdd97893134bb69f2d367fd9ef25e252efeec67bba3bca0fca"
WRITER_REL = "experiments/step33/run_step43b_prospective_sketch_write.py"
AUTHOR_REL = "experiments/step33/prepare_step41a_visual_pairs.py"
ROLES = ("A", "B")
BATCHES = tuple(f"{r}{i:02d}" for r in ROLES for i in range(1, 5))
N, K = 100, 25
FLAGS = dict(model_calls=0, judge_calls=0, new_sketch_writes=0,
             network_downloads=0, source_qa_values_read=0, test_qa_read=0,
             new_pool_histories_decoded=0, sketch_values_decoded=0,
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
    ns = dict(__name__="pinned_step43c_dependency", __file__=str(p))
    exec(compile(checked(p, pin), str(p), "exec"), ns)
    return SimpleNamespace(**ns)

def archive_name(batch):
    return "step43c_author_" + batch + "_only.zip"

def submission_name(batch):
    return "step43c_author_" + batch + ".json"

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
    need(set(selection) == {f"P{i:03d}" for i in range(1, N+1)}, "Component IDs")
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
    need(s["status"] == "step43b_prospective_sketch_write_complete_authoring_pending"
         and s["design_manifest_sha256"] == DESIGN_PIN
         and s["write_lock_manifest_sha256"] == WRITE_LOCK_PIN
         and s["script_sha256"] == WRITER_SCRIPT
         and (s["components"], s["target_images"], s["write_attempts"],
              s["stored_sketches"]) == (N, 2*N, 2*N, 199)
         and s["write_status_counts"] == {"stored": 199, "over_byte_cap": 1}
         and s["generation_status_counts"] == {"generated": 200}
         and s["note_failures_preserved_without_replacement"] is True
         and s["write_authorized"] is True and s["evaluation_authorized"] is False
         and s["author_export_authorized"] is False
         and all(s[field] == 0 for field in (
             "new_question_values_read", "new_answer_keys_read", "author_submissions_read",
             "source_qa_values_read", "test_qa_read", "network_downloads")),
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
    need(set(data) == wanted, "Writer journal coverage")
    return jobs

def prepare(root, limit):
    need(os.environ.get("HF_HUB_OFFLINE") == "1", "Set HF_HUB_OFFLINE=1")
    need(limit == 2*N, "Explicit authorization to export 200 images required")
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
    files, refs = make_packets(selection, images, a.RULES)
    protocol = dict(
        version="step43c_image_only_authoring_v1", design_manifest_sha256=DESIGN_PIN,
        write_lock_manifest_sha256=WRITE_LOCK_PIN, write_run_manifest_sha256=WRITE_RUN_PIN,
        selection_sha256=SELECTION_PIN, script_sha256=own(), writer_script_sha256=WRITER_SCRIPT,
        author_rules_source_sha256=PARENT_AUTHOR_SCRIPT, rules_sha256=sha(a.RULES.encode()),
        author_batches=list(BATCHES), slots_per_batch=K,
        scope="All locked M images including failed sketch. No note contents, history, "
              "source QA, paired image identity, alias, key position, or earlier scores exported.",
        next_gate="Independent-session image-only verification. Author abstention is preserved. "
                  "Complete accepted pairs only; no rewriting, replacement, or inference.")
    summary = dict(status="step43c_image_only_author_packets_ready",
        design_manifest_sha256=DESIGN_PIN, write_lock_manifest_sha256=WRITE_LOCK_PIN,
        write_run_manifest_sha256=WRITE_RUN_PIN, selection_sha256=SELECTION_PIN,
        script_sha256=own(), components=N, target_images=2*N, author_packets=len(BATCHES),
        images_per_packet=K, exported_images=2*N, all_locked_targets_preserved=True,
        writer_m_payload_bytes_verified=sum(len(v) for v in images.values()),
        writer_run_members_hash_verified=404, writer_run_note_values_semantically_replayed=False,
        author_export_authorized=True, new_answer_keys_read=0, author_submissions_read=0,
        author_archives={b:r["archive_sha256"] for b,r in refs.items()},
        packet_hashes={b:r["packet_sha256"] for b,r in refs.items()},
        later_generation_slots_upper=8*N, **FLAGS)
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
         and summary["status"] == "step43c_image_only_author_packets_ready"
         and summary["author_export_authorized"] is True, "Author protocol binding")
    b = module(root, WRITER_REL, WRITER_SCRIPT)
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
    summary = dict(status="step43c_author_submissions_locked_verification_pending",
        author_manifest_sha256=pin, design_manifest_sha256=DESIGN_PIN,
        write_run_manifest_sha256=WRITE_RUN_PIN, script_sha256=own(), author_batches=8,
        author_submissions_read=8, planned_items=2*N,
        authored_questions=counts.get("ok", 0), author_abstentions=counts.get("abstain", 0),
        item_status_counts=counts, components=N, author_complete_pairs=complete,
        author_incomplete_pairs=N-complete, later_generation_slots_upper=8*complete,
        verification_items_required=counts.get("ok", 0), reviewers=reviewers,
        semantic_verification_completed=False, author_answers_parsed=counts.get("ok", 0),
        no_rewriting_or_replacement=True, **FLAGS)
    # Original submission bytes plus canonical ID-joined private table.
    out.update({"authored_items_private.json":enc(items), "summary.json":enc(summary)})
    return dict(summary, author_submission_manifest_sha256=seal(root/SUBMITTED, out))

def selftest():
    # Actual JPEGs, 100 synthetic components, no model/real data.
    from PIL import Image
    selection, images = {}, {}
    for i in range(N):
        ep = f"P{i+1:03d}"
        targets = {}
        for ri, role in enumerate(ROLES):
            n = 2*i+ri
            buf = io.BytesIO()
            Image.new("RGB", (8,8), (n, (n*3)%256, (n*7)%256)).save(buf, format="JPEG", quality=100)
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
        q = d/"step43c_author_A01 (1).json"
        q.write_bytes(enc(s))
        need(locate(d,"A01",refs["A01"])[1]==enc(s),"Identical copy guard")
        t=copy.deepcopy(s);t["reviewer"]="Different reviewer"
        q.write_bytes(enc(t))
        rejected(lambda:locate(d,"A01",refs["A01"]))
        out=d/"output"
        pin=seal(out,files)
        need(read_stage(out,pin)==files,"Manifest replay")
        rejected(lambda:seal(out,{"changed":b"other"}))
    return dict(status="step43c_visual_author_self_test_passed",
        synthetic_components=N, synthetic_images=2*N, synthetic_packets=len(BATCHES),
        images_per_packet=K, key_alias_isolation=True, disjoint_pair_packets=True,
        exact_M_payload_guard=True, deterministic_archives=True, missing_duplicate_ID_rejected=True,
        duplicate_JSON_key_rejected=True, abstention_preserved=True,
        conflicting_submission_copies_rejected=True, overwrite_guard=True,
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
