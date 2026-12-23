#!/usr/bin/env python3
"""BAMO Step49E. First visit only, CaptionQA development panel Step49D2.

From the project root use self-test, lock, run (or resume), collect, replay.
Only run/resume may contact the pinned loopback Ollama. No later visits.
All media, questions, notes and scores must remain local.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import sys
import time
from collections import Counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

BASE = Path("results/step33")
SRC = Path("experiments/step33")
LOCK = BASE / "captionqa_step49e_first_stage_lock_v1"
RUN = BASE / "captionqa_step49e_first_stage_run_v1"
DEC = BASE / "captionqa_step49e_first_stage_decision_v1"
D2 = "7fdee01ebf1af6d3aeb530198a715f439e29f676874caf0c46afa3392b1d3f29"
DP = "d9cc1e8e90d26c6357ffff0becbc27305c700435f4996e27b1730e6a74ecccd5"
SP = "1024a3e3a9a924b94798a997ff0de6329345d4215867cdc97cb9bc8cce4ddb54"
PP = "fe9dfb1e9d82f1606a2e6fcbf1d7455c94ff89449fb50815bcba7c695300766d"
BP = "88628a2e6b9c93059cf41bdf31ab0e1f605a6f4a94f1e4aaa5b8ea76b7f5ffc5"
VP = "9ad8919ff7bc1c011980fee73480560842dcd63ff8feb4fe5d2ae597b2bf4368"
CP = "50d2b9c3f8f7f92a0f88fd51f9d36f67120bf5109ee0c8f24067c8890df81310"
N = 20
ARMS = ("M1", "L1", "W_separate", "J1")
DOMAIN = {"document": 6, "ecommerce": 6, "embodiedai": 4, "natural": 4}
LABELS = ("A", "B", "C", "D")
DEC_FILES = {"summary.json", "eligible_episodes_private.json", "answer_keys_private.json",
             "question_dispositions_private.json", "episode_dispositions_private.json"}
LIMIT = 262144
SCOPE = dict(development_only=True, no_further_expansion=True, prior_failed_gate_preserved=True,
             previous_step48_primary_changed=False, independent_replication=False,
             independent_human_gold=False, calibration_authorized=False, prospective_evidence=False,
             primary_evaluated=False, primary_positive_evidence=False, risk_guarantee_claimed=False,
             judgment_source="Step49D2 local_model_assisted", later_stage_authorized=False,
             later_stage_model_calls=0, judge_calls=0, network_downloads=0,
             raw_or_derived_qa_exported=False, raw_or_rendered_images_exported=False,
             old_per_item_endpoint_values_read=0, original_results_changed=False,
             original_labels_changed=False, source_dataset_modified=False,
             context_truncation_certified=False, runtime_fit_verified=False)


def need(condition, why):
    if not condition:
        raise ValueError(why)


def enc(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def own():
    return sha(Path(__file__).read_bytes())


def deps(root):
    p = root / SRC / "prepare_step49d2_joint_write_development.py"
    need(p.is_file() and not p.is_symlink() and sha(p.read_bytes()) == D2, "Wrong Step49D2 source")
    spec = importlib.util.spec_from_file_location("_bamo49e_d2", p)
    d = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = d
    spec.loader.exec_module(d)
    m = d.deps(root)
    m.d2 = d
    m.c6 = m.design.module(root / m.design.C6, m.design.C6_PIN, "_bamo49e_c6")
    m.pr = m.c.protocol(m.d)
    need(sha(enc(d.protocol(m))) == PP and m.pr["model"] == m.design.MODEL == m.d.MODEL
         and m.w.PROMPT == m.design.WRITER_PROMPT and m.w.LIMIT == 512
         and m.c6.CAP == d.CAP == LIMIT and d.MIN == 16 and d.N == 36 and d.H == 4,
         "Pinned intervention changed")
    return m


def pins():
    return dict(script_sha256=own(), source_script_sha256=D2, design_manifest_sha256=DP,
                selection_sha256=SP, protocol_sha256=PP, binding_manifest_sha256=BP,
                verification_run_manifest_sha256=VP, decision_manifest_sha256=CP)


def verify_decision(m, s):
    need(all(s[k] == v for k, v in m.d2.lineage().items()) and
         s["status"] == "step49d2_joint_write_native_verification_complete_first_stage_pending" and
         s["binding_manifest_sha256"] == BP and s["verification_run_manifest_sha256"] == VP and
         s["locked_images"] == 36 and s["excluded_episodes"] == 16 and
         s["locked_questions"] == s["bound_native_questions"] == s["verified_attempts"] == 144 and
         s["minimum_complete_verified_episodes"] == 16 and s["semantic_sample_gate_met"] and
         s["individually_eligible_questions"] == 125 and s["complete_verified_episodes"] == N and
         s["eligible_questions"] == s["maximum_first_stage_attempts"] == 80 and
         s["maximum_later_stage_attempts"] == 240 and s["semantic_verification_completed"] and
         s["question_dispositions"] == {"eligible": 125, "verifier_native_key_conflict": 18,
                                         "verifier_neither": 1} and
         {d: v["eligible"] for d, v in s["by_domain"].items()} == DOMAIN and
         s["all_locked_images_quarantined_from_future_test"] and s["development_only"] and
         s["no_rewriting_or_replacement"] and not s["evaluation_authorized"] and
         not s["endpoint_inference_authorized"] and s["endpoint_model_calls"] == 0,
         "D2 semantic gate or population drift")


def first_view(sel, panel, media, d):
    """Only first displays survive this adapter. No key/verification data argument."""
    chosen = {r["episode_id"]: r for r in sel if r["episode_id"] in panel}
    need(len(chosen) == len(panel) == N and Counter(x["domain"] for x in chosen.values()) == DOMAIN,
         "Complete episode or domain mismatch")
    first = {}
    for ep, row in chosen.items():
        z = panel[ep]
        need(set(z) == {"episode_id", "domain", "component_sha256", "M_sha256", "questions"} and
             all(z[k] == row[k] for k in ("domain", "component_sha256", "M_sha256", "episode_id"))
             and len(z["questions"]) == 4, "Episode identity")
        for t, item in enumerate(z["questions"], 1):
            need(set(item) == {"query_id", "turn", "display"} and item["turn"] == t and
                 item["query_id"] == d.qid(ep, t), "Turn order")
        display = z["questions"][0]["display"]
        need(set(display) == {"question", "options"} and set(display["options"]) == set(LABELS) and
             all(isinstance(x, str) and x.strip() for x in
                 [display["question"], *display["options"].values()]), "Display schema")
        jpg = media[d.mname(ep)]
        need(sha(jpg) == row["M_sha256"] and len(jpg) == row["M_bytes"], "Bound M mismatch")
        first[ep] = dict(domain=z["domain"], display=display, M=jpg)
    return chosen, first


def parents(root, m):
    d = m.d2
    d.configure(root, m, DP)   # Full frozen selection / excluded predecessor replay.
    need(d.SP == SP and d.PP == PP, "Wrong selection or protocol")
    chosen = json.loads((root / d.DESIGN / "selection_private.json").read_bytes())
    need(sha(enc(chosen)) == SP, "Selection changed")
    data, r = m.old.tree_reader(root / d.DEC, CP)
    need(set(data) == DEC_FILES, "Decision member set")
    verify_decision(m, r("summary.json"))
    # Check the other two sealed trees as bytes. Do not parse verdicts or keys.
    vm, vr = m.old.tree_reader(root / d.RUN, VP)
    need(vr("summary.json")["verified_attempts"] == 144 and
         vr("authorization.json") == d.authorization(BP, 144, m), "Verifier provenance")
    del vm, vr
    b, br = m.old.tree_reader(root / d.BIND, BP)
    need(br("summary.json")["bound_native_questions"] == 144 and
         br("summary.json")["design_manifest_sha256"] == DP, "Native binding")
    rows, first = first_view(chosen, r("eligible_episodes_private.json"), b, d)
    return NS(rows=rows, first=first, key_hash=sha(data["answer_keys_private.json"]))


def render_pair(m, raw, row, known_m):
    start = time.perf_counter()
    lv = m.renderer.encode(raw, row)    # Verifies raw length, raw SHA, RGB SHA, width and height.
    elapsed = time.perf_counter() - start
    need(lv["M"] == known_m and sha(known_m) == row["M_sha256"], "M reproduction failed")
    return lv.get("L"), elapsed


def render_local(root, m, x):
    """One image leaf only, select the exact 20 raw images. Never project a QA column."""
    import PIL
    scout, files = m.c2.source(root)
    intake = scout.read_seal(root / m.c2.FOOTER, m.c.INTAKE_PIN, m.c.INTAKE_MEMBERS)
    ts = json.loads(intake["summary.json"])
    cache = json.loads(intake["cached_payloads_private.json"])
    pa, _ = m.c2.arrow()
    need(pa.__version__ == ts["pyarrow_version"] == "18.1.0" and PIL.__version__ == "13.0.0"
         and ts["source_revision"] == m.c2.REV and ts["script_sha256"] == m.c.C2_SHA
         and ts["noncommercial_local_research_confirmed"] and set(files) == set(cache) == set(DOMAIN),
         "Local source or renderer identity")
    images, times, stats = {}, {}, {}
    for domain, count in DOMAIN.items():
        wanted = {z["row_index_zero_based"]: ep for ep, z in x.rows.items() if z["domain"] == domain}
        need(len(wanted) == count, "Per-domain source coverage")
        e = cache[domain]
        path = Path(e["cache_path"])
        need(path.is_absolute() and e["source_path"] == files[domain]["path"], "Wrong cache path")
        digest = m.c2.verify_payload(path, files[domain])
        need(all(e[k] == v for k, v in digest.items()), "Payload changed")
        meta = m.c2.footer(path)
        need(all(ts["by_domain"][domain].get(k) == v for k, v in meta.items()), "Footer changed")
        raw, stats[domain] = m.writer.project_images(m.c2, path, meta, wanted)
        for idx, data in raw.items():
            ep = wanted[idx]
            images[ep], times[ep] = render_pair(m, data, x.rows[ep], x.first[ep]["M"])
        print(json.dumps(dict(phase="image_projection", domain=domain, selected=len(raw),
                              model_calls=0)), flush=True)
    return images, dict(render_pair_seconds=times, image_only_projection=stats)


def body_for(m, arm, img, display):
    if arm == "W_separate":
        need(display is None, "No QA in standalone writer")
        b = m.w.write_body(m.a, img)
        k = dict(M_sha256=sha(img), M_bytes=len(img), serialized_body_bytes=len(enc(b)),
                 request_sha256=sha(enc(b)))
        m.old.verify_body(m, b, k)
        return b, dict(image_bytes=len(img), memory_bytes=len(img), background_bytes=0,
                       serialized_body_bytes=len(enc(b)), note_block_bytes=0,
                       prompt_bytes=len(m.w.PROMPT.encode()), display_sha256=None,
                       attachment_hashes=[sha(img)])
    need(arm in ("M1", "L1", "J1"), "Unknown first arm")
    pr = m.pr
    if arm == "J1":
        pr = dict(pr, endpoints=dict(pr["endpoints"], task=m.design.JOINT_TASK))
    b, costs = m.c6.make(m, pr, display, None, img, "M")
    m.c6.verify_body(m, pr, dict(costs, arm="M", M_sha256=sha(img), request_sha256=sha(enc(b))), b)
    return b, costs


def schedule(m, first, low):
    need(len(first) == N and set(first) == set(low), "First-stage coverage")
    # Balanced first-visit arm order. Each round has five of each arm before aliasing.
    order = sorted(first, key=lambda ep: (sha(enc(["49e-order-v1", ep])), ep))
    jobs, bodies, index = [], {}, {}
    bg = len(enc(m.pr["endpoints"]["fixed_background"]))
    for ep in order:
        r = first[ep]
        hi, lo = r["M"], low[ep]
        need(hi[:2] == b"\xff\xd8" and len(hi)+bg <= LIMIT, "Infeasible M")
        need(lo is None or (isinstance(lo, bytes) and lo[:2] == b"\xff\xd8"), "Invalid L")
        reason = ("missing" if lo is None else "over_cap" if len(lo)+bg > LIMIT else
                  "identical_bytes" if lo == hi else None)
        index[ep] = dict(domain=r["domain"], M_sha256=sha(hi), M_bytes=len(hi),
                         L_sha256=sha(lo) if lo is not None else None,
                         L_bytes=len(lo) if lo is not None else None,
                         L_alias_reason=reason, groups={})
    for turn in range(4):
        for i, ep in enumerate(order):
            arm = ARMS[(i + (0, 1, 3, 2)[turn]) % 4]
            item, row = first[ep], index[ep]
            if arm == "L1" and row["L_alias_reason"]:
                continue
            img = low[ep] if arm == "L1" else item["M"]
            display = None if arm == "W_separate" else item["display"]
            body, cost = body_for(m, arm, img, display)
            need(cost["memory_bytes"] <= LIMIT, "Logical evidence cap")
            h = sha(enc(body))
            group = sha(enc(["step49e-v1", ep, arm, h]))
            jobs.append(dict(group=group, episode_id=ep, domain=item["domain"], arm=arm,
                             order_round=turn+1, request_sha256=h, **cost))
            bodies[group] = body
            row["groups"][arm] = group
    for row in index.values():
        if row["L_alias_reason"]:
            row["groups"]["L1"] = row["groups"]["M1"]
        need(set(row["groups"]) == set(ARMS), "Incomplete arms")
    n = len(jobs)
    need(3*N <= n <= 4*N and len(bodies) == n and len({j["request_sha256"] for j in jobs}) == n,
         "Duplicate or out-of-scope body")
    return NS(jobs=jobs, bodies=bodies, index=index)


def lock_files(m, x, low, meta):
    plan = schedule(m, x.first, low)
    times = meta["render_pair_seconds"]
    stats = meta["image_only_projection"]
    need(set(times) == set(x.first) and all(valid_time(t) for t in times.values()) and
         set(stats) == set(DOMAIN) and all(stats[k]["selected_raw_image_values_converted"] == v
         and stats[k]["rows_projected"] == m.c.DOMAINS[k] for k, v in DOMAIN.items()),
         "Bad media coverage or rendering time")
    n = len(plan.jobs)
    s = dict(status="step49e_first_stage_locked_generation_pending", **pins(), **SCOPE,
             eligible_episodes=N, by_domain=DOMAIN, first_questions=N, logical_arm_cells=4*N,
             physical_slots=n, generation_authorization_required=n, maximum_first_stage_attempts=80,
             physical_by_arm=dict(Counter(j["arm"] for j in plan.jobs)),
             L_aliases_to_M=4*N-n, L_alias_reasons=dict(Counter(r["L_alias_reason"]
             for r in plan.index.values() if r["L_alias_reason"])),
             M_payload_bytes=sum(r["M_bytes"] for r in plan.index.values()),
             L_payload_bytes=sum(r["L_bytes"] or 0 for r in plan.index.values()),
             rendering_seconds_L_and_M_including_verification=math.fsum(times.values()),
             renderer_sha256=m.design.RENDER_PIN, rendered_from_original_raw=20,
             parquet_question_columns_projected=False, logical_evidence_cap_bytes=LIMIT,
             order="Four rounds of fixed hashed episode order, balanced arm positions before aliases. No warm-up.",
             order_sha256=sha(enc(plan.jobs)), first_physical_arm=plan.jobs[0]["arm"],
             key_member_sha256=x.key_hash, answer_key_values_decoded=0,
             later_questions_in_requests=0, model_calls=0, endpoint_model_calls=0,
             new_sketch_writes=0, endpoint_inference_authorized=False, evaluation_authorized=False,
             model_identity=m.design.MODEL, first_stage_gate=m.d2.protocol(m)["stage_gates"]["first_stage"],
             sketch_rule="Exact UTF-8 text, nonblank, at most 512 bytes. No truncation or repair.",
             joint_rule="Unique JSON object with exactly answer and sketch. Validate fields separately. No label normalization.",
             receipt_rule="Durable intent consumes one slot. No retries. UNKNOWN false. Invalid answer/receipt [0,1].")
    files = {"summary.json":enc(s), "jobs_private.json":enc(plan.jobs),
             "arms_private.json":enc(plan.index), "render_private.json":enc(meta)}
    files.update({"L_"+ep+".jpg":b for ep,b in low.items() if b is not None})
    plan.info = s
    return plan, files


def load_lock(root, m, x, lp):
    files, rd = m.old.tree_reader(root / LOCK, lp)
    low = {ep:files.get("L_"+ep+".jpg") for ep in x.first}
    plan, expected = lock_files(m, x, low, rd("render_private.json"))
    need(files == expected, "Locked request re-creation mismatch")
    return plan


def make_lock(root, m, a):
    need(a.decision_manifest == CP and a.authorize_first_stage_episodes == N,
         "Supply the exact D2 decision and authorize preparation of 20 episodes")
    for d in (LOCK, RUN, DEC):
        m.scout.empty_out(root / d)
    x = parents(root, m)
    low, meta = render_local(root, m, x)
    plan, files = lock_files(m, x, low, meta)
    pin = m.scout.seal(root / LOCK, files)
    load_lock(root, m, x, pin)
    return dict(plan.info, first_stage_lock_manifest_sha256=pin)


def valid_time(x):
    return type(x) in (int,float) and math.isfinite(x) and x >= 0


def auth(m, lp, n):
    return dict(**pins(), first_stage_lock_manifest_sha256=lp, authorized_generation_attempt_slots=n,
                authorized_judge_calls=0, later_stage_authorized=False, evaluation_authorized=False,
                local_noncommercial_research_confirmed=True, model_identity=m.design.MODEL)


def intent(m, j):
    model = m.design.MODEL
    return dict(cell=j["group"], model=model["tag"], digest=model["digest"],
                request_sha256=j["request_sha256"])


def paths(j):
    prefix = "generation/"
    return tuple(prefix+k+"/"+j["group"]+".json" for k in ("intents","receipts"))


def expected_run(jobs):
    return {"authorization.json", "summary.json", "timing.json"} | {s for j in jobs for s in paths(j)}


def validate_receipt(m, j, i, r):
    need(i == intent(m,j) and set(r) == {"intent","result"} and r["intent"] == i, "Wrong receipt binding")
    z = m.old.validate_result(r["result"])
    if z["status"] == "interrupted":
        need(z.get("wall_seconds") is None, "Interruption timing invented")
    if "wall_seconds" in z:
        need(valid_time(z["wall_seconds"]), "Invalid wall time")
    return z


def audit_partial(m, out, jobs):
    need(out.is_dir() and not out.is_symlink() and not any(p.is_symlink() for p in out.rglob("*")),
         "Unsafe run directory")
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    need(files <= expected_run(jobs), "Unexpected run file")
    n = sum(paths(j)[0] in files for j in jobs)
    for idx,j in enumerate(jobs):
        ip,rp = paths(j)
        need((ip in files) == (idx<n), "Intent sequence is not a prefix")
        if rp in files:
            need(idx<n, "Orphan receipt")
            validate_receipt(m,j,m.a.read(out/ip),m.a.read(out/rp))
        elif idx<n:
            need(idx==n-1 and m.a.read(out/ip)==intent(m,j), "Nonterminal or unbound pending intent")
    if {"summary.json", "timing.json"} & files:
        need(all(paths(j)[1] in files for j in jobs), "Premature completion marker")
    return n


def execute(m, out, jobs, bodies, api, verify, resume, verbose=True):
    """No keys, verifier decisions or episode records are inputs to this function."""
    used = audit_partial(m, out, jobs)
    need(resume or not used, "Existing intent requires resume")
    rs = {}
    for idx, j in enumerate(jobs):
        g = j["group"]
        b = bodies[g]
        need(sha(m.a.canon(b)) == j["request_sha256"] and len(enc(b)) == j["serialized_body_bytes"],
             "Request changed")
        if idx >= used:
            verify()
        result = m.a.call_once(out, "generation", g, b, m.design.MODEL, api,
                                lambda raw,ps,ident: m.a.parse_generation(raw,ps,ident,{"diag":m.diag}),
                                resume, len(jobs))
        rs[g] = m.old.validate_result(result)
        if verbose and ((idx+1)%10==0 or idx+1==len(jobs)):
            print(json.dumps(dict(phase="first_visit", finalized_slots=idx+1,
                       total=len(jobs), answer_key_values_decoded=0)),flush=True)
    need(len(rs)==len(jobs) and audit_partial(m,out,jobs)==len(jobs), "Journal coverage")
    return rs


def run_summary(plan, lp, rs, timing):
    n = len(plan.jobs)
    need(set(rs) == {j["group"] for j in plan.jobs}, "Incomplete generation results")
    need(set(timing)=={"started_epoch_ns","completed_epoch_ns","elapsed_seconds_including_pauses"}
         and type(timing["started_epoch_ns"]) is int and type(timing["completed_epoch_ns"]) is int
         and valid_time(timing["elapsed_seconds_including_pauses"])
         and timing["elapsed_seconds_including_pauses"] ==
             (timing["completed_epoch_ns"]-timing["started_epoch_ns"])/1e9, "Bad batch timing")
    return dict(status="step49e_first_stage_run_complete_evaluation_pending",
                **pins(), **SCOPE, first_stage_lock_manifest_sha256=lp, complete_episodes=N,
                physical_slots_finalized=n, authorized_attempt_slots=n,
                by_arm=plan.info["physical_by_arm"], answer_key_values_decoded=0,
                result_status_counts=dict(Counter(v["status"] for v in rs.values())),
                interrupted_without_receipt=sum(v["status"]=="interrupted" for v in rs.values()),
                batch_wall_seconds_including_pauses=timing["elapsed_seconds_including_pauses"],
                model_calls=n, standalone_writer_slots=N, joint_answer_and_writer_slots=N,
                attempt_accounting="One intent consumes one slot even if delivery is uncertain.",
                endpoint_inference_authorized=True, evaluation_authorized=False)


def read_run(root,m,plan,lp,rp):
    raw,r = m.old.tree_reader(root/RUN,rp)
    need(set(raw)==expected_run(plan.jobs), "Run member coverage")
    au = r("authorization.json")
    need(set(au)=={"contract","started_epoch_ns"} and au["contract"]==auth(m,lp,len(plan.jobs)),
         "Wrong generation authorization")
    rs = {}
    for j in plan.jobs:
        i,v = paths(j)
        rs[j["group"]] = validate_receipt(m,j,r(i),r(v))
    timing = r("timing.json")
    need(au["started_epoch_ns"]==timing["started_epoch_ns"] and
         run_summary(plan,lp,rs,timing)==r("summary.json"), "Generation summary replay mismatch")
    return rs, timing


def run(root,m,plan,lp,cap,resume,provider=None,verbose=True):
    n = len(plan.jobs)
    need(cap==n and 3*N<=n<=4*N, "Authorize exactly the locked number of first-stage requests")
    m.scout.empty_out(root/DEC)
    out = root/RUN
    need(not out.is_symlink() and not (out/"manifest.json").exists(), "Preserve sealed run, use collect")
    contract = auth(m,lp,n)
    api,verify = (provider or m.old.api_for)(m)
    if resume:
        audit_partial(m,out,plan.jobs)
        au = m.a.read(out/"authorization.json")
        need(au["contract"]==contract and type(au["started_epoch_ns"]) is int, "Resume authorization mismatch")
    else:
        m.scout.empty_out(out)
        verify()
        au = dict(contract=contract, started_epoch_ns=time.time_ns())
        with TemporaryDirectory(dir=out.parent,prefix=".49e-run-") as td:
            stage=Path(td)/"start"
            stage.mkdir(mode=0o700)
            m.a.journal(stage/"authorization.json",au)
            stage.rename(out)
    try:
        rs = execute(m,out,plan.jobs,plan.bodies,api,verify,resume,verbose)
    except m.a.Paused:
        used = audit_partial(m,out,plan.jobs)
        return dict(status="step49e_paused_slot_consumed_resume_only",attempt_slots_consumed=used,
                    remaining_attempt_slots=n-used,first_stage_lock_manifest_sha256=lp,
                    answer_key_values_decoded=0,resume_only=True,**SCOPE)
    tp = out/"timing.json"
    if tp.exists():
        timing = m.a.read(tp)
    else:
        end = time.time_ns()
        start = au["started_epoch_ns"]
        timing = dict(started_epoch_ns=start, completed_epoch_ns=end,
                      elapsed_seconds_including_pauses=(end-start)/1e9)
        m.a.journal(tp,timing)
    verify()
    s = run_summary(plan,lp,rs,timing)
    m.a.save_equal(out/"summary.json",s)
    need({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}==expected_run(plan.jobs),
         "Generation members")
    rp = m.a.seal(out)
    read_run(root,m,plan,lp,rp)
    return dict(s, first_stage_run_manifest_sha256=rp)


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated JSON key")
    return dict(pairs)


def reject_constant(_):
    raise ValueError("Invalid JSON number")


def note(text):
    if not isinstance(text,str):
        return None, "nonstring"
    if not text.strip():
        return None, "empty"
    try:
        size = len(text.encode("utf-8"))
    except UnicodeError:
        return None, "invalid_utf8"
    if size > 512:
        return None, "over_byte_cap"
    return text,"stored"


def decode(arm, z):
    """Extract fields independently after checking the exact two-key J1 envelope."""
    ans = sketch = None
    ns = "not_applicable"
    if not z["scoreable"]:
        return None,None,z["status"] if arm in ("J1","W_separate") else ns
    raw = z["candidate_answer"]
    if arm=="J1":
        try:
            data=json.loads(raw,object_pairs_hook=unique_object,parse_constant=reject_constant)
        except (ValueError,TypeError,RecursionError):
            return None,None,"malformed_json"
        if not isinstance(data,dict) or set(data)!={"answer","sketch"}:
            return None,None,"wrong_json_keys"
        ans=data["answer"]
        sketch,ns=note(data["sketch"])
    elif arm=="W_separate":
        sketch,ns=note(raw)
    else:
        ans=raw.strip()
    return ans if isinstance(ans,str) and ans in (*LABELS,"UNKNOWN") else None, sketch,ns


def score(ans,key):
    need(key in LABELS, "Invalid first-visit key")
    if ans is None:
        return [0,1]
    need(ans in (*LABELS,"UNKNOWN"), "Invalid parsed response")
    return [int(ans==key)]*2


def gate(rows, wall):
    n=len(rows)
    need(n==N, "Never filter the 20 episodes after generation")
    mm=[v["scores"]["M1"] for v in rows]
    jj=[v["scores"]["J1"] for v in rows]
    net=[sum(j[a]-m[1-a] for m,j in zip(mm,jj)) for a in (0,1)]
    loss=[sum(m[a]*(1-j[1-a]) for m,j in zip(mm,jj)) for a in (0,1)]
    repair=[sum(j[a]*(1-m[1-a]) for m,j in zip(mm,jj)) for a in (0,1)]
    valid=sum(v["note_status"]["J1"]=="stored" for v in rows)
    totals={a:math.fsum(wall[a]) if len(wall[a])==n and all(valid_time(t) for t in wall[a])
            else None for a in ("M1","W_separate","J1")}
    complete=all(t is not None for t in totals.values())
    direct=totals["M1"]+totals["W_separate"] if complete else None
    joint=totals["J1"]
    criteria=dict(joint_sketch_rate_at_least_80pct=5*valid>=4*n,
                  worst_net_at_least_minus_one=net[0]>=-1,
                  worst_new_losses_at_most_one=loss[1]<=1,
                  receipt_times_complete=complete,
                  joint_strictly_faster_than_separate=complete and joint<direct)
    return dict(first_stage_gate_met=all(criteria.values()), checks=criteria,
                failed_checks=[k for k,val in criteria.items() if not val],
                valid_joint_sketches=valid, minimum_valid_joint_sketches=(4*n+4)//5,
                joint_sketch_rate=valid/n, joint_minus_M_net_correct_bounds=net,
                M_correct_J_wrong_bounds=loss, M_wrong_J_correct_bounds=repair,
                receipt_seconds_by_arm=totals, M1_plus_W_receipt_seconds=direct,
                J1_receipt_seconds=joint, saved_receipt_seconds=direct-joint if complete else None,
                receipt_saving_fraction=1-joint/direct if complete and direct>0 else None)


def telemetry(jobs,rs):
    out = {}
    for arm in ARMS:
        sel = [j for j in jobs if j["arm"]==arm]
        items = [rs[j["group"]] for j in sel]
        fields = {}
        for k in ("wall_seconds","prompt_eval_count","prompt_eval_cached_count","eval_count",
                  "output_bytes","total_duration_ns"):
            values=[z.get(k) if k=="wall_seconds" else z.get("telemetry",{}).get(k) for z in items]
            known=[v for v in values if valid_time(v)]
            fields[k]=dict(observed=len(known), missing=len(sel)-len(known),
                           observed_sum=sum(known) if known else None,
                           complete_sum=sum(known) if len(known)==len(sel) else None)
        out[arm]=dict(physical_attempt_slots=len(sel),
                      status_counts=dict(Counter(v["status"] for v in items)),
                      serialized_request_bytes=sum(j["serialized_body_bytes"] for j in sel),
                      image_bytes=sum(j["image_bytes"] for j in sel),
                      logical_memory_bytes_for_physical_slots=sum(j["memory_bytes"] for j in sel),
                      telemetry=fields)
    return out


def counts(rows):
    return dict(n=len(rows),correct_bounds={a:[sum(r["scores"][a][k] for r in rows) for k in (0,1)]
              for a in ("M1","L1","J1")}, valid_sketches={a:sum(r["note_status"][a]=="stored"
               for r in rows) for a in ("J1","W_separate")})


def decision(m, plan, rs, timing, keys, lp, rp):
    need(set(keys)==set(plan.index) and set(rs)==set(plan.bodies) and len(keys)==N,
         "Results, schedule and first keys do not match")
    rows={}
    wall={a:[] for a in ARMS}
    notes={}
    for ep,r in sorted(plan.index.items()):
        scores,answers,statuses={},{},{}
        notes[ep]={}
        for arm,g in r["groups"].items():
            z=rs[g]
            ans,sketch,ns=decode(arm,z)
            if arm!="W_separate":
                scores[arm]=score(ans,keys[ep])
                answers[arm]=ans
            if arm in ("W_separate","J1"):
                statuses[arm]=ns
                notes[ep][arm]=sketch
            wall[arm].append(z.get("wall_seconds"))
        rows[ep]=dict(domain=r["domain"],scores=scores, answers=answers,
                      note_status=statuses, groups=r["groups"])
    rr=list(rows.values())
    checks=gate(rr,wall)
    passed=checks["first_stage_gate_met"]
    states={a:dict(Counter(v["note_status"][a] for v in rr)) for a in ("W_separate","J1")}
    totals=counts(rr)
    summary=dict(status=("step49e_first_stage_gate_passed_later_lock_pending" if passed else
                         "step49e_first_stage_gate_failed_stop_writer_variant"),
                 **pins(),**SCOPE,first_stage_lock_manifest_sha256=lp,first_stage_run_manifest_sha256=rp,
                 eligible_episodes=N, locked_episodes=36, excluded_episodes=16,
                 first_stage_only=True, **checks, correct_bounds=totals["correct_bounds"],
                 explicit_UNKNOWN={a:sum(r["answers"][a]=="UNKNOWN" for r in rr)
                                   for a in ("M1","L1","J1")},
                 sketch_dispositions=states,
                 retained_sketch_utf8_bytes={a:sum(len((z[a] or "").encode()) for z in notes.values())
                                             for a in ("J1","W_separate")},
                 by_domain={d:counts([z for z in rr if z["domain"]==d]) for d in DOMAIN},
                 physical_first_stage_slots=len(rs), L_aliases_to_M=plan.info["L_aliases_to_M"],
                 arm_costs=telemetry(plan.jobs,rs),
                 first_physical_arm=plan.jobs[0]["arm"],
                 first_receipt_wall_seconds=rs[plan.jobs[0]["group"]].get("wall_seconds"),
                 elapsed_batch_seconds_including_pauses=timing["elapsed_seconds_including_pauses"],
                 rendering_seconds_L_and_M=plan.info["rendering_seconds_L_and_M_including_verification"],
                 timing_scope="All M1/W/J1 receipt times incl. failures and first load as recorded. Rendering, L1, verifier and pauses excluded from gate. No deployment speed claim.",
                 gate_scope="Frozen development feasibility only. Preserve all 20 episodes and failed attempts. Passing permits planning only.",
                 evaluated_first_questions=N, answer_key_values_decoded=N, scored_key_values=N,
                 later_stage_maximum_if_separately_locked=240 if passed else 0,
                 model_calls=0, endpoint_model_calls=0, new_sketch_writes=0,
                 endpoint_inference_authorized=False, first_stage_evaluation_authorized=True)
    return {"summary.json":enc(summary), "first_scores_private.json":enc(rows),
            "notes_private.json":enc(notes)}


def load_keys(root, m, plan, rs):
    need(len(rs)==len(plan.jobs) and set(rs)==set(plan.bodies), "No keys before completed generation")
    data=m.scout.read_seal(root/m.d2.DEC,CP,DEC_FILES)
    b=data["answer_keys_private.json"]
    need(sha(b)==plan.info["key_member_sha256"], "D2 private key hash mismatch")
    return first_keys(b,plan.index)


def first_keys(raw,index):
    # The pinned D2 member is canonical, flat JSON with one ASCII letter per key.
    # Hash the full member above, decode only matched Q1 pairs. No future labels.
    pairs = re.findall(rb'"(R[0-9]{3})_Q1":"([ABCD])"',raw)
    keys = {ep.decode("ascii"):value.decode("ascii") for ep,value in pairs}
    need(len(pairs)==N and set(keys)==set(index),"D2 first-key coverage")
    return keys


def collect(root,m,plan,lp,rp,decision_pin=None):
    if decision_pin is None:
        m.scout.empty_out(root/DEC)
    rs,t=read_run(root,m,plan,lp,rp)
    keys=load_keys(root,m,plan,rs)
    files=decision(m,plan,rs,t,keys,lp,rp)
    if decision_pin is None:
        dp=m.scout.seal(root/DEC,files)
    else:
        dp=decision_pin
    need(m.scout.read_seal(root/DEC,dp,set(files))==files, "Decision replay failed")
    return dict(json.loads(files["summary.json"]),first_stage_decision_manifest_sha256=dp,
                offline_replay=decision_pin is not None)


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Expected guard failure")


def fixture(m):
    # Tiny deterministic synthetic PPM inputs for the existing project JPEG encoder.
    first, media, selected, panel, low, times = {}, {}, [], {}, {}, {}
    seq = [k for k,n in DOMAIN.items() for _ in range(n)]
    for i,d in enumerate(seq):
        ep=f"R{i+1:03d}"
        raw=b"P6\n192 48\n255\n"+bytes([i*11,95,161])*192*48
        fp,hi=m.d.fp(raw,m.renderer)
        sel=dict(fp,domain=d,episode_id=ep,component_sha256=sha(enc(["fixture",i])))
        low[ep],times[ep]=render_pair(m,raw,sel,hi)
        media[m.d2.mname(ep)]=hi
        selected.append(sel)
        items=[]
        for t in range(1,5):
            display=dict(question=("First display " if t==1 else "FUTURE_PROBE ")+str(i)+"-"+str(t),
                         options=dict(zip(LABELS,("red","blue","orange","green"))))
            items.append(dict(query_id=m.d2.qid(ep,t),turn=t,display=display))
        panel[ep]=dict(episode_id=ep,domain=d,M_sha256=sha(hi),
                       component_sha256=sel["component_sha256"],questions=items)
    _,first=first_view(selected,panel,media,m.d2)
    stats={k:dict(selected_raw_image_values_converted=n,rows_projected=m.c.DOMAINS[k])
           for k,n in DOMAIN.items()}
    keys={ep:"A" for ep in first}
    allkeys={m.d2.qid(ep,t):"A" for ep in first for t in range(1,5)}
    need(first_keys(enc(allkeys), first) == keys, "Exact first-key projection")
    reject(lambda:first_keys(enc(dict(allkeys, R001_Q1="X")),first))
    return NS(first=first,key_hash=sha(enc(allkeys))), low, dict(render_pair_seconds=times,
            image_only_projection=stats), keys


def test_gate():
    rows=[dict(scores={"M1":[1,1],"J1":[1,1]},note_status={"J1":"stored" if i<16 else "empty"})
          for i in range(N)]
    wall={a:[1.0]*N for a in ARMS}
    rows[0]["scores"]["J1"]=[0,1]
    need(gate(rows,wall)["first_stage_gate_met"], "16 valid and at most one loss")
    rows[1]["scores"]["J1"]=[0,0]
    rows[2]["scores"]["M1"]=[0,0]
    g=gate(rows,wall)
    need(g["joint_minus_M_net_correct_bounds"]==[-1,0] and g["M_correct_J_wrong_bounds"]==[1,2]
         and g["failed_checks"]==["worst_new_losses_at_most_one"], "Repairs must not mask losses")
    rows[2]["scores"]["M1"]=[1,1]
    need(not gate(rows,wall)["checks"]["worst_net_at_least_minus_one"], "Net loss gate")
    rows[1]["scores"]["J1"]=[1,1]
    rows[1]["note_status"]["J1"]="empty"
    need(not gate(rows,wall)["first_stage_gate_met"], "15 sketches fail")
    rows[1]["note_status"]["J1"]="stored"
    wall["J1"]=[2.0]*N
    need(not gate(rows,wall)["first_stage_gate_met"], "Equal wall sums fail")
    wall["J1"]=[1.0]*N
    wall["W_separate"][3]=None
    need(not gate(rows,wall)["checks"]["receipt_times_complete"], "Missing wall seconds fail")
    wall["W_separate"][3]=1.0
    wall["L1"][3]=None
    need(gate(rows,wall)["first_stage_gate_met"], "L1 excluded from timing gate")


def self_test(m):
    test_gate()
    def joint(raw):
        return decode("J1",dict(candidate_answer=raw,scoreable=True))
    need(joint('{"answer":"A","sketch":" x "}')==("A"," x ","stored") and
         joint('{"answer":"A","answer":"C","sketch":"x"}')[0] is None and
         joint('{"answer":"A","sketch":"","extra":true}')[0] is None and
         joint('{"answer":"A","sketch":null}')[:2]==("A",None) and
         joint('{"answer":"A.","sketch":"good"}')[:2]==(None,"good") and
         joint('{"answer":"UNKNOWN","sketch":""}')==("UNKNOWN",None,"empty") and
         joint(json.dumps(dict(answer="B",sketch="é"*257)))==("B",None,"over_byte_cap") and
         note("é"*256)[1]=="stored" and score(None,"A")==[0,1] and score("UNKNOWN","A")==[0,0],
         "Field, UTF8, duplicate or abstention handling")
    x,low,meta,keys=fixture(m)
    plan,files=lock_files(m,x,low,meta)
    need(len(plan.jobs)==80 and plan.info["physical_by_arm"]==dict.fromkeys(ARMS,N),"Full mock schedule")
    for j in plan.jobs:
        msg=plan.bodies[j["group"]]["messages"][0]
        need("FUTURE_PROBE" not in msg["content"] and
             ("First display " in msg["content"])==(j["arm"]!="W_separate") and
             msg["content"].startswith(m.design.JOINT_TASK)==(j["arm"]=="J1"), "Display isolation")
    alt=dict(low)
    alt["R001"]=None
    alt["R002"]=x.first["R002"]["M"]
    alt["R003"]=b"\xff\xd8"+b"x"*LIMIT
    other=schedule(m,x.first,alt)
    need(len(other.jobs)==77 and all(other.index[k]["groups"]["L1"]==other.index[k]["groups"]["M1"]
         for k in ("R001","R002","R003")), "Fallback alias")
    calls=[]
    armed={j["request_sha256"]:j["arm"] for j in plan.jobs}
    ident=m.design.MODEL
    def mock_api(path,b):
        if path=="/api/ps":
            return dict(models=[dict(name=ident["tag"],digest=ident["digest"],context_length=32768)])
        h=sha(enc(b))
        need(path=="/api/chat" and h in armed and h not in calls,"Mock unplanned or duplicate attempt")
        calls.append(h)
        if len(calls)==3:
            raise TimeoutError("synthetic")
        a=armed[h]
        answer={"M1":"A","L1":"UNKNOWN","W_separate":"red",
                "J1":'{"answer":"A","sketch":"red"}'}[a]
        return dict(model=ident["tag"],done=True,done_reason="length" if len(calls)==5 else "stop",
                    prompt_eval_count=71,eval_count=12,message=dict(content=answer),total_duration=10000)
    def mock(_m):
        return mock_api,lambda:None
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        lp=m.scout.seal(root/LOCK,files)
        p=load_lock(root,m,x,lp)
        reject(lambda:load_keys(root,m,p,{}))
        reject(lambda:run(root,m,p,lp,81,False,mock,False))
        pause=run(root,m,p,lp,80,False,mock,False)
        need(pause["attempt_slots_consumed"]==3,"Failed attempt accounting")
        reject(lambda:run(root,m,p,lp,80,False,mock,False))
        j=p.jobs[3]
        m.a.journal(root/RUN/paths(j)[0],intent(m,j))
        result=run(root,m,p,lp,80,True,mock,False)
        rp=result["first_stage_run_manifest_sha256"]
        rs,t=read_run(root,m,p,lp,rp)
        need(len(calls)==79 and len(set(calls))==79 and len(rs)==80 and
             Counter(z["status"] for z in rs.values())==dict(failed=1,interrupted=1,context_flagged=1,generated=77),
             "Timeout, interruption, truncation, or no-retry failure")
        reject(lambda:run(root,m,p,lp,80,True,mock,False))
        report=decision(m,p,rs,t,keys,lp,rp)
        dp=m.scout.seal(root/DEC,report)
        need(m.scout.read_seal(root/DEC,dp,set(report))==decision(m,p,*read_run(root,m,p,lp,rp),keys,lp,rp),
             "Offline decision replay")
        reject(lambda:m.scout.seal(root/DEC,report))
        (root/RUN/paths(j)[1]).write_bytes(b"tampered")
        reject(lambda:read_run(root,m,p,lp,rp))
        (root/LOCK/"jobs_private.json").write_bytes(b"tampered")
        reject(lambda:load_lock(root,m,x,lp))
    return dict(status="step49e_first_stage_self_test_passed",protocol_sha256=PP,
                script_sha256=own(),synthetic_episodes=20,synthetic_attempt_slots=80,
                mock_posts=79,synthetic_alias_case_physical_slots=77,
                single_interruption_never_retried=True, timeout_never_retried=True,
                field_independence_and_utf8_limits=True, frozen_gate_boundaries=True,
                key_free_execution=True, future_display_isolation=True, sealed_replay_and_tamper_guard=True,
                real_panel_opened=False, model_calls=0, judge_calls=0, network_downloads=0)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    commands=p.add_subparsers(dest="action",required=True)
    commands.add_parser("self-test")
    for k in ("lock","run","resume","collect","replay"):
        cmd=commands.add_parser(k)
        cmd.add_argument("--confirm-local-noncommercial-research",action="store_true",required=True)
        if k=="lock":
            cmd.add_argument("--decision-manifest",required=True)
            cmd.add_argument("--authorize-first-stage-episodes",type=int,required=True)
        else:
            cmd.add_argument("--lock-manifest",required=True)
        if k in ("run","resume"):
            cmd.add_argument("--authorize-generation-calls",type=int,required=True)
        if k in ("collect","replay"):
            cmd.add_argument("--run-manifest",required=True)
            if k=="collect":
                cmd.add_argument("--authorize-first-stage-evaluation",type=int,required=True)
            else:
                cmd.add_argument("--first-stage-decision-manifest",required=True)
    return p.parse_args()


def main():
    a=cli()
    root=a.root.resolve()
    m=deps(root)
    if a.action=="self-test":
        return self_test(m)
    m.d2.guard(a)
    need((root/BASE).is_dir() and not (root/BASE).is_symlink(),"Run from BAMO project root")
    file=root/BASE/".step49e_first_stage_guard"
    need(not file.is_symlink(),"Unsafe run guard")
    with file.open("a+b") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=="lock":
            return make_lock(root,m,a)
        x=parents(root,m)
        plan=load_lock(root,m,x,a.lock_manifest)
        if a.action in ("run","resume"):
            return run(root,m,plan,a.lock_manifest,a.authorize_generation_calls,a.action=="resume")
        if a.action=="collect":
            need(a.authorize_first_stage_evaluation==N,"Authorize exactly 20 first-visit evaluations")
            return collect(root,m,plan,a.lock_manifest,a.run_manifest)
        return collect(root,m,plan,a.lock_manifest,a.run_manifest,a.first_stage_decision_manifest)


if __name__=="__main__":
    os.umask(0o077)
    result=main()
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
    if result.get("resume_only"):
        raise SystemExit(75)

