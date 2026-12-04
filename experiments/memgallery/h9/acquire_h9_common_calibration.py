#!/usr/bin/env python3
"""BAMO H9d.1: acquire the 39 locked common-calibration rewards.

This is a fixed-oracle calibration stage, not a policy-efficiency experiment.
It does not read target QA, validation/test dialogues, or the private review mapping.
One calibration triplet per validated probe: all-images-dropped (D...D),
then the designated image alone at L=128px and M=512px. Other images stay dropped.
No retries, no substitutions, no adaptive selection, and no target transfer.
"""
import argparse
import base64
import collections
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import tempfile
import time
import urllib.request
from pathlib import Path

PROTOCOL = "bamo-h9-common-calibration-v1"
MODEL = "qwen3.5:27b"
DIGEST = "7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e"
OPTIONS = dict(num_ctx=8192, num_predict=512, seed=2026, temperature=0)
URL = "http://127.0.0.1:11434"
POOL_SHA = "bb95aa36981eb8150645cda55a20abf69abbc02c5c8bcd471bef2956d4ce6766"
POOL_SCRIPT_SHA = "fa0cd5323ea3c4d1ba8032dd709f1e9b3d23d820b4270dc25a468efdd5c445b4"
GEN_SCRIPT_SHA = "f81313fa611c8e46cb5acc353c61f82e2d048db27d763b0ade2376c5b3899786"
LOCK_SCRIPT_SHA = "a05311accf4c782c07ad295df8377b53a20a58041a081874e320c3690e329fbd"
H7_HELPER_SHA = "202771d5ad6abd43eaaf72c1e61d64418ae42ed0e686f3cb34484f3fbe21c56b"
H8_REWARD_HELPER_SHA = "87c1c910b56b52a3760c61a18932895b884bfb2205048a0c95516ac3122fcfc5"
EXPECTED_LOCK = dict(
    status="h9_visual_semantic_review_locked_reward_plan_pending",
    packet_id="7619c6bbaa6306c71da3fe3c71be2a0e8b8f13f3b398e645fd0a96007260bf07",
    archive_sha256="efe08ed0f733a830a6184c76f811442173a081c0e2bc9778de5d98c79a159954",
    decisions_sha256="dfe6fed71569da30c796ea5af2846421986dc1d07c1a8a204250ad867b01c64b",
    manifest_sha256="ae1fa1c39ce619582f2fcf33a71972251eda6ac8eb22498abd25a63ae2efbf1b",
)
BATCH_SIZE = 13
TIMEOUT = 900
SCORING_RULE = (
    "Judge answer content only using the fixed rubric and reference. Each criterion: yes, no, or uncertain. "
    "Credit semantic paraphrases; missing content is no; genuinely ambiguous judgments are uncertain. "
    "Do not infer the allocation or reward evidence availability. Nested atomic precision implies core identification. "
    "Each criterion contributes 0.5."
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def canon(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        tmp = f.name
    os.replace(tmp, path)


def load_module(name, path, expected_sha):
    path = Path(path)
    require(path.is_file(), f"Missing helper: {path}")
    require(digest(path) == expected_sha, f"Helper SHA256 mismatch: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def interval(judgments):
    require(set(judgments) == {"criterion_1", "criterion_2"}, "Invalid criterion inventory")
    require(set(judgments.values()) <= {"yes", "no", "uncertain"}, "Invalid judgment value")
    lower = sum(v == "yes" for v in judgments.values()) / 2
    upper = lower + sum(v == "uncertain" for v in judgments.values()) / 2
    return [lower, upper]


def calibration_state_contract(ep_ids, target_id, state):
    """Return the only image IDs allowed and the target's quality in this state.

    This helper deliberately receives the current episode's image inventory so
    no loop variable from a previously processed episode can affect validation.
    """
    require(isinstance(ep_ids, list) and len(ep_ids) in (2, 3),
            "Invalid episode image inventory")
    require(len(ep_ids) == len(set(ep_ids)) and target_id in ep_ids,
            "Invalid target image in episode inventory")
    require(isinstance(state, str) and len(state) == len(ep_ids)
            and set(state) <= {"D", "L", "M"},
            "Invalid allocation state")
    target_pos = ep_ids.index(target_id)
    expected_states = {
        "D" * len(ep_ids),
        "D" * target_pos + "L" + "D" * (len(ep_ids) - target_pos - 1),
        "D" * target_pos + "M" + "D" * (len(ep_ids) - target_pos - 1),
    }
    require(state in expected_states,
            f"Calibration state is not target-only: {target_id}/{state}")
    active_ids = [image_id for image_id, level in zip(ep_ids, state) if level != "D"]
    expected_images = [] if state == "D" * len(ep_ids) else [target_id]
    require(active_ids == expected_images,
            f"Calibration state retains non-target image: {target_id}/{state}")
    quality_state = "D" if not active_ids else state[target_pos]
    return expected_images, quality_state


def verify_manifest(root, summary, manifest_name="manifest.json"):
    manifest_path = root / manifest_name
    require(digest(manifest_path) == summary["manifest_sha256"], f"{manifest_name} SHA mismatch")
    manifest = load(manifest_path)
    actual = {p.relative_to(root).as_posix(): digest(p)
              for p in root.rglob("*") if p.is_file()
              and p.name not in ("summary.json", manifest_name, ".lock")}
    require(actual == manifest, f"Manifest inventory/content mismatch under {root}")
    require(len(manifest) == summary["manifest_files"], "Manifest file count mismatch")
    return manifest


def build(root, helper_dir=None):
    root = Path(root).resolve()
    base = root / "results/memgallery"
    pool_dir = base / "h9_quality_pool_v1"
    lock_dir = base / "h9_visual_semantic_lock_v1"
    gen_dir = base / "h9_visual_probes_v1"
    h8_dir = Path(helper_dir).resolve() if helper_dir else root / "experiments/memgallery/h8"
    h9_dir = root / "experiments/memgallery/h9"

    # Verify the exact source scripts used to construct the locked inputs.
    pool_script = load_module("h9_pool_for_calibration", h9_dir / "prepare_h9_quality_pool.py", POOL_SCRIPT_SHA)
    gen_script = h9_dir / "run_h9_visual_probes.py"
    require(digest(gen_script) == GEN_SCRIPT_SHA, "H9 generation script SHA mismatch")
    gen_module = load_module("h9_generation_for_calibration", gen_script, GEN_SCRIPT_SHA)
    gen_module.setup(h8_dir)
    lock_script = h9_dir / "lock_h9_visual_semantic_review.py"
    require(digest(lock_script) == LOCK_SCRIPT_SHA, "H9 semantic-lock script SHA mismatch")
    h7 = load_module("h7_for_h9_calibration", h8_dir / "prepare_h7_allocation_pools.py", H7_HELPER_SHA)
    h8reward = load_module("h8_reward_for_h9_calibration", h8_dir / "run_h8_visual_quality.py", H8_REWARD_HELPER_SHA)
    require(h7.MODEL == MODEL and h7.DIGEST == DIGEST and h7.OPTIONS == OPTIONS,
            "H7 reward model/options changed")

    # H9b pool lock and complete file manifest.
    pool_summary_path = pool_dir / "summary.json"
    require(digest(pool_summary_path) == POOL_SHA, "H9b pool summary SHA mismatch")
    pool_summary = load(pool_summary_path)
    require(pool_summary["protocol"] == "bamo-h9-quality-pool-v1"
            and pool_summary["status"] == "h9_quality_pool_and_generation_inputs_locked",
            "H9b pool status mismatch")
    require(pool_summary["script_sha256"] == POOL_SCRIPT_SHA, "H9b script provenance mismatch")
    pool_manifest = verify_manifest(pool_dir, pool_summary)
    require(len(pool_manifest) == 130, "Unexpected H9b pool manifest size")

    # H9c semantic lock, manifest, and scope caveat.
    lock_summary_path = lock_dir / "summary.json"
    lock_summary = load(lock_summary_path)
    for k, v in EXPECTED_LOCK.items():
        require(lock_summary.get(k) == v, f"H9c lock summary mismatch: {k}")
    require(lock_summary.get("script_sha256") == LOCK_SCRIPT_SHA, "H9c lock script provenance mismatch")
    require(lock_summary.get("totals") == dict(allocations=63, common_calibration_cells=39, covered_images=8, images=11, remaining_cells=114, requested=22, reward_cells=153, structural=15, validated=13), "H9c locked totals mismatch")
    require(lock_summary["sources"].get("call_status") == {"completed": 11}
            and lock_summary["sources"].get("slot_status") == {"structural_accept": 15, "structural_reject": 7}
            and lock_summary["sources"].get("context_flagged_calls") == 0,
            "H9c generation call/slot ledger mismatch")
    require(lock_summary.get("context_certified") is False,
            "Unexpected context-certification state; inspect before proceeding")
    require("one model-assisted reviewer" in lock_summary.get("scope", ""),
            "Reviewer scope disclosure missing")
    lock_manifest = verify_manifest(lock_dir, lock_summary)
    require(set(lock_manifest) == {"review_decisions.json", "semantic_audit.json",
                                  "locked_probes.json", "episode_metrics.json",
                                  "evaluation_protocol.json"}, "H9c lock manifest inventory")
    locked = load(lock_dir / "locked_probes.json")
    eval_protocol = load(lock_dir / "evaluation_protocol.json")
    require(len(locked) == 13 and all(x.get("passed") is True for x in locked),
            "Locked probe inventory mismatch")
    require(eval_protocol.get("reward_calls_authorized") == 0,
            "H9c lock protocol changed; H9d authorization must remain separate")

    # Verify generation state and the exact 22-slot / 15-structural-accept ledger.
    gen_summary = load(gen_dir / "summary.json")
    gen_state_path = gen_dir / "state.json"
    require(digest(gen_summary_path := gen_dir / "summary.json") == lock_summary["sources"]["generation_summary_sha256"],
            "H9 generation summary SHA mismatch")
    require(digest(gen_state_path) == lock_summary["sources"]["generation_state_sha256"],
            "H9 generation state SHA mismatch")
    require(digest(gen_script) == lock_summary["sources"]["generation_script_sha256"],
            "H9 generation script SHA linkage mismatch")
    require(digest(pool_summary_path) == lock_summary["sources"]["pool_summary_sha256"],
            "H9b-to-H9c pool SHA linkage mismatch")
    require(gen_summary["status"] == "generation_finished_semantic_review_pending"
            and gen_summary["recorded_slots"] == 22
            and gen_summary["structural_accepted"] == 15,
            "Generation ledger counts mismatch")
    require(gen_summary["reward_calls"] == gen_summary["target_qa_fields_used"]
            == gen_summary["validation_test_dialogue_files_opened"] == 0,
            "Generation scope violation")
    # Re-open the generation ledger through its original verifier so every raw response hash is checked.
    gen_requests = gen_module.load_pool(pool_dir)
    gen_state = gen_module.state(gen_dir, gen_requests)
    require(all(x["status"] == "completed" for x in gen_state["calls"].values()),
            "H9 generation calls are not all completed")
    for name, expected in gen_summary["output_hashes"].items():
        require(digest(gen_dir / name) == expected, f"Generation output hash mismatch: {name}")

    # Verify reward settings from the locked generation contract, not a new guess.
    contract = load(pool_dir / "generation_contract.json")
    require(contract["model"] == MODEL and contract["model_digest"] == DIGEST,
            "Reward model contract mismatch")
    require(contract["reward_options"] == OPTIONS, "Reward options mismatch")
    require(contract["reward_instruction"] == h7.INSTRUCTION, "Reward instruction mismatch")
    require(h8reward.RULE == SCORING_RULE, "Scoring rule helper changed")

    episodes = {}
    all_cells = []
    probe_keys = set()
    for ep in (f"h9ep{i:02d}" for i in range(1, 6)):
        ep_dir = pool_dir / ep
        history = load(ep_dir / "history.json")
        arms_list = load(ep_dir / "allocations.json")
        cal_states = load(ep_dir / "calibration_states.json")
        image_manifest = load(ep_dir / "image_manifest.json")
        m = len(history["images"])
        require(m in (2, 3) and len(arms_list) == 3 ** m, f"{ep}: allocation inventory")
        arm_by = {x["allocation"]: x for x in arms_list}
        require(len(arm_by) == len(arms_list), f"{ep}: duplicate allocations")
        ids = [x["image_id"] for x in history["images"]]
        require(set(cal_states) == set(ids), f"{ep}: calibration image inventory")
        image_by_id = {x["image_id"]: x for x in image_manifest}
        require(set(image_by_id) == set(ids), f"{ep}: image manifest inventory")
        # Check every allocation's exact cost, prefix, and attached JPEG bytes.
        for arm in arms_list:
            require(arm["memory_bytes"] == arm["user_bytes"] + arm["answer_bytes"] + arm["image_bytes"],
                    f"{ep}/{arm['allocation']}: byte-cost arithmetic")
            require(arm["image_bytes"] == sum(x["bytes"] for x in arm["images"]),
                    f"{ep}/{arm['allocation']}: image byte-cost arithmetic")
            prefix_path = ep_dir / arm["prefix"]
            require(digest(prefix_path) == arm["prefix_sha256"], f"{ep}/{arm['allocation']}: prefix hash")
            prefix = prefix_path.read_text(encoding="utf-8")
            require(prefix.endswith("Evaluation question: "), f"{ep}/{arm['allocation']}: prompt prefix")
            for im in arm["images"]:
                asset = ep_dir / im["asset"]
                require(digest(asset) == im["sha256"] and asset.stat().st_size == im["bytes"],
                        f"{ep}/{arm['allocation']}: image payload hash/size")
        episodes[ep] = dict(history=history, arms=arm_by, cal_states=cal_states,
                            image_manifest=image_by_id)

    # Validate the 13 locked probes and construct exactly three calibration requests each.
    for q in locked:
        ep = q["episode_alias"]
        require(ep in episodes, "Probe episode missing")
        e = episodes[ep]
        iid = q["image_id"]
        require(iid in e["image_manifest"], f"{q['probe_id']}: target image missing")
        require(q["rubric_type"] in ("atomic", "content")
                and set(q["rubric"]) == {"criterion_1", "criterion_2"},
                f"{q['probe_id']}: invalid locked rubric")
        require(q["question"].strip() and q["reference_answer"].strip(),
                f"{q['probe_id']}: empty locked question/answer")
        key = (ep, q["probe_id"])
        require(key not in probe_keys, "Duplicate locked probe ID")
        probe_keys.add(key)
        states = e["cal_states"][iid]
        ep_ids = [x["image_id"] for x in e["history"]["images"]]
        target_pos = ep_ids.index(iid)
        expected = ["D" * len(ep_ids),
                    "D" * target_pos + "L" + "D" * (len(ep_ids) - target_pos - 1),
                    "D" * target_pos + "M" + "D" * (len(ep_ids) - target_pos - 1)]
        require(states == expected, f"{ep}/{iid}: calibration state contract")
        for state in states:
            arm = e["arms"].get(state)
            require(arm is not None, f"{ep}: missing calibration allocation {state}")
            expected_images, quality_state = calibration_state_contract(ep_ids, iid, state)
            arm_payload_ids = [im["image_id"] for im in arm["images"]]
            require(arm["image_ids"] == expected_images and arm_payload_ids == expected_images,
                    f"{ep}/{iid}/{state}: allocation metadata/payload mismatch or non-target image retained")
            prefix_path = pool_dir / ep / arm["prefix"]
            prefix = prefix_path.read_text(encoding="utf-8")
            prompt = prefix + q["question"] + "\nAnswer:"
            msg = dict(role="user", content=prompt)
            image_payloads = []
            for im in arm["images"]:
                raw = (pool_dir / ep / im["asset"]).read_bytes()
                image_payloads.append(base64.b64encode(raw).decode("ascii"))
            if image_payloads:
                msg["images"] = image_payloads
            body = dict(model=MODEL, stream=False, think=False,
                        messages=[msg], options=OPTIONS)
            cell_id = f"{ep}__{q['probe_id']}__{state}"
            row = dict(cell_id=cell_id, episode_alias=ep, probe_id=q["probe_id"],
                       review_id=q["review_id"], image_id=iid, allocation=state,
                       quality_state=quality_state,
                       memory_bytes=arm["memory_bytes"], question=q["question"],
                       reference_answer=q["reference_answer"], rubric=q["rubric"],
                       rubric_type=q["rubric_type"], request_sha256=sha(canon(body)),
                       prompt_bytes=len(prompt.encode("utf-8")), image_count=len(image_payloads))
            all_cells.append((row, body))
    require(len(all_cells) == 39, f"Expected 39 calibration cells, found {len(all_cells)}")
    rows = [x[0] for x in all_cells]
    bodies = {x[0]["cell_id"]: x[1] for x in all_cells}
    require(len({r["cell_id"] for r in rows}) == 39, "Duplicate calibration cell IDs")
    require(len({r["request_sha256"] for r in rows}) == 39, "Duplicate calibration request bodies")
    rows.sort(key=lambda r: (sha(("BAMO-H9-CALIBRATION-v1|" + r["cell_id"]).encode()), r["cell_id"]))
    order = [r["cell_id"] for r in rows]
    plan = dict(protocol=PROTOCOL, scope="original-train session-disjoint development; fixed common calibration; no target QA, validation/test data, adaptive selection, or target transfer; single model-assisted semantic reviewer; context certification not established",
                source_lock_summary_sha256=digest(lock_summary_path),
                source_lock_manifest_sha256=lock_summary["manifest_sha256"],
                source_pool_summary_sha256=POOL_SHA,
                source_pool_manifest_sha256=pool_summary["manifest_sha256"],
                source_generation_state_sha256=lock_summary["sources"]["generation_state_sha256"],
                model=MODEL, model_digest=DIGEST, options=OPTIONS,
                calibration_rule="For each validated probe: D...D, then target image alone at L=128 and M=512; all other images dropped.",
                reward_calls_authorized=39, batch_size=BATCH_SIZE,
                probes=[{k: v for k, v in q.items() if k in ("episode_alias", "probe_id", "review_id", "image_id", "question", "reference_answer", "rubric", "rubric_type", "weight")} for q in locked],
                cells=rows, order=order, context_certified=False)
    return plan, bodies


def request(endpoint, body=None, timeout=TIMEOUT):
    data = None if body is None else canon(body)
    req = urllib.request.Request(URL + endpoint, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def health(plan, ask=request):
    models = ask("/api/tags", timeout=30)["models"]
    matches = [m for m in models if plan["model"] in (m.get("name"), m.get("model"))]
    require(len(matches) == 1 and matches[0].get("digest") == plan["model_digest"],
            "Installed model digest mismatch; do not pull or replace model")


def fresh_state(plan):
    return dict(protocol=PROTOCOL, plan_sha256=sha(canon(plan)), records={}, batches=[])


def read_state(out, plan):
    path = out / "state.json"
    if not path.exists():
        require(not any(p.name not in (".lock", "plan_private.json", "summary.json") for p in out.iterdir()),
                "Nonempty output without state; preserve and inspect")
        s = fresh_state(plan)
        save(path, s)
        return s
    s = load(path)
    require(s.get("protocol") == PROTOCOL and s.get("plan_sha256") == sha(canon(plan)),
            "State plan lock mismatch")
    require(set(s.get("records", {})) <= set(plan["order"]), "Unknown cell in state")
    seen = []
    for batch_number, b in enumerate(s.get("batches", []), 1):
        require(b["number"] == batch_number and b["selected"], "Batch sequence mismatch")
        seen.extend(b["selected"])
        require(all(k in plan["order"] for k in b["selected"]), "Batch contains unknown cell")
    require(seen == [k for k in plan["order"] if k in s["records"]],
            "Batch/state selection mismatch")
    by = {r["cell_id"]: r for r in plan["cells"]}
    for cell_id, r in s["records"].items():
        require(r["status"] in {"queued", "started", "interrupted", "failed", "answered", "context_flagged", "scored"},
                "Unknown cell status")
        require(r.get("request_sha256") == by[cell_id]["request_sha256"], "Request hash mismatch")
        if r.get("raw_sha256") is not None:
            raw_path = out / "raw" / (cell_id.replace("/", "__") + ".json")
            require(raw_path.is_file() and digest(raw_path) == r["raw_sha256"], "Raw response hash mismatch")
            raw = load(raw_path)
            if "answer" in r:
                require(raw.get("message", {}).get("content") == r["answer"], "Raw answer/state mismatch")
            if r.get("prompt_tokens") is not None:
                require(raw.get("prompt_eval_count") == r.get("prompt_tokens")
                        and raw.get("eval_count") == r.get("generated_tokens"), "Raw token/state mismatch")
        if r["status"] == "scored":
            require(interval(r["judgments"]) == r["reward_interval"], "Scored interval mismatch")
    for b in s.get("batches", []):
        bd = out / f"batch_{b['number']:03d}"
        if b["status"] in {"awaiting_scores", "closed"}:
            p, mapping = packet(plan, s, b)
            require(p == load(bd / "scoring_packet.json")
                    and mapping == load(bd / "scoring_mapping_private.json")
                    and p["packet_id"] == b.get("packet_id"), "Batch scoring packet/mapping mismatch")
        if b["status"] == "closed":
            d = load(bd / "score_decisions.json")
            require(sha(canon(d)) == b.get("score_sha256") and d.get("packet_id") == b.get("packet_id"),
                    "Closed batch score decision hash mismatch")
        if b["status"] == "closed_no_answers":
            require(not any(s["records"][k]["status"] in {"answered", "scored"} for k in b["selected"]),
                    "No-answer batch contains scored answers")
    return s


def packet(plan, state, batch):
    ids = [k for k in batch["selected"] if state["records"].get(k, {}).get("status") in {"answered", "scored"}]
    rng = random.Random(20261203 + batch["number"])
    rng.shuffle(ids)
    mapping = {f"R{i:03d}": k for i, k in enumerate(ids, 1)}
    by = {r["cell_id"]: r for r in plan["cells"]}
    answers = []
    for rid, cell_id in mapping.items():
        c = by[cell_id]
        answers.append(dict(response_id=rid, question=c["question"],
                            reference_answer=c["reference_answer"], rubric=c["rubric"],
                            rubric_type=c["rubric_type"], answer=state["records"][cell_id]["answer"]))
    p = dict(protocol=PROTOCOL, batch=batch["number"], scoring_rule=SCORING_RULE,
             answers=answers)
    p["packet_id"] = sha(canon(p))
    return p, mapping


def write_batch_packet(out, plan, state, batch):
    p, mapping = packet(plan, state, batch)
    bd = out / f"batch_{batch['number']:03d}"
    if not mapping:
        batch["status"] = "closed_no_answers"
        return None
    save(bd / "scoring_packet.json", p)
    save(bd / "scoring_mapping_private.json", mapping)
    save(bd / "score_decisions_template.json",
         dict(protocol=PROTOCOL, packet_id=p["packet_id"], reviewer="",
              rows=[dict(response_id=r["response_id"],
                         judgments={k: "" for k in ("criterion_1", "criterion_2")}, notes="")
                    for r in p["answers"]]))
    batch.update(status="awaiting_scores", packet_id=p["packet_id"])
    return p


def report(out, plan, state):
    statuses = collections.Counter(r["status"] for r in state["records"].values())
    by_ep = {}
    for ep in sorted({c["episode_alias"] for c in plan["cells"]}):
        rr = [r for c in plan["cells"] if c["episode_alias"] == ep
              for r in [state["records"].get(c["cell_id"], {})]]
        by_ep[ep] = dict(cells=len(rr), attempted=sum(x.get("status") not in (None, "queued") for x in rr),
                        answered=sum(x.get("status") in ("answered", "scored") for x in rr),
                        scored=sum(x.get("status") == "scored" for x in rr),
                        failed=sum(x.get("status") in ("failed", "interrupted", "context_flagged") for x in rr))
    by_probe = []
    for q in plan["probes"]:
        rows = [c for c in plan["cells"] if c["probe_id"] == q["probe_id"]]
        states = {}
        for c in rows:
            rec = state["records"].get(c["cell_id"], {})
            states[c["quality_state"]] = rec.get("reward_interval", [0.0, 1.0]) if rec.get("status") == "scored" else None
        deltas = {}
        if states.get("D") is not None and states.get("L") is not None:
            deltas["L_minus_D"] = [states["L"][0] - states["D"][1], states["L"][1] - states["D"][0]]
        if states.get("L") is not None and states.get("M") is not None:
            deltas["M_minus_L"] = [states["M"][0] - states["L"][1], states["M"][1] - states["L"][0]]
        by_probe.append(dict(episode_alias=q["episode_alias"], probe_id=q["probe_id"],
                             image_id=q["image_id"], rewards=states, deltas=deltas))
    all_scored = len(state["records"]) == 39 and all(x.get("status") == "scored" for x in state["records"].values())
    attempted = sum(x["status"] != "queued" for x in state["records"].values())
    scored_count = sum(x["status"] == "scored" for x in state["records"].values())
    exact_count = sum(x.get("reward_interval", [0, 1])[0] == x.get("reward_interval", [0, 1])[1]
                      for x in state["records"].values() if x["status"] == "scored")
    summary = dict(protocol=PROTOCOL, status="calibration_complete" if all_scored else "calibration_scoring_pending" if any(b["status"] == "awaiting_scores" for b in state["batches"]) else "calibration_in_progress" if len(state["records"]) < 39 else "calibration_scoring_or_audit_pending",
                   scope=plan["scope"], plan_sha256=sha(canon(plan)), reward_calls_authorized=39,
                   planned_cells=39, reserved_cells=len(state["records"]), attempted=attempted, statuses=dict(statuses),
                   scored=scored_count, exact_scored=exact_count,
                   partial_scored=sum(0 < x["reward_interval"][1] - x["reward_interval"][0] < 1 for x in state["records"].values() if x["status"] == "scored"),
                   failed=sum(x["status"] in ("failed", "interrupted", "context_flagged") for x in state["records"].values()),
                   cost={k: dict(known_sum=sum(x[k] for x in state["records"].values() if x.get(k) is not None),
                                 missing=sum(x.get(k) is None for x in state["records"].values() if x["status"] != "queued"))
                         for k in ("prompt_tokens", "generated_tokens", "seconds")},
                   batches=[{k: b.get(k) for k in ("number", "status", "selected", "packet_id")} for b in state["batches"]],
                   by_episode=by_ep, by_probe=by_probe, context_certified=False,
                   target_qa_fields_used=0, validation_test_dialogue_files_opened=0,
                   model_calls=sum(x["status"] in ("started", "interrupted", "failed", "answered", "context_flagged", "scored") for x in state["records"].values()))
    save(out / "summary.json", summary)
    save(out / "calibration_cells.json", [{**c, "status": state["records"].get(c["cell_id"], {}).get("status", "unattempted"),
                                           "reward_interval": state["records"].get(c["cell_id"], {}).get("reward_interval", [0.0, 1.0])}
                                          for c in plan["cells"]])
    return summary


def score_ingest(out, plan, state, decisions_path):
    batch = next((b for b in state["batches"] if b["status"] == "awaiting_scores"), None)
    require(batch is not None, "No calibration batch awaiting scores")
    p, mapping = packet(plan, state, batch)
    bd = out / f"batch_{batch['number']:03d}"
    require(p == load(bd / "scoring_packet.json")
            and mapping == load(bd / "scoring_mapping_private.json"), "Blind packet/mapping changed")
    d = load(decisions_path)
    require(d.get("protocol") == PROTOCOL and d.get("packet_id") == p["packet_id"]
            and isinstance(d.get("reviewer"), str) and d["reviewer"].strip(), "Scoring decision contract")
    rr = {x["response_id"]: x for x in d.get("rows", [])}
    require(len(rr) == len(d["rows"]) == len(mapping) and set(rr) == set(mapping), "Scoring response inventory")
    by = {c["cell_id"]: c for c in plan["cells"]}
    existing = {}
    for cell_id, rec in state["records"].items():
        if rec.get("status") == "scored":
            c = by[cell_id]
            k = sha(canon({x: c[x] for x in ("question", "reference_answer", "rubric", "rubric_type")} | {"answer": rec["answer"]}))
            existing[k] = rec["judgments"]
    updates = {}
    for rid, cell_id in mapping.items():
        row = rr[rid]
        require(isinstance(row.get("notes"), str) and row["notes"].strip(), "Missing scoring note")
        j = row.get("judgments", {})
        iv = interval(j)
        c = by[cell_id]
        if c["rubric_type"] == "atomic":
            require(not (j["criterion_1"] == "no" and j["criterion_2"] == "yes"),
                    "Atomic precision cannot be yes when core identification is no")
        key = sha(canon({x: c[x] for x in ("question", "reference_answer", "rubric", "rubric_type")} | {"answer": state["records"][cell_id]["answer"]}))
        require(key not in existing or existing[key] == j,
                "Identical question/reference/rubric/answer received conflicting judgments")
        existing[key] = j
        updates[cell_id] = dict(status="scored", judgments=j, reward_interval=iv,
                                notes=row["notes"], reviewer=d["reviewer"], packet_id=p["packet_id"])
    for cell_id, update in updates.items():
        state["records"][cell_id].update(update)
    save(bd / "score_decisions.json", d)
    batch.update(status="closed", score_sha256=sha(canon(d)))
    save(out / "state.json", state)


def run_infer(out, plan, bodies, state, limit, resume_after_anomaly=False, requester=request):
    require(1 <= limit <= BATCH_SIZE, "--limit must be 1..13")
    awaiting = next((b for b in state["batches"] if b["status"] == "awaiting_scores"), None)
    require(awaiting is None, "Score and ingest the pending batch before the next batch")
    current = next((b for b in state["batches"] if b["status"] == "running"), None)
    if current is None:
        selected = [k for k in plan["order"] if k not in state["records"]][:BATCH_SIZE]
        if not selected:
            print("No unattempted calibration cells remain.")
            return report(out, plan, state)
        current = dict(number=len(state["batches"]) + 1, status="running", selected=selected)
        state["batches"].append(current)
        by_cell = {c["cell_id"]: c for c in plan["cells"]}
        for cell_id in selected:
            state["records"][cell_id] = dict(status="queued", batch=current["number"],
                                             request_sha256=by_cell[cell_id]["request_sha256"])
        save(out / "state.json", state)
    # A durable started marker means the request may have reached Ollama. Never retry it.
    interrupted = [k for k in current["selected"] if state["records"][k]["status"] == "started"]
    for cell_id in interrupted:
        state["records"][cell_id].update(status="interrupted", error="Process interrupted after durable start; no retry", seconds=None)
    anomalies = [k for k in current["selected"] if state["records"][k]["status"] in {"failed", "interrupted", "context_flagged"}]
    if interrupted:
        save(out / "state.json", state)
    if anomalies:
        require(resume_after_anomaly, "Anomalous cell found and retained without retry. Inspect state; use --resume-after-anomaly only to continue other queued cells.")
    health(plan, requester)
    by = {c["cell_id"]: c for c in plan["cells"]}
    issued = 0
    for cell_id in current["selected"]:
        rec = state["records"][cell_id]
        if rec["status"] != "queued":
            continue
        if issued >= limit:
            break
        body = bodies[cell_id]
        require(sha(canon(body)) == by[cell_id]["request_sha256"], "Rebuilt request body hash mismatch")
        rec.update(status="started", request_sha256=by[cell_id]["request_sha256"])
        save(out / "state.json", state)
        issued += 1
        t = time.monotonic()
        try:
            raw = requester("/api/chat", body, timeout=TIMEOUT)
            raw_path = out / "raw" / (cell_id + ".json")
            save(raw_path, raw)
            raw_hash = digest(raw_path)
            rec["raw_sha256"] = raw_hash
            require(raw.get("model") == MODEL and raw.get("done") is True
                    and isinstance(raw.get("message", {}).get("content"), str)
                    and raw["message"]["content"].strip(), "Response contract")
            pt, gt = raw.get("prompt_eval_count"), raw.get("eval_count")
            require(type(pt) is int and type(gt) is int and pt >= 0 and gt >= 0, "Missing token counts")
            flags = []
            if pt == 0 or pt >= 7680 or pt + gt >= 8192 or gt >= 512 or raw.get("done_reason") != "stop":
                flags.append("context_or_completion_flag")
            rec.update(status="context_flagged" if flags else "answered", answer=raw["message"]["content"],
                       raw_sha256=raw_hash, prompt_tokens=pt, generated_tokens=gt,
                       done_reason=raw.get("done_reason"), flags=flags,
                       seconds=round(time.monotonic() - t, 6))
        except Exception as exc:
            rec.update(status="failed", error=repr(exc), seconds=round(time.monotonic() - t, 6))
            save(out / "state.json", state)
            report(out, plan, state)
            print("Paused after failed request; no retry:", cell_id, repr(exc), flush=True)
            return
        save(out / "state.json", state)
        report(out, plan, state)
        print(cell_id, rec["status"], rec.get("prompt_tokens"), rec.get("generated_tokens"), flush=True)
        if rec["status"] == "context_flagged":
            print("Paused after context/completion flag; no retry. Inspect raw response.", flush=True)
            return
    # Batch is terminal; score only completed answers. Failed/interrupted cells remain unknown.
    terminal = all(state["records"][k]["status"] in {"answered", "failed", "interrupted", "context_flagged"}
                   for k in current["selected"])
    if not terminal:
        save(out / "state.json", state)
        report(out, plan, state)
        print(f"Batch {current['number']:03d}: {issued} calls this run; queued cells remain. Run infer again to continue.", flush=True)
        return report(out, plan, state)
    p = write_batch_packet(out, plan, state, current)
    save(out / "state.json", state)
    report(out, plan, state)
    if p:
        print("Upload only:", out / f"batch_{current['number']:03d}" / "scoring_packet.json", flush=True)
    return report(out, plan, state)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["self-test", "plan", "check", "infer", "ingest", "status"])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--helper-dir", type=Path)
    ap.add_argument("--output", type=Path, default=Path("results/memgallery/h9_common_calibration_v1"))
    ap.add_argument("--decisions", type=Path)
    ap.add_argument("--limit", type=int, default=BATCH_SIZE)
    ap.add_argument("--resume-after-anomaly", action="store_true")
    args = ap.parse_args()
    if args.action == "self-test":
        self_test()
        return
    plan, bodies = build(args.root, args.helper_dir)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a+b") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        private = out / "plan_private.json"
        if args.action == "plan":
            if private.exists():
                require(load(private) == plan, "Existing plan differs; preserve prior plan")
            else:
                save(private, plan)
            s = read_state(out, plan)
            summary = report(out, plan, s)
            summary["status"] = "h9_common_calibration_plan_locked_pending"
            save(out / "summary.json", summary)
            print(json.dumps(dict(protocol=PROTOCOL, plan_sha256=sha(canon(plan)),
                                  reward_calls_authorized=39, probes=13, cells=39,
                                  batches=3, batch_size=BATCH_SIZE, model_calls=0,
                                  context_certified=False), indent=2))
            return
        require(private.is_file() and load(private) == plan, "Run plan first or locked source inputs changed")
        state = read_state(out, plan)
        if args.action == "check":
            health(plan)
            print(json.dumps(dict(model=MODEL, digest=DIGEST, health="ok", chat_calls=0), indent=2))
        elif args.action == "status":
            print(json.dumps(report(out, plan, state), indent=2, ensure_ascii=False))
        elif args.action == "infer":
            run_infer(out, plan, bodies, state, args.limit, args.resume_after_anomaly)
        elif args.action == "ingest":
            require(args.decisions is not None, "--decisions is required")
            score_ingest(out, plan, state, args.decisions)
            print(json.dumps(report(out, plan, state), indent=2, ensure_ascii=False))


def self_test():
    require(interval(dict(criterion_1="yes", criterion_2="uncertain")) == [0.5, 1.0], "Interval test")
    require(interval(dict(criterion_1="no", criterion_2="uncertain")) == [0.0, 0.5], "Interval test")
    require(interval(dict(criterion_1="yes", criterion_2="no")) == [0.5, 0.5], "Interval test")
    # Verify the three-state calibration contract for two- and three-image episodes.
    # In particular, test the last image of a 3-image episode after a 2-image
    # episode, which catches accidental reuse of a previous loop's `ids`.
    for ep_ids in (["i001", "i002"], ["i001", "i002", "i003"]):
        for j, iid in enumerate(ep_ids):
            states = ["D" * len(ep_ids), "D" * j + "L" + "D" * (len(ep_ids) - j - 1),
                      "D" * j + "M" + "D" * (len(ep_ids) - j - 1)]
            require(states[0] == "D" * len(ep_ids) and states[1][j] == "L" and states[2][j] == "M", "Calibration state test")
            require(all(all(ch == "D" for k, ch in enumerate(st) if k != j) for st in states[1:]), "Non-target image not dropped")
            for st in states:
                expected_ids, qstate = calibration_state_contract(ep_ids, iid, st)
                require(expected_ids == ([] if st == "D" * len(ep_ids) else [iid]),
                        "Calibration target-only image inventory test")
                require(qstate == ("D" if st == "D" * len(ep_ids) else st[j]),
                        "Calibration target quality-state test")
    # Explicit reproduction of the reported failure: h9ep05 has 2 images,
    # then h9ep02 has 3; i003/DDD must have no attached images and quality D.
    prior_episode_ids = ["i001", "i002"]
    current_episode_ids = ["i001", "i002", "i003"]
    _ = len(prior_episode_ids)  # preserve the mixed-episode sequence in the test
    expected_ids, qstate = calibration_state_contract(current_episode_ids, "i003", "DDD")
    require(expected_ids == [] and qstate == "D", "Cross-episode i003/DDD regression")

    # Exercise three real batch/score cycles with synthetic bodies and a mock Ollama endpoint.
    cells, probes, bodies = [], [], {}
    for i in range(13):
        pid = f"h9ep01__i{i + 1:03d}__p01"
        probes.append(dict(episode_alias="h9ep01", probe_id=pid, image_id=f"i{i + 1:03d}"))
        for state_name, alloc, qstate in (("D", "DD", "D"), ("L", "LD", "L"), ("M", "MD", "M")):
            cell_id = f"h9ep01__{pid}__{alloc}"
            body = dict(model=MODEL, stream=False, think=False,
                        messages=[dict(role="user", content=f"Question {i} state {qstate}")], options=OPTIONS)
            row = dict(cell_id=cell_id, episode_alias="h9ep01", probe_id=pid,
                       review_id=f"B{i + 1:03d}", image_id=f"i{i + 1:03d}",
                       allocation=alloc, quality_state=qstate, memory_bytes=100 + i,
                       question=f"Question {i}?", reference_answer=f"Answer {i}",
                       rubric={"criterion_1": "core", "criterion_2": "detail"},
                       rubric_type="atomic", request_sha256=sha(canon(body)),
                       prompt_bytes=20, image_count=0)
            cells.append(row)
            bodies[cell_id] = body
    order = [r["cell_id"] for r in cells]
    fake_plan = dict(protocol=PROTOCOL, scope="synthetic self-test only", model=MODEL,
                     model_digest=DIGEST, options=OPTIONS, probes=probes, cells=cells,
                     order=order, context_certified=False)
    calls = []

    def mock(endpoint, body=None, timeout=TIMEOUT):
        if endpoint == "/api/tags":
            return {"models": [dict(name=MODEL, digest=DIGEST)]}
        calls.append(sha(canon(body)))
        return dict(model=MODEL, done=True, done_reason="stop",
                    message=dict(content="A supported answer."),
                    prompt_eval_count=120, eval_count=12)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        state = fresh_state(fake_plan)
        for batch_no in range(1, 4):
            run_infer(out, fake_plan, bodies, state, BATCH_SIZE, requester=mock)
            batch = next(b for b in state["batches"] if b["status"] == "awaiting_scores")
            p, mapping = packet(fake_plan, state, batch)
            require(len(mapping) == 13 and all(not ({"allocation", "image_id", "quality_state", "episode_alias", "probe_id"} & set(x)) for x in p["answers"]), "Blind packet leak")
            decisions = dict(protocol=PROTOCOL, packet_id=p["packet_id"], reviewer="mock reviewer",
                             rows=[dict(response_id=rid,
                                        judgments=dict(criterion_1="yes", criterion_2="no"),
                                        notes="Synthetic self-test scoring") for rid in mapping])
            score_ingest(out, fake_plan, state, _write_temp_json(out / f"decisions_{batch_no}.json", decisions))
            state = read_state(out, fake_plan)
        result = report(out, fake_plan, state)
        require(len(calls) == len(set(calls)) == 39, "Unexpected/duplicate mock calls")
        require(len(state["records"]) == 39 and result["scored"] == 39
                and result["status"] == "calibration_complete" and len(state["batches"]) == 3,
                "Three-batch calibration lifecycle failed")

    # Confirm partial batches survive status/restart and continue without repeating calls.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        state = fresh_state(fake_plan)
        partial_calls = []
        def partial_mock(endpoint, body=None, timeout=TIMEOUT):
            if endpoint == "/api/tags":
                return {"models": [dict(name=MODEL, digest=DIGEST)]}
            partial_calls.append(sha(canon(body)))
            return dict(model=MODEL, done=True, done_reason="stop",
                        message=dict(content="A supported answer."),
                        prompt_eval_count=120, eval_count=12)
        run_infer(out, fake_plan, bodies, state, 3, requester=partial_mock)
        state = read_state(out, fake_plan)
        run_infer(out, fake_plan, bodies, state, BATCH_SIZE, requester=partial_mock)
        require(len(partial_calls) == 13 and len(set(partial_calls)) == 13,
                "Partial batch restart repeated or omitted a request")

    # Confirm a failed call is not retried and continuation requires explicit acknowledgement.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        state = fresh_state(fake_plan)
        failures = []
        def fail_once(endpoint, body=None, timeout=TIMEOUT):
            if endpoint == "/api/tags":
                return {"models": [dict(name=MODEL, digest=DIGEST)]}
            failures.append(sha(canon(body)))
            raise OSError("synthetic transport failure")
        run_infer(out, fake_plan, bodies, state, 1, requester=fail_once)
        try:
            run_infer(out, fake_plan, bodies, state, 1, requester=mock)
        except ValueError:
            pass
        else:
            raise AssertionError("Anomalous continuation did not require explicit acknowledgement")
        run_infer(out, fake_plan, bodies, state, 1, resume_after_anomaly=True, requester=mock)
        require(len(failures) == 1 and state["records"][order[0]]["status"] == "failed",
                "Failed request was retried or overwritten")
    print("H9d common-calibration self-test passed: 2/3-image state construction, 39 mock calls in 3 blinded batches, score ingestion, restart validation, no-retry failure handling. No real inference.")


def _write_temp_json(path, obj):
    save(path, obj)
    return path


if __name__ == "__main__":
    main()
