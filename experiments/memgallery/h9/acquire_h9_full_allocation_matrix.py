#!/usr/bin/env python3
"""BAMO H9d.2: acquire the 114 non-calibration cells of the locked H9 allocation grid.

The 39 H9d.1 common-calibration cells are validated and reused, never re-run.
This stage acquires only the remaining cells from the original-train,
session-disjoint development cohort. No target QA, validation/test data,
adaptive selection, or target transfer is permitted.
"""
import argparse
import collections
import fcntl
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

PROTOCOL = "bamo-h9-full-allocation-matrix-v1"
BATCH_SIZE = 13
EXPECTED_REVIEWER = "ChatGPT GPT-6.2 (model-assisted reviewer)"
DEFAULT_CALIBRATION = Path("results/memgallery/h9_common_calibration_v1")
DEFAULT_OUTPUT = Path("results/memgallery/h9_full_allocation_matrix_v1")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def canon(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                   allow_nan=False) + "\n"
    ).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def load_calibration_module(path):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing H9d.1 runner: {path}")
    spec = importlib.util.spec_from_file_location("h9_common_calibration", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("build", "read_state", "fresh_state", "run_infer",
                 "score_ingest", "packet", "health", "save", "load",
                 "canon", "sha", "digest", "interval"):
        require(hasattr(mod, name), f"H9d.1 runner missing required function: {name}")
    return mod


def build(root, calibration_output, helper_dir=None):
    root = Path(root).resolve()
    calibration_output = (root / calibration_output).resolve()
    h9_dir = root / "experiments/memgallery/h9"
    cal = load_calibration_module(h9_dir / "acquire_h9_common_calibration.py")

    # Rebuild the original locked H9d.1 plan from its hashed sources.
    # This also re-verifies the H9b pool, H9c lock, image bytes, allocation
    # accounting, model digest, prompts, and all 39 calibration request bodies.
    cal_plan, _ = cal.build(root, helper_dir)
    require(cal_plan.get("protocol") == cal.PROTOCOL,
            "Unexpected H9d.1 calibration protocol")
    private_path = calibration_output / "plan_private.json"
    state_path = calibration_output / "state.json"
    summary_path = calibration_output / "summary.json"
    cells_path = calibration_output / "calibration_cells.json"
    require(all(p.is_file() for p in (private_path, state_path, summary_path, cells_path)),
            "H9d.1 calibration artifacts are incomplete")
    require(load(private_path) == cal_plan,
            "Saved H9d.1 plan differs from the rebuilt locked plan")

    cal_state = cal.read_state(calibration_output, cal_plan)
    cal_summary = load(summary_path)
    cal_cells = load(cells_path)
    cal_plan_sha = sha(canon(cal_plan))
    require(cal_summary.get("status") == "calibration_complete",
            "H9d.1 calibration is not complete")
    require(cal_summary.get("plan_sha256") == cal_plan_sha,
            "H9d.1 summary plan hash mismatch")
    require(cal_summary.get("planned_cells") == 39
            and cal_summary.get("reserved_cells") == 39
            and cal_summary.get("scored") == 39
            and cal_summary.get("failed") == 0,
            "H9d.1 summary counts mismatch")
    require(cal_summary.get("exact_scored") == 38
            and cal_summary.get("partial_scored") == 1,
            "H9d.1 exact/partial scoring inventory mismatch")
    require(len(cal_state.get("records", {})) == 39
            and all(r.get("status") == "scored"
                    for r in cal_state["records"].values()),
            "H9d.1 state does not contain 39 scored records")
    require(len(cal_state.get("batches", [])) == 3
            and all(b.get("status") == "closed" for b in cal_state["batches"]),
            "H9d.1 scoring batches are not all closed")
    for batch in cal_state["batches"]:
        decision_path = calibration_output / f"batch_{batch['number']:03d}" / "score_decisions.json"
        decisions = load(decision_path)
        require(decisions.get("reviewer") == EXPECTED_REVIEWER,
                "H9d.1 reviewer identity differs across the locked calibration protocol")
    require(len(cal_cells) == 39
            and all(r.get("status") == "scored" for r in cal_cells),
            "H9d.1 calibration_cells inventory mismatch")
    cal_cell_ids = {c["cell_id"] for c in cal_plan["cells"]}
    require(cal_cell_ids == set(cal_state["records"])
            == {c["cell_id"] for c in cal_cells},
            "H9d.1 cell IDs differ across plan/state/summary artifacts")
    cal_records = cal_state["records"]
    for row in cal_cells:
        require(row.get("reward_interval") == cal_records[row["cell_id"]].get("reward_interval"),
                "H9d.1 calibration_cells reward interval differs from state")

    pool_dir = root / "results/memgallery/h9_quality_pool_v1"
    episodes = {}
    for ep in (f"h9ep{i:02d}" for i in range(1, 6)):
        ep_dir = pool_dir / ep
        history = load(ep_dir / "history.json")
        arms = load(ep_dir / "allocations.json")
        image_ids = [x["image_id"] for x in history["images"]]
        m = len(image_ids)
        require(m in (2, 3), f"{ep}: expected two or three images")
        arm_by = {x["allocation"]: x for x in arms}
        require(len(arm_by) == 3 ** m, f"{ep}: allocation grid is incomplete")
        expected_grid = {
            "".join(x) for x in itertools.product("DLM", repeat=m)
        }
        require(set(arm_by) == expected_grid, f"{ep}: allocation-state inventory mismatch")
        episodes[ep] = (ep_dir, history, image_ids, arm_by)

    all_rows = []
    bodies = {}
    import base64
    for q in cal_plan["probes"]:
        ep = q["episode_alias"]
        require(ep in episodes, f"{q['probe_id']}: unknown episode")
        ep_dir, history, image_ids, arm_by = episodes[ep]
        target_id = q["image_id"]
        require(target_id in image_ids, f"{q['probe_id']}: target image missing")
        target_pos = image_ids.index(target_id)

        for allocation, arm in sorted(arm_by.items()):
            require(len(allocation) == len(image_ids)
                    and set(allocation) <= set("DLM"),
                    f"{ep}/{allocation}: invalid allocation state")
            expected_images = [
                iid for iid, level in zip(image_ids, allocation) if level != "D"
            ]
            payload_ids = [im["image_id"] for im in arm["images"]]
            require(arm.get("image_ids") == expected_images
                    and payload_ids == expected_images,
                    f"{ep}/{allocation}: allocation metadata/payload mismatch")

            prefix_path = ep_dir / arm["prefix"]
            prefix = prefix_path.read_text(encoding="utf-8")
            require(prefix.endswith("Evaluation question: "),
                    f"{ep}/{allocation}: prompt prefix contract mismatch")
            prompt = prefix + q["question"] + "\nAnswer:"
            message = dict(role="user", content=prompt)
            image_payloads = []
            for im in arm["images"]:
                raw = (ep_dir / im["asset"]).read_bytes()
                require(len(raw) == im["bytes"] and sha(raw) == im["sha256"],
                        f"{ep}/{allocation}: image payload hash/size mismatch")
                image_payloads.append(base64.b64encode(raw).decode("ascii"))
            if image_payloads:
                message["images"] = image_payloads

            body = dict(
                model=cal_plan["model"], stream=False, think=False,
                messages=[message], options=cal_plan["options"]
            )
            cell_id = f"{ep}__{q['probe_id']}__{allocation}"
            row = dict(
                cell_id=cell_id, episode_alias=ep, probe_id=q["probe_id"],
                review_id=q["review_id"], image_id=target_id,
                allocation=allocation, quality_state=allocation[target_pos],
                memory_bytes=arm["memory_bytes"],
                question=q["question"],
                reference_answer=q["reference_answer"],
                rubric=q["rubric"], rubric_type=q["rubric_type"],
                request_sha256=sha(canon(body)),
                prompt_bytes=len(prompt.encode("utf-8")),
                image_count=len(image_payloads)
            )
            require(cell_id not in bodies, f"Duplicate full-grid cell: {cell_id}")
            all_rows.append(row)
            bodies[cell_id] = body

    require(len(all_rows) == 153, f"Expected 153 full-grid cells, found {len(all_rows)}")
    require(len({r["cell_id"] for r in all_rows}) == 153,
            "Duplicate full-grid cell IDs")
    require(cal_cell_ids <= {r["cell_id"] for r in all_rows},
            "H9d.1 calibration cells are not a subset of the full allocation grid")
    full_by_id = {r["cell_id"]: r for r in all_rows}
    calibration_by_id = {r["cell_id"]: r for r in cal_plan["cells"]}
    for cell_id in cal_cell_ids:
        require(full_by_id[cell_id] == calibration_by_id[cell_id],
                f"Full-grid reconstruction differs from H9d.1 common cell: {cell_id}")

    remaining = [r for r in all_rows if r["cell_id"] not in cal_cell_ids]
    require(len(remaining) == 114, f"Expected 114 remaining cells, found {len(remaining)}")
    expected_by_episode = {
        "h9ep01": 24, "h9ep02": 48, "h9ep03": 18,
        "h9ep04": 6, "h9ep05": 18
    }
    actual_by_episode = collections.Counter(r["episode_alias"] for r in remaining)
    require(dict(actual_by_episode) == expected_by_episode,
            f"Remaining-cell episode counts mismatch: {dict(actual_by_episode)}")

    remaining.sort(key=lambda r: (
        sha(("BAMO-H9-FULL-ALLOCATION-v1|" + r["cell_id"]).encode()),
        r["cell_id"]
    ))
    order = [r["cell_id"] for r in remaining]

    plan = dict(
        protocol=PROTOCOL,
        scope=(
            "original-train session-disjoint development; full allocation "
            "reward matrix; no target QA, validation/test data, adaptive "
            "selection during acquisition, or target transfer; single "
            "model-assisted semantic reviewer; context certification not established"
        ),
        source_calibration_plan_sha256=cal_plan_sha,
        source_calibration_state_sha256=digest(state_path),
        source_calibration_summary_sha256=digest(summary_path),
        source_calibration_cells_sha256=digest(cells_path),
        source_lock_summary_sha256=cal_plan["source_lock_summary_sha256"],
        source_lock_manifest_sha256=cal_plan["source_lock_manifest_sha256"],
        source_pool_summary_sha256=cal_plan["source_pool_summary_sha256"],
        source_pool_manifest_sha256=cal_plan["source_pool_manifest_sha256"],
        source_generation_state_sha256=cal_plan["source_generation_state_sha256"],
        model=cal_plan["model"], model_digest=cal_plan["model_digest"],
        options=cal_plan["options"],
        full_grid_cells=153, preexisting_calibration_cells=39,
        reward_calls_authorized=114, batch_size=BATCH_SIZE,
        calibration_rule=cal_plan["calibration_rule"],
        allocation_rule=(
            "For every validated probe, evaluate every D/L/M allocation "
            "state over all images in its episode; preserve the locked "
            "historical text and original image ordering."
        ),
        probes=cal_plan["probes"], cells=remaining, order=order,
        context_certified=False
    )
    return cal, plan, bodies, cal_plan, cal_state


def report(out, plan, state, cal=None):
    writer = cal.save if cal is not None else save
    records = state.get("records", {})
    statuses = collections.Counter(r["status"] for r in records.values())
    failed_states = {"failed", "interrupted", "context_flagged"}
    by_episode = {}
    for ep in sorted({c["episode_alias"] for c in plan["cells"]}):
        cells = [c for c in plan["cells"] if c["episode_alias"] == ep]
        rr = [records.get(c["cell_id"], {}) for c in cells]
        by_episode[ep] = dict(
            cells=len(cells),
            attempted=sum(x.get("status") not in (None, "queued") for x in rr),
            answered=sum(x.get("status") in ("answered", "scored") for x in rr),
            scored=sum(x.get("status") == "scored" for x in rr),
            failed=sum(x.get("status") in failed_states for x in rr)
        )

    by_probe = []
    for q in plan["probes"]:
        cells = [c for c in plan["cells"] if c["probe_id"] == q["probe_id"]]
        rewards = {}
        for c in cells:
            rec = records.get(c["cell_id"], {})
            rewards[c["allocation"]] = (
                rec.get("reward_interval") if rec.get("status") == "scored"
                else None
            )
        by_probe.append(dict(
            episode_alias=q["episode_alias"], probe_id=q["probe_id"],
            image_id=q["image_id"], allocation_rewards=rewards
        ))

    all_scored = (
        len(records) == 114
        and all(x.get("status") == "scored" for x in records.values())
    )
    awaiting = any(b.get("status") == "awaiting_scores"
                   for b in state.get("batches", []))
    attempted = sum(x.get("status") != "queued" for x in records.values())
    scored = sum(x.get("status") == "scored" for x in records.values())
    exact = sum(
        x.get("reward_interval", [0, 1])[0]
        == x.get("reward_interval", [0, 1])[1]
        for x in records.values() if x.get("status") == "scored"
    )
    partial = sum(
        0 < x["reward_interval"][1] - x["reward_interval"][0] < 1
        for x in records.values() if x.get("status") == "scored"
    )
    summary = dict(
        protocol=PROTOCOL,
        status=(
            "full_allocation_matrix_complete" if all_scored
            else "full_allocation_matrix_scoring_pending" if awaiting
            else "full_allocation_matrix_in_progress" if len(records) < 114
            else "full_allocation_matrix_audit_pending"
        ),
        scope=plan["scope"], plan_sha256=sha(canon(plan)),
        reward_calls_authorized=114, planned_cells=114,
        full_grid_cells=153, preexisting_calibration_cells=39,
        reserved_cells=len(records), attempted=attempted,
        statuses=dict(statuses), scored=scored, exact_scored=exact,
        partial_scored=partial,
        failed=sum(x.get("status") in failed_states for x in records.values()),
        cost={
            k: dict(
                known_sum=sum(x[k] for x in records.values() if x.get(k) is not None),
                missing=sum(x.get(k) is None for x in records.values()
                            if x.get("status") != "queued")
            )
            for k in ("prompt_tokens", "generated_tokens", "seconds")
        },
        batches=[
            {k: b.get(k) for k in ("number", "status", "selected", "packet_id")}
            for b in state.get("batches", [])
        ],
        by_episode=by_episode, by_probe=by_probe,
        context_certified=False, target_qa_fields_used=0,
        validation_test_dialogue_files_opened=0,
        model_calls=sum(x.get("status") in (
            "started", "interrupted", "failed", "answered",
            "context_flagged", "scored"
        ) for x in records.values())
    )
    writer(out / "summary.json", summary)
    writer(out / "oracle_cells.json", [
        {
            **c,
            "status": records.get(c["cell_id"], {}).get("status", "unattempted"),
            "reward_interval": records.get(c["cell_id"], {}).get(
                "reward_interval", [0.0, 1.0]
            )
        }
        for c in plan["cells"]
    ])
    return summary


def calibration_judgment_index(cal_plan, cal_state, cal):
    by_cell = {c["cell_id"]: c for c in cal_plan["cells"]}
    index = {}
    fields = ("question", "reference_answer", "rubric", "rubric_type")
    for cell_id, rec in cal_state["records"].items():
        if rec.get("status") != "scored":
            continue
        c = by_cell[cell_id]
        key_obj = {k: c[k] for k in fields}
        key_obj["answer"] = rec["answer"]
        key = sha(canon(key_obj))
        judgments = rec["judgments"]
        require(key not in index or index[key] == judgments,
                "H9d.1 contains conflicting judgments for an identical answer")
        index[key] = judgments
    return index


def validate_cross_stage_scores(out, plan, state, decisions_path,
                                cal_plan, cal_state, cal):
    batch = next(
        (b for b in state["batches"] if b.get("status") == "awaiting_scores"),
        None
    )
    require(batch is not None, "No H9d.2 batch is awaiting scores")
    packet, mapping = cal.packet(plan, state, batch)
    batch_dir = out / f"batch_{batch['number']:03d}"
    require(packet == load(batch_dir / "scoring_packet.json")
            and mapping == load(batch_dir / "scoring_mapping_private.json"),
            "H9d.2 blind packet/mapping changed")
    decisions = load(decisions_path)
    require(decisions.get("protocol") == PROTOCOL
            and decisions.get("packet_id") == packet["packet_id"],
            "H9d.2 scoring packet ID/protocol mismatch")
    require(decisions.get("reviewer") == EXPECTED_REVIEWER,
            "H9d.2 reviewer must match the locked H9d.1 reviewer")
    rows = {r["response_id"]: r for r in decisions.get("rows", [])}
    require(len(rows) == len(decisions.get("rows", []))
            and set(rows) == set(mapping),
            "H9d.2 scoring response inventory mismatch")

    prior = calibration_judgment_index(cal_plan, cal_state, cal)
    by_cell = {c["cell_id"]: c for c in plan["cells"]}
    fields = ("question", "reference_answer", "rubric", "rubric_type")
    for response_id, cell_id in mapping.items():
        c = by_cell[cell_id]
        key_obj = {k: c[k] for k in fields}
        key_obj["answer"] = state["records"][cell_id]["answer"]
        key = sha(canon(key_obj))
        judgments = rows[response_id].get("judgments")
        if key in prior:
            require(judgments == prior[key],
                    "H9d.2 judgment conflicts with an identical H9d.1 answer; "
                    "resolve reviewer inconsistency before ingest")
    return decisions


def self_test():
    cal = load_calibration_module(
        Path("experiments/memgallery/h9/acquire_h9_common_calibration.py")
    )
    # Preserve and test the H9d.1 acquisition lifecycle first.
    cal.self_test()

    expected = {
        "h9ep01": 24, "h9ep02": 48, "h9ep03": 18,
        "h9ep04": 6, "h9ep05": 18
    }
    probe_counts = {
        "h9ep01": 4, "h9ep02": 2, "h9ep03": 3,
        "h9ep04": 1, "h9ep05": 3
    }
    image_counts = {
        "h9ep01": 2, "h9ep02": 3, "h9ep03": 2,
        "h9ep04": 2, "h9ep05": 2
    }
    total = 0
    for ep, nprobes in probe_counts.items():
        m = image_counts[ep]
        states = {"".join(x) for x in itertools.product("DLM", repeat=m)}
        for _ in range(nprobes):
            common = {"D" * m}
            common.add("L" + "D" * (m - 1))
            common.add("M" + "D" * (m - 1))
            remaining = states - common
            require(len(remaining) == 3 ** m - 3,
                    f"{ep}: incorrect remaining state count")
            total += len(remaining)
        require(nprobes * (3 ** m - 3) == expected[ep],
                f"{ep}: expected remaining count mismatch")
    require(total == 114 and sum(expected.values()) == 114,
            "Full-grid accounting must equal 114 remaining cells")
    print("H9d.2 self-test passed: H9d.1 lifecycle plus 114-cell full-grid accounting. No real inference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[
        "self-test", "plan", "check", "infer", "ingest", "status"
    ])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--helper-dir", type=Path)
    parser.add_argument("--calibration-output", type=Path,
                        default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--limit", type=int, default=BATCH_SIZE)
    parser.add_argument("--resume-after-anomaly", action="store_true")
    args = parser.parse_args()

    if args.action == "self-test":
        self_test()
        return

    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    cal_output = (
        args.calibration_output if args.calibration_output.is_absolute()
        else root / args.calibration_output
    )
    cal, plan, bodies, cal_plan, cal_state = build(
        root, cal_output, args.helper_dir
    )

    # Reuse the proven H9d.1 lifecycle functions with a distinct H9d.2 protocol.
    cal.PROTOCOL = PROTOCOL
    cal.BATCH_SIZE = BATCH_SIZE
    cal.report = report

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        private = output / "plan_private.json"

        if args.action == "plan":
            if private.exists():
                require(load(private) == plan,
                        "Existing H9d.2 plan differs; preserve prior plan")
            else:
                require(not any(
                    p.name not in (".lock",) for p in output.iterdir()
                ), "Output directory is nonempty without a plan; inspect and preserve")
                save(private, plan)
            if (output / "state.json").exists():
                state = cal.read_state(output, plan)
            else:
                state = cal.fresh_state(plan)
                save(output / "state.json", state)
            report(output, plan, state, cal)
            print(json.dumps({
                "protocol": PROTOCOL,
                "plan_sha256": sha(canon(plan)),
                "full_grid_cells": 153,
                "preexisting_calibration_cells": 39,
                "reward_calls_authorized": 114,
                "planned_cells": 114,
                "batches": 9,
                "batch_size": BATCH_SIZE,
                "by_episode": {
                    "h9ep01": 24, "h9ep02": 48, "h9ep03": 18,
                    "h9ep04": 6, "h9ep05": 18
                },
                "model_calls": 0,
                "context_certified": False
            }, indent=2))
            return

        require(private.is_file() and load(private) == plan,
                "Run plan first or locked source inputs changed")
        state = cal.read_state(output, plan)

        if args.action == "check":
            cal.health(plan)
            print(json.dumps({
                "model": plan["model"], "digest": plan["model_digest"],
                "health": "ok", "chat_calls": 0
            }, indent=2))
        elif args.action == "status":
            print(json.dumps(report(output, plan, state, cal),
                             indent=2, ensure_ascii=False))
        elif args.action == "infer":
            cal.run_infer(
                output, plan, bodies, state, args.limit,
                args.resume_after_anomaly
            )
        elif args.action == "ingest":
            require(args.decisions is not None,
                    "--decisions is required")
            validate_cross_stage_scores(
                output, plan, state, args.decisions,
                cal_plan, cal_state, cal
            )
            cal.score_ingest(output, plan, state, args.decisions)
            state = cal.read_state(output, plan)
            print(json.dumps(report(output, plan, state, cal),
                             indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
