#!/usr/bin/env python3
"""Offline H9d.2 audit and descriptive analysis.

Reads the locked H9d.1 common-calibration artifacts and H9d.2 full-allocation
artifacts. It does not call a model, modify acquisition records, access target
QA, or open validation/test dialogue files. Outputs are written to a separate
audit directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_REVIEWER = "ChatGPT GPT-6.2 (model-assisted reviewer)"
EXPECTED_EPISODE_NEW = {
    "h9ep01": 24, "h9ep02": 48, "h9ep03": 18,
    "h9ep04": 6, "h9ep05": 18,
}
EXPECTED_EPISODE_FULL = {
    "h9ep01": 36, "h9ep02": 54, "h9ep03": 27,
    "h9ep04": 9, "h9ep05": 27,
}
STATES = ("D", "L", "M")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_json(path: Path):
    require(path.is_file(), f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_bytes(obj) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def reward_interval_from_judgments(judgments):
    require(set(judgments) == {"criterion_1", "criterion_2"},
            "Invalid criterion inventory")
    require(set(judgments.values()) <= {"yes", "no", "uncertain"},
            "Invalid judgment value")
    lower = sum(v == "yes" for v in judgments.values()) / 2
    upper = lower + sum(v == "uncertain" for v in judgments.values()) / 2
    return [lower, upper]


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def verify_stage(stage_dir: Path, cells_filename: str, expected_cells: int,
                 expected_exact: int, expected_partial: int,
                 expected_batches: int, expected_status: str):
    summary = load_json(stage_dir / "summary.json")
    plan = load_json(stage_dir / "plan_private.json")
    state = load_json(stage_dir / "state.json")
    cells = load_json(stage_dir / cells_filename)

    plan_hash = sha_bytes(canonical_bytes(plan))
    require(summary.get("plan_sha256") == plan_hash,
            f"{stage_dir.name}: summary plan SHA mismatch")
    require(state.get("plan_sha256") == plan_hash,
            f"{stage_dir.name}: state plan SHA mismatch")
    require(summary.get("status") == expected_status,
            f"{stage_dir.name}: unexpected summary status")
    require(len(plan.get("cells", [])) == expected_cells,
            f"{stage_dir.name}: plan cell count mismatch")
    require(len(cells) == expected_cells,
            f"{stage_dir.name}: exported cell count mismatch")
    require(len(state.get("records", {})) == expected_cells,
            f"{stage_dir.name}: state record count mismatch")
    require(len(state.get("batches", [])) == expected_batches,
            f"{stage_dir.name}: batch count mismatch")
    require(all(b.get("status") == "closed" for b in state["batches"]),
            f"{stage_dir.name}: at least one batch is not closed")

    plan_by_id = {x["cell_id"]: x for x in plan["cells"]}
    cell_by_id = {x["cell_id"]: x for x in cells}
    records = state["records"]
    require(len(plan_by_id) == expected_cells, "Duplicate plan cell IDs")
    require(set(plan_by_id) == set(cell_by_id) == set(records),
            f"{stage_dir.name}: plan/cell/state inventories differ")

    exact = partial = 0
    for cell_id, plan_cell in plan_by_id.items():
        row = cell_by_id[cell_id]
        rec = records[cell_id]
        for key, value in plan_cell.items():
            require(row.get(key) == value,
                    f"{stage_dir.name}: exported cell differs from plan: {cell_id}/{key}")
        require(row.get("status") == "scored" and rec.get("status") == "scored",
                f"{stage_dir.name}: unscored cell {cell_id}")
        interval = row.get("reward_interval")
        require(isinstance(interval, list) and len(interval) == 2,
                f"{cell_id}: malformed reward interval")
        lo, hi = map(float, interval)
        require(0.0 <= lo <= hi <= 1.0, f"{cell_id}: invalid reward interval")
        require(rec.get("reward_interval") == interval,
                f"{cell_id}: cell/state reward interval mismatch")
        expected_interval = reward_interval_from_judgments(rec["judgments"])
        require(all(close(x, y) for x, y in zip(interval, expected_interval)),
                f"{cell_id}: reward interval does not match judgments")
        if close(lo, hi):
            exact += 1
        else:
            partial += 1

        raw_hash = rec.get("raw_sha256")
        require(bool(raw_hash), f"{cell_id}: missing raw response hash")
        raw_path = stage_dir / "raw" / (cell_id.replace("/", "__") + ".json")
        require(raw_path.is_file() and sha_file(raw_path) == raw_hash,
                f"{cell_id}: raw response missing or SHA mismatch")
        raw = load_json(raw_path)
        require(raw.get("message", {}).get("content") == rec.get("answer"),
                f"{cell_id}: raw answer/state mismatch")
        require(raw.get("prompt_eval_count") == rec.get("prompt_tokens")
                and raw.get("eval_count") == rec.get("generated_tokens"),
                f"{cell_id}: raw token counters/state mismatch")

    require(exact == expected_exact and partial == expected_partial,
            f"{stage_dir.name}: exact/partial inventory mismatch "
            f"(exact={exact}, partial={partial})")
    require(summary.get("scored") == expected_cells
            and summary.get("exact_scored") == expected_exact
            and summary.get("partial_scored") == expected_partial
            and summary.get("failed") == 0,
            f"{stage_dir.name}: summary score counts mismatch")

    # Independently verify every closed blinded scoring batch and decision file.
    for batch in state["batches"]:
        batch_dir = stage_dir / f"batch_{batch['number']:03d}"
        packet = load_json(batch_dir / "scoring_packet.json")
        mapping = load_json(batch_dir / "scoring_mapping_private.json")
        decisions = load_json(batch_dir / "score_decisions.json")
        require(packet.get("packet_id") == batch.get("packet_id")
                and decisions.get("packet_id") == batch.get("packet_id"),
                f"{stage_dir.name}: packet ID mismatch in batch {batch['number']}")
        require(decisions.get("reviewer") == EXPECTED_REVIEWER,
                f"{stage_dir.name}: reviewer identity mismatch")
        require(sha_bytes(canonical_bytes(decisions)) == batch.get("score_sha256"),
                f"{stage_dir.name}: score decision SHA mismatch")
        mapped = set(mapping.values())
        selected = set(batch.get("selected", []))
        require(mapped == selected, f"{stage_dir.name}: scoring mapping/selection mismatch")
        decision_rows = {x["response_id"]: x for x in decisions.get("rows", [])}
        require(set(decision_rows) == set(mapping),
                f"{stage_dir.name}: response IDs differ from scoring mapping")
        for response_id, cell_id in mapping.items():
            require(decision_rows[response_id].get("judgments")
                    == records[cell_id].get("judgments"),
                    f"{cell_id}: decisions/state judgments mismatch")

    return {
        "summary": summary,
        "plan": plan,
        "state": state,
        "cells": cells,
        "plan_hash": plan_hash,
        "input_hashes": {
            "summary.json": sha_file(stage_dir / "summary.json"),
            "plan_private.json": sha_file(stage_dir / "plan_private.json"),
            "state.json": sha_file(stage_dir / "state.json"),
            cells_filename: sha_file(stage_dir / cells_filename),
        },
    }


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def interval_stats(rows):
    lows = [float(x["reward_interval"][0]) for x in rows]
    highs = [float(x["reward_interval"][1]) for x in rows]
    mids = [(a + b) / 2 for a, b in zip(lows, highs)]
    return {
        "n": len(rows),
        "mean_lower": mean(lows),
        "mean_midpoint": mean(mids),
        "mean_upper": mean(highs),
        "exact": sum(close(a, b) for a, b in zip(lows, highs)),
        "partial": sum(not close(a, b) for a, b in zip(lows, highs)),
    }


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                else v for k, v in row.items()
            })


def difference_interval(a, b):
    """Interval for a-b."""
    return [float(a[0]) - float(b[1]), float(a[1]) - float(b[0])]


def classify_difference(iv):
    if iv[0] > 0:
        return "robust_positive"
    if iv[1] < 0:
        return "robust_negative"
    return "overlaps_zero"


def calibration_effect_rows(cal_cells, image_order):
    by_probe = defaultdict(list)
    for row in cal_cells:
        by_probe[row["probe_id"]].append(row)
    out = []
    for probe_id, rows in sorted(by_probe.items()):
        require(len(rows) == 3, f"{probe_id}: expected exactly 3 calibration cells")
        image_id = rows[0]["image_id"]
        order = image_order[rows[0]["episode_alias"]]
        require(image_id in order, f"{probe_id}: target image not in episode order")
        pos = order.index(image_id)
        by_state = {}
        for row in rows:
            alloc = row["allocation"]
            require(len(alloc) == len(order), f"{probe_id}: allocation length mismatch")
            require(all(ch == "D" for i, ch in enumerate(alloc) if i != pos),
                    f"{probe_id}: calibration retained a non-target image")
            state = alloc[pos]
            require(state in STATES and state not in by_state,
                    f"{probe_id}: duplicate/invalid calibration state")
            by_state[state] = row["reward_interval"]
        require(set(by_state) == set(STATES), f"{probe_id}: missing D/L/M calibration state")
        ld = difference_interval(by_state["L"], by_state["D"])
        ml = difference_interval(by_state["M"], by_state["L"])
        md = difference_interval(by_state["M"], by_state["D"])
        out.append({
            "episode_alias": rows[0]["episode_alias"],
            "probe_id": probe_id,
            "image_id": image_id,
            "reward_D": by_state["D"],
            "reward_L": by_state["L"],
            "reward_M": by_state["M"],
            "L_minus_D": ld,
            "L_minus_D_class": classify_difference(ld),
            "M_minus_L": ml,
            "M_minus_L_class": classify_difference(ml),
            "M_minus_D": md,
            "M_minus_D_class": classify_difference(md),
        })
    return out


def factorial_decomposition(rows):
    """Balanced 3-level factorial decomposition using reward interval midpoints."""
    n_images = len(rows[0]["allocation"])
    values = {tuple(r["allocation"]): sum(r["reward_interval"]) / 2 for r in rows}
    expected = set(itertools.product(STATES, repeat=n_images))
    require(set(values) == expected and len(values) == len(expected),
            f"{rows[0]['probe_id']}: incomplete factorial grid")
    grand = mean(list(values.values()))
    marginal = {}
    main = {}
    for i in range(n_images):
        marginal[i] = {
            s: mean([v for alloc, v in values.items() if alloc[i] == s])
            for s in STATES
        }
        main[i] = {s: marginal[i][s] - grand for s in STATES}

    pair_residuals = {}
    pair_values = []
    for i in range(n_images):
        for j in range(i + 1, n_images):
            table = {}
            for a in STATES:
                for b in STATES:
                    conditional = mean([
                        v for alloc, v in values.items()
                        if alloc[i] == a and alloc[j] == b
                    ])
                    residual = conditional - marginal[i][a] - marginal[j][b] + grand
                    table[a + b] = residual
                    pair_values.append(residual)
            pair_residuals[(i, j)] = table

    pair_rms = math.sqrt(mean([x * x for x in pair_values])) if pair_values else 0.0
    pair_max = max([abs(x) for x in pair_values], default=0.0)

    triple_values = []
    if n_images == 3:
        for alloc, y in values.items():
            fitted_lower = grand
            for i in range(n_images):
                fitted_lower += main[i][alloc[i]]
            for (i, j), table in pair_residuals.items():
                fitted_lower += table[alloc[i] + alloc[j]]
            triple_values.append(y - fitted_lower)
    triple_rms = (
        math.sqrt(mean([x * x for x in triple_values]))
        if triple_values else 0.0
    )
    main_ranges = [
        max(marginal[i].values()) - min(marginal[i].values())
        for i in range(n_images)
    ]
    return {
        "n_images": n_images,
        "grand_mean": grand,
        "mean_main_effect_range": mean(main_ranges),
        "max_main_effect_range": max(main_ranges, default=0.0),
        "pairwise_interaction_rms": pair_rms,
        "pairwise_interaction_max_abs": pair_max,
        "three_way_interaction_rms": triple_rms,
    }, marginal, main


def pareto_rows(rows):
    out = []
    for row in rows:
        budget = int(row["memory_bytes"])
        reward_lower = float(row["reward_interval"][0])
        dominated = any(
            int(other["memory_bytes"]) <= budget
            and float(other["reward_interval"][0]) >= reward_lower
            and (
                int(other["memory_bytes"]) < budget
                or float(other["reward_interval"][0]) > reward_lower
            )
            for other in rows if other["cell_id"] != row["cell_id"]
        )
        if not dominated:
            out.append({
                "episode_alias": row["episode_alias"],
                "probe_id": row["probe_id"],
                "image_id": row["image_id"],
                "allocation": row["allocation"],
                "memory_bytes": budget,
                "reward_lower": reward_lower,
                "reward_midpoint": sum(row["reward_interval"]) / 2,
                "reward_upper": float(row["reward_interval"][1]),
                "cell_id": row["cell_id"],
            })
    return sorted(out, key=lambda x: (
        x["probe_id"], x["memory_bytes"], -x["reward_lower"], x["allocation"]
    ))


def run_audit(root: Path, output: Path):
    base = root / "results" / "memgallery"
    cal_dir = base / "h9_common_calibration_v1"
    full_dir = base / "h9_full_allocation_matrix_v1"

    cal = verify_stage(
        cal_dir, "calibration_cells.json", 39, 38, 1, 3,
        "calibration_complete"
    )
    full = verify_stage(
        full_dir, "oracle_cells.json", 114, 114, 0, 9,
        "full_allocation_matrix_complete"
    )

    # Verify that H9d.2 is cryptographically tied to the exact H9d.1
    # calibration artifacts it claims to reuse.
    require(full["plan"].get("source_calibration_plan_sha256") == cal["plan_hash"],
            "H9d.2 source calibration plan hash mismatch")
    require(
        full["plan"].get("source_calibration_state_sha256")
        == sha_file(cal_dir / "state.json"),
        "H9d.2 source calibration state hash mismatch"
    )
    require(
        full["plan"].get("source_calibration_summary_sha256")
        == sha_file(cal_dir / "summary.json"),
        "H9d.2 source calibration summary hash mismatch"
    )
    require(
        full["plan"].get("source_calibration_cells_sha256")
        == sha_file(cal_dir / "calibration_cells.json"),
        "H9d.2 source calibration cell inventory hash mismatch"
    )
    require(full["plan"].get("probes") == cal["plan"].get("probes"),
            "H9d.1 and H9d.2 probe definitions differ")

    cal_rows = cal["cells"]
    full_rows = full["cells"]
    cal_ids = {x["cell_id"] for x in cal_rows}
    full_ids = {x["cell_id"] for x in full_rows}
    require(not (cal_ids & full_ids), "Calibration and new matrix cell IDs overlap")
    require(dict(Counter(x["episode_alias"] for x in full_rows)) == EXPECTED_EPISODE_NEW,
            "H9d.2 per-episode counts do not match the locked remaining-cell inventory")
    require(dict(Counter(x["episode_alias"] for x in cal_rows)) == {
        "h9ep01": 12, "h9ep02": 6, "h9ep03": 9,
        "h9ep04": 3, "h9ep05": 9
    }, "H9d.1 per-episode counts do not match the locked calibration triplets")
    all_rows = cal_rows + full_rows
    require(len(all_rows) == 153 and len({x["cell_id"] for x in all_rows}) == 153,
            "Combined full-grid inventory is not 153 unique cells")

    image_order = {}
    for ep in sorted({x["episode_alias"] for x in all_rows}):
        history = load_json(base / "h9_quality_pool_v1" / ep / "history.json")
        image_order[ep] = [x["image_id"] for x in history["images"]]

    by_probe = defaultdict(list)
    by_episode = defaultdict(list)
    for row in all_rows:
        ep = row["episode_alias"]
        probe = row["probe_id"]
        require(ep in image_order, f"Unknown episode {ep}")
        require(row["image_id"] in image_order[ep], f"{probe}: unknown target image")
        require(len(row["allocation"]) == len(image_order[ep]),
                f"{probe}: allocation length differs from episode image count")
        pos = image_order[ep].index(row["image_id"])
        require(row["quality_state"] == row["allocation"][pos],
                f"{row['cell_id']}: quality_state/allocation mismatch")
        by_probe[probe].append(row)
        by_episode[ep].append(row)

    require(len(by_probe) == 13, f"Expected 13 probes, found {len(by_probe)}")
    require({ep: len(rows) for ep, rows in by_episode.items()} == EXPECTED_EPISODE_FULL,
            "Combined per-episode cell counts do not match the locked full grid")
    for probe_id, rows in by_probe.items():
        ep_set = {x["episode_alias"] for x in rows}
        image_set = {x["image_id"] for x in rows}
        require(len(ep_set) == len(image_set) == 1,
                f"{probe_id}: probe metadata changes across allocation cells")
        for key in ("question", "reference_answer", "rubric", "rubric_type", "review_id"):
            values = {json.dumps(x.get(key), sort_keys=True, ensure_ascii=False) for x in rows}
            require(len(values) == 1,
                    f"{probe_id}: {key} changes across allocation cells")
        m = len(rows[0]["allocation"])
        expected_allocations = {"".join(x) for x in itertools.product(STATES, repeat=m)}
        require({x["allocation"] for x in rows} == expected_allocations,
                f"{probe_id}: allocation grid is incomplete or duplicated")
        require(len(rows) == 3 ** m, f"{probe_id}: incorrect full-grid row count")

    # Verify each probe's calibration triplet is exactly D...D, target-L, target-M.
    calibration_effects = calibration_effect_rows(cal_rows, image_order)

    all_stats = interval_stats(all_rows)
    cal_stats = interval_stats(cal_rows)
    full_stats = interval_stats(full_rows)

    # Cell-level export without question/answer text.
    all_cell_export = []
    for row in sorted(all_rows, key=lambda x: (x["episode_alias"], x["probe_id"], x["allocation"])):
        lo, hi = map(float, row["reward_interval"])
        all_cell_export.append({
            "stage": "H9d.1_calibration" if row["cell_id"] in cal_ids else "H9d.2_full_matrix",
            "cell_id": row["cell_id"],
            "episode_alias": row["episode_alias"],
            "probe_id": row["probe_id"],
            "image_id": row["image_id"],
            "allocation": row["allocation"],
            "quality_state": row["quality_state"],
            "n_images": len(row["allocation"]),
            "memory_bytes": row["memory_bytes"],
            "image_count": row.get("image_count"),
            "prompt_bytes": row.get("prompt_bytes"),
            "reward_lower": lo,
            "reward_midpoint": (lo + hi) / 2,
            "reward_upper": hi,
        })

    episode_summary = []
    for ep, rows in sorted(by_episode.items()):
        stats = interval_stats(rows)
        episode_summary.append({
            "episode_alias": ep,
            "probes": len({x["probe_id"] for x in rows}),
            **stats,
            "mean_memory_bytes": mean([x["memory_bytes"] for x in rows]),
        })

    probe_summary = []
    interaction_summary = []
    main_effect_rows = []
    pareto = []
    for probe_id, rows in sorted(by_probe.items()):
        stats = interval_stats(rows)
        decomposition, marginal, main = factorial_decomposition(rows)
        frontier = pareto_rows(rows)
        probe_summary.append({
            "episode_alias": rows[0]["episode_alias"],
            "probe_id": probe_id,
            "image_id": rows[0]["image_id"],
            "n_images": len(rows[0]["allocation"]),
            **stats,
            "min_memory_bytes": min(x["memory_bytes"] for x in rows),
            "max_memory_bytes": max(x["memory_bytes"] for x in rows),
            "pareto_frontier_cells": len(frontier),
            "pairwise_interaction_rms": decomposition["pairwise_interaction_rms"],
            "three_way_interaction_rms": decomposition["three_way_interaction_rms"],
        })
        interaction_summary.append({
            "episode_alias": rows[0]["episode_alias"],
            "probe_id": probe_id,
            **decomposition,
        })
        for pos in range(len(rows[0]["allocation"])):
            for state in STATES:
                main_effect_rows.append({
                    "episode_alias": rows[0]["episode_alias"],
                    "probe_id": probe_id,
                    "image_position": pos,
                    "state": state,
                    "conditional_mean_midpoint": marginal[pos][state],
                    "main_effect_vs_probe_mean": main[pos][state],
                })
        pareto.extend(frontier)

    allocation_groups = defaultdict(list)
    target_state_groups = defaultdict(list)
    for row in all_rows:
        allocation_groups[(len(row["allocation"]), row["allocation"])].append(row)
        target_state_groups[row["quality_state"]].append(row)

    allocation_summary = []
    for (n_images, allocation), rows in sorted(allocation_groups.items()):
        stats = interval_stats(rows)
        allocation_summary.append({
            "n_images": n_images,
            "allocation": allocation,
            **stats,
            "mean_memory_bytes": mean([x["memory_bytes"] for x in rows]),
        })

    target_quality_summary = []
    for state, rows in sorted(target_state_groups.items()):
        target_quality_summary.append({
            "target_quality_state": state,
            **interval_stats(rows),
            "mean_memory_bytes": mean([x["memory_bytes"] for x in rows]),
        })

    # Aggregate paired calibration contrasts with interval arithmetic.
    contrast_summary = {}
    for name in ("L_minus_D", "M_minus_L", "M_minus_D"):
        intervals = [x[name] for x in calibration_effects]
        contrast_summary[name] = {
            "n_probes": len(intervals),
            "mean_lower": mean([x[0] for x in intervals]),
            "mean_upper": mean([x[1] for x in intervals]),
            "robust_positive_probes": sum(x[name + "_class"] == "robust_positive" for x in calibration_effects),
            "robust_negative_probes": sum(x[name + "_class"] == "robust_negative" for x in calibration_effects),
            "overlaps_zero_probes": sum(x[name + "_class"] == "overlaps_zero" for x in calibration_effects),
        }

    # Full acquisition + calibration cost totals (no new model calls here).
    cost_total = {}
    for key in ("prompt_tokens", "generated_tokens", "seconds"):
        a = cal["summary"]["cost"][key]["known_sum"]
        b = full["summary"]["cost"][key]["known_sum"]
        cost_total[key] = {
            "calibration": a,
            "full_matrix": b,
            "combined": a + b,
        }

    checks = {
        "calibration_39_of_39_scored": True,
        "full_matrix_114_of_114_scored": True,
        "combined_153_unique_cells": True,
        "all_13_probe_grids_complete": True,
        "all_9_full_matrix_batches_closed": True,
        "all_3_calibration_batches_closed": True,
        "raw_response_hashes_verified": True,
        "score_decision_hashes_verified": True,
        "judgments_match_reward_intervals": True,
        "target_quality_state_matches_allocation": True,
        "h9d2_reuses_exact_h9d1_calibration_hashes": True,
        "probe_definitions_identical_across_stages": True,
        "target_qa_fields_used": 0,
        "validation_test_dialogue_files_opened": 0,
        "model_calls_during_audit": 0,
    }

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "all_cells.csv", all_cell_export)
    write_csv(output / "episode_summary.csv", episode_summary)
    write_csv(output / "probe_summary.csv", probe_summary)
    write_csv(output / "allocation_summary.csv", allocation_summary)
    write_csv(output / "target_quality_summary.csv", target_quality_summary)
    write_csv(output / "calibration_effects.csv", calibration_effects)
    write_csv(output / "interaction_summary.csv", interaction_summary)
    write_csv(output / "main_effects.csv", main_effect_rows)
    write_csv(output / "pareto_frontiers.csv", pareto)

    result = {
        "protocol": "bamo-h9-full-allocation-matrix-audit-v1",
        "status": "audit_passed",
        "scope": (
            "offline integrity audit and descriptive analysis of original-train "
            "session-disjoint development; no target QA, validation/test data, "
            "target transfer, or model inference"
        ),
        "context_certified": False,
        "cohort": {
            "full_grid_cells": 153,
            "calibration_cells": 39,
            "new_full_matrix_cells": 114,
            "probes": len(by_probe),
            "episodes": len(by_episode),
            "calibration_batches": len(cal["state"]["batches"]),
            "full_matrix_batches": len(full["state"]["batches"]),
        },
        "reward_summary": {
            "combined": all_stats,
            "calibration": cal_stats,
            "new_full_matrix": full_stats,
        },
        "calibration_paired_contrasts": contrast_summary,
        "cost_total": cost_total,
        "interaction_summary": {
            "probes": len(interaction_summary),
            "mean_pairwise_interaction_rms": mean([
                x["pairwise_interaction_rms"] for x in interaction_summary
            ]),
            "mean_three_way_interaction_rms": mean([
                x["three_way_interaction_rms"] for x in interaction_summary
            ]),
        },
        "checks": checks,
        "source_hashes": {
            "calibration": cal["input_hashes"],
            "full_matrix": full["input_hashes"],
        },
        "artifacts": [
            "all_cells.csv", "episode_summary.csv", "probe_summary.csv",
            "allocation_summary.csv", "target_quality_summary.csv",
            "calibration_effects.csv", "interaction_summary.csv",
            "main_effects.csv", "pareto_frontiers.csv",
        ],
        "interpretation_limits": [
            "The 153 cells are repeated allocation conditions nested within 13 probes; do not treat all cells as independent samples.",
            "There is one interval-valued calibration reward; report lower/upper bounds as well as midpoint summaries.",
            "The scoring used a single model-assisted semantic reviewer; this is not an inter-rater reliability study.",
            "context_certified remains false; these results do not establish context certification or target transfer.",
        ],
    }
    (output / "audit_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    manifest = {
        p.name: sha_file(p)
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    report_lines = [
        "# H9d.2 Full Allocation Matrix Audit",
        "",
        f"- Status: `{result['status']}`",
        "- Context certified: `false`",
        f"- Full grid: **{len(all_rows)}/153**",
        f"- Calibration: **{len(cal_rows)}/39**",
        f"- New matrix: **{len(full_rows)}/114**",
        f"- Probes: **{len(by_probe)}**",
        "",
        "## Reward intervals",
        "",
        f"- Combined mean lower: {all_stats['mean_lower']:.6f}",
        f"- Combined mean midpoint: {all_stats['mean_midpoint']:.6f}",
        f"- Combined mean upper: {all_stats['mean_upper']:.6f}",
        f"- Exact cells: {all_stats['exact']}; partial cells: {all_stats['partial']}",
        "",
        "## Calibration paired contrasts",
        "",
    ]
    for name, values in contrast_summary.items():
        report_lines.append(
            f"- {name}: mean interval [{values['mean_lower']:.6f}, "
            f"{values['mean_upper']:.6f}], robust positive "
            f"{values['robust_positive_probes']}/{values['n_probes']}"
        )
    report_lines += [
        "",
        "## Cost",
        "",
        f"- Prompt tokens: {cost_total['prompt_tokens']['combined']}",
        f"- Generated tokens: {cost_total['generated_tokens']['combined']}",
        f"- Inference seconds: {cost_total['seconds']['combined']:.6f}",
        "",
        "## Scope limits",
        "",
        "- Offline analysis only; no model calls.",
        "- No target QA or validation/test dialogue access.",
        "- Single model-assisted semantic reviewer.",
        "- `context_certified=false`; no target-transfer claim.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    # Refresh manifest to include REPORT.md.
    manifest = {
        p.name: sha_file(p)
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )
    print(json.dumps({
        "status": result["status"],
        "output": str(output),
        "full_grid_cells": len(all_rows),
        "calibration_cells": len(cal_rows),
        "new_full_matrix_cells": len(full_rows),
        "probes": len(by_probe),
        "exact_cells": all_stats["exact"],
        "partial_cells": all_stats["partial"],
        "model_calls": 0,
        "context_certified": False,
        "artifacts": result["artifacts"] + ["audit_summary.json", "REPORT.md", "manifest.json"],
    }, ensure_ascii=False, indent=2))


def self_test():
    require(reward_interval_from_judgments({
        "criterion_1": "yes", "criterion_2": "uncertain"
    }) == [0.5, 1.0], "Interval test 1 failed")
    require(reward_interval_from_judgments({
        "criterion_1": "no", "criterion_2": "uncertain"
    }) == [0.0, 0.5], "Interval test 2 failed")
    require(difference_interval([0.5, 1.0], [0.0, 0.0]) == [0.5, 1.0],
            "Difference interval test failed")
    synthetic = []
    for alloc in itertools.product(STATES, repeat=2):
        # Additive response: 0.1 for each L and 0.2 for each M.
        reward = sum(0.1 if x == "L" else 0.2 if x == "M" else 0.0 for x in alloc)
        synthetic.append({
            "probe_id": "synthetic",
            "allocation": "".join(alloc),
            "reward_interval": [reward, reward],
        })
    dec, _, _ = factorial_decomposition(synthetic)
    require(dec["pairwise_interaction_rms"] < 1e-12,
            "Additive factorial self-test failed")
    require(dec["three_way_interaction_rms"] == 0.0,
            "Two-factor three-way self-test failed")
    print(json.dumps({
        "status": "self_test_passed",
        "interval_arithmetic": "passed",
        "factorial_decomposition": "passed",
        "model_calls": 0,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-test", "run"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/memgallery/h9_full_allocation_matrix_audit_v1")
    )
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
        return
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    run_audit(root, output)


if __name__ == "__main__":
    main()
