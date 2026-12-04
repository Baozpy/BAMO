#!/usr/bin/env python3
"""Reproducible descriptive analysis for the BAMO H9d.2 allocation reward surface.

Input: results/memgallery/h9_full_allocation_matrix_audit_v1/
Output: results/memgallery/h9_reward_surface_analysis_v1/

This script only reads the completed audit CSV/JSON artifacts. It does not
perform inference, access dialogue source files, use target QA, or modify the
H9d.1/H9d.2 acquisition records.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

STAGES = ("H9d.1_calibration", "H9d.2_full_matrix")
STATES = ("D", "L", "M")
EXPECTED = {
    "cells": 153,
    "calibration": 39,
    "full_matrix": 114,
    "probes": 13,
    "two_image_probes": 11,
    "three_image_probes": 2,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    require(path.is_file(), f"Missing input: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    require(path.is_file(), f"Missing input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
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
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def f(row, key):
    return float(row[key])


def i(row, key):
    return int(row[key])


def infer_target_positions(by_probe):
    result = {}
    for probe_id, rows in by_probe.items():
        n_images = i(rows[0], "n_images")
        candidates = [
            pos for pos in range(n_images)
            if all(row["quality_state"] == row["allocation"][pos] for row in rows)
        ]
        require(len(candidates) == 1,
                f"{probe_id}: expected one unique target-image position, got {candidates}")
        result[probe_id] = candidates[0]
    return result


def mean_or_none(values):
    return mean(values) if values else None


def summarize_group(rows):
    lower = [f(x, "reward_lower") for x in rows]
    mid = [f(x, "reward_midpoint") for x in rows]
    upper = [f(x, "reward_upper") for x in rows]
    return {
        "n": len(rows),
        "mean_reward_lower": mean(lower),
        "mean_reward_midpoint": mean(mid),
        "mean_reward_upper": mean(upper),
        "min_reward_lower": min(lower),
        "max_reward_upper": max(upper),
        "exact_cells": sum(abs(f(x, "reward_upper") - f(x, "reward_lower")) < 1e-12 for x in rows),
        "partial_cells": sum(abs(f(x, "reward_upper") - f(x, "reward_lower")) >= 1e-12 for x in rows),
    }


def run(input_dir: Path, output_dir: Path):
    audit = read_json(input_dir / "audit_summary.json")
    cells = read_csv(input_dir / "all_cells.csv")
    main_effects = read_csv(input_dir / "main_effects.csv")
    interactions = read_csv(input_dir / "interaction_summary.csv")
    pareto = read_csv(input_dir / "pareto_frontiers.csv")
    manifest = read_json(input_dir / "manifest.json")

    # Verify every artifact listed in the input manifest before analysis.
    manifest_checks = {}
    for filename, expected_hash in manifest.items():
        path = input_dir / filename
        require(path.is_file(), f"Manifest file missing: {filename}")
        actual_hash = sha256(path)
        require(actual_hash == expected_hash, f"Manifest SHA256 mismatch: {filename}")
        manifest_checks[filename] = actual_hash

    require(len(cells) == EXPECTED["cells"], "Unexpected full-grid cell count")
    require(sum(x["stage"] == STAGES[0] for x in cells) == EXPECTED["calibration"],
            "Unexpected calibration cell count")
    require(sum(x["stage"] == STAGES[1] for x in cells) == EXPECTED["full_matrix"],
            "Unexpected full-matrix cell count")

    by_probe = defaultdict(list)
    for row in cells:
        row["n_images"] = int(row["n_images"])
        row["memory_bytes"] = int(row["memory_bytes"])
        row["reward_lower"] = float(row["reward_lower"])
        row["reward_midpoint"] = float(row["reward_midpoint"])
        row["reward_upper"] = float(row["reward_upper"])
        by_probe[row["probe_id"]].append(row)

    require(len(by_probe) == EXPECTED["probes"], "Unexpected probe count")
    target_positions = infer_target_positions(by_probe)

    # Verify each probe contains the complete D/L/M factorial allocation grid.
    for probe_id, rows in by_probe.items():
        n_images = rows[0]["n_images"]
        expected_allocations = {
            "".join(chars)
            for chars in __import__("itertools").product(STATES, repeat=n_images)
        }
        require({x["allocation"] for x in rows} == expected_allocations,
                f"{probe_id}: incomplete allocation grid")
        require(len(rows) == 3 ** n_images, f"{probe_id}: duplicate/missing cells")

    n_two = sum(rows[0]["n_images"] == 2 for rows in by_probe.values())
    n_three = sum(rows[0]["n_images"] == 3 for rows in by_probe.values())
    require(n_two == EXPECTED["two_image_probes"] and n_three == EXPECTED["three_image_probes"],
            "Unexpected two-image/three-image probe composition")

    # Target-state and stage summaries.
    stage_target = defaultdict(list)
    target_augmented = []
    for row in cells:
        target_pos = target_positions[row["probe_id"]]
        target_state = row["allocation"][target_pos]
        row["target_position"] = target_pos
        row["target_state"] = target_state
        stage_target[(row["stage"], target_state)].append(row)
        target_augmented.append(row)

    target_state_rows = []
    for (stage, state), rows in sorted(stage_target.items()):
        target_state_rows.append({
            "stage": stage,
            "target_state": state,
            **summarize_group(rows),
        })

    # Main-effect ranges separated into target and non-target image positions.
    me_by_position = defaultdict(list)
    for row in main_effects:
        pid = row["probe_id"]
        pos = int(row["image_position"])
        role = "target" if pos == target_positions[pid] else "non_target"
        me_by_position[(pid, pos, role)].append(row)

    role_rows = []
    for (pid, pos, role), rows in sorted(me_by_position.items()):
        means = [float(x["conditional_mean_midpoint"]) for x in rows]
        role_rows.append({
            "probe_id": pid,
            "image_position": pos,
            "role": role,
            "state_reward_range": max(means) - min(means),
            "D_conditional_mean": next(float(x["conditional_mean_midpoint"]) for x in rows if x["state"] == "D"),
            "L_conditional_mean": next(float(x["conditional_mean_midpoint"]) for x in rows if x["state"] == "L"),
            "M_conditional_mean": next(float(x["conditional_mean_midpoint"]) for x in rows if x["state"] == "M"),
        })

    role_summary = []
    for role in ("target", "non_target"):
        values = [x["state_reward_range"] for x in role_rows if x["role"] == role]
        role_summary.append({
            "role": role,
            "image_positions": len(values),
            "mean_state_reward_range": mean(values),
            "median_state_reward_range": median(values),
            "min_state_reward_range": min(values),
            "max_state_reward_range": max(values),
        })

    # Per-probe sensitivity, interaction, and minimum-budget-to-reward summary.
    interaction_by_probe = {x["probe_id"]: x for x in interactions}
    pareto_counts = Counter(x["probe_id"] for x in pareto)
    probe_rows = []
    for pid, rows in sorted(by_probe.items()):
        pos = target_positions[pid]
        by_target_state = defaultdict(list)
        for row in rows:
            by_target_state[row["allocation"][pos]].append(row)
        conditional_ranges = {
            state: max(x["reward_midpoint"] for x in grp) - min(x["reward_midpoint"] for x in grp)
            for state, grp in by_target_state.items()
        }
        non_target_dependent = any(x > 1e-12 for x in conditional_ranges.values())

        best_lower = max(x["reward_lower"] for x in rows)
        best_rows = [x for x in rows if abs(x["reward_lower"] - best_lower) < 1e-12]
        min_best = min(x["memory_bytes"] for x in best_rows)
        all_m = next(x for x in rows if x["allocation"] == "M" * rows[0]["n_images"])
        at_least_half = [x for x in rows if x["reward_lower"] >= 0.5 - 1e-12]
        at_least_one = [x for x in rows if x["reward_lower"] >= 1.0 - 1e-12]
        inter = interaction_by_probe[pid]

        probe_rows.append({
            "episode_alias": rows[0]["episode_alias"],
            "probe_id": pid,
            "n_images": rows[0]["n_images"],
            "target_position": pos,
            "n_cells": len(rows),
            "mean_reward": mean(x["reward_midpoint"] for x in rows),
            "reward_min": min(x["reward_lower"] for x in rows),
            "reward_max": max(x["reward_upper"] for x in rows),
            "reward_range": max(x["reward_upper"] for x in rows) - min(x["reward_lower"] for x in rows),
            "target_state_conditional_ranges": conditional_ranges,
            "non_target_dependence_observed": non_target_dependent,
            "pairwise_interaction_rms": float(inter["pairwise_interaction_rms"]),
            "three_way_interaction_rms": float(inter["three_way_interaction_rms"]),
            "pareto_frontier_cells": pareto_counts[pid],
            "best_reward_lower": best_lower,
            "min_bytes_for_best_reward": min_best,
            "best_reward_allocation_at_min_bytes": min(best_rows, key=lambda x: x["memory_bytes"])["allocation"],
            "min_bytes_for_reward_ge_0_5": min((x["memory_bytes"] for x in at_least_half), default=None),
            "min_bytes_for_reward_1": min((x["memory_bytes"] for x in at_least_one), default=None),
            "all_M_memory_bytes": all_m["memory_bytes"],
            "all_M_reward": all_m["reward_midpoint"],
            "min_best_bytes_as_fraction_of_all_M": min_best / all_m["memory_bytes"] if best_lower >= 1.0 else None,
        })

    # Two-image conditional response: target state x other-image state.
    two_image_groups = defaultdict(list)
    three_image_groups = defaultdict(list)
    for row in cells:
        pid = row["probe_id"]
        n_images = row["n_images"]
        pos = target_positions[pid]
        other_positions = [j for j in range(n_images) if j != pos]
        if n_images == 2:
            other_state = row["allocation"][other_positions[0]]
            two_image_groups[(row["stage"], row["target_state"], other_state)].append(row)
        else:
            other_pattern = "".join(row["allocation"][j] for j in other_positions)
            three_image_groups[(pid, row["stage"], row["target_state"], other_pattern)].append(row)

    two_image_rows = []
    for (stage, target_state, other_state), rows in sorted(two_image_groups.items()):
        two_image_rows.append({
            "stage": stage,
            "target_state": target_state,
            "non_target_state": other_state,
            **summarize_group(rows),
        })

    three_image_rows = []
    for (pid, stage, target_state, other_pattern), rows in sorted(three_image_groups.items()):
        three_image_rows.append({
            "probe_id": pid,
            "stage": stage,
            "target_state": target_state,
            "non_target_pattern": other_pattern,
            **summarize_group(rows),
        })

    # Reward distribution by stage.
    stage_reward_rows = []
    for stage in STAGES:
        rows = [x for x in cells if x["stage"] == stage]
        counts = Counter(round(x["reward_midpoint"], 8) for x in rows)
        for reward, count in sorted(counts.items()):
            stage_reward_rows.append({
                "stage": stage,
                "reward_midpoint": reward,
                "cells": count,
                "fraction_within_stage": count / len(rows),
            })

    # Cohort-level descriptive interaction counts.
    n_non_target = sum(x["non_target_dependence_observed"] for x in probe_rows)
    n_pairwise = sum(x["pairwise_interaction_rms"] > 1e-10 for x in probe_rows)
    n_threeway = sum(x["three_way_interaction_rms"] > 1e-10 for x in probe_rows)
    best_one = [x for x in probe_rows if x["best_reward_lower"] >= 1.0 - 1e-12]
    ratios = [x["min_best_bytes_as_fraction_of_all_M"] for x in best_one]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "probe_reward_surface.csv", probe_rows)
    write_csv(output_dir / "target_state_by_stage.csv", target_state_rows)
    write_csv(output_dir / "target_vs_non_target_effects.csv", role_rows)
    write_csv(output_dir / "effect_role_summary.csv", role_summary)
    write_csv(output_dir / "two_image_conditional_rewards.csv", two_image_rows)
    write_csv(output_dir / "three_image_conditional_rewards.csv", three_image_rows)
    write_csv(output_dir / "stage_reward_distribution.csv", stage_reward_rows)

    summary = {
        "protocol": "bamo-h9-reward-surface-analysis-v1",
        "status": "analysis_complete",
        "scope": audit["scope"],
        "context_certified": False,
        "cohort": {
            "cells": len(cells),
            "probes": len(by_probe),
            "two_image_probes": n_two,
            "three_image_probes": n_three,
        },
        "target_state_means": {
            row["target_state"]: row["mean_reward_midpoint"]
            for row in target_state_rows if row["stage"] == "H9d.2_full_matrix"
        },
        "target_vs_non_target_main_effect_range": {
            row["role"]: row for row in role_summary
        },
        "interaction": {
            "probes_with_non_target_dependence": n_non_target,
            "probes_with_nonzero_pairwise_interaction": n_pairwise,
            "probes_with_nonzero_three_way_interaction": n_threeway,
            "probe_ids_with_non_target_dependence": [
                x["probe_id"] for x in probe_rows if x["non_target_dependence_observed"]
            ],
        },
        "budget_efficiency": {
            "probes_with_best_reward_1": len(best_one),
            "probes_with_minimum_best_reward_cost_le_25pct_of_all_M": sum(x <= 0.25 for x in ratios),
            "median_minimum_best_reward_cost_fraction_of_all_M": median(ratios) if ratios else None,
            "minimum_fraction": min(ratios) if ratios else None,
            "maximum_fraction": max(ratios) if ratios else None,
        },
        "limitations": [
            "The 153 cells are repeated allocation conditions nested within 13 probes, not 153 independent samples.",
            "The analysis is descriptive and does not establish statistical generalization to unseen episodes.",
            "Reward scoring used a single model-assisted semantic reviewer.",
            "context_certified remains false; no context-certification or target-transfer claim is supported.",
            "The target-image position is inferred from the unique allocation position matching quality_state in every row of each probe.",
        ],
        "model_calls": 0,
        "target_qa_fields_used": 0,
        "validation_test_dialogue_files_opened": 0,
        "input_manifest_verified": True,
        "input_manifest_hashes": manifest_checks,
        "artifacts": [
            "probe_reward_surface.csv",
            "target_state_by_stage.csv",
            "target_vs_non_target_effects.csv",
            "effect_role_summary.csv",
            "two_image_conditional_rewards.csv",
            "three_image_conditional_rewards.csv",
            "stage_reward_distribution.csv",
            "summary.json",
            "REPORT.md",
            "manifest.json",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = [
        "# H9e — Allocation Reward Surface Analysis",
        "",
        f"- Status: `{summary['status']}`",
        f"- Cells / probes: **{len(cells)} / {len(by_probe)}**",
        f"- Two-image / three-image probes: **{n_two} / {n_three}**",
        "- Context certified: `false`",
        "",
        "## 1. Target-state effect in the 114 new full-matrix cells",
        "",
    ]
    for row in target_state_rows:
        if row["stage"] == "H9d.2_full_matrix":
            report.append(
                f"- {row['target_state']}: n={row['n']}, mean reward="
                f"{row['mean_reward_midpoint']:.6f} "
                f"(lower={row['mean_reward_lower']:.6f}, upper={row['mean_reward_upper']:.6f})"
            )
    report += [
        "",
        "## 2. Target vs non-target image marginal-effect range",
        "",
    ]
    for row in role_summary:
        report.append(
            f"- {row['role']}: {row['image_positions']} image positions; "
            f"mean D/L/M conditional-mean range={row['mean_state_reward_range']:.6f}; "
            f"median={row['median_state_reward_range']:.6f}"
        )
    report += [
        "",
        "## 3. Interaction incidence",
        "",
        f"- Probes with non-target dependence: **{n_non_target}/{len(by_probe)}**",
        f"- Probes with nonzero pairwise interaction RMS: **{n_pairwise}/{len(by_probe)}**",
        f"- Probes with nonzero three-way interaction RMS: **{n_threeway}/{len(by_probe)}**",
        "- Probe IDs: " + ", ".join(summary["interaction"]["probe_ids_with_non_target_dependence"]),
        "",
        "## 4. Budget efficiency",
        "",
        f"- Probes reaching conservative reward lower bound 1.0: **{len(best_one)}/{len(by_probe)}**",
        f"- Among them, minimum cost <=25% of all-M cost: "
        f"**{summary['budget_efficiency']['probes_with_minimum_best_reward_cost_le_25pct_of_all_M']}/{len(best_one)}**",
        f"- Median minimum-cost / all-M-cost ratio: "
        f"**{summary['budget_efficiency']['median_minimum_best_reward_cost_fraction_of_all_M']:.6f}**",
        "",
        "## 5. Interpretation",
        "",
        "- Target-image quality is the dominant observed main effect in this development cohort.",
        "- Non-target-image dependence is sparse but nonzero; interaction-aware utility should be tested rather than assumed.",
        "- Several probes achieve their best observed reward with a small fraction of the all-M memory cost, motivating budget-aware allocation.",
        "- These are within-cohort descriptive results, not out-of-sample policy performance.",
        "",
        "## 6. Limitations",
        "",
    ]
    report.extend(f"- {x}" for x in summary["limitations"])
    report += [
        "",
        "- No inference was run by this analysis script.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")

    output_manifest = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    print(json.dumps({
        "status": summary["status"],
        "output": str(output_dir),
        "cells": len(cells),
        "probes": len(by_probe),
        "non_target_dependent_probes": n_non_target,
        "pairwise_interaction_probes": n_pairwise,
        "three_way_interaction_probes": n_threeway,
        "probes_best_reward_1": len(best_one),
        "best_reward_cost_le_25pct_of_all_M": summary["budget_efficiency"]["probes_with_minimum_best_reward_cost_le_25pct_of_all_M"],
        "median_minimum_cost_fraction": summary["budget_efficiency"]["median_minimum_best_reward_cost_fraction_of_all_M"],
        "model_calls": 0,
        "context_certified": False,
        "artifacts": summary["artifacts"],
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=Path("results/memgallery/h9_full_allocation_matrix_audit_v1")
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/memgallery/h9_reward_surface_analysis_v1")
    )
    args = parser.parse_args()
    run(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
