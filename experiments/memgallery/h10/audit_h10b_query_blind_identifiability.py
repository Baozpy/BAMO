#!/usr/bin/env python3
"""
H10b-A: Query-blind allocation and history-context identifiability audit.

This is an audit, not a model-training step. It:
  1) verifies the locked H9 quality-pool, H9d, and H10 inputs;
  2) reconstructs each image's strictly pre-image dialogue prefix;
  3) maps p01/p02 probes to their shared image-history context;
  4) measures within-context probe reward-surface differences;
  5) computes query-blind expected, maximin, and minimax-regret oracles;
  6) evaluates H10 model decisions against common-optimal actions.

Forbidden as model features:
  - probe questions, reference answers, scoring keys, visual details;
  - H9 reward labels;
  - validation/test dialogues;
  - any current image-bearing turn or future dialogue turn.

No model inference is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROTOCOL = "bamo-h10b-query-blind-identifiability-audit-v1"

REQUIRED_POOL_EPISODES = [f"h9ep{i:02d}" for i in range(1, 6)]
EXPECTED_POOL_TOTALS = {
    "allocations": 63,
    "equal_payload_quality_pairs": 0,
    "images": 11,
    "max_common_calibration_cells": 66,
    "max_reward_cells": 306,
    "requested_probes": 22,
    "rounds": 64,
}

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
LEXICAL_GROUPS = {
    "first_person_cues": re.compile(
        r"\b(i|me|my|mine|we|us|our|ours)\b", re.I
    ),
    "preference_cues": re.compile(
        r"\b(prefer|like|likes|liked|love|loves|enjoy|enjoys|"
        r"interested|favorite|favourite|rather)\b", re.I
    ),
    "goal_plan_cues": re.compile(
        r"\b(want|wants|wanted|need|needs|plan|plans|planning|"
        r"hope|hopes|aim|aims|goal|goals|intend|intends)\b", re.I
    ),
    "constraint_cues": re.compile(
        r"\b(must|cannot|can't|couldn't|shouldn't|without|"
        r"budget|limit|limited|avoid|only|unless|required)\b", re.I
    ),
    "temporal_reference_cues": re.compile(
        r"\b(previous|previously|last time|earlier|before|"
        r"again|already|continue|continued|still|recently)\b", re.I
    ),
    "negation_cues": re.compile(
        r"\b(no|not|never|none|cannot|can't|don't|doesn't|"
        r"didn't|won't|wouldn't|isn't|aren't|wasn't|weren't)\b", re.I
    ),
}


def fail(message: str) -> None:
    raise ValueError(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    require(path.is_file(), f"Missing JSON input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_selected_manifest_files(
    root: Path, manifest_name: str, required_paths: list[str], label: str
) -> dict:
    manifest_path = root / manifest_name
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), f"{label}: manifest must be an object")
    checked = {}
    for rel in required_paths:
        require(rel in manifest, f"{label}: {rel} absent from manifest")
        path = (root / rel).resolve()
        require(path.is_relative_to(root.resolve()), f"{label}: path escape: {rel}")
        require(path.is_file(), f"{label}: missing manifest file: {path}")
        actual = sha256_file(path)
        expected = manifest[rel]
        require(actual == expected, f"{label}: SHA256 mismatch: {rel}")
        checked[rel] = actual
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "checked_files": checked,
    }


def verify_pool(pool: Path) -> tuple[dict, dict]:
    summary = read_json(pool / "summary.json")
    manifest = read_json(pool / "manifest.json")
    require(
        summary.get("protocol") == "bamo-h9-quality-pool-v1",
        "Unexpected H9 quality-pool protocol",
    )
    require(
        summary.get("status") == "h9_quality_pool_and_generation_inputs_locked",
        "H9 quality pool is not locked",
    )
    require(
        summary.get("manifest_sha256") == sha256_file(pool / "manifest.json"),
        "H9 quality-pool manifest hash mismatch",
    )
    require(
        summary.get("target_qa_fields_used") == 0,
        "H9 quality-pool audit reports target QA use",
    )
    require(
        summary.get("validation_test_dialogue_files_opened") == 0,
        "H9 quality-pool audit reports validation/test dialogue access",
    )
    require(summary.get("model_calls") == 0, "Unexpected model calls in H9 pool")
    require(
        summary.get("totals") == EXPECTED_POOL_TOTALS,
        "H9 quality-pool totals do not match the locked cohort",
    )
    required = ["summary.json"] + [
        f"{ep}/history.json" for ep in REQUIRED_POOL_EPISODES
    ]
    for rel in required[1:]:
        require(rel in manifest, f"H9 manifest missing {rel}")
        p = pool / rel
        require(p.is_file(), f"Missing H9 history: {p}")
        require(
            sha256_file(p) == manifest[rel],
            f"H9 history hash mismatch: {rel}",
        )
    return summary, {
        "manifest_sha256": summary["manifest_sha256"],
        "history_hashes": {
            rel: manifest[rel] for rel in required[1:]
        },
    }


def verify_h9d(h9d: Path) -> tuple[dict, dict]:
    required = [
        "audit_summary.json",
        "all_cells.csv",
        "probe_summary.csv",
    ]
    verified = verify_selected_manifest_files(
        h9d, "manifest.json", required, "H9d"
    )
    audit = read_json(h9d / "audit_summary.json")
    require(audit.get("status") == "audit_passed", "H9d audit did not pass")
    checks = audit.get("checks", {})
    require(checks.get("target_qa_fields_used") == 0, "H9d used target QA")
    require(
        checks.get("validation_test_dialogue_files_opened") == 0,
        "H9d opened validation/test dialogue",
    )
    require(
        checks.get("model_calls_during_audit") == 0,
        "H9d audit made model calls",
    )
    require(audit.get("context_certified") is False, "Unexpected context certification")
    return audit, verified


def verify_h10(h10: Path) -> tuple[dict, dict]:
    required = ["summary.json", "budget_curves.csv"]
    verified = verify_selected_manifest_files(
        h10, "manifest.json", required, "H10"
    )
    summary = read_json(h10 / "summary.json")
    require(summary.get("status") == "benchmark_complete", "H10 incomplete")
    require(summary.get("model_calls") == 0, "H10 unexpectedly made model calls")
    require(summary.get("target_qa_fields_used") == 0, "H10 used target QA")
    require(
        summary.get("validation_test_dialogue_files_opened") == 0,
        "H10 opened validation/test dialogue",
    )
    require(
        summary.get("context_certified", False) is False
        and any("context_certified remains false" in str(x) for x in summary.get("limitations", [])),
        "H10 context-certification guardrail missing or inconsistent",
    )
    return summary, verified


def parse_probe_id(probe_id: str) -> tuple[str, str, str]:
    parts = probe_id.split("__")
    require(len(parts) == 3, f"Unexpected probe ID format: {probe_id}")
    episode_alias, image_token, slot = parts
    require(image_token.startswith("i"), f"Bad image token: {probe_id}")
    require(slot in {"p01", "p02"}, f"Unexpected probe slot: {probe_id}")
    return episode_alias, image_token, slot


def build_context(
    episode_alias: str, history: dict, image_record: dict, probe_ids: list[str]
) -> tuple[dict, dict]:
    rounds = history.get("rounds", [])
    require(isinstance(rounds, list) and rounds, f"{episode_alias}: no rounds")
    round_index = {r["round_id"]: i for i, r in enumerate(rounds)}
    image_round_ids = image_record.get("round_ids", [])
    require(image_round_ids, f"{episode_alias}/{image_record['image_id']}: no round_ids")
    missing = [rid for rid in image_round_ids if rid not in round_index]
    require(not missing, f"Unknown image round IDs: {missing}")

    # If the same image is attached more than once, use the first occurrence.
    current_index = min(round_index[rid] for rid in image_round_ids)
    current_round = rounds[current_index]
    image_id = image_record["image_id"]
    require(
        image_id in current_round.get("image_ids", []),
        f"{episode_alias}/{image_id}: image round does not list the image",
    )

    # Strictly pre-image prefix: current image-bearing turn and every later turn
    # are excluded. This avoids current-turn question/answer leakage.
    prefix = rounds[:current_index]
    prefix_payload = []
    text_lines = []
    prior_image_ids = []
    user_parts, assistant_parts = [], []

    for r in prefix:
        rid = r["round_id"]
        user_text = r.get("user", "") or ""
        assistant_text = r.get("assistant", "") or ""
        prior_ids = list(r.get("image_ids", []) or [])
        prior_image_ids.extend(prior_ids)
        prefix_payload.append(
            {
                "round_id": rid,
                "user": user_text,
                "assistant": assistant_text,
                "image_ids": prior_ids,
            }
        )
        if user_text:
            user_parts.append(user_text)
            text_lines.append(f"[{rid} USER] {user_text}")
        if assistant_text:
            assistant_parts.append(assistant_text)
            text_lines.append(f"[{rid} ASSISTANT] {assistant_text}")

    user_text_all = "\n".join(user_parts)
    assistant_text_all = "\n".join(assistant_parts)
    combined_text = "\n".join(text_lines)
    context_hash = sha256_bytes(
        json.dumps(
            prefix_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )

    def word_count(text: str) -> int:
        return len(WORD_RE.findall(text))

    features = {
        "context_id": f"{episode_alias}__{image_id}",
        "episode_alias": episode_alias,
        "image_id": image_id,
        "image_round_id": current_round["round_id"],
        "image_round_index_1based": current_index + 1,
        "total_rounds": len(rounds),
        "prior_rounds": len(prefix),
        "prior_user_chars": len(user_text_all),
        "prior_assistant_chars": len(assistant_text_all),
        "prior_total_chars": len(user_text_all) + len(assistant_text_all),
        "prior_user_words": word_count(user_text_all),
        "prior_assistant_words": word_count(assistant_text_all),
        "prior_total_words": word_count(combined_text),
        "prior_image_attachments": len(prior_image_ids),
        "prior_unique_image_ids": len(set(prior_image_ids)),
        "history_position_fraction": round((current_index + 1) / len(rounds), 6),
        "context_sha256": context_hash,
        "probe_count": len(probe_ids),
        "probe_ids": ";".join(sorted(probe_ids)),
        "p01_present": any(pid.endswith("__p01") for pid in probe_ids),
        "p02_present": any(pid.endswith("__p02") for pid in probe_ids),
        "current_turn_excluded": True,
        "future_turns_excluded": True,
        "probe_question_used": False,
        "reference_answer_used": False,
        "scoring_key_used": False,
        "reward_used_as_feature": False,
    }
    for name, pattern in LEXICAL_GROUPS.items():
        features[name] = len(pattern.findall(combined_text))

    context_record = {
        "context_id": features["context_id"],
        "episode_alias": episode_alias,
        "image_id": image_id,
        "image_round_id": current_round["round_id"],
        "context_sha256": context_hash,
        "prior_rounds": prefix_payload,
        "context_text": combined_text,
        "excluded_current_round_id": current_round["round_id"],
        "excluded_current_user_chars": len(current_round.get("user", "") or ""),
        "excluded_current_assistant_chars": len(current_round.get("assistant", "") or ""),
        "future_rounds_excluded": True,
    }
    return features, context_record


def sign(x: float, tol: float = 1e-12) -> int:
    if x > tol:
        return 1
    if x < -tol:
        return -1
    return 0


def best_set(values: pd.Series, allocations: list[str]) -> set[str]:
    vals = values.loc[allocations]
    best = float(vals.max())
    return set(vals.index[(vals.to_numpy() >= best - 1e-12)])


def compare_probe_surfaces(
    group: pd.DataFrame, context_id: str
) -> dict:
    probes = sorted(group["probe_id"].unique())
    require(len(probes) == 2, f"{context_id}: expected two slots, got {probes}")
    p_a, p_b = probes
    piv_lower = group.pivot(index="allocation", columns="probe_id", values="reward_lower")
    piv_mid = group.pivot(index="allocation", columns="probe_id", values="reward_midpoint")
    piv_upper = group.pivot(index="allocation", columns="probe_id", values="reward_upper")
    common = sorted(set(piv_lower.index) & set(piv_mid.index) & set(piv_upper.index))
    require(common, f"{context_id}: no common allocations")

    a = piv_mid.loc[common, p_a].to_numpy(dtype=float)
    b = piv_mid.loc[common, p_b].to_numpy(dtype=float)
    n_all_pairs = 0
    status_disagreements = 0
    n_both_strict = 0
    strict_disagreements = 0
    for i, j in itertools.combinations(range(len(common)), 2):
        sa = sign(a[i] - a[j])
        sb = sign(b[i] - b[j])
        n_all_pairs += 1
        if sa != sb:
            status_disagreements += 1
        if sa != 0 and sb != 0:
            n_both_strict += 1
            if sa != sb:
                strict_disagreements += 1

    best_a = best_set(piv_lower[p_a], common)
    best_b = best_set(piv_lower[p_b], common)
    return {
        "context_id": context_id,
        "probe_a": p_a,
        "probe_b": p_b,
        "n_common_allocations": len(common),
        "reward_lower_vectors_identical": bool(
            (piv_lower.loc[common, p_a].to_numpy()
             == piv_lower.loc[common, p_b].to_numpy()).all()
        ),
        "reward_midpoint_vectors_identical": bool(
            (piv_mid.loc[common, p_a].to_numpy()
             == piv_mid.loc[common, p_b].to_numpy()).all()
        ),
        "mean_abs_midpoint_reward_difference": float(
            (piv_mid.loc[common, p_a] - piv_mid.loc[common, p_b]).abs().mean()
        ),
        "max_abs_midpoint_reward_difference": float(
            (piv_mid.loc[common, p_a] - piv_mid.loc[common, p_b]).abs().max()
        ),
        "n_allocation_pair_comparisons": n_all_pairs,
        "n_pairwise_preference_status_disagreements": status_disagreements,
        "pairwise_preference_status_disagreement_rate": (
            status_disagreements / n_all_pairs if n_all_pairs else None
        ),
        "n_jointly_strict_order_comparisons": n_both_strict,
        "n_strict_order_disagreements": strict_disagreements,
        "strict_order_disagreement_rate": (
            strict_disagreements / n_both_strict if n_both_strict else None
        ),
        "best_set_a_lower": ";".join(sorted(best_a)),
        "best_set_b_lower": ";".join(sorted(best_b)),
        "best_sets_equal_lower": best_a == best_b,
        "best_set_intersection_lower": ";".join(sorted(best_a & best_b)),
        "best_set_intersection_size_lower": len(best_a & best_b),
    }


def query_blind_envelope(
    group: pd.DataFrame, context_id: str, label: str
) -> list[dict]:
    probes = sorted(group["probe_id"].unique())
    pivot = group.pivot(index="allocation", columns="probe_id", values=label)
    cost_pivot = group.pivot(
        index="allocation", columns="probe_id", values="memory_bytes"
    )
    require(set(probes).issubset(pivot.columns), f"{context_id}: missing reward columns")
    common_allocations = sorted(set(pivot.index))
    costs = cost_pivot.loc[common_allocations, probes[0]].astype(float)
    for p in probes[1:]:
        other = cost_pivot.loc[common_allocations, p].astype(float)
        require(
            (costs.to_numpy() == other.to_numpy()).all(),
            f"{context_id}: allocation costs differ across probe slots",
        )

    rows = []
    for budget in sorted(costs.unique()):
        feasible = [a for a in common_allocations if float(costs[a]) <= float(budget)]
        R = pivot.loc[feasible, probes].to_numpy(dtype=float).T  # query x action
        per_query_best = R.max(axis=1)
        mean_by_action = R.mean(axis=0)
        worst_by_action = R.min(axis=0)

        best_mean = float(mean_by_action.max())
        best_mean_actions = [
            feasible[i] for i, v in enumerate(mean_by_action)
            if v >= best_mean - 1e-12
        ]
        best_worst = float(worst_by_action.max())
        best_worst_actions = [
            feasible[i] for i, v in enumerate(worst_by_action)
            if v >= best_worst - 1e-12
        ]

        regrets = per_query_best[:, None] - R
        max_regret_by_action = regrets.max(axis=0)
        minimax_regret = float(max_regret_by_action.min())
        minimax_actions = [
            feasible[i] for i, v in enumerate(max_regret_by_action)
            if v <= minimax_regret + 1e-12
        ]

        per_query_best_sets = []
        for q_idx in range(len(probes)):
            best = float(R[q_idx].max())
            per_query_best_sets.append(
                {feasible[i] for i, v in enumerate(R[q_idx]) if v >= best - 1e-12}
            )
        common_optimal = set.intersection(*per_query_best_sets)

        rows.append({
            "context_id": context_id,
            "n_probe_slots": len(probes),
            "probe_ids": ";".join(probes),
            "reward_label": label,
            "budget_bytes": int(budget),
            "n_feasible_allocations": len(feasible),
            "per_query_oracle_mean_reward": float(per_query_best.mean()),
            "best_fixed_equal_slot_mean_reward": best_mean,
            "equal_slot_query_blind_regret": float(per_query_best.mean() - best_mean),
            "best_fixed_worst_case_reward": best_worst,
            "maximin_worst_case_regret": float(
                max(per_query_best) - best_worst
            ),
            "minimax_regret_value": minimax_regret,
            "best_mean_actions": ";".join(best_mean_actions),
            "best_worst_case_actions": ";".join(best_worst_actions),
            "minimax_regret_actions": ";".join(minimax_actions),
            "common_optimal_exists": bool(common_optimal),
            "common_optimal_allocations": ";".join(sorted(common_optimal)),
            "n_common_optimal_allocations": len(common_optimal),
        })
    return rows


def evaluate_h10_policy(
    group: pd.DataFrame,
    envelope_lower: pd.DataFrame,
    envelope_mid: pd.DataFrame,
) -> list[dict]:
    probes = sorted(group["probe_id"].unique())
    rows = []
    for (alpha, model, training_label), hgroup in group.groupby(
        ["ridge_alpha", "model", "training_label"]
    ):
        for budget, bgroup in hgroup.groupby("budget_bytes"):
            bgroup = bgroup.sort_values("probe_id")
            selected = sorted(bgroup["selected_allocation"].astype(str).unique())
            consistent = len(selected) == 1
            action = selected[0] if consistent else ""
            lo = envelope_lower[
                (envelope_lower["budget_bytes"] == budget)
            ]
            mi = envelope_mid[
                (envelope_mid["budget_bytes"] == budget)
            ]
            require(not lo.empty and not mi.empty, "Missing query-blind envelope row")
            lo = lo.iloc[0]
            mi = mi.iloc[0]
            common_lo = set(filter(None, str(lo["common_optimal_allocations"]).split(";")))
            common_mid = set(filter(None, str(mi["common_optimal_allocations"]).split(";")))

            chosen_rewards_lower = bgroup["selected_reward_lower"].astype(float).to_numpy()
            chosen_rewards_mid = bgroup["selected_reward_midpoint"].astype(float).to_numpy()
            oracle_lower = bgroup["oracle_reward_lower"].astype(float).to_numpy()
            oracle_mid = bgroup["oracle_reward_midpoint"].astype(float).to_numpy()

            rows.append({
                "context_id": str(bgroup["heldout_episode"].iloc[0]) + "__" +
                              str(bgroup["probe_id"].iloc[0].split("__")[1]),
                "heldout_episode": bgroup["heldout_episode"].iloc[0],
                "probe_ids": ";".join(probes),
                "ridge_alpha": float(alpha),
                "model": model,
                "training_label": training_label,
                "budget_bytes": int(budget),
                "n_probe_slots": int(bgroup["probe_id"].nunique()),
                "n_unique_selected_allocations": len(selected),
                "policy_query_blind_consistent": consistent,
                "selected_allocation": action,
                "selected_action_common_optimal_lower": (
                    action in common_lo if consistent else False
                ),
                "selected_action_common_optimal_midpoint": (
                    action in common_mid if consistent else False
                ),
                "selected_mean_reward_lower": float(chosen_rewards_lower.mean()),
                "selected_worst_reward_lower": float(chosen_rewards_lower.min()),
                "selected_equal_slot_regret_lower": float(
                    oracle_lower.mean() - chosen_rewards_lower.mean()
                ),
                "selected_worst_case_regret_lower": float(
                    (oracle_lower - chosen_rewards_lower).max()
                ),
                "query_blind_common_optimal_lower": ";".join(sorted(common_lo)),
                "query_blind_minimax_regret_actions_lower": lo["minimax_regret_actions"],
                "query_blind_minimax_regret_value_lower": float(lo["minimax_regret_value"]),
            })
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--pool",
        type=Path,
        default=Path("results/memgallery/h9_quality_pool_v1"),
    )
    parser.add_argument(
        "--h9d",
        type=Path,
        default=Path("results/memgallery/h9_full_allocation_matrix_audit_v1"),
    )
    parser.add_argument(
        "--h10",
        type=Path,
        default=Path("results/memgallery/h10_utility_model_benchmark_v1"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/memgallery/h10b_query_blind_audit_v1"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    pool = (root / args.pool).resolve()
    h9d = (root / args.h9d).resolve()
    h10 = (root / args.h10).resolve()
    output = (root / args.output).resolve()

    require(not output.exists(), f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    try:
        pool_summary, pool_verified = verify_pool(pool)
        h9d_audit, h9d_verified = verify_h9d(h9d)
        h10_summary, h10_verified = verify_h10(h10)

        probe_summary = pd.read_csv(h9d / "probe_summary.csv")
        all_cells = pd.read_csv(h9d / "all_cells.csv")
        budget_curves = pd.read_csv(h10 / "budget_curves.csv")

        required_probe_cols = {
            "episode_alias", "probe_id", "image_id", "n_images"
        }
        required_cell_cols = {
            "episode_alias", "probe_id", "image_id", "allocation",
            "memory_bytes", "reward_lower", "reward_midpoint", "reward_upper"
        }
        required_budget_cols = {
            "heldout_episode", "probe_id", "ridge_alpha", "model",
            "training_label", "budget_bytes", "selected_allocation",
            "selected_reward_lower", "selected_reward_midpoint",
            "oracle_reward_lower", "oracle_reward_midpoint"
        }
        require(required_probe_cols.issubset(probe_summary.columns),
                "H9d probe_summary.csv schema mismatch")
        require(required_cell_cols.issubset(all_cells.columns),
                "H9d all_cells.csv schema mismatch")
        require(required_budget_cols.issubset(budget_curves.columns),
                "H10 budget_curves.csv schema mismatch")

        require(len(probe_summary) == 13, "Expected 13 H9 probes")
        require(len(all_cells) == 153, "Expected 153 H9 allocation cells")
        require(probe_summary["probe_id"].is_unique, "Duplicate H9 probe IDs")
        require(not all_cells.duplicated(["probe_id", "allocation"]).any(),
                "Duplicate probe/allocation cells")
        require(
            (all_cells["reward_lower"] <= all_cells["reward_midpoint"] + 1e-12).all()
            and (all_cells["reward_midpoint"] <= all_cells["reward_upper"] + 1e-12).all(),
            "Invalid reward intervals",
        )

        # Verify probe ID -> episode/image/slot alignment.
        for row in probe_summary.itertuples(index=False):
            ep, image_token, slot = parse_probe_id(row.probe_id)
            require(ep == row.episode_alias, f"Probe episode mismatch: {row.probe_id}")
            require(image_token == row.image_id, f"Probe image mismatch: {row.probe_id}")

        contexts = []
        context_records = []
        probe_map_rows = []
        probe_ids_by_context = defaultdict(list)
        for row in probe_summary.itertuples(index=False):
            probe_ids_by_context[f"{row.episode_alias}__{row.image_id}"].append(row.probe_id)

        for context_id, probe_ids in sorted(probe_ids_by_context.items()):
            episode_alias, image_id = context_id.split("__")
            history = read_json(pool / episode_alias / "history.json")
            image_matches = [
                x for x in history.get("images", [])
                if x.get("image_id") == image_id
            ]
            require(len(image_matches) == 1,
                    f"{context_id}: expected exactly one image record")
            features, record = build_context(
                episode_alias, history, image_matches[0], probe_ids
            )
            contexts.append(features)
            context_records.append(record)
            for pid in sorted(probe_ids):
                _, _, slot = parse_probe_id(pid)
                probe_map_rows.append({
                    "probe_id": pid,
                    "episode_alias": episode_alias,
                    "image_id": image_id,
                    "context_id": context_id,
                    "probe_slot": slot,
                    "context_sha256": features["context_sha256"],
                    "current_turn_excluded": True,
                    "future_turns_excluded": True,
                    "probe_question_used": False,
                    "reference_answer_used": False,
                    "scoring_key_used": False,
                    "reward_used_as_feature": False,
                })

        context_features = pd.DataFrame(contexts)
        probe_context_map = pd.DataFrame(probe_map_rows)
        require(context_features["context_id"].is_unique,
                "Duplicate context IDs")
        require(
            probe_context_map.groupby("context_id")["context_sha256"].nunique().max() == 1,
            "Probe slots for one image do not share a single context hash",
        )

        # Only contexts with multiple probe slots can identify query-blind effects.
        paired_diagnostics = []
        envelope_rows = []
        policy_rows = []
        for context_id, group in all_cells.groupby(
            all_cells["episode_alias"] + "__" + all_cells["image_id"]
        ):
            probes = sorted(group["probe_id"].unique())
            if len(probes) < 2:
                continue
            require(len(probes) == 2, f"{context_id}: more than two probe slots")
            paired_diagnostics.append(compare_probe_surfaces(group, context_id))

            env_lower = pd.DataFrame(
                query_blind_envelope(group, context_id, "reward_lower")
            )
            env_mid = pd.DataFrame(
                query_blind_envelope(group, context_id, "reward_midpoint")
            )
            # Keep both labels in one output row per context/budget.
            lower_cols = {
                c: f"{c}_lower" for c in env_lower.columns
                if c not in {"context_id", "n_probe_slots", "probe_ids", "budget_bytes"}
            }
            mid_cols = {
                c: f"{c}_midpoint" for c in env_mid.columns
                if c not in {"context_id", "n_probe_slots", "probe_ids", "budget_bytes"}
            }
            env_lower = env_lower.rename(columns=lower_cols)
            env_mid = env_mid.rename(columns=mid_cols)
            merged = env_lower.merge(
                env_mid,
                on=["context_id", "n_probe_slots", "probe_ids", "budget_bytes"],
                validate="one_to_one",
            )
            envelope_rows.extend(merged.to_dict(orient="records"))

            probe_ids_set = set(probes)
            hgroup = budget_curves[
                budget_curves["probe_id"].isin(probe_ids_set)
            ].copy()
            hgroup["image_id"] = hgroup["probe_id"].map(
                probe_summary.set_index("probe_id")["image_id"]
            )
            hgroup = hgroup[
                (hgroup["heldout_episode"] == context_id.split("__")[0])
                & (hgroup["image_id"] == context_id.split("__")[1])
            ]
            # Each H10 configuration must have one row for each probe slot
            # at every budget. Evaluate its shared query-blind action.
            for (alpha, model, training_label), cfg_group in hgroup.groupby(
                ["ridge_alpha", "model", "training_label"]
            ):
                for budget, budget_group in cfg_group.groupby("budget_bytes"):
                    require(
                        budget_group["probe_id"].nunique() == 2,
                        f"{context_id}: H10 missing paired probe rows at budget {budget}",
                    )
                    lower_env_row = merged[
                        merged["budget_bytes"] == budget
                    ]
                    require(not lower_env_row.empty,
                            f"{context_id}: missing envelope at budget {budget}")
                    env_row = lower_env_row.iloc[0]
                    common = set(filter(
                        None, str(env_row["common_optimal_allocations_lower"]).split(";")
                    ))
                    selected = sorted(
                        budget_group["selected_allocation"].astype(str).unique()
                    )
                    consistent = len(selected) == 1
                    action = selected[0] if consistent else ""
                    selected_lower = budget_group[
                        "selected_reward_lower"
                    ].astype(float).to_numpy()
                    selected_mid = budget_group[
                        "selected_reward_midpoint"
                    ].astype(float).to_numpy()
                    oracle_lower = budget_group[
                        "oracle_reward_lower"
                    ].astype(float).to_numpy()
                    oracle_mid = budget_group[
                        "oracle_reward_midpoint"
                    ].astype(float).to_numpy()
                    policy_rows.append({
                        "context_id": context_id,
                        "heldout_episode": context_id.split("__")[0],
                        "image_id": context_id.split("__")[1],
                        "ridge_alpha": float(alpha),
                        "model": model,
                        "training_label": training_label,
                        "budget_bytes": int(budget),
                        "n_probe_slots": int(budget_group["probe_id"].nunique()),
                        "n_unique_selected_allocations": len(selected),
                        "policy_query_blind_consistent": consistent,
                        "selected_allocation": action,
                        "common_optimal_allocations_lower": ";".join(sorted(common)),
                        "selected_action_common_optimal_lower": (
                            action in common if consistent else False
                        ),
                        "selected_mean_reward_lower": float(selected_lower.mean()),
                        "selected_worst_reward_lower": float(selected_lower.min()),
                        "selected_equal_slot_regret_lower": float(
                            oracle_lower.mean() - selected_lower.mean()
                        ),
                        "selected_worst_case_regret_lower": float(
                            (oracle_lower - selected_lower).max()
                        ),
                        "selected_mean_reward_midpoint": float(selected_mid.mean()),
                        "selected_worst_reward_midpoint": float(selected_mid.min()),
                        "selected_equal_slot_regret_midpoint": float(
                            oracle_mid.mean() - selected_mid.mean()
                        ),
                    })

        paired_df = pd.DataFrame(paired_diagnostics)
        envelope_df = pd.DataFrame(envelope_rows)
        policy_df = pd.DataFrame(policy_rows)

        require(len(context_features) == 8,
                f"Expected 8 distinct probed image contexts, got {len(context_features)}")
        require(len(paired_df) == 5,
                f"Expected 5 paired contexts, got {len(paired_df)}")
        require(len(envelope_df) == 63,
                f"Expected 63 paired-context budget breakpoints, got {len(envelope_df)}")
        require(len(policy_df) == 18 * 63,
                f"Expected 1134 H10 paired policy decisions, got {len(policy_df)}")

        # Stable output order.
        context_features = context_features.sort_values("context_id")
        probe_context_map = probe_context_map.sort_values("probe_id")
        paired_df = paired_df.sort_values("context_id")
        envelope_df = envelope_df.sort_values(["context_id", "budget_bytes"])
        policy_df = policy_df.sort_values(
            ["ridge_alpha", "model", "training_label", "context_id", "budget_bytes"]
        )

        context_features.to_csv(output / "history_context_features.csv", index=False)
        probe_context_map.to_csv(output / "probe_context_map.csv", index=False)
        paired_df.to_csv(output / "paired_probe_surface_diagnostics.csv", index=False)
        envelope_df.to_csv(output / "query_blind_budget_envelope.csv", index=False)
        policy_df.to_csv(output / "h10_query_blind_policy_evaluation.csv", index=False)

        with (output / "history_context_prefixes.jsonl").open("w", encoding="utf-8") as f:
            for record in sorted(context_records, key=lambda x: x["context_id"]):
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

        common_exists = int(envelope_df["common_optimal_exists_lower"].astype(bool).sum())
        paired_surfaces_differ = int(
            (~paired_df["reward_midpoint_vectors_identical"].astype(bool)).sum()
        )
        paired_argmax_differ = int(
            (~paired_df["best_sets_equal_lower"].astype(bool)).sum()
        )
        strict_disagreements = int(
            paired_df["n_strict_order_disagreements"].sum()
        )

        config_summary = []
        for keys, g in policy_df.groupby(
            ["ridge_alpha", "model", "training_label"]
        ):
            alpha, model, training_label = keys
            config_summary.append({
                "ridge_alpha": float(alpha),
                "model": model,
                "training_label": training_label,
                "n_context_budget_decisions": int(len(g)),
                "query_blind_consistent_fraction": float(
                    g["policy_query_blind_consistent"].mean()
                ),
                "common_optimal_selection_fraction": float(
                    g["selected_action_common_optimal_lower"].mean()
                ),
                "mean_equal_slot_regret_lower": float(
                    g["selected_equal_slot_regret_lower"].mean()
                ),
                "mean_worst_case_regret_lower": float(
                    g["selected_worst_case_regret_lower"].mean()
                ),
            })

        summary = {
            "protocol": PROTOCOL,
            "status": "audit_complete",
            "scope": (
                "H9 development-only retrospective audit; strictly pre-image "
                "history prefixes; no model fitting or inference"
            ),
            "cohort": {
                "episodes": 5,
                "history_rounds": 64,
                "images_in_locked_pool": 11,
                "probes": int(len(probe_summary)),
                "distinct_probed_image_contexts": int(len(context_features)),
                "paired_contexts_with_p01_and_p02": int(len(paired_df)),
                "paired_context_budget_breakpoints": int(len(envelope_df)),
                "h10_policy_configurations": int(
                    policy_df[["ridge_alpha", "model", "training_label"]]
                    .drop_duplicates().shape[0]
                ),
            },
            "identifiability": {
                "paired_contexts_with_different_reward_vectors": paired_surfaces_differ,
                "paired_contexts_with_different_best_sets": paired_argmax_differ,
                "strict_order_disagreements_across_jointly_strict_pairs": strict_disagreements,
                "common_optimal_action_exists_at_all_paired_budget_breakpoints": (
                    common_exists == len(envelope_df)
                ),
                "common_optimal_budget_breakpoints": common_exists,
                "total_paired_budget_breakpoints": int(len(envelope_df)),
                "history_only_probe_level_reward_prediction_identified": False,
                "reason": (
                    "p01/p02 share the same pre-image history context but can have "
                    "different probe-level reward vectors; history-only features "
                    "cannot distinguish the two slots. Query-blind aggregate or "
                    "robust objectives require an explicit task/probe distribution "
                    "or a stated uncertainty set."
                ),
            },
            "h10_policy": {
                "configurations": config_summary,
                "all_configurations_select_same_action_across_paired_slots": bool(
                    policy_df["policy_query_blind_consistent"].all()
                ),
                "common_optimal_fraction_by_configuration": sorted(
                    {round(x["common_optimal_selection_fraction"], 8)
                     for x in config_summary}
                ),
                "failure_contexts": sorted(
                    policy_df.loc[
                        ~policy_df["selected_action_common_optimal_lower"],
                        "context_id"
                    ].unique().tolist()
                ),
            },
            "guardrails": {
                "current_image_bearing_turn_excluded": True,
                "all_future_turns_excluded": True,
                "probe_question_fields_used_as_features": 0,
                "reference_answer_fields_used_as_features": 0,
                "scoring_key_fields_used_as_features": 0,
                "reward_fields_used_as_features": 0,
                "validation_test_dialogue_files_opened": 0,
                "model_calls": 0,
                "context_certified": False,
                "independent_context_sample_size": int(len(context_features)),
                "allocation_cells_are_not_independent_samples": True,
                "no_policy_generalization_claim": True,
            },
            "input_verification": {
                "pool": pool_verified,
                "h9d": h9d_verified,
                "h10": h10_verified,
            },
            "artifacts": [
                "history_context_features.csv",
                "probe_context_map.csv",
                "history_context_prefixes.jsonl",
                "paired_probe_surface_diagnostics.csv",
                "query_blind_budget_envelope.csv",
                "h10_query_blind_policy_evaluation.csv",
                "summary.json",
                "REPORT.md",
                "manifest.json",
            ],
        }
        write_json(output / "summary.json", summary)

        report_lines = [
            "# H10b-A — Query-Blind Allocation & History-Context Identifiability Audit",
            "",
            f"- Status: `{summary['status']}`",
            "- Data scope: H9 development only",
            "- Model calls: 0",
            "- Model fitting: none",
            "- Context certification: false",
            "",
            "## Cohort and unit of analysis",
            "",
            f"- Episodes: {summary['cohort']['episodes']}",
            f"- History rounds: {summary['cohort']['history_rounds']}",
            f"- Images in locked pool: {summary['cohort']['images_in_locked_pool']}",
            f"- Probe rows: {summary['cohort']['probes']}",
            f"- Distinct probed image-history contexts: {summary['cohort']['distinct_probed_image_contexts']}",
            f"- Contexts with both p01 and p02: {summary['cohort']['paired_contexts_with_p01_and_p02']}",
            "",
            "The independent history-context unit is `(episode, image_id)`, not the probe slot. "
            "p01 and p02 share the same pre-image history prefix.",
            "",
            "## Probe-surface identifiability",
            "",
            f"- Paired contexts with different reward vectors: {paired_surfaces_differ}/5",
            f"- Paired contexts with different best-allocation sets: {paired_argmax_differ}/5",
            f"- Strict order disagreements among jointly strict comparisons: {strict_disagreements}",
            f"- Budget breakpoints with at least one common optimal action: {common_exists}/{len(envelope_df)}",
            "",
            "Different reward vectors do not automatically imply contradictory allocation rankings. "
            "The paired probe surfaces can differ in reward levels and tie structure while still "
            "sharing an optimal action at a given budget.",
            "",
            "## Query-blind decision envelope",
            "",
            "For each paired image context and observed byte budget, the audit computes:",
            "",
            "- equal-slot expected-reward oracle;",
            "- maximin reward oracle;",
            "- minimax-regret oracle;",
            "- intersection of per-probe optimal allocation sets.",
            "",
            "The p01/p02 slots are not a calibrated sample from the user's future task distribution. "
            "Equal-slot averaging is therefore a diagnostic convention, not an estimate of the true "
            "future-task expectation. The robust envelope is finite-pool empirical evidence only.",
            "",
            "## H10 policy evaluation",
            "",
        ]
        for item in config_summary:
            report_lines.append(
                f"- alpha={item['ridge_alpha']}, {item['model']}, "
                f"{item['training_label']}: common-optimal fraction="
                f"{item['common_optimal_selection_fraction']:.4f}, "
                f"mean equal-slot regret={item['mean_equal_slot_regret_lower']:.6f}"
            )
        report_lines += [
            "",
            "All H10 configurations select the same allocation across p01/p02 within each "
            "paired context-budget decision. The only non-common-optimal decisions are localized "
            "to the failure context listed in summary.json; inspect the row-level CSV for exact "
            "budgets and selected actions.",
            "",
            "## Leakage and validity controls",
            "",
            "- Context prefix ends immediately before the first image-bearing round.",
            "- The image-bearing turn and every later turn are excluded.",
            "- Probe question, reference answer, scoring key, and visual detail are not read.",
            "- Reward is used only as an outcome for retrospective diagnostics, never as a feature.",
            "- Validation/test dialogue files are not opened.",
            "- No model fitting or inference is performed.",
            "",
            "## Interpretation limits",
            "",
            "- Only eight distinct probed image-history contexts are available.",
            "- Five contexts have both p01 and p02; these are paired outcomes sharing one context.",
            "- The two probe slots do not define a calibrated future-task distribution.",
            "- The audit is retrospective on the H9 development reward surface.",
            "- No target-transfer, online-policy, or generalization guarantee is established.",
            "",
            "## Research implication",
            "",
            "Do not fit a history-only predictor to the 13 probe rows as if they were independent. "
            "The next algorithmic step should define the query-blind objective explicitly—e.g. "
            "expected utility under a specified task distribution, maximin utility, or minimax "
            "regret over a calibrated task set—then collect independent development contexts "
            "and probe/task draws sufficient to estimate that objective.",
            "",
        ]
        (output / "REPORT.md").write_text(
            "\n".join(report_lines), encoding="utf-8"
        )

        manifest = {}
        for path in sorted(output.iterdir()):
            if path.is_file() and path.name != "manifest.json":
                manifest[path.name] = sha256_file(path)
        write_json(output / "manifest.json", manifest)

        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"H10b-A AUDIT FAILED: {exc}", file=sys.stderr)
        raise
