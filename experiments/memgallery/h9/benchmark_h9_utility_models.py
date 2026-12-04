#!/usr/bin/env python3
"""BAMO H10: leave-one-episode-out benchmark of target-only, additive,
and pairwise target-context utility models on the audited H9 allocation grid.

This is an offline development-only experiment. It reads the immutable H9d
allocation audit and H9e descriptive summary; it does not call models, open
source dialogues, or access target QA / validation / test data.

Primary labels are conservative reward_lower. reward_midpoint is a sensitivity
analysis. All rows from a held-out episode are excluded from model fitting.
Training weights give each episode equal total weight and each probe equal
weight within its episode, avoiding pseudo-replication from allocation cells.

The primary pairwise model adds target-state x non-target-state count terms to
an additive model. It deliberately does not fit context-context or three-way
terms: only two three-image probes exist and both belong to one episode.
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
from statistics import mean

STATES = ("D", "L", "M")
MODELS = ("target_only", "additive", "pairwise")
LABELS = ("reward_lower", "reward_midpoint")
EXPECTED_CELLS = 153
EXPECTED_PROBES = 13
EXPECTED_EPISODES = 5
DEFAULT_ALPHAS = (0.01, 0.1, 1.0)
TOL = 1e-10


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(path: Path) -> list[dict]:
    require(path.is_file(), f"Missing input: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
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
                k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            })


def infer_target_positions(by_probe: dict[str, list[dict]]) -> dict[str, int]:
    result = {}
    for pid, rows in by_probe.items():
        n_images = int(rows[0]["n_images"])
        candidates = [
            pos for pos in range(n_images)
            if all(row["quality_state"] == row["allocation"][pos] for row in rows)
        ]
        require(len(candidates) == 1,
                f"{pid}: expected one target position, found {candidates}")
        result[pid] = candidates[0]
    return result


def feature_vector(allocation: str, target_pos: int, model: str) -> tuple[list[float], list[str]]:
    states = list(allocation)
    require(all(s in STATES for s in states), f"Unknown allocation state: {allocation}")
    target = states[target_pos]
    context = [s for j, s in enumerate(states) if j != target_pos]

    # D is the reference state for the target image.
    names = ["target_L", "target_M"]
    x = [float(target == "L"), float(target == "M")]
    if model == "target_only":
        return x, names

    # Exchangeable additive context representation. n_context + L/M counts
    # recover the D count while allowing one- and two-context-image probes.
    n_context = len(context)
    n_l = context.count("L")
    n_m = context.count("M")
    names += ["context_count", "context_L_count", "context_M_count"]
    x += [float(n_context), float(n_l), float(n_m)]
    if model == "additive":
        return x, names

    require(model == "pairwise", f"Unknown model: {model}")
    # Pairwise target x context-state contrasts. Context D is represented by
    # context_count - context_L_count - context_M_count.
    for t_name, t_value in (("target_L", target == "L"), ("target_M", target == "M")):
        for c_name, c_value in (
            ("context_D_count", n_context - n_l - n_m),
            ("context_L_count", n_l),
            ("context_M_count", n_m),
        ):
            names.append(f"{t_name}__{c_name}")
            x.append(float(t_value) * float(c_value))
    return x, names


def weighted_ridge(X, y, weights, alpha: float):
    """Small deterministic weighted ridge solver; intercept is unpenalized."""
    import numpy as np

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    require(X.ndim == 2 and len(X) == len(y) == len(w), "Invalid training arrays")
    X1 = np.column_stack([np.ones(len(X)), X])
    penalty = np.eye(X1.shape[1], dtype=float) * alpha
    penalty[0, 0] = 0.0
    lhs = X1.T @ (w[:, None] * X1) + penalty
    rhs = X1.T @ (w * y)
    beta = np.linalg.solve(lhs, rhs)
    return beta


def predict(beta, X):
    import numpy as np
    X = np.asarray(X, dtype=float)
    X1 = np.column_stack([np.ones(len(X)), X])
    return np.clip(X1 @ beta, 0.0, 1.0)


def choose_index(rows: list[dict], scores: list[float]) -> int:
    """Max score; deterministic ties prefer lower bytes then lexical allocation."""
    best = max(range(len(rows)), key=lambda i: (
        float(scores[i]), -int(rows[i]["memory_bytes"]),
        # max() uses lexical max; invert tie preference below by sorting first.
    ))
    max_score = float(scores[best])
    tied = [i for i, s in enumerate(scores) if abs(float(s) - max_score) <= TOL]
    return min(tied, key=lambda i: (int(rows[i]["memory_bytes"]), rows[i]["allocation"]))


def weighted_curve_auc(points: list[tuple[int, float]]) -> float:
    """Piecewise-constant regret AUC over [minimum feasible bytes, maximum bytes]."""
    points = sorted(points)
    if len(points) <= 1:
        return float(points[0][1]) if points else 0.0
    lo, hi = points[0][0], points[-1][0]
    if hi <= lo:
        return float(points[-1][1])
    area = 0.0
    for (b0, r0), (b1, _) in zip(points[:-1], points[1:]):
        area += (b1 - b0) * r0
    return area / (hi - lo)


def verify_manifest(directory: Path, manifest_name: str) -> dict:
    manifest = read_json(directory / manifest_name)
    checks = {}
    for filename, expected in manifest.items():
        path = directory / filename
        require(path.is_file(), f"Manifest file missing: {path}")
        actual = sha256(path)
        require(actual == expected, f"SHA256 mismatch: {filename}")
        checks[filename] = actual
    return checks


def run(audit_dir: Path, surface_dir: Path, output_dir: Path, alphas: tuple[float, ...]) -> dict:
    require(bool(alphas) and all(alpha > 0 for alpha in alphas), "All ridge alphas must be positive")
    audit_hashes = verify_manifest(audit_dir, "manifest.json")
    surface_hashes = verify_manifest(surface_dir, "manifest.json")
    audit_summary = read_json(audit_dir / "audit_summary.json")
    surface_summary = read_json(surface_dir / "summary.json")
    require(audit_summary.get("status") == "audit_passed", "H9d audit did not pass")
    require(surface_summary.get("status") == "analysis_complete", "H9e analysis is not complete")
    require(surface_summary.get("context_certified") is False, "Unexpected context certification flag")
    require(surface_summary.get("cohort", {}).get("cells") == EXPECTED_CELLS,
            "H9e cell count does not match expected H9 cohort")
    require(surface_summary.get("cohort", {}).get("probes") == EXPECTED_PROBES,
            "H9e probe count does not match expected H9 cohort")

    cells = read_csv(audit_dir / "all_cells.csv")
    interaction_rows = read_csv(surface_dir / "probe_reward_surface.csv")
    require(len(cells) == EXPECTED_CELLS, f"Expected {EXPECTED_CELLS} cells, got {len(cells)}")

    by_probe: dict[str, list[dict]] = defaultdict(list)
    for row in cells:
        row["n_images"] = int(row["n_images"])
        row["memory_bytes"] = int(row["memory_bytes"])
        for key in LABELS + ("reward_upper",):
            row[key] = float(row[key])
        require(0.0 <= row["reward_lower"] <= row["reward_midpoint"] <= row["reward_upper"] <= 1.0,
                f"Invalid reward interval in cell {row['cell_id']}")
        require(row["memory_bytes"] >= 0, f"Negative memory cost in cell {row['cell_id']}")
        by_probe[row["probe_id"]].append(row)

    require(len(by_probe) == EXPECTED_PROBES, f"Expected {EXPECTED_PROBES} probes")
    episodes = sorted({rows[0]["episode_alias"] for rows in by_probe.values()})
    require(len(episodes) == EXPECTED_EPISODES, f"Expected {EXPECTED_EPISODES} episodes, got {len(episodes)}")
    target_positions = infer_target_positions(by_probe)

    # Confirm complete D/L/M allocation grids and consistent episode/probe metadata.
    for pid, rows in by_probe.items():
        n = rows[0]["n_images"]
        expected = {"".join(x) for x in itertools.product(STATES, repeat=n)}
        observed = [r["allocation"] for r in rows]
        require(set(observed) == expected and len(observed) == len(expected),
                f"{pid}: allocation grid incomplete or duplicated")
        require(len({r["episode_alias"] for r in rows}) == 1, f"{pid}: episode mismatch")
        require(all(len(r["allocation"]) == n for r in rows), f"{pid}: allocation length mismatch")

    interaction_by_probe = {r["probe_id"]: r for r in interaction_rows}
    require(set(interaction_by_probe) == set(by_probe), "H9e probe summary does not match H9d audit")
    n_three_image = sum(rows[0]["n_images"] == 3 for rows in by_probe.values())
    three_image_episodes = sorted({
        rows[0]["episode_alias"] for rows in by_probe.values() if rows[0]["n_images"] == 3
    })

    # Precompute each model's feature matrix per probe; no outcome-derived feature is used.
    feature_cache = {}
    feature_names = {}
    for model in MODELS:
        for pid, rows in by_probe.items():
            X = []
            for row in rows:
                x, names = feature_vector(row["allocation"], target_positions[pid], model)
                X.append(x)
            feature_cache[(model, pid)] = X
            feature_names[model] = names

    prediction_rows = []
    curve_rows = []
    probe_metrics = []
    fold_metrics = []
    coefficient_rows = []

    # Leave one complete episode out; no allocation cell from the test episode
    # can influence fitting, including sibling probes from the same episode.
    for alpha in alphas:
      for held_episode in episodes:
          train_episodes = [e for e in episodes if e != held_episode]
          train_pids = [pid for pid, rows in by_probe.items() if rows[0]["episode_alias"] in train_episodes]
          test_pids = [pid for pid, rows in by_probe.items() if rows[0]["episode_alias"] == held_episode]

          # Equal total weight per training episode; equal probe weight within episode;
          # equal cell weight within probe.
          train_weights = {}
          n_probe_by_episode = Counter(by_probe[pid][0]["episode_alias"] for pid in train_pids)
          for pid in train_pids:
              e = by_probe[pid][0]["episode_alias"]
              train_weights[pid] = 1.0 / (n_probe_by_episode[e] * len(by_probe[pid]))

          for label in LABELS:
              y_train = [r[label] for pid in train_pids for r in by_probe[pid]]
              w_train = [train_weights[pid] for pid in train_pids for _ in by_probe[pid]]
              for model in MODELS:
                  X_train = [x for pid in train_pids for x in feature_cache[(model, pid)]]
                  beta = weighted_ridge(X_train, y_train, w_train, alpha)
                  names = feature_names[model]
                  coefficient_rows.append({
                      "heldout_episode": held_episode,
                      "label": label,
                      "model": model,
                      "feature": "intercept",
                      "coefficient": float(beta[0]),
                      "ridge_alpha": alpha,
                  })
                  for name, coef in zip(names, beta[1:]):
                      coefficient_rows.append({
                          "heldout_episode": held_episode,
                          "label": label,
                          "model": model,
                          "feature": name,
                          "coefficient": float(coef),
                          "ridge_alpha": alpha,
                      })

                  fold_probe_metrics = []
                  for pid in test_pids:
                      rows = by_probe[pid]
                      X_test = feature_cache[(model, pid)]
                      preds = predict(beta, X_test)
                      actual_label = [r[label] for r in rows]
                      errors = [float(p) - float(y) for p, y in zip(preds, actual_label)]
                      mae = mean(abs(e) for e in errors)
                      rmse = math.sqrt(mean(e * e for e in errors))
                      pred_by_allocation = {r["allocation"]: float(p) for r, p in zip(rows, preds)}
                      for row, p in zip(rows, preds):
                          prediction_rows.append({
                              "heldout_episode": held_episode,
                              "ridge_alpha": alpha,
                              "probe_id": pid,
                              "allocation": row["allocation"],
                              "memory_bytes": row["memory_bytes"],
                              "model": model,
                              "training_label": label,
                              "prediction": float(p),
                              "reward_lower": row["reward_lower"],
                              "reward_midpoint": row["reward_midpoint"],
                              "reward_upper": row["reward_upper"],
                              "stage": row["stage"],
                          })

                      budgets = sorted({int(r["memory_bytes"]) for r in rows})
                      auc_lower_points = []
                      auc_mid_points = []
                      for budget in budgets:
                          feasible_idx = [i for i, r in enumerate(rows) if int(r["memory_bytes"]) <= budget]
                          feasible_rows = [rows[i] for i in feasible_idx]
                          feasible_preds = [float(preds[i]) for i in feasible_idx]
                          selected_local = choose_index(feasible_rows, feasible_preds)
                          selected_idx = feasible_idx[selected_local]
                          oracle_lower_idx = choose_index(feasible_rows, [r["reward_lower"] for r in feasible_rows])
                          oracle_mid_idx = choose_index(feasible_rows, [r["reward_midpoint"] for r in feasible_rows])
                          chosen = rows[selected_idx]
                          oracle_lower = feasible_rows[oracle_lower_idx]
                          oracle_mid = feasible_rows[oracle_mid_idx]
                          regret_lower = max(0.0, float(oracle_lower["reward_lower"]) - float(chosen["reward_lower"]))
                          regret_mid = max(0.0, float(oracle_mid["reward_midpoint"]) - float(chosen["reward_midpoint"]))
                          auc_lower_points.append((budget, regret_lower))
                          auc_mid_points.append((budget, regret_mid))
                          curve_rows.append({
                              "heldout_episode": held_episode,
                              "ridge_alpha": alpha,
                              "probe_id": pid,
                              "model": model,
                              "training_label": label,
                              "budget_bytes": budget,
                              "feasible_allocations": len(feasible_rows),
                              "selected_allocation": chosen["allocation"],
                              "selected_memory_bytes": chosen["memory_bytes"],
                              "selected_prediction": pred_by_allocation[chosen["allocation"]],
                              "selected_reward_lower": chosen["reward_lower"],
                              "selected_reward_midpoint": chosen["reward_midpoint"],
                              "oracle_lower_allocation": oracle_lower["allocation"],
                              "oracle_midpoint_allocation": oracle_mid["allocation"],
                              "oracle_reward_lower": oracle_lower["reward_lower"],
                              "oracle_reward_midpoint": oracle_mid["reward_midpoint"],
                              "regret_lower": regret_lower,
                              "regret_midpoint": regret_mid,
                          })

                      auc_lower = weighted_curve_auc(auc_lower_points)
                      auc_mid = weighted_curve_auc(auc_mid_points)
                      row_metric = {
                          "heldout_episode": held_episode,
                          "ridge_alpha": alpha,
                          "probe_id": pid,
                          "model": model,
                          "training_label": label,
                          "n_cells": len(rows),
                          "mae": mae,
                          "rmse": rmse,
                          "regret_auc_lower": auc_lower,
                          "regret_auc_midpoint": auc_mid,
                          "mean_regret_lower_at_breakpoints": mean(x[1] for x in auc_lower_points),
                          "mean_regret_midpoint_at_breakpoints": mean(x[1] for x in auc_mid_points),
                      }
                      probe_metrics.append(row_metric)
                      fold_probe_metrics.append(row_metric)

                  # Each probe receives equal weight within the held-out episode.
                  fold_metrics.append({
                      "heldout_episode": held_episode,
                      "ridge_alpha": alpha,
                      "model": model,
                      "training_label": label,
                      "n_test_probes": len(fold_probe_metrics),
                      "mean_probe_mae": mean(x["mae"] for x in fold_probe_metrics),
                      "mean_probe_rmse": mean(x["rmse"] for x in fold_probe_metrics),
                      "mean_probe_regret_auc_lower": mean(x["regret_auc_lower"] for x in fold_probe_metrics),
                      "mean_probe_regret_auc_midpoint": mean(x["regret_auc_midpoint"] for x in fold_probe_metrics),
                  })

    # Macro average over held-out episodes, not over 153 correlated cells.
    macro = []
    for alpha in alphas:
        for model in MODELS:
            for label in LABELS:
                rows = [r for r in fold_metrics if r["ridge_alpha"] == alpha and r["model"] == model and r["training_label"] == label]
                macro.append({
                    "ridge_alpha": alpha,
                    "model": model,
                    "training_label": label,
                    "n_heldout_episodes": len(rows),
                    "macro_episode_mae": mean(r["mean_probe_mae"] for r in rows),
                    "macro_episode_rmse": mean(r["mean_probe_rmse"] for r in rows),
                    "macro_episode_regret_auc_lower": mean(r["mean_probe_regret_auc_lower"] for r in rows),
                    "macro_episode_regret_auc_midpoint": mean(r["mean_probe_regret_auc_midpoint"] for r in rows),
                })

    # Check whether richer predictors actually change selected allocations.
    decision_groups = defaultdict(dict)
    for row in curve_rows:
        if row["training_label"] == "reward_lower":
            key = (row["ridge_alpha"], row["heldout_episode"], row["probe_id"], row["budget_bytes"])
            decision_groups[key][row["model"]] = row["selected_allocation"]
    decision_disagreement = []
    for alpha in alphas:
        rows = [(k, v) for k, v in decision_groups.items() if k[0] == alpha]
        decision_disagreement.append({
            "ridge_alpha": alpha,
            "n_budget_decisions": len(rows),
            "n_decisions_with_model_disagreement": sum(len(set(v.values())) > 1 for _, v in rows),
            "fraction_with_model_disagreement": (
                sum(len(set(v.values())) > 1 for _, v in rows) / len(rows) if rows else 0.0
            ),
        })

    # A compact descriptive record of three-way interaction incidence; it is
    # not used as a fitted model or as evidence of out-of-episode generalization.
    three_way_rows = []
    for pid, ir in sorted(interaction_by_probe.items()):
        three_way_rows.append({
            "episode_alias": by_probe[pid][0]["episode_alias"],
            "probe_id": pid,
            "n_images": by_probe[pid][0]["n_images"],
            "three_way_interaction_rms": float(ir["three_way_interaction_rms"]),
            "non_target_dependence_observed": ir["non_target_dependence_observed"],
            "pairwise_interaction_rms": float(ir["pairwise_interaction_rms"]),
            "three_way_model_fitted": False,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "cell_predictions.csv", prediction_rows)
    write_csv(output_dir / "budget_curves.csv", curve_rows)
    write_csv(output_dir / "probe_metrics.csv", probe_metrics)
    write_csv(output_dir / "episode_fold_metrics.csv", fold_metrics)
    write_csv(output_dir / "macro_model_comparison.csv", macro)
    write_csv(output_dir / "fold_coefficients.csv", coefficient_rows)
    write_csv(output_dir / "three_way_exploratory.csv", three_way_rows)

    summary = {
        "protocol": "bamo-h10-loeo-utility-model-benchmark-v1",
        "status": "benchmark_complete",
        "data_scope": "H9 development allocation grid only; no target QA, validation/test dialogue, or external task transfer",
        "cohort": {
            "cells": len(cells),
            "probes": len(by_probe),
            "episodes": len(episodes),
            "three_image_probes": n_three_image,
            "three_image_episodes": three_image_episodes,
            "exact_cells": sum(abs(r["reward_upper"] - r["reward_lower"]) <= TOL for r in cells),
            "partial_cells": sum(abs(r["reward_upper"] - r["reward_lower"]) > TOL for r in cells),
        },
        "models": {
            "target_only": "target state only",
            "additive": "target main effect + additive counts of non-target D/L/M states",
            "pairwise": "additive model + pairwise target-state x non-target-state count terms",
        },
        "training": {
            "split": "leave-one-episode-out",
            "folds": len(episodes),
            "episode_weighting": "equal total weight per training episode; equal probe weight within episode; equal cell weight within probe",
            "ridge_alphas_sensitivity_grid": list(alphas),
            "primary_label": "reward_lower",
            "sensitivity_label": "reward_midpoint",
            "prediction_clip": [0.0, 1.0],
        },
        "macro_model_comparison": macro,
        "policy_decision_disagreement": decision_disagreement,
        "three_way": {
            "probes_with_nonzero_three_way_interaction": sum(float(r["three_way_interaction_rms"]) > TOL for r in three_way_rows),
            "n_three_image_probes": n_three_image,
            "three_image_episodes": three_image_episodes,
            "fitted": False,
            "reason": "Only two three-image probes are available and both belong to one episode; a three-way predictor would not be meaningfully testable under leave-one-episode-out evaluation.",
        },
        "limitations": [
            "The 153 allocation cells are repeated conditions nested within 13 probes and five episodes, not independent samples.",
            "Leave-one-episode-out provides only five development folds; uncertainty is high.",
            "The benchmark is retrospective on the H9 development reward surface and is not a prospective online policy evaluation.",
            "The models use only allocation-state structure and target position; no probe text, image embeddings, or semantic history features are used.",
            "The primary pairwise model includes target-context interactions, not context-context interactions.",
            "Three-way terms are reported descriptively only and are not fitted.",
            "The reward labels come from one model-assisted semantic reviewer; no independent human adjudication is available here.",
            "context_certified remains false; no target-transfer or validation/test claim is supported.",
        ],
        "input_audit_manifest_verified": True,
        "input_audit_manifest_hashes": audit_hashes,
        "input_surface_manifest_verified": True,
        "input_surface_manifest_hashes": surface_hashes,
        "audit_scope": audit_summary.get("scope"),
        "h9e_scope": surface_summary.get("scope"),
        "model_calls": 0,
        "target_qa_fields_used": 0,
        "validation_test_dialogue_files_opened": 0,
        "artifacts": [
            "cell_predictions.csv",
            "budget_curves.csv",
            "probe_metrics.csv",
            "episode_fold_metrics.csv",
            "macro_model_comparison.csv",
            "fold_coefficients.csv",
            "three_way_exploratory.csv",
            "summary.json",
            "REPORT.md",
            "manifest.json",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = [
        "# H10 — LOEO Utility Model Benchmark",
        "",
        "- Status: `benchmark_complete`",
        f"- Cohort: **{len(cells)} cells / {len(by_probe)} probes / {len(episodes)} episodes**",
        f"- Models: **{', '.join(MODELS)}**",
        f"- Split: **leave-one-episode-out ({len(episodes)} folds)**",
        f"- Ridge alpha sensitivity grid: **{', '.join(str(x) for x in alphas)}**",
        "- Primary training/evaluation label: `reward_lower`; `reward_midpoint` is sensitivity analysis",
        "- Context certified: `false`",
        "",
        "## Macro model comparison",
        "",
        "| Alpha | Model | Label | MAE | RMSE | Regret AUC (lower) | Regret AUC (midpoint) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for r in macro:
        report.append(
            f"| {r['ridge_alpha']:.2g} | {r['model']} | {r['training_label']} | {r['macro_episode_mae']:.6f} | "
            f"{r['macro_episode_rmse']:.6f} | {r['macro_episode_regret_auc_lower']:.6f} | "
            f"{r['macro_episode_regret_auc_midpoint']:.6f} |"
        )
    failed_probes = sorted({
        (r["heldout_episode"], r["probe_id"])
        for r in probe_metrics
        if r["training_label"] == "reward_lower" and r["regret_auc_lower"] > TOL
    })
    report += [
        "",
        "## Held-out policy failure cases",
        "",
    ]
    if failed_probes:
        for episode, pid in failed_probes:
            vals = [r["regret_auc_lower"] for r in probe_metrics
                    if r["heldout_episode"] == episode and r["probe_id"] == pid
                    and r["training_label"] == "reward_lower"]
            report.append(f"- {episode} / {pid}: non-zero conservative regret AUC; range across models/alphas **{min(vals):.6f}–{max(vals):.6f}**")
    else:
        report.append("- No held-out probe had non-zero conservative regret AUC.")
    report += [
        "",
        "## Model decision agreement",
        "",
    ]
    for r in decision_disagreement:
        report.append(
            f"- alpha={r['ridge_alpha']}: different selected allocations in "
            f"**{r['n_decisions_with_model_disagreement']}/{r['n_budget_decisions']}** "
            "held-out budget decisions"
        )
    report += [
        "",
        "## Interpretation guardrails",
        "",
        "- Compare models by episode-macro LOEO metrics; do not treat allocation cells as independent samples.",
        "- The pairwise model captures target-context interactions only. Context-context terms are not in the primary model.",
        "- Three-way effects are descriptive only: the two three-image probes both come from one episode, so LOEO cannot validate a three-way model on unseen episodes.",
        "- Compare results across the fixed ridge-alpha sensitivity grid; do not select alpha based on these same five held-out episodes.",
        "- A lower LOEO error or regret is development evidence, not a target-transfer guarantee or proof of policy generalization.",
        "- If pairwise does not consistently improve over additive across held-out episodes, do not advance directly to H9f acquisition; first diagnose whether more independent interaction probes are needed.",
        "",
        "## Limitations",
        "",
    ]
    report.extend(f"- {x}" for x in summary["limitations"])
    report += ["", "- No model inference or source-dialogue access was performed.", ""]
    (output_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")

    output_manifest = {
        p.name: sha256(p)
        for p in sorted(output_dir.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "status": summary["status"],
        "output": str(output_dir),
        "cohort": summary["cohort"],
        "macro_model_comparison": macro,
        "policy_decision_disagreement": decision_disagreement,
        "three_way": summary["three_way"],
        "model_calls": 0,
        "context_certified": False,
        "artifacts": summary["artifacts"],
    }, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path,
                        default=Path("results/memgallery/h9_full_allocation_matrix_audit_v1"))
    parser.add_argument("--surface-dir", type=Path,
                        default=Path("results/memgallery/h9_reward_surface_analysis_v1"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/memgallery/h10_utility_model_benchmark_v1"))
    parser.add_argument("--ridge-alphas", type=str,
                        default=",".join(str(x) for x in DEFAULT_ALPHAS),
                        help="Comma-separated fixed sensitivity grid; do not tune on held-out folds")
    args = parser.parse_args()
    alphas = tuple(float(x.strip()) for x in args.ridge_alphas.split(",") if x.strip())
    run(args.audit_dir.resolve(), args.surface_dir.resolve(), args.output.resolve(), alphas)


if __name__ == "__main__":
    main()
