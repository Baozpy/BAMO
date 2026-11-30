
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = [
    "gap",
    "proxy_regret",
    "heldout_regret",
    "baseline_regret",
    "nominal",
    "support_cert_below_target",
]

METHODS = [
    "random_cell",
    "balanced_cell",
    "shared_budget_witness",
]


def scenario_macro(df, group_keys, metrics):
    episode = (
        df.groupby(
            group_keys + ["scenario", "episode"],
            as_index=False,
        )[metrics]
        .mean()
    )

    scenario = (
        episode.groupby(
            group_keys + ["scenario"],
            as_index=False,
        )[metrics]
        .mean()
    )

    summary = (
        scenario.groupby(
            group_keys,
            as_index=False,
        )[metrics]
        .mean()
    )

    return episode, scenario, summary


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return np.nan

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--heldout",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--order",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}"
        )

    heldout = pd.read_csv(args.heldout)
    order = pd.read_csv(args.order)

    required = {
        "split", "scenario", "episode",
        "heldout_index", "method", "seed",
        "fraction", *METRICS,
    }

    missing = required - set(heldout.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    args.output.mkdir(parents=True)

    # Positive values indicate worse performance than baseline.
    heldout["excess_over_baseline"] = (
        heldout["heldout_regret"]
        - heldout["baseline_regret"]
    )

    # Descriptive discrepancy, not a transfer bound.
    heldout["nominal_discrepancy"] = (
        heldout["heldout_regret"]
        - heldout["nominal"]
    )

    metrics = METRICS + [
        "excess_over_baseline",
        "nominal_discrepancy",
    ]

    # Average repeated acquisition seeds within each held-out query.
    query = (
        heldout.groupby(
            [
                "split", "scenario", "episode",
                "heldout_index", "method", "fraction",
            ],
            as_index=False,
        )[metrics]
        .mean()
    )

    episode, scenario, summary = scenario_macro(
        query,
        ["split", "method", "fraction"],
        metrics,
    )

    query.to_csv(
        args.output / "query_diagnostics.csv",
        index=False,
    )

    episode.to_csv(
        args.output / "episode_diagnostics.csv",
        index=False,
    )

    scenario.to_csv(
        args.output / "scenario_diagnostics.csv",
        index=False,
    )

    summary.to_csv(
        args.output / "transfer_summary.csv",
        index=False,
    )

    # Full-acquisition failure cases.
    full = episode[
        (episode["fraction"] == 1.0)
        & (
            episode["method"]
            == "shared_budget_witness"
        )
    ].copy()

    full = full.sort_values(
        "excess_over_baseline",
        ascending=False,
    )

    full.to_csv(
        args.output / "full_acquisition_failures.csv",
        index=False,
    )

    # Paired supervision-fraction transitions.
    witness = query[
        query["method"] == "shared_budget_witness"
    ].copy()

    keys = [
        "split", "scenario", "episode",
        "heldout_index",
    ]

    transitions = []

    for low, high in [
        (0.25, 0.50),
        (0.50, 0.75),
        (0.75, 1.00),
    ]:
        left = witness[
            witness["fraction"] == low
        ]

        right = witness[
            witness["fraction"] == high
        ]

        paired = left.merge(
            right,
            on=keys,
            suffixes=("_low", "_high"),
            validate="one_to_one",
        )

        paired["fraction_low"] = low
        paired["fraction_high"] = high

        paired["regret_change"] = (
            paired["heldout_regret_high"]
            - paired["heldout_regret_low"]
        )

        paired["gap_change"] = (
            paired["gap_high"]
            - paired["gap_low"]
        )

        paired["regret_worsened"] = (
            paired["regret_change"] > 1e-12
        ).astype(float)

        paired["gap_increased"] = (
            paired["gap_change"] > 1e-9
        ).astype(float)

        transitions.append(
            paired[
                keys + [
                    "fraction_low",
                    "fraction_high",
                    "regret_change",
                    "gap_change",
                    "regret_worsened",
                    "gap_increased",
                ]
            ]
        )

    transitions = pd.concat(
        transitions,
        ignore_index=True,
    )

    transitions.to_csv(
        args.output / "supervision_transitions.csv",
        index=False,
    )

    _, _, transition_summary = scenario_macro(
        transitions,
        [
            "split",
            "fraction_low",
            "fraction_high",
        ],
        [
            "regret_change",
            "gap_change",
            "regret_worsened",
            "gap_increased",
        ],
    )

    transition_summary.to_csv(
        args.output / "transition_summary.csv",
        index=False,
    )

    # Exploratory correlations at fixed supervision levels.
    correlations = []

    for keys_, group in query.groupby(
        ["split", "method", "fraction"]
    ):
        split, method, fraction = keys_

        correlations.append({
            "split": split,
            "method": method,
            "fraction": fraction,
            "queries": len(group),
            "scenarios": group["scenario"].nunique(),
            "gap_vs_heldout": correlation(
                group["gap"],
                group["heldout_regret"],
            ),
            "robust_proxy_vs_heldout": correlation(
                group["proxy_regret"],
                group["heldout_regret"],
            ),
            "nominal_vs_heldout": correlation(
                group["nominal"],
                group["heldout_regret"],
            ),
        })

    correlations = pd.DataFrame(correlations)

    correlations.to_csv(
        args.output / "transfer_correlations.csv",
        index=False,
    )

    # Probe-order sensitivity with scenario-macro weighting.
    order_metrics = [
        "gap",
        "actual",
        "excess",
        "nominal",
        "certified_005",
    ]

    order_required = {
        "split", "scenario", "episode",
        "method", "fraction", "seed",
        *order_metrics,
    }

    missing_order = order_required - set(order.columns)

    if missing_order:
        raise ValueError(
            f"Missing order columns: {missing_order}"
        )

    _, _, order_by_seed = scenario_macro(
        order,
        ["split", "method", "fraction", "seed"],
        order_metrics,
    )

    order_by_seed.to_csv(
        args.output / "order_by_seed.csv",
        index=False,
    )

    order_stats = (
        order_by_seed.groupby(
            ["split", "method", "fraction"]
        )[order_metrics]
        .agg(["mean", "std", "min", "max"])
    )

    order_stats.columns = [
        f"{metric}_{stat}"
        for metric, stat in order_stats.columns
    ]

    order_stats = order_stats.reset_index()

    order_stats.to_csv(
        args.output / "order_sensitivity_stats.csv",
        index=False,
    )

    order_pairs = order_by_seed.pivot(
        index=["split", "fraction", "seed"],
        columns="method",
        values=["gap", "excess"],
    )

    comparisons = pd.DataFrame({
        "gap_advantage": (
            order_pairs[("gap", "single_budget_witness")]
            - order_pairs[("gap", "shared_budget_witness")]
        ),
        "excess_advantage": (
            order_pairs[("excess", "single_budget_witness")]
            - order_pairs[("excess", "shared_budget_witness")]
        ),
    }).reset_index()

    comparisons.to_csv(
        args.output / "paired_order_comparisons.csv",
        index=False,
    )

    # Console summaries.
    print("\n=== DATA INVENTORY ===")
    print("Replay rows:", len(heldout))
    print("Query-method-fraction rows:", len(query))
    print("Episodes:", heldout["episode"].nunique())
    print("Scenarios:", heldout["scenario"].nunique())

    print("\n=== FULL-ACQUISITION EPISODE RESULTS ===")
    print(
        full[
            [
                "split",
                "episode",
                "gap",
                "heldout_regret",
                "baseline_regret",
                "excess_over_baseline",
                "support_cert_below_target",
            ]
        ].to_string(index=False)
    )

    print("\n=== VALIDATION SCENARIO DIAGNOSTICS ===")
    print(
        scenario[
            (scenario["split"] == "validation")
            & (
                scenario["method"]
                == "shared_budget_witness"
            )
            & scenario["fraction"].isin(
                [0.50, 0.75, 1.00]
            )
        ][
            [
                "scenario",
                "fraction",
                "gap",
                "heldout_regret",
                "baseline_regret",
                "excess_over_baseline",
                "nominal_discrepancy",
            ]
        ].to_string(index=False)
    )

    print("\n=== SUPERVISION TRANSITIONS ===")
    print(
        transition_summary.to_string(index=False)
    )

    print("\n=== WITNESS TRANSFER CORRELATIONS ===")
    print(
        correlations[
            (
                correlations["method"]
                == "shared_budget_witness"
            )
            & correlations["fraction"].isin(
                [0.50, 0.75, 1.00]
            )
        ].to_string(index=False)
    )

    print("\n=== VALIDATION ORDER SENSITIVITY ===")
    print(
        order_stats[
            (order_stats["split"] == "validation")
            & order_stats["fraction"].isin(
                [0.50, 0.75]
            )
        ][
            [
                "method",
                "fraction",
                "gap_mean",
                "gap_std",
                "gap_min",
                "gap_max",
                "excess_mean",
                "excess_std",
            ]
        ].to_string(index=False)
    )

    print("\n=== PAIRED ORDER COMPARISONS ===")
    print(
        comparisons[
            (comparisons["split"] == "validation")
            & comparisons["fraction"].isin(
                [0.50, 0.75]
            )
        ].to_string(index=False)
    )

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()

