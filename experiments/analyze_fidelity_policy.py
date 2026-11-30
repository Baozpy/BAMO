import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bamo.envs.online_fidelity_env import OnlineFidelityEnv


INPUT_PATH = (
    ROOT / "results" / "counterfactual_policy"
    / "policy_episodes.csv"
)

RESULTS_DIR = ROOT / "results" / "fidelity_analysis"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_QUERY_ROLLOUTS = 64

GROUPS = (
    "overall",
    "max_level_1",
    "max_level_2",
    "max_level_3",
    "max_level_4",
    "arity_1",
    "arity_2",
    "arity_3",
    "arity_4",
)

METHODS = (
    "Uniform",
    "Salience",
    "Reserve Salience",
    "Original Greedy Q",
    "PPO",
    "Single-Action Q",
    "Counterfactual Q",
    "Ranking Q",
)


def load_allocations():

    episodes = defaultdict(list)

    with INPUT_PATH.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):

            levels = np.asarray(
                row["levels"].split(","),
                dtype=np.int64,
            )

            budget = int(row["budget"])
            cost = int(row["total_cost"])

            assert len(levels) == OnlineFidelityEnv.NUM_MEMORIES
            assert np.all((levels >= 0) & (levels < 5))
            assert cost <= budget

            calculated_cost = (
                OnlineFidelityEnv.LEVEL_COSTS[levels].sum()
            )

            assert calculated_cost == cost

            episodes[int(row["episode_seed"])].append({
                "budget": budget,
                "method": row["method"],
                "cost": cost,
                "levels": levels,
            })

    return episodes


def build_query_bank(env, seed):

    rng = np.random.default_rng(seed)

    requirements = []
    weights = []
    max_levels = []
    arities = []

    for _ in range(NUM_QUERY_ROLLOUTS):

        queries = env._sample_hidden_queries(
            rng=rng,
            embeddings=env.embeddings,
            salience=env.salience,
        )

        total_weight = sum(q.weight for q in queries)

        for query in queries:

            required = np.zeros(
                env.NUM_MEMORIES,
                dtype=np.int64,
            )

            for idx, level in zip(
                query.memory_indices,
                query.required_levels,
            ):
                required[idx] = level

            requirements.append(required)

            weights.append(
                query.weight
                / total_weight
                / NUM_QUERY_ROLLOUTS
            )

            max_levels.append(max(query.required_levels))
            arities.append(len(query.memory_indices))

    return (
        np.asarray(requirements),
        np.asarray(weights),
        np.asarray(max_levels),
        np.asarray(arities),
    )


def build_group_masks(max_levels, arities):

    masks = {
        "overall": np.ones(len(max_levels), dtype=bool)
    }

    for level in range(1, 5):
        masks[f"max_level_{level}"] = max_levels == level

    for arity in range(1, 5):
        masks[f"arity_{arity}"] = arities == arity

    return masks


def main():

    episodes = load_allocations()

    # Each entry stores:
    # reward mass, available query mass, episode count.
    stats = defaultdict(lambda: np.zeros(3))

    resource_stats = defaultdict(list)

    print("Episodes:", len(episodes))
    print("Query rollouts per episode:", NUM_QUERY_ROLLOUTS)

    for index, (seed, rows) in enumerate(episodes.items()):

        env = OnlineFidelityEnv(
            budget=576,
            seed=seed,
        )

        env.reset(seed=seed, budget=576)

        requirements, weights, max_levels, arities = (
            build_query_bank(
                env,
                seed + 50_000_000,
            )
        )

        masks = build_group_masks(max_levels, arities)

        allocations = np.stack([
            row["levels"] for row in rows
        ])

        # Shape:
        # allocations  [P, 8]
        # requirements [Q, 8]
        # answered     [P, Q]

        answered = (
            allocations[:, None, :]
            >= requirements[None, :, :]
        ).all(axis=-1)

        for i, row in enumerate(rows):

            budget = row["budget"]
            method = row["method"]

            resource_stats[(budget, method)].append(
                row["cost"]
            )

            for group, mask in masks.items():

                group_weights = weights[mask]

                reward_mass = np.sum(
                    answered[i, mask] * group_weights
                )

                query_mass = group_weights.sum()

                stats[(budget, method, group)] += [
                    reward_mass,
                    query_mass,
                    1,
                ]

        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(episodes)}")

    output_rows = []

    for (budget, method, group), values in sorted(stats.items()):

        reward_mass, query_mass, count = values

        conditional_reward = (
            reward_mass / query_mass
            if query_mass > 0
            else float("nan")
        )

        output_rows.append({
            "budget": budget,
            "method": method,
            "group": group,
            "conditional_reward": conditional_reward,
            "reward_contribution": reward_mass / count,
            "query_probability": query_mass / count,
            "mean_cost": np.mean(
                resource_stats[(budget, method)]
            ),
        })

    output_path = RESULTS_DIR / "fidelity_summary.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(output_rows[0]),
        )

        writer.writeheader()
        writer.writerows(output_rows)

    lookup = {
        (row["budget"], row["method"], row["group"]):
        row["conditional_reward"]
        for row in output_rows
    }

    budgets = sorted({
        row["budget"] for row in output_rows
    })

    selected = (
        "Reserve Salience",
        "PPO",
        "Counterfactual Q",
        "Ranking Q",
    )

    for group in GROUPS:

        print("\n" + "=" * 100)
        print("QUERY GROUP:", group)
        print("=" * 100)

        print(
            f"{'Budget':>8}"
            + "".join(f"{m:>22}" for m in selected)
        )

        for budget in budgets:

            print(
                f"{budget:8d}"
                + "".join(
                    f"{lookup[(budget, m, group)]:22.4f}"
                    for m in selected
                )
            )

        plt.figure(figsize=(9, 5))

        for method in selected:

            plt.plot(
                budgets,
                [
                    lookup[(b, method, group)]
                    for b in budgets
                ],
                marker="o",
                label=method,
            )

        plt.xlabel("Memory Budget")
        plt.ylabel("Conditional Query Success")
        plt.title(f"Policy Performance: {group}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{group}.png",
            dpi=200,
        )

        plt.close()

    # Actual resource cost instead of nominal budget.
    plt.figure(figsize=(9, 6))

    for method in METHODS:

        costs = [
            np.mean(resource_stats[(b, method)])
            for b in budgets
        ]

        rewards = [
            lookup[(b, method, "overall")]
            for b in budgets
        ]

        plt.plot(
            costs,
            rewards,
            marker="o",
            label=method,
        )

    plt.xlabel("Actual Mean Memory Cost")
    plt.ylabel("Expected Terminal Reward")
    plt.title("Reward vs Actual Resource Consumption")
    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "actual_cost_curve.png",
        dpi=200,
    )

    plt.close()

    print("\nSaved:", RESULTS_DIR)


if __name__ == "__main__":
    main()