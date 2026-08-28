from dataclasses import dataclass
from typing import Tuple
import csv
import os

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class MemoryLevel:
    name: str
    cost: int
    utility: float


@dataclass(frozen=True)
class MemoryItem:
    name: str
    levels: Tuple[MemoryLevel, ...]


MEMORIES = (
    MemoryItem(
        "cup_table",
        (
            MemoryLevel("discard", 0, 0.00),
            MemoryLevel("text", 16, 0.55),
            MemoryLevel("compressed_visual", 48, 0.85),
            MemoryLevel("high_visual", 96, 1.00),
        ),
    ),

    MemoryItem(
        "coat_door",
        (
            MemoryLevel("discard", 0, 0.00),
            MemoryLevel("text", 16, 0.02),
            MemoryLevel("compressed_visual", 48, 0.03),
            MemoryLevel("high_visual", 96, 0.03),
        ),
    ),

    MemoryItem(
        "poster_text",
        (
            MemoryLevel("discard", 0, 0.00),
            MemoryLevel("text", 16, 0.25),
            MemoryLevel("compressed_visual", 48, 0.65),
            MemoryLevel("high_visual", 96, 1.00),
        ),
    ),

    MemoryItem(
        "route_relation",
        (
            MemoryLevel("discard", 0, 0.00),
            MemoryLevel("text", 16, 0.75),
            MemoryLevel("compressed_visual", 48, 0.85),
            MemoryLevel("high_visual", 96, 0.90),
        ),
    ),

    MemoryItem(
        "dog_scene",
        (
            MemoryLevel("discard", 0, 0.00),
            MemoryLevel("text", 16, 0.03),
            MemoryLevel("compressed_visual", 48, 0.04),
            MemoryLevel("high_visual", 96, 0.04),
        ),
    ),
)


# ============================================================
# Oracle: Dynamic Programming
# ============================================================

def solve_oracle(memories, budget):
    n = len(memories)

    negative_inf = float("-inf")

    dp = [
        [negative_inf] * (budget + 1)
        for _ in range(n + 1)
    ]

    choice = [
        [None] * (budget + 1)
        for _ in range(n + 1)
    ]

    dp[0][0] = 0.0

    for i in range(1, n + 1):

        memory = memories[i - 1]

        for previous_budget in range(budget + 1):

            if dp[i - 1][previous_budget] == negative_inf:
                continue

            for level_index, level in enumerate(memory.levels):

                new_budget = previous_budget + level.cost

                if new_budget > budget:
                    continue

                new_utility = (
                    dp[i - 1][previous_budget]
                    + level.utility
                )

                if new_utility > dp[i][new_budget]:

                    dp[i][new_budget] = new_utility

                    choice[i][new_budget] = (
                        previous_budget,
                        level_index,
                    )

    best_budget = max(
        range(budget + 1),
        key=lambda b: dp[n][b]
    )

    best_utility = dp[n][best_budget]

    allocation = []

    current_budget = best_budget

    for i in range(n, 0, -1):

        previous_budget, level_index = choice[i][current_budget]

        memory = memories[i - 1]
        level = memory.levels[level_index]

        allocation.append(
            (
                memory.name,
                level.name,
                level.cost,
                level.utility,
            )
        )

        current_budget = previous_budget

    allocation.reverse()

    return best_budget, best_utility, allocation


# ============================================================
# Uniform Allocation
# ============================================================

def solve_uniform(memories, budget):

    per_memory_budget = budget / len(memories)

    allocation = []

    total_cost = 0
    total_utility = 0.0

    for memory in memories:

        valid_levels = [
            level
            for level in memory.levels
            if level.cost <= per_memory_budget
        ]

        selected = max(
            valid_levels,
            key=lambda level: level.cost
        )

        allocation.append(
            (
                memory.name,
                selected.name,
                selected.cost,
                selected.utility,
            )
        )

        total_cost += selected.cost
        total_utility += selected.utility

    return total_cost, total_utility, allocation


# ============================================================
# Recent-First Allocation
# ============================================================

def solve_recent(memories, budget):

    remaining_budget = budget

    selected_levels = {}

    # Newest memories are considered first.
    for memory in reversed(memories):

        valid_levels = [
            level
            for level in memory.levels
            if level.cost <= remaining_budget
        ]

        selected = max(
            valid_levels,
            key=lambda level: level.cost
        )

        selected_levels[memory.name] = selected

        remaining_budget -= selected.cost

    allocation = []

    total_cost = 0
    total_utility = 0.0

    for memory in memories:

        selected = selected_levels[memory.name]

        allocation.append(
            (
                memory.name,
                selected.name,
                selected.cost,
                selected.utility,
            )
        )

        total_cost += selected.cost
        total_utility += selected.utility

    return total_cost, total_utility, allocation


# ============================================================
# Greedy Marginal Utility Allocation
# ============================================================

def solve_greedy(memories, budget):

    # Start every memory at discard level.
    current_level_indices = [0] * len(memories)

    total_cost = 0
    total_utility = 0.0

    while True:

        best_upgrade = None
        best_efficiency = -1.0

        for memory_index, memory in enumerate(memories):

            current_index = current_level_indices[memory_index]

            if current_index >= len(memory.levels) - 1:
                continue

            current_level = memory.levels[current_index]
            next_level = memory.levels[current_index + 1]

            delta_cost = (
                next_level.cost
                - current_level.cost
            )

            delta_utility = (
                next_level.utility
                - current_level.utility
            )

            if total_cost + delta_cost > budget:
                continue

            if delta_cost <= 0:
                continue

            efficiency = delta_utility / delta_cost

            if efficiency > best_efficiency:

                best_efficiency = efficiency

                best_upgrade = (
                    memory_index,
                    delta_cost,
                    delta_utility,
                )

        if best_upgrade is None:
            break

        memory_index, delta_cost, delta_utility = best_upgrade

        current_level_indices[memory_index] += 1

        total_cost += delta_cost
        total_utility += delta_utility

    allocation = []

    for memory_index, memory in enumerate(memories):

        level_index = current_level_indices[memory_index]

        selected = memory.levels[level_index]

        allocation.append(
            (
                memory.name,
                selected.name,
                selected.cost,
                selected.utility,
            )
        )

    return total_cost, total_utility, allocation


# ============================================================
# Experiment
# ============================================================

def run_experiment():

    os.makedirs("results", exist_ok=True)

    budgets = list(
        range(
            16,
            401,
            16,
        )
    )

    results = []

    for budget in budgets:

        _, oracle_utility, _ = solve_oracle(
            MEMORIES,
            budget,
        )

        _, uniform_utility, _ = solve_uniform(
            MEMORIES,
            budget,
        )

        _, recent_utility, _ = solve_recent(
            MEMORIES,
            budget,
        )

        _, greedy_utility, _ = solve_greedy(
            MEMORIES,
            budget,
        )

        results.append(
            {
                "budget": budget,
                "uniform": uniform_utility,
                "recent": recent_utility,
                "greedy": greedy_utility,
                "oracle": oracle_utility,
                "oracle_greedy_gap": (
                    oracle_utility
                    - greedy_utility
                ),
                "oracle_uniform_gap": (
                    oracle_utility
                    - uniform_utility
                ),
            }
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    csv_path = "results/oracle_gap.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"{'Budget':>8} "
        f"{'Uniform':>10} "
        f"{'Recent':>10} "
        f"{'Greedy':>10} "
        f"{'Oracle':>10} "
        f"{'O-G Gap':>10}"
    )

    print("-" * 72)

    for row in results:

        print(
            f"{row['budget']:8d} "
            f"{row['uniform']:10.3f} "
            f"{row['recent']:10.3f} "
            f"{row['greedy']:10.3f} "
            f"{row['oracle']:10.3f} "
            f"{row['oracle_greedy_gap']:10.3f}"
        )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        budgets,
        [row["uniform"] for row in results],
        marker="o",
        label="Uniform",
    )

    plt.plot(
        budgets,
        [row["recent"] for row in results],
        marker="o",
        label="Recent",
    )

    plt.plot(
        budgets,
        [row["greedy"] for row in results],
        marker="o",
        label="Greedy",
    )

    plt.plot(
        budgets,
        [row["oracle"] for row in results],
        marker="o",
        label="Oracle",
    )

    plt.xlabel("Memory Budget")
    plt.ylabel("Total Utility")
    plt.title("Oracle Gap under Different Memory Budgets")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    figure_path = "results/oracle_gap.png"

    plt.savefig(
        figure_path,
        dpi=200,
    )

    print()
    print(f"Saved CSV: {csv_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    run_experiment()