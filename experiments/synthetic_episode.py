from dataclasses import dataclass
from itertools import product
from typing import FrozenSet, Tuple
import csv
import os

import matplotlib.pyplot as plt


# ============================================================
# Data structures
# ============================================================

@dataclass(frozen=True)
class MemoryLevel:
    name: str
    cost: int
    retained_facts: FrozenSet[str]


@dataclass(frozen=True)
class MemoryItem:
    name: str
    levels: Tuple[MemoryLevel, ...]


@dataclass(frozen=True)
class Query:
    name: str
    required_facts: FrozenSet[str]
    weight: float = 1.0


@dataclass(frozen=True)
class Episode:
    memories: Tuple[MemoryItem, ...]
    queries: Tuple[Query, ...]


@dataclass(frozen=True)
class Evaluation:
    cost: int
    reward: float
    answered_queries: Tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    allocation: Tuple[int, ...]
    cost: int
    reward: float


def facts(*items):
    return frozenset(items)


# ============================================================
# Synthetic multimodal episode
# ============================================================

def build_episode():

    memories = (

        MemoryItem(
            "station_sign",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "station_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "station_present",
                        "station_name_rivergate",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "station_present",
                        "station_name_rivergate",
                        "platform_3",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "red_backpack",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "alex_has_backpack",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "alex_has_backpack",
                        "backpack_color_red",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "alex_has_backpack",
                        "backpack_color_red",
                        "backpack_logo_mountain",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "ticket",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "ticket_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "ticket_present",
                        "ticket_destination_boston",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "ticket_present",
                        "ticket_destination_boston",
                        "ticket_time_18_40",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "cafe",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "cafe_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "cafe_present",
                        "cafe_name_orchid",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "cafe_present",
                        "cafe_name_orchid",
                        "cafe_table_7",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "train_board",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "train_board_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "train_board_present",
                        "train_217_to_boston",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "train_board_present",
                        "train_217_to_boston",
                        "train_217_platform_3",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "friend_message",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "message_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "message_present",
                        "meet_at_orchid",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "message_present",
                        "meet_at_orchid",
                        "meeting_time_18_10",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "umbrella",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "umbrella_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "umbrella_present",
                        "umbrella_color_blue",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "umbrella_present",
                        "umbrella_color_blue",
                        "umbrella_owner_alex",
                    ),
                ),
            ),
        ),

        MemoryItem(
            "receipt",
            (
                MemoryLevel(
                    "discard",
                    0,
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    16,
                    facts(
                        "receipt_present",
                    ),
                ),
                MemoryLevel(
                    "compact",
                    48,
                    facts(
                        "receipt_present",
                        "receipt_item_tea",
                        "receipt_vendor_orchid",
                    ),
                ),
                MemoryLevel(
                    "full",
                    96,
                    facts(
                        "receipt_present",
                        "receipt_item_tea",
                        "receipt_vendor_orchid",
                        "receipt_total_8_50",
                    ),
                ),
            ),
        ),
    )

    queries = (

        Query(
            "backpack_color",
            facts(
                "backpack_color_red",
            ),
            weight=1.0,
        ),

        Query(
            "train_platform",
            facts(
                "train_217_platform_3",
            ),
            weight=1.0,
        ),

        Query(
            "ticket_destination",
            facts(
                "ticket_destination_boston",
            ),
            weight=1.0,
        ),

        # Cross-memory dependency:
        # ticket + train board
        Query(
            "ticket_board_destination_consistency",
            facts(
                "ticket_destination_boston",
                "train_217_to_boston",
            ),
            weight=2.0,
        ),

        # Cross-memory dependency:
        # station sign + train board
        Query(
            "station_board_platform_consistency",
            facts(
                "platform_3",
                "train_217_platform_3",
            ),
            weight=2.0,
        ),

        # Cross-memory dependency:
        # friend message + cafe observation
        Query(
            "meeting_place",
            facts(
                "meet_at_orchid",
                "cafe_name_orchid",
            ),
            weight=2.0,
        ),

        # Cross-memory temporal reasoning:
        # meeting time + train time
        Query(
            "time_feasibility",
            facts(
                "meeting_time_18_10",
                "ticket_time_18_40",
            ),
            weight=2.0,
        ),

        # Cross-memory identity / location relation
        Query(
            "message_receipt_venue",
            facts(
                "meet_at_orchid",
                "receipt_vendor_orchid",
            ),
            weight=2.0,
        ),

        Query(
            "umbrella_color",
            facts(
                "umbrella_color_blue",
            ),
            weight=1.0,
        ),

        Query(
            "receipt_total",
            facts(
                "receipt_total_8_50",
            ),
            weight=1.0,
        ),

        # Cross-memory entity association
        Query(
            "alex_objects",
            facts(
                "alex_has_backpack",
                "umbrella_owner_alex",
            ),
            weight=2.0,
        ),

        # Four-way dependency.
        Query(
            "full_trip_consistency",
            facts(
                "ticket_destination_boston",
                "train_217_to_boston",
                "platform_3",
                "train_217_platform_3",
            ),
            weight=3.0,
        ),
    )

    return Episode(
        memories=memories,
        queries=queries,
    )


# ============================================================
# Reward function
# ============================================================

def evaluate_allocation(
    episode,
    allocation,
):

    retained = set()

    total_cost = 0

    for memory, level_index in zip(
        episode.memories,
        allocation,
    ):

        level = memory.levels[level_index]

        total_cost += level.cost

        retained.update(
            level.retained_facts
        )

    total_weight = sum(
        query.weight
        for query in episode.queries
    )

    achieved_weight = 0.0

    answered_queries = []

    for query in episode.queries:

        if query.required_facts.issubset(retained):

            achieved_weight += query.weight

            answered_queries.append(
                query.name
            )

    reward = (
        achieved_weight
        / total_weight
    )

    return Evaluation(
        cost=total_cost,
        reward=reward,
        answered_queries=tuple(answered_queries),
    )


# ============================================================
# Exact oracle
# ============================================================

def enumerate_candidates(episode):

    level_ranges = [

        range(len(memory.levels))

        for memory in episode.memories
    ]

    candidates = []

    for allocation in product(
        *level_ranges
    ):

        evaluation = evaluate_allocation(
            episode,
            allocation,
        )

        candidates.append(
            Candidate(
                allocation=tuple(allocation),
                cost=evaluation.cost,
                reward=evaluation.reward,
            )
        )

    return candidates


def solve_oracle(
    candidates,
    budget,
):

    feasible = [

        candidate

        for candidate in candidates

        if candidate.cost <= budget
    ]

    best = max(
        feasible,
        key=lambda candidate: (
            candidate.reward,
            -candidate.cost,
        ),
    )

    return best


# ============================================================
# Uniform fidelity baseline
# ============================================================

def solve_uniform(
    episode,
    budget,
):

    best_allocation = tuple(
        0
        for _ in episode.memories
    )

    number_of_levels = len(
        episode.memories[0].levels
    )

    for level_index in range(
        number_of_levels
    ):

        allocation = tuple(
            level_index
            for _ in episode.memories
        )

        evaluation = evaluate_allocation(
            episode,
            allocation,
        )

        if evaluation.cost <= budget:

            best_allocation = allocation

    evaluation = evaluate_allocation(
        episode,
        best_allocation,
    )

    return Candidate(
        allocation=best_allocation,
        cost=evaluation.cost,
        reward=evaluation.reward,
    )


# ============================================================
# Recent-first baseline
# ============================================================

def solve_recent(
    episode,
    budget,
):

    allocation = [
        0
        for _ in episode.memories
    ]

    used_budget = 0

    # Fixed priority:
    # newest memory first.
    #
    # Each newer memory is upgraded:
    # discard -> summary -> compact -> full
    # before moving to an older memory.
    for memory_index in reversed(
        range(len(episode.memories))
    ):

        memory = episode.memories[
            memory_index
        ]

        for next_level_index in range(
            1,
            len(memory.levels),
        ):

            previous_level = memory.levels[
                next_level_index - 1
            ]

            next_level = memory.levels[
                next_level_index
            ]

            incremental_cost = (
                next_level.cost
                - previous_level.cost
            )

            if (
                used_budget
                + incremental_cost
                > budget
            ):
                break

            allocation[
                memory_index
            ] = next_level_index

            used_budget += incremental_cost

    evaluation = evaluate_allocation(
        episode,
        allocation,
    )

    return Candidate(
        allocation=tuple(allocation),
        cost=evaluation.cost,
        reward=evaluation.reward,
    )


# ============================================================
# Context-dependent marginal greedy
# ============================================================

def solve_marginal_greedy(
    episode,
    budget,
):

    allocation = [
        0
        for _ in episode.memories
    ]

    current = evaluate_allocation(
        episode,
        allocation,
    )

    while True:

        best_upgrade = None
        best_key = None

        for memory_index, memory in enumerate(
            episode.memories
        ):

            current_level_index = allocation[
                memory_index
            ]

            # We allow a direct jump to any
            # higher fidelity level.
            for next_level_index in range(
                current_level_index + 1,
                len(memory.levels),
            ):

                candidate_allocation = (
                    allocation.copy()
                )

                candidate_allocation[
                    memory_index
                ] = next_level_index

                candidate = evaluate_allocation(
                    episode,
                    candidate_allocation,
                )

                if candidate.cost > budget:
                    continue

                delta_cost = (
                    candidate.cost
                    - current.cost
                )

                delta_reward = (
                    candidate.reward
                    - current.reward
                )

                if delta_cost <= 0:
                    continue

                # Only immediate positive gain
                # is considered by this greedy rule.
                if delta_reward <= 0:
                    continue

                efficiency = (
                    delta_reward
                    / delta_cost
                )

                key = (
                    efficiency,
                    delta_reward,
                    -delta_cost,
                )

                if (
                    best_key is None
                    or key > best_key
                ):

                    best_key = key

                    best_upgrade = (
                        memory_index,
                        next_level_index,
                        candidate,
                    )

        if best_upgrade is None:
            break

        (
            memory_index,
            next_level_index,
            current,
        ) = best_upgrade

        allocation[
            memory_index
        ] = next_level_index

    return Candidate(
        allocation=tuple(allocation),
        cost=current.cost,
        reward=current.reward,
    )


# ============================================================
# Counterfactual analysis
# ============================================================

def counterfactual_drop_analysis(
    episode,
    allocation,
):

    original = evaluate_allocation(
        episode,
        allocation,
    )

    results = []

    for memory_index, memory in enumerate(
        episode.memories
    ):

        counterfactual = list(
            allocation
        )

        counterfactual[
            memory_index
        ] = 0

        evaluation = evaluate_allocation(
            episode,
            counterfactual,
        )

        delta = (
            original.reward
            - evaluation.reward
        )

        results.append(
            (
                memory.name,
                delta,
                evaluation.reward,
            )
        )

    return results


# ============================================================
# Demonstrate non-additive interaction
# ============================================================

def demonstrate_interaction(
    episode,
):

    # cafe = index 3
    # friend_message = index 5

    empty = [
        0
        for _ in episode.memories
    ]

    cafe_only = empty.copy()
    cafe_only[3] = 2

    message_only = empty.copy()
    message_only[5] = 2

    both = empty.copy()
    both[3] = 2
    both[5] = 2

    reward_empty = evaluate_allocation(
        episode,
        empty,
    ).reward

    reward_cafe = evaluate_allocation(
        episode,
        cafe_only,
    ).reward

    reward_message = evaluate_allocation(
        episode,
        message_only,
    ).reward

    reward_both = evaluate_allocation(
        episode,
        both,
    ).reward

    synergy = (
        reward_both
        - reward_cafe
        - reward_message
        + reward_empty
    )

    print()
    print("Interaction example")
    print("-" * 50)

    print(
        f"Cafe only reward:    "
        f"{reward_cafe:.3f}"
    )

    print(
        f"Message only reward: "
        f"{reward_message:.3f}"
    )

    print(
        f"Both reward:         "
        f"{reward_both:.3f}"
    )

    print(
        f"Interaction gain:    "
        f"{synergy:.3f}"
    )


# ============================================================
# Print allocation
# ============================================================

def print_allocation(
    episode,
    candidate,
):

    print(
        f"Cost:   {candidate.cost}"
    )

    print(
        f"Reward: {candidate.reward:.3f}"
    )

    print()

    for memory, level_index in zip(
        episode.memories,
        candidate.allocation,
    ):

        level = memory.levels[
            level_index
        ]

        print(
            f"{memory.name:22s} "
            f"{level.name:10s} "
            f"cost={level.cost:3d}"
        )


# ============================================================
# Main experiment
# ============================================================

def run_experiment():

    os.makedirs(
        "results",
        exist_ok=True,
    )

    episode = build_episode()

    print(
        "Enumerating exact allocation space..."
    )

    candidates = enumerate_candidates(
        episode
    )

    print(
        f"Total allocations: "
        f"{len(candidates)}"
    )

    # 8 memories × 4 choices:
    #
    # 4^8 = 65,536
    #
    # Small enough for an exact oracle.

    budgets = list(
        range(
            32,
            769,
            32,
        )
    )

    rows = []

    for budget in budgets:

        uniform = solve_uniform(
            episode,
            budget,
        )

        recent = solve_recent(
            episode,
            budget,
        )

        greedy = solve_marginal_greedy(
            episode,
            budget,
        )

        oracle = solve_oracle(
            candidates,
            budget,
        )

        rows.append(
            {
                "budget": budget,
                "uniform": uniform.reward,
                "recent": recent.reward,
                "greedy": greedy.reward,
                "oracle": oracle.reward,
                "oracle_greedy_gap": (
                    oracle.reward
                    - greedy.reward
                ),
            }
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    csv_path = (
        "results/"
        "synthetic_episode.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # Print table
    # --------------------------------------------------------

    print()
    print(
        f"{'Budget':>8} "
        f"{'Uniform':>10} "
        f"{'Recent':>10} "
        f"{'Greedy':>10} "
        f"{'Oracle':>10} "
        f"{'O-G Gap':>10}"
    )

    print("-" * 72)

    for row in rows:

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

    plt.figure(
        figsize=(9, 5.5)
    )

    plt.plot(
        budgets,
        [
            row["uniform"]
            for row in rows
        ],
        marker="o",
        label="Uniform",
    )

    plt.plot(
        budgets,
        [
            row["recent"]
            for row in rows
        ],
        marker="o",
        label="Recent",
    )

    plt.plot(
        budgets,
        [
            row["greedy"]
            for row in rows
        ],
        marker="o",
        label="Marginal Greedy",
    )

    plt.plot(
        budgets,
        [
            row["oracle"]
            for row in rows
        ],
        marker="o",
        label="Oracle",
    )

    plt.xlabel(
        "Memory Budget"
    )

    plt.ylabel(
        "Episode Reward"
    )

    plt.title(
        "Non-Additive Memory Allocation"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    figure_path = (
        "results/"
        "synthetic_episode.png"
    )

    plt.savefig(
        figure_path,
        dpi=200,
    )

    # --------------------------------------------------------
    # Interaction demonstration
    # --------------------------------------------------------

    demonstrate_interaction(
        episode
    )

    # --------------------------------------------------------
    # Analyze one constrained regime
    # --------------------------------------------------------

    analysis_budget = 352

    oracle = solve_oracle(
        candidates,
        analysis_budget,
    )

    print()
    print(
        "=" * 70
    )

    print(
        f"Oracle allocation "
        f"at budget={analysis_budget}"
    )

    print(
        "=" * 70
    )

    print_allocation(
        episode,
        oracle,
    )

    print()
    print(
        "Counterfactual drop utility"
    )

    print("-" * 50)

    counterfactuals = (
        counterfactual_drop_analysis(
            episode,
            oracle.allocation,
        )
    )

    for (
        memory_name,
        delta,
        reward_without_memory,
    ) in counterfactuals:

        print(
            f"{memory_name:22s} "
            f"delta={delta:.3f} "
            f"reward_without="
            f"{reward_without_memory:.3f}"
        )

    print()
    print(
        f"Saved CSV: {csv_path}"
    )

    print(
        f"Saved figure: "
        f"{figure_path}"
    )


if __name__ == "__main__":
    run_experiment()