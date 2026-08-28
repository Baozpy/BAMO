import json
import os
import random
from dataclasses import dataclass
from typing import Tuple

from synthetic_episode import (
    MemoryLevel,
    MemoryItem,
    Query,
    Episode,
    evaluate_allocation,
    facts,
)


# ============================================================
# Configuration
# ============================================================

NUM_MEMORIES = 8

NUM_QUERIES = 12

NUM_LEVELS = 4

COSTS = (
    0,
    16,
    48,
    96,
)

BUDGETS = (
    128,
    192,
    256,
    320,
    384,
    448,
    512,
    576,
)

EPISODES_PER_SPLIT = {
    "train": 120,
    "val": 30,
    "test": 30,
}

STATES_PER_EPISODE = 32

BASE_SEED = 2026


# ============================================================
# Generated episode
# ============================================================

@dataclass(frozen=True)
class GeneratedEpisode:
    episode: Episode
    salience: Tuple[float, ...]


# ============================================================
# Weighted sampling
# ============================================================

def weighted_sample_without_replacement(
    rng,
    items,
    weights,
    k,
):

    remaining_items = list(items)
    remaining_weights = list(weights)

    selected = []

    for _ in range(k):

        total = sum(remaining_weights)

        probabilities = [
            weight / total
            for weight in remaining_weights
        ]

        index = rng.choices(
            range(len(remaining_items)),
            weights=probabilities,
            k=1,
        )[0]

        selected.append(
            remaining_items.pop(index)
        )

        remaining_weights.pop(index)

    return selected


# ============================================================
# Generate one random episode
# ============================================================

def generate_episode(seed):

    rng = random.Random(seed)

    memory_salience = tuple(
        rng.uniform(0.05, 1.0)
        for _ in range(NUM_MEMORIES)
    )

    memories = []

    for memory_index in range(
        NUM_MEMORIES
    ):

        coarse_fact = (
            f"m{memory_index}_coarse"
        )

        detail_fact = (
            f"m{memory_index}_detail"
        )

        fine_fact = (
            f"m{memory_index}_fine"
        )

        memory = MemoryItem(
            name=f"memory_{memory_index}",
            levels=(
                MemoryLevel(
                    "discard",
                    COSTS[0],
                    facts(),
                ),
                MemoryLevel(
                    "summary",
                    COSTS[1],
                    facts(
                        coarse_fact,
                    ),
                ),
                MemoryLevel(
                    "compact",
                    COSTS[2],
                    facts(
                        coarse_fact,
                        detail_fact,
                    ),
                ),
                MemoryLevel(
                    "full",
                    COSTS[3],
                    facts(
                        coarse_fact,
                        detail_fact,
                        fine_fact,
                    ),
                ),
            ),
        )

        memories.append(memory)

    queries = []

    # --------------------------------------------------------
    # Query arity:
    #
    # 1 memory  -> independent query
    # 2+ memory -> interaction / complementarity
    # --------------------------------------------------------

    arity_choices = (
        1,
        2,
        3,
        4,
    )

    arity_weights = (
        0.30,
        0.40,
        0.20,
        0.10,
    )

    for query_index in range(
        NUM_QUERIES
    ):

        arity = rng.choices(
            arity_choices,
            weights=arity_weights,
            k=1,
        )[0]

        memory_indices = (
            weighted_sample_without_replacement(
                rng=rng,
                items=range(NUM_MEMORIES),
                weights=[
                    value + 0.05
                    for value
                    in memory_salience
                ],
                k=arity,
            )
        )

        required = []

        for memory_index in memory_indices:

            # Required fidelity depth.
            #
            # 1 -> summary is enough
            # 2 -> compact required
            # 3 -> full required

            depth = rng.choices(
                (1, 2, 3),
                weights=(
                    0.25,
                    0.45,
                    0.30,
                ),
                k=1,
            )[0]

            if depth == 1:

                required.append(
                    f"m{memory_index}_coarse"
                )

            elif depth == 2:

                required.append(
                    f"m{memory_index}_detail"
                )

            else:

                required.append(
                    f"m{memory_index}_fine"
                )

        # Higher-order questions receive
        # slightly larger importance.

        query_weight = (
            1.0
            + 0.5 * (arity - 1)
        )

        queries.append(
            Query(
                name=f"query_{query_index}",
                required_facts=facts(
                    *required
                ),
                weight=query_weight,
            )
        )

    episode = Episode(
        memories=tuple(memories),
        queries=tuple(queries),
    )

    return GeneratedEpisode(
        episode=episode,
        salience=memory_salience,
    )


# ============================================================
# Generate a feasible random state
# ============================================================

def random_feasible_allocation(
    rng,
    episode,
    budget,
):

    allocation = [
        rng.randrange(NUM_LEVELS)
        for _ in episode.memories
    ]

    evaluation = evaluate_allocation(
        episode,
        allocation,
    )

    # If the random allocation exceeds
    # the budget, randomly downgrade
    # memories until it becomes feasible.

    while evaluation.cost > budget:

        downgrade_candidates = [
            index
            for index, level
            in enumerate(allocation)
            if level > 0
        ]

        if not downgrade_candidates:
            break

        memory_index = rng.choice(
            downgrade_candidates
        )

        allocation[memory_index] -= 1

        evaluation = evaluate_allocation(
            episode,
            allocation,
        )

    return tuple(allocation)


# ============================================================
# Counterfactual action examples
# ============================================================

def build_action_examples(
    generated_episode,
    split,
    episode_id,
    states_per_episode,
    seed,
):

    rng = random.Random(seed)

    episode = generated_episode.episode

    salience = generated_episode.salience

    rows = []

    for state_id in range(
        states_per_episode
    ):

        budget = rng.choice(
            BUDGETS
        )

        allocation = (
            random_feasible_allocation(
                rng=rng,
                episode=episode,
                budget=budget,
            )
        )

        current = evaluate_allocation(
            episode,
            allocation,
        )

        for memory_index, memory in enumerate(
            episode.memories
        ):

            from_level = allocation[
                memory_index
            ]

            # Consider every higher
            # fidelity choice as an action.

            for to_level in range(
                from_level + 1,
                NUM_LEVELS,
            ):

                candidate_allocation = list(
                    allocation
                )

                candidate_allocation[
                    memory_index
                ] = to_level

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

                from_facts = memory.levels[
                    from_level
                ].retained_facts

                to_facts = memory.levels[
                    to_level
                ].retained_facts

                added_facts = (
                    to_facts
                    - from_facts
                )

                if delta_cost > 0:

                    efficiency = (
                        delta_reward
                        / delta_cost
                    )

                else:

                    efficiency = 0.0

                # Memory age:
                #
                # newest memory -> 0
                # oldest memory -> larger value

                memory_age = (
                    NUM_MEMORIES
                    - 1
                    - memory_index
                )

                row = {
                    "split": split,

                    "episode_id": (
                        episode_id
                    ),

                    "state_id": (
                        state_id
                    ),

                    "budget": (
                        budget
                    ),

                    "used_cost": (
                        current.cost
                    ),

                    "remaining_budget": (
                        budget
                        - current.cost
                    ),

                    "current_reward": (
                        current.reward
                    ),

                    "allocation": (
                        list(allocation)
                    ),

                    "memory_index": (
                        memory_index
                    ),

                    "memory_age": (
                        memory_age
                    ),

                    # Synthetic observable
                    # proxy for contextual
                    # importance.

                    "observed_salience": (
                        salience[
                            memory_index
                        ]
                    ),

                    "from_level": (
                        from_level
                    ),

                    "to_level": (
                        to_level
                    ),

                    "delta_cost": (
                        delta_cost
                    ),

                    "added_fact_count": (
                        len(added_facts)
                    ),

                    # -------------------------
                    # Counterfactual labels
                    # -------------------------

                    "reward_after": (
                        candidate.reward
                    ),

                    "delta_reward": (
                        delta_reward
                    ),

                    "utility_per_cost": (
                        efficiency
                    ),

                    "positive_action": (
                        int(
                            delta_reward > 0
                        )
                    ),
                }

                rows.append(row)

    return rows


# ============================================================
# Write JSONL
# ============================================================

def write_jsonl(
    path,
    rows,
):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        for row in rows:

            file.write(
                json.dumps(row)
                + "\n"
            )


# ============================================================
# Summary
# ============================================================

def summarize(
    split,
    rows,
):

    positive = sum(
        row["positive_action"]
        for row in rows
    )

    total = len(rows)

    positive_rate = (
        positive / total
        if total > 0
        else 0.0
    )

    mean_delta = (
        sum(
            row["delta_reward"]
            for row in rows
        )
        / total
        if total > 0
        else 0.0
    )

    max_delta = max(
        (
            row["delta_reward"]
            for row in rows
        ),
        default=0.0,
    )

    print()
    print(
        f"{split.upper()} SUMMARY"
    )

    print("-" * 50)

    print(
        f"Rows:          "
        f"{total}"
    )

    print(
        f"Positive:      "
        f"{positive}"
    )

    print(
        f"Positive rate: "
        f"{positive_rate:.3f}"
    )

    print(
        f"Mean delta:    "
        f"{mean_delta:.4f}"
    )

    print(
        f"Max delta:     "
        f"{max_delta:.4f}"
    )


# ============================================================
# Build complete dataset
# ============================================================

def build_dataset():

    os.makedirs(
        "data",
        exist_ok=True,
    )

    global_episode_id = 0

    for split_index, (
        split,
        num_episodes,
    ) in enumerate(
        EPISODES_PER_SPLIT.items()
    ):

        split_rows = []

        for local_episode_id in range(
            num_episodes
        ):

            episode_seed = (
                BASE_SEED
                + split_index * 100000
                + local_episode_id
            )

            generated_episode = (
                generate_episode(
                    seed=episode_seed
                )
            )

            rows = build_action_examples(
                generated_episode=(
                    generated_episode
                ),
                split=split,
                episode_id=(
                    global_episode_id
                ),
                states_per_episode=(
                    STATES_PER_EPISODE
                ),
                seed=(
                    episode_seed
                    + 50000
                ),
            )

            split_rows.extend(
                rows
            )

            global_episode_id += 1

        output_path = (
            f"data/"
            f"counterfactual_{split}.jsonl"
        )

        write_jsonl(
            output_path,
            split_rows,
        )

        summarize(
            split,
            split_rows,
        )

        print(
            f"Saved: {output_path}"
        )


if __name__ == "__main__":
    build_dataset()