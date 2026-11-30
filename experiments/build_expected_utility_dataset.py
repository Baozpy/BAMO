import json
import os
import random

import numpy as np

from synthetic_episode import (
    Query,
    Episode,
    evaluate_allocation,
    facts,
)

from build_structured_counterfactual_dataset import (
    generate_structured_episode,
    random_feasible_allocation,
    cosine_similarity,
    NUM_MEMORIES,
    NUM_LEVELS,
    BUDGETS,
)


# ============================================================
# Configuration
# ============================================================

NUM_QUERIES = 12

# Number of possible futures sampled
# for the same state/action.
NUM_FUTURE_ROLLOUTS = 24

STATES_PER_EPISODE = 16

EPISODES_PER_SPLIT = {
    "train": 320,
    "val": 80,
    "test": 80,
}

BASE_SEED = 8128


# ============================================================
# Sample one possible future
# ============================================================

def sample_future_queries(
    rng,
    embeddings,
    salience,
):

    queries = []

    for query_index in range(
        NUM_QUERIES
    ):

        arity = rng.choices(
            population=(1, 2, 3, 4),
            weights=(0.25, 0.40, 0.25, 0.10),
            k=1,
        )[0]

        # ----------------------------------------
        # Choose anchor.
        # ----------------------------------------

        anchor_index = rng.choices(
            population=range(
                NUM_MEMORIES
            ),
            weights=[
                value + 0.05
                for value in salience
            ],
            k=1,
        )[0]

        selected_indices = [
            anchor_index
        ]

        # ----------------------------------------
        # Select semantically related memories.
        # ----------------------------------------

        while (
            len(selected_indices)
            < arity
        ):

            candidates = [
                index
                for index in range(
                    NUM_MEMORIES
                )
                if index
                not in selected_indices
            ]

            candidate_weights = []

            for candidate in candidates:

                similarity = (
                    cosine_similarity(
                        embeddings[
                            anchor_index
                        ],
                        embeddings[
                            candidate
                        ],
                    )
                )

                semantic_score = max(
                    (similarity + 1.0)
                    / 2.0,
                    0.01,
                )

                importance_score = (
                    salience[candidate]
                    + 0.05
                )

                weight = (
                    semantic_score ** 3
                    * importance_score
                )

                candidate_weights.append(
                    weight
                )

            chosen = rng.choices(
                population=candidates,
                weights=candidate_weights,
                k=1,
            )[0]

            selected_indices.append(
                chosen
            )

        # ----------------------------------------
        # Fidelity requirements.
        # ----------------------------------------

        required_facts = []

        for memory_index in (
            selected_indices
        ):

            depth = rng.choices(
                population=(1, 2, 3),
                weights=(0.25, 0.45, 0.30),
                k=1,
            )[0]

            if depth == 1:

                required_facts.append(
                    f"m{memory_index}_coarse"
                )

            elif depth == 2:

                required_facts.append(
                    f"m{memory_index}_detail"
                )

            else:

                required_facts.append(
                    f"m{memory_index}_fine"
                )

        weight = (
            1.0
            + 0.5
            * (arity - 1)
        )

        queries.append(
            Query(
                name=(
                    f"query_{query_index}"
                ),
                required_facts=facts(
                    *required_facts
                ),
                weight=weight,
            )
        )

    return tuple(
        queries
    )


# ============================================================
# Build possible futures
# ============================================================

def build_future_episodes(
    memories,
    embeddings,
    salience,
    seed,
):

    future_episodes = []

    for rollout_index in range(
        NUM_FUTURE_ROLLOUTS
    ):

        rng = random.Random(
            seed
            + rollout_index * 1009
        )

        queries = sample_future_queries(
            rng=rng,
            embeddings=embeddings,
            salience=salience,
        )

        future_episodes.append(
            Episode(
                memories=memories,
                queries=queries,
            )
        )

    return future_episodes


# ============================================================
# Expected counterfactual utility
# ============================================================

def estimate_action_utility(
    future_episodes,
    current_allocation,
    candidate_allocation,
):

    deltas = []

    current_rewards = []

    candidate_rewards = []

    # IMPORTANT:
    #
    # Current and candidate allocations are
    # evaluated on exactly the same futures.
    #
    # This reduces Monte Carlo variance.

    for episode in future_episodes:

        current = evaluate_allocation(
            episode,
            current_allocation,
        )

        candidate = evaluate_allocation(
            episode,
            candidate_allocation,
        )

        delta = (
            candidate.reward
            - current.reward
        )

        current_rewards.append(
            current.reward
        )

        candidate_rewards.append(
            candidate.reward
        )

        deltas.append(
            delta
        )

    deltas = np.asarray(
        deltas,
        dtype=np.float32,
    )

    return {
        "expected_delta": float(
            np.mean(deltas)
        ),

        "delta_std": float(
            np.std(deltas)
        ),

        "positive_probability": float(
            np.mean(
                deltas > 0
            )
        ),

        "mean_current_reward": float(
            np.mean(
                current_rewards
            )
        ),

        "mean_reward_after": float(
            np.mean(
                candidate_rewards
            )
        ),
    }


# ============================================================
# Similarity row
# ============================================================

def similarity_row(
    embeddings,
    target_index,
):

    return [
        cosine_similarity(
            embeddings[target_index],
            embeddings[index],
        )
        for index in range(
            NUM_MEMORIES
        )
    ]


# ============================================================
# Build examples
# ============================================================

def build_examples(
    structured_episode,
    split,
    episode_id,
    seed,
):

    rng = random.Random(
        seed
    )

    memories = (
        structured_episode
        .episode
        .memories
    )

    embeddings = (
        structured_episode
        .embeddings
    )

    salience = (
        structured_episode
        .salience
    )

    topic_ids = (
        structured_episode
        .topic_ids
    )

    rows = []

    for state_id in range(
        STATES_PER_EPISODE
    ):

        budget = rng.choice(
            BUDGETS
        )

        # Any Episode works here because
        # feasibility is determined by cost.
        allocation = (
            random_feasible_allocation(
                rng=rng,
                episode=(
                    structured_episode
                    .episode
                ),
                budget=budget,
            )
        )

        future_seed = (
            seed
            + state_id * 100000
        )

        future_episodes = (
            build_future_episodes(
                memories=memories,
                embeddings=embeddings,
                salience=salience,
                seed=future_seed,
            )
        )

        # Compute current cost once.
        current_cost = sum(
            memory.levels[
                level_index
            ].cost

            for memory, level_index
            in zip(
                memories,
                allocation,
            )
        )

        for (
            memory_index,
            memory,
        ) in enumerate(
            memories
        ):

            from_level = (
                allocation[
                    memory_index
                ]
            )

            similarities = (
                similarity_row(
                    embeddings,
                    memory_index,
                )
            )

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

                new_cost = (
                    current_cost
                    - memory.levels[
                        from_level
                    ].cost
                    + memory.levels[
                        to_level
                    ].cost
                )

                if new_cost > budget:
                    continue

                delta_cost = (
                    new_cost
                    - current_cost
                )

                from_facts = (
                    memory.levels[
                        from_level
                    ].retained_facts
                )

                to_facts = (
                    memory.levels[
                        to_level
                    ].retained_facts
                )

                added_fact_count = len(
                    to_facts
                    - from_facts
                )

                utility = (
                    estimate_action_utility(
                        future_episodes=(
                            future_episodes
                        ),
                        current_allocation=(
                            allocation
                        ),
                        candidate_allocation=(
                            candidate_allocation
                        ),
                    )
                )

                expected_delta = (
                    utility[
                        "expected_delta"
                    ]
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
                        current_cost
                    ),

                    "remaining_budget": (
                        budget
                        - current_cost
                    ),

                    "allocation": list(
                        allocation
                    ),

                    "memory_index": (
                        memory_index
                    ),

                    "memory_age": (
                        NUM_MEMORIES
                        - 1
                        - memory_index
                    ),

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
                        added_fact_count
                    ),

                    "memory_embedding": list(
                        embeddings[
                            memory_index
                        ]
                    ),

                    "all_memory_embeddings": [
                        list(vector)
                        for vector
                        in embeddings
                    ],

                    "all_memory_salience": list(
                        salience
                    ),

                    # Diagnostic only.
                    "all_topic_ids": list(
                        topic_ids
                    ),

                    "similarity_to_memories": (
                        similarities
                    ),

                    # ============================
                    # New expected utility labels
                    # ============================

                    "delta_reward": (
                        expected_delta
                    ),

                    "delta_reward_std": (
                        utility[
                            "delta_std"
                        ]
                    ),

                    "positive_probability": (
                        utility[
                            "positive_probability"
                        ]
                    ),

                    "mean_current_reward": (
                        utility[
                            "mean_current_reward"
                        ]
                    ),

                    "reward_after": (
                        utility[
                            "mean_reward_after"
                        ]
                    ),

                    "positive_action": int(
                        expected_delta
                        > 1e-12
                    ),
                }

                rows.append(
                    row
                )

    return rows


# ============================================================
# IO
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
# Diagnostics
# ============================================================

def summarize(
    split,
    rows,
):

    expected_values = np.asarray(
        [
            row["delta_reward"]
            for row in rows
        ]
    )

    uncertainties = np.asarray(
        [
            row["delta_reward_std"]
            for row in rows
        ]
    )

    positive_probabilities = np.asarray(
        [
            row[
                "positive_probability"
            ]
            for row in rows
        ]
    )

    print()
    print(
        f"{split.upper()} SUMMARY"
    )

    print(
        "-" * 60
    )

    print(
        f"Rows:                     "
        f"{len(rows)}"
    )

    print(
        f"Positive expected utility:"
        f" "
        f"{np.mean(expected_values > 0):.3f}"
    )

    print(
        f"Mean expected utility:    "
        f" "
        f"{np.mean(expected_values):.4f}"
    )

    print(
        f"Mean rollout std:         "
        f" "
        f"{np.mean(uncertainties):.4f}"
    )

    print(
        f"90% rollout std:          "
        f" "
        f"{np.quantile(uncertainties, 0.9):.4f}"
    )

    print(
        f"Mean positive probability:"
        f" "
        f"{np.mean(positive_probabilities):.3f}"
    )


# ============================================================
# Main
# ============================================================

def main():

    os.makedirs(
        "data",
        exist_ok=True,
    )

    global_episode_id = 0

    for split_index, (
        split,
        number_of_episodes,
    ) in enumerate(
        EPISODES_PER_SPLIT.items()
    ):

        all_rows = []

        for local_id in range(
            number_of_episodes
        ):

            episode_seed = (
                BASE_SEED
                + split_index * 1000000
                + local_id
            )

            structured_episode = (
                generate_structured_episode(
                    seed=episode_seed
                )
            )

            rows = build_examples(
                structured_episode=(
                    structured_episode
                ),
                split=split,
                episode_id=(
                    global_episode_id
                ),
                seed=(
                    episode_seed
                    + 500000
                ),
            )

            all_rows.extend(
                rows
            )

            global_episode_id += 1

        output_path = (
            f"data/"
            f"expected_{split}.jsonl"
        )

        write_jsonl(
            output_path,
            all_rows,
        )

        summarize(
            split,
            all_rows,
        )

        print(
            f"Saved: {output_path}"
        )


if __name__ == "__main__":
    main()