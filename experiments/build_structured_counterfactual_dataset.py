import json
import math
import os
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np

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

EMBED_DIM = 16

NUM_TOPICS = 3

TOPIC_NOISE = 0.22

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
    "train": 160,
    "val": 40,
    "test": 40,
}

STATES_PER_EPISODE = 32

BASE_SEED = 2026


# ============================================================
# Structured episode
# ============================================================

@dataclass(frozen=True)
class StructuredEpisode:

    episode: Episode

    embeddings: Tuple[
        Tuple[float, ...],
        ...
    ]

    salience: Tuple[
        float,
        ...
    ]

    topic_ids: Tuple[
        int,
        ...
    ]


# ============================================================
# Vector helpers
# ============================================================

def normalize_vector(vector):

    norm = np.linalg.norm(
        vector
    )

    if norm < 1e-8:
        return vector

    return (
        vector / norm
    )


def cosine_similarity(
    vector_a,
    vector_b,
):

    a = np.asarray(
        vector_a,
        dtype=np.float32,
    )

    b = np.asarray(
        vector_b,
        dtype=np.float32,
    )

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator < 1e-8:
        return 0.0

    return float(
        np.dot(a, b)
        / denominator
    )


# ============================================================
# Generate latent semantic topics
# ============================================================

def generate_topics(
    rng,
    np_rng,
):

    topics = []

    for _ in range(
        NUM_TOPICS
    ):

        topic = np_rng.normal(
            loc=0.0,
            scale=1.0,
            size=EMBED_DIM,
        )

        topic = normalize_vector(
            topic
        )

        topics.append(
            topic
        )

    return topics


# ============================================================
# Generate one structured episode
# ============================================================

def generate_structured_episode(
    seed,
):

    rng = random.Random(
        seed
    )

    np_rng = np.random.default_rng(
        seed
    )

    topics = generate_topics(
        rng=rng,
        np_rng=np_rng,
    )

    memories = []

    embeddings = []

    salience = []

    topic_ids = []

    # --------------------------------------------------------
    # Assign memories to latent semantic topics.
    # --------------------------------------------------------

    for memory_index in range(
        NUM_MEMORIES
    ):

        topic_id = rng.randrange(
            NUM_TOPICS
        )

        topic_vector = topics[
            topic_id
        ]

        noise = np_rng.normal(
            loc=0.0,
            scale=TOPIC_NOISE,
            size=EMBED_DIM,
        )

        embedding = (
            topic_vector
            + noise
        )

        embedding = normalize_vector(
            embedding
        )

        memory_salience = (
            rng.uniform(
                0.05,
                1.0,
            )
        )

        topic_ids.append(
            topic_id
        )

        embeddings.append(
            tuple(
                float(value)
                for value in embedding
            )
        )

        salience.append(
            memory_salience
        )

        # ----------------------------------------------------
        # Hierarchical facts:
        #
        # summary  -> coarse
        # compact  -> coarse + detail
        # full     -> coarse + detail + fine
        # ----------------------------------------------------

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
            name=(
                f"memory_"
                f"{memory_index}"
            ),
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

        memories.append(
            memory
        )

    # --------------------------------------------------------
    # Generate future queries.
    #
    # Query dependencies are correlated with
    # semantic similarity between memories.
    # --------------------------------------------------------

    queries = []

    for query_index in range(
        NUM_QUERIES
    ):

        arity = rng.choices(
            population=(
                1,
                2,
                3,
                4,
            ),
            weights=(
                0.25,
                0.40,
                0.25,
                0.10,
            ),
            k=1,
        )[0]

        # ----------------------------------------------------
        # Choose an anchor memory.
        #
        # Higher-salience memories are more likely
        # to become relevant later.
        # ----------------------------------------------------

        anchor_weights = [
            value + 0.05
            for value in salience
        ]

        anchor_index = rng.choices(
            population=range(
                NUM_MEMORIES
            ),
            weights=anchor_weights,
            k=1,
        )[0]

        selected_indices = [
            anchor_index
        ]

        # ----------------------------------------------------
        # Additional memories are selected according
        # to both:
        #
        # 1. semantic similarity to the anchor
        # 2. salience
        #
        # This creates a learnable dependency.
        # ----------------------------------------------------

        while (
            len(selected_indices)
            < arity
        ):

            candidate_indices = [

                index

                for index in range(
                    NUM_MEMORIES
                )

                if index
                not in selected_indices
            ]

            candidate_weights = []

            for candidate_index in (
                candidate_indices
            ):

                similarity = (
                    cosine_similarity(
                        embeddings[
                            anchor_index
                        ],
                        embeddings[
                            candidate_index
                        ],
                    )
                )

                # Map cosine similarity
                # roughly from [-1, 1]
                # into a positive score.
                semantic_score = (
                    (similarity + 1.0)
                    / 2.0
                )

                semantic_score = max(
                    semantic_score,
                    0.01,
                )

                salience_score = (
                    salience[
                        candidate_index
                    ]
                    + 0.05
                )

                # Stronger weight on semantic
                # similarity so that interaction
                # structure is learnable from
                # embeddings.
                weight = (
                    semantic_score ** 3
                ) * (
                    salience_score
                )

                candidate_weights.append(
                    weight
                )

            selected = rng.choices(
                population=(
                    candidate_indices
                ),
                weights=(
                    candidate_weights
                ),
                k=1,
            )[0]

            selected_indices.append(
                selected
            )

        # ----------------------------------------------------
        # Required fidelity for every memory
        # involved in the query.
        # ----------------------------------------------------

        required_facts = []

        for memory_index in (
            selected_indices
        ):

            depth = rng.choices(
                population=(
                    1,
                    2,
                    3,
                ),
                weights=(
                    0.25,
                    0.45,
                    0.30,
                ),
                k=1,
            )[0]

            if depth == 1:

                required_facts.append(
                    f"m{memory_index}"
                    f"_coarse"
                )

            elif depth == 2:

                required_facts.append(
                    f"m{memory_index}"
                    f"_detail"
                )

            else:

                required_facts.append(
                    f"m{memory_index}"
                    f"_fine"
                )

        # Higher-order queries receive
        # greater reward weight.
        query_weight = (
            1.0
            + 0.5
            * (arity - 1)
        )

        queries.append(
            Query(
                name=(
                    f"query_"
                    f"{query_index}"
                ),
                required_facts=(
                    facts(
                        *required_facts
                    )
                ),
                weight=query_weight,
            )
        )

    episode = Episode(
        memories=tuple(
            memories
        ),
        queries=tuple(
            queries
        ),
    )

    return StructuredEpisode(
        episode=episode,
        embeddings=tuple(
            embeddings
        ),
        salience=tuple(
            salience
        ),
        topic_ids=tuple(
            topic_ids
        ),
    )


# ============================================================
# Random feasible allocation
# ============================================================

def random_feasible_allocation(
    rng,
    episode,
    budget,
):

    allocation = [

        rng.randrange(
            NUM_LEVELS
        )

        for _ in episode.memories
    ]

    evaluation = (
        evaluate_allocation(
            episode,
            allocation,
        )
    )

    while (
        evaluation.cost
        > budget
    ):

        downgrade_candidates = [

            index

            for index, level
            in enumerate(
                allocation
            )

            if level > 0
        ]

        if not downgrade_candidates:
            break

        memory_index = rng.choice(
            downgrade_candidates
        )

        allocation[
            memory_index
        ] -= 1

        evaluation = (
            evaluate_allocation(
                episode,
                allocation,
            )
        )

    return tuple(
        allocation
    )


# ============================================================
# Pairwise similarity features
# ============================================================

def compute_similarity_row(
    embeddings,
    target_index,
):

    return [

        cosine_similarity(
            embeddings[
                target_index
            ],
            embeddings[
                other_index
            ],
        )

        for other_index
        in range(
            len(embeddings)
        )
    ]


# ============================================================
# Build counterfactual examples
# ============================================================

def build_examples(
    structured_episode,
    split,
    episode_id,
    states_per_episode,
    seed,
):

    rng = random.Random(
        seed
    )

    episode = (
        structured_episode.episode
    )

    embeddings = (
        structured_episode.embeddings
    )

    salience = (
        structured_episode.salience
    )

    topic_ids = (
        structured_episode.topic_ids
    )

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

        for memory_index, memory in (
            enumerate(
                episode.memories
            )
        ):

            from_level = allocation[
                memory_index
            ]

            similarity_row = (
                compute_similarity_row(
                    embeddings=embeddings,
                    target_index=(
                        memory_index
                    ),
                )
            )

            for to_level in range(
                from_level + 1,
                NUM_LEVELS,
            ):

                candidate_allocation = (
                    list(
                        allocation
                    )
                )

                candidate_allocation[
                    memory_index
                ] = to_level

                candidate = (
                    evaluate_allocation(
                        episode,
                        candidate_allocation,
                    )
                )

                if (
                    candidate.cost
                    > budget
                ):
                    continue

                delta_cost = (
                    candidate.cost
                    - current.cost
                )

                delta_reward = (
                    candidate.reward
                    - current.reward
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

                added_facts = (
                    to_facts
                    - from_facts
                )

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

                    "allocation": (
                        list(
                            allocation
                        )
                    ),

                    "memory_index": (
                        memory_index
                    ),

                    "memory_age": (
                        memory_age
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
                        len(
                            added_facts
                        )
                    ),

                    # ----------------------------------------
                    # Structured semantic representation
                    # ----------------------------------------

                    "memory_embedding": (
                        list(
                            embeddings[
                                memory_index
                            ]
                        )
                    ),

                    # Complete memory set.
                    #
                    # Later the attention model receives
                    # all memory representations.
                    "all_memory_embeddings": (

                        [
                            list(vector)
                            for vector
                            in embeddings
                        ]
                    ),

                    "all_memory_salience": (
                        list(
                            salience
                        )
                    ),

                    "all_topic_ids": (
                        list(
                            topic_ids
                        )
                    ),

                    # This feature is observable because
                    # it is computed from embeddings,
                    # not from future queries.
                    "similarity_to_memories": (
                        similarity_row
                    ),

                    # ----------------------------------------
                    # Counterfactual supervision
                    # ----------------------------------------

                    "reward_after": (
                        candidate.reward
                    ),

                    "delta_reward": (
                        delta_reward
                    ),

                    "positive_action": (
                        int(
                            delta_reward > 0
                        )
                    ),
                }

                rows.append(
                    row
                )

    return rows


# ============================================================
# Save JSONL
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
                json.dumps(
                    row
                )
                + "\n"
            )


# ============================================================
# Dataset diagnostics
# ============================================================

def summarize_dataset(
    split,
    rows,
):

    total = len(
        rows
    )

    positives = sum(
        row[
            "positive_action"
        ]
        for row in rows
    )

    positive_rate = (
        positives / total
        if total > 0
        else 0.0
    )

    mean_delta = (
        sum(
            row[
                "delta_reward"
            ]
            for row in rows
        )
        / total
        if total > 0
        else 0.0
    )

    max_delta = max(
        (
            row[
                "delta_reward"
            ]
            for row in rows
        ),
        default=0.0,
    )

    # --------------------------------------------------------
    # Measure whether same-topic memories
    # are actually more similar.
    # --------------------------------------------------------

    same_topic_similarities = []

    different_topic_similarities = []

    seen_episodes = set()

    for row in rows:

        episode_id = row[
            "episode_id"
        ]

        if episode_id in (
            seen_episodes
        ):
            continue

        seen_episodes.add(
            episode_id
        )

        embeddings = row[
            "all_memory_embeddings"
        ]

        topic_ids = row[
            "all_topic_ids"
        ]

        for i in range(
            NUM_MEMORIES
        ):

            for j in range(
                i + 1,
                NUM_MEMORIES,
            ):

                similarity = (
                    cosine_similarity(
                        embeddings[i],
                        embeddings[j],
                    )
                )

                if (
                    topic_ids[i]
                    == topic_ids[j]
                ):

                    same_topic_similarities.append(
                        similarity
                    )

                else:

                    different_topic_similarities.append(
                        similarity
                    )

    same_topic_mean = (
        float(
            np.mean(
                same_topic_similarities
            )
        )
        if same_topic_similarities
        else 0.0
    )

    different_topic_mean = (
        float(
            np.mean(
                different_topic_similarities
            )
        )
        if different_topic_similarities
        else 0.0
    )

    print()

    print(
        f"{split.upper()} SUMMARY"
    )

    print(
        "-" * 55
    )

    print(
        f"Rows:                       "
        f"{total}"
    )

    print(
        f"Positive:                   "
        f"{positives}"
    )

    print(
        f"Positive rate:              "
        f"{positive_rate:.3f}"
    )

    print(
        f"Mean delta reward:          "
        f"{mean_delta:.4f}"
    )

    print(
        f"Max delta reward:           "
        f"{max_delta:.4f}"
    )

    print(
        f"Same-topic cosine:          "
        f"{same_topic_mean:.4f}"
    )

    print(
        f"Different-topic cosine:     "
        f"{different_topic_mean:.4f}"
    )

    print(
        f"Semantic separation:        "
        f"{same_topic_mean - different_topic_mean:.4f}"
    )


# ============================================================
# Build dataset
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
                + split_index
                * 100000
                + local_episode_id
            )

            structured_episode = (
                generate_structured_episode(
                    seed=(
                        episode_seed
                    )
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
            f"structured_{split}.jsonl"
        )

        write_jsonl(
            output_path,
            split_rows,
        )

        summarize_dataset(
            split,
            split_rows,
        )

        print(
            f"Saved: "
            f"{output_path}"
        )


if __name__ == "__main__":
    build_dataset()