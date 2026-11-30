import csv
import random
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


from build_structured_counterfactual_dataset import (
    generate_structured_episode,
    cosine_similarity,
    NUM_MEMORIES,
    NUM_LEVELS,
)

from build_expected_utility_dataset import (
    sample_future_queries,
)

from train_expected_utility import (
    MLP,
    InteractionAwarePredictor,
    build_scalar_features,
    build_memory_tokens,
    build_action_features,
    get_device,
)


# ============================================================
# Configuration
# ============================================================

SEED = 2026

EVAL_BASE_SEED = 10_000_000

NUM_EVAL_EPISODES = 12

EVAL_FUTURE_ROLLOUTS = 48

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

COSTS = np.asarray(
    [
        0,
        16,
        48,
        96,
    ],
    dtype=np.int32,
)

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT
    / "results"
    / "allocator"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT_DIR = (
    ROOT
    / "results"
    / "expected_utility"
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


# ============================================================
# Fact-bit representation
# ============================================================

FACT_TYPES = (
    "coarse",
    "detail",
    "fine",
)


def fact_to_bit(
    memory_index,
    fact_type,
):

    fact_offset = FACT_TYPES.index(
        fact_type
    )

    bit_index = (
        memory_index * 3
        + fact_offset
    )

    return np.uint32(
        1 << bit_index
    )


def required_facts_to_mask(
    required_facts,
):

    mask = np.uint32(0)

    for fact in required_facts:

        # Example:
        #
        # m3_detail

        prefix, fact_type = (
            fact.split(
                "_",
                maxsplit=1,
            )
        )

        memory_index = int(
            prefix[1:]
        )

        mask |= fact_to_bit(
            memory_index,
            fact_type,
        )

    return mask


# ============================================================
# Precompute all 4^8 allocations
# ============================================================

def build_allocation_space():

    allocations = np.asarray(
        list(
            product(
                range(NUM_LEVELS),
                repeat=NUM_MEMORIES,
            )
        ),
        dtype=np.int8,
    )

    # ----------------------------------------
    # Cost for every complete allocation
    # ----------------------------------------

    allocation_costs = np.sum(
        COSTS[
            allocations
        ],
        axis=1,
    )

    # ----------------------------------------
    # Fact mask retained by every allocation
    # ----------------------------------------

    level_masks = np.zeros(
        (
            NUM_MEMORIES,
            NUM_LEVELS,
        ),
        dtype=np.uint32,
    )

    for memory_index in range(
        NUM_MEMORIES
    ):

        coarse = fact_to_bit(
            memory_index,
            "coarse",
        )

        detail = fact_to_bit(
            memory_index,
            "detail",
        )

        fine = fact_to_bit(
            memory_index,
            "fine",
        )

        level_masks[
            memory_index,
            0
        ] = np.uint32(0)

        level_masks[
            memory_index,
            1
        ] = coarse

        level_masks[
            memory_index,
            2
        ] = (
            coarse
            | detail
        )

        level_masks[
            memory_index,
            3
        ] = (
            coarse
            | detail
            | fine
        )

    allocation_masks = np.zeros(
        len(allocations),
        dtype=np.uint32,
    )

    for memory_index in range(
        NUM_MEMORIES
    ):

        allocation_masks |= (
            level_masks[
                memory_index,
                allocations[
                    :,
                    memory_index
                ],
            ]
        )

    return (
        allocations,
        allocation_costs,
        allocation_masks,
        level_masks,
    )


# ============================================================
# Generate evaluation futures
# ============================================================

def generate_future_queries(
    structured_episode,
    seed,
):

    all_futures = []

    for rollout_index in range(
        EVAL_FUTURE_ROLLOUTS
    ):

        rng = random.Random(
            seed
            + rollout_index * 7919
        )

        queries = sample_future_queries(
            rng=rng,
            embeddings=(
                structured_episode
                .embeddings
            ),
            salience=(
                structured_episode
                .salience
            ),
        )

        all_futures.append(
            queries
        )

    return all_futures


# ============================================================
# Ground-truth expected reward
# ============================================================

def allocation_to_mask(
    allocation,
    level_masks,
):

    mask = np.uint32(0)

    for (
        memory_index,
        level_index,
    ) in enumerate(
        allocation
    ):

        mask |= level_masks[
            memory_index,
            level_index,
        ]

    return mask


def expected_reward(
    allocation,
    future_queries,
    level_masks,
):

    retained_mask = allocation_to_mask(
        allocation,
        level_masks,
    )

    rewards = []

    for queries in future_queries:

        total_weight = sum(
            query.weight
            for query in queries
        )

        achieved_weight = 0.0

        for query in queries:

            required_mask = (
                required_facts_to_mask(
                    query.required_facts
                )
            )

            answered = (
                retained_mask
                & required_mask
            ) == required_mask

            if answered:

                achieved_weight += (
                    query.weight
                )

        rewards.append(
            achieved_weight
            / total_weight
        )

    return float(
        np.mean(
            rewards
        )
    )


# ============================================================
# Vectorized exact oracle
# ============================================================

def expected_reward_all_allocations(
    allocation_masks,
    future_queries,
):

    total_reward = np.zeros(
        len(allocation_masks),
        dtype=np.float64,
    )

    for queries in future_queries:

        total_weight = sum(
            query.weight
            for query in queries
        )

        rollout_reward = np.zeros(
            len(allocation_masks),
            dtype=np.float64,
        )

        for query in queries:

            required_mask = (
                required_facts_to_mask(
                    query.required_facts
                )
            )

            answered = (
                (
                    allocation_masks
                    & required_mask
                )
                == required_mask
            )

            rollout_reward += (
                answered.astype(
                    np.float64
                )
                * query.weight
            )

        rollout_reward /= (
            total_weight
        )

        total_reward += (
            rollout_reward
        )

    total_reward /= (
        len(
            future_queries
        )
    )

    return total_reward


def solve_oracle(
    all_expected_rewards,
    allocation_costs,
    budget,
):

    feasible = (
        allocation_costs
        <= budget
    )

    feasible_rewards = np.where(
        feasible,
        all_expected_rewards,
        -np.inf,
    )

    best_index = int(
        np.argmax(
            feasible_rewards
        )
    )

    return (
        float(
            all_expected_rewards[
                best_index
            ]
        ),
        best_index,
    )


# ============================================================
# Uniform baseline
# ============================================================

def uniform_allocation(
    budget,
):

    allocation = [
        0
        for _ in range(
            NUM_MEMORIES
        )
    ]

    # Same fidelity for every memory.
    for level in range(
        1,
        NUM_LEVELS,
    ):

        cost = (
            NUM_MEMORIES
            * COSTS[level]
        )

        if cost <= budget:

            allocation = [
                level
                for _ in range(
                    NUM_MEMORIES
                )
            ]

    return allocation


# ============================================================
# Recent-first baseline
# ============================================================

def recent_allocation(
    budget,
):

    allocation = [
        0
        for _ in range(
            NUM_MEMORIES
        )
    ]

    used_cost = 0

    # Newest memory first.
    for memory_index in reversed(
        range(
            NUM_MEMORIES
        )
    ):

        for next_level in range(
            1,
            NUM_LEVELS,
        ):

            current_level = (
                allocation[
                    memory_index
                ]
            )

            delta_cost = (
                COSTS[
                    next_level
                ]
                - COSTS[
                    current_level
                ]
            )

            if (
                used_cost
                + delta_cost
                > budget
            ):
                break

            allocation[
                memory_index
            ] = next_level

            used_cost += (
                delta_cost
            )

    return allocation


# ============================================================
# Salience heuristic
# ============================================================

def salience_allocation(
    structured_episode,
    budget,
):

    allocation = [
        0
        for _ in range(
            NUM_MEMORIES
        )
    ]

    current_cost = 0

    while True:

        best_action = None
        best_score = None

        for memory_index in range(
            NUM_MEMORIES
        ):

            current_level = (
                allocation[
                    memory_index
                ]
            )

            for to_level in range(
                current_level + 1,
                NUM_LEVELS,
            ):

                delta_cost = (
                    COSTS[to_level]
                    - COSTS[
                        current_level
                    ]
                )

                if (
                    current_cost
                    + delta_cost
                    > budget
                ):
                    continue

                added_depth = (
                    to_level
                    - current_level
                )

                score = (
                    structured_episode
                    .salience[
                        memory_index
                    ]
                    * added_depth
                    / delta_cost
                )

                if (
                    best_score is None
                    or score > best_score
                ):

                    best_score = score

                    best_action = (
                        memory_index,
                        to_level,
                        delta_cost,
                    )

        if best_action is None:
            break

        (
            memory_index,
            to_level,
            delta_cost,
        ) = best_action

        allocation[
            memory_index
        ] = to_level

        current_cost += (
            delta_cost
        )

    return allocation


# ============================================================
# Construct predictor input row
# ============================================================

def make_action_row(
    structured_episode,
    allocation,
    budget,
    memory_index,
    to_level,
):

    from_level = (
        allocation[
            memory_index
        ]
    )

    current_cost = int(
        sum(
            COSTS[level]
            for level in allocation
        )
    )

    delta_cost = int(
        COSTS[to_level]
        - COSTS[from_level]
    )

    # Hierarchical levels:
    #
    # discard -> 0 facts
    # summary -> 1 fact
    # compact -> 2 facts
    # full    -> 3 facts

    added_fact_count = (
        to_level
        - from_level
    )

    similarities = [

        cosine_similarity(
            structured_episode
            .embeddings[
                memory_index
            ],
            structured_episode
            .embeddings[
                other_index
            ],
        )

        for other_index
        in range(
            NUM_MEMORIES
        )
    ]

    return {

        "budget": budget,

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
            structured_episode
            .salience[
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
            structured_episode
            .embeddings[
                memory_index
            ]
        ),

        "all_memory_embeddings": [
            list(vector)
            for vector
            in (
                structured_episode
                .embeddings
            )
        ],

        "all_memory_salience": list(
            structured_episode
            .salience
        ),

        "similarity_to_memories": (
            similarities
        ),

        # Dummy target.
        #
        # The allocator never gets to see
        # ground-truth future utility.
        "delta_reward": 0.0,
    }


# ============================================================
# Predict candidate utilities
# ============================================================

@torch.no_grad()
def predict_scalar_actions(
    model,
    rows,
    device,
):

    features = np.stack(
        [
            build_scalar_features(
                row
            )
            for row in rows
        ]
    )

    tensor = torch.tensor(
        features,
        dtype=torch.float32,
        device=device,
    )

    model.eval()

    predictions = model(
        tensor
    )

    return (
        predictions
        .cpu()
        .numpy()
    )


@torch.no_grad()
def predict_attention_actions(
    model,
    rows,
    device,
):

    tokens = np.stack(
        [
            build_memory_tokens(
                row
            )
            for row in rows
        ]
    )

    action_features = np.stack(
        [
            build_action_features(
                row
            )
            for row in rows
        ]
    )

    candidate_indices = np.asarray(
        [
            row[
                "memory_index"
            ]
            for row in rows
        ],
        dtype=np.int64,
    )

    tokens = torch.tensor(
        tokens,
        dtype=torch.float32,
        device=device,
    )

    action_features = torch.tensor(
        action_features,
        dtype=torch.float32,
        device=device,
    )

    candidate_indices = torch.tensor(
        candidate_indices,
        dtype=torch.long,
        device=device,
    )

    model.eval()

    predictions = model(
        tokens=tokens,
        candidate_index=(
            candidate_indices
        ),
        action_features=(
            action_features
        ),
    )

    return (
        predictions
        .cpu()
        .numpy()
    )


# ============================================================
# Learned sequential allocator
# ============================================================

def learned_allocation(
    structured_episode,
    budget,
    model,
    mode,
    device,
):

    allocation = [
        0
        for _ in range(
            NUM_MEMORIES
        )
    ]

    while True:

        current_cost = int(
            sum(
                COSTS[level]
                for level
                in allocation
            )
        )

        rows = []
        actions = []

        for memory_index in range(
            NUM_MEMORIES
        ):

            current_level = (
                allocation[
                    memory_index
                ]
            )

            for to_level in range(
                current_level + 1,
                NUM_LEVELS,
            ):

                delta_cost = int(
                    COSTS[to_level]
                    - COSTS[
                        current_level
                    ]
                )

                if (
                    current_cost
                    + delta_cost
                    > budget
                ):
                    continue

                row = make_action_row(
                    structured_episode=(
                        structured_episode
                    ),
                    allocation=(
                        allocation
                    ),
                    budget=budget,
                    memory_index=(
                        memory_index
                    ),
                    to_level=(
                        to_level
                    ),
                )

                rows.append(
                    row
                )

                actions.append(
                    (
                        memory_index,
                        to_level,
                        delta_cost,
                    )
                )

        if not actions:
            break

        if mode == "scalar":

            predictions = (
                predict_scalar_actions(
                    model=model,
                    rows=rows,
                    device=device,
                )
            )

        elif mode == "attention":

            predictions = (
                predict_attention_actions(
                    model=model,
                    rows=rows,
                    device=device,
                )
            )

        else:

            raise ValueError(
                f"Unknown mode: "
                f"{mode}"
            )

        # ----------------------------------------
        # Predicted expected utility
        # per unit memory cost.
        # ----------------------------------------

        scores = np.asarray(
            [
                prediction
                / action[2]

                for (
                    prediction,
                    action,
                ) in zip(
                    predictions,
                    actions,
                )
            ]
        )

        best_index = int(
            np.argmax(
                scores
            )
        )

        (
            memory_index,
            to_level,
            _,
        ) = actions[
            best_index
        ]

        allocation[
            memory_index
        ] = to_level

    return allocation


# ============================================================
# Load learned models
# ============================================================

def load_models(
    device,
):

    scalar_model = MLP(
        input_dim=16
    )

    scalar_state = torch.load(
        CHECKPOINT_DIR
        / "scalar_mlp.pt",
        map_location=device,
    )

    scalar_model.load_state_dict(
        scalar_state
    )

    scalar_model = (
        scalar_model
        .to(device)
    )

    attention_model = (
        InteractionAwarePredictor(
            token_dim=19,
            action_dim=6,
        )
    )

    attention_state = torch.load(
        CHECKPOINT_DIR
        / "self-attention.pt",
        map_location=device,
    )

    attention_model.load_state_dict(
        attention_state
    )

    attention_model = (
        attention_model
        .to(device)
    )

    scalar_model.eval()
    attention_model.eval()

    return (
        scalar_model,
        attention_model,
    )


# ============================================================
# Mean and standard error
# ============================================================

def mean_and_se(
    values,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(
        np.mean(values)
    )

    if len(values) <= 1:

        return mean, 0.0

    standard_error = float(
        np.std(
            values,
            ddof=1,
        )
        / np.sqrt(
            len(values)
        )
    )

    return (
        mean,
        standard_error,
    )


# ============================================================
# Main evaluation
# ============================================================

def main():

    set_seed(
        SEED
    )

    device = get_device()

    print(
        f"Device: {device}"
    )

    print(
        "Building exact allocation "
        "space..."
    )

    (
        all_allocations,
        allocation_costs,
        allocation_masks,
        level_masks,
    ) = build_allocation_space()

    print(
        f"Allocation count: "
        f"{len(all_allocations)}"
    )

    (
        scalar_model,
        attention_model,
    ) = load_models(
        device
    )

    methods = (
        "Uniform",
        "Recent",
        "Salience",
        "Scalar Learned",
        "Attention Learned",
        "Oracle",
    )

    raw_results = {
        method: {
            budget: []
            for budget in BUDGETS
        }
        for method in methods
    }

    # ========================================================
    # Held-out development episodes
    # ========================================================

    for episode_index in range(
        NUM_EVAL_EPISODES
    ):

        episode_seed = (
            EVAL_BASE_SEED
            + episode_index
        )

        structured_episode = (
            generate_structured_episode(
                seed=episode_seed
            )
        )

        future_queries = (
            generate_future_queries(
                structured_episode=(
                    structured_episode
                ),
                seed=(
                    episode_seed
                    + 900_000
                ),
            )
        )

        # ----------------------------------------
        # Compute expected reward for every one
        # of the 65,536 possible allocations.
        #
        # We do this once per episode and reuse
        # it for every budget.
        # ----------------------------------------

        all_expected_rewards = (
            expected_reward_all_allocations(
                allocation_masks=(
                    allocation_masks
                ),
                future_queries=(
                    future_queries
                ),
            )
        )

        for budget in BUDGETS:

            # ------------------------------------
            # Uniform
            # ------------------------------------

            allocation = (
                uniform_allocation(
                    budget
                )
            )

            reward = expected_reward(
                allocation=allocation,
                future_queries=(
                    future_queries
                ),
                level_masks=(
                    level_masks
                ),
            )

            raw_results[
                "Uniform"
            ][budget].append(
                reward
            )

            # ------------------------------------
            # Recent
            # ------------------------------------

            allocation = (
                recent_allocation(
                    budget
                )
            )

            reward = expected_reward(
                allocation=allocation,
                future_queries=(
                    future_queries
                ),
                level_masks=(
                    level_masks
                ),
            )

            raw_results[
                "Recent"
            ][budget].append(
                reward
            )

            # ------------------------------------
            # Salience heuristic
            # ------------------------------------

            allocation = (
                salience_allocation(
                    structured_episode=(
                        structured_episode
                    ),
                    budget=budget,
                )
            )

            reward = expected_reward(
                allocation=allocation,
                future_queries=(
                    future_queries
                ),
                level_masks=(
                    level_masks
                ),
            )

            raw_results[
                "Salience"
            ][budget].append(
                reward
            )

            # ------------------------------------
            # Scalar learned allocator
            # ------------------------------------

            allocation = (
                learned_allocation(
                    structured_episode=(
                        structured_episode
                    ),
                    budget=budget,
                    model=scalar_model,
                    mode="scalar",
                    device=device,
                )
            )

            reward = expected_reward(
                allocation=allocation,
                future_queries=(
                    future_queries
                ),
                level_masks=(
                    level_masks
                ),
            )

            raw_results[
                "Scalar Learned"
            ][budget].append(
                reward
            )

            # ------------------------------------
            # Attention learned allocator
            # ------------------------------------

            allocation = (
                learned_allocation(
                    structured_episode=(
                        structured_episode
                    ),
                    budget=budget,
                    model=attention_model,
                    mode="attention",
                    device=device,
                )
            )

            reward = expected_reward(
                allocation=allocation,
                future_queries=(
                    future_queries
                ),
                level_masks=(
                    level_masks
                ),
            )

            raw_results[
                "Attention Learned"
            ][budget].append(
                reward
            )

            # ------------------------------------
            # Exact oracle
            # ------------------------------------

            (
                oracle_reward,
                _,
            ) = solve_oracle(
                all_expected_rewards=(
                    all_expected_rewards
                ),
                allocation_costs=(
                    allocation_costs
                ),
                budget=budget,
            )

            raw_results[
                "Oracle"
            ][budget].append(
                oracle_reward
            )

        print(
            f"Finished episode "
            f"{episode_index + 1}"
            f"/{NUM_EVAL_EPISODES}"
        )

    # ========================================================
    # Aggregate
    # ========================================================

    rows = []

    print()
    print(
        "=" * 100
    )

    print(
        "EXPECTED REWARD VS MEMORY BUDGET"
    )

    print(
        "=" * 100
    )

    header = (
        f"{'Budget':>8} "
        f"{'Uniform':>10} "
        f"{'Recent':>10} "
        f"{'Salience':>10} "
        f"{'Scalar':>10} "
        f"{'Attention':>10} "
        f"{'Oracle':>10}"
    )

    print(
        header
    )

    print(
        "-" * 100
    )

    for budget in BUDGETS:

        aggregated = {}

        for method in methods:

            mean, se = mean_and_se(
                raw_results[
                    method
                ][budget]
            )

            aggregated[
                method
            ] = (
                mean,
                se,
            )

        print(
            f"{budget:8d} "
            f"{aggregated['Uniform'][0]:10.4f} "
            f"{aggregated['Recent'][0]:10.4f} "
            f"{aggregated['Salience'][0]:10.4f} "
            f"{aggregated['Scalar Learned'][0]:10.4f} "
            f"{aggregated['Attention Learned'][0]:10.4f} "
            f"{aggregated['Oracle'][0]:10.4f}"
        )

        row = {
            "budget": budget,
        }

        for method in methods:

            safe_name = (
                method
                .lower()
                .replace(
                    " ",
                    "_",
                )
            )

            row[
                f"{safe_name}_mean"
            ] = (
                aggregated[
                    method
                ][0]
            )

            row[
                f"{safe_name}_se"
            ] = (
                aggregated[
                    method
                ][1]
            )

        rows.append(
            row
        )

    # ========================================================
    # Save CSV
    # ========================================================

    csv_path = (
        RESULTS_DIR
        / "allocator_budget_curve.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=(
                rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # ========================================================
    # Plot
    # ========================================================

    plt.figure(
        figsize=(9, 6)
    )

    for method in methods:

        means = []

        standard_errors = []

        for budget in BUDGETS:

            mean, se = mean_and_se(
                raw_results[
                    method
                ][budget]
            )

            means.append(
                mean
            )

            standard_errors.append(
                se
            )

        means = np.asarray(
            means
        )

        standard_errors = np.asarray(
            standard_errors
        )

        plt.plot(
            BUDGETS,
            means,
            marker="o",
            label=method,
        )

        plt.fill_between(
            BUDGETS,
            means
            - 1.96
            * standard_errors,
            means
            + 1.96
            * standard_errors,
            alpha=0.10,
        )

    plt.xlabel(
        "Memory Budget"
    )

    plt.ylabel(
        "Expected Episode Reward"
    )

    plt.title(
        "Learned Memory Allocation "
        "under Budget Constraints"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    figure_path = (
        RESULTS_DIR
        / "allocator_budget_curve.png"
    )

    plt.savefig(
        figure_path,
        dpi=200,
    )

    print()
    print(
        f"Saved CSV: "
        f"{csv_path}"
    )

    print(
        f"Saved figure: "
        f"{figure_path}"
    )


if __name__ == "__main__":
    main()