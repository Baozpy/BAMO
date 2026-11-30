import csv
import random
import sys
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Project import
# ============================================================

ROOT = Path(
    __file__
).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


from bamo.envs.online_fidelity_env import (
    OnlineFidelityEnv,
)


# ============================================================
# Configuration
# ============================================================

SEED = 20261012

NUM_EVAL_EPISODES = 40

RANDOM_ROLLOUTS = 16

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

RESULTS_DIR = (
    ROOT
    / "results"
    / "online_policy"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# Exact allocation space
#
# 5 fidelity levels ^ 8 memories
# = 390,625 complete allocations.
# ============================================================

def build_allocation_space():

    allocations = np.asarray(
        list(
            product(
                range(
                    OnlineFidelityEnv.NUM_LEVELS
                ),
                repeat=(
                    OnlineFidelityEnv.NUM_MEMORIES
                ),
            )
        ),
        dtype=np.int8,
    )

    costs = np.sum(
        OnlineFidelityEnv.LEVEL_COSTS[
            allocations
        ],
        axis=1,
    )

    return (
        allocations,
        costs,
    )


# ============================================================
# Vectorized reward for all complete allocations
# ============================================================

def evaluate_all_allocations(
    env,
    allocations,
):

    rewards = np.zeros(
        len(allocations),
        dtype=np.float64,
    )

    total_weight = sum(
        query.weight
        for query
        in env.queries
    )

    for query in env.queries:

        memory_indices = np.asarray(
            query.memory_indices,
            dtype=np.int64,
        )

        required_levels = np.asarray(
            query.required_levels,
            dtype=np.int64,
        )

        selected_levels = (
            allocations[
                :,
                memory_indices
            ]
        )

        answered = np.all(
            selected_levels
            >= required_levels[
                None,
                :
            ],
            axis=1,
        )

        rewards += (
            answered.astype(
                np.float64
            )
            * query.weight
        )

    rewards /= (
        total_weight
    )

    return rewards


# ============================================================
# Clairvoyant oracle
#
# IMPORTANT:
#
# This oracle sees:
#   - all future memories
#   - all realized future queries
#
# Therefore it is an upper bound, NOT a fair deployable policy.
# ============================================================

def clairvoyant_oracle_reward(
    rewards,
    costs,
    budget,
):

    feasible = (
        costs
        <= budget
    )

    feasible_rewards = np.where(
        feasible,
        rewards,
        -np.inf,
    )

    return float(
        np.max(
            feasible_rewards
        )
    )


# ============================================================
# Policy 1: Random feasible action
# ============================================================

def random_policy(
    observation,
    env,
    rng,
):

    del env

    valid_actions = np.flatnonzero(
        observation[
            "action_mask"
        ]
    )

    return int(
        rng.choice(
            valid_actions
        )
    )


# ============================================================
# Policy 2: Uniform fidelity
#
# Divide initial budget evenly across all 8 memories.
# ============================================================

def uniform_policy(
    observation,
    env,
    rng,
):

    del rng

    per_memory_budget = (
        env.initial_budget
        / env.NUM_MEMORIES
    )

    desired_level = 0

    for level in range(
        env.NUM_LEVELS
    ):

        if (
            env.LEVEL_COSTS[
                level
            ]
            <= per_memory_budget
        ):
            desired_level = level

    action_mask = (
        observation[
            "action_mask"
        ]
    )

    while (
        desired_level > 0
        and not action_mask[
            desired_level
        ]
    ):

        desired_level -= 1

    return int(
        desired_level
    )


# ============================================================
# Policy 3: Salience threshold
#
# This is essentially the heuristic used by
# test_online_env.py.
#
# It reacts strongly to the current memory but does not
# explicitly reserve resources for unknown future memories.
# ============================================================

def salience_threshold_policy(
    observation,
    env,
    rng,
):

    del rng

    salience = float(
        observation[
            "current_salience"
        ]
    )

    if salience >= 0.80:

        desired_level = 4

    elif salience >= 0.60:

        desired_level = 3

    elif salience >= 0.35:

        desired_level = 2

    elif salience >= 0.15:

        desired_level = 1

    else:

        desired_level = 0

    action_mask = (
        observation[
            "action_mask"
        ]
    )

    while (
        desired_level > 0
        and not action_mask[
            desired_level
        ]
    ):

        desired_level -= 1

    return int(
        desired_level
    )


# ============================================================
# Policy 4: Reserve-aware salience
#
# This is still NOT RL.
#
# It introduces a crude concept of opportunity cost:
#
#     remaining budget
#     ----------------
#     remaining memories
#
# gives a fair-share budget for the current decision.
#
# Higher-salience memories may spend more than their fair
# share; lower-salience memories should spend less.
# ============================================================

def reserve_salience_policy(
    observation,
    env,
    rng,
):

    del rng

    current_index = int(
        observation[
            "current_index"
        ]
    )

    remaining_budget = float(
        observation[
            "remaining_budget"
        ]
    )

    salience = float(
        observation[
            "current_salience"
        ]
    )

    remaining_memories = (
        env.NUM_MEMORIES
        - current_index
    )

    # --------------------------------------------------------
    # At the final memory there is no future opportunity cost.
    # Spend as much as useful/possible.
    # --------------------------------------------------------

    if remaining_memories == 1:

        valid_actions = np.flatnonzero(
            observation[
                "action_mask"
            ]
        )

        return int(
            valid_actions[
                -1
            ]
        )

    # --------------------------------------------------------
    # Average available budget per remaining memory.
    # --------------------------------------------------------

    fair_share = (
        remaining_budget
        / remaining_memories
    )

    # Salience is sampled approximately from U(0.05, 1.0),
    # whose mean is 0.525.
    #
    # salience / 0.525 therefore acts as a relative
    # importance multiplier.
    importance_multiplier = (
        salience
        / 0.525
    )

    importance_multiplier = float(
        np.clip(
            importance_multiplier,
            0.25,
            2.0,
        )
    )

    spend_cap = (
        fair_share
        * importance_multiplier
    )

    action_mask = (
        observation[
            "action_mask"
        ]
    )

    valid_actions = np.flatnonzero(
        action_mask
    )

    affordable_under_cap = [
        int(action)
        for action
        in valid_actions
        if (
            env.LEVEL_COSTS[
                action
            ]
            <= spend_cap
        )
    ]

    if affordable_under_cap:

        return int(
            max(
                affordable_under_cap
            )
        )

    # Discard is always valid because cost = 0.
    return 0


# ============================================================
# Run one sequential policy
# ============================================================

def run_policy(
    policy,
    episode_seed,
    budget,
    policy_seed,
):

    env = OnlineFidelityEnv(
        budget=budget,
        seed=episode_seed,
    )

    observation = env.reset(
        seed=episode_seed,
        budget=budget,
    )

    rng = np.random.default_rng(
        policy_seed
    )

    while True:

        action = policy(
            observation=observation,
            env=env,
            rng=rng,
        )

        (
            observation,
            reward,
            done,
            info,
        ) = env.step(
            action
        )

        if done:

            break

    return {
        "reward": float(
            reward
        ),

        "total_cost": int(
            info[
                "total_cost"
            ]
        ),

        "remaining_budget": int(
            info[
                "remaining_budget"
            ]
        ),

        "levels": (
            info[
                "final_levels"
            ].copy()
        ),
    }


# ============================================================
# Statistics
# ============================================================

def mean_and_se(
    values,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(
        np.mean(
            values
        )
    )

    if len(values) <= 1:

        return (
            mean,
            0.0,
        )

    se = float(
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
        se,
    )


# ============================================================
# Main
# ============================================================

def main():

    set_seed(
        SEED
    )

    print(
        "Building complete "
        "allocation space..."
    )

    (
        all_allocations,
        all_costs,
    ) = build_allocation_space()

    print(
        "Allocation count:",
        len(
            all_allocations
        ),
    )

    methods = (
        "Random",
        "Uniform",
        "Salience",
        "Reserve Salience",
        "Clairvoyant Oracle",
    )

    rewards = {
        method: {
            budget: []
            for budget
            in BUDGETS
        }
        for method
        in methods
    }

    costs = {
        method: {
            budget: []
            for budget
            in BUDGETS
        }
        for method
        in methods
        if method
        != "Clairvoyant Oracle"
    }

    # ========================================================
    # Evaluation episodes
    # ========================================================

    for episode_index in range(
        NUM_EVAL_EPISODES
    ):

        episode_seed = (
            SEED
            + 100000
            + episode_index
        )

        # ----------------------------------------------------
        # Generate hidden episode once.
        #
        # Oracle sees the complete hidden episode.
        # Online policies do not.
        # ----------------------------------------------------

        oracle_env = (
            OnlineFidelityEnv(
                budget=max(
                    BUDGETS
                ),
                seed=episode_seed,
            )
        )

        oracle_env.reset(
            seed=episode_seed,
            budget=max(
                BUDGETS
            ),
        )

        all_rewards = (
            evaluate_all_allocations(
                env=oracle_env,
                allocations=(
                    all_allocations
                ),
            )
        )

        for budget in BUDGETS:

            # =================================================
            # Random policy
            #
            # Average several policy rollouts on the SAME
            # hidden episode.
            # =================================================

            random_episode_rewards = []
            random_episode_costs = []

            for rollout_index in range(
                RANDOM_ROLLOUTS
            ):

                result = run_policy(
                    policy=random_policy,
                    episode_seed=(
                        episode_seed
                    ),
                    budget=budget,
                    policy_seed=(
                        SEED
                        + episode_index
                        * 10000
                        + budget
                        * 10
                        + rollout_index
                    ),
                )

                random_episode_rewards.append(
                    result[
                        "reward"
                    ]
                )

                random_episode_costs.append(
                    result[
                        "total_cost"
                    ]
                )

            rewards[
                "Random"
            ][budget].append(
                float(
                    np.mean(
                        random_episode_rewards
                    )
                )
            )

            costs[
                "Random"
            ][budget].append(
                float(
                    np.mean(
                        random_episode_costs
                    )
                )
            )

            # =================================================
            # Uniform
            # =================================================

            result = run_policy(
                policy=uniform_policy,
                episode_seed=(
                    episode_seed
                ),
                budget=budget,
                policy_seed=0,
            )

            rewards[
                "Uniform"
            ][budget].append(
                result[
                    "reward"
                ]
            )

            costs[
                "Uniform"
            ][budget].append(
                result[
                    "total_cost"
                ]
            )

            # =================================================
            # Salience threshold
            # =================================================

            result = run_policy(
                policy=(
                    salience_threshold_policy
                ),
                episode_seed=(
                    episode_seed
                ),
                budget=budget,
                policy_seed=0,
            )

            rewards[
                "Salience"
            ][budget].append(
                result[
                    "reward"
                ]
            )

            costs[
                "Salience"
            ][budget].append(
                result[
                    "total_cost"
                ]
            )

            # =================================================
            # Reserve-aware salience
            # =================================================

            result = run_policy(
                policy=(
                    reserve_salience_policy
                ),
                episode_seed=(
                    episode_seed
                ),
                budget=budget,
                policy_seed=0,
            )

            rewards[
                "Reserve Salience"
            ][budget].append(
                result[
                    "reward"
                ]
            )

            costs[
                "Reserve Salience"
            ][budget].append(
                result[
                    "total_cost"
                ]
            )

            # =================================================
            # Clairvoyant oracle
            # =================================================

            oracle_reward = (
                clairvoyant_oracle_reward(
                    rewards=all_rewards,
                    costs=all_costs,
                    budget=budget,
                )
            )

            rewards[
                "Clairvoyant Oracle"
            ][budget].append(
                oracle_reward
            )

        print(
            f"Finished episode "
            f"{episode_index + 1}"
            f"/"
            f"{NUM_EVAL_EPISODES}"
        )

    # ========================================================
    # Print reward table
    # ========================================================

    print()
    print(
        "=" * 112
    )

    print(
        "ONLINE POLICY REWARD VS MEMORY BUDGET"
    )

    print(
        "=" * 112
    )

    print(
        f"{'Budget':>8} "
        f"{'Random':>12} "
        f"{'Uniform':>12} "
        f"{'Salience':>12} "
        f"{'Reserve':>12} "
        f"{'Oracle':>12} "
        f"{'ReserveGap':>12}"
    )

    print(
        "-" * 112
    )

    output_rows = []

    for budget in BUDGETS:

        summary = {}

        for method in methods:

            mean, se = (
                mean_and_se(
                    rewards[
                        method
                    ][budget]
                )
            )

            summary[
                method
            ] = {
                "mean": mean,
                "se": se,
            }

        reserve_gap = (
            summary[
                "Clairvoyant Oracle"
            ][
                "mean"
            ]
            -
            summary[
                "Reserve Salience"
            ][
                "mean"
            ]
        )

        print(
            f"{budget:8d} "
            f"{summary['Random']['mean']:12.4f} "
            f"{summary['Uniform']['mean']:12.4f} "
            f"{summary['Salience']['mean']:12.4f} "
            f"{summary['Reserve Salience']['mean']:12.4f} "
            f"{summary['Clairvoyant Oracle']['mean']:12.4f} "
            f"{reserve_gap:12.4f}"
        )

        row = {
            "budget": budget,
            "random_mean": (
                summary[
                    "Random"
                ][
                    "mean"
                ]
            ),
            "random_se": (
                summary[
                    "Random"
                ][
                    "se"
                ]
            ),
            "uniform_mean": (
                summary[
                    "Uniform"
                ][
                    "mean"
                ]
            ),
            "uniform_se": (
                summary[
                    "Uniform"
                ][
                    "se"
                ]
            ),
            "salience_mean": (
                summary[
                    "Salience"
                ][
                    "mean"
                ]
            ),
            "salience_se": (
                summary[
                    "Salience"
                ][
                    "se"
                ]
            ),
            "reserve_salience_mean": (
                summary[
                    "Reserve Salience"
                ][
                    "mean"
                ]
            ),
            "reserve_salience_se": (
                summary[
                    "Reserve Salience"
                ][
                    "se"
                ]
            ),
            "oracle_mean": (
                summary[
                    "Clairvoyant Oracle"
                ][
                    "mean"
                ]
            ),
            "oracle_se": (
                summary[
                    "Clairvoyant Oracle"
                ][
                    "se"
                ]
            ),
            "reserve_oracle_gap": (
                reserve_gap
            ),
        }

        output_rows.append(
            row
        )

    # ========================================================
    # Print resource usage
    # ========================================================

    print()
    print(
        "=" * 90
    )

    print(
        "MEAN RESOURCE USAGE"
    )

    print(
        "=" * 90
    )

    print(
        f"{'Budget':>8} "
        f"{'Random':>12} "
        f"{'Uniform':>12} "
        f"{'Salience':>12} "
        f"{'Reserve':>12}"
    )

    print(
        "-" * 90
    )

    for budget in BUDGETS:

        values = {}

        for method in (
            "Random",
            "Uniform",
            "Salience",
            "Reserve Salience",
        ):

            values[
                method
            ] = float(
                np.mean(
                    costs[
                        method
                    ][budget]
                )
            )

        print(
            f"{budget:8d} "
            f"{values['Random']:12.1f} "
            f"{values['Uniform']:12.1f} "
            f"{values['Salience']:12.1f} "
            f"{values['Reserve Salience']:12.1f}"
        )

    # ========================================================
    # Save CSV
    # ========================================================

    csv_path = (
        RESULTS_DIR
        / "online_policy_curve.csv"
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
                output_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            output_rows
        )

    # ========================================================
    # Plot
    # ========================================================

    plt.figure(
        figsize=(
            9,
            6,
        )
    )

    for method in methods:

        means = []
        ses = []

        for budget in BUDGETS:

            mean, se = (
                mean_and_se(
                    rewards[
                        method
                    ][budget]
                )
            )

            means.append(
                mean
            )

            ses.append(
                se
            )

        means = np.asarray(
            means
        )

        ses = np.asarray(
            ses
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
            * ses,
            means
            + 1.96
            * ses,
            alpha=0.10,
        )

    plt.xlabel(
        "Memory Budget"
    )

    plt.ylabel(
        "Terminal Task Reward"
    )

    plt.title(
        "Online Multimodal Memory Fidelity Allocation"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    figure_path = (
        RESULTS_DIR
        / "online_policy_curve.png"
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