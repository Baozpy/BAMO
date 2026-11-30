import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bamo.envs.online_fidelity_env import OnlineFidelityEnv


# ============================================================
# Configuration
# ============================================================

BASE_SEED = 20261013

BUDGETS = np.asarray(
    [128, 192, 256, 320, 384, 448, 512, 576],
    dtype=np.int64,
)

EPISODES = {
    "train": 4000,
    "val": 800,
    "test": 800,
}

# Finite horizon with only terminal task reward.
# We intentionally start with gamma = 1.
GAMMA = 1.0

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Simple policies
# ============================================================

def salience_action(observation):

    salience = float(
        observation["current_salience"]
    )

    if salience >= 0.80:
        desired = 4

    elif salience >= 0.60:
        desired = 3

    elif salience >= 0.35:
        desired = 2

    elif salience >= 0.15:
        desired = 1

    else:
        desired = 0

    mask = observation["action_mask"]

    while (
        desired > 0
        and not mask[desired]
    ):
        desired -= 1

    return int(desired)


def reserve_action(
    observation,
    env,
):

    current_index = int(
        observation["current_index"]
    )

    remaining_budget = float(
        observation["remaining_budget"]
    )

    salience = float(
        observation["current_salience"]
    )

    remaining_memories = (
        env.NUM_MEMORIES
        - current_index
    )

    mask = observation["action_mask"]

    valid_actions = np.flatnonzero(mask)

    if remaining_memories == 1:
        return int(valid_actions[-1])

    fair_share = (
        remaining_budget
        / remaining_memories
    )

    multiplier = np.clip(
        salience / 0.525,
        0.25,
        2.0,
    )

    spend_cap = (
        fair_share
        * multiplier
    )

    affordable = [
        int(action)
        for action in valid_actions
        if (
            env.LEVEL_COSTS[action]
            <= spend_cap
        )
    ]

    if affordable:
        return max(affordable)

    return 0


# ============================================================
# Stochastic behavior policy
# ============================================================

def behavior_action(
    observation,
    env,
    rng,
):

    """
    Exploration mixture.

    35% random:
        broad action coverage

    30% salience:
        reactive heuristic

    35% reserve:
        stronger planning heuristic
    """

    p = rng.random()

    if p < 0.35:

        valid_actions = np.flatnonzero(
            observation["action_mask"]
        )

        action = int(
            rng.choice(valid_actions)
        )

        source = 0

    elif p < 0.65:

        action = salience_action(
            observation
        )

        source = 1

    else:

        action = reserve_action(
            observation,
            env,
        )

        source = 2

    return action, source


# ============================================================
# Observation storage
# ============================================================

def append_observation(
    storage,
    observation,
):

    storage[
        "memory_embeddings"
    ].append(
        observation[
            "memory_embeddings"
        ].copy()
    )

    storage[
        "memory_salience"
    ].append(
        observation[
            "memory_salience"
        ].copy()
    )

    storage[
        "memory_levels"
    ].append(
        observation[
            "memory_levels"
        ].copy()
    )

    storage[
        "arrived_mask"
    ].append(
        observation[
            "arrived_mask"
        ].copy()
    )

    storage[
        "committed_mask"
    ].append(
        observation[
            "committed_mask"
        ].copy()
    )

    storage[
        "current_embedding"
    ].append(
        observation[
            "current_embedding"
        ].copy()
    )

    storage[
        "current_salience"
    ].append(
        float(
            observation[
                "current_salience"
            ]
        )
    )

    storage[
        "time_index"
    ].append(
        int(
            observation[
                "time_index"
            ]
        )
    )

    storage[
        "initial_budget"
    ].append(
        float(
            observation[
                "initial_budget"
            ]
        )
    )

    storage[
        "remaining_budget"
    ].append(
        float(
            observation[
                "remaining_budget"
            ]
        )
    )

    storage[
        "budget_fraction"
    ].append(
        float(
            observation[
                "budget_fraction"
            ]
        )
    )

    storage[
        "action_mask"
    ].append(
        observation[
            "action_mask"
        ].copy()
    )


# ============================================================
# Collect split
# ============================================================

def collect_split(
    split,
    num_episodes,
    split_seed,
):

    rng = np.random.default_rng(
        split_seed
    )

    storage = {
        "memory_embeddings": [],
        "memory_salience": [],
        "memory_levels": [],
        "arrived_mask": [],
        "committed_mask": [],
        "current_embedding": [],
        "current_salience": [],
        "time_index": [],
        "initial_budget": [],
        "remaining_budget": [],
        "budget_fraction": [],
        "action_mask": [],
        "action": [],
        "action_cost": [],
        "behavior_source": [],
        "episode_id": [],
        "terminal_reward": [],
        "return_to_go": [],
        "cost_to_go": [],
    }

    action_counts = np.zeros(
        OnlineFidelityEnv.NUM_LEVELS,
        dtype=np.int64,
    )

    reward_values = []

    global_step = 0

    for episode_id in range(
        num_episodes
    ):

        episode_seed = (
            split_seed
            + 100000
            + episode_id
        )

        budget = int(
            rng.choice(BUDGETS)
        )

        env = OnlineFidelityEnv(
            budget=budget,
            seed=episode_seed,
        )

        observation = env.reset(
            seed=episode_seed,
            budget=budget,
        )

        trajectory_indices = []
        trajectory_costs = []

        while True:

            index = global_step

            append_observation(
                storage,
                observation,
            )

            action, source = (
                behavior_action(
                    observation,
                    env,
                    rng,
                )
            )

            action_cost = int(
                env.LEVEL_COSTS[
                    action
                ]
            )

            storage[
                "action"
            ].append(
                action
            )

            storage[
                "action_cost"
            ].append(
                action_cost
            )

            storage[
                "behavior_source"
            ].append(
                source
            )

            storage[
                "episode_id"
            ].append(
                episode_id
            )

            # Filled after the terminal reward
            # becomes known.
            storage[
                "terminal_reward"
            ].append(
                np.nan
            )

            storage[
                "return_to_go"
            ].append(
                np.nan
            )

            storage[
                "cost_to_go"
            ].append(
                np.nan
            )

            action_counts[action] += 1

            trajectory_indices.append(
                index
            )

            trajectory_costs.append(
                action_cost
            )

            (
                observation,
                reward,
                done,
                info,
            ) = env.step(action)

            global_step += 1

            if done:
                break

        reward_values.append(
            reward
        )

        # ----------------------------------------------------
        # Monte-Carlo return.
        #
        # Because gamma = 1 and intermediate rewards are zero:
        #
        # G_t = terminal_reward
        #
        # for every t in this episode.
        # ----------------------------------------------------

        horizon = len(
            trajectory_indices
        )

        for local_t, index in enumerate(
            trajectory_indices
        ):

            discount = (
                GAMMA
                ** (
                    horizon
                    - 1
                    - local_t
                )
            )

            storage[
                "terminal_reward"
            ][index] = reward

            storage[
                "return_to_go"
            ][index] = (
                discount
                * reward
            )

            storage[
                "cost_to_go"
            ][index] = float(
                np.sum(
                    trajectory_costs[
                        local_t:
                    ]
                )
            )

        if (
            episode_id + 1
        ) % 500 == 0:

            print(
                f"{split}: "
                f"{episode_id + 1}"
                f"/{num_episodes}"
            )

    arrays = {
        key: np.asarray(value)
        for key, value
        in storage.items()
    }

    output_path = (
        DATA_DIR
        / f"online_{split}.npz"
    )

    np.savez_compressed(
        output_path,
        **arrays,
    )

    print()
    print(
        f"{split.upper()} SUMMARY"
    )

    print(
        "-" * 60
    )

    print(
        "Episodes:",
        num_episodes,
    )

    print(
        "Transitions:",
        len(
            arrays["action"]
        ),
    )

    print(
        "Mean terminal reward:",
        f"{np.mean(reward_values):.4f}",
    )

    print(
        "Std terminal reward:",
        f"{np.std(reward_values):.4f}",
    )

    print(
        "Action counts:",
        action_counts.tolist(),
    )

    print(
        "Action frequencies:",
        np.round(
            action_counts
            / action_counts.sum(),
            4,
        ).tolist(),
    )

    print(
        "Saved:",
        output_path,
    )

    return arrays


# ============================================================
# Main
# ============================================================

def main():

    for split_index, (
        split,
        num_episodes,
    ) in enumerate(
        EPISODES.items()
    ):

        split_seed = (
            BASE_SEED
            + split_index
            * 10_000_000
        )

        collect_split(
            split=split,
            num_episodes=(
                num_episodes
            ),
            split_seed=(
                split_seed
            ),
        )


if __name__ == "__main__":
    main()