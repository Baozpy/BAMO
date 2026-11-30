import copy
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bamo.envs.online_fidelity_env import OnlineFidelityEnv

from build_online_trajectory_dataset import behavior_action

from evaluate_online_policies import reserve_salience_policy


# ============================================================
# Configuration
# ============================================================

BUDGETS = (
    128, 192, 256, 320,
    384, 448, 512, 576,
)

EPISODES = {
    "train": 4000,
    "val": 800,
    "test": 800,
}

SPLIT_SEEDS = {
    "train": 120_000_000,
    "val": 130_000_000,
    "test": 140_000_000,
}

NUM_QUERY_ROLLOUTS = 32

NUM_LEVELS = OnlineFidelityEnv.NUM_LEVELS

NUM_MEMORIES = OnlineFidelityEnv.NUM_MEMORIES

DATA_DIR = ROOT / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Clone dynamic environment state
# ============================================================

def clone_environment(env):

    branch = copy.copy(env)

    # Fidelity decisions are mutable.
    branch.levels = env.levels.copy()

    # Embeddings, salience, and queries are shared
    # as read-only episode information.

    return branch


# ============================================================
# Shared future-query samples
# ============================================================

def build_future_query_bank(
    env,
    seed,
):

    rng = np.random.default_rng(seed)

    requirements = []
    normalized_weights = []

    for _ in range(NUM_QUERY_ROLLOUTS):

        queries = env._sample_hidden_queries(
            rng=rng,
            embeddings=env.embeddings,
            salience=env.salience,
        )

        total_weight = sum(
            query.weight
            for query in queries
        )

        for query in queries:

            required = np.zeros(
                NUM_MEMORIES,
                dtype=np.int64,
            )

            for memory_index, level in zip(
                query.memory_indices,
                query.required_levels,
            ):

                required[memory_index] = level

            requirements.append(required)

            normalized_weights.append(
                query.weight
                / total_weight
                / NUM_QUERY_ROLLOUTS
            )

    requirements = np.asarray(
        requirements,
        dtype=np.int64,
    )

    normalized_weights = np.asarray(
        normalized_weights,
        dtype=np.float64,
    )

    assert np.isclose(
        normalized_weights.sum(),
        1.0,
    )

    return (
        requirements,
        normalized_weights,
    )


# ============================================================
# Expected terminal reward
# ============================================================

def expected_terminal_reward(
    final_levels,
    requirements,
    normalized_weights,
):

    final_levels = np.asarray(
        final_levels,
        dtype=np.int64,
    )

    answered = np.all(
        final_levels[None, :]
        >= requirements,
        axis=1,
    )

    reward = np.dot(
        answered.astype(np.float64),
        normalized_weights,
    )

    return float(reward)


# ============================================================
# Execute one counterfactual action
# ============================================================

def evaluate_counterfactual_action(
    env,
    action,
    requirements,
    normalized_weights,
):

    branch = clone_environment(env)

    original_prefix = (
        env.levels[:env.t].copy()
    )

    observation, _, done, info = (
        branch.step(int(action))
    )

    # Continue with the same reference policy.
    while not done:

        next_action = reserve_salience_policy(
            observation=observation,
            env=branch,
            rng=None,
        )

        observation, _, done, info = (
            branch.step(next_action)
        )

    final_levels = info["final_levels"]

    # Previous decisions must remain unchanged.
    assert np.array_equal(
        final_levels[:env.t],
        original_prefix,
    )

    assert final_levels[env.t] == action

    assert (
        info["total_cost"]
        <= env.initial_budget
    )

    reward = expected_terminal_reward(
        final_levels=final_levels,
        requirements=requirements,
        normalized_weights=normalized_weights,
    )

    return reward


# ============================================================
# Evaluate all feasible actions
# ============================================================

def build_q_targets(
    env,
    observation,
    requirements,
    normalized_weights,
):

    valid_actions = np.flatnonzero(
        observation["action_mask"]
    )

    q_targets = np.full(
        NUM_LEVELS,
        np.nan,
        dtype=np.float32,
    )

    original_levels = env.levels.copy()
    original_budget = env.remaining_budget
    original_time = env.t

    for action in valid_actions:

        q_targets[action] = (
            evaluate_counterfactual_action(
                env=env,
                action=action,
                requirements=requirements,
                normalized_weights=normalized_weights,
            )
        )

    # Counterfactual evaluation must not mutate
    # the original environment.
    assert np.array_equal(
        env.levels,
        original_levels,
    )

    assert (
        env.remaining_budget
        == original_budget
    )

    assert env.t == original_time

    assert np.all(
        np.isfinite(
            q_targets[valid_actions]
        )
    )

    return q_targets


# ============================================================
# Dataset collection
# ============================================================

def collect_split(
    split,
    num_episodes,
    base_seed,
):

    rng = np.random.default_rng(
        base_seed + 900_000
    )

    storage = {}

    for episode_id in range(num_episodes):

        episode_seed = (
            base_seed + episode_id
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

        (
            requirements,
            normalized_weights,
        ) = build_future_query_bank(
            env=env,
            seed=episode_seed + 1_000_000,
        )

        while True:

            q_targets = build_q_targets(
                env=env,
                observation=observation,
                requirements=requirements,
                normalized_weights=normalized_weights,
            )

            # Store observable information only.
            for key, value in observation.items():

                storage.setdefault(
                    key, []
                ).append(
                    np.asarray(value).copy()
                )

            storage.setdefault(
                "q_targets", []
            ).append(q_targets)

            storage.setdefault(
                "episode_id", []
            ).append(episode_id)

            storage.setdefault(
                "episode_seed", []
            ).append(episode_seed)

            # The original trajectory explores states
            # using the existing behavior policy.
            action, source = behavior_action(
                observation=observation,
                env=env,
                rng=rng,
            )

            storage.setdefault(
                "behavior_action", []
            ).append(action)

            storage.setdefault(
                "behavior_source", []
            ).append(source)

            (
                observation,
                reward,
                done,
                info,
            ) = env.step(action)

            if done:
                break

        if (episode_id + 1) % 250 == 0:

            print(
                f"{split}: "
                f"{episode_id + 1}"
                f"/{num_episodes}",
                flush=True,
            )

    arrays = {
        key: np.asarray(value)
        for key, value in storage.items()
    }

    output_path = (
        DATA_DIR
        / f"counterfactual_q_{split}.npz"
    )

    np.savez_compressed(
        output_path,
        **arrays,
    )

    summarize(
        split,
        arrays,
    )

    print("Saved:", output_path)

    return arrays


# ============================================================
# Dataset diagnostics
# ============================================================

def summarize(split, data):

    q_targets = data["q_targets"]

    action_mask = data[
        "action_mask"
    ].astype(bool)

    valid_q = q_targets[action_mask]

    masked_q = np.where(
        action_mask,
        q_targets,
        -np.inf,
    )

    best_actions = np.argmax(
        masked_q,
        axis=1,
    )

    best_counts = np.bincount(
        best_actions,
        minlength=NUM_LEVELS,
    )

    valid_counts = action_mask.sum(
        axis=0
    )

    gaps = []
    spreads = []

    for values, mask in zip(
        q_targets,
        action_mask,
    ):

        valid = values[mask]

        if len(valid) >= 2:

            ordered = np.sort(valid)

            gaps.append(
                ordered[-1]
                - ordered[-2]
            )

            spreads.append(
                ordered[-1]
                - ordered[0]
            )

    best_when_feasible = np.divide(
        best_counts,
        valid_counts,
        out=np.zeros(
            NUM_LEVELS,
            dtype=np.float64,
        ),
        where=valid_counts > 0,
    )

    print()
    print(f"{split.upper()} SUMMARY")
    print("-" * 70)

    print(
        "Prefix states:",
        len(q_targets),
    )

    print(
        "Valid state-action pairs:",
        len(valid_q),
    )

    print(
        "Mean Q target:",
        f"{np.mean(valid_q):.4f}",
    )

    print(
        "Std Q target:",
        f"{np.std(valid_q):.4f}",
    )

    print(
        "Mean best-vs-second gap:",
        f"{np.mean(gaps):.6f}",
    )

    print(
        "Mean best-vs-worst spread:",
        f"{np.mean(spreads):.6f}",
    )

    print(
        "Valid action counts:",
        valid_counts.tolist(),
    )

    print(
        "Best action counts:",
        best_counts.tolist(),
    )

    print(
        "Best action frequencies:",
        np.round(
            best_counts / len(q_targets),
            4,
        ).tolist(),
    )

    print(
        "Best rate when feasible:",
        np.round(
            best_when_feasible,
            4,
        ).tolist(),
    )

    print()
    print("BEST ACTION FREQUENCY BY BUDGET")

    for budget in BUDGETS:

        mask = (
            data["initial_budget"]
            == budget
        )

        counts = np.bincount(
            best_actions[mask],
            minlength=NUM_LEVELS,
        )

        frequencies = (
            counts
            / max(counts.sum(), 1)
        )

        print(
            f"Budget {budget:3d}: "
            f"{np.round(frequencies, 4).tolist()}"
        )


# ============================================================
# Main
# ============================================================

def main():

    for split, num_episodes in EPISODES.items():

        collect_split(
            split=split,
            num_episodes=num_episodes,
            base_seed=SPLIT_SEEDS[split],
        )


if __name__ == "__main__":
    main()