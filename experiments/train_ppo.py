import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bamo.envs.online_fidelity_env import OnlineFidelityEnv
from bamo.models.actor_critic import MemoryActorCritic
from bamo.rl.gae import compute_gae

from train_prefix_critic import (
    build_token_features,
    build_global_features,
)

from evaluate_online_policies import (
    run_policy,
    reserve_salience_policy,
)


# ============================================================
# Configuration
# ============================================================

SEED = 2026

TRAIN_BASE_SEED = 100_000_000
VAL_BASE_SEED = 110_000_000
EVAL_BASE_SEED = 90_000_000

BUDGETS = (
    128, 192, 256, 320,
    384, 448, 512, 576,
)

NUM_ENVS = 64
HORIZON = OnlineFidelityEnv.NUM_MEMORIES

NUM_UPDATES = 150
PPO_EPOCHS = 4
MINIBATCH_SIZE = 128

LEARNING_RATE = 3e-4

GAMMA = 1.0
GAE_LAMBDA = 0.95

CLIP_COEF = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01

MAX_GRAD_NORM = 0.5

VAL_EVERY = 10
VAL_EPISODES_PER_BUDGET = 32

NUM_EVAL_EPISODES = 200

WARM_START = True

RESULTS_DIR = ROOT / "results" / "ppo"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CRITIC_CHECKPOINT = (
    ROOT
    / "results"
    / "prefix_critic"
    / "prefix_value_critic.pt"
)

BEST_CHECKPOINT = (
    RESULTS_DIR
    / "ppo_actor_critic.pt"
)


# ============================================================
# Reproducibility and device
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# Observation batching
# ============================================================

def batch_observations(observations, device):

    data = {
        key: np.stack([
            np.asarray(obs[key])
            for obs in observations
        ])
        for key in observations[0]
    }

    return {
        "tokens": torch.as_tensor(
            build_token_features(data),
            dtype=torch.float32,
            device=device,
        ),

        "visible_mask": torch.as_tensor(
            data["arrived_mask"],
            dtype=torch.bool,
            device=device,
        ),

        "current_index": torch.as_tensor(
            data["time_index"],
            dtype=torch.long,
            device=device,
        ),

        "global_features": torch.as_tensor(
            build_global_features(data),
            dtype=torch.float32,
            device=device,
        ),

        "action_mask": torch.as_tensor(
            data["action_mask"],
            dtype=torch.bool,
            device=device,
        ),
    }


# ============================================================
# Initialize model
# ============================================================

def initialize_model(device):

    model = MemoryActorCritic()

    if WARM_START:

        if not CRITIC_CHECKPOINT.exists():
            raise FileNotFoundError(
                CRITIC_CHECKPOINT
            )

        state_dict = torch.load(
            CRITIC_CHECKPOINT,
            map_location="cpu",
        )

        model.critic.load_state_dict(
            state_dict
        )

        print("Loaded pretrained value critic.")

    return model.to(device)


# ============================================================
# Collect on-policy rollouts
# ============================================================

@torch.no_grad()
def collect_rollout(
    model,
    update,
    device,
    rng,
):

    model.eval()

    # Stratified budget sampling.
    budgets = np.tile(
        np.asarray(BUDGETS),
        NUM_ENVS // len(BUDGETS),
    )

    rng.shuffle(budgets)

    envs = []
    observations = []

    for i, budget in enumerate(budgets):

        seed = (
            TRAIN_BASE_SEED
            + update * NUM_ENVS
            + i
        )

        env = OnlineFidelityEnv(
            budget=int(budget),
            seed=seed,
        )

        observation = env.reset(
            seed=seed,
            budget=int(budget),
        )

        envs.append(env)
        observations.append(observation)

    storage = {
        "tokens": [],
        "visible_mask": [],
        "current_index": [],
        "global_features": [],
        "action_mask": [],
        "actions": [],
        "log_probs": [],
        "values": [],
        "rewards": [],
        "dones": [],
    }

    terminal_rewards = []
    terminal_costs = []

    action_counts = np.zeros(
        OnlineFidelityEnv.NUM_LEVELS,
        dtype=np.int64,
    )

    for t in range(HORIZON):

        batch = batch_observations(
            observations,
            device,
        )

        for key, value in batch.items():
            storage[key].append(value)

        (
            actions,
            log_probs,
            entropy,
            values,
        ) = model.get_action_and_value(
            **batch
        )

        storage["actions"].append(actions)
        storage["log_probs"].append(log_probs)
        storage["values"].append(values)

        actions_np = actions.cpu().numpy()

        next_observations = []
        rewards = []
        dones = []

        for env, action in zip(
            envs,
            actions_np,
        ):

            action = int(action)

            action_counts[action] += 1

            observation, reward, done, info = (
                env.step(action)
            )

            next_observations.append(
                observation
            )

            rewards.append(reward)
            dones.append(done)

            if done:

                assert (
                    info["total_cost"]
                    <= env.initial_budget
                )

                terminal_rewards.append(reward)

                terminal_costs.append(
                    info["total_cost"]
                )

        storage["rewards"].append(
            torch.tensor(
                rewards,
                dtype=torch.float32,
                device=device,
            )
        )

        storage["dones"].append(
            torch.tensor(
                dones,
                dtype=torch.bool,
                device=device,
            )
        )

        observations = next_observations

    storage = {
        key: torch.stack(value)
        for key, value in storage.items()
    }

    assert storage["dones"][-1].all()

    last_value = torch.zeros(
        NUM_ENVS,
        device=device,
    )

    advantages, returns = compute_gae(
        rewards=storage["rewards"],
        values=storage["values"],
        dones=storage["dones"],
        last_value=last_value,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
    )

    storage["advantages"] = advantages
    storage["returns"] = returns

    # Flatten [T, N, ...] to [T*N, ...].
    flat_batch = {
        key: value.reshape(
            HORIZON * NUM_ENVS,
            *value.shape[2:],
        )
        for key, value in storage.items()
    }

    stats = {
        "rollout_reward": float(
            np.mean(terminal_rewards)
        ),

        "rollout_cost": float(
            np.mean(terminal_costs)
        ),

        "action_frequencies": (
            action_counts
            / action_counts.sum()
        ),
    }

    return flat_batch, stats


# ============================================================
# PPO optimization
# ============================================================

def ppo_update(
    model,
    optimizer,
    batch,
    device,
):

    model.train()

    advantages = batch["advantages"]

    advantages = (
        advantages - advantages.mean()
    ) / (
        advantages.std(unbiased=False)
        + 1e-8
    )

    num_samples = len(
        batch["actions"]
    )

    policy_losses = []
    value_losses = []
    entropy_values = []
    kl_values = []
    clip_fractions = []

    for _ in range(PPO_EPOCHS):

        indices = torch.randperm(
            num_samples,
            device=device,
        )

        for start in range(
            0,
            num_samples,
            MINIBATCH_SIZE,
        ):

            mb = indices[
                start:
                start + MINIBATCH_SIZE
            ]

            (
                _,
                new_log_prob,
                entropy,
                new_value,
            ) = model.get_action_and_value(
                tokens=batch["tokens"][mb],
                visible_mask=(
                    batch["visible_mask"][mb]
                ),
                current_index=(
                    batch["current_index"][mb]
                ),
                global_features=(
                    batch["global_features"][mb]
                ),
                action_mask=(
                    batch["action_mask"][mb]
                ),
                action=batch["actions"][mb],
            )

            old_log_prob = (
                batch["log_probs"][mb]
            )

            log_ratio = (
                new_log_prob
                - old_log_prob
            )

            ratio = log_ratio.exp()

            mb_advantage = advantages[mb]

            unclipped = (
                ratio * mb_advantage
            )

            clipped = (
                torch.clamp(
                    ratio,
                    1.0 - CLIP_COEF,
                    1.0 + CLIP_COEF,
                )
                * mb_advantage
            )

            policy_loss = (
                -torch.minimum(
                    unclipped,
                    clipped,
                ).mean()
            )

            value_loss = F.mse_loss(
                new_value,
                batch["returns"][mb],
            )

            entropy_loss = entropy.mean()

            loss = (
                policy_loss
                + VALUE_COEF * value_loss
                - ENTROPY_COEF * entropy_loss
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite PPO loss."
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            optimizer.step()

            with torch.no_grad():

                approximate_kl = (
                    (ratio - 1.0)
                    - log_ratio
                ).mean()

                clip_fraction = (
                    (ratio - 1.0).abs()
                    > CLIP_COEF
                ).float().mean()

            policy_losses.append(
                policy_loss.item()
            )

            value_losses.append(
                value_loss.item()
            )

            entropy_values.append(
                entropy_loss.item()
            )

            kl_values.append(
                approximate_kl.item()
            )

            clip_fractions.append(
                clip_fraction.item()
            )

    return {
        "policy_loss": float(
            np.mean(policy_losses)
        ),

        "value_loss": float(
            np.mean(value_losses)
        ),

        "entropy": float(
            np.mean(entropy_values)
        ),

        "approx_kl": float(
            np.mean(kl_values)
        ),

        "clip_fraction": float(
            np.mean(clip_fractions)
        ),
    }


# ============================================================
# Batched deterministic evaluation
# ============================================================

@torch.no_grad()
def evaluate_budget(
    model,
    budget,
    seeds,
    device,
):

    model.eval()

    envs = [
        OnlineFidelityEnv(
            budget=budget,
            seed=seed,
        )
        for seed in seeds
    ]

    observations = [
        env.reset(
            seed=seed,
            budget=budget,
        )
        for env, seed in zip(
            envs,
            seeds,
        )
    ]

    final_rewards = []
    final_costs = []

    action_counts = np.zeros(
        OnlineFidelityEnv.NUM_LEVELS,
        dtype=np.int64,
    )

    for _ in range(HORIZON):

        batch = batch_observations(
            observations,
            device,
        )

        actions, _, _, _ = (
            model.get_action_and_value(
                **batch,
                deterministic=True,
            )
        )

        next_observations = []

        for env, action in zip(
            envs,
            actions.cpu().numpy(),
        ):

            action = int(action)

            action_counts[action] += 1

            obs, reward, done, info = (
                env.step(action)
            )

            next_observations.append(obs)

            if done:

                assert (
                    info["total_cost"]
                    <= budget
                )

                final_rewards.append(reward)

                final_costs.append(
                    info["total_cost"]
                )

        observations = next_observations

    return {
        "rewards": np.asarray(
            final_rewards
        ),

        "costs": np.asarray(
            final_costs
        ),

        "frequencies": (
            action_counts
            / action_counts.sum()
        ),
    }


# ============================================================
# Validation
# ============================================================

def validate(model, device):

    seeds = list(
        range(
            VAL_BASE_SEED,
            VAL_BASE_SEED
            + VAL_EPISODES_PER_BUDGET,
        )
    )

    means = []

    for budget in BUDGETS:

        result = evaluate_budget(
            model=model,
            budget=budget,
            seeds=seeds,
            device=device,
        )

        means.append(
            result["rewards"].mean()
        )

    return float(np.mean(means))


# ============================================================
# CSV output
# ============================================================

def save_csv(path, rows):

    with open(
        path,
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


# ============================================================
# Final evaluation
# ============================================================

def final_evaluation(
    model,
    device,
):

    seeds = list(
        range(
            EVAL_BASE_SEED,
            EVAL_BASE_SEED
            + NUM_EVAL_EPISODES,
        )
    )

    rows = []
    raw_rows = []

    print()
    print("=" * 100)
    print("PPO VS RESERVE SALIENCE")
    print("=" * 100)

    print(
        f"{'Budget':>8}"
        f"{'Reserve':>12}"
        f"{'PPO':>12}"
        f"{'Delta':>12}"
        f"{'CI Lower':>12}"
        f"{'CI Upper':>12}"
        f"{'PPO Cost':>12}"
    )

    for budget in BUDGETS:

        ppo = evaluate_budget(
            model=model,
            budget=budget,
            seeds=seeds,
            device=device,
        )

        baseline_results = [
            run_policy(
                policy=reserve_salience_policy,
                episode_seed=seed,
                budget=budget,
                policy_seed=SEED,
            )
            for seed in seeds
        ]

        baseline_rewards = np.asarray([
            result["reward"]
            for result in baseline_results
        ])

        baseline_costs = np.asarray([
            result["total_cost"]
            for result in baseline_results
        ])

        differences = (
            ppo["rewards"]
            - baseline_rewards
        )

        delta = float(
            differences.mean()
        )

        se = float(
            differences.std(ddof=1)
            / np.sqrt(len(differences))
        )

        row = {
            "budget": budget,

            "reserve_mean": float(
                baseline_rewards.mean()
            ),

            "ppo_mean": float(
                ppo["rewards"].mean()
            ),

            "ppo_se": float(
                ppo["rewards"].std(ddof=1)
                / np.sqrt(len(seeds))
            ),

            "delta": delta,

            "ci_lower": delta - 1.96 * se,

            "ci_upper": delta + 1.96 * se,

            "reserve_mean_cost": float(
                baseline_costs.mean()
            ),

            "ppo_mean_cost": float(
                ppo["costs"].mean()
            ),

            "win_rate": float(
                np.mean(differences > 1e-9)
            ),

            "loss_rate": float(
                np.mean(differences < -1e-9)
            ),
        }

        for i, frequency in enumerate(
            ppo["frequencies"]
        ):

            row[f"action_{i}_frequency"] = (
                float(frequency)
            )

        rows.append(row)

        print(
            f"{budget:8d}"
            f"{row['reserve_mean']:12.4f}"
            f"{row['ppo_mean']:12.4f}"
            f"{delta:12.4f}"
            f"{row['ci_lower']:12.4f}"
            f"{row['ci_upper']:12.4f}"
            f"{row['ppo_mean_cost']:12.1f}"
        )

        for i, seed in enumerate(seeds):

            raw_rows.append({
                "episode_seed": seed,
                "budget": budget,
                "ppo_reward": float(
                    ppo["rewards"][i]
                ),
                "reserve_reward": float(
                    baseline_rewards[i]
                ),
                "ppo_cost": int(
                    ppo["costs"][i]
                ),
                "reserve_cost": int(
                    baseline_costs[i]
                ),
            })

    print()
    print("PPO ACTION DISTRIBUTION")

    for row in rows:

        frequencies = [
            round(
                row[f"action_{i}_frequency"],
                4,
            )
            for i in range(
                OnlineFidelityEnv.NUM_LEVELS
            )
        ]

        print(
            f"Budget {row['budget']}: "
            f"{frequencies}"
        )

    save_csv(
        RESULTS_DIR / "ppo_budget_curve.csv",
        rows,
    )

    save_csv(
        RESULTS_DIR / "ppo_eval_episodes.csv",
        raw_rows,
    )

    plt.figure(figsize=(9, 6))

    for key, label in (
        ("reserve_mean", "Reserve Salience"),
        ("ppo_mean", "PPO"),
    ):

        plt.plot(
            BUDGETS,
            [row[key] for row in rows],
            marker="o",
            label=label,
        )

    plt.xlabel("Memory Budget")
    plt.ylabel("Terminal Task Reward")
    plt.title("PPO-Based Online Memory Allocation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "ppo_budget_curve.png",
        dpi=200,
    )

    plt.close()


# ============================================================
# Main
# ============================================================

def main():

    set_seed(SEED)

    device = get_device()

    rng = np.random.default_rng(SEED)

    print("Device:", device)

    model = initialize_model(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    history = []

    initial_validation = validate(
        model,
        device,
    )

    best_validation = initial_validation

    torch.save(
        model.state_dict(),
        BEST_CHECKPOINT,
    )

    print(
        f"Initial validation reward: "
        f"{initial_validation:.4f}"
    )

    print(
        f"Transitions per update: "
        f"{NUM_ENVS * HORIZON}"
    )

    for update in range(
        1,
        NUM_UPDATES + 1,
    ):

        batch, rollout_stats = (
            collect_rollout(
                model=model,
                update=update,
                device=device,
                rng=rng,
            )
        )

        train_stats = ppo_update(
            model=model,
            optimizer=optimizer,
            batch=batch,
            device=device,
        )

        row = {
            "update": update,

            "rollout_reward": (
                rollout_stats["rollout_reward"]
            ),

            "rollout_cost": (
                rollout_stats["rollout_cost"]
            ),

            **train_stats,

            "validation_reward": np.nan,
        }

        for i, frequency in enumerate(
            rollout_stats["action_frequencies"]
        ):

            row[f"action_{i}_frequency"] = (
                float(frequency)
            )

        print(
            f"Update {update:03d}"
            f" | reward="
            f"{row['rollout_reward']:.4f}"
            f" | policy_loss="
            f"{row['policy_loss']:.4f}"
            f" | value_loss="
            f"{row['value_loss']:.4f}"
            f" | entropy="
            f"{row['entropy']:.4f}"
            f" | KL="
            f"{row['approx_kl']:.5f}"
            f" | clip="
            f"{row['clip_fraction']:.3f}"
        )

        if update % VAL_EVERY == 0:

            validation_reward = validate(
                model,
                device,
            )

            row["validation_reward"] = (
                validation_reward
            )

            print(
                f"Validation reward: "
                f"{validation_reward:.4f}"
            )

            if (
                validation_reward
                > best_validation
            ):

                best_validation = (
                    validation_reward
                )

                torch.save(
                    model.state_dict(),
                    BEST_CHECKPOINT,
                )

                print(
                    "Saved best PPO checkpoint."
                )

        history.append(row)

        if update % VAL_EVERY == 0:

            save_csv(
                RESULTS_DIR
                / "ppo_training_history.csv",
                history,
            )

    save_csv(
        RESULTS_DIR
        / "ppo_training_history.csv",
        history,
    )

    # Training curve.
    updates = [
        row["update"]
        for row in history
    ]

    rollout_rewards = [
        row["rollout_reward"]
        for row in history
    ]

    validation_rows = [
        row
        for row in history
        if np.isfinite(
            row["validation_reward"]
        )
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        updates,
        rollout_rewards,
        alpha=0.5,
        label="On-policy rollout reward",
    )

    plt.plot(
        [
            row["update"]
            for row in validation_rows
        ],
        [
            row["validation_reward"]
            for row in validation_rows
        ],
        marker="o",
        label="Validation reward",
    )

    plt.xlabel("PPO Update")
    plt.ylabel("Terminal Task Reward")
    plt.title("PPO Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "ppo_training_curve.png",
        dpi=200,
    )

    plt.close()

    print()
    print(
        f"Best validation reward: "
        f"{best_validation:.4f}"
    )

    model.load_state_dict(
        torch.load(
            BEST_CHECKPOINT,
            map_location=device,
        )
    )

    final_evaluation(
        model=model,
        device=device,
    )

    print()
    print("Saved results:", RESULTS_DIR)


if __name__ == "__main__":
    main()