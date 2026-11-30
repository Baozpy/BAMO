import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bamo.envs.online_fidelity_env import OnlineFidelityEnv
from bamo.models.prefix_critic import PrefixQCritic

from train_prefix_critic import (
    build_token_features,
    build_global_features,
)

from evaluate_online_policies import (
    uniform_policy,
    salience_threshold_policy,
    reserve_salience_policy,
    run_policy,
)


# ============================================================
# Configuration
# ============================================================

SEED = 2026

EVAL_BASE_SEED = 90_000_000

NUM_EVAL_EPISODES = 200

BUDGETS = (
    128, 192, 256, 320,
    384, 448, 512, 576,
)

MAX_ACTION_COST = 160.0

CHECKPOINT = (
    ROOT
    / "results"
    / "prefix_critic"
    / "prefix_q_critic.pt"
)

RESULTS_DIR = ROOT / "results" / "q_policy"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Device
# ============================================================

def get_device():

    # Small-batch sequential inference can be faster
    # on CPU than on an accelerator.

    torch.set_num_threads(1)

    return torch.device("cpu")


# ============================================================
# Convert observation to model input
# ============================================================

def observation_to_batch(
    observation,
    device,
):

    data = {
        key: np.expand_dims(
            np.asarray(value),
            axis=0,
        )
        for key, value in observation.items()
    }

    tokens = torch.as_tensor(
        build_token_features(data),
        dtype=torch.float32,
        device=device,
    )

    global_features = torch.as_tensor(
        build_global_features(data),
        dtype=torch.float32,
        device=device,
    )

    visible_mask = torch.as_tensor(
        data["arrived_mask"],
        dtype=torch.bool,
        device=device,
    )

    current_index = torch.as_tensor(
        data["time_index"],
        dtype=torch.long,
        device=device,
    )

    return (
        tokens,
        visible_mask,
        current_index,
        global_features,
    )


# ============================================================
# Greedy Q policy
# ============================================================

class GreedyQPolicy:

    def __init__(
        self,
        model,
        device,
    ):

        self.model = model
        self.device = device

        self.model.eval()

    @torch.no_grad()
    def predict_action_values(
        self,
        observation,
    ):

        valid_actions = np.flatnonzero(
            observation["action_mask"]
        )

        num_actions = len(valid_actions)

        (
            tokens,
            visible_mask,
            current_index,
            global_features,
        ) = observation_to_batch(
            observation,
            self.device,
        )

        tokens = tokens.expand(
            num_actions, -1, -1
        )

        visible_mask = visible_mask.expand(
            num_actions, -1
        )

        current_index = current_index.expand(
            num_actions
        )

        global_features = global_features.expand(
            num_actions, -1
        )

        actions = torch.as_tensor(
            valid_actions,
            dtype=torch.long,
            device=self.device,
        )

        action_costs = torch.as_tensor(
            OnlineFidelityEnv.LEVEL_COSTS[
                valid_actions
            ] / MAX_ACTION_COST,
            dtype=torch.float32,
            device=self.device,
        )

        q_values = self.model(
            tokens=tokens,
            visible_mask=visible_mask,
            current_index=current_index,
            global_features=global_features,
            action=actions,
            action_cost=action_costs,
        )

        q_values = q_values.cpu().numpy()

        if not np.all(np.isfinite(q_values)):
            raise RuntimeError(
                "Non-finite Q predictions."
            )

        return valid_actions, q_values

    def __call__(
        self,
        observation,
        env,
        rng,
    ):

        del env, rng

        actions, q_values = (
            self.predict_action_values(
                observation
            )
        )

        best_index = int(
            np.argmax(q_values)
        )

        return int(
            actions[best_index]
        )


# ============================================================
# Load pretrained critic
# ============================================================

def load_q_policy(device):

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    model = PrefixQCritic()

    state_dict = torch.load(
        CHECKPOINT,
        map_location=device,
    )

    model.load_state_dict(state_dict)

    model = model.to(device)

    model.eval()

    return GreedyQPolicy(
        model=model,
        device=device,
    )


# ============================================================
# Statistics
# ============================================================

def mean_and_se(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(np.mean(values))

    if len(values) <= 1:
        return mean, 0.0

    se = float(
        np.std(values, ddof=1)
        / np.sqrt(len(values))
    )

    return mean, se


def paired_comparison(
    method_rewards,
    baseline_rewards,
):

    method_rewards = np.asarray(
        method_rewards,
        dtype=np.float64,
    )

    baseline_rewards = np.asarray(
        baseline_rewards,
        dtype=np.float64,
    )

    differences = (
        method_rewards
        - baseline_rewards
    )

    mean, se = mean_and_se(
        differences
    )

    return {
        "mean_difference": mean,
        "ci_lower": mean - 1.96 * se,
        "ci_upper": mean + 1.96 * se,
        "win_rate": float(
            np.mean(differences > 1e-9)
        ),
        "tie_rate": float(
            np.mean(
                np.abs(differences) <= 1e-9
            )
        ),
        "loss_rate": float(
            np.mean(differences < -1e-9)
        ),
    }


# ============================================================
# Main evaluation
# ============================================================

def main():

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = get_device()

    print("Device:", device)

    q_policy = load_q_policy(device)

    policies = {
        "Uniform": uniform_policy,
        "Salience": salience_threshold_policy,
        "Reserve Salience": reserve_salience_policy,
        "Greedy Q": q_policy,
    }

    rewards = {
        method: {
            budget: []
            for budget in BUDGETS
        }
        for method in policies
    }

    costs = {
        method: {
            budget: []
            for budget in BUDGETS
        }
        for method in policies
    }

    action_counts = {
        method: {
            budget: np.zeros(
                OnlineFidelityEnv.NUM_LEVELS,
                dtype=np.int64,
            )
            for budget in BUDGETS
        }
        for method in policies
    }

    raw_rows = []

    # --------------------------------------------------------
    # Independent held-out episodes
    # --------------------------------------------------------

    for episode_index in range(
        NUM_EVAL_EPISODES
    ):

        episode_seed = (
            EVAL_BASE_SEED
            + episode_index
        )

        for budget in BUDGETS:

            for method, policy in policies.items():

                result = run_policy(
                    policy=policy,
                    episode_seed=episode_seed,
                    budget=budget,
                    policy_seed=SEED,
                )

                reward = result["reward"]

                total_cost = result["total_cost"]

                levels = result["levels"]

                assert total_cost <= budget

                rewards[method][budget].append(
                    reward
                )

                costs[method][budget].append(
                    total_cost
                )

                action_counts[method][budget] += (
                    np.bincount(
                        levels,
                        minlength=(
                            OnlineFidelityEnv.NUM_LEVELS
                        ),
                    )
                )

                raw_rows.append({
                    "episode_seed": episode_seed,
                    "budget": budget,
                    "method": method,
                    "reward": reward,
                    "total_cost": total_cost,
                    "remaining_budget": (
                        budget - total_cost
                    ),
                    "levels": ",".join(
                        map(str, levels.tolist())
                    ),
                })

        if (
            episode_index + 1
        ) % 20 == 0:

            print(
                f"Finished episode "
                f"{episode_index + 1}"
                f"/{NUM_EVAL_EPISODES}"
            )

    # --------------------------------------------------------
    # Aggregate rewards
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("Q POLICY REWARD VS MEMORY BUDGET")
    print("=" * 100)

    print(
        f"{'Budget':>8}"
        f"{'Uniform':>12}"
        f"{'Salience':>12}"
        f"{'Reserve':>12}"
        f"{'Greedy Q':>12}"
        f"{'Q-Reserve':>12}"
    )

    print("-" * 100)

    summary_rows = []

    for budget in BUDGETS:

        row = {
            "budget": budget
        }

        for method in policies:

            mean, se = mean_and_se(
                rewards[method][budget]
            )

            key = (
                method.lower()
                .replace(" ", "_")
            )

            row[f"{key}_mean"] = mean
            row[f"{key}_se"] = se

            row[f"{key}_mean_cost"] = float(
                np.mean(costs[method][budget])
            )

        comparison = paired_comparison(
            rewards["Greedy Q"][budget],
            rewards["Reserve Salience"][budget],
        )

        for key, value in comparison.items():

            row[f"q_vs_reserve_{key}"] = value

        summary_rows.append(row)

        print(
            f"{budget:8d}"
            f"{row['uniform_mean']:12.4f}"
            f"{row['salience_mean']:12.4f}"
            f"{row['reserve_salience_mean']:12.4f}"
            f"{row['greedy_q_mean']:12.4f}"
            f"{comparison['mean_difference']:12.4f}"
        )

    # --------------------------------------------------------
    # Paired statistical comparison
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("PAIRED COMPARISON: GREEDY Q VS RESERVE")
    print("=" * 100)

    print(
        f"{'Budget':>8}"
        f"{'Delta':>12}"
        f"{'95% CI Lower':>16}"
        f"{'95% CI Upper':>16}"
        f"{'Win':>10}"
        f"{'Tie':>10}"
        f"{'Loss':>10}"
    )

    print("-" * 100)

    for row in summary_rows:

        print(
            f"{row['budget']:8d}"
            f"{row['q_vs_reserve_mean_difference']:12.4f}"
            f"{row['q_vs_reserve_ci_lower']:16.4f}"
            f"{row['q_vs_reserve_ci_upper']:16.4f}"
            f"{row['q_vs_reserve_win_rate']:10.4f}"
            f"{row['q_vs_reserve_tie_rate']:10.4f}"
            f"{row['q_vs_reserve_loss_rate']:10.4f}"
        )

    # --------------------------------------------------------
    # Resource utilization
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("MEAN RESOURCE USAGE")
    print("=" * 80)

    print(
        f"{'Budget':>8}"
        f"{'Uniform':>12}"
        f"{'Salience':>12}"
        f"{'Reserve':>12}"
        f"{'Greedy Q':>12}"
    )

    for row in summary_rows:

        print(
            f"{row['budget']:8d}"
            f"{row['uniform_mean_cost']:12.1f}"
            f"{row['salience_mean_cost']:12.1f}"
            f"{row['reserve_salience_mean_cost']:12.1f}"
            f"{row['greedy_q_mean_cost']:12.1f}"
        )

    # --------------------------------------------------------
    # Action distribution
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("GREEDY Q ACTION DISTRIBUTION")
    print("=" * 80)

    for budget in BUDGETS:

        counts = action_counts[
            "Greedy Q"
        ][budget]

        frequencies = counts / counts.sum()

        print(
            f"Budget {budget:3d}: "
            f"{np.round(frequencies, 4).tolist()}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    summary_path = (
        RESULTS_DIR
        / "q_policy_summary.csv"
    )

    raw_path = (
        RESULTS_DIR
        / "q_policy_episodes.csv"
    )

    for path, rows in (
        (summary_path, summary_rows),
        (raw_path, raw_rows),
    ):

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

    # --------------------------------------------------------
    # Budget-reward curve
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    for method in policies:

        stats = [
            mean_and_se(
                rewards[method][budget]
            )
            for budget in BUDGETS
        ]

        means = np.asarray([
            item[0]
            for item in stats
        ])

        ses = np.asarray([
            item[1]
            for item in stats
        ])

        plt.plot(
            BUDGETS,
            means,
            marker="o",
            label=method,
        )

        plt.fill_between(
            BUDGETS,
            means - 1.96 * ses,
            means + 1.96 * ses,
            alpha=0.10,
        )

    plt.xlabel("Memory Budget")
    plt.ylabel("Terminal Task Reward")

    plt.title(
        "Value-Based Online Memory Allocation"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    figure_path = (
        RESULTS_DIR
        / "q_policy_budget_curve.png"
    )

    plt.savefig(
        figure_path,
        dpi=200,
    )

    plt.close()

    print()
    print("Saved:", summary_path)
    print("Saved:", raw_path)
    print("Saved:", figure_path)


if __name__ == "__main__":
    main()