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
from bamo.models.actor_critic import MemoryActorCritic

from train_counterfactual_q import predict_all_actions

from train_ppo import batch_observations

from evaluate_online_policies import (
    uniform_policy,
    salience_threshold_policy,
    reserve_salience_policy,
)


# ============================================================
# Configuration
# ============================================================

SEED = 2026

EVAL_BASE_SEED = 150_000_000

NUM_EVAL_EPISODES = 400

BUDGETS = (
    128, 192, 256, 320,
    384, 448, 512, 576,
)

NUM_ACTIONS = OnlineFidelityEnv.NUM_LEVELS

HORIZON = OnlineFidelityEnv.NUM_MEMORIES

RESULTS_DIR = (
    ROOT / "results" / "counterfactual_policy"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REFERENCE = "Reserve Salience"

BOOTSTRAP_SAMPLES = 2000


# ============================================================
# Load trained models
# ============================================================

def load_models(device):

    checkpoint_paths = {
        "Original Greedy Q": (
            ROOT / "results" / "prefix_critic"
            / "prefix_q_critic.pt"
        ),

        "Single-Action Q": (
            ROOT / "results" / "counterfactual_q"
            / "single_action_q.pt"
        ),

        "Counterfactual Q": (
            ROOT / "results" / "counterfactual_q"
            / "counterfactual_q.pt"
        ),

        "Ranking Q": (
            ROOT / "results" / "counterfactual_q"
            / "ranking_q.pt"
        ),

        "PPO": (
            ROOT / "results" / "ppo"
            / "ppo_actor_critic.pt"
        ),
    }

    models = {}

    for name, path in checkpoint_paths.items():

        if not path.exists():
            raise FileNotFoundError(path)

        if name == "PPO":
            model = MemoryActorCritic()
        else:
            model = PrefixQCritic()

        state_dict = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(state_dict)

        model = model.to(device)
        model.eval()

        models[name] = model

        print(f"Loaded: {name}")

    return models


# ============================================================
# Batched action selection
# ============================================================

@torch.no_grad()
def choose_actions(
    name,
    observations,
    envs,
    models,
    device,
):

    heuristic_policies = {
        "Uniform": uniform_policy,

        "Salience": salience_threshold_policy,

        "Reserve Salience": (
            reserve_salience_policy
        ),
    }

    if name in heuristic_policies:

        policy = heuristic_policies[name]

        return np.asarray([
            policy(
                observation=obs,
                env=env,
                rng=None,
            )
            for obs, env in zip(
                observations,
                envs,
            )
        ], dtype=np.int64)

    batch = batch_observations(
        observations,
        device,
    )

    model = models[name]

    # PPO directly predicts action probabilities.
    if name == "PPO":

        actions, _, _, _ = (
            model.get_action_and_value(
                **batch,
                deterministic=True,
            )
        )

    # Q-based policies predict long-term returns.
    else:

        q_values = predict_all_actions(
            model,
            batch,
        )

        if not torch.isfinite(q_values).all():
            raise RuntimeError(
                f"Non-finite Q values: {name}"
            )

        q_values = q_values.masked_fill(
            ~batch["action_mask"],
            float("-inf"),
        )

        actions = q_values.argmax(dim=-1)

    return actions.cpu().numpy()


# ============================================================
# Batched online policy evaluation
# ============================================================

def evaluate_policy(
    name,
    budget,
    seeds,
    models,
    device,
):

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

    num_episodes = len(seeds)

    final_rewards = np.zeros(
        num_episodes,
        dtype=np.float64,
    )

    final_costs = np.zeros(
        num_episodes,
        dtype=np.int64,
    )

    final_levels = np.zeros(
        (num_episodes, HORIZON),
        dtype=np.int64,
    )

    for t in range(HORIZON):

        actions = choose_actions(
            name=name,
            observations=observations,
            envs=envs,
            models=models,
            device=device,
        )

        next_observations = []

        for i, (env, action) in enumerate(
            zip(envs, actions)
        ):

            action = int(action)

            assert observations[i][
                "action_mask"
            ][action]

            obs, reward, done, info = (
                env.step(action)
            )

            next_observations.append(obs)

            assert done == (t == HORIZON - 1)

            if done:

                final_rewards[i] = reward

                final_costs[i] = (
                    info["total_cost"]
                )

                final_levels[i] = (
                    info["final_levels"]
                )

                assert final_costs[i] <= budget

        observations = next_observations

    frequencies = np.bincount(
        final_levels.reshape(-1),
        minlength=NUM_ACTIONS,
    )

    frequencies = (
        frequencies / frequencies.sum()
    )

    return {
        "rewards": final_rewards,
        "costs": final_costs,
        "levels": final_levels,
        "frequencies": frequencies,
    }


# ============================================================
# Statistical analysis
# ============================================================

def mean_and_se(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(values.mean())

    se = float(
        values.std(ddof=1)
        / np.sqrt(len(values))
    )

    return mean, se


def paired_bootstrap(
    method_rewards,
    baseline_rewards,
    seed=SEED,
):

    differences = (
        np.asarray(method_rewards)
        - np.asarray(baseline_rewards)
    )

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        low=0,
        high=len(differences),
        size=(
            BOOTSTRAP_SAMPLES,
            len(differences),
        ),
    )

    bootstrap_means = (
        differences[indices].mean(axis=1)
    )

    lower, upper = np.quantile(
        bootstrap_means,
        [0.025, 0.975],
    )

    return {
        "delta": float(
            differences.mean()
        ),

        "ci_lower": float(lower),

        "ci_upper": float(upper),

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
# Plot budget curves
# ============================================================

def plot_results(results, methods):

    plt.figure(figsize=(11, 7))

    for method in methods:

        stats = [
            mean_and_se(
                results[budget][method]["rewards"]
            )
            for budget in BUDGETS
        ]

        means = np.asarray([
            x[0] for x in stats
        ])

        ses = np.asarray([
            x[1] for x in stats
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
            alpha=0.06,
        )

    plt.xlabel("Memory Budget")
    plt.ylabel("Terminal Task Reward")

    plt.title(
        "Counterfactual Online Memory Allocation"
    )

    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "policy_budget_curve.png",
        dpi=200,
    )

    plt.close()

    # --------------------------------------------------------
    # High-fidelity action selection
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    selected_methods = (
        "Reserve Salience",
        "Original Greedy Q",
        "PPO",
        "Single-Action Q",
        "Counterfactual Q",
        "Ranking Q",
    )

    for method in selected_methods:

        frequencies = [
            results[budget][method][
                "frequencies"
            ][4]
            for budget in BUDGETS
        ]

        plt.plot(
            BUDGETS,
            frequencies,
            marker="o",
            label=method,
        )

    plt.xlabel("Memory Budget")
    plt.ylabel("Level-4 Selection Frequency")

    plt.title(
        "High-Fidelity Memory Selection"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "high_fidelity_selection.png",
        dpi=200,
    )

    plt.close()


# ============================================================
# Main evaluation
# ============================================================

def main():

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(1)

    device = torch.device("cpu")

    print("Device:", device)

    models = load_models(device)

    methods = (
        "Uniform",
        "Salience",
        "Reserve Salience",
        "Original Greedy Q",
        "PPO",
        "Single-Action Q",
        "Counterfactual Q",
        "Ranking Q",
    )

    seeds = list(range(
        EVAL_BASE_SEED,
        EVAL_BASE_SEED + NUM_EVAL_EPISODES,
    ))

    results = {}

    raw_rows = []
    summary_rows = []

    # --------------------------------------------------------
    # Evaluate all policies on identical episodes.
    # --------------------------------------------------------

    for budget in BUDGETS:

        results[budget] = {}

        print()
        print("=" * 80)
        print(f"Evaluating budget: {budget}")
        print("=" * 80)

        for method in methods:

            result = evaluate_policy(
                name=method,
                budget=budget,
                seeds=seeds,
                models=models,
                device=device,
            )

            results[budget][method] = result

            print(
                f"{method:<24}"
                f"reward="
                f"{result['rewards'].mean():.4f}"
                f" | cost="
                f"{result['costs'].mean():.1f}"
            )

            for i, seed in enumerate(seeds):

                raw_rows.append({
                    "episode_seed": seed,

                    "budget": budget,

                    "method": method,

                    "reward": float(
                        result["rewards"][i]
                    ),

                    "total_cost": int(
                        result["costs"][i]
                    ),

                    "levels": ",".join(
                        map(
                            str,
                            result["levels"][i].tolist(),
                        )
                    ),
                })

    # --------------------------------------------------------
    # Main reward table
    # --------------------------------------------------------

    print()
    print("=" * 120)
    print("FINAL POLICY COMPARISON")
    print("=" * 120)

    short_names = (
        "Uniform",
        "Salience",
        "Reserve",
        "Old Q",
        "PPO",
        "Single Q",
        "CF Q",
        "Ranking Q",
    )

    print(
        f"{'Budget':>8}"
        + "".join(
            f"{name:>12}"
            for name in short_names
        )
    )

    for budget in BUDGETS:

        values = [
            results[budget][method][
                "rewards"
            ].mean()
            for method in methods
        ]

        print(
            f"{budget:8d}"
            + "".join(
                f"{value:12.4f}"
                for value in values
            )
        )

    # --------------------------------------------------------
    # Paired comparisons against Reserve.
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("PAIRED COMPARISON VS RESERVE")
    print("=" * 110)

    print(
        f"{'Budget':>8}"
        f"{'Method':>24}"
        f"{'Delta':>12}"
        f"{'CI Lower':>12}"
        f"{'CI Upper':>12}"
        f"{'Win':>10}"
        f"{'L4 Freq':>10}"
    )

    for budget in BUDGETS:

        reference_rewards = (
            results[budget][REFERENCE]["rewards"]
        )

        for method in methods:

            result = results[budget][method]

            mean, se = mean_and_se(
                result["rewards"]
            )

            comparison = paired_bootstrap(
                result["rewards"],
                reference_rewards,
            )

            row = {
                "budget": budget,

                "method": method,

                "mean_reward": mean,

                "reward_se": se,

                "mean_cost": float(
                    result["costs"].mean()
                ),

                "budget_utilization": float(
                    result["costs"].mean()
                    / budget
                ),

                **comparison,
            }

            for a, frequency in enumerate(
                result["frequencies"]
            ):

                row[f"action_{a}_frequency"] = (
                    float(frequency)
                )

            summary_rows.append(row)

            if method == REFERENCE:
                continue

            print(
                f"{budget:8d}"
                f"{method:>24}"
                f"{comparison['delta']:12.4f}"
                f"{comparison['ci_lower']:12.4f}"
                f"{comparison['ci_upper']:12.4f}"
                f"{comparison['win_rate']:10.4f}"
                f"{result['frequencies'][4]:10.4f}"
            )

    # --------------------------------------------------------
    # Aggregate across budgets.
    #
    # The same episode seeds are used at every budget.
    # Average within episode first to preserve dependence.
    # --------------------------------------------------------

    aggregate_rewards = {}

    for method in methods:

        reward_matrix = np.stack([
            results[budget][method]["rewards"]
            for budget in BUDGETS
        ])

        aggregate_rewards[method] = (
            reward_matrix.mean(axis=0)
        )

    print()
    print("=" * 100)
    print("AGGREGATE POLICY PERFORMANCE")
    print("=" * 100)

    print(
        f"{'Method':<24}"
        f"{'Mean Reward':>14}"
        f"{'Delta':>12}"
        f"{'CI Lower':>12}"
        f"{'CI Upper':>12}"
    )

    aggregate_rows = []

    for method in methods:

        comparison = paired_bootstrap(
            aggregate_rewards[method],
            aggregate_rewards[REFERENCE],
        )

        row = {
            "method": method,

            "mean_reward": float(
                aggregate_rewards[method].mean()
            ),

            **comparison,
        }

        aggregate_rows.append(row)

        print(
            f"{method:<24}"
            f"{row['mean_reward']:14.4f}"
            f"{row['delta']:12.4f}"
            f"{row['ci_lower']:12.4f}"
            f"{row['ci_upper']:12.4f}"
        )

    # --------------------------------------------------------
    # Direct ablation comparisons
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("DIRECT ABLATION COMPARISON")
    print("=" * 100)

    ablation_pairs = (
        ("Counterfactual Q", "Single-Action Q"),
        ("Ranking Q", "Counterfactual Q"),
        ("Counterfactual Q", "PPO"),
        ("Ranking Q", "PPO"),
    )

    ablation_rows = []

    for method, baseline in ablation_pairs:

        comparison = paired_bootstrap(
            aggregate_rewards[method],
            aggregate_rewards[baseline],
        )

        ablation_rows.append({
            "method": method,
            "baseline": baseline,
            **comparison,
        })

        print(
            f"{method} vs {baseline}"
            f" | Delta="
            f"{comparison['delta']:.5f}"
            f" | 95% CI="
            f"[{comparison['ci_lower']:.5f}, "
            f"{comparison['ci_upper']:.5f}]"
        )

    # --------------------------------------------------------
    # Action distribution
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print("HIGH-FIDELITY SELECTION FREQUENCY")
    print("=" * 100)

    learned_methods = (
        "Original Greedy Q",
        "PPO",
        "Single-Action Q",
        "Counterfactual Q",
        "Ranking Q",
    )

    print(
        f"{'Budget':>8}"
        + "".join(
            f"{name:>24}"
            for name in learned_methods
        )
    )

    for budget in BUDGETS:

        print(
            f"{budget:8d}"
            + "".join(
                f"{results[budget][method]['frequencies'][4]:24.4f}"
                for method in learned_methods
            )
        )

    # --------------------------------------------------------
    # Save all experimental artifacts.
    # --------------------------------------------------------

    save_csv(
        RESULTS_DIR / "policy_episodes.csv",
        raw_rows,
    )

    save_csv(
        RESULTS_DIR / "policy_summary.csv",
        summary_rows,
    )

    save_csv(
        RESULTS_DIR / "aggregate_comparison.csv",
        aggregate_rows,
    )

    save_csv(
        RESULTS_DIR / "ablation_comparison.csv",
        ablation_rows,
    )

    plot_results(
        results,
        methods,
    )

    print()
    print("Saved results:", RESULTS_DIR)


if __name__ == "__main__":
    main()