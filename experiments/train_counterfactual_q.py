import copy
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from bamo.envs.online_fidelity_env import OnlineFidelityEnv
from bamo.models.prefix_critic import PrefixQCritic

from train_prefix_critic import (
    build_token_features,
    build_global_features,
)


# ============================================================
# Configuration
# ============================================================

SEED = 2026

BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 80
PATIENCE = 12

NUM_ACTIONS = 5
MAX_ACTION_COST = 160.0

RANK_WEIGHT = 0.002
RANK_TEMPERATURE = 0.05
TIE_TOLERANCE = 0.002

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "counterfactual_q"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METHODS = {
    "single_action_q": "single",
    "counterfactual_q": "all",
    "ranking_q": "ranking",
}


# ============================================================
# Reproducibility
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
# Dataset
# ============================================================

class CounterfactualQDataset(Dataset):

    def __init__(self, path):

        with np.load(path) as data:

            self.tokens = build_token_features(data)

            self.global_features = (
                build_global_features(data)
            )

            self.visible_mask = (
                data["arrived_mask"].astype(bool)
            )

            self.current_index = (
                data["time_index"].astype(np.int64)
            )

            self.action_mask = (
                data["action_mask"].astype(bool)
            )

            raw_targets = (
                data["q_targets"].astype(np.float32)
            )

            self.behavior_action = (
                data["behavior_action"].astype(np.int64)
            )

            self.budget = (
                data["initial_budget"].astype(np.int64)
            )

        assert np.all(
            np.isfinite(raw_targets[self.action_mask])
        )

        assert np.all(
            self.action_mask.any(axis=1)
        )

        indices = np.arange(
            len(self.behavior_action)
        )

        assert np.all(
            self.action_mask[
                indices,
                self.behavior_action,
            ]
        )

        # Replace invalid targets only after
        # preserving the action mask.
        self.targets = np.where(
            self.action_mask,
            raw_targets,
            0.0,
        ).astype(np.float32)

    def __len__(self):

        return len(self.targets)

    def __getitem__(self, index):

        return {
            "tokens": self.tokens[index],

            "global_features": (
                self.global_features[index]
            ),

            "visible_mask": (
                self.visible_mask[index]
            ),

            "current_index": (
                self.current_index[index]
            ),

            "action_mask": self.action_mask[index],

            "targets": self.targets[index],

            "behavior_action": (
                self.behavior_action[index]
            ),

            "budget": self.budget[index],
        }


# ============================================================
# Predict every action with one encoder forward pass
# ============================================================

def predict_all_actions(model, batch):

    representation = model.encoder(
        tokens=batch["tokens"],
        visible_mask=batch["visible_mask"],
        current_index=batch["current_index"],
        global_features=batch["global_features"],
    )

    batch_size = representation.shape[0]

    device = representation.device

    action_one_hot = torch.eye(
        NUM_ACTIONS,
        device=device,
        dtype=representation.dtype,
    )

    action_costs = torch.as_tensor(
        OnlineFidelityEnv.LEVEL_COSTS,
        device=device,
        dtype=representation.dtype,
    ) / MAX_ACTION_COST

    action_features = torch.cat(
        [
            action_one_hot,
            action_costs[:, None],
        ],
        dim=-1,
    )

    expanded_representation = (
        representation[:, None, :]
        .expand(-1, NUM_ACTIONS, -1)
    )

    expanded_actions = (
        action_features[None, :, :]
        .expand(batch_size, -1, -1)
    )

    combined = torch.cat(
        [
            expanded_representation,
            expanded_actions,
        ],
        dim=-1,
    )

    q_values = model.q_head(
        combined
    ).squeeze(-1)

    return q_values


# ============================================================
# Masked value loss
# ============================================================

def masked_value_loss(
    predictions,
    targets,
    valid_mask,
):

    errors = (
        predictions - targets
    ).square()

    mask = valid_mask.float()

    state_losses = (
        (errors * mask).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1.0)
    )

    return state_losses.mean()


# ============================================================
# Pairwise ranking loss
# ============================================================

def pairwise_ranking_loss(
    predictions,
    targets,
    valid_mask,
):

    predicted_diff = (
        predictions[:, :, None]
        - predictions[:, None, :]
    )

    true_diff = (
        targets[:, :, None]
        - targets[:, None, :]
    )

    valid_pairs = (
        valid_mask[:, :, None]
        & valid_mask[:, None, :]
    )

    # Ignore approximately tied actions.
    informative_pairs = (
        true_diff.abs() > TIE_TOLERANCE
    )

    # Count each unordered pair only once.
    upper_triangle = torch.triu(
        torch.ones(
            NUM_ACTIONS,
            NUM_ACTIONS,
            dtype=torch.bool,
            device=predictions.device,
        ),
        diagonal=1,
    )

    pair_mask = (
        valid_pairs
        & informative_pairs
        & upper_triangle[None, :, :]
    )

    direction = torch.sign(true_diff)

    ranking_errors = F.softplus(
        -direction
        * predicted_diff
        / RANK_TEMPERATURE
    )

    mask = pair_mask.float()

    pair_counts = mask.sum(
        dim=(1, 2)
    )

    state_losses = (
        (ranking_errors * mask).sum(dim=(1, 2))
        / pair_counts.clamp_min(1.0)
    )

    informative_states = (
        pair_counts > 0
    ).float()

    return (
        state_losses * informative_states
    ).sum() / informative_states.sum().clamp_min(1.0)


# ============================================================
# Training objectives
# ============================================================

def compute_loss(
    predictions,
    batch,
    mode,
):

    targets = batch["targets"]
    valid_mask = batch["action_mask"]

    ranking_loss = predictions.new_zeros(())

    if mode == "single":

        selected_actions = (
            batch["behavior_action"][:, None]
        )

        selected_predictions = predictions.gather(
            dim=1,
            index=selected_actions,
        ).squeeze(1)

        selected_targets = targets.gather(
            dim=1,
            index=selected_actions,
        ).squeeze(1)

        value_loss = F.mse_loss(
            selected_predictions,
            selected_targets,
        )

    elif mode in ("all", "ranking"):

        value_loss = masked_value_loss(
            predictions,
            targets,
            valid_mask,
        )

        if mode == "ranking":

            ranking_loss = pairwise_ranking_loss(
                predictions,
                targets,
                valid_mask,
            )

    else:

        raise ValueError(
            f"Unknown training mode: {mode}"
        )

    total_loss = (
        value_loss
        + RANK_WEIGHT * ranking_loss
    )

    return (
        total_loss,
        value_loss,
        ranking_loss,
    )


# ============================================================
# Evaluation metrics
# ============================================================

def decision_metrics(
    predictions,
    targets,
    masks,
):

    valid_predictions = predictions[masks]
    valid_targets = targets[masks]

    errors = (
        valid_predictions - valid_targets
    )

    mse = float(
        np.mean(errors ** 2)
    )

    mae = float(
        np.mean(np.abs(errors))
    )

    variance = np.var(valid_targets)

    r2 = (
        1.0 - mse / variance
        if variance > 1e-12
        else float("nan")
    )

    masked_predictions = np.where(
        masks,
        predictions,
        -np.inf,
    )

    masked_targets = np.where(
        masks,
        targets,
        -np.inf,
    )

    chosen_actions = np.argmax(
        masked_predictions,
        axis=1,
    )

    best_actions = np.argmax(
        masked_targets,
        axis=1,
    )

    indices = np.arange(
        len(targets)
    )

    best_values = targets[
        indices,
        best_actions,
    ]

    chosen_values = targets[
        indices,
        chosen_actions,
    ]

    regrets = np.maximum(
        best_values - chosen_values,
        0.0,
    )

    worst_values = np.where(
        masks,
        targets,
        np.inf,
    ).min(axis=1)

    spreads = (
        best_values - worst_values
    )

    informative = (
        (masks.sum(axis=1) >= 2)
        & (spreads > TIE_TOLERANCE)
    )

    # Near-optimal actions count as correct.
    near_optimal = (
        regrets <= TIE_TOLERANCE
    )

    best_other_than_level4 = np.where(
        masks[:, :4],
        targets[:, :4],
        -np.inf,
    ).max(axis=1)

    # Only count level 4 as uniquely preferred
    # when its advantage exceeds the tolerance.
    strict_level4_best = (
        masks[:, 4]
        & (
            targets[:, 4]
            - best_other_than_level4
            > TIE_TOLERANCE
        )
    )

    level4_recall = (
        float(
            np.mean(
                chosen_actions[strict_level4_best] == 4
            )
        )
        if strict_level4_best.any()
        else float("nan")
    )

    capture = (
        float(
            chosen_values.sum()
            / best_values.sum()
        )
        if best_values.sum() > 1e-12
        else float("nan")
    )

    return {
        "mse": mse,
        "mae": mae,
        "r2": float(r2),

        "informative_states": int(
            informative.sum()
        ),

        "near_optimal_rate": float(
            np.mean(
                near_optimal[informative]
            )
        ) if informative.any() else float("nan"),

        "mean_regret": float(
            np.mean(regrets)
        ),

        "informative_regret": float(
            np.mean(
                regrets[informative]
            )
        ) if informative.any() else float("nan"),

        "reward_capture": capture,

        "level4_best_count": int(
            strict_level4_best.sum()
        ),

        "level4_recall": level4_recall,

        "level4_selection_rate": float(
            np.mean(chosen_actions == 4)
        ),
    }


# ============================================================
# Batch processing
# ============================================================

def move_batch(batch, device):

    return {
        key: value.to(device)
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    predictions = []
    targets = []
    masks = []
    budgets = []

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        q_values = predict_all_actions(
            model,
            batch,
        )

        predictions.append(
            q_values.cpu().numpy()
        )

        targets.append(
            batch["targets"].cpu().numpy()
        )

        masks.append(
            batch["action_mask"].cpu().numpy()
        )

        budgets.append(
            batch["budget"].cpu().numpy()
        )

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    masks = np.concatenate(masks)
    budgets = np.concatenate(budgets)

    metrics = decision_metrics(
        predictions,
        targets,
        masks,
    )

    return {
        "metrics": metrics,

        "predictions": predictions,

        "targets": targets,

        "masks": masks,

        "budgets": budgets,
    }


# ============================================================
# CSV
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
# Train one model
# ============================================================

def train_model(
    name,
    mode,
    train_dataset,
    val_loader,
    device,
):

    # Same initialization and shuffle seed for
    # every controlled experiment.
    set_seed(SEED)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model = PrefixQCritic().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_state = None
    best_regret = float("inf")
    best_mse = float("inf")

    patience = 0
    history = []

    print()
    print("=" * 90)
    print("Training:", name)
    print("=" * 90)

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        train_losses = []
        value_losses = []
        ranking_losses = []

        for batch in train_loader:

            batch = move_batch(
                batch,
                device,
            )

            predictions = predict_all_actions(
                model,
                batch,
            )

            (
                loss,
                value_loss,
                rank_loss,
            ) = compute_loss(
                predictions,
                batch,
                mode,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss."
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            train_losses.append(loss.item())

            value_losses.append(
                value_loss.item()
            )

            ranking_losses.append(
                rank_loss.item()
            )

        result = evaluate(
            model,
            val_loader,
            device,
        )

        metrics = result["metrics"]

        val_regret = metrics["mean_regret"]
        val_mse = metrics["mse"]

        row = {
            "epoch": epoch,

            "train_loss": float(
                np.mean(train_losses)
            ),

            "value_loss": float(
                np.mean(value_losses)
            ),

            "ranking_loss": float(
                np.mean(ranking_losses)
            ),

            **metrics,
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d}"
            f" | loss={row['train_loss']:.6f}"
            f" | val_mse={val_mse:.6f}"
            f" | val_r2={metrics['r2']:.4f}"
            f" | regret={val_regret:.6f}"
            f" | capture={metrics['reward_capture']:.4f}"
            f" | L4_recall={metrics['level4_recall']:.4f}"
        )

        # Select every model using the same
        # decision-oriented validation criterion.
        improved = (
            val_regret < best_regret - 1e-7
            or (
                abs(val_regret - best_regret) <= 1e-7
                and val_mse < best_mse
            )
        )

        if improved:

            best_regret = val_regret
            best_mse = val_mse

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:

            patience += 1

        if patience >= PATIENCE:

            print("Early stopping.")
            break

    model.load_state_dict(best_state)

    cpu_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    torch.save(
        cpu_state,
        RESULTS_DIR / f"{name}.pt",
    )

    save_csv(
        RESULTS_DIR / f"{name}_history.csv",
        history,
    )

    return model


# ============================================================
# Detailed test results
# ============================================================

def print_results(name, result):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    for key, value in result["metrics"].items():

        if isinstance(value, int):
            print(f"{key:28s}: {value}")
        else:
            print(f"{key:28s}: {value:.6f}")

    print()
    print("DECISION QUALITY BY BUDGET")

    print(
        f"{'Budget':>8}"
        f"{'Regret':>12}"
        f"{'Capture':>12}"
        f"{'NearOpt':>12}"
        f"{'L4 Recall':>12}"
        f"{'L4 Select':>12}"
    )

    for budget in sorted(
        np.unique(result["budgets"])
    ):

        index = (
            result["budgets"] == budget
        )

        metrics = decision_metrics(
            result["predictions"][index],
            result["targets"][index],
            result["masks"][index],
        )

        print(
            f"{budget:8d}"
            f"{metrics['mean_regret']:12.6f}"
            f"{metrics['reward_capture']:12.4f}"
            f"{metrics['near_optimal_rate']:12.4f}"
            f"{metrics['level4_recall']:12.4f}"
            f"{metrics['level4_selection_rate']:12.4f}"
        )


# ============================================================
# Main
# ============================================================

def main():

    device = get_device()

    print("Device:", device)

    train_dataset = CounterfactualQDataset(
        DATA_DIR / "counterfactual_q_train.npz"
    )

    val_dataset = CounterfactualQDataset(
        DATA_DIR / "counterfactual_q_val.npz"
    )

    test_dataset = CounterfactualQDataset(
        DATA_DIR / "counterfactual_q_test.npz"
    )

    print("Train states:", len(train_dataset))
    print("Validation states:", len(val_dataset))
    print("Test states:", len(test_dataset))

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    comparison_rows = []

    for name, mode in METHODS.items():

        model = train_model(
            name=name,
            mode=mode,
            train_dataset=train_dataset,
            val_loader=val_loader,
            device=device,
        )

        test_result = evaluate(
            model,
            test_loader,
            device,
        )

        print_results(
            f"{name.upper()} TEST",
            test_result,
        )

        comparison_rows.append({
            "model": name,
            **test_result["metrics"],
        })

        del model

    print()
    print("=" * 110)
    print("FINAL COUNTERFACTUAL Q COMPARISON")
    print("=" * 110)

    print(
        f"{'Model':<24}"
        f"{'R2':>10}"
        f"{'Regret':>12}"
        f"{'Capture':>12}"
        f"{'NearOpt':>12}"
        f"{'L4 Recall':>12}"
    )

    for row in comparison_rows:

        print(
            f"{row['model']:<24}"
            f"{row['r2']:10.4f}"
            f"{row['mean_regret']:12.6f}"
            f"{row['reward_capture']:12.4f}"
            f"{row['near_optimal_rate']:12.4f}"
            f"{row['level4_recall']:12.4f}"
        )

    output_path = (
        RESULTS_DIR
        / "counterfactual_q_comparison.csv"
    )

    save_csv(
        output_path,
        comparison_rows,
    )

    print()
    print("Saved:", output_path)


if __name__ == "__main__":
    main()