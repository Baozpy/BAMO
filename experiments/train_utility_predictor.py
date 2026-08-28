import copy
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Configuration
# ============================================================

SEED = 2026

BATCH_SIZE = 256

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 100

PATIENCE = 12

NUM_MEMORIES = 8

MAX_BUDGET = 576.0

MAX_LEVEL = 3.0

MAX_MEMORY_AGE = 7.0

MAX_DELTA_COST = 96.0

MAX_ADDED_FACTS = 3.0


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results"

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

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# Device
# ============================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device("cuda")

    if torch.backends.mps.is_available():

        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# Read JSONL
# ============================================================

def read_jsonl(path):

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            rows.append(
                json.loads(line)
            )

    return rows


# ============================================================
# Feature engineering
# ============================================================

def build_features(row):

    budget = float(
        row["budget"]
    )

    remaining_budget = float(
        row["remaining_budget"]
    )

    salience = float(
        row["observed_salience"]
    )

    memory_age = float(
        row["memory_age"]
    )

    from_level = float(
        row["from_level"]
    )

    to_level = float(
        row["to_level"]
    )

    delta_cost = float(
        row["delta_cost"]
    )

    added_fact_count = float(
        row["added_fact_count"]
    )

    allocation = [
        float(level)
        for level in row["allocation"]
    ]

    # --------------------------------------------------------
    # Normalize numeric features.
    #
    # Most values become approximately [0, 1].
    # --------------------------------------------------------

    features = [

        budget
        / MAX_BUDGET,

        remaining_budget
        / MAX_BUDGET,

        salience,

        memory_age
        / MAX_MEMORY_AGE,

        from_level
        / MAX_LEVEL,

        to_level
        / MAX_LEVEL,

        delta_cost
        / MAX_DELTA_COST,

        added_fact_count
        / MAX_ADDED_FACTS,
    ]

    # --------------------------------------------------------
    # Current global allocation state.
    #
    # The predictor therefore knows not only
    # the candidate memory, but also how the
    # rest of memory is currently allocated.
    # --------------------------------------------------------

    features.extend(
        level / MAX_LEVEL
        for level in allocation
    )

    return np.asarray(
        features,
        dtype=np.float32,
    )


# ============================================================
# Dataset
# ============================================================

class CounterfactualDataset(Dataset):

    def __init__(
        self,
        rows,
    ):

        self.rows = rows

        self.features = np.stack(
            [
                build_features(row)
                for row in rows
            ]
        )

        self.targets = np.asarray(
            [
                row["delta_reward"]
                for row in rows
            ],
            dtype=np.float32,
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(
        self,
        index,
    ):

        x = torch.tensor(
            self.features[index],
            dtype=torch.float32,
        )

        y = torch.tensor(
            self.targets[index],
            dtype=torch.float32,
        )

        return x, y


# ============================================================
# Utility predictor
# ============================================================

class UtilityPredictor(nn.Module):

    def __init__(
        self,
        input_dim,
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                128,
            ),

            nn.GELU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                128,
                64,
            ),

            nn.GELU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                64,
                1,
            ),
        )

    def forward(
        self,
        x,
    ):

        return (
            self.network(x)
            .squeeze(-1)
        )


# ============================================================
# Prediction
# ============================================================

@torch.no_grad()
def predict(
    model,
    dataset,
    device,
):

    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
    )

    model.eval()

    predictions = []

    for x, _ in loader:

        x = x.to(device)

        pred = model(x)

        predictions.extend(
            pred.cpu().numpy()
        )

    return np.asarray(
        predictions
    )


# ============================================================
# Regression metrics
# ============================================================

def regression_metrics(
    targets,
    predictions,
):

    errors = (
        predictions
        - targets
    )

    mse = float(
        np.mean(
            errors ** 2
        )
    )

    mae = float(
        np.mean(
            np.abs(errors)
        )
    )

    target_mean = float(
        np.mean(targets)
    )

    ss_res = float(
        np.sum(
            (targets - predictions) ** 2
        )
    )

    ss_tot = float(
        np.sum(
            (targets - target_mean) ** 2
        )
    )

    if ss_tot > 0:

        r2 = (
            1.0
            - ss_res / ss_tot
        )

    else:

        r2 = 0.0

    if (
        np.std(targets) > 0
        and np.std(predictions) > 0
    ):

        pearson = float(
            np.corrcoef(
                targets,
                predictions,
            )[0, 1]
        )

    else:

        pearson = 0.0

    return {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
    }


# ============================================================
# Decision-level metrics
# ============================================================

def decision_metrics(
    rows,
    predictions,
):

    groups = defaultdict(list)

    for index, row in enumerate(
        rows
    ):

        key = (
            row["episode_id"],
            row["state_id"],
        )

        groups[key].append(
            index
        )

    regrets = []

    optimal_hits = []

    reward_capture = []

    for indices in groups.values():

        true_values = np.asarray(
            [
                rows[index][
                    "delta_reward"
                ]
                for index in indices
            ]
        )

        predicted_values = np.asarray(
            [
                predictions[index]
                for index in indices
            ]
        )

        predicted_choice = int(
            np.argmax(
                predicted_values
            )
        )

        chosen_true_value = float(
            true_values[
                predicted_choice
            ]
        )

        best_true_value = float(
            np.max(
                true_values
            )
        )

        regret = (
            best_true_value
            - chosen_true_value
        )

        regrets.append(
            regret
        )

        optimal_hits.append(
            float(
                chosen_true_value
                >= best_true_value
                - 1e-12
            )
        )

        if best_true_value > 0:

            reward_capture.append(
                chosen_true_value
                / best_true_value
            )

    return {
        "num_states": len(groups),

        "top1_optimal_rate": float(
            np.mean(optimal_hits)
        ),

        "mean_decision_regret": float(
            np.mean(regrets)
        ),

        "mean_reward_capture": float(
            np.mean(reward_capture)
        )
        if reward_capture
        else 0.0,
    }


# ============================================================
# Evaluate model
# ============================================================

def evaluate_model(
    model,
    dataset,
    device,
):

    predictions = predict(
        model,
        dataset,
        device,
    )

    regression = regression_metrics(
        dataset.targets,
        predictions,
    )

    decision = decision_metrics(
        dataset.rows,
        predictions,
    )

    return (
        regression,
        decision,
        predictions,
    )


# ============================================================
# Training
# ============================================================

def train_model(
    model,
    train_dataset,
    val_dataset,
    device,
):

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.MSELoss()

    best_state = None

    best_val_mse = float(
        "inf"
    )

    epochs_without_improvement = 0

    train_history = []

    val_history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model.train()

        running_loss = 0.0

        num_examples = 0

        for x, y in train_loader:

            x = x.to(device)

            y = y.to(device)

            optimizer.zero_grad()

            predictions = model(x)

            loss = criterion(
                predictions,
                y,
            )

            loss.backward()

            optimizer.step()

            batch_size = x.size(0)

            running_loss += (
                loss.item()
                * batch_size
            )

            num_examples += (
                batch_size
            )

        train_mse = (
            running_loss
            / num_examples
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_predictions = predict(
            model,
            val_dataset,
            device,
        )

        val_metrics = (
            regression_metrics(
                val_dataset.targets,
                val_predictions,
            )
        )

        val_mse = (
            val_metrics["mse"]
        )

        train_history.append(
            train_mse
        )

        val_history.append(
            val_mse
        )

        print(
            f"Epoch "
            f"{epoch:03d} | "
            f"train_mse="
            f"{train_mse:.6f} | "
            f"val_mse="
            f"{val_mse:.6f} | "
            f"val_r2="
            f"{val_metrics['r2']:.3f}"
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            val_mse
            < best_val_mse
            - 1e-7
        ):

            best_val_mse = (
                val_mse
            )

            best_state = (
                copy.deepcopy(
                    model.state_dict()
                )
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print()
            print(
                "Early stopping."
            )

            break

    model.load_state_dict(
        best_state
    )

    return (
        model,
        train_history,
        val_history,
    )


# ============================================================
# Plot
# ============================================================

def plot_training_curve(
    train_history,
    val_history,
):

    figure_path = (
        RESULTS_DIR
        / "utility_predictor_loss.png"
    )

    plt.figure(
        figsize=(8, 5)
    )

    epochs = range(
        1,
        len(train_history) + 1,
    )

    plt.plot(
        epochs,
        train_history,
        label="Train MSE",
    )

    plt.plot(
        epochs,
        val_history,
        label="Validation MSE",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "MSE"
    )

    plt.title(
        "Utility Predictor Training"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        figure_path,
        dpi=200,
    )

    print(
        f"Saved figure: "
        f"{figure_path}"
    )


# ============================================================
# Print metrics
# ============================================================

def print_metrics(
    name,
    regression,
    decision,
):

    print()
    print(
        f"{name} RESULTS"
    )

    print(
        "-" * 55
    )

    print(
        f"MSE:                  "
        f"{regression['mse']:.6f}"
    )

    print(
        f"MAE:                  "
        f"{regression['mae']:.6f}"
    )

    print(
        f"R2:                   "
        f"{regression['r2']:.4f}"
    )

    print(
        f"Pearson:              "
        f"{regression['pearson']:.4f}"
    )

    print(
        f"States:               "
        f"{decision['num_states']}"
    )

    print(
        f"Top-1 optimal rate:   "
        f"{decision['top1_optimal_rate']:.4f}"
    )

    print(
        f"Mean decision regret: "
        f"{decision['mean_decision_regret']:.6f}"
    )

    print(
        f"Mean reward capture:  "
        f"{decision['mean_reward_capture']:.4f}"
    )


# ============================================================
# Baselines
# ============================================================

def print_baselines(
    train_dataset,
    test_dataset,
):

    test_targets = (
        test_dataset.targets
    )

    zero_predictions = (
        np.zeros_like(
            test_targets
        )
    )

    train_mean = float(
        np.mean(
            train_dataset.targets
        )
    )

    mean_predictions = (
        np.full_like(
            test_targets,
            train_mean,
        )
    )

    zero_metrics = (
        regression_metrics(
            test_targets,
            zero_predictions,
        )
    )

    mean_metrics = (
        regression_metrics(
            test_targets,
            mean_predictions,
        )
    )

    print()
    print(
        "REGRESSION BASELINES"
    )

    print(
        "-" * 55
    )

    print(
        f"Always-zero MSE: "
        f"{zero_metrics['mse']:.6f}"
    )

    print(
        f"Train-mean MSE:   "
        f"{mean_metrics['mse']:.6f}"
    )


# ============================================================
# Main
# ============================================================

def main():

    set_seed(
        SEED
    )

    device = get_device()

    print(
        f"Device: {device}"
    )

    train_rows = read_jsonl(
        DATA_DIR
        / "counterfactual_train.jsonl"
    )

    val_rows = read_jsonl(
        DATA_DIR
        / "counterfactual_val.jsonl"
    )

    test_rows = read_jsonl(
        DATA_DIR
        / "counterfactual_test.jsonl"
    )

    train_dataset = (
        CounterfactualDataset(
            train_rows
        )
    )

    val_dataset = (
        CounterfactualDataset(
            val_rows
        )
    )

    test_dataset = (
        CounterfactualDataset(
            test_rows
        )
    )

    input_dim = (
        train_dataset.features.shape[1]
    )

    print(
        f"Input dimension: "
        f"{input_dim}"
    )

    print(
        f"Train examples: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation examples: "
        f"{len(val_dataset)}"
    )

    print(
        f"Test examples: "
        f"{len(test_dataset)}"
    )

    print_baselines(
        train_dataset,
        test_dataset,
    )

    model = UtilityPredictor(
        input_dim=input_dim
    )

    model = model.to(
        device
    )

    print()
    print(
        model
    )

    model, train_history, val_history = (
        train_model(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            device=device,
        )
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    (
        val_regression,
        val_decision,
        _,
    ) = evaluate_model(
        model,
        val_dataset,
        device,
    )

    print_metrics(
        "VALIDATION",
        val_regression,
        val_decision,
    )

    # --------------------------------------------------------
    # Test only after training is complete.
    # --------------------------------------------------------

    (
        test_regression,
        test_decision,
        _,
    ) = evaluate_model(
        model,
        test_dataset,
        device,
    )

    print_metrics(
        "TEST",
        test_regression,
        test_decision,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    checkpoint_path = (
        RESULTS_DIR
        / "utility_predictor.pt"
    )

    torch.save(
        {
            "model_state_dict": (
                model.state_dict()
            ),

            "input_dim": input_dim,

            "seed": SEED,
        },
        checkpoint_path,
    )

    print()
    print(
        f"Saved model: "
        f"{checkpoint_path}"
    )

    plot_training_curve(
        train_history,
        val_history,
    )


if __name__ == "__main__":
    main()