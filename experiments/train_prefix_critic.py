import copy
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (
    DataLoader,
    Dataset,
)


ROOT = Path(
    __file__
).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )


from bamo.models.prefix_critic import (
    PrefixQCritic,
    PrefixValueCritic,
)


# ============================================================
# Configuration
# ============================================================

SEED = 20261013

BATCH_SIZE = 256

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 80

PATIENCE = 10

NUM_MEMORIES = 8

NUM_LEVELS = 5

MAX_BUDGET = 576.0

MAX_ACTION_COST = 160.0

DATA_DIR = (
    ROOT
    / "data"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "prefix_critic"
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

    torch.manual_seed(seed)


# ============================================================
# Device
# ============================================================

def get_device():

    if torch.backends.mps.is_available():

        return torch.device(
            "mps"
        )

    if torch.cuda.is_available():

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


# ============================================================
# Build token features
# ============================================================

def build_token_features(data):

    embeddings = (
        data[
            "memory_embeddings"
        ].astype(
            np.float32
        )
    )

    salience = (
        data[
            "memory_salience"
        ].astype(
            np.float32
        )[
            :,
            :,
            None
        ]
    )

    arrived = (
        data[
            "arrived_mask"
        ].astype(
            np.float32
        )[
            :,
            :,
            None
        ]
    )

    committed = (
        data[
            "committed_mask"
        ].astype(
            np.float32
        )[
            :,
            :,
            None
        ]
    )

    levels = (
        data[
            "memory_levels"
        ].astype(
            np.int64
        )
    )

    # --------------------------------------------------------
    # -1 -> category 0
    #  0 -> category 1
    # ...
    #  4 -> category 5
    # --------------------------------------------------------

    level_categories = (
        levels
        + 1
    )

    level_one_hot = np.eye(
        6,
        dtype=np.float32,
    )[
        level_categories
    ]

    # Current memory:
    #
    # arrived = 1
    # committed = 0
    current_flag = (
        (
            data[
                "arrived_mask"
            ]
            > 0.5
        )
        &
        (
            data[
                "committed_mask"
            ]
            < 0.5
        )
    ).astype(
        np.float32
    )[
        :,
        :,
        None
    ]

    tokens = np.concatenate(
        [
            embeddings,
            salience,
            arrived,
            committed,
            level_one_hot,
            current_flag,
        ],
        axis=-1,
    )

    return tokens.astype(
        np.float32
    )


# ============================================================
# Global observation features
# ============================================================

def build_global_features(data):

    time_index = (
        data[
            "time_index"
        ].astype(
            np.float32
        )
    )

    current_salience = (
        data[
            "current_salience"
        ].astype(
            np.float32
        )
    )

    initial_budget = (
        data[
            "initial_budget"
        ].astype(
            np.float32
        )
    )

    remaining_budget = (
        data[
            "remaining_budget"
        ].astype(
            np.float32
        )
    )

    budget_fraction = (
        data[
            "budget_fraction"
        ].astype(
            np.float32
        )
    )

    action_mask = (
        data[
            "action_mask"
        ].astype(
            np.float32
        )
    )

    time_fraction = (
        time_index
        / (
            NUM_MEMORIES
            - 1
        )
    )

    remaining_items_fraction = (
        (
            NUM_MEMORIES
            - time_index
        )
        / NUM_MEMORIES
    )

    initial_budget_norm = (
        initial_budget
        / MAX_BUDGET
    )

    remaining_budget_norm = (
        remaining_budget
        / MAX_BUDGET
    )

    used_fraction = (
        1.0
        - budget_fraction
    )

    scalar_features = np.stack(
        [
            current_salience,
            time_fraction,
            initial_budget_norm,
            remaining_budget_norm,
            budget_fraction,
            remaining_items_fraction,
            used_fraction,
        ],
        axis=1,
    )

    # 7 scalar features
    # + 5 action-mask values
    # = 12
    global_features = np.concatenate(
        [
            scalar_features,
            action_mask,
        ],
        axis=1,
    )

    return global_features.astype(
        np.float32
    )


# ============================================================
# Dataset
# ============================================================

class OnlineCriticDataset(Dataset):

    def __init__(
        self,
        path,
    ):

        data = np.load(
            path
        )

        self.tokens = (
            build_token_features(
                data
            )
        )

        self.visible_mask = (
            data[
                "arrived_mask"
            ].astype(
                bool
            )
        )

        self.current_index = (
            data[
                "time_index"
            ].astype(
                np.int64
            )
        )

        self.global_features = (
            build_global_features(
                data
            )
        )

        self.action = (
            data[
                "action"
            ].astype(
                np.int64
            )
        )

        self.action_cost = (
            data[
                "action_cost"
            ].astype(
                np.float32
            )
            / MAX_ACTION_COST
        )

        self.target = (
            data[
                "return_to_go"
            ].astype(
                np.float32
            )
        )

        self.time_index = (
            data[
                "time_index"
            ].astype(
                np.int64
            )
        )

    def __len__(
        self,
    ):

        return len(
            self.target
        )

    def __getitem__(
        self,
        index,
    ):

        return {
            "tokens": (
                self.tokens[
                    index
                ]
            ),
            "visible_mask": (
                self.visible_mask[
                    index
                ]
            ),
            "current_index": (
                self.current_index[
                    index
                ]
            ),
            "global_features": (
                self.global_features[
                    index
                ]
            ),
            "action": (
                self.action[
                    index
                ]
            ),
            "action_cost": (
                self.action_cost[
                    index
                ]
            ),
            "target": (
                self.target[
                    index
                ]
            ),
            "time_index": (
                self.time_index[
                    index
                ]
            ),
        }


# ============================================================
# Forward helper
# ============================================================

def model_forward(
    model,
    batch,
    mode,
    device,
):

    tokens = batch[
        "tokens"
    ].to(
        device=device,
        dtype=torch.float32,
    )

    visible_mask = batch[
        "visible_mask"
    ].to(
        device=device,
        dtype=torch.bool,
    )

    current_index = batch[
        "current_index"
    ].to(
        device=device,
        dtype=torch.long,
    )

    global_features = batch[
        "global_features"
    ].to(
        device=device,
        dtype=torch.float32,
    )

    if mode == "V":

        return model(
            tokens=tokens,
            visible_mask=(
                visible_mask
            ),
            current_index=(
                current_index
            ),
            global_features=(
                global_features
            ),
        )

    if mode == "Q":

        action = batch[
            "action"
        ].to(
            device=device,
            dtype=torch.long,
        )

        action_cost = batch[
            "action_cost"
        ].to(
            device=device,
            dtype=torch.float32,
        )

        return model(
            tokens=tokens,
            visible_mask=(
                visible_mask
            ),
            current_index=(
                current_index
            ),
            global_features=(
                global_features
            ),
            action=action,
            action_cost=(
                action_cost
            ),
        )

    raise ValueError(
        f"Unknown mode: {mode}"
    )


# ============================================================
# Regression metrics
# ============================================================

def compute_metrics(
    target,
    prediction,
):

    target = np.asarray(
        target,
        dtype=np.float64,
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float64,
    )

    error = (
        target
        - prediction
    )

    mse = float(
        np.mean(
            error ** 2
        )
    )

    mae = float(
        np.mean(
            np.abs(
                error
            )
        )
    )

    target_mean = float(
        np.mean(
            target
        )
    )

    denominator = float(
        np.sum(
            (
                target
                - target_mean
            )
            ** 2
        )
    )

    numerator = float(
        np.sum(
            error ** 2
        )
    )

    if denominator <= 1e-12:

        r2 = float(
            "nan"
        )

    else:

        r2 = (
            1.0
            - numerator
            / denominator
        )

    if (
        np.std(target)
        <= 1e-12
        or np.std(prediction)
        <= 1e-12
    ):

        pearson = float(
            "nan"
        )

    else:

        pearson = float(
            np.corrcoef(
                target,
                prediction,
            )[
                0,
                1
            ]
        )

    return {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
    }


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    mode,
    device,
):

    model.eval()

    targets = []
    predictions = []
    times = []

    for batch in loader:

        prediction = (
            model_forward(
                model=model,
                batch=batch,
                mode=mode,
                device=device,
            )
        )

        target = batch[
            "target"
        ].to(
            dtype=torch.float32
        )

        targets.append(
            target.numpy()
        )

        predictions.append(
            prediction
            .cpu()
            .numpy()
        )

        times.append(
            batch[
                "time_index"
            ].numpy()
        )

    targets = np.concatenate(
        targets
    )

    predictions = np.concatenate(
        predictions
    )

    times = np.concatenate(
        times
    )

    overall = compute_metrics(
        targets,
        predictions,
    )

    by_time = {}

    for t in range(
        NUM_MEMORIES
    ):

        mask = (
            times
            == t
        )

        by_time[t] = (
            compute_metrics(
                targets[
                    mask
                ],
                predictions[
                    mask
                ],
            )
        )

    return {
        "overall": overall,
        "by_time": by_time,
        "target": targets,
        "prediction": predictions,
    }


# ============================================================
# Train one critic
# ============================================================

def train_model(
    model,
    mode,
    train_loader,
    val_loader,
    device,
):

    model = model.to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=(
            WEIGHT_DECAY
        ),
    )

    criterion = nn.MSELoss()

    best_state = None
    best_val_mse = float(
        "inf"
    )

    patience_counter = 0

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        total_count = 0

        for batch in train_loader:

            target = batch[
                "target"
            ].to(
                device=device,
                dtype=torch.float32,
            )

            prediction = (
                model_forward(
                    model=model,
                    batch=batch,
                    mode=mode,
                    device=device,
                )
            )

            loss = criterion(
                prediction,
                target,
            )

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size = (
                target.shape[0]
            )

            total_loss += (
                float(
                    loss.item()
                )
                * batch_size
            )

            total_count += (
                batch_size
            )

        train_mse = (
            total_loss
            / total_count
        )

        validation = evaluate(
            model=model,
            loader=val_loader,
            mode=mode,
            device=device,
        )

        val_mse = (
            validation[
                "overall"
            ][
                "mse"
            ]
        )

        val_r2 = (
            validation[
                "overall"
            ][
                "r2"
            ]
        )

        print(
            f"Epoch {epoch:03d}"
            f" | "
            f"train_mse="
            f"{train_mse:.6f}"
            f" | "
            f"val_mse="
            f"{val_mse:.6f}"
            f" | "
            f"val_r2="
            f"{val_r2:.4f}"
        )

        if (
            val_mse
            < best_val_mse
            - 1e-7
        ):

            best_val_mse = (
                val_mse
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if (
            patience_counter
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )

            break

    model.load_state_dict(
        best_state
    )

    return model


# ============================================================
# Pretty output
# ============================================================

def print_results(
    name,
    result,
):

    overall = result[
        "overall"
    ]

    print()
    print(
        name
    )

    print(
        "-" * 70
    )

    print(
        f"MSE:      "
        f"{overall['mse']:.6f}"
    )

    print(
        f"MAE:      "
        f"{overall['mae']:.6f}"
    )

    print(
        f"R2:       "
        f"{overall['r2']:.4f}"
    )

    print(
        f"Pearson:  "
        f"{overall['pearson']:.4f}"
    )

    print()

    print(
        "BY TIME INDEX"
    )

    print(
        f"{'t':>4} "
        f"{'MSE':>12} "
        f"{'R2':>10} "
        f"{'Pearson':>10}"
    )

    print(
        "-" * 44
    )

    for t, metrics in (
        result[
            "by_time"
        ].items()
    ):

        print(
            f"{t:4d} "
            f"{metrics['mse']:12.6f} "
            f"{metrics['r2']:10.4f} "
            f"{metrics['pearson']:10.4f}"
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
        "Device:",
        device,
    )

    train_dataset = (
        OnlineCriticDataset(
            DATA_DIR
            / "online_train.npz"
        )
    )

    val_dataset = (
        OnlineCriticDataset(
            DATA_DIR
            / "online_val.npz"
        )
    )

    test_dataset = (
        OnlineCriticDataset(
            DATA_DIR
            / "online_test.npz"
        )
    )

    print(
        "Train transitions:",
        len(train_dataset),
    )

    print(
        "Validation transitions:",
        len(val_dataset),
    )

    print(
        "Test transitions:",
        len(test_dataset),
    )

    print(
        "Token dimension:",
        train_dataset
        .tokens
        .shape[
            -1
        ],
    )

    print(
        "Global dimension:",
        train_dataset
        .global_features
        .shape[
            -1
        ],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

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

    # ========================================================
    # Train V(o)
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        "Training Prefix Value Critic V(o)"
    )

    print(
        "=" * 80
    )

    set_seed(
        SEED + 1
    )

    value_model = (
        PrefixValueCritic()
    )

    value_model = train_model(
        model=value_model,
        mode="V",
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    torch.save(
        value_model.state_dict(),
        RESULTS_DIR
        / "prefix_value_critic.pt",
    )

    value_val = evaluate(
        model=value_model,
        loader=val_loader,
        mode="V",
        device=device,
    )

    value_test = evaluate(
        model=value_model,
        loader=test_loader,
        mode="V",
        device=device,
    )

    print_results(
        "VALUE CRITIC VALIDATION",
        value_val,
    )

    print_results(
        "VALUE CRITIC TEST",
        value_test,
    )

    # ========================================================
    # Train Q(o,a)
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        "Training Prefix Q Critic Q(o,a)"
    )

    print(
        "=" * 80
    )

    set_seed(
        SEED + 2
    )

    q_model = (
        PrefixQCritic()
    )

    q_model = train_model(
        model=q_model,
        mode="Q",
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    torch.save(
        q_model.state_dict(),
        RESULTS_DIR
        / "prefix_q_critic.pt",
    )

    q_val = evaluate(
        model=q_model,
        loader=val_loader,
        mode="Q",
        device=device,
    )

    q_test = evaluate(
        model=q_model,
        loader=test_loader,
        mode="Q",
        device=device,
    )

    print_results(
        "Q CRITIC VALIDATION",
        q_val,
    )

    print_results(
        "Q CRITIC TEST",
        q_test,
    )

    # ========================================================
    # Final comparison
    # ========================================================

    print()
    print(
        "=" * 80
    )

    print(
        "FINAL TEST COMPARISON"
    )

    print(
        "=" * 80
    )

    print(
        f"{'Model':<20} "
        f"{'MSE':>12} "
        f"{'R2':>10} "
        f"{'Pearson':>10}"
    )

    print(
        "-" * 80
    )

    for name, result in (
        (
            "V(o)",
            value_test,
        ),
        (
            "Q(o,a)",
            q_test,
        ),
    ):

        metrics = result[
            "overall"
        ]

        print(
            f"{name:<20} "
            f"{metrics['mse']:12.6f} "
            f"{metrics['r2']:10.4f} "
            f"{metrics['pearson']:10.4f}"
        )


if __name__ == "__main__":
    main()