import copy
import csv
import json
import math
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
ACTIONABLE_THRESHOLD = 0.01

NUM_MEMORIES = 8
EMBED_DIM = 16

MAX_BUDGET = 576.0
MAX_MEMORY_AGE = 7.0
MAX_LEVEL = 3.0
MAX_DELTA_COST = 96.0
MAX_ADDED_FACTS = 3.0

BATCH_SIZE = 256

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 80
PATIENCE = 10

D_MODEL = 64
NUM_HEADS = 4
NUM_ATTENTION_BLOCKS = 2

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = (
    ROOT
    / "results"
    / "expected_utility"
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
# Load JSONL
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
# Feature construction
# ============================================================

def build_scalar_features(row):

    allocation = [
        float(level) / MAX_LEVEL
        for level in row["allocation"]
    ]

    features = [

        float(row["budget"])
        / MAX_BUDGET,

        float(row["remaining_budget"])
        / MAX_BUDGET,

        float(row["observed_salience"]),

        float(row["memory_age"])
        / MAX_MEMORY_AGE,

        float(row["from_level"])
        / MAX_LEVEL,

        float(row["to_level"])
        / MAX_LEVEL,

        float(row["delta_cost"])
        / MAX_DELTA_COST,

        float(row["added_fact_count"])
        / MAX_ADDED_FACTS,
    ]

    features.extend(
        allocation
    )

    return np.asarray(
        features,
        dtype=np.float32,
    )


def build_pooled_embedding_features(row):

    scalar = build_scalar_features(
        row
    )

    candidate_embedding = np.asarray(
        row["memory_embedding"],
        dtype=np.float32,
    )

    all_embeddings = np.asarray(
        row["all_memory_embeddings"],
        dtype=np.float32,
    )

    mean_embedding = np.mean(
        all_embeddings,
        axis=0,
    )

    return np.concatenate(
        [
            scalar,
            candidate_embedding,
            mean_embedding,
        ]
    ).astype(
        np.float32
    )


def build_memory_tokens(row):

    embeddings = np.asarray(
        row["all_memory_embeddings"],
        dtype=np.float32,
    )

    salience = np.asarray(
        row["all_memory_salience"],
        dtype=np.float32,
    )

    allocation = np.asarray(
        row["allocation"],
        dtype=np.float32,
    )

    tokens = []

    for memory_index in range(
        NUM_MEMORIES
    ):

        memory_age = (
            NUM_MEMORIES
            - 1
            - memory_index
        )

        extra_features = np.asarray(
            [
                salience[memory_index],

                memory_age
                / MAX_MEMORY_AGE,

                allocation[memory_index]
                / MAX_LEVEL,
            ],
            dtype=np.float32,
        )

        token = np.concatenate(
            [
                embeddings[memory_index],
                extra_features,
            ]
        )

        tokens.append(
            token
        )

    return np.stack(
        tokens
    ).astype(
        np.float32
    )


def build_action_features(row):

    return np.asarray(
        [
            float(row["budget"])
            / MAX_BUDGET,

            float(row["remaining_budget"])
            / MAX_BUDGET,

            float(row["from_level"])
            / MAX_LEVEL,

            float(row["to_level"])
            / MAX_LEVEL,

            float(row["delta_cost"])
            / MAX_DELTA_COST,

            float(row["added_fact_count"])
            / MAX_ADDED_FACTS,
        ],
        dtype=np.float32,
    )


# ============================================================
# Dataset
# ============================================================

class StructuredDataset(Dataset):

    def __init__(
        self,
        rows,
    ):

        self.rows = rows

        self.scalar_features = np.stack(
            [
                build_scalar_features(row)
                for row in rows
            ]
        )

        self.pooled_features = np.stack(
            [
                build_pooled_embedding_features(row)
                for row in rows
            ]
        )

        self.memory_tokens = np.stack(
            [
                build_memory_tokens(row)
                for row in rows
            ]
        )

        self.action_features = np.stack(
            [
                build_action_features(row)
                for row in rows
            ]
        )

        self.candidate_indices = np.asarray(
            [
                row["memory_index"]
                for row in rows
            ],
            dtype=np.int64,
        )

        self.targets = np.asarray(
            [
                row["delta_reward"]
                for row in rows
            ],
            dtype=np.float32,
        )

    def __len__(self):

        return len(
            self.rows
        )

    def __getitem__(
        self,
        index,
    ):

        return {
            "scalar": torch.tensor(
                self.scalar_features[index],
                dtype=torch.float32,
            ),

            "pooled": torch.tensor(
                self.pooled_features[index],
                dtype=torch.float32,
            ),

            "tokens": torch.tensor(
                self.memory_tokens[index],
                dtype=torch.float32,
            ),

            "action": torch.tensor(
                self.action_features[index],
                dtype=torch.float32,
            ),

            "candidate_index": torch.tensor(
                self.candidate_indices[index],
                dtype=torch.long,
            ),

            "target": torch.tensor(
                self.targets[index],
                dtype=torch.float32,
            ),
        }


# ============================================================
# Standard MLP
# ============================================================

class MLP(nn.Module):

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
# Multi-Head Self-Attention
# ============================================================

class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
    ):

        super().__init__()

        if (
            d_model
            % num_heads
            != 0
        ):
            raise ValueError(
                "d_model must be divisible "
                "by num_heads"
            )

        self.d_model = d_model

        self.num_heads = num_heads

        self.head_dim = (
            d_model
            // num_heads
        )

        # One matrix creates Q, K and V.
        #
        # [d_model]
        #      ↓
        # [3 * d_model]

        self.qkv_projection = nn.Linear(
            d_model,
            3 * d_model,
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
        )

        self.dropout = nn.Dropout(
            0.10
        )

    def forward(
        self,
        x,
    ):

        # x:
        #
        # [batch, memories, d_model]

        batch_size = x.size(0)

        num_memories = x.size(1)

        qkv = self.qkv_projection(
            x
        )

        # [B, N, 3D]
        #
        # ->
        #
        # [B, N, 3, H, Dh]

        qkv = qkv.view(
            batch_size,
            num_memories,
            3,
            self.num_heads,
            self.head_dim,
        )

        # ->
        #
        # [3, B, H, N, Dh]

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4,
        )

        query = qkv[0]
        key = qkv[1]
        value = qkv[2]

        # query:
        # [B, H, N, Dh]
        #
        # key transpose:
        # [B, H, Dh, N]
        #
        # scores:
        # [B, H, N, N]

        scores = torch.matmul(
            query,
            key.transpose(
                -2,
                -1,
            ),
        )

        scores = (
            scores
            / math.sqrt(
                self.head_dim
            )
        )

        attention_weights = (
            torch.softmax(
                scores,
                dim=-1,
            )
        )

        attention_weights = (
            self.dropout(
                attention_weights
            )
        )

        # [B, H, N, N]
        #
        # @
        #
        # [B, H, N, Dh]
        #
        # ->
        #
        # [B, H, N, Dh]

        context = torch.matmul(
            attention_weights,
            value,
        )

        # ->
        #
        # [B, N, H, Dh]

        context = context.transpose(
            1,
            2,
        )

        context = (
            context
            .contiguous()
            .view(
                batch_size,
                num_memories,
                self.d_model,
            )
        )

        output = (
            self.output_projection(
                context
            )
        )

        return output


# ============================================================
# Transformer-style interaction block
# ============================================================

class InteractionBlock(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
    ):

        super().__init__()

        self.norm1 = nn.LayerNorm(
            d_model
        )

        self.attention = (
            MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
            )
        )

        self.norm2 = nn.LayerNorm(
            d_model
        )

        self.feed_forward = nn.Sequential(

            nn.Linear(
                d_model,
                4 * d_model,
            ),

            nn.GELU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                4 * d_model,
                d_model,
            ),

            nn.Dropout(
                0.10
            ),
        )

    def forward(
        self,
        x,
    ):

        # Pre-LayerNorm attention
        x = (
            x
            + self.attention(
                self.norm1(x)
            )
        )

        # Feed-forward residual
        x = (
            x
            + self.feed_forward(
                self.norm2(x)
            )
        )

        return x


# ============================================================
# Interaction-aware utility predictor
# ============================================================

class InteractionAwarePredictor(nn.Module):

    def __init__(
        self,
        token_dim,
        action_dim,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_blocks=NUM_ATTENTION_BLOCKS,
    ):

        super().__init__()

        self.input_projection = nn.Linear(
            token_dim,
            d_model,
        )

        self.blocks = nn.ModuleList(
            [
                InteractionBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                )
                for _ in range(
                    num_blocks
                )
            ]
        )

        # Candidate representation
        # +
        # pooled episode representation
        # +
        # action features

        head_input_dim = (
            d_model
            + d_model
            + action_dim
        )

        self.utility_head = nn.Sequential(

            nn.LayerNorm(
                head_input_dim
            ),

            nn.Linear(
                head_input_dim,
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

            nn.Linear(
                64,
                1,
            ),
        )

    def forward(
        self,
        tokens,
        candidate_index,
        action_features,
    ):

        # tokens:
        #
        # [B, 8, 19]

        hidden = (
            self.input_projection(
                tokens
            )
        )

        # ->
        #
        # [B, 8, 64]

        for block in self.blocks:

            hidden = block(
                hidden
            )

        batch_size = hidden.size(
            0
        )

        batch_indices = torch.arange(
            batch_size,
            device=hidden.device,
        )

        # Contextual representation
        # of the candidate memory.

        candidate_hidden = hidden[
            batch_indices,
            candidate_index,
        ]

        # Global episode representation.

        global_hidden = torch.mean(
            hidden,
            dim=1,
        )

        features = torch.cat(
            [
                candidate_hidden,
                global_hidden,
                action_features,
            ],
            dim=-1,
        )

        prediction = (
            self.utility_head(
                features
            )
            .squeeze(-1)
        )

        return prediction


# ============================================================
# Forward helper
# ============================================================

def forward_model(
    model,
    batch,
    mode,
    device,
):

    if mode == "scalar":

        return model(
            batch["scalar"].to(
                device
            )
        )

    if mode == "pooled":

        return model(
            batch["pooled"].to(
                device
            )
        )

    if mode == "attention":

        return model(
            tokens=batch[
                "tokens"
            ].to(device),

            candidate_index=batch[
                "candidate_index"
            ].to(device),

            action_features=batch[
                "action"
            ].to(device),
        )

    raise ValueError(
        f"Unknown mode: {mode}"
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
            (
                targets
                - predictions
            ) ** 2
        )
    )

    ss_tot = float(
        np.sum(
            (
                targets
                - target_mean
            ) ** 2
        )
    )

    r2 = (
        1.0
        - ss_res / ss_tot
        if ss_tot > 0
        else 0.0
    )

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
# Improved decision metrics
# ============================================================

def decision_metrics(
    rows,
    predictions,
):

    groups = defaultdict(
        list
    )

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

    all_regrets = []

    actionable_regrets = []

    actionable_optimal_hits = []

    actionable_positive_hits = []

    reward_capture = []

    actionable_states = 0

    for indices in groups.values():

        true_values = np.asarray(
            [
                rows[index][
                    "delta_reward"
                ]
                for index
                in indices
            ]
        )

        predicted_values = np.asarray(
            [
                predictions[index]
                for index
                in indices
            ]
        )

        predicted_choice = int(
            np.argmax(
                predicted_values
            )
        )

        chosen_true = float(
            true_values[
                predicted_choice
            ]
        )

        best_true = float(
            np.max(
                true_values
            )
        )

        regret = (
            best_true
            - chosen_true
        )

        all_regrets.append(
            regret
        )

        # ----------------------------------------
        # Only evaluate meaningful decision states
        # when at least one action has positive
        # counterfactual utility.
        # ----------------------------------------

        if best_true <= ACTIONABLE_THRESHOLD:
            continue

        actionable_states += 1

        actionable_regrets.append(
            regret
        )

        actionable_optimal_hits.append(
            float(
                chosen_true
                >= best_true
                - 1e-12
            )
        )

        actionable_positive_hits.append(
            float(
                chosen_true > 0
            )
        )

        reward_capture.append(
            chosen_true
            / best_true
        )

    return {

        "num_states": len(
            groups
        ),

        "num_actionable_states": (
            actionable_states
        ),

        "all_state_regret": float(
            np.mean(
                all_regrets
            )
        ),

        "actionable_top1": float(
            np.mean(
                actionable_optimal_hits
            )
        )
        if actionable_optimal_hits
        else 0.0,

        "positive_action_rate": float(
            np.mean(
                actionable_positive_hits
            )
        )
        if actionable_positive_hits
        else 0.0,

        "actionable_regret": float(
            np.mean(
                actionable_regrets
            )
        )
        if actionable_regrets
        else 0.0,

        "reward_capture": float(
            np.mean(
                reward_capture
            )
        )
        if reward_capture
        else 0.0,
    }


# ============================================================
# Prediction
# ============================================================

@torch.no_grad()
def predict(
    model,
    dataset,
    mode,
    device,
):

    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
    )

    model.eval()

    outputs = []

    for batch in loader:

        prediction = (
            forward_model(
                model=model,
                batch=batch,
                mode=mode,
                device=device,
            )
        )

        outputs.extend(
            prediction
            .cpu()
            .numpy()
        )

    return np.asarray(
        outputs
    )


# ============================================================
# Train one model
# ============================================================

def train_model(
    name,
    model,
    mode,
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

    no_improvement = 0

    train_history = []
    val_history = []

    print()
    print(
        "=" * 70
    )

    print(
        f"Training: {name}"
    )

    print(
        "=" * 70
    )

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        model.train()

        total_loss = 0.0
        total_examples = 0

        for batch in train_loader:

            target = batch[
                "target"
            ].to(device)

            optimizer.zero_grad()

            prediction = (
                forward_model(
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

            loss.backward()

            optimizer.step()

            batch_size = target.size(
                0
            )

            total_loss += (
                loss.item()
                * batch_size
            )

            total_examples += (
                batch_size
            )

        train_mse = (
            total_loss
            / total_examples
        )

        val_predictions = predict(
            model=model,
            dataset=val_dataset,
            mode=mode,
            device=device,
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
            f"Epoch {epoch:03d} | "
            f"train_mse="
            f"{train_mse:.6f} | "
            f"val_mse="
            f"{val_mse:.6f} | "
            f"val_r2="
            f"{val_metrics['r2']:.3f}"
        )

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

            no_improvement = 0

        else:

            no_improvement += 1

        if (
            no_improvement
            >= PATIENCE
        ):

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
# Evaluate
# ============================================================

def evaluate(
    model,
    mode,
    dataset,
    device,
):

    predictions = predict(
        model=model,
        dataset=dataset,
        mode=mode,
        device=device,
    )

    regression = (
        regression_metrics(
            dataset.targets,
            predictions,
        )
    )

    decision = (
        decision_metrics(
            dataset.rows,
            predictions,
        )
    )

    return (
        regression,
        decision,
        predictions,
    )


# ============================================================
# Print results
# ============================================================

def print_results(
    model_name,
    split_name,
    regression,
    decision,
):

    print()
    print(
        f"{model_name} "
        f"{split_name}"
    )

    print(
        "-" * 60
    )

    print(
        f"MSE:                   "
        f"{regression['mse']:.6f}"
    )

    print(
        f"MAE:                   "
        f"{regression['mae']:.6f}"
    )

    print(
        f"R2:                    "
        f"{regression['r2']:.4f}"
    )

    print(
        f"Pearson:               "
        f"{regression['pearson']:.4f}"
    )

    print(
        f"States:                "
        f"{decision['num_states']}"
    )

    print(
        f"Actionable states:     "
        f"{decision['num_actionable_states']}"
    )

    print(
        f"Actionable Top-1:      "
        f"{decision['actionable_top1']:.4f}"
    )

    print(
        f"Positive-action rate:  "
        f"{decision['positive_action_rate']:.4f}"
    )

    print(
        f"Actionable regret:     "
        f"{decision['actionable_regret']:.6f}"
    )

    print(
        f"Reward capture:        "
        f"{decision['reward_capture']:.4f}"
    )


# ============================================================
# Save comparison
# ============================================================

def save_comparison(
    rows,
):

    path = (
        RESULTS_DIR
        / "interaction_model_comparison.csv"
    )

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

        writer.writerows(
            rows
        )

    print()
    print(
        f"Saved comparison: {path}"
    )


# ============================================================
# Plot validation curves
# ============================================================

def plot_histories(
    histories,
):

    plt.figure(
        figsize=(9, 5.5)
    )

    for name, history in (
        histories.items()
    ):

        epochs = range(
            1,
            len(
                history["val"]
            ) + 1,
        )

        plt.plot(
            epochs,
            history["val"],
            label=name,
        )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Validation MSE"
    )

    plt.title(
        "Utility Model Comparison"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR
        / "interaction_model_loss.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
    )

    print(
        f"Saved figure: {output_path}"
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
        / "expected_train.jsonl"
    )

    val_rows = read_jsonl(
        DATA_DIR
        / "expected_val.jsonl"
    )

    test_rows = read_jsonl(
        DATA_DIR
        / "expected_test.jsonl"
    )

    train_dataset = (
        StructuredDataset(
            train_rows
        )
    )

    val_dataset = (
        StructuredDataset(
            val_rows
        )
    )

    test_dataset = (
        StructuredDataset(
            test_rows
        )
    )

    scalar_dim = (
        train_dataset
        .scalar_features
        .shape[1]
    )

    pooled_dim = (
        train_dataset
        .pooled_features
        .shape[1]
    )

    token_dim = (
        train_dataset
        .memory_tokens
        .shape[2]
    )

    action_dim = (
        train_dataset
        .action_features
        .shape[1]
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

    print(
        f"Scalar dimension: "
        f"{scalar_dim}"
    )

    print(
        f"Pooled dimension: "
        f"{pooled_dim}"
    )

    print(
        f"Memory token dimension: "
        f"{token_dim}"
    )

    models = [

        (
            "Scalar MLP",
            "scalar",
            MLP(
                input_dim=scalar_dim
            ),
        ),

        (
            "Embedding MLP",
            "pooled",
            MLP(
                input_dim=pooled_dim
            ),
        ),

        (
            "Self-Attention",
            "attention",
            InteractionAwarePredictor(
                token_dim=token_dim,
                action_dim=action_dim,
            ),
        ),
    ]

    comparison_rows = []

    histories = {}

    for model_index, (
        model_name,
        mode,
        model,
    ) in enumerate(
        models
    ):

        # Different but deterministic
        # initialization for each model.

        set_seed(
            SEED
            + model_index
        )

        model = model.to(
            device
        )

        (
            model,
            train_history,
            val_history,
        ) = train_model(
            name=model_name,
            model=model,
            mode=mode,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            device=device,
        )

        histories[
            model_name
        ] = {
            "train": train_history,
            "val": val_history,
        }

        (
            val_regression,
            val_decision,
            _,
        ) = evaluate(
            model=model,
            mode=mode,
            dataset=val_dataset,
            device=device,
        )

        (
            test_regression,
            test_decision,
            _,
        ) = evaluate(
            model=model,
            mode=mode,
            dataset=test_dataset,
            device=device,
        )

        print_results(
            model_name,
            "VALIDATION",
            val_regression,
            val_decision,
        )

        print_results(
            model_name,
            "TEST",
            test_regression,
            test_decision,
        )

        comparison_rows.append(
            {
                "model": model_name,

                "val_mse": (
                    val_regression[
                        "mse"
                    ]
                ),

                "val_r2": (
                    val_regression[
                        "r2"
                    ]
                ),

                "val_pearson": (
                    val_regression[
                        "pearson"
                    ]
                ),

                "val_actionable_top1": (
                    val_decision[
                        "actionable_top1"
                    ]
                ),

                "val_reward_capture": (
                    val_decision[
                        "reward_capture"
                    ]
                ),

                "test_mse": (
                    test_regression[
                        "mse"
                    ]
                ),

                "test_r2": (
                    test_regression[
                        "r2"
                    ]
                ),

                "test_pearson": (
                    test_regression[
                        "pearson"
                    ]
                ),

                "test_actionable_top1": (
                    test_decision[
                        "actionable_top1"
                    ]
                ),

                "test_reward_capture": (
                    test_decision[
                        "reward_capture"
                    ]
                ),
            }
        )

        checkpoint_name = (
            model_name
            .lower()
            .replace(
                " ",
                "_",
            )
        )

        checkpoint_path = (
            RESULTS_DIR
            / (
                checkpoint_name
                + ".pt"
            )
        )

        torch.save(
            model.state_dict(),
            checkpoint_path,
        )

    save_comparison(
        comparison_rows
    )

    plot_histories(
        histories
    )

    print()
    print(
        "=" * 90
    )

    print(
        "FINAL COMPARISON"
    )

    print(
        "=" * 90
    )

    print(
        f"{'Model':20s} "
        f"{'Test R2':>10s} "
        f"{'Pearson':>10s} "
        f"{'Act.Top1':>10s} "
        f"{'Capture':>10s}"
    )

    print(
        "-" * 90
    )

    for row in comparison_rows:

        print(
            f"{row['model']:20s} "
            f"{row['test_r2']:10.4f} "
            f"{row['test_pearson']:10.4f} "
            f"{row['test_actionable_top1']:10.4f} "
            f"{row['test_reward_capture']:10.4f}"
        )


if __name__ == "__main__":
    main()