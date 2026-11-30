import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Multi-head self-attention
# ============================================================

class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model=64,
        num_heads=4,
    ):

        super().__init__()

        if (
            d_model
            % num_heads
            != 0
        ):
            raise ValueError(
                "d_model must be divisible "
                "by num_heads."
            )

        self.d_model = d_model
        self.num_heads = num_heads

        self.head_dim = (
            d_model
            // num_heads
        )

        self.qkv = nn.Linear(
            d_model,
            3 * d_model,
        )

        self.out = nn.Linear(
            d_model,
            d_model,
        )

    def forward(
        self,
        x,
        visible_mask,
    ):

        batch_size, num_tokens, _ = (
            x.shape
        )

        qkv = self.qkv(
            x
        )

        qkv = qkv.view(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            self.head_dim,
        )

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4,
        )

        q = qkv[0]
        k = qkv[1]
        v = qkv[2]

        # ----------------------------------------------------
        # Scaled dot-product attention
        #
        # [B, H, N, Dh]
        #       @
        # [B, H, Dh, N]
        #
        # ->
        #
        # [B, H, N, N]
        # ----------------------------------------------------

        scores = (
            q
            @ k.transpose(
                -2,
                -1,
            )
        )

        scores = (
            scores
            / math.sqrt(
                self.head_dim
            )
        )

        # ----------------------------------------------------
        # Future memories are hidden.
        #
        # visible_mask:
        # [B, N]
        #
        # key_mask:
        # [B, 1, 1, N]
        # ----------------------------------------------------

        key_mask = (
            visible_mask[
                :,
                None,
                None,
                :
            ]
        )

        scores = scores.masked_fill(
            ~key_mask,
            -1e9,
        )

        attention = F.softmax(
            scores,
            dim=-1,
        )

        output = (
            attention
            @ v
        )

        output = output.transpose(
            1,
            2,
        ).contiguous()

        output = output.view(
            batch_size,
            num_tokens,
            self.d_model,
        )

        output = self.out(
            output
        )

        return output


# ============================================================
# Transformer-style interaction block
# ============================================================

class InteractionBlock(nn.Module):

    def __init__(
        self,
        d_model=64,
        num_heads=4,
        dropout=0.1,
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

        self.ffn = nn.Sequential(
            nn.Linear(
                d_model,
                4 * d_model,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                4 * d_model,
                d_model,
            ),
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x,
        visible_mask,
    ):

        attention_output = (
            self.attention(
                self.norm1(x),
                visible_mask,
            )
        )

        x = (
            x
            + self.dropout(
                attention_output
            )
        )

        ffn_output = self.ffn(
            self.norm2(x)
        )

        x = (
            x
            + self.dropout(
                ffn_output
            )
        )

        # Keep invisible future-token
        # representations exactly zero.
        x = (
            x
            * visible_mask[
                :,
                :,
                None,
            ].float()
        )

        return x


# ============================================================
# Prefix encoder
# ============================================================

class PrefixEncoder(nn.Module):

    def __init__(
        self,
        token_dim=26,
        global_dim=12,
        d_model=64,
        num_heads=4,
        num_blocks=2,
        num_memories=8,
        dropout=0.1,
    ):

        super().__init__()

        self.d_model = (
            d_model
        )

        self.num_memories = (
            num_memories
        )

        self.input_projection = (
            nn.Linear(
                token_dim,
                d_model,
            )
        )

        # ----------------------------------------------------
        # Memory order matters in the online setting.
        #
        # m1 and m8 should not be positionally identical.
        # ----------------------------------------------------

        self.position_embedding = (
            nn.Embedding(
                num_memories,
                d_model,
            )
        )

        self.blocks = nn.ModuleList(
            [
                InteractionBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(
                    num_blocks
                )
            ]
        )

        self.output_norm = (
            nn.LayerNorm(
                d_model
            )
        )

        # contextual current token
        # + global prefix representation
        # + scalar global features
        self.output_dim = (
            2 * d_model
            + global_dim
        )

    def forward(
        self,
        tokens,
        visible_mask,
        current_index,
        global_features,
    ):

        batch_size, num_tokens, _ = (
            tokens.shape
        )

        x = self.input_projection(
            tokens
        )

        positions = torch.arange(
            num_tokens,
            device=x.device,
        )

        position_embedding = (
            self.position_embedding(
                positions
            )
        )

        x = (
            x
            + position_embedding[
                None,
                :,
                :
            ]
        )

        # Future tokens must remain invisible.
        x = (
            x
            * visible_mask[
                :,
                :,
                None,
            ].float()
        )

        for block in self.blocks:

            x = block(
                x=x,
                visible_mask=(
                    visible_mask
                ),
            )

        x = self.output_norm(
            x
        )

        # ----------------------------------------------------
        # Representation of current arriving memory
        # ----------------------------------------------------

        batch_indices = torch.arange(
            batch_size,
            device=x.device,
        )

        current_representation = (
            x[
                batch_indices,
                current_index,
            ]
        )

        # ----------------------------------------------------
        # Masked mean over visible prefix
        # ----------------------------------------------------

        mask = (
            visible_mask[
                :,
                :,
                None,
            ].float()
        )

        summed = (
            x
            * mask
        ).sum(
            dim=1
        )

        count = mask.sum(
            dim=1
        ).clamp(
            min=1.0
        )

        global_representation = (
            summed
            / count
        )

        representation = torch.cat(
            [
                current_representation,
                global_representation,
                global_features,
            ],
            dim=-1,
        )

        return representation


# ============================================================
# State-value critic V(o)
# ============================================================

class PrefixValueCritic(nn.Module):

    def __init__(
        self,
        token_dim=26,
        global_dim=12,
        d_model=64,
        num_heads=4,
        num_blocks=2,
        dropout=0.1,
    ):

        super().__init__()

        self.encoder = PrefixEncoder(
            token_dim=token_dim,
            global_dim=global_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_blocks=num_blocks,
            dropout=dropout,
        )

        hidden_dim = (
            self.encoder.output_dim
        )

        self.value_head = nn.Sequential(
            nn.Linear(
                hidden_dim,
                128,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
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
        visible_mask,
        current_index,
        global_features,
    ):

        representation = (
            self.encoder(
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
        )

        value = self.value_head(
            representation
        )

        return value.squeeze(
            -1
        )


# ============================================================
# Action-value critic Q(o, a)
# ============================================================

class PrefixQCritic(nn.Module):

    def __init__(
        self,
        token_dim=26,
        global_dim=12,
        num_actions=5,
        d_model=64,
        num_heads=4,
        num_blocks=2,
        dropout=0.1,
    ):

        super().__init__()

        self.num_actions = (
            num_actions
        )

        self.encoder = PrefixEncoder(
            token_dim=token_dim,
            global_dim=global_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_blocks=num_blocks,
            dropout=dropout,
        )

        # one-hot action
        # + normalized action cost
        action_feature_dim = (
            num_actions
            + 1
        )

        hidden_dim = (
            self.encoder.output_dim
            + action_feature_dim
        )

        self.q_head = nn.Sequential(
            nn.Linear(
                hidden_dim,
                128,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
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
        visible_mask,
        current_index,
        global_features,
        action,
        action_cost,
    ):

        representation = (
            self.encoder(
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
        )

        action_one_hot = F.one_hot(
            action,
            num_classes=(
                self.num_actions
            ),
        ).float()

        action_features = torch.cat(
            [
                action_one_hot,
                action_cost[
                    :,
                    None
                ],
            ],
            dim=-1,
        )

        representation = torch.cat(
            [
                representation,
                action_features,
            ],
            dim=-1,
        )

        q_value = self.q_head(
            representation
        )

        return q_value.squeeze(
            -1
        )