import torch
import torch.nn as nn

from torch.distributions import Categorical

from bamo.models.prefix_critic import PrefixValueCritic


class MemoryActorCritic(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        self.critic = PrefixValueCritic(
            dropout=0.0
        )

        hidden_dim = self.critic.encoder.output_dim

        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_actions),
        )

        nn.init.orthogonal_(
            self.actor_head[-1].weight,
            gain=0.01,
        )

        nn.init.zeros_(
            self.actor_head[-1].bias
        )

    def forward(
        self,
        tokens,
        visible_mask,
        current_index,
        global_features,
        action_mask,
    ):

        representation = self.critic.encoder(
            tokens=tokens,
            visible_mask=visible_mask,
            current_index=current_index,
            global_features=global_features,
        )

        logits = self.actor_head(
            representation
        )

        logits = logits.masked_fill(
            ~action_mask,
            -1e9,
        )

        value = self.critic.value_head(
            representation
        ).squeeze(-1)

        return logits, value

    def get_action_and_value(
        self,
        tokens,
        visible_mask,
        current_index,
        global_features,
        action_mask,
        action=None,
        deterministic=False,
    ):

        logits, value = self.forward(
            tokens=tokens,
            visible_mask=visible_mask,
            current_index=current_index,
            global_features=global_features,
            action_mask=action_mask,
        )

        distribution = Categorical(
            logits=logits
        )

        if action is None:

            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = distribution.sample()

        log_probability = distribution.log_prob(
            action
        )

        entropy = distribution.entropy()

        return (
            action,
            log_probability,
            entropy,
            value,
        )