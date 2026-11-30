import torch


def compute_gae(
    rewards,
    values,
    dones,
    last_value,
    gamma=1.0,
    gae_lambda=0.95,
):
    """
    Inputs:
        rewards:    [T, N]
        values:     [T, N]
        dones:      [T, N]
        last_value: [N]

    Outputs:
        advantages: [T, N]
        returns:    [T, N]
    """

    advantages = torch.zeros_like(rewards)

    last_advantage = torch.zeros_like(last_value)

    horizon = rewards.shape[0]

    for t in reversed(range(horizon)):

        if t == horizon - 1:
            next_value = last_value
        else:
            next_value = values[t + 1]

        nonterminal = 1.0 - dones[t].float()

        delta = (
            rewards[t]
            + gamma * next_value * nonterminal
            - values[t]
        )

        last_advantage = (
            delta
            + gamma
            * gae_lambda
            * nonterminal
            * last_advantage
        )

        advantages[t] = last_advantage

    returns = advantages + values

    return advantages, returns