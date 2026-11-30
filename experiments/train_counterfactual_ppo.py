"""On-policy counterfactual advantage experiment for BAMO.
Run from BAMO root after placing this file in experiments/.
"""
import argparse
import copy
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bamo.envs.online_fidelity_env import OnlineFidelityEnv
from bamo.models.actor_critic import MemoryActorCritic
from bamo.rl.gae import compute_gae
from train_ppo import batch_observations, ppo_update, evaluate_budget
from evaluate_counterfactual_policy import (
    load_models, evaluate_policy, paired_bootstrap,
)

BUDGETS = (128, 192, 256, 320, 384, 448, 512, 576)
HORIZON = OnlineFidelityEnv.NUM_MEMORIES
NUM_ACTIONS = OnlineFidelityEnv.NUM_LEVELS
TRAIN_BASE = 160_000_000
VAL_BASE = 170_000_000
EVAL_BASE = 180_000_000
CHECKPOINT = ROOT / 'results/prefix_critic/prefix_value_critic.pt'
MODES = ('gae', 'cf', 'hybrid')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for(name):
    if name == 'auto':
        return torch.device('mps' if torch.backends.mps.is_available()
                            else 'cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clone_env(env):
    branch = copy.copy(env)
    branch.levels = env.levels.copy()
    # Other episode arrays and queries are read-only in OnlineFidelityEnv.
    return branch


def masked_center(q, probs, mask):
    """q, probs: [N, A]; illegal actions have zero probability."""
    q = np.where(mask, q, 0.0)
    probs = np.where(mask, probs, 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    v = (q * probs).sum(axis=1, keepdims=True)
    adv = np.where(mask, q - v, 0.0)
    assert np.allclose((adv * probs).sum(axis=1), 0.0, atol=1e-5)
    return adv


@torch.no_grad()
def counterfactual_q(model, envs, observations, device, rng, k, chunk):
    """All feasible first actions, K shared-random continuation rollouts.

    Hidden future memories and realized queries are shared within each episode.
    They are used by the simulator, never passed to the policy prematurely.
    Continuation policy is the unchanged stochastic rollout policy.
    """
    n = len(envs)
    t = envs[0].t
    mask = np.stack([o['action_mask'] for o in observations])
    q_sum = np.zeros((n, NUM_ACTIONS), dtype=np.float64)
    # Common random numbers across candidate actions, independent of main action.
    uniforms = rng.random((HORIZON - t - 1, n, k))
    branches, branch_obs, owners = [], [], []
    steps, forwards = 0, 0

    for i, env in enumerate(envs):
        for a in np.flatnonzero(mask[i]):
            for j in range(k):
                branch = clone_env(env)
                obs, reward, done, _ = branch.step(int(a))
                steps += 1
                if done:
                    q_sum[i, a] += reward
                else:
                    branches.append(branch)
                    branch_obs.append(obs)
                    owners.append((i, int(a), j))

    for depth in range(HORIZON - t - 1):
        next_branches, next_obs, next_owners = [], [], []
        for start in range(0, len(branches), chunk):
            stop = min(start + chunk, len(branches))
            batch = batch_observations(branch_obs[start:stop], device)
            logits, _ = model(**batch)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            forwards += 1
            for local, b in enumerate(range(start, stop)):
                i, a, j = owners[b]
                u = uniforms[depth, i, j]
                valid = np.flatnonzero(branch_obs[b]['action_mask'])
                # Sample using common uniform variate; guard against roundoff.
                action = int(valid[min(np.searchsorted(cdf[local, valid], u,
                                                     side='right'), len(valid)-1)])
                obs, reward, done, _ = branches[b].step(action)
                steps += 1
                if done:
                    q_sum[i, a] += reward
                else:
                    next_branches.append(branches[b])
                    next_obs.append(obs)
                    next_owners.append(owners[b])
        branches, branch_obs, owners = next_branches, next_obs, next_owners
    assert not branches
    q = q_sum / k
    assert np.isfinite(q).all() and np.all((q >= 0) & (q <= 1 + 1e-8))
    return q, steps, forwards


@torch.no_grad()
def collect(model, update, args, device, mode):
    model.eval()
    # Identical episode seeds and budget assignment across modes for a seed.
    budget_rng = np.random.default_rng(np.random.SeedSequence([args.seed, update, 1]))
    cf_rng = np.random.default_rng(np.random.SeedSequence([args.seed, update, 2]))
    budgets = np.tile(BUDGETS, args.num_envs // len(BUDGETS))
    budget_rng.shuffle(budgets)
    seeds = TRAIN_BASE + (update - 1) * args.num_envs + np.arange(args.num_envs)
    envs = [OnlineFidelityEnv(budget=int(b), seed=int(s)) for b, s in zip(budgets, seeds)]
    obs = [e.reset(seed=int(s), budget=int(b)) for e, b, s in zip(envs, budgets, seeds)]
    store = {key: [] for key in ('tokens', 'visible_mask', 'current_index',
             'global_features', 'action_mask', 'actions', 'log_probs', 'values',
             'rewards', 'dones')}
    cf_advantages = []
    cf_steps = cf_forwards = 0
    terminal_rewards, terminal_costs = [], []
    counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

    for t in range(HORIZON):
        batch = batch_observations(obs, device)
        logits, values = model(**batch)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        actions_np = actions.cpu().numpy()
        for key, val in batch.items():
            store[key].append(val)
        store['actions'].append(actions)
        store['log_probs'].append(log_probs)
        store['values'].append(values)

        if mode != 'gae':
            q, steps, forwards = counterfactual_q(model, envs, obs, device,
                                                  cf_rng, args.k, args.chunk)
            cf_steps += steps
            cf_forwards += forwards
            mask = batch['action_mask'].cpu().numpy()
            advantage = masked_center(q, dist.probs.cpu().numpy(), mask)
            cf_advantages.append(torch.as_tensor(advantage[np.arange(len(envs)), actions_np],
                                                dtype=torch.float32, device=device))
        next_obs, rewards, dones = [], [], []
        for env, action in zip(envs, actions_np):
            action = int(action)
            counts[action] += 1
            o, r, done, info = env.step(action)
            assert done == (t == HORIZON - 1)
            next_obs.append(o)
            rewards.append(r)
            dones.append(done)
            if done:
                assert info['total_cost'] <= env.initial_budget
                terminal_rewards.append(r)
                terminal_costs.append(info['total_cost'])
        store['rewards'].append(torch.tensor(rewards, dtype=torch.float32, device=device))
        store['dones'].append(torch.tensor(dones, dtype=torch.bool, device=device))
        obs = next_obs

    store = {key: torch.stack(val) for key, val in store.items()}
    gae, returns = compute_gae(store['rewards'], store['values'], store['dones'],
                               torch.zeros(args.num_envs, device=device),
                               gamma=1.0, gae_lambda=0.95)
    adv = gae
    cf_std = cf_corr = float('nan')
    if mode != 'gae':
        cf = torch.stack(cf_advantages)
        adv = cf if mode == 'cf' else (1 - args.alpha) * gae + args.alpha * cf
        g_np, c_np = gae.cpu().numpy().ravel(), cf.cpu().numpy().ravel()
        cf_std = float(c_np.std())
        if g_np.std() > 1e-8 and c_np.std() > 1e-8:
            cf_corr = float(np.corrcoef(g_np, c_np)[0, 1])
    # Keep the same critic target for all methods; isolate actor advantage.
    store['advantages'], store['returns'] = adv, returns
    flat = {key: val.reshape(HORIZON * args.num_envs, *val.shape[2:])
            for key, val in store.items()}
    return flat, dict(rollout_reward=float(np.mean(terminal_rewards)),
                      rollout_cost=float(np.mean(terminal_costs)),
                      main_steps=HORIZON * args.num_envs, cf_steps=cf_steps,
                      cf_forwards=cf_forwards, gae_std=float(gae.std(unbiased=False).item()),
                      cf_std=cf_std, cf_gae_correlation=cf_corr,
                      **{f'action_{a}_frequency': float(counts[a]/counts.sum())
                         for a in range(NUM_ACTIONS)})


def validation(model, args, device):
    seeds = list(range(VAL_BASE, VAL_BASE + args.val_episodes))
    return float(np.mean([evaluate_budget(model, b, seeds, device)['rewards'].mean()
                          for b in BUDGETS]))


def train(mode, args, device, out):
    seed_everything(args.seed)
    model = MemoryActorCritic()
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    model.critic.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    ckpt = out / f'{mode}.pt'
    best = validation(model, args, device)
    torch.save(model.state_dict(), ckpt)
    print(f'\n{mode.upper()} initial validation: {best:.4f}', flush=True)
    rows = []
    total_steps = 0
    start = time.perf_counter()
    for update in range(1, args.updates + 1):
        batch, stats = collect(model, update, args, device, mode)
        optim = ppo_update(model, optimizer, batch, device)
        total_steps += stats['main_steps'] + stats['cf_steps']
        row = dict(update=update, **stats, **optim, total_simulator_steps=total_steps,
                   elapsed_seconds=time.perf_counter()-start, validation_reward=float('nan'))
        if update % args.val_every == 0 or update == args.updates:
            score = validation(model, args, device)
            row['validation_reward'] = score
            if score > best:
                best = score
                torch.save(model.state_dict(), ckpt)
            print(f'{mode} validation: {score:.4f} | best: {best:.4f}', flush=True)
        rows.append(row)
        print(f'{mode} {update:03d} | reward={stats["rollout_reward"]:.4f} '
              f'| KL={optim["approx_kl"]:.5f} | entropy={optim["entropy"]:.4f} '
              f'| main={stats["main_steps"]} | branch={stats["cf_steps"]}', flush=True)
        if update % args.val_every == 0 or update == args.updates:
            save_csv(out / f'{mode}_history.csv', rows)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model


def final_eval(trained, args, device, out):
    seeds = list(range(EVAL_BASE, EVAL_BASE + args.eval_episodes))
    # Existing checkpoints are independent of these fresh evaluation episodes.
    old_models = load_models(device)
    references = ('Reserve Salience', 'Counterfactual Q', 'Ranking Q', 'PPO')
    methods = list(references) + list(trained)
    raw, summary = [], []
    aggregates = {name: [] for name in methods}
    for b in BUDGETS:
        results = {name: evaluate_policy(name, b, seeds, old_models, device)
                   for name in references}
        results.update({name: evaluate_budget(model, b, seeds, device)
                        for name, model in trained.items()})
        reserve = results['Reserve Salience']['rewards']
        print(f'\nBudget {b}', flush=True)
        for name, result in results.items():
            r, c = result['rewards'], result['costs']
            aggregates[name].append(r)
            comparison = paired_bootstrap(r, reserve)
            summary.append(dict(budget=b, method=name, mean_reward=float(r.mean()),
                                mean_cost=float(c.mean()), **comparison,
                                **{f'action_{a}_frequency': float(f) for a,f in enumerate(result['frequencies'])}))
            raw.extend(dict(episode_seed=s, budget=b, method=name, reward=float(x), cost=int(y))
                       for s,x,y in zip(seeds,r,c))
            print(f'{name:24s} reward={r.mean():.4f} cost={c.mean():.1f} '
                  f'L4={result["frequencies"][4]:.4f}', flush=True)
    aggregate = {name: np.stack(values).mean(axis=0) for name,values in aggregates.items()}
    pairs = []
    print('\nAGGREGATE POLICY PERFORMANCE')
    for name, r in aggregate.items():
        print(f'{name:24s} {r.mean():.5f}')
    print('\nPAIRED AGGREGATE COMPARISONS')
    for name in trained:
        for ref in ('gae', 'Reserve Salience', 'Ranking Q'):
            if ref == name or ref not in aggregate:
                continue
            stat = paired_bootstrap(aggregate[name], aggregate[ref])
            pairs.append(dict(method=name, baseline=ref, **stat))
            print(f'{name} vs {ref}: {stat["delta"]:+.5f} '
                  f'[{stat["ci_lower"]:.5f}, {stat["ci_upper"]:.5f}]')
    save_csv(out / 'policy_summary.csv', summary)
    save_csv(out / 'policy_episodes.csv', raw)
    save_csv(out / 'aggregate_comparisons.csv', pairs)
    for name, values in aggregates.items():
        plt.plot(BUDGETS, [x.mean() for x in values], marker='o', label=name)
    plt.xlabel('Memory Budget')
    plt.ylabel('Terminal Task Reward')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / 'budget_curve.png', dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--updates', type=int, default=150)
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--val-every', type=int, default=10)
    parser.add_argument('--val-episodes', type=int, default=32)
    parser.add_argument('--eval-episodes', type=int, default=400)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.updates, args.num_envs, args.k = 2, 8, 1
        args.val_every, args.val_episodes, args.eval_episodes = 1, 2, 4
    if (args.num_envs <= 0 or args.num_envs % len(BUDGETS) or args.k < 1
        or not 0 <= args.alpha <= 1 or min(args.chunk,args.updates,args.val_every,
                                           args.val_episodes,args.eval_episodes) < 1
        or args.eval_episodes < 2 or args.updates * args.num_envs >= VAL_BASE-TRAIN_BASE):
        parser.error('Invalid configuration; num-envs must be a positive multiple of 8.')
    device = device_for(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(1)
    modes = MODES if args.mode == 'all' else (args.mode,)
    tag = ('smoke_' if args.smoke else '') + f'seed_{args.seed}_u{args.updates}_n{args.num_envs}_k{args.k}_a{args.alpha}_{args.mode}'
    out = ROOT / 'results' / 'counterfactual_ppo' / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.txt').write_text(str(vars(args)), encoding='utf-8')
    print('Device:', device, '| Output:', out, flush=True)
    trained = {mode: train(mode, args, device, out) for mode in modes}
    final_eval(trained, args, device, out)
    print('Saved:', out)


if __name__ == '__main__':
    main()
