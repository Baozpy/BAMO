"""NLVR2 utility training smoke test. No network, no VLM calls.

Inputs: memory_manifest.json (features/costs), counterfactual_labels.csv (targets).
Images are observed before an offline allocation decision. This is not an online policy.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
MODES = ("discard", "low", "medium")
ACTIONS = np.array(list(itertools.product(range(3), repeat=2)), dtype=np.int64)
EDGES = [(i, j) for i, j in itertools.combinations(range(9), 2)
         if np.count_nonzero(ACTIONS[i] != ACTIONS[j]) == 1]
PAIRS = list(itertools.combinations(range(9), 2))
BUDGETS = (0.0, .05, .10, .25, .50, 1.0)


def image_features(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Image hash mismatch: {path}")
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        x = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    # 48 spatial RGB means + 24 histogram bins + 6 global RGB moments + 4 geometry/texture.
    spatial = x.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).reshape(-1)
    hist = np.concatenate([np.histogram(x[:, :, c], bins=8, range=(0, 1))[0] / 4096 for c in range(3)])
    gray = x.mean(axis=2)
    geometry = [math.log1p(width) / 10, math.log1p(height) / 10,
                np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean()]
    return np.concatenate([spatial, hist, x.mean(axis=(0, 1)), x.std(axis=(0, 1)), geometry]).astype(np.float32)


def load_data(source):
    manifest = json.loads((source / "memory_manifest.json").read_text())
    entries = {m["sample_id"]: m for m in manifest}
    if len(entries) != len(manifest):
        raise ValueError("Duplicate manifest IDs")
    labels = {}
    with (source / "counterfactual_labels.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            a = (MODES.index(row["action_1"]), MODES.index(row["action_2"]))
            group = labels.setdefault(row["sample_id"], {})
            if a in group:
                raise ValueError("Duplicate label")
            r = int(row["reward"])
            if r not in (0, 1):
                raise ValueError("Invalid reward")
            group[a] = (r, int(row["memory_bytes"]))
    ids = sorted(labels)
    features, costs, rewards, groups = [], [], [], []
    for sid in ids:
        entry = entries[sid]
        images = entry["images"]
        if [m["field"] for m in images] != ["image0", "image1"]:
            raise ValueError(f"Invalid image order: {sid}")
        if set(labels[sid]) != set(map(tuple, ACTIONS)):
            raise ValueError(f"Incomplete reward table: {sid}")
        features.append([image_features(Path(m["path"]), m["sha256"]) for m in images])
        c = np.array([[m["costs_bytes"][a] for a in MODES] for m in images], dtype=np.int64)
        if np.any(c < 0) or np.any(c[:, 0] != 0):
            raise ValueError(f"Invalid costs: {sid}")
        costs.append(c)
        r = []
        for a, b in ACTIONS:
            reward, reported = labels[sid][(a, b)]
            if reported != c[0, a] + c[1, b]:
                raise ValueError(f"Cost mismatch: {sid}")
            r.append(reward)
        rewards.append(r)
        # Connected components: any shared image or source group stays in one split.
        groups.append(["group:" + entry["source_group_hint"]] + ["image:" + m["sha256"] for m in images])
    if not ids:
        raise ValueError("No complete labels")
    return ids, np.asarray(features), np.asarray(costs), np.asarray(rewards, dtype=np.float32), groups


def grouped_split(groups, seed):
    parent = list(range(len(groups)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, keys in enumerate(groups):
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    components = {}
    for i in range(len(groups)):
        components.setdefault(find(i), []).append(i)
    parts = list(components.values())
    if len(parts) < 3:
        raise ValueError("Need at least three disjoint image/source groups")
    rng = np.random.default_rng(seed)
    rng.shuffle(parts)
    n = len(parts)
    n_test = max(1, round(n * .2))
    n_val = max(1, round(n * .15))
    return {name: np.array(sorted(i for part in p for i in part), dtype=int)
            for name, p in [("train", parts[n_test+n_val:]), ("val", parts[:n_val]),
                            ("test", parts[n_val:n_val+n_test])]}


def build_tokens(features, costs, train_idx):
    train = features[train_idx].reshape(-1, features.shape[-1])
    mean = train.mean(axis=0)
    std = np.maximum(train.std(axis=0), .01)
    features = (features - mean) / std
    n = len(features)
    # Each candidate contains both pre-decision observations, with distinct role IDs.
    z = np.broadcast_to(features[:, None], (n, 9, 2, features.shape[-1]))
    action = np.broadcast_to(np.eye(3, dtype=np.float32)[ACTIONS][None], (n, 9, 2, 3))
    role = np.broadcast_to(np.eye(2, dtype=np.float32)[None, None], (n, 9, 2, 2))
    selected_costs = np.stack([costs[:, 0, ACTIONS[:, 0]], costs[:, 1, ACTIONS[:, 1]]], axis=-1)
    c = np.log1p(selected_costs)[..., None] / 12
    tokens = np.concatenate([z, action, role, c], axis=-1).astype(np.float32)
    return tokens, selected_costs.sum(axis=-1), mean, std


class UtilityNet(nn.Module):
    def __init__(self, kind, dim, hidden=64):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(2 * dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, 1))
        else:
            self.phi = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
            if kind == "transformer":
                self.attn = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout=0,
                                                       batch_first=True, activation="gelu", norm_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        batch, candidates, _, dim = x.shape
        x = x.reshape(-1, 2, dim)
        if self.kind == "mlp":
            logits = self.net(x.flatten(1))
        else:
            x = self.phi(x)
            if self.kind == "transformer":
                x = self.attn(x)
            logits = self.head(x.mean(dim=1))
        return logits.reshape(batch, candidates)


def loss_terms(logits, target):
    prob = logits.sigmoid()
    base = F.binary_cross_entropy_with_logits(logits, target)
    i, j = zip(*EDGES)
    cf = ((prob[:, i] - prob[:, j]) - (target[:, i] - target[:, j])).square().mean()
    i, j = zip(*PAIRS)
    diff = target[:, i] - target[:, j]
    rank = F.softplus(-diff * (logits[:, i] - logits[:, j]))
    mask = diff != 0
    rank = (rank * mask).sum() / mask.sum().clamp_min(1)
    return base, cf, rank


def decisions(scores, rewards, costs):
    rows = []
    for i, (s, r, c) in enumerate(zip(scores, rewards, costs)):
        for frac in BUDGETS:
            budget = math.floor(int(c[-1]) * frac)
            feasible = np.flatnonzero(c <= budget)
            oracle = min(feasible, key=lambda j: (-r[j], c[j], j))
            chosen = min(feasible, key=lambda j: (-s[j], c[j], j))
            regret = float(r[oracle] - r[chosen])
            excess = int(c[chosen] - c[oracle]) if regret == 0 else None
            rows.append({"index": i, "budget_fraction": frac, "budget_bytes": budget,
                         "allocation": "/".join(MODES[a] for a in ACTIONS[chosen]),
                         "reward": float(r[chosen]), "oracle_reward": float(r[oracle]),
                         "regret": regret, "cost_bytes": int(c[chosen]),
                         "oracle_cost_bytes": int(c[oracle]), "excess_bytes_if_equal_reward": excess,
                         "joint_optimal": int(regret == 0 and excess == 0)})
    return rows


def metrics(scores, rewards, rows):
    excess = [r["excess_bytes_if_equal_reward"] for r in rows if r["excess_bytes_if_equal_reward"] is not None]
    return {"mae": float(np.abs(scores - rewards).mean()), "brier": float(((scores - rewards)**2).mean()),
            "regret": float(np.mean([r["regret"] for r in rows])),
            "reward_optimal_rate": float(np.mean([r["regret"] == 0 for r in rows])),
            "joint_optimal_rate": float(np.mean([r["joint_optimal"] for r in rows])),
            "excess_bytes_conditional": float(np.mean(excess)) if excess else None}


def train_model(kind, tokens, rewards, split, args, device):
    torch.manual_seed(args.seed)
    model = UtilityNet(kind, tokens.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    x = torch.tensor(tokens, device=device)
    y = torch.tensor(rewards, device=device)
    tr = torch.tensor(split["train"], device=device)
    va = torch.tensor(split["val"], device=device)
    best, state, best_epoch = float("inf"), None, 0
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(split["train"]), max(1, math.ceil(len(tr)/32))):
            ix = torch.tensor(batch, device=device)
            base, cf, rank = loss_terms(model(x[ix]), y[ix])
            loss = base + args.cf_weight * cf + args.rank_weight * rank
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val = F.binary_cross_entropy_with_logits(model(x[va]), y[va]).item()
        if val < best - 1e-7:
            best, best_epoch = val, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 25 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"{kind:12s} epoch={epoch:3d} loss={loss.item():.4f} val_BCE={val:.4f}", flush=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(x).sigmoid().cpu().numpy()
    return pred, state, best_epoch, sum(p.numel() for p in model.parameters())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def self_test():
    torch.set_num_threads(1)
    assert len(EDGES) == 18
    groups = [["a"], ["a", "b"], ["b"], ["c"], ["d"], ["e"]]
    split = grouped_split(groups, 2026)
    assert any(set([0, 1, 2]) <= set(ix) for ix in split.values())
    rng = np.random.default_rng(1)
    z = rng.normal(size=(6, 2, 82)).astype(np.float32)
    c = np.tile(np.array([[0, 10, 30], [0, 15, 40]]), (6, 1, 1))
    y = np.tile((ACTIONS != 0).all(axis=1).astype(np.float32), (6, 1))
    x, costs, _, _ = build_tokens(z, c, split["train"])
    for kind in ("mlp", "deepsets", "transformer"):
        model = UtilityNet(kind, x.shape[-1])
        out = model(torch.tensor(x))
        assert out.shape == (6, 9)
        loss = sum(loss_terms(out, torch.tensor(y))); loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None for p in model.parameters())
    rows = decisions(y, y, costs)
    assert all(r["joint_optimal"] and r["cost_bytes"] <= r["budget_bytes"] for r in rows)
    # Audit labels cannot change allocation selection.
    alt = decisions(y, 1-y, costs)
    assert [r["allocation"] for r in alt] == [r["allocation"] for r in rows]
    print("Self-test passed: grouped split, model shapes, gradients, feasible decisions, label isolation.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results/nlvr2_counterfactual/pilot")
    p.add_argument("--output", type=Path, default=ROOT / "results/real_utility/pilot")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cf-weight", type=float, default=0.)
    p.add_argument("--rank-weight", type=float, default=0.)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.epochs < 1 or min(args.cf_weight, args.rank_weight) < 0:
        p.error("Invalid training parameters")
    torch.set_num_threads(2)
    ids, features, costs, rewards, groups = load_data(args.input)
    split = grouped_split(groups, args.seed)
    tokens, totals, mean, std = build_tokens(features, costs, split["train"])
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Complete tasks: {len(ids)} | labels: {rewards.size} | features: {features.shape} | tokens: {tokens.shape}")
    print("Split:", {k: len(v) for k,v in split.items()})
    config = {"input": str(args.input), "seed": args.seed, "epochs": args.epochs,
              "cf_weight": args.cf_weight, "rank_weight": args.rank_weight,
              "device": args.device, "feature_type": "handcrafted_image_statistics",
              "split": {k: [ids[i] for i in v] for k,v in split.items()},
              "purpose": "pilot_only"}
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    np.savez_compressed(args.output / "features.npz", sample_ids=np.array(ids), tokens=tokens,
                        rewards=rewards, costs=totals, feature_mean=mean, feature_std=std)
    predictions = {"action_prior": np.broadcast_to(rewards[split["train"]].mean(axis=0), rewards.shape)}
    for kind in ("mlp", "deepsets", "transformer"):
        pred, state, epoch, params = train_model(kind, tokens, rewards, split, args, torch.device(args.device))
        torch.save({"state_dict": state, "kind": kind, "input_dim": tokens.shape[-1],
                    "best_epoch": epoch, "parameters": params}, args.output / f"{kind}.pt")
        predictions[kind] = pred
        print(f"{kind}: best epoch={epoch}, parameters={params:,}", flush=True)
    summary, all_decisions = [], []
    print("\nNEURAL UTILITY PILOT (not a generalization benchmark)")
    for kind, pred in predictions.items():
        for name, ix in split.items():
            rows = decisions(pred[ix], rewards[ix], totals[ix])
            m = metrics(pred[ix], rewards[ix], rows)
            summary.append({"model": kind, "split": name, "tasks": len(ix), **m})
            for row in rows:
                row["sample_id"] = ids[ix[row.pop("index")]]
                all_decisions.append({"model": kind, "split": name, **row})
            print(f"{kind:12s} {name:5s} MAE={m['mae']:.4f} Brier={m['brier']:.4f} "
                  f"Regret={m['regret']:.4f} Joint={m['joint_optimal_rate']:.2%}")
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "budget_decisions.csv", all_decisions)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
