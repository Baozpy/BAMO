"""Matched-split development experiment; reuses saved tokens, no VLM or downloads."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_real_utility import decisions, metrics


def load_cache(source):
    config = json.loads((source / 'config.json').read_text())
    with np.load(source / 'features.npz', allow_pickle=False) as cache:
        ids = cache['sample_ids'].astype(str).tolist()
        x = cache['tokens'].astype(np.float32)
        y = cache['rewards'].astype(np.float32)
        costs = cache['costs'].astype(np.int64)
    assert len(set(ids)) == len(ids) and x.shape == (len(ids), 9, 2, 88)
    assert y.shape == costs.shape == (len(ids), 9)
    assert np.isin(y, [0, 1]).all() and np.isfinite(x).all()
    lookup = {sid: i for i, sid in enumerate(ids)}
    split = {name: np.array([lookup[sid] for sid in config['split'][name]])
             for name in ('train', 'val', 'test')}
    assert all(len(ix) for ix in split.values())
    assert sorted(np.concatenate(list(split.values())).tolist()) == list(range(len(ids)))
    return ids, x, y, costs, split


def prior_from_train(y, tr):
    # Beta(1,1) smoothing, fitted exclusively on training tasks.
    return (y[tr].sum(axis=0) + 1) / (len(tr) + 2)


class SmallUtility(nn.Module):
    def __init__(self, dim, residual):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, 1))
        if residual:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, prior_logit):
        g = self.net(x).squeeze(-1)
        return (prior_logit + g if self.residual else g), g


def fit(x, y, split, prior, seed, args, residual):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(x.reshape(len(x), 9, -1)))
    y = torch.from_numpy(y)
    p = torch.from_numpy(np.asarray(prior, dtype=np.float32)).logit()
    model = SmallUtility(x.shape[-1], residual)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    tr, va = split['train'], split['val']
    best, state, best_epoch = float('inf'), None, 0
    # At epoch 0 a residual model exactly reproduces the smoothed prior.
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            logits, g = model(x[tr], p)
            loss = F.binary_cross_entropy_with_logits(logits, y[tr])
            if residual:
                loss = loss + args.penalty * g.square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val = F.binary_cross_entropy_with_logits(model(x[va], p)[0], y[va]).item()
        if val < best - 1e-7:
            best, best_epoch = val, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred = model(x, p)[0].sigmoid().numpy()
    return pred, best_epoch, best, sum(v.numel() for v in model.parameters())


def evaluate(pred, y, costs, ids, split, method, seed):
    summary, rows_out = [], []
    for name, ix in split.items():
        rows = decisions(pred[ix], y[ix], costs[ix])
        m = metrics(pred[ix], y[ix], rows)
        varying = np.ptp(y[ix], axis=1) > 0
        informative = [r['regret'] for r in rows if varying[r['index']]]
        # Differences within each task, not task-level offsets.
        centered = pred[ix] - pred[ix].mean(axis=1, keepdims=True)
        target = y[ix] - y[ix].mean(axis=1, keepdims=True)
        summary.append(dict(method=method, seed=seed, split=name, tasks=len(ix),
                            informative_tasks=int(varying.sum()), **m,
                            centered_mse=float(np.mean((centered-target)**2)),
                            informative_regret=float(np.mean(informative)) if informative else None))
        for row in rows:
            sid = ids[ix[row.pop('index')]]
            rows_out.append(dict(method=method, seed=seed, split=name, sample_id=sid, **row))
    return summary, rows_out


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def self_test():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 9, 2, 88)).astype(np.float32)
    y = rng.integers(0, 2, size=(12, 9)).astype(np.float32)
    split = {'train': np.arange(7), 'val': np.arange(7, 9), 'test': np.arange(9, 12)}
    p = prior_from_train(y, split['train'])
    model = SmallUtility(176, True)
    assert torch.allclose(model(torch.tensor(x.reshape(12, 9, 176)), torch.tensor(p).logit())[0].sigmoid(), torch.tensor(p).expand(12, 9))
    args = argparse.Namespace(epochs=5, lr=.001, penalty=.1, patience=3)
    for residual in (True, False):
        pred, *_ = fit(x, y, split, p, 1, args, residual)
        changed = y.copy(); changed[split['test']] = 1-changed[split['test']]
        pred2, *_ = fit(x, changed, split, prior_from_train(changed, split['train']), 1, args, residual)
        assert np.array_equal(pred, pred2) and np.isfinite(pred).all()
    print('Self-test passed: prior initialization, training, test-label isolation.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=Path('results/real_utility/expanded_bce'))
    p.add_argument('--output', type=Path, default=Path('results/real_utility/expanded_residual'))
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028, 2029, 2030])
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--penalty', type=float, default=.1)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.epochs < 1 or args.patience < 1 or args.lr <= 0 or args.penalty < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error('Invalid training arguments')
    torch.set_num_threads(2)
    ids, x, y, costs, split = load_cache(args.input)
    tr = split['train']
    prior = prior_from_train(y, tr)
    args.output.mkdir(parents=True, exist_ok=False)
    summaries, all_rows, fits = [], [], []
    def report(method, seed, pred):
        s, r = evaluate(pred, y, costs, ids, split, method, seed)
        summaries.extend(s); all_rows.extend(r)
    report('action_prior', -1, np.broadcast_to(y[tr].mean(axis=0), y.shape))
    report('smoothed_prior', -1, np.broadcast_to(prior, y.shape))
    for seed in args.seeds:
        for method, inputs, residual in [('cost_residual', x[..., 82:], True),
                                          ('direct_small_mlp', x, False),
                                          ('image_residual', x, True)]:
            pred, ep, val, params = fit(inputs, y, split, prior, seed, args, residual)
            fits.append(dict(method=method, seed=seed, best_epoch=ep, val_bce=val, parameters=params))
            report(method, seed, pred)
            print(f'{method:18s} seed={seed} epoch={ep:3d} val_BCE={val:.4f} params={params}', flush=True)
    write_csv(args.output/'summary.csv', summaries)
    write_csv(args.output/'budget_decisions.csv', all_rows)
    write_csv(args.output/'fit_summary.csv', fits)
    cfg = vars(args).copy(); cfg.update(input=str(args.input), output=str(args.output),
        split={k: [ids[i] for i in v] for k,v in split.items()}, purpose='development_only')
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2))
    print('\nMATCHED-SPLIT RESIDUAL UTILITY (mean across initialization seeds)')
    for name in ('val', 'test'):
        for method in dict.fromkeys(r['method'] for r in summaries):
            rows = [r for r in summaries if r['method']==method and r['split']==name]
            def avg(k):
                v = [r[k] for r in rows if r[k] is not None]
                return np.mean(v) if v else float('nan')
            print(f'{method:18s} {name:4s} Brier={avg("brier"):.4f} CenteredMSE={avg("centered_mse"):.4f} '
                  f'Regret={avg("regret"):.4f} InformativeRegret={avg("informative_regret"):.4f} '
                  f'Joint={avg("joint_optimal_rate"):.2%}')
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
