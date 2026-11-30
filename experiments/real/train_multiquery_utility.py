"""Matched-episode multi-query and decision-focused utility learning (development only).
Reuses pre-decision handcrafted features and the existing grouped split. No VLM calls.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from train_real_utility import ACTIONS, MODES, BUDGETS, decisions, metrics
from train_residual_utility import load_cache, SmallUtility, prior_from_train, write_csv


def load_matched(cache, labels):
    ids, x, old, costs, split = load_cache(cache)
    lookup = {sid: i for i, sid in enumerate(ids)}
    groups = {}
    with labels.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            sid, companion, pid = r['query_1'], r['query_2'], r['pair_id']
            if sid not in lookup or sid == companion or any(q.rsplit('-', 1)[0] != pid for q in (sid, companion)):
                raise ValueError(f'Query identity mismatch: {pid}')
            a = 3 * MODES.index(r['action_1']) + MODES.index(r['action_2'])
            i = lookup[sid]
            y1, y2, u = float(r['reward_1']), float(r['reward_2']), float(r['expected_reward'])
            if y1 not in (0, 1) or y2 not in (0, 1) or u != (y1+y2)/2:
                raise ValueError(f'Invalid target: {pid}')
            if y1 != old[i, a] or int(r['memory_bytes']) != costs[i, a]:
                raise ValueError(f'Cached original reward/cost mismatch: {pid}')
            g = groups.setdefault(sid, dict(pid=pid, companion=companion, source=r['source_group'], actions={}))
            if (g['pid'], g['companion'], g['source']) != (pid, companion, r['source_group']) or a in g['actions']:
                raise ValueError(f'Duplicate or inconsistent row: {pid}')
            g['actions'][a] = y2
    selected = [i for i, sid in enumerate(ids) if sid in groups]
    if not selected or len(selected) != len(groups):
        raise ValueError('No matched episodes or inconsistent IDs')
    new_ids = [ids[i] for i in selected]
    if any(set(groups[sid]['actions']) != set(range(9)) for sid in new_ids):
        raise ValueError('Incomplete reward matrix')
    if len({groups[sid]['pid'] for sid in new_ids}) != len(new_ids):
        raise ValueError('Duplicate memory pair')
    index = {i: j for j, i in enumerate(selected)}
    new_split = {k: np.array([index[i] for i in v if i in index], dtype=np.int64) for k,v in split.items()}
    if any(len(v)==0 for v in new_split.values()):
        raise ValueError('A matched split is empty')
    seen = {}
    for k, v in new_split.items():
        for i in v:
            source = groups[new_ids[i]]['source']
            if seen.setdefault(source, k) != k:
                raise ValueError('Source group crosses splits')
    y2 = np.array([[groups[sid]['actions'][a] for a in range(9)] for sid in new_ids], dtype=np.float32)
    return new_ids, x[selected], old[selected], y2, costs[selected], new_split


def feasible_masks(costs):
    c = np.asarray(costs, dtype=np.int64)
    if c.ndim != 2 or c.shape[1] != 9 or (c < 0).any() or (c[:,0] != 0).any():
        raise ValueError('Invalid cost table')
    budget = np.floor(c[:, -1, None] * np.array(BUDGETS)[None]).astype(np.int64)
    return c[:, None, :] <= budget[:, :, None]


def decision_loss(prob, target, mask, temperature):
    # [episode, budget, allocation]. Infeasible alternatives have exactly zero mass.
    scores = (prob[:, None, :] / temperature).expand_as(mask)
    policy = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
    rewards = target[:, None, :].expand_as(mask)
    oracle = rewards.masked_fill(~mask, -torch.inf).amax(dim=-1)
    return (oracle - (policy * rewards).sum(dim=-1)).mean()


def fit(x, train_target, common_target, costs, split, prior, seed, args, weight):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(x.reshape(len(x), 9, -1)))
    y = torch.from_numpy(train_target.astype(np.float32))
    v = torch.from_numpy(common_target.astype(np.float32))
    mask = torch.from_numpy(feasible_masks(costs))
    p = torch.tensor(prior, dtype=torch.float32).logit()
    tr, va = split['train'], split['val']
    model = SmallUtility(x.shape[-1], residual=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    best, best_epoch, state = (float('inf'), float('inf')), 0, None
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            logits, residual = model(x[tr], p)
            loss = F.binary_cross_entropy_with_logits(logits, y[tr]) + args.penalty * residual.square().mean()
            if weight:
                loss = loss + weight * decision_loss(logits.sigmoid(), y[tr], mask[tr], args.temperature)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(x[va], p)[0]
            val_bce = F.binary_cross_entropy_with_logits(val_logits, v[va]).item()
            pred = val_logits.sigmoid().numpy()
        val_regret = float(np.mean([r['regret'] for r in decisions(pred, common_target[va], costs[va])]))
        # All variants use the identical two-query validation objective, never test labels.
        key = (val_regret, val_bce)
        if key < best:
            best, best_epoch = key, epoch
            state = {k: t.detach().clone() for k,t in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred = model(x, p)[0].sigmoid().numpy()
    return pred, state, best_epoch, best, sum(t.numel() for t in model.parameters())


def report(pred, y, y1, y2, costs, split, ids, method, seed):
    summary, all_rows = [], []
    for name, ix in split.items():
        rows = decisions(pred[ix], y[ix], costs[ix])
        m = metrics(pred[ix], y[ix], rows)
        error = pred[ix] - y[ix]
        centered = error - error.mean(axis=1, keepdims=True)
        informative = np.ptp(y[ix], axis=1) > 0
        variable = [r['regret'] for r in rows if informative[r['index']]]
        gap = []
        for row in rows:
            i = ix[row.pop('index')]
            a, b = row['allocation'].split('/')
            j = 3*MODES.index(a)+MODES.index(b)
            feasible = costs[i] <= row['budget_bytes']
            row.update(query1_reward=float(y1[i,j]), query2_reward=float(y2[i,j]))
            if np.ptp(y[i, feasible]) > 0:
                gap.append(row['regret'])
            all_rows.append(dict(method=method, seed=seed, split=name, sample_id=ids[i], **row))
        summary.append(dict(method=method, seed=seed, split=name, tasks=len(ix), **m,
                            centered_mse=float(np.mean(centered**2)),
                            informative_regret=float(np.mean(variable)) if variable else None,
                            feasible_informative_regret=float(np.mean(gap)) if gap else None))
    return summary, all_rows


def self_test():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    n = 12
    x = rng.normal(size=(n,9,2,88)).astype(np.float32)
    y1 = rng.integers(0,2,size=(n,9)).astype(np.float32)
    y2 = rng.integers(0,2,size=(n,9)).astype(np.float32)
    y = (y1+y2)/2
    c = np.tile(np.array([0,10,30,12,22,42,35,45,65]), (n,1))
    split = dict(train=np.arange(7), val=np.arange(7,9), test=np.arange(9,12))
    mask = torch.from_numpy(feasible_masks(c))
    q = torch.zeros((n,9), requires_grad=True)
    loss = decision_loss(q.sigmoid(), torch.tensor(y), mask, .1)
    loss.backward()
    assert torch.isfinite(q.grad).all() and loss.item() >= -1e-6
    p = torch.tensor([[.1,.9,.9,.9,.9,.9,.9,.9,.9]], requires_grad=True)
    z = decision_loss(p, torch.ones_like(p), torch.from_numpy(feasible_masks(c[:1])), .1)
    z.backward(); assert abs(z.item()) < 1e-6
    m = torch.tensor([[[True, True, False]]])
    target = torch.tensor([[0.,1.,1.]])
    score = torch.tensor([[.1,.9,.99]], requires_grad=True)
    l = decision_loss(score,target,m,.1); l.backward()
    assert score.grad[0,2] == 0 and score.grad[0,1] < 0
    args = argparse.Namespace(epochs=4,patience=4,lr=.001,penalty=.1,temperature=.1)
    for target in (y1,y):
        prior = prior_from_train(target,split['train'])
        pred,*_ = fit(x,target,y,c,split,prior,1,args,1.)
        a,b = target.copy(),y.copy(); a[split['test']]=1-a[split['test']]; b[split['test']]=1-b[split['test']]
        pred2,*_ = fit(x,a,b,c,split,prior_from_train(a,split['train']),1,args,1.)
        assert np.array_equal(pred,pred2)
        assert all(r['cost_bytes'] <= r['budget_bytes'] for r in decisions(pred,y,c))
    print('Self-test passed: soft targets, masked gradients, feasible decisions, test-label isolation.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=Path('results/real_utility/expanded_bce'))
    p.add_argument('--labels', type=Path, default=Path('data/nlvr2/multiquery/expected_utility.csv'))
    p.add_argument('--output', type=Path, default=Path('results/real_utility/multiquery_decision'))
    p.add_argument('--seeds', type=int, nargs='+', default=[2026,2027,2028,2029,2030])
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--penalty', type=float, default=.1)
    p.add_argument('--decision-weight', type=float, default=1.)
    p.add_argument('--temperature', type=float, default=.1)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if min(args.epochs,args.patience)<1 or min(args.lr,args.temperature,args.decision_weight)<=0 or args.penalty<0 or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid hyperparameters')
    torch.set_num_threads(2)
    ids,x,y1,y2,costs,split = load_matched(args.input,args.labels)
    y = (y1+y2)/2
    print(f'Matched tasks: {len(ids)} | targets: {y.size} | split: { {k:len(v) for k,v in split.items()} }')
    print('Expected utility counts:', dict(zip(*np.unique(y,return_counts=True))))
    args.output.mkdir(parents=True,exist_ok=False)
    tr = split['train']; summaries,rows,fits,preds = [],[],[],{}
    def add(method,seed,pred):
        s,r=report(pred,y,y1,y2,costs,split,ids,method,seed)
        summaries.extend(s); rows.extend(r); preds[f'{method}_{seed}']=pred
    for name,target in [('single_q1',y1),('single_q2',y2),('multi',y)]:
        prior=prior_from_train(target,tr)
        add(name+'_prior',-1,np.broadcast_to(prior,y.shape))
        for seed in args.seeds:
            for suffix,weight in [('bce',0.),('decision',args.decision_weight)]:
                method=name+'_'+suffix
                pred,state,epoch,best,params=fit(x,target,y,costs,split,prior,seed,args,weight)
                add(method,seed,pred)
                fits.append(dict(method=method,seed=seed,best_epoch=epoch,val_regret=best[0],val_bce=best[1],parameters=params))
                torch.save(dict(state_dict=state,prior=prior.tolist(),input_dim=176,best_epoch=epoch),args.output/f'{method}_{seed}.pt')
                print(f'{method:20s} seed={seed} epoch={epoch:3d} val_regret={best[0]:.4f} val_BCE={best[1]:.4f}',flush=True)
    write_csv(args.output/'summary.csv',summaries); write_csv(args.output/'budget_decisions.csv',rows); write_csv(args.output/'fit_summary.csv',fits)
    np.savez_compressed(args.output/'predictions.npz',sample_ids=np.array(ids),reward_1=y1,reward_2=y2,expected_reward=y,costs=costs,**preds)
    cfg=vars(args).copy(); cfg.update({k:str(v) for k,v in cfg.items() if isinstance(v,Path)})
    cfg.update(split={k:[ids[i] for i in v] for k,v in split.items()},validation_target='two_query_mean_for_all',checkpoint_rule='min hard val regret then soft-label BCE',purpose='development_only',budgets=BUDGETS)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print('\nMATCHED MULTI-QUERY DECISION LEARNING (mean across seeds; common two-query target)')
    for name in ('val','test'):
        for method in dict.fromkeys(r['method'] for r in summaries):
            s=[r for r in summaries if r['method']==method and r['split']==name]
            def avg(k):
                values=[r[k] for r in s if r[k] is not None]
                return np.mean(values) if values else float('nan')
            print(f'{method:20s} {name:4s} MSE={avg("brier"):.4f} CenteredMSE={avg("centered_mse"):.4f} Regret={avg("regret"):.4f} Informative={avg("informative_regret"):.4f} FeasibleInfo={avg("feasible_informative_regret"):.4f} Joint={avg("joint_optimal_rate"):.2%}')
    print('\nTEST REGRET BY BUDGET')
    for method in dict.fromkeys(r['method'] for r in summaries):
        vals=[np.mean([r['regret'] for r in rows if r['method']==method and r['split']=='test' and r['budget_fraction']==b]) for b in BUDGETS]
        print(f'{method:20s} '+' '.join(f'{b:.0%}:{v:.4f}' for b,v in zip(BUDGETS,vals)))
    print('Saved:',args.output)


if __name__=='__main__':
    main()
