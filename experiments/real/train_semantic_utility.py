"""Matched-split semantic representation ablation for BAMO (development only).
No future questions/answers as inputs, no VLM calls. CPU; torchvision 0.17.2
with torch 2.2.2 on the original BAMO environment.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from train_residual_utility import load_cache, prior_from_train, fit, evaluate, write_csv


def pca_features(z, train, dim):
    """Fit PCA and scaling using training memories only."""
    z = np.asarray(z, dtype=np.float64)
    a = z[train].reshape(-1, z.shape[-1])
    mean = a.mean(axis=0)
    _, s, vt = np.linalg.svd(a - mean, full_matrices=False)
    if dim > min(z.shape[-1], len(a) - 1) or s[dim-1] <= 1e-10 * max(s[0], 1e-12):
        raise ValueError('PCA dimension exceeds numerical training rank; reduce --dim')
    basis = vt[:dim].T
    scale = s[:dim] / np.sqrt(len(a))
    scale = np.maximum(scale, max(scale[0] * .1, 1e-12))
    out = ((z - mean) @ basis / scale).astype(np.float32)
    return out, mean, basis, scale


def with_features(z, x):
    n, k, m, _ = x.shape
    assert z.shape[:2] == (n, m)
    expanded = np.broadcast_to(z[:, None], (n, k, m, z.shape[-1]))
    return np.concatenate([expanded, x[..., 82:]], axis=-1).astype(np.float32)


def ordered_images(source, ids):
    rows = json.loads((source / 'memory_manifest.json').read_text())
    lookup = {r['sample_id']: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate manifest IDs')
    paths = []
    for sid in ids:
        images = lookup[sid]['images']
        if [m['field'] for m in images] != ['image0', 'image1']:
            raise ValueError(f'Image order mismatch: {sid}')
        for m in images:
            path = Path(m['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != m['sha256']:
                raise ValueError(f'Image hash mismatch: {path}')
            paths.append(path)
    return paths


def encode_images(paths, pretrained, seed):
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    torch.manual_seed(seed)
    model = mobilenet_v3_small(weights=weights if pretrained else None).eval()
    transform = weights.transforms()
    out = []
    with torch.inference_mode():
        for start in range(0, len(paths), 16):
            batch = []
            for path in paths[start:start+16]:
                with Image.open(path) as image:
                    batch.append(transform(ImageOps.exif_transpose(image).convert('RGB')))
            h = model.avgpool(model.features(torch.stack(batch))).flatten(1)
            out.append(h.numpy())
            print(f'{"pretrained" if pretrained else "random"}: {min(start+16,len(paths))}/{len(paths)} images', flush=True)
    z = np.concatenate(out).reshape(-1, 2, 576).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite embeddings')
    return z


def run_methods(x, y, costs, ids, split, embeddings, args):
    tr = split['train']
    prior = prior_from_train(y, tr)
    summaries, rows, fits, predictions = [], [], [], {}
    pca_state = {}
    def report(method, seed, pred):
        s, r = evaluate(pred, y, costs, ids, split, method, seed)
        summaries.extend(s); rows.extend(r)
        predictions[f'{method}_{seed}'] = pred
    report('action_prior', -1, np.broadcast_to(y[tr].mean(axis=0), y.shape))
    report('smoothed_prior', -1, np.broadcast_to(prior, y.shape))
    methods = {'cost_residual': x[..., 82:], 'image_residual_full': x}
    for name, z in embeddings.items():
        reduced, mean, basis, scale = pca_features(z, tr, args.dim)
        methods[name + '_residual'] = with_features(reduced, x)
        pca_state.update({f'{name}_mean': mean, f'{name}_basis': basis, f'{name}_scale': scale})
    for seed in args.seeds:
        for name, inputs in methods.items():
            pred, epoch, val, params = fit(inputs, y, split, prior, seed, args, True)
            report(name, seed, pred)
            fits.append(dict(method=name, seed=seed, best_epoch=epoch, val_bce=val, parameters=params))
            print(f'{name:23s} seed={seed} epoch={epoch:3d} val_BCE={val:.4f} params={params}', flush=True)
    return summaries, rows, fits, predictions, pca_state


def self_test():
    from tempfile import TemporaryDirectory
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    n = 12
    split = {'train': np.arange(7), 'val': np.arange(7, 9), 'test': np.arange(9, 12)}
    z = rng.normal(size=(n, 2, 20)).astype(np.float32)
    changed = z.copy(); changed[split['test']] += 100
    a, *state = pca_features(z, split['train'], 4)
    b, *other = pca_features(changed, split['train'], 4)
    assert all(np.array_equal(i, j) for i,j in zip(state,other))
    assert np.array_equal(a[split['train']], b[split['train']])
    x = rng.normal(size=(n,9,2,88)).astype(np.float32)
    assert np.array_equal(with_features(a,x)[...,4:],x[...,82:])
    y = rng.integers(0,2,size=(n,9)).astype(np.float32)
    costs = np.tile(np.array([0,10,30,12,22,42,35,45,65]),(n,1))
    args = argparse.Namespace(dim=4, seeds=[2026], epochs=2, patience=2, lr=.001, penalty=.1)
    embeddings = {'handcrafted_pca': z, 'random_pca': z*2, 'semantic_pca': z+1}
    ids = [str(i) for i in range(n)]
    result = run_methods(x,y,costs,ids,split,embeddings,args)
    y2 = y.copy(); y2[split['test']] = 1-y2[split['test']]
    result2 = run_methods(x,y2,costs,ids,split,embeddings,args)
    assert all(np.array_equal(v,result2[3][k]) for k,v in result[3].items())
    assert all(r['cost_bytes'] <= r['budget_bytes'] for r in result[1])
    # Check actual torchvision feature extraction without downloading weights.
    with TemporaryDirectory() as d:
        path = Path(d)/'test.png'
        Image.new('RGB',(80,64),(100,30,50)).save(path)
        enc = encode_images([path,path], False, 2026)
        assert enc.shape == (1,2,576)
        assert np.array_equal(enc[:,0],enc[:,1])
    print('Self-test passed: train-only PCA, action preservation, label isolation, feasible decisions, random encoder.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path('results/real_utility/expanded_bce'))
    p.add_argument('--labels',type=Path,default=Path('results/nlvr2_counterfactual/expanded'))
    p.add_argument('--output',type=Path,default=Path('results/real_utility/expanded_semantic'))
    p.add_argument('--dim',type=int,default=16)
    p.add_argument('--encoder-seed',type=int,default=2026)
    p.add_argument('--seeds',type=int,nargs='+',default=[2026,2027,2028,2029,2030])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--penalty',type=float,default=.1)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if min(args.dim,args.epochs,args.patience)<=0 or args.lr<=0 or args.penalty<0 or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid arguments')
    if args.output.exists():
        p.error('Output exists; choose a new --output directory')
    torch.set_num_threads(2)
    ids,x,y,costs,split = load_cache(args.input)
    config = json.loads((args.input/'config.json').read_text())
    if Path(config['input']).resolve() != args.labels.resolve():
        raise ValueError('Label directory differs from original training config')
    paths = ordered_images(args.labels,ids)
    # Original standardized statistics are constant across allocations.
    assert np.allclose(x[...,:82],x[:,0:1,:,:82])
    handcrafted = x[:,0,:,:82]
    semantic = encode_images(paths,True,args.encoder_seed)
    random = encode_images(paths,False,args.encoder_seed)
    embeddings = {'handcrafted_pca':handcrafted,'random_pca':random,'semantic_pca':semantic}
    print(f'Tasks={len(ids)} | semantic features={semantic.shape} | PCA dimension={args.dim} | split={ {k:len(v) for k,v in split.items()} }')
    summaries, rows, fits, predictions, pca_state = run_methods(x,y,costs,ids,split,embeddings,args)
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'summary.csv',summaries)
    write_csv(args.output/'budget_decisions.csv',rows)
    write_csv(args.output/'fit_summary.csv',fits)
    np.savez_compressed(args.output/'embeddings.npz',sample_ids=np.array(ids),**embeddings,**pca_state)
    np.savez_compressed(args.output/'predictions.npz',sample_ids=np.array(ids),**predictions)
    import torchvision
    cfg = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg.update(split={k:[ids[i] for i in ix] for k,ix in split.items()},purpose='development_only',torch=torch.__version__,torchvision=torchvision.__version__,encoder='mobilenet_v3_small.IMAGENET1K_V1',raw_dim=576)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print('\nMATCHED-SPLIT SEMANTIC UTILITY (mean across initialization seeds)')
    for name in ('val','test'):
        for method in dict.fromkeys(r['method'] for r in summaries):
            subset = [r for r in summaries if r['method']==method and r['split']==name]
            def avg(key):
                values = [r[key] for r in subset if r[key] is not None]
                return np.mean(values) if values else float('nan')
            print(f'{method:23s} {name:4s} Brier={avg("brier"):.4f} CenteredMSE={avg("centered_mse"):.4f} Regret={avg("regret"):.4f} InformativeRegret={avg("informative_regret"):.4f} Joint={avg("joint_optimal_rate"):.2%}')
    print('\nTEST REGRET BY BUDGET (development only)')
    for method in dict.fromkeys(r['method'] for r in rows):
        subset = [r for r in rows if r['method']==method and r['split']=='test']
        values = [(b,np.mean([r['regret'] for r in subset if r['budget_fraction']==b])) for b in sorted({r['budget_fraction'] for r in subset})]
        print(f'{method:23s} '+ ' '.join(f'{b:.0%}:{v:.4f}' for b,v in values))
    print('Saved:',args.output)


if __name__ == '__main__':
    main()
