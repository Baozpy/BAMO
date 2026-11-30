"""Nested counterfactual supervision and cardinality-aware sparsemax audit."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from train_latent_factor_utility import (episode, fit, predict, sparsemax,
                                        make_problem, factor_hits)
from train_factor_utility import BUDGETS, solve, write_csv


def nested(obs, count, seed):
    m = len(obs.targets)
    if not 2 <= count <= m:
        raise ValueError('Invalid label count')
    # The original action generator sorts tuples and always includes both endpoints.
    order = np.r_[0, m-1, np.random.default_rng(seed).permutation(np.arange(1,m-1))]
    ix = order[:count]
    return replace(obs, design=obs.design[ix], targets=obs.targets[ix])


def scaled_predict(obs, model, reference_count):
    x = torch.tensor(obs.catalog.features)
    with torch.no_grad():
        z = model.net(x[..., :model.dim]).squeeze(-1)
        p = sparsemax(z * (reference_count / len(z))).numpy().astype(float)
    assert np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0
    return p / p.sum()


def metrics(o, e, p):
    err = e.audit_design @ (p-e.p)
    shift = e.audit_design @ p - (.75*(e.audit_design@e.p)+.25*(e.audit_omitted@e.omitted_p))
    top = np.argsort(-p, kind='stable')[:len(e.active)]
    return dict(mse=float(np.mean(err**2)), centered_mse=float(np.var(err)),
                shift_mse=float(np.mean(shift**2)), support_mass=float(p[e.active].sum()),
                precision=float(np.isin(top,e.active).mean()), nonzero=int((p>1e-8).sum()),
                nonzero_ratio=float((p>1e-8).mean()))


def self_test():
    torch.set_num_threads(2)
    o,e=episode(4,51,32,32,32)
    a,b=nested(o,8,9),nested(o,16,9)
    assert np.array_equal(a.design,b.design[:8]) and np.array_equal(a.targets,b.targets[:8])
    tr=[episode(4,i,16,32,16)[0] for i in range(4)]
    va=[episode(4,100+i,16,32,16)[0] for i in range(2)]
    model,_=fit(tr,va,15,16,True,3,1)
    assert np.allclose(predict(o,model),scaled_predict(o,model,16))
    p=scaled_predict(o,model,8)
    assert np.isclose(p.sum(),1) and (p>=0).all()
    e.p[:]=0; o.targets[:]=0; o.design[:]=0
    assert np.array_equal(p,scaled_predict(o,model,8))
    prob=make_problem(o.costs,o.catalog,p)
    budget=int(o.costs[:,-1].sum()*.3)
    sol,r=solve(prob,budget,5.)
    from evaluate_factor_search import exhaustive
    assert r['solver_optimal'] and prob.cost(sol)<=budget
    assert prob.score(sol)==prob.score(exhaustive(prob,budget))
    print('Self-test passed: nested labels, size scaling, label isolation, MILP agreement.')


def mean(g,k):
    return float(np.mean([r[k] for r in g]))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',type=int,default=128)
    ap.add_argument('--val',type=int,default=32)
    ap.add_argument('--test',type=int,default=12)
    ap.add_argument('--train-size',type=int,default=8)
    ap.add_argument('--test-sizes',type=int,nargs='+',default=[8,12,16])
    ap.add_argument('--labels',type=int,nargs='+',default=[16,64,128])
    ap.add_argument('--decision-labels',type=int,default=64)
    ap.add_argument('--queries',type=int,default=32)
    ap.add_argument('--audit-allocations',type=int,default=128)
    ap.add_argument('--epochs',type=int,default=200)
    ap.add_argument('--seeds',type=int,nargs='+',default=[2026,2027,2028])
    ap.add_argument('--data-seed',type=int,default=6026)
    ap.add_argument('--milp-seconds',type=float,default=3.)
    ap.add_argument('--output',type=Path,default=Path('results/factor_search/sample_efficiency'))
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        self_test(); return
    if (min(args.train_size,*args.test_sizes)<4 or min(args.train,args.val,args.test,args.queries,args.epochs)<1
        or max(args.train,args.val,args.test)>=100000 or min(args.labels)<2
        or args.decision_labels not in args.labels or max(max(args.labels),args.audit_allocations)>5**min(args.train_size,*args.test_sizes)
        or args.audit_allocations<2 or args.milp_seconds<=0 or len(set(args.labels))!=len(args.labels)
        or len(set(args.seeds))!=len(args.seeds) or len(set(args.test_sizes))!=len(args.test_sizes)):
        ap.error('Invalid settings')
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=vars(args).copy(); cfg['output']=str(args.output)
    cfg.update(reference_count=4*args.train_size, budgets=BUDGETS, shift_mass=.25,
               training_bank='nested allocation subsets; common empirical query distribution',
               scaling='sparsemax(logits * reference_count / candidate_count)')
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    def make(n, offset, i):
        return episode(n,args.data_seed+offset+i,max(args.labels),args.queries,args.audit_allocations)
    tr=[make(args.train_size,0,i)[0] for i in range(args.train)]
    va=[make(args.train_size,100000,i)[0] for i in range(args.val)]
    tests={n:[make(n,200000+n*100000,i) for i in range(args.test)] for n in args.test_sizes}
    predictions=[]; fits=[]; decisions=[]; refs={}
    # Independent reference solutions reused across all model seeds.
    for n, items in tests.items():
        for i,(o,e) in enumerate(items):
            true=make_problem(o.costs,o.catalog,e.p)
            shifted=make_problem(o.costs,o.catalog,.75*e.p,e.omitted,.25*e.omitted_p)
            for f in BUDGETS:
                b=int(o.costs[:,-1].sum()*f)
                refs[n,i,f]=(solve(true,b,args.milp_seconds),solve(shifted,b,args.milp_seconds))
        print(f'References ready: n={n}',flush=True)
    for count in sorted(args.labels):
        train=[nested(o,count,args.data_seed+3000000+i) for i,o in enumerate(tr)]
        val=va  # Common fixed validation bank; not counted as training labels.
        for seed in args.seeds:
            specs=[('dense',16,False),('sparse',16,True)]
            if count==args.decision_labels:
                specs.append(('linear',0,False))
            models={}
            for name,h,sp in specs:
                m,(loss,ep)=fit(train,val,15,h,sp,args.epochs,seed)
                models[name]=m
                torch.save(m.state_dict(),args.output/f'{name}_{count}_{seed}.pt')
                fits.append(dict(labels=count,seed=seed,method=name,val_mse=loss,epoch=ep))
                print(f'labels={count:3d} seed={seed} {name:8s} val_MSE={loss:.6f} epoch={ep}',flush=True)
            for n,items in tests.items():
                for i,(o,e) in enumerate(items):
                    ps={name:predict(o,m) for name,m in models.items()}
                    ps['scaled_sparse']=scaled_predict(o,models['sparse'],4*args.train_size)
                    for name,p in ps.items():
                        predictions.append(dict(labels=count,seed=seed,n=n,episode=i,method=name,**metrics(o,e,p)))
                    if count!=args.decision_labels:
                        continue
                    probs={name:make_problem(o.costs,o.catalog,p) for name,p in ps.items()}
                    def measure(a,shift):
                        u=float(factor_hits(o.catalog,a)@e.p)
                        return .75*u+.25*float(factor_hits(e.omitted,a)@e.omitted_p) if shift else u
                    for f in BUDGETS:
                        b=int(o.costs[:,-1].sum()*f)
                        chosen={name:solve(p,b,args.milp_seconds) for name,p in probs.items() if not (name=='scaled_sparse' and n==args.train_size)}
                        if n==args.train_size:
                            chosen['scaled_sparse']=chosen['sparse']
                        for shift, (ref,rr) in enumerate(refs[n,i,f]):
                            uref=measure(ref,shift)
                            for name,(a,r) in chosen.items():
                                u=measure(a,shift)
                                decisions.append(dict(labels=count,seed=seed,n=n,episode=i,budget=f,regime='missing_25' if shift else 'in_catalog',method=name,utility=u,reference=uref,regret=uref-u,solver_optimal=r['solver_optimal'],valid=r['valid_incumbent'],reference_optimal=rr['solver_optimal'],reference_valid=rr['valid_incumbent']))
                print(f'Evaluated labels={count} seed={seed} n={n}',flush=True)
            write_csv(args.output/'prediction_cases.csv',predictions)
            write_csv(args.output/'fit_summary.csv',fits)
            if decisions: write_csv(args.output/'decision_cases.csv',decisions)
    print('\nSAMPLE EFFICIENCY (common test bank; means over episodes and model seeds)')
    summary=[]
    for count in sorted(args.labels):
        for n in args.test_sizes:
            for name in sorted({r['method'] for r in predictions if r['labels']==count}):
                g=[r for r in predictions if (r['labels'],r['n'],r['method'])==(count,n,name)]
                s=dict(labels=count,n=n,method=name,**{k:mean(g,k) for k in ['mse','centered_mse','shift_mse','support_mass','precision','nonzero','nonzero_ratio']})
                summary.append(s)
                print(f"L={count:3d} n={n:2d} {name:14s} MSE={s['mse']:.6f} Centered={s['centered_mse']:.6f} Shift={s['shift_mse']:.6f} Nonzero={s['nonzero']:.1f} Ratio={s['nonzero_ratio']:.1%} Mass={s['support_mass']:.4f}")
    write_csv(args.output/'prediction_summary.csv',summary)
    print('\nMATCHED DECISIONS (fixed training label count)')
    summary=[]
    for n in args.test_sizes:
        for regime in ('in_catalog','missing_25'):
            for name in sorted({r['method'] for r in decisions}):
                g=[r for r in decisions if (r['n'],r['regime'],r['method'])==(n,regime,name)]
                s=dict(n=n,regime=regime,method=name,**{k:mean(g,k) for k in ['utility','reference','regret','solver_optimal','valid','reference_optimal','reference_valid']})
                summary.append(s)
                print(f"n={n:2d} {regime:11s} {name:14s} U={s['utility']:.4f} RefRegret={s['regret']:.4f} Optimal={s['solver_optimal']:.1%} RefOptimal={s['reference_optimal']:.1%} Valid={s['valid']:.1%} RefValid={s['reference_valid']:.1%}")
    write_csv(args.output/'decision_summary.csv',summary)
    rng=np.random.default_rng(args.data_seed+999)
    print('\nPAIRED EPISODE BOOTSTRAP (averages over model seeds and budgets; descriptive)')
    for n in args.test_sizes:
        for regime in ('in_catalog','missing_25'):
            g=[r for r in decisions if r['n']==n and r['regime']==regime]
            for baseline in ('dense','sparse'):
                d=np.array([mean([r for r in g if r['episode']==i and r['method']=='scaled_sparse'],'utility')-mean([r for r in g if r['episode']==i and r['method']==baseline],'utility') for i in range(args.test)])
                lo,hi=np.quantile(d[rng.integers(0,len(d),(2000,len(d)))].mean(1),[.025,.975])
                print(f'n={n:2d} {regime:11s} scaled-{baseline:6s} delta={d.mean():+.5f} CI=[{lo:+.5f}, {hi:+.5f}]')
    print(f'Saved: {args.output}')


if __name__=='__main__':
    main()
