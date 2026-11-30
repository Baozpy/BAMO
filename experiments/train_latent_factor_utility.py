"""Controlled BAMO study: latent support in an observable candidate dictionary.
No true support, probabilities, or omitted factors are used by the learner.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from evaluate_factor_search import BASE_COST, Factor, Problem, additive_dp
from train_factor_utility import BUDGETS, SCALE, quantize, additive_projection, solve, write_csv


@dataclass
class Catalog:
    scopes: list
    tables: list
    features: np.ndarray


@dataclass
class Observation:
    costs: np.ndarray
    catalog: Catalog
    design: np.ndarray
    targets: np.ndarray


@dataclass
class Evaluation:
    active: np.ndarray
    p: np.ndarray
    omitted: Catalog
    omitted_p: np.ndarray
    audit_actions: np.ndarray
    audit_design: np.ndarray
    audit_omitted: np.ndarray
    future_p: np.ndarray
    shifted_future_p: np.ndarray


def catalog(n, count, rng, costs, salience, recency, risk, topics, seen):
    scopes, tables, features = [], [], []
    k = len(BASE_COST)
    while len(scopes) < count:
        d = min(n, int(rng.choice([1, 2, 3, 4], p=[.25, .4, .25, .1])))
        s = tuple(sorted(rng.choice(n, d, replace=False).tolist()))
        kind = 0 if d == 1 else int(rng.choice(3, p=[.55, .2, .25]))
        req = tuple(rng.integers(1, k, size=d).tolist())
        grid = np.indices((k,) * d)
        hits = grid >= np.asarray(req).reshape((d,) + (1,) * d)
        table = (hits.all(0) if kind == 0 else hits.any(0) if kind == 1
                 else hits[:-1].all(0) & ~hits[-1]).astype(np.int64)
        key = (s, table.tobytes())
        if key in seen:
            continue
        seen.add(key)
        ix = np.asarray(s)
        same = float(np.mean(topics[ix, None] == topics[None, ix])) if d > 1 else 0.
        features.append(np.r_[np.eye(4)[d-1], np.eye(3)[kind],
                              costs[ix, -1].mean()/30, salience[ix].mean(),
                              salience[ix].min(), recency[ix].mean(), same,
                              risk[ix].mean(), np.mean(req)/(k-1), np.max(req)/(k-1)])
        scopes.append(s)
        tables.append(table)
    return Catalog(scopes, tables, np.asarray(features, dtype=np.float32))


def latent_distribution(c, rng):
    z = c.features
    # Nonlinear demand; neither linear-softmax nor the learner's exact network.
    score = (2.4*z[:,8]*z[:,10] + 1.4*z[:,9]*z[:,11]
             - 1.1*z[:,12] + .8*z[:,4] - .6*z[:,13]
             + .7*(z[:,11]>.7)*(z[:,2]+z[:,3])
             + rng.normal(0, .22, len(z)))
    count = max(1, len(z)//3)
    active = np.argsort(-score, kind='stable')[:count]
    p = np.zeros(len(z))
    w = np.exp(score[active]-score[active].max())
    p[active] = w/w.sum()
    return p, active


def actions(n, count, rng):
    k = len(BASE_COST)
    out = {(0,)*n, (k-1,)*n}
    while len(out) < count:
        keep = rng.uniform(.05,.95)
        out.add(tuple((rng.integers(1,k,n)*(rng.random(n)<keep)).tolist()))
    return np.asarray(sorted(out), dtype=np.int64)


def design(c, a):
    return np.stack([t[tuple(a[:,i] for i in s)] for s,t in zip(c.scopes,c.tables)],1).astype(np.float32)


def episode(n, seed, labels, queries, audit_count):
    # Independent streams: candidate generation precedes latent demand.
    rng, hidden, obs_rng, eval_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    costs = rng.integers(1,4,(n,1))*BASE_COST[None,:]
    salience, recency, risk = rng.random((3,n))
    topics = rng.integers(0,3,n)
    seen = set()
    c = catalog(n,4*n,rng,costs,salience,recency,risk,topics,seen)
    p, active = latent_distribution(c,hidden)
    missing = catalog(n,n,hidden,costs,salience,recency,risk,topics,seen)
    mp, _ = latent_distribution(missing,hidden)
    a = actions(n,labels,obs_rng)
    d = design(c,a)
    empirical = obs_rng.multinomial(queries,p)/queries
    obs = Observation(costs,c,d,(d@empirical).astype(np.float32))
    aa = actions(n,audit_count,eval_rng)
    fp = eval_rng.multinomial(256,p)/256
    sp = eval_rng.multinomial(256,np.r_[.75*p,.25*mp])/256
    ev = Evaluation(active,p,missing,mp,aa,design(c,aa),design(missing,aa),fp,sp)
    return obs,ev


def sparsemax(z):
    z = z-z.amax(dim=-1,keepdim=True)
    zs = z.sort(dim=-1,descending=True).values
    ranks = torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    cumulative = zs.cumsum(-1)-1
    k = (zs*ranks>cumulative).sum(-1,keepdim=True).clamp_min(1)
    tau = cumulative.gather(-1,k-1)/k
    return (z-tau).clamp_min(0)


class Scorer(nn.Module):
    def __init__(self, dim, hidden=0, sparse=False):
        super().__init__()
        self.dim, self.sparse = dim,sparse
        self.net = (nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,1))
                    if hidden else nn.Linear(dim,1,bias=False))

    def forward(self,x):
        z = self.net(x[...,:self.dim]).squeeze(-1)
        return sparsemax(z) if self.sparse else z.softmax(-1)


def tensors(obs):
    return tuple(torch.tensor(np.stack(v)) for v in (
        [e.catalog.features for e in obs],[e.design for e in obs],[e.targets for e in obs]))


def fit(train,val,dim,hidden,sparse,epochs,seed):
    torch.manual_seed(seed)
    model = Scorer(dim,hidden,sparse)
    x,a,y = tensors(train); xv,av,yv = tensors(val)
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.0001)
    best = (float('inf'),0,None)
    for epoch in range(epochs+1):
        with torch.no_grad():
            v = F.mse_loss((av*model(xv)[:,None,:]).sum(-1),yv).item()
            if v < best[0]:
                best = (v,epoch,{k:t.detach().clone() for k,t in model.state_dict().items()})
        if epoch==epochs:
            break
        loss = F.mse_loss((a*model(x)[:,None,:]).sum(-1),y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.load_state_dict(best[2]); model.eval()
    return model,best[:2]


def predict(obs, model):
    if model is None:
        return np.ones(len(obs.catalog.scopes))/len(obs.catalog.scopes)
    with torch.no_grad():
        p = model(torch.tensor(obs.catalog.features)).numpy().astype(float)
    assert np.isfinite(p).all() and (p>=0).all() and p.sum()>0
    return p/p.sum()


def make_problem(costs,c,p,missing=None,mp=None):
    scopes = list(c.scopes); tables = list(c.tables)
    if missing is not None:
        scopes += missing.scopes; tables += missing.tables
        p = np.r_[p,mp]
    q = quantize(p)
    return Problem(costs,[Factor(s,t*int(w),int(w)) for s,t,w in zip(scopes,tables,q) if w>0])


def factor_hits(c,a):
    return np.array([t[tuple(a[i] for i in s)] for s,t in zip(c.scopes,c.tables)])


def self_test():
    from evaluate_factor_search import exhaustive
    torch.set_num_threads(2)
    o,e = episode(4,21,16,32,32)
    assert o.design.shape==(16,16) and len(e.active)==5
    assert len(set((s,t.tobytes()) for s,t in zip(o.catalog.scopes+e.omitted.scopes,o.catalog.tables+e.omitted.tables)))==20
    z = torch.tensor([[2.,1.,-2.],[.1,.2,.3]],requires_grad=True)
    p = sparsemax(z)
    assert torch.allclose(p.sum(-1),torch.ones(2)) and p[0,2]==0
    (p*torch.tensor([0.,1.,2.])).sum().backward(); assert torch.isfinite(z.grad).all()
    tr = [episode(4,i,16,32,32)[0] for i in range(4)]
    va = [episode(4,i,16,32,32)[0] for i in range(10,12)]
    model,_ = fit(tr,va,15,16,True,5,1)
    before = predict(o,model)
    e.p[:] = 0; e.omitted_p[:] = 0; o.targets[:] = 0; o.design[:] = 0
    assert np.array_equal(before,predict(o,model))
    prob = make_problem(o.costs,o.catalog,before)
    b = int(o.costs[:,-1].sum()*.3)
    a,r = solve(prob,b,5.)
    assert r['solver_optimal'] and prob.score(a)==prob.score(exhaustive(prob,b))
    print('Self-test passed: disjoint dictionaries, sparsemax gradients, label isolation, MILP agreement.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',type=int,default=128); ap.add_argument('--val',type=int,default=32)
    ap.add_argument('--test',type=int,default=16); ap.add_argument('--train-size',type=int,default=8)
    ap.add_argument('--test-sizes',type=int,nargs='+',default=[8,12])
    ap.add_argument('--labels',type=int,default=64); ap.add_argument('--queries',type=int,default=32)
    ap.add_argument('--audit-allocations',type=int,default=128); ap.add_argument('--epochs',type=int,default=200)
    ap.add_argument('--milp-seconds',type=float,default=3.); ap.add_argument('--seed',type=int,default=5026)
    ap.add_argument('--output',type=Path,default=Path('results/factor_search/latent_support'))
    ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if args.self_test:
        self_test(); return
    if min(args.train_size,*args.test_sizes)<4 or min(args.train,args.val,args.test,args.queries,args.epochs)<1 or max(args.train,args.val,args.test)>=100000 or not 2<=min(args.labels,args.audit_allocations)<=max(args.labels,args.audit_allocations)<=5**min(args.train_size,*args.test_sizes) or args.milp_seconds<=0 or len(set(args.test_sizes))!=len(args.test_sizes):
        ap.error('Invalid parameters')
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=vars(args).copy(); cfg['output']=str(args.output); cfg.update(budgets=BUDGETS,scale=SCALE,shift_mass=.25,hidden_support='top third, nonlinear contextual demand',future_queries=256)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    def make(n,offset,i):
        return episode(n,args.seed+offset+i,args.labels,args.queries,args.audit_allocations)
    tr=[make(args.train_size,0,i)[0] for i in range(args.train)]
    va=[make(args.train_size,100000,i)[0] for i in range(args.val)]
    models={'uniform':None}
    specs=[('structural',7,0,False),('context_linear',15,0,False),('context_dense',15,16,False),('context_sparse',15,16,True)]
    for name,dim,h,s in specs:
        model,(err,epoch)=fit(tr,va,dim,h,s,args.epochs,args.seed)
        models[name]=model
        torch.save(model.state_dict(),args.output/f'{name}.pt')
        print(f'{name:16s} val_MSE={err:.6f} epoch={epoch} params={sum(p.numel() for p in model.parameters())}',flush=True)
    rows, predictions=[],[]
    for n in args.test_sizes:
        for i in range(args.test):
            o,e=make(n,200000+n*100000,i)
            ps={name:predict(o,m) for name,m in models.items()}
            probs={name:make_problem(o.costs,o.catalog,p) for name,p in ps.items()}
            true=make_problem(o.costs,o.catalog,e.p)
            shifted=make_problem(o.costs,o.catalog,.75*e.p,e.omitted,.25*e.omitted_p)
            active=set(e.active.tolist())
            for name,p in ps.items():
                err=e.audit_design@(p-e.p)
                shift_err=e.audit_design@p-(.75*(e.audit_design@e.p)+.25*(e.audit_omitted@e.omitted_p))
                top=set(np.argsort(-p,kind='stable')[:len(active)].tolist())
                predictions.append(dict(n=n,episode=i,method=name,mse=float(np.mean(err**2)),centered_mse=float(np.var(err)),shift_mse=float(np.mean(shift_err**2)),shift_centered_mse=float(np.var(shift_err)),support_mass=float(p[e.active].sum()),precision_at_true_count=len(top&active)/len(active),nonzero=int((p>1e-8).sum())))
            for f in BUDGETS:
                b=int(o.costs[:,-1].sum()*f)
                ref0,r0=solve(true,b,args.milp_seconds)
                ref1,r1=solve(shifted,b,args.milp_seconds)
                chosen={name:solve(p,b,args.milp_seconds) for name,p in probs.items()}
                add=additive_dp(probs['context_dense'],b,additive_projection(probs['context_dense']))
                chosen['context_additive']=(add,{'solver_optimal':1,'valid_incumbent':1})
                chosen['catalog_oracle']=(ref0,r0)
                for regime,ref,rr in [('in_catalog',ref0,r0),('missing_25',ref1,r1)]:
                    def measure(a):
                        h=factor_hits(o.catalog,a); hm=factor_hits(e.omitted,a)
                        if regime=='in_catalog':
                            return float(h@e.p),float(h@e.future_p)
                        return float(.75*(h@e.p)+.25*(hm@e.omitted_p)),float(np.r_[h,hm]@e.shifted_future_p)
                    ref_u,_=measure(ref)
                    for name,(a,r) in dict(chosen,full_oracle=(ref,rr)).items():
                        assert true.cost(a)<=b
                        u,fr=measure(a)
                        rows.append(dict(n=n,episode=i,budget=f,regime=regime,method=name,utility=u,future=fr,reference=ref_u,regret=ref_u-u,cost=true.cost(a),solver_optimal=r['solver_optimal'],valid_incumbent=r['valid_incumbent'],reference_optimal=rr['solver_optimal']))
            print(f'n={n} episode={i+1}/{args.test}',flush=True)
            write_csv(args.output/'cases.csv',rows); write_csv(args.output/'prediction_cases.csv',predictions)
    summary=[]
    print('\nLATENT SUPPORT DECISIONS (paired evaluation; synthetic only)')
    for n in args.test_sizes:
        for regime in ('in_catalog','missing_25'):
            for name in sorted({r['method'] for r in rows}):
                group=[r for r in rows if (r['n'],r['regime'],r['method'])==(n,regime,name)]
                mean=lambda key:float(np.mean([r[key] for r in group]))
                result=dict(n=n,regime=regime,method=name,utility=mean('utility'),future=mean('future'),regret=mean('regret'),solver_optimal=mean('solver_optimal'),reference_optimal=mean('reference_optimal'),valid_incumbent=mean('valid_incumbent'))
                summary.append(result)
                print(f"n={n:2d} {regime:11s} {name:16s} U={result['utility']:.4f} Future={result['future']:.4f} RefRegret={result['regret']:.4f} Optimal={result['solver_optimal']:.1%} RefOptimal={result['reference_optimal']:.1%} Valid={result['valid_incumbent']:.1%}")
    write_csv(args.output/'summary.csv',summary)
    print('\nLATENT SUPPORT PREDICTION')
    for n in args.test_sizes:
        for name in models:
            group=[r for r in predictions if (r['n'],r['method'])==(n,name)]
            mean=lambda key:float(np.mean([r[key] for r in group]))
            print(f"n={n:2d} {name:16s} MSE={mean('mse'):.6f} CenteredMSE={mean('centered_mse'):.6f} ShiftMSE={mean('shift_mse'):.6f} SupportMass={mean('support_mass'):.4f} P@K={mean('precision_at_true_count'):.4f} Nonzero={mean('nonzero'):.1f}")
    print('\nPAIRED EPISODE BOOTSTRAP (sparse minus dense; descriptive 95% intervals)')
    rng=np.random.default_rng(args.seed+999)
    for n in args.test_sizes:
        for regime in ('in_catalog','missing_25'):
            g=[r for r in rows if r['n']==n and r['regime']==regime]
            delta=np.array([np.mean([r['utility'] for r in g if r['episode']==i and r['method']=='context_sparse'])-np.mean([r['utility'] for r in g if r['episode']==i and r['method']=='context_dense']) for i in range(args.test)])
            lo,hi=np.quantile(delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1),[.025,.975])
            print(f'n={n:2d} {regime:11s} delta={delta.mean():+.5f} CI=[{lo:+.5f}, {hi:+.5f}]')
    print(f'Saved: {args.output}')


if __name__=='__main__':
    main()
