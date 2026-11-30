"""Step 25D.4: full-supervision transfer diagnostic, nested development LOEO.
No target rewards enter prediction or model selection. No online claims.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import evaluate_mmdu_cross_episode_acquisition as cross
import evaluate_mmdu_budget_acquisition as base

ALPHAS=(0.,.25,.5,.75,1.)
LENGTHS=(.05,.15,.30)
KERNELS=('shared',)+tuple(f'local_{x:.2f}' for x in LENGTHS)


def public(e):
    return {k:e[k] for k in ('eid','states','cost','mu','phi','feas')}


def distance(bank):
    # RMS distance on the six normalized contextual columns across the aligned cube.
    x=np.stack([e['phi'][:,4:].ravel() for e in bank])
    return np.mean((x[:,None,:]-x[None,:,:])**2,axis=-1)


def covariance(bank, kind):
    K=cross.kernel(bank)
    if kind!='shared':
        ell=float(kind.split('_')[1])
        corr=np.exp(-distance(bank)/(2*ell**2))
        K=K*np.repeat(np.repeat(corr,16,axis=0),16,axis=1)
    return K


def posterior(pool,target,kind):
    assert set(target)=={'eid','states','cost','mu','phi','feas'}
    assert pool and all(e['eid']!=target['eid'] for e in pool)
    bank=[*pool,target]; n=16*len(pool)
    assert all(e['states']==target['states'] for e in pool)
    K=covariance(bank,kind)
    resid=np.concatenate([e['y']-e['mu'] for e in pool])
    delta=K[n:,:n]@np.linalg.solve(K[:n,:n],resid)
    return target['mu']+delta


def blend(target,post,alpha):
    return target['mu']+alpha*(post-target['mu'])


def metrics(e,p):
    return cross.evaluate(e,np.asarray(p)[None,:])[0]


def calibrate(pool):
    # Inner validation labels are only used here, after each inner prediction.
    assert len(pool)>=3
    rows=[]
    for kind in KERNELS:
        inner=[(v,posterior([s for s in pool if s['eid']!=v['eid']],public(v),kind)) for v in pool]
        for alpha in ALPHAS:
            vals=np.array([metrics(v,blend(v,p,alpha)) for v,p in inner])
            rows.append(dict(kernel=kind,alpha=alpha,inner_regret=float(vals[:,0].mean()),inner_mse=float(vals[:,2].mean())))
    # Prefer smaller updates when decisions tie. Prefer shared kernel over extra locality.
    key=lambda r:(round(r['inner_regret'],12),r['alpha'],KERNELS.index(r['kernel']))
    return min([r for r in rows if r['kernel']=='shared'],key=key),min(rows,key=key),rows


def run(a,scenario):
    bank=cross.load(a,scenario); records=[]; tuning=[]; decisions=[]; predrows=[]
    for target in bank:
        pool=[e for e in bank if e['eid']!=target['eid']]; t=public(target)
        posts={k:posterior(pool,t,k) for k in KERNELS}
        specs=[('prior_only','shared',0.),('shared_full','shared',1.)]
        specs.extend((f'shared_alpha_{alpha:.2f}','shared',alpha) for alpha in ALPHAS[1:-1])
        specs.extend((kind+'_full',kind,1.) for kind in KERNELS[1:])
        if len(pool)>=3:
            gs,gl,rows=calibrate(pool)
            tuning.extend(dict(target_episode=t['eid'],source_episodes=';'.join(e['eid'] for e in pool),**r) for r in rows)
            specs.extend([('nested_shared_gate',gs['kernel'],gs['alpha']),('nested_kernel_gate',gl['kernel'],gl['alpha'])])
        p0=metrics(target,t['mu'])[0]
        sal=float(np.mean([target['y'][f].max()-target['y'][i] for f,i in zip(target['feas'],target['sal'])]))
        for method,kind,alpha in specs:
            p=blend(t,posts[kind],alpha); r,u,m,ir=metrics(target,p)
            records.append(dict(target_episode=t['eid'],method=method,kernel=kind,alpha=alpha,source_labels=0 if method=='prior_only' else len(pool)*16,regret=r,utility=u,mse=m,informative_regret=ir,delta_regret=r-p0,salience_regret=sal))
            for i,(txt,alloc) in enumerate(t['states']):
                predrows.append(dict(target_episode=t['eid'],method=method,text=txt,allocation=alloc,cost=int(t['cost'][i]),prior=float(t['mu'][i]),prediction=float(p[i]),utility=float(target['y'][i])))
            for j,f in enumerate(t['feas']):
                i=base.choose(p,t['cost'],f); pi=base.choose(t['mu'],t['cost'],f); txt,alloc=t['states'][i]; y=target['y']
                decisions.append(dict(target_episode=t['eid'],method=method,budget=int(target['budgets'][j]),budget_fraction=(.1,.25,.5,.75)[j],selected=f'{txt}:{alloc}',changed=int(i!=pi),utility=float(y[i]),regret=float(y[f].max()-y[i]),delta_utility=float(y[i]-y[pi])))
    summary=[]
    for method in dict.fromkeys(r['method'] for r in records):
        q=[r for r in records if r['method']==method]; d=[r for r in decisions if r['method']==method]; delta=np.array([r['delta_regret'] for r in q]); dv=np.array([r['delta_utility'] for r in d]);
        summary.append(dict(method=method,episodes=len(q),regret=float(np.mean([r['regret'] for r in q])),utility=float(np.mean([r['utility'] for r in q])),mse=float(np.mean([r['mse'] for r in q])),informative_regret=float(np.nanmean([r['informative_regret'] for r in q])),better_episodes=int((delta < -1e-12).sum()),tie_episodes=int((abs(delta)<=1e-12).sum()),worse_episodes=int((delta>1e-12).sum()),changed_decisions=sum(r['changed'] for r in d),better_decisions=int((dv>1e-12).sum()),worse_decisions=int((dv < -1e-12).sum()),mean_alpha=float(np.mean([r['alpha'] for r in q])),salience_regret=float(np.mean([r['salience_regret'] for r in q]))))
    out=a.output/scenario; out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('summary',summary),('episode_summary',records),('decisions',decisions),('predictions',predrows),('inner_validation',tuning)]:
        if rows: base.write(out/(name+'.csv'),rows)
    print(f'{scenario}: episodes={len(bank)}',flush=True)
    for r in summary:
        print(f'{r["method"]:24s} regret={r["regret"]:.6f} mse={r["mse"]:.6f} better/tie/worse={r["better_episodes"]}/{r["tie_episodes"]}/{r["worse_episodes"]} alpha={r["mean_alpha"]:.3f}',flush=True)
    if not tuning: print('Nested selection skipped: insufficient source episodes.')


def self_test(a):
    bank=cross.load(a,'all'); target=bank[-1]; pool=bank[:-1]; t=public(target)
    for k in KERNELS:
        assert np.linalg.eigvalsh(covariance(bank,k)).min()>0
        p=posterior(pool,t,k)
        assert np.array_equal(blend(t,p,0),t['mu'])
        # The direct solve must match the original sequential full-data update.
        mu=np.concatenate([e['mu'] for e in bank]); K=covariance(bank,k)
        y=np.concatenate([e['y'] for e in pool])
        for i in range(len(y)): mu,K=base.update(mu,K,i,y[i])
        assert np.allclose(mu[-16:],p,atol=1e-10)
    p=posterior(pool,t,'shared'); alt=dict(target,y=1-target['y']); assert np.array_equal(p,posterior(pool,public(alt),'shared'))
    g,l,_=calibrate(pool); assert g['alpha'] in ALPHAS and l['kernel'] in KERNELS
    print('Self-test passed: positive definite kernels, sequential equivalence, zero gate, target reward isolation, nested selection.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-zip',type=Path,required=True); p.add_argument('--metadata-zip',type=Path,required=True); p.add_argument('--output',type=Path); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(a); return
    if a.output is None: p.error('--output is required')
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(protocol='transfer-aware-full-supervision-loeo-v1',alpha_grid=ALPHAS,length_grid=LENGTHS,inputs={str(q.name):hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.audit_zip,a.metadata_zip,Path(__file__),Path(cross.__file__),Path(base.__file__),Path(cross.ctx.__file__))},distance='RMS over six contextual columns across aligned 16-state cube',selection='Inner source LOEO regret, ties prefer lower alpha then shared kernel, then listed kernel order. No nested selection for two-episode sensitivity.',caveat='Post-hoc development replay; fixed candidate grid chosen after earlier development analysis; all source allocation labels available; no active acquisition or independent test. Target historical features allowed; target rewards evaluation only.')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    for scenario in ('all','exclude_flagged_queries'): run(a,scenario)
    print('Saved:',a.output)

if __name__=='__main__': main()
