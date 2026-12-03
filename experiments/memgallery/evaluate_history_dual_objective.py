#!/usr/bin/env python3
"""H6e development replay. NumPy and H6 v1 script required; no model calls."""
import argparse
import json
from pathlib import Path
import numpy as np
import evaluate_history_oracle_replay as base

EPS=base.EPS
METHODS=('weighted','pointwise','hybrid','uniform_mix','weighted_then_max')
BATCHES=(1,2,5,10)
LAMBDA=0.5  # fixed diagnostic; not tuned


def budget_weights(st,method):
    w=np.array([s[2] for s in st],dtype=float)
    g=np.array([max(0.,s[5]-s[6]) for s in st])
    m=g.max()
    if m<=EPS: return np.zeros_like(w)
    active=(g>=m-EPS).astype(float); active/=active.sum()
    if method=='weighted': return w
    if method=='pointwise': return active
    if method=='hybrid': return (1-LAMBDA)*w+LAMBDA*active
    if method=='uniform_mix': return (1-LAMBDA)*w+LAMBDA/len(w)
    if method=='weighted_then_max': return w if w@g>EPS else active
    raise ValueError(method)


def select(L,H,dom,mask,k,method,rng):
    if method in ('random','balanced'):
        return base.choose_batch(L,H,dom,mask,k,method,rng)
    st,upper,lower,ud,ld=base.state(L,H,dom)
    score=np.zeros_like(L)
    for (_,f,_,_,a,U,V,_,l),w in zip(st,budget_weights(st,method)):
        if len(f)<2 or U-V<=EPS or w<=0: continue
        base.witness_row(score,upper,ud,a,f,w)
        opt=f[l<=V+EPS]
        for i in opt: base.witness_row(score,lower,ld,int(i),f,w/len(opt))
    score*=H-L
    unavailable=mask.copy(); selected=[]
    for _ in range(k):
        eligible=~unavailable
        if not eligible.any(): break
        mx=score[eligible].max()
        if mx<=EPS:
            ij=min(map(tuple,np.argwhere(eligible)),key=lambda x:(int(unavailable[x[0]].sum()),int(unavailable[:,x[1]].sum()),x))
        else: ij=tuple(np.argwhere(eligible&(score>=mx-EPS))[0])
        ij=tuple(map(int,ij)); unavailable[ij]=True; selected.append(ij)
    return selected


def replay(R,T,S,dom,method,k,seed,known,recorded=None):
    mask=known.copy(); L=np.zeros_like(R); H=np.ones_like(R); H[known]=0.
    base.require(np.all(R[known]==0),'Structural zero violated')
    exact=base.state(R,R,dom)[0]
    rng=np.random.default_rng(seed); calls=tok=batch=0; sec=0.
    trace=[dict(calls=0,tokens=0,seconds=0.,resolved=int(mask.sum()),**base.metrics(base.state(L,H,dom)[0],exact))]
    selections=[]
    while not mask.all():
        selected=select(L,H,dom,mask,min(k,int((~mask).sum())),method,rng)
        base.require(bool(selected),'Empty selection')
        ids=[f'A{i:02d}_Q{q+1:02d}' for i,q in selected]
        if recorded is not None: base.require(ids==recorded[batch]['selected'],'Recorded order mismatch')
        for ij in selected:
            base.require(not mask[ij],'Duplicate acquisition')
            L[ij]=H[ij]=R[ij]; mask[ij]=True
            tok+=int(T[ij]); sec+=float(S[ij])
        calls+=len(selected); batch+=1
        m=base.metrics(base.state(L,H,dom)[0],exact)
        if recorded is not None: base.require(abs(m['gap']-recorded[batch-1]['gap_after'])<EPS,'Recorded gap mismatch')
        base.require(m['gap']<=trace[-1]['gap']+EPS and m['max_gap']<=trace[-1]['max_gap']+EPS,'Gap not monotone')
        trace.append(dict(calls=calls,tokens=tok,seconds=sec,resolved=int(mask.sum()),**m))
        selections.append(dict(batch=batch,calls=calls,cells=';'.join(ids)))
    base.require(np.allclose(L,R) and np.allclose(H,R),'Incomplete matrix')
    base.require(trace[-1]['max_gap']<=EPS and trace[-1]['max_excess']<=EPS,'Incomplete certification')
    return trace,selections


def summarize(trace,ref):
    d=base.summarize(trace,ref)
    # Common 100-call horizon, with zero tail after full resolution.
    for fld in ('gap','max_gap','excess','max_excess'):
        d[fld+'_auc']=sum((b['calls']-a['calls'])*a[fld] for a,b in zip(trace,trace[1:]))/100.
    d['weighted_zero_calls']=base.first(trace,'gap')['calls']
    for eps,tag in [(0.1,'010'),(0.05,'005')]:
        d['cert_eps_'+tag]=next(r['calls'] for r in trace if r['max_gap']<=eps+EPS)
    for n in (25,50,75):
        r=base.at(trace,'calls',n); d[f'max_gap_{n}']=r['max_gap']; d[f'max_excess_{n}']=r['max_excess']
    return d


def test_weights():
    st=[(0,None,1.,None,None,0.,0.),(1,None,0.,None,None,.3,0.)]
    for method in METHODS:
        v=budget_weights(st,method)
        base.require(np.all(v>=0) and np.isclose(v.sum(),1.),'Weight test')
        base.require((v[-1]>0)==(method!='weighted'),'Endpoint weight test')
    st[1]=(1,None,0.,None,None,0.,0.)
    for method in METHODS: base.require(np.all(budget_weights(st,method)==0),'Closed gap test')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=100)
    a=p.parse_args(); base.require(a.seeds>0,'Positive seeds required')
    test_weights()
    arms,probes,R,T,S,batches,source=base.load_archive(a.checkpoint)
    dom=base.domain(np.array([x['memory_bytes'] for x in arms]))
    known=np.zeros_like(R,dtype=bool)
    for i,arm in enumerate(arms): known[i,4]=arm['allocation'].split(':')[1][1]=='D'
    gate=R.copy(); gate[known]=0.
    empty=np.zeros_like(known)
    reference,_=replay(R,T,S,dom,'weighted',5,0,empty,batches)
    ref=base.first(reference,'max_gap')
    groups=[]; runs=[]; traces=[]; selections=[]
    for scenario,Rt,K in [('answer',R,empty),('gate_hidden',gate,empty),('gate_known',gate,known)]:
        # H6 v1 already covers random/balanced on the first two scenarios.
        configs=[(m,k,1) for m in METHODS for k in BATCHES]
        if scenario=='gate_known': configs += [(m,5,a.seeds) for m in ('random','balanced')]
        for method,bs,ns in configs:
            rr=[]
            for seed in range(ns):
                trace,sel=replay(Rt,T,S,dom,method,bs,seed,K)
                ident=dict(scenario=scenario,method=method,batch_size=bs,seed=seed)
                d=dict(**ident,known_zero_cells=int(K.sum()),**summarize(trace,ref))
                rr.append(d); runs.append(d)
                traces.extend(dict(**ident,**r) for r in trace)
                selections.extend(dict(**ident,**r) for r in sel)
            out=dict(scenario=scenario,method=method,batch_size=bs,n=ns,known_zero_cells=int(K.sum()))
            for fld in rr[0]:
                if fld in ('scenario','method','batch_size','seed','known_zero_cells'): continue
                v=np.array([r[fld] for r in rr]); out[fld+'_mean']=float(v.mean()); out[fld+'_sd']=float(v.std(ddof=1)) if ns>1 else None
            out['cert_by_75_rate']=float(np.mean([r['cert_calls']<=75 for r in rr]))
            groups.append(out)
            print(scenario,method,bs,'cert',round(out['cert_calls_mean'],3),'gapAUC',round(out['gap_auc_mean'],6),'maxAUC',round(out['max_gap_auc_mean'],6),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('runs',runs),('trajectories',traces),('selections',selections)]: base.writecsv(a.output/(name+'.csv'),rows)
    base.writecsv(a.output/'structural_zeros.csv',[dict(arm=x['arm_id'],allocation=x['allocation'],known_q05_zero=bool(known[i,4])) for i,x in enumerate(arms)])
    (a.output/'summary.json').write_text(json.dumps(dict(protocol='bamo-h6e-dual-objective-v1',archive_sha256=base.sha(a.checkpoint.read_bytes()),base_sha256=base.sha(Path(base.__file__).read_bytes()),script_sha256=base.sha(Path(__file__).read_bytes()),rho=base.RHO,lambda_fixed=LAMBDA,seeds=a.seeds,structural_zeros=int(known.sum()),reference_cost={k:ref[k] for k in ('calls','tokens','seconds')},auc_horizon_calls=100,scope='single selected development episode; fixed recorded costs; no model calls; structural zeros only in gate_known; full trajectories include post-certification oracle coverage',groups=groups),indent=2)+'\n')
    print('Saved:',a.output,flush=True)

if __name__=='__main__': main()
