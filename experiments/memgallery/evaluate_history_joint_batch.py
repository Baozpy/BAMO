#!/usr/bin/env python3
"""H6f: development-only joint acquisition. Requires unchanged H6/H6e modules."""
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
import evaluate_history_oracle_replay as base
import evaluate_history_dual_objective as dual
K, SHORTLIST, FANTASIES = 5, 8, 12
EPS = base.EPS


def objective(L,H,dom):
    def contrast(A,B):
        d=B[:,None,:,:]-A[:,:,None,:]
        i=np.arange(A.shape[1]); d[:,i,i,:]=0
        return (1-base.RHO)*d.mean(-1)+base.RHO*d.max(-1)
    U,V=contrast(L,H),contrast(H,L)
    g=np.stack([np.maximum(0,U[:,f[:,None],f].max(-1).min(-1)-V[:,f[:,None],f].max(-1).min(-1)) for _,f,_,_ in dom],axis=1)
    return .5*(g@np.array([x[2] for x in dom])+g.max(1))


def scores(L,H,dom,c,sets,draws):
    # Common fantasy samples; the selection function never receives oracle rewards.
    out=[]; m=len(draws)
    for start in range(0,len(sets),16):
        ss=sets[start:start+16]; n=len(ss)
        A=np.broadcast_to(L,(n,m,*L.shape)).copy(); B=np.broadcast_to(H,A.shape).copy()
        for b,subset in enumerate(ss):
            for j in subset:
                i,q=c[j]; A[b,:,i,q]=B[b,:,i,q]=draws[:,j]
        out.extend(objective(A.reshape(-1,*L.shape),B.reshape(-1,*L.shape),dom).reshape(n,m).mean(1))
    return np.array(out)


def select(L,H,dom,mask,rng,method):
    n=min(SHORTLIST,int((~mask).sum())); k=min(K,n)
    c=dual.select(L,H,dom,mask,n,'weighted_then_max',rng)
    J=float(objective(L[None],H[None],dom)[0])
    if n==k or J<=EPS: return c[:k],None
    base.require(all(L[ij]==0 and H[ij]==1 for ij in c),'Unexpected interval')
    draws=rng.integers(0,3,size=(FANTASIES,n))/2.
    single=scores(L,H,dom,c,[(j,) for j in range(n)],draws)
    add=tuple(sorted(sorted(range(n),key=lambda j:(round(float(single[j]),12),j))[:k]))
    if method=='additive_mc':
        pick=add
        value=float(scores(L,H,dom,c,[pick],draws)[0]); advantage=None
    else:
        sets=list(itertools.combinations(range(n),k)); vals=scores(L,H,dom,c,sets,draws)
        best=min(range(len(sets)),key=lambda j:(round(float(vals[j]),12),sets[j])); ai=sets.index(add)
        base.require(vals[best]<=vals[ai]+EPS,'Joint SAA inferior to additive candidate')
        pick=sets[best]; value=float(vals[best]); advantage=float(vals[ai]-vals[best])
    return [c[j] for j in pick],dict(objective_before=J,predicted_joint_gain=J-value,predicted_additive_sum=float(sum(J-single[j] for j in pick)),joint_vs_additive_predicted_advantage=advantage)


def replay(R,T,S,dom,known,method,seed):
    L=np.zeros_like(R); H=np.ones_like(R); H[known]=0; mask=known.copy()
    base.require(np.all(R[known]==0),'Structural zero violated')
    rng=np.random.default_rng(seed); exact=base.state(R,R,dom)[0]
    calls=tokens=0; seconds=planning=0.; decisions=[]
    trace=[dict(calls=0,tokens=0,seconds=0.,**base.metrics(base.state(L,H,dom)[0],exact))]
    while not mask.all():
        t=time.perf_counter()
        if method=='weighted_then_max': sel=dual.select(L,H,dom,mask,K,method,rng); info=None
        else: sel,info=select(L,H,dom,mask,rng,method)
        if trace[-1]['max_gap']>EPS: planning+=time.perf_counter()-t
        base.require(len(sel)==min(K,int((~mask).sum())) and len(set(sel))==len(sel),'Invalid batch')
        for ij in sel:
            base.require(not mask[ij],'Repeated cell'); L[ij]=H[ij]=R[ij]; mask[ij]=True
            tokens+=int(T[ij]); seconds+=float(S[ij])
        calls+=len(sel); m=base.metrics(base.state(L,H,dom)[0],exact)
        base.require(m['gap']<=trace[-1]['gap']+EPS and m['max_gap']<=trace[-1]['max_gap']+EPS,'Nonmonotone gap')
        trace.append(dict(calls=calls,tokens=tokens,seconds=seconds,**m))
        if info is not None: decisions.append(dict(calls=calls,cells=';'.join(f'A{i:02d}_Q{q+1:02d}' for i,q in sel),**info,realized_gain=info['objective_before']-.5*(m['gap']+m['max_gap'])))
    base.require(trace[-1]['max_gap']<=EPS and trace[-1]['max_excess']<=EPS,'Incomplete certification')
    return trace,decisions,planning


def test():
    rng=np.random.default_rng(310); dom=base.domain(np.arange(6)); L=rng.integers(0,2,(6,3))/2; H=np.maximum(L,rng.integers(0,3,(6,3))/2)
    def scalar(A,B):
        st=base.state(A,B,dom)[0]; g=np.array([x[5]-x[6] for x in st]); return .5*(g@np.array([x[2] for x in st])+g.max())
    base.require(np.isclose(objective(L[None],H[None],dom)[0],scalar(L,H)),'Vector parity')
    base.require(objective(L[None],L[None],dom)[0]<=EPS,'Exact gap')
    L=np.zeros((6,3)); H=np.ones_like(L); c=[(0,0),(1,1),(2,2)]; ss=[(0,),(1,2)]; d=np.array([[0,.5,1],[1,0,.5]])
    for subset,v in zip(ss,scores(L,H,dom,c,ss,d)):
        vals=[]
        for row in d:
            a=L.copy(); b=H.copy()
            for j in subset: a[c[j]]=b[c[j]]=row[j]
            vals.append(scalar(a,b))
        base.require(np.isclose(v,np.mean(vals)),'Subset parity')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--seeds',type=int,default=3); a=p.parse_args()
    base.require(a.seeds>0,'Positive seeds required'); test()
    arms,probes,R,T,S,batches,_=base.load_archive(a.checkpoint); dom=base.domain(np.array([x['memory_bytes'] for x in arms])); known=np.zeros_like(R,dtype=bool)
    for i,arm in enumerate(arms): known[i,4]=arm['allocation'].split(':')[1][1]=='D'
    gate=R.copy(); gate[known]=0; empty=np.zeros_like(known)
    ref=base.first(dual.replay(R,T,S,dom,'weighted',5,0,empty,batches)[0],'max_gap')
    runs=[]; trajectories=[]; decisions=[]; groups=[]
    for scenario,Rt,K0 in [('answer',R,empty),('gate_hidden',gate,empty),('gate_known',gate,known)]:
        for method in ('weighted_then_max','additive_mc','joint_mc'):
            rows=[]
            for seed in range(1 if method=='weighted_then_max' else a.seeds):
                tr,ds,planning=replay(Rt,T,S,dom,K0,method,seed); ident=dict(scenario=scenario,method=method,seed=seed,batch_size=K)
                d=dict(**ident,**dual.summarize(tr,ref),planning_seconds=planning); rows.append(d); runs.append(d)
                trajectories.extend(dict(**ident,**r) for r in tr); decisions.extend(dict(**ident,**r) for r in ds)
                print(scenario,method,seed,'cert',d['cert_calls'],'gap_auc',round(d['gap_auc'],6),'max_auc',round(d['max_gap_auc'],6),'planning_s',round(planning,3),flush=True)
            group=dict(scenario=scenario,method=method,n=len(rows))
            for f in ('cert_calls','gap_auc','max_gap_auc','excess_auc','max_excess_auc','cert_tokens','cert_seconds','planning_seconds'):
                x=np.array([r[f] for r in rows]); group[f+'_mean']=float(x.mean()); group[f+'_sd']=float(x.std(ddof=1)) if len(x)>1 else None
            groups.append(group)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('runs',runs),('trajectories',trajectories),('decisions',decisions)]: base.writecsv(a.output/(name+'.csv'),rows)
    summary=dict(protocol='bamo-h6f-joint-batch-v1',archive_sha256=base.sha(a.checkpoint.read_bytes()),base_sha256=base.sha(Path(base.__file__).read_bytes()),dual_sha256=base.sha(Path(dual.__file__).read_bytes()),script_sha256=base.sha(Path(__file__).read_bytes()),rho=base.RHO,batch_size=K,shortlist=SHORTLIST,fantasies=FANTASIES,seeds=a.seeds,scope='one development episode, fixed recorded outcomes, uncalibrated independent uniform categorical fantasies, exhaustive only within shortlist, no model calls; planning time until certification',groups=groups)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print('Saved:',a.output,flush=True)

if __name__=='__main__': main()
