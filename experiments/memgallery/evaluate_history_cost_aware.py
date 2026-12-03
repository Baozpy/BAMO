#!/usr/bin/env python3
"""H6g: cost-aware joint acquisition; development-only fixed-outcome replay.
Costs for unqueried cells are estimated from request metadata, never oracle costs.
Requires unchanged H6, H6e, H6f modules and NumPy.
"""
import argparse, itertools, json, time, zipfile
from pathlib import Path
import numpy as np
import evaluate_history_oracle_replay as base
import evaluate_history_dual_objective as dual
import evaluate_history_joint_batch as joint

EPS=base.EPS
PRIOR=np.array([128.,1000.,256.])
RIDGE=4.
METHODS=('joint_mc','joint_static_cost','joint_adaptive_cost')

def features(path,arms,probes):
    X=np.empty((len(arms),len(probes),3))
    with zipfile.ZipFile(path) as z:
        cells={x['cell_id']:x for x in json.loads(z.read(base.POOL+'cells.json'))}
        for i,a in enumerate(arms):
            for q,p in enumerate(probes):
                cid=a['arm_id']+'_'+p['probe_id']; c=cells[cid]
                raw=z.read(base.POOL+'prompts/'+cid+'.txt')
                base.require(base.sha(raw)==c['prompt_sha256'],'Prompt hash '+cid)
                X[i,q]=[1.,len(raw)/4000.,len(c['image_hashes'])]
    return X

def estimate(X,observed,method):
    # Nonnegative ridge around fixed engineering prior, solved by face enumeration.
    # NaN entries are unqueried or free structural zeros; neither is training data.
    beta=PRIOR.copy(); mask=np.isfinite(observed)
    if method=='joint_adaptive_cost' and mask.any():
        A=X[mask]; y=observed[mask]; best=np.inf
        for bits in itertools.product((False,True),repeat=3):
            keep=np.array(bits); v=np.zeros(3)
            if keep.any():
                B=A[:,keep]; v[keep]=np.linalg.solve(B.T@B+RIDGE*np.eye(keep.sum()),B.T@y+RIDGE*PRIOR[keep])
            if (v<0).any(): continue
            loss=float(np.sum((A@v-y)**2)+RIDGE*np.sum((v-PRIOR)**2))
            if loss<best: beta=v; best=loss
    return np.maximum(1.,X@beta),beta

def select(L,H,dom,mask,rng,method,pred):
    n=min(joint.SHORTLIST,int((~mask).sum())); k=min(joint.K,n)
    c=dual.select(L,H,dom,mask,n,'weighted_then_max',rng)
    J=float(joint.objective(L[None],H[None],dom)[0])
    if n==k or J<=EPS: return c[:k],None
    base.require(all(L[ij]==0 and H[ij]==1 for ij in c),'Unexpected interval')
    draws=rng.integers(0,3,size=(joint.FANTASIES,n))/2.
    sets=list(itertools.combinations(range(n),k)); vals=joint.scores(L,H,dom,c,sets,draws)
    costs=np.array([sum(pred[c[j]] for j in ss) for ss in sets]); gains=np.maximum(0.,J-vals)
    unit=min(range(len(sets)),key=lambda j:(round(float(vals[j]),12),sets[j]))
    if method=='joint_mc': best=unit
    else: best=min(range(len(sets)),key=lambda j:(-round(float(1000*gains[j]/costs[j]),12),sets[j]))
    base.require(gains[best]/costs[best]+EPS>=gains[unit]/costs[unit] or method=='joint_mc','Rate search failure')
    pick=sets[best]
    return [c[j] for j in pick],dict(predicted_gain=float(gains[best]),predicted_tokens=float(costs[best]),unit_predicted_gain=float(gains[unit]),unit_predicted_tokens=float(costs[unit]),objective_before=J)

def replay(R,T,S,dom,known,X,method,seed):
    L=np.zeros_like(R); H=np.ones_like(R); H[known]=0.; mask=known.copy()
    base.require(np.all(R[known]==0),'Structural zero violated')
    obs=np.full(R.shape,np.nan); rng=np.random.default_rng(seed); exact=base.state(R,R,dom)[0]
    calls=tokens=0; seconds=planning=0.; decisions=[]; errors=[]
    trace=[dict(calls=0,tokens=0,seconds=0.,**base.metrics(base.state(L,H,dom)[0],exact))]
    while not mask.all():
        active=trace[-1]['max_gap']>EPS; t=time.perf_counter(); pred,beta=estimate(X,obs,method)
        sel,info=select(L,H,dom,mask,rng,method,pred)
        if active: planning+=time.perf_counter()-t
        base.require(len(sel)==min(joint.K,int((~mask).sum())) and len(set(sel))==len(sel),'Invalid batch')
        spent=0
        for ij in sel:
            base.require(not mask[ij] and np.isnan(obs[ij]),'Duplicate')
            L[ij]=H[ij]=R[ij]; mask[ij]=True
            obs[ij]=T[ij]; spent+=int(T[ij]); seconds+=float(S[ij])
            if active: errors.append(abs(float(pred[ij])-float(T[ij]))/float(T[ij]))
        tokens+=spent; calls+=len(sel); m=base.metrics(base.state(L,H,dom)[0],exact)
        base.require(m['gap']<=trace[-1]['gap']+EPS and m['max_gap']<=trace[-1]['max_gap']+EPS,'Nonmonotone gap')
        trace.append(dict(calls=calls,tokens=tokens,seconds=seconds,**m))
        if info is not None: decisions.append(dict(calls=calls,cells=';'.join(f'A{i:02d}_Q{q+1:02d}' for i,q in sel),**info,realized_tokens=spent,realized_gain=info['objective_before']-.5*(m['gap']+m['max_gap']),beta_intercept=float(beta[0]),beta_text=float(beta[1]),beta_image=float(beta[2])))
    base.require(trace[-1]['max_gap']<=EPS and trace[-1]['max_excess']<=EPS,'Incomplete certification')
    return trace,decisions,planning,float(np.mean(errors)) if errors else 0.

def cost_auc(trace,field,axis,horizon):
    return sum(max(0.,min(horizon,b[axis])-min(horizon,a[axis]))*a[field] for a,b in zip(trace,trace[1:]))/horizon

def test():
    joint.test(); X=np.array([[[1.,0.,0.],[1.,1.,0.],[1.,1.,1.]]]); O=np.full((1,3),np.nan)
    p,b=estimate(X,O,'joint_adaptive_cost'); base.require(np.allclose(b,PRIOR),'Prior parity')
    O[0,0]=64.; q,c=estimate(X,O,'joint_adaptive_cost'); base.require(q[0,0]<p[0,0] and (c>=0).all(),'Online adaptation')
    base.require(np.allclose(estimate(X,O,'joint_static_cost')[0],p),'Static parity')
    tr=[dict(tokens=0,gap=1.),dict(tokens=2,gap=.5),dict(tokens=4,gap=0.)]
    base.require(abs(cost_auc(tr,'gap','tokens',3)-2.5/3)<EPS,'Cost AUC')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,default=3);a=p.parse_args()
    base.require(a.seeds>=3,'At least 3 seeds required for H6f parity');test()
    arms,probes,R,T,S,batches,_=base.load_archive(a.checkpoint);X=features(a.checkpoint,arms,probes);dom=base.domain(np.array([x['memory_bytes'] for x in arms]));known=np.zeros_like(R,dtype=bool)
    for i,arm in enumerate(arms): known[i,4]=arm['allocation'].split(':')[1][1]=='D'
    gate=R.copy();gate[known]=0.;empty=np.zeros_like(known)
    ref=base.first(dual.replay(R,T,S,dom,'weighted',5,0,empty,batches)[0],'max_gap')
    ht=float(T.sum());hs=float(S.sum());runs=[];trajectories=[];decisions=[];groups=[]
    for scenario,Rt,K0 in [('answer',R,empty),('gate_hidden',gate,empty),('gate_known',gate,known)]:
        for method in METHODS:
            rows=[]
            for seed in range(a.seeds):
                tr,ds,planning,mape=replay(Rt,T,S,dom,K0,X,method,seed)
                if method=='joint_mc' and seed<3:
                    old=joint.replay(Rt,T,S,dom,K0,'joint_mc',seed)[0]
                    base.require(tr==old,'H6f trajectory mismatch')
                ident=dict(scenario=scenario,method=method,seed=seed,batch_size=joint.K)
                d=dict(**ident,**dual.summarize(tr,ref),planning_seconds=planning,prequential_token_mape=mape)
                for axis,horizon in [('tokens',ht),('seconds',hs)]:
                    for fld in ('gap','max_gap','excess','max_excess'):d[f'{fld}_{axis}_auc']=cost_auc(tr,fld,axis,horizon)
                rows.append(d);runs.append(d);trajectories.extend(dict(**ident,**r) for r in tr);decisions.extend(dict(**ident,**r) for r in ds)
                print(scenario,method,seed,'cert',d['cert_calls'],'tokens',d['cert_tokens'],'max_token_auc',round(d['max_gap_tokens_auc'],6),'MAPE',round(mape,3),flush=True)
            g=dict(scenario=scenario,method=method,n=len(rows))
            for f in rows[0]:
                if f in ident:continue
                v=np.array([r[f] for r in rows]);g[f+'_mean']=float(v.mean());g[f+'_sd']=float(v.std(ddof=1))
            groups.append(g)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('runs',runs),('trajectories',trajectories),('decisions',decisions)]:base.writecsv(a.output/(name+'.csv'),rows)
    summary=dict(protocol='bamo-h6g-cost-aware-v1',archive_sha256=base.sha(a.checkpoint.read_bytes()),base_sha256=base.sha(Path(base.__file__).read_bytes()),dual_sha256=base.sha(Path(dual.__file__).read_bytes()),joint_sha256=base.sha(Path(joint.__file__).read_bytes()),script_sha256=base.sha(Path(__file__).read_bytes()),rho=base.RHO,batch_size=joint.K,shortlist=joint.SHORTLIST,fantasies=joint.FANTASIES,seeds=a.seeds,prior=PRIOR.tolist(),ridge=RIDGE,cost_horizons=dict(tokens=ht,seconds=hs),reference_cost={k:ref[k] for k in ('calls','tokens','seconds')},scope='single selected development episode; cost predictions from prompt metadata and previously acquired token counts only; recorded time is evaluation only; no model calls; H6f first three seeds parity checked; no tuning',groups=groups)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('Saved:',a.output,flush=True)

if __name__=='__main__':main()
