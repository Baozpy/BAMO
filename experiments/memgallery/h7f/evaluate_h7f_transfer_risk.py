#!/usr/bin/env python3
"""Post-hoc H7f diagnostics and scenario-held-out risk calibration. No inference.
Requires the unmodified evaluate_h7e_transfer.py beside this script.
"""
import argparse, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import evaluate_h7e_transfer as ref

EPS=1e-10
RHO=.5

def lower_gain(S,a,b,rho=RHO):
    d=S[a]-S[b]
    return float((1-rho)*d.mean()+rho*d.min())

def rank(n,alpha):
    return math.ceil((n+1)*(1-alpha)-1e-12)

def quantile(scores,alpha):
    k=rank(len(scores),alpha)
    return sorted(scores)[k-1] if k<=len(scores) else float('inf')

def self_test():
    S=np.array([[0.,1.],[.5,.5]])
    assert abs(lower_gain(S,0,1)+.25)<EPS
    assert lower_gain(S,0,0)==0
    assert rank(3,.25)==3 and math.isinf(quantile([.1,.2,.3],.1))
    assert quantile([.1,.2,.3],.25)==.3
    # Even perfect proxy dominance need not transfer when y reverses it.
    S=np.array([[1.,1.],[0.,0.]])
    y=np.array([0.,1.]); d=ref.delta(S,y,.5)
    assert abs(d-2)<EPS and lower_gain(S,0,1)-d<=y[0]-y[1]+EPS

def run(args):
    self_test()
    assert ref.sha(Path(ref.__file__).read_bytes())=='11be009682e36c04cdc06cb88a195c6b985b5b7f599bbd2e7db726b6fd332e82', 'H7e dependency changed'
    with ref.verified(args.proxy,'proxy') as p, ref.verified(args.target,'target') as t, ref.verified(args.history,'history') as h:
        S0=ref.read(p,'audit/observed_matrices.json'); Y0=ref.read(t,'audit/observed_matrices.json'); D=ref.read(t,'protocol/h7e_prequery_decisions.json'); A=ref.read(t,'inputs/allocations.json'); Q=ref.read(t,'inputs/locked_targets.json')
        assert ref.sha(ref.canon(S0))=='83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da'
        assert ref.sha(ref.canon(Y0))=='f5337aba4a7bbbb3bb7a4ef7ac327f551dad1a8b619fef94e24d05b8c5fbcc8c'
        assert ref.sha(t.read('protocol/h7e_prequery_decisions.json'))=='1c4abc5956bd7412a5a3d3b1bd137797f201d31904851bf8c9adb31407cb52ff'
        rows=[];features=[]
        for ep,dec in D.items():
            arms=A[ep]; assert arms==ref.read(p,f'pool/{ep}/allocations.json')
            ids=[a['arm_id'] for a in arms]; costs=np.array([a['memory_bytes'] for a in arms]); probes=ref.read(p,f'pool/{ep}/probes.json'); qs=[q['probe_id'] for q in probes]
            S=np.array([[S0[ep][a+'_'+q]['reward'] for q in qs] for a in ids]); targets=[q for q in Q if q['episode_alias']==ep]
            for b in dec['budgets']:
                f=np.flatnonzero(costs<=b['budget']); assert [ids[i] for i in f]==b['feasible']; a=ids.index(b['proxy_robust']); r=ids.index(b['recent_first']); assert a in f and r in f
                rr=ref.robust_regrets(S[f]); assert a==int(f[np.flatnonzero(rr<=rr.min()+EPS)[0]])
                margin=lower_gain(S,a,r); avg=float((S[a]-S[r]).mean()); self_d=max(ref.delta(np.delete(S[f],j,axis=1),S[f,j],RHO) for j in range(S.shape[1]))
                assert -1-EPS<=margin<=avg+EPS<=1+EPS
                feat=dict(episode=ep,scenario=dec['scenario'],budget=b['budget'],weight=b['weight'],robust_arm=ids[a],recent_arm=ids[r],different=int(a!=r),proxy_margin=margin,proxy_mean_gain=avg,proxy_self_delta=self_d,round_difference=arms[a]['retained_rounds']-arms[r]['retained_rounds'],image_difference=len(arms[a]['image_ids'])-len(arms[r]['image_ids']),byte_difference=int(costs[a]-costs[r]))
                features.append(feat)
                for q in targets:
                    y=np.array([Y0[ep][i+'_'+q['target_id']]['reward'] for i in ids]); gain=float(y[a]-y[r]); d=ref.delta(S[f],y[f],RHO); residual=max(0.,margin-gain)
                    assert residual<=d+1e-7
                    rows.append(feat|dict(subset=q['subset'],point=q['point'],target_id=q['target_id'],recent_reward=float(y[r]),robust_reward=float(y[a]),oracle_reward=float(y[f].max()),target_gain=gain,delta=d,pair_residual=residual,negative_transfer=int(gain<-EPS),positive_transfer=int(gain>EPS),proxy_nonnegative=int(a!=r and margin>=-EPS),nonnegative_margin_failure=int(a!=r and margin>=-EPS and gain<-EPS)))
    assert len(rows)==164 and len(features)==94
    novel=[x for x in rows if x['subset']=='novel']; scenarios=sorted({x['scenario'] for x in novel}); assert len(scenarios)==4
    scores={s:dict(global_delta=max(x['delta'] for x in novel if x['scenario']==s),pair_residual=max(x['pair_residual'] for x in novel if x['scenario']==s),self_offset=max(0.,max(x['delta']-x['proxy_self_delta'] for x in novel if x['scenario']==s))) for s in scenarios}
    cal=[];folds=[]
    for s in scenarios:
        train=[scores[v] for v in scenarios if v!=s]; thresholds={k:quantile([x[k] for x in train],.25) for k in scores[s]}
        folds.append(dict(heldout=s,calibration_scenarios=len(train),**thresholds,heldout_global_delta=scores[s]['global_delta'],heldout_pair_residual=scores[s]['pair_residual'],heldout_self_offset=scores[s]['self_offset']))
        for x in novel:
            if x['scenario']!=s: continue
            # Policies fixed by construction; heldout target only used below for evaluation.
            for method,d in [('recent_first',None),('proxy_robust',None),('proxy_margin_only',0.),('loso_global_delta',thresholds['global_delta']),('loso_self_offset',min(2.,x['proxy_self_delta']+thresholds['self_offset'])),('loso_pair_residual',thresholds['pair_residual']),('universal_delta_2',2.)]:
                switch=int(x['different'] and (method=='proxy_robust' or (d is not None and x['proxy_margin']>d+EPS)))
                val=x['robust_reward'] if switch else x['recent_reward']; gain=val-x['recent_reward'];
                # global calibration checks full contrast; pair calibration checks only selected contrast.
                covered=1 if d is None else int((x['pair_residual'] if method in ('loso_pair_residual','proxy_margin_only') else x['delta'])<=d+EPS)
                cal.append(x|dict(method=method,threshold='' if d is None else d,switch=switch,reward=val,gain=gain,regret=x['oracle_reward']-val,harm=int(gain<-EPS),covered=covered))
    diag=ref.aggregate(rows,['subset'],['target_gain','proxy_margin','proxy_mean_gain','delta','pair_residual','negative_transfer','positive_transfer','different','proxy_nonnegative','nonnegative_margin_failure','round_difference','image_difference','byte_difference'])
    ag=ref.aggregate(cal,['method'],['reward','gain','regret','harm','switch','covered'])
    simultaneous=[]
    for method in ['proxy_margin_only','loso_global_delta','loso_self_offset','loso_pair_residual','universal_delta_2']:
        for s in scenarios:
            rs=[x for x in cal if x['method']==method and x['scenario']==s]
            simultaneous.append(dict(method=method,scenario=s,all_budgets_covered=int(all(x['covered'] for x in rs)),any_harm=int(any(x['harm'] for x in rs)),any_switch=int(any(x['switch'] for x in rs))))
    args.output.mkdir(parents=True,exist_ok=True); assert not any(args.output.iterdir()),'output must be empty'
    for name,data in [('diagnostic_rows',rows),('proxy_features',features),('calibration_rows',cal),('folds',folds),('simultaneous_coverage',simultaneous)]: ref.writecsv(args.output/(name+'.csv'),data)
    for name,levels in [('diagnostic',diag),('policy',ag)]:
        for level,data in zip(['target','episode','scenario','macro'],levels):ref.writecsv(args.output/(name+'_'+level+'.csv'),data)
    summary=dict(protocol='bamo-h7f-posthoc-transfer-risk-v1',scope='post-hoc exploratory; scenario-held-out calibration on original-train novel targets; no test data, no inference; full proxy only; no distribution-free guarantee',archives=ref.LOCKS,script_sha256=ref.sha(Path(__file__).read_bytes()),dependency_sha256=ref.sha(Path(ref.__file__).read_bytes()),model_calls=0,diagnostic_rows=len(rows),feature_rows=len(features),calibration_rows=len(cal),novel_targets=len({x['target_id'] for x in novel}),novel_scenarios=len(scenarios),folds=folds,calibration_rank={str(a):rank(3,a) for a in [.25,.1,.05]},coverage_note='covered is a placeholder 1 for uncalibrated recent_first and proxy_robust; margin_only checks pair residual <= 0; report calibrated coverage separately',diagnostic_macro=diag[-1],policy_macro=ag[-1],simultaneous_coverage=simultaneous)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n'); print('H7f complete:',len(rows),'diagnostic rows;',len(cal),'policy rows; no model calls')
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); dl=Path.home()/'Downloads'
    ap.add_argument('--proxy',type=Path,default=dl/'bamo_h7_final_oracle_audit_v1.zip');ap.add_argument('--target',type=Path,default=dl/'bamo_h7e_final_target_oracle_audit_v1.zip');ap.add_argument('--history',type=Path,default=dl/'bamo_h7_history_probes_v1.zip');ap.add_argument('--output',type=Path,default=Path('results/memgallery/h7f_transfer_risk_v1'));ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:self_test();print('H7f self-test passed; no inference.')
    else:run(args)
