#!/usr/bin/env python3
"""Development-only transfer signal diagnostic. No QA generation, no held-out data.
Rebuild the exact training table from sealed group intervals and support decisions.
Predict conservative QA gaps (equivalently discrepancy h=L_S-f), not raw QA answers.
No automatic method selection or calibration authorization.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, os, tempfile
from pathlib import Path
import numpy as np

BASE=Path('results/step33')
SUP=BASE/'yanami_development_acquisition_run_v1'
LOCK=BASE/'yanami_development_qa_protocol_v1'
RUN=BASE/'yanami_development_qa_run_v1'
REPORT=BASE/'yanami_development_qa_analysis_v1'
OUT=BASE/'yanami_development_transfer_diagnostic_v1'
PINS={SUP:'b39ca1e5d92a76f0eef2f493d51f879b5955bec1578eca5495f7a37ab8162306',LOCK:'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',RUN:'06298b66006ed839185fc860c6456854e72344f62b178147e388089200871b62'}
PUBLIC={'accuracy.json':'cd1d1091ca6a84972591ae3762c69c8e961576642b9dafbcf24a44f927736574','paired_contrasts.json':'82718416788653f08af7ca6d4fe969da0bf44ecb7b81631ff68f70f67d82f544','policy_costs.json':'d227c222a68b7592971937b87207d074ddc999300fb7ad52e19b1e4c8494590e','summary.json':'044fda1a12b38d3d6ab1be4eb4efeac367a30b90d572e121de5822d370640e0f'}
QA_SHA='3ace56a6ccd999373263aba2c44f5dce862dbd494d247a1e240255430fc8bb6f'
FEATURES=('support_lower','support_width','downgrade_fraction','upgrade_fraction','relative_cost_change')
LAMBDA=1.0
ZERO=dict(model_calls=0,calibration_qa_values_read=0,test_qa_values_read=0,network_downloads=0,calibration_authorized=False,predictor_frozen_for_calibration=False)

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def equal(a,b,m):req(canon(a)==canon(b),m)
def verify(d,pin=None):
    req(d.is_dir() and not d.is_symlink() and not any(p.is_symlink() for p in d.rglob('*')),'Invalid directory '+str(d));m=read(d/'manifest.json');h=digest(d/'manifest.json');req(pin is None or h==pin,'Manifest mismatch '+str(d));req(set(m)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}-{'manifest.json'},'Manifest coverage mismatch '+str(d))
    for k,v in m.items():req(digest(d/k)==v,'Member mismatch '+str(d/k))
    return h

def load_qa(root):
    p=root/'experiments/step33/run_step33_development_qa.py';req(digest(p)==QA_SHA,'QA runner mismatch');s=importlib.util.spec_from_file_location('bamo33qa_diagnostic',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def recover(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');pins={str(k):verify(root/k,v) for k,v in PINS.items()};pins[str(REPORT)]=verify(root/REPORT)
    for k,v in PUBLIC.items():req(digest(root/REPORT/k)==v,'Uploaded aggregate differs from local report '+k)
    qa=load_qa(root);dec=read(root/SUP/'budget_decisions_private.json');links=read(root/LOCK/'logical_links_private.json');groups=read(root/LOCK/'generation_plan_private.json');res=read(root/RUN/'group_results_private.json')
    req(len(dec)==720 and len(links)==2880 and len(groups)==len(res)==752,'Unexpected decision/group coverage');req(len({x['group'] for x in groups})==752 and set(res)=={x['group'] for x in groups},'Group mismatch')
    req(all(r['interval'] in ([0,0],[1,1],[0,1]) for r in res.values()),'Invalid QA intervals');req(collections.Counter(tuple(r['interval']) for r in res.values())[(0,1)]==2,'Unexpected unknown count')
    acc,contr,rows=qa.analyses(dec,links,res);equal(acc,read(root/REPORT/'accuracy.json'),'Rebuilt accuracy mismatch');equal(contr,read(root/REPORT/'paired_contrasts.json'),'Rebuilt contrasts mismatch');equal(rows,read(root/REPORT/'transfer_training_private.json'),'Rebuilt training mismatch')
    req(len(rows)==360 and len({r['component'] for r in rows})==20 and sum(not r['prequery_features']['same_allocation'] for r in rows)==104,'Unexpected training coverage')
    # Check all-D/all-M paired diagnostic using physical generation groups only once per episode/capability.
    lu={(x['episode'],x['policy'],x['budget_index'],x['capability']):x['group'] for x in links};diag=[]
    for e in sorted({x['episode'] for x in dec}):
        for c in sorted({x['capability'] for x in links}):
            keys=[]
            for p in ('all_D_text_only','all_M_diagnostic'):
                k={lu[e,p,b,c] for b in (1,2,3)};req(len(k)==1,'All-D/M not invariant across budgets');keys.append(next(iter(k)))
            diag.append(dict(component=e,capability=c,all_D_group=keys[0],all_M_group=keys[1],all_D_interval=res[keys[0]]['interval'],all_M_interval=res[keys[1]]['interval']))
    req(len(diag)==80,'Diagnostic coverage');return rows,diag,pins

def vector(r):
    f=r['prequery_features'];q=f['q'];budget=f['budget'];req(q>0 and budget>0,'Invalid denominators');x=np.array([f['support_mean_lower'],f['support_mean_upper']-f['support_mean_lower'],f['downgrades']/q,f['upgrades']/q,(f['memory_bytes']-f['reference_memory_bytes'])/budget],float);req(np.isfinite(x).all(),'Invalid features');return x

def outcome(r):
    g=r['qa_gap'];lo,hi=float(g['lower']),float(g['upper']);L=r['prequery_features']['support_mean_lower'];req(-1<=lo<=hi<=1 and abs(r['transfer_residual_lower']-(L-hi))<1e-10 and abs(r['transfer_residual_upper']-(L-lo))<1e-10,'Invalid target interval');return lo,hi

def pair(r):return (r['component'],r['allocation'],r['reference'])
def weights(rows):
    # Each active component gets equal total weight; each distinct physical
    # candidate/reference pair within it gets equal weight; policy replicas split it.
    n=collections.Counter(pair(r) for r in rows);per=collections.Counter(k[0] for k in n)
    return np.array([1/(per[r['component']]*n[pair(r)]) for r in rows],float)

def fit(rows):
    req(len(rows)>0,'Empty training');x=np.stack([vector(r) for r in rows]);y=np.array([outcome(r)[0] for r in rows]);w=weights(rows);w/=w.sum();mu=w@x;scale=np.sqrt(w@((x-mu)**2));scale=np.where(scale>1e-9,scale,1.);z=(x-mu)/scale;ym=float(w@y);beta=np.linalg.solve(z.T@(w[:,None]*z)+LAMBDA*np.eye(len(FEATURES)),z.T@(w*(y-ym)))
    return dict(feature_names=list(FEATURES),mean=mu.tolist(),scale=scale.tolist(),coefficients=beta.tolist(),intercept=ym,ridge_lambda=LAMBDA,target='conservative_QA_gap_lower',discrepancy_transform='h=L_S-predicted_gap',weighting='equal active component, unique physical pair within component, divided across replicas',clip=[-1,1])

def pred(model,r):return float(np.clip(model['intercept']+((vector(r)-model['mean'])/model['scale'])@np.array(model['coefficients']),-1,1))
def sign(lo,hi):return 'positive' if lo>0 else 'negative' if hi<0 else 'tie' if lo==hi==0 else 'ambiguous'
def diagnostic(rows):
    req(len({(r['component'],r['policy'],r['budget_index']) for r in rows})==len(rows),'Duplicate row');active=[]
    for r in rows:
        f=r['prequery_features'];lo,hi=outcome(r);same=r['allocation']==r['reference'];req(same==f['same_allocation'],'Reference flag mismatch');req(not same or lo==hi==0,'Reference contrast not zero');vector(r)
        if not same:active.append(r)
    comps=sorted({r['component'] for r in rows});act=sorted({r['component'] for r in active});req(len(act)>=2,'Insufficient nonreference components')
    pairs={}
    for r in active:
        k=pair(r);v=outcome(r);req(pairs.setdefault(k,v)==v,'Same physical pair has inconsistent QA gap')
    counts=collections.Counter(sign(*v) for v in pairs.values());out=[];folds=[]
    for c in act:
        train=[r for r in active if r['component']!=c];test=[r for r in active if r['component']==c];req(c not in {r['component'] for r in train},'Component leakage');m=fit(train);w=weights(train);const=float(np.average([outcome(r)[0] for r in train],weights=w));folds.append(dict(heldout=c,training_components=len({r['component'] for r in train}),test_rows=len(test)))
        for r in test:
            lo,hi=outcome(r);L=r['prequery_features']['support_mean_lower'];out.append(dict(component=c,policy=r['policy'],budget_index=r['budget_index'],allocation=r['allocation'],reference=r['reference'],qa_lower=lo,qa_upper=hi,support_lower=L,predictions={'zero_gap':0.,'constant_LOCO':const,'support_lower_uncorrected':L,'ridge_LOCO':pred(m,r)}))
    def metrics(p):
        w=weights(out);w/=w.sum();y=np.array([r['qa_lower'] for r in out]);yhi=np.array([r['qa_upper'] for r in out]);v=np.array([r['predictions'][p] for r in out]);accept=v>1e-8
        # All are exploratory uncalibrated predictions, not a certificate.
        return dict(weighted_MAE_lower=float(w@abs(v-y)),weighted_MSE_lower=float(w@((v-y)**2)),weighted_mean_overstatement=float(w@np.maximum(v-y,0)),positive_prediction_rows=int(accept.sum()),positive_prediction_weight=float(w@accept),positive_with_nonpositive_lower=int((accept&(y<=0)).sum()),positive_with_strict_negative_upper=int((accept&(yhi<0)).sum()),positive_with_positive_lower=int((accept&(y>0)).sum()))
    mets={p:metrics(p) for p in out[0]['predictions']};sub={}
    for p in sorted({r['policy'] for r in active}):
        rr=[r for r in active if r['policy']==p];sub[p]=dict(nonreference_rows=len(rr),components=len({r['component'] for r in rr}),qa_sign_counts=dict(collections.Counter(sign(*outcome(r)) for r in rr)),strict_positive_support_lower=sum(r['prequery_features']['support_mean_lower']>1e-8 for r in rr),support_lower_mean=float(np.mean([r['prequery_features']['support_mean_lower'] for r in rr])))
    zero=mets['zero_gap']['weighted_MSE_lower'];ridge=mets['ridge_LOCO']['weighted_MSE_lower'];s=dict(status='step33_development_transfer_diagnostic_complete_method_review_pending',components=len(comps),active_components=len(act),training_rows=len(rows),nonreference_rows=len(active),reference_rows=len(rows)-len(active),distinct_physical_pairs=len(pairs),pair_sign_counts=dict(counts),components_with_positive_pair=len({k[0] for k,v in pairs.items() if v[0]>0}),components_with_negative_pair=len({k[0] for k,v in pairs.items() if v[1]<0}),policy_breakdown=sub,LOCO_metrics=mets,LOCO_folds=len(folds),ridge_mse_skill_vs_zero=(1-ridge/zero if zero>0 else None),ridge_beats_zero_and_constant=bool(ridge<min(zero,mets['constant_LOCO']['weighted_MSE_lower'])-1e-12),recommendation='Review signal and judge reliability before freezing any predictor or authorizing calibration. LOCO is descriptive development validation, not held-out efficacy.',**ZERO)
    return s,out,folds,fit(active)

def self_test():
    rows=[]
    for i in range(5):
        for j in range(2):
            lo=[-.25,0,.25,0,.25][i];L=.2;f=dict(q=2,budget=100,support_mean_lower=L,support_mean_upper=.6,downgrades=1,upgrades=0,memory_bytes=60,reference_memory_bytes=80,same_allocation=False);rows.append(dict(component=f'D{i}',policy=f'p{j}',budget_index=1,allocation='DD',reference='LD',prequery_features=f,qa_gap=dict(lower=lo,upper=lo),transfer_residual_lower=L-lo,transfer_residual_upper=L-lo))
    s,o,folds,m=diagnostic(rows);req(s['distinct_physical_pairs']==5 and s['LOCO_folds']==5 and s['pair_sign_counts']=={'negative':1,'tie':2,'positive':2},'Pair dedup or sign failure');req(all(f['training_components']==4 for f in folds),'LOCO leak');req(abs(sum(weights(rows))-5)<1e-12,'Weights');req(m['feature_names']==list(FEATURES) and math.isfinite(pred(m,rows[0])),'Ridge');bad=json.loads(canon(rows));bad[1]['qa_gap']['lower']=-1
    try:diagnostic(bad)
    except ValueError:pass
    else:raise AssertionError('Inconsistent interval accepted')
    print(json.dumps(dict(status='step33_transfer_diagnostic_self_test_passed',synthetic_rows=len(rows),unique_pairs=5,component_disjoint_folds=5,replicate_weighting=True,target_interval_guard=True,zero_gap_baseline=True,ridge_finite=True,**ZERO),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','diagnose']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args()
    if a.action=='self-test':self_test();return
    root=a.root.resolve();rows,diag,pins=recover(root);s,out,folds,m=diagnostic(rows);s.update(source_manifests=pins,script_sha256=digest(Path(__file__)),all_D_M_diagnostic_counts=dict(collections.Counter(str((x['all_D_interval'],x['all_M_interval'])) for x in diag)),diagnostic_questions=len(diag));dest=root/OUT;req(not dest.exists(),'Preserve existing diagnostic output');dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        d=Path(tmp)/'out';d.mkdir()
        for n,v in [('summary.json',s),('LOCO_predictions_private.json',out),('LOCO_folds.json',folds),('exploratory_ridge_NOT_LOCKED.json',m),('all_D_M_groups_private.json',diag)]: (d/n).write_bytes(canon(v))
        (d/'manifest.json').write_bytes(canon({f.name:digest(f) for f in sorted(d.iterdir())}));pin=digest(d/'manifest.json');d.rename(dest)
    print(json.dumps(s|{'diagnostic_manifest_sha256':pin},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
