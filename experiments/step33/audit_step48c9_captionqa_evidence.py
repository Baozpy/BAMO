#!/usr/bin/env python3
"""Step48C.9: offline replay, independent aggregate arithmetic and local evidence seal.
No new inference or data projection. Only aggregate statistics exported, no item IDs,
QA/option/key/response/sketch text, image bytes, or per-image records in the archive.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

BASE=Path('results/step33')
PARENT=Path('experiments/step33/analyze_step48c8_captionqa_paired_mechanism.py')
PARENT_SHA='55f2c191eb006d6f80cb19992091acbb7a09f364b589c8d75f491d97290ce791'
ANALYSIS='17560bf2456824d8978eae3d03ad44280a04a12d36be1de4cd67a8f61a2fbd89'
OUT=BASE/'captionqa_step48c9_evidence_v1'
ARCHIVE=BASE/'captionqa_step48c9_evidence_v1_aggregate.zip'
FORMATS=('2','4')


def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def read(p):
    need(p.is_file() and not p.is_symlink(),f'Missing or unsafe file: {p}')
    return p.read_bytes()
def near(a,b,label,tol=1e-10):
    if isinstance(b,(list,tuple)):
        need(isinstance(a,(list,tuple)) and len(a)==len(b),label)
        for i,(v,w) in enumerate(zip(a,b)):near(v,w,f'{label}[{i}]',tol)
    else:need(math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),label)
def point(z,label):
    need(len(z)==2 and z[0]==z[1] and z[0] in (0,1),label)
    return int(z[0])

def load_parent(root):
    p=root/PARENT;need(sha(read(p))==PARENT_SHA,'Pinned C8 script mismatch')
    spec=importlib.util.spec_from_file_location('_captionqa48c9_parent',p)
    c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
    return c


def independently_group(rows,accepted):
    """Recompute scores and policy gains from point-valued sealed endpoint cells.
    This is for the observed zero-uncertainty run only. Fixed routes contribute zero.
    Reconstruct integer S selection counts from sealed probabilities and denominators.
    """
    need(len(rows)>0 and len({r['panel_id'] for r in rows})==len(rows),'Exactly one row per image')
    n=len(rows);sums={};gain={};flips=Counter();utility=Counter();by_domain=Counter()
    for k in FORMATS:
        g=[];arm=Counter();chosen=Counter();cross=Counter();correct=direct=0;rnd=F(0);cc=dc=0;rc=0.;ranks=Counter()
        for row in sorted(rows,key=lambda x:x['panel_id']):
            a=row['formats'][k];ends=a['endpoint_intervals'];fixed=not a['movable']
            need(a['movable']==row['movable'] and a['direct']=='M' and a['candidate'] in ('M','S'),'Observed M direct scope')
            d,s,m=(point(ends[z],'Actual point-valued endpoint') for z in ('D','S','M'))
            need(d==0,'Text control expected incorrect')
            arm['D_correct']+=d;arm['M_correct']+=m
            if fixed:
                need(a['candidate']=='M' and s==d and not a['genuine_S_feasible'],'Fixed S/D alias, M chosen')
                p=F(0);g_i=F(0);cross['fixed']+=1
            else:
                need(a['genuine_S_feasible'] and a['genuine_M_feasible'],'Movable S/M feasible')
                cnt=round(a['S_probability']*accepted[k]);need(0<=cnt<=accepted[k],'Accepted probability range')
                p=F(cnt,accepted[k]);near(a['S_probability'],p,'Accepted probability reconstruct')
                g_i=(int(a['candidate']=='S')-p)*(s-m)
                arm['S_correct']+=s
                cl='both_correct' if s==m==1 else 'both_wrong' if s==m==0 else 'S_only' if s else 'M_only'
                cross[cl]+=1;chosen[cl+'__'+a['candidate']]+=1
            cand=s if a['candidate']=='S' else m
            random=m+p*(s-m)
            for name,value in [('candidate_accuracy',cand),('direct_accuracy',m),('random_expected_accuracy',random),('candidate_minus_direct',cand-m),('gain',g_i)]:
                near(a[name],[value,value],f'{k} {name}')
            g.append(g_i);correct+=cand;direct+=m;rnd+=random
            cc+=a['candidate_bytes'];dc+=a['direct_bytes'];rc+=a['conditional_expected_bytes']
            ranks['win' if cand>m else 'loss' if cand<m else 'tie']+=1
            if k=='2':
                by_domain[row['domain']]+=1
                b=row['formats']['4'];flip=a['candidate']+'->'+b['candidate'];need(flip==row['route_flip'],'Route flip join');flips[flip]+=1
                if not fixed:
                    u2=s-m;u4=point(b['endpoint_intervals']['S'],'S4')-point(b['endpoint_intervals']['M'],'M4')
                    utility[flip+'__'+str(u2)+'->'+str(u4)]+=1
        gain[k]=g
        sums[k]=dict(images=n,arm_correct=dict(arm),movable_cross_table=dict(cross),chosen_by_utility=dict(chosen),
            candidate_correct=correct,direct_correct=direct,random_expected_correct=float(rnd),
            gain=float(sum(g)/n),candidate_query_body_bytes=cc,direct_query_body_bytes=dc,
            conditional_random_expected_query_body_bytes=rc,candidate_minus_direct_sign_counts=dict(ranks))
    h=[a-b for a,b in zip(gain['2'],gain['4'])]
    for r,v in zip(sorted(rows,key=lambda x:x['panel_id']),h):near(r['H'],[v,v],'Per-image H')
    return dict(by_format=sums,H=float(sum(h)/n),route_flips=dict(flips),joint_route_utility=dict(utility),by_domain=dict(by_domain)),gain,h


def recheck(rows,s):
    n=len(rows);need(n==89 and s['locked_components']==100 and s['excluded_pairs']==11,'Frozen sample size')
    ranks=s['conditional_random_ranks'];accepted={k:ranks[k]['accepted_draws'] for k in FORMATS}
    need(accepted=={'2':51441,'4':28713},'Frozen accepted counts')
    a,g,h=independently_group(rows,accepted)
    expected={'2':(75,78,4449533,5994357,23),'4':(76,78,4770091,5998415,18)}
    for k in FORMATS:
        z=a['by_format'][k];t=s['by_format'][k];c,d,cb,db,ns=expected[k]
        need((z['candidate_correct'],z['direct_correct'],z['candidate_query_body_bytes'],z['direct_query_body_bytes'])==(c,d,cb,db),'Actual aggregate')
        need(z['arm_correct'].get('D_correct',0)==0 and z['arm_correct']['M_correct']==78 and z['arm_correct']['S_correct']==54,'Endpoint totals')
        need(z['movable_cross_table']['fixed']==3 and sum(v for key,v in z['chosen_by_utility'].items() if key.endswith('__S'))==ns,'Actual routes')
        near(t['candidate_correct_bounds'],[c,c],'Candidate correct');near(t['direct_correct_bounds'],[d,d],'Direct correct')
        near(t['random_expected_correct_bounds'],[z['random_expected_correct']]*2,'Conditional expectation')
        near(t['gain_bounds'],[z['gain']]*2,'Gain');near(t['conditional_expected_query_body_bytes'],z['conditional_random_expected_query_body_bytes'],'Conditional cost',1e-9)
        need(z['candidate_minus_direct_sign_counts']==t['candidate_minus_direct_sign_counts'],'Candidate vs direct transitions')
        hist=ranks[k]['random_minus_candidate_net_correct_interval_histogram'];hist2=Counter()
        for key,count in hist.items():
            lo,hi=map(int,key.split(','));need(lo==hi and type(count) is int and count>=0,'Point rank histogram');hist2[lo]+=count
        need(sum(hist2.values())==accepted[k],'Rank histogram total')
        near(-sum(k0*v for k0,v in hist2.items())/accepted[k]/n,z['gain'],'Rank expectation')
        for field,lim in [('random_at_least_candidate_fraction_bounds',0),('random_strictly_better_fraction_bounds',1)]:
            q=sum(v for k0,v in hist2.items() if k0>=lim)/accepted[k];near(ranks[k][field],[q,q],'Rank tails')
    need(a['route_flips']==s['route_and_endpoint_diagnostics']['all_route_flips']=={'M->M':63,'S->S':15,'M->S':3,'S->M':8},'Paired route flips')
    near(s['H_identification_bounds'],[a['H']]*2,'H mean')
    near(s['G_by_format_identification_bounds']['2'],[a['by_format']['2']['gain']]*2,'G2 mean')
    near(s['G_by_format_identification_bounds']['4'],[a['by_format']['4']['gain']]*2,'G4 mean')
    # Recompute same frozen bootstrap without calling C8 bootstrap routine.
    b=s['bootstrap'];need(b['draws']==20000 and b['seed']==2026122008,'Frozen bootstrap settings')
    rng=np.random.Generator(np.random.PCG64(b['seed']));idx=rng.integers(0,n,size=(b['draws'],n))
    need(sha(idx.astype('<i8').tobytes())==b['resample_indices_sha256'],'Frozen bootstrap indices')
    for key,v in [('H',h),('G2',g['2']),('G4',g['4'])]:
        estimates=np.asarray(v,dtype=float)[idx].mean(axis=1)
        near(b[key+'_outer_95'],np.percentile(estimates,[2.5,97.5]).tolist(),'Recomputed '+key)
    eps=sum(math.sqrt(math.log(4*100/.01)/(2*v)) for v in accepted.values());near(s['combined_mc_allowance'],eps,'MC allowance')
    adj=[b['H_outer_95'][0]-eps,b['H_outer_95'][1]+eps];near(s['H_outer_95_MC_adjusted'],adj,'Adjusted H')
    need(adj[0]<0 and s['primary_evaluated'] and not s['primary_positive_evidence'] and not s['prospective_mechanism_evidence'],'Frozen negative result')
    gates=s['criterion_gates'];need(gates['sample_count'] and all(gates['conditional_draws_per_format'].values()) and all(gates['conditional_nondegenerate_per_format'].values()) and gates['H_lower_outer_95_minus_MC_strictly_positive'] is False,'All conjunctive gates')
    miss=s['missing_pair_sensitivity'];near(miss['H_identification_bounds_all_locked'],[(n*a['H']-22)/100,(n*a['H']+22)/100],'Missing H bounds')
    for k in FORMATS:
        v=a['by_format'][k]['gain'];near(miss['G_identification_bounds_all_locked'][k],[(n*v-11)/100,(n*v+11)/100],'Missing G bounds')
    z=s['cost_accounting'];need((z['actual_writer_attempts'],z['actual_endpoint_attempts'],z['actual_separate_verifier_attempts'],z['all_local_attempts_including_verification'])==(100,528,99,727),'Actual call ledger')
    for k,c,d,minpass,np_used in [('2',4449533,5994357,5,23),('4',4770091,5998415,6,18),('joint',9219624,11992772,3,26)]:
        x=z['by_format_and_joint'][k];y=x['cold_all_actual_writer']['serialized_body_bytes'];t=x['cold_all_actual_writer']['attempts'];w=6596492
        need(x['candidate_distinct_notes_used']==np_used and x['direct_distinct_notes_used']==0 and y['complete'],'Note count');near([y['candidate_query_per_pass'],y['direct_query_per_pass'],y['candidate_writer_once'],y['direct_writer_once']],[c,d,w,0],'Bytes')
        need(y['minimum_integer_passes_for_sustained_strict_saving']==minpass==w//(d-c)+1,'Strict byte break-even')
        near(y['warm_saving_ratio'],1-c/d,'Warm bytes')
        for hs,hh in y['horizons'].items():
            j=int(hs);near([hh['candidate'],hh['direct'],hh['saving_ratio']],[w+j*c,j*d,1-(w+j*c)/(j*d)],'Cold horizon')
        need(t['minimum_integer_passes_for_sustained_strict_saving'] is None and t['candidate_writer_once']==100 and t['direct_writer_once']==0 and t['candidate_query_per_pass']==t['direct_query_per_pass']==n*(2 if k=='joint' else 1),'No attempt break-even')
    return a


def csvbytes(header,rows):
    b=io.StringIO(newline='');w=csv.writer(b,lineterminator='\n');w.writerow(header);w.writerows(rows);return b.getvalue().encode()
def archive_bytes(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_STORED) as z:
        for k,v in sorted(files.items()):
            need(Path(k).name==k and k not in ('','.','..'),'Flat archive member')
            info=zipfile.ZipInfo(k,(1980,1,1,0,0,0));info.external_attr=0o100600<<16;z.writestr(info,v)
    return b.getvalue()
def seal(root,files):
    d=root/OUT;z=root/ARCHIVE
    need(not d.exists() and not d.is_symlink() and not z.exists() and not z.is_symlink(),'Refusing overwrite')
    payload=dict(files,**{'manifest.json':enc({k:sha(v) for k,v in files.items()})});blob=archive_bytes(payload)
    d.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.step48c9-',dir=d.parent) as t:
        stage=Path(t)/'sealed';stage.mkdir()
        for k,v in payload.items():(stage/k).write_bytes(v)
        p=Path(t)/'archive.zip';p.write_bytes(blob)
        with zipfile.ZipFile(p) as f:need(f.testzip() is None and len(f.namelist())==len(payload) and set(f.namelist())==set(payload) and all(f.read(k)==v for k,v in payload.items()),'Archive integrity')
        need(not d.exists() and not z.exists(),'Refusing overwrite');stage.rename(d)
        with z.open('xb') as f:f.write(blob)
    return sha(payload['manifest.json']),sha(blob)


def report_files(s,a):
    # Source-aggregate fields only, no source-derived QA entries or identifiers.
    keys=('locked_components','complete_verified_pairs','excluded_pairs','H_identification_bounds','G_by_format_identification_bounds','bootstrap','mc_allowance_by_format','combined_mc_allowance','H_outer_95_MC_adjusted','criterion_gates','primary_positive_evidence','missing_pair_sensitivity','by_format','route_and_endpoint_diagnostics','conditional_random_ranks','endpoint_marginals','logical_endpoint_marginals','dispositions','attrition_by_domain','cost_accounting','interpretation')
    agg={k:s[k] for k in keys};agg['independent_aggregate_recomputation']=a
    pins={k:v for k,v in s.items() if k.endswith('_sha256')};pins['analysis_manifest_sha256']=ANALYSIS;pins['audit_script_sha256']=sha(read(Path(__file__)))
    stats=[];cost=[]
    for k in FORMATS:
        x=s['by_format'][k]
        for name in ('candidate','direct','random_expected'):
            stats.append([k,name,x[name+'_correct_bounds'][0],x[name+'_accuracy_bounds'][0],x['conditional_expected_query_body_bytes'] if name=='random_expected' else x[name+'_query_body_bytes']])
    for k in ('2','4','joint'):
        for metric,z in s['cost_accounting']['by_format_and_joint'][k]['cold_all_actual_writer'].items():
            if not z['complete']:cost.append([k,metric,'','','','',False]);continue
            for hs,h in z['horizons'].items():cost.append([k,metric,hs,h['candidate'],h['direct'],h['saving_ratio'],True])
    md='''# CaptionQA Step48C — frozen mechanism evidence (negative primary)

Local noncommercial research; only aggregate metrics. No dataset images, item IDs, raw or derived questions/options/keys, response or sketch text are in this archive.

- 100 locked images; 89 verified pairs; 11 excluded (no replacement).
- G2 +3.4583 pp; G4 +2.4752 pp; H +0.9831 pp. Paired bootstrap H [-4.4271, 6.5551] pp; MC-adjusted [-6.8004, 8.9284] pp. Primary failed. Missing-all-100 H identification: [-21.1250, 22.8750] pp, separate from sampling/MC uncertainty.
- Candidate 75/89 and 76/89 vs direct M 78/89 in each format. Conditional random expected correct 71.9221 and 73.7971. Conditional assignment ranks are descriptive, not population p-values. Candidate query bytes exceed the conditional random expectation in both formats.
- Candidate warm serialized query-body byte savings versus direct M: 25.77% and 20.48%; combined 23.12%. All 100 actual writer attempts charged. Strict amortized byte break-even is 5, 6, or 3 identical full-panel passes for 2-only, 4-only or joint respectively. No model-attempt-count break-even. No real workload or actual runtime-memory/latency claim.
- Option-set intervention is not cardinality-only causation. Eleven route flips (8 S to M, 3 M to S); both directions possible. No independent human gold, official evaluation, noninferiority, or external generalization claim.
- C8 exact replay rechecks pinned C6/C7 receipts and scores; separate arithmetic rechecks aggregate gains, ranks, bootstrap, missing bounds and costs. No new inference, model tuning, data acquisition or QA export. Preserve the failed primary; do not search for a replacement on this panel.
'''
    return {'summary.json':enc(agg),'source_manifest_pins.json':enc(pins),'EVIDENCE.md':md.encode(),'policy_results.csv':csvbytes(['format','policy','correct_or_expected','accuracy','query_body_bytes'],stats),'amortization.csv':csvbytes(['format','metric','identical_panel_passes','candidate_total','direct_total','saving_ratio','complete'],cost)}


def selftest():
    def one(k,s,m,c,p,movable):
        d=0;r=s if c=='S' else m;rn=m+p*(s-m);g=r-rn
        return dict(movable=movable,candidate=c,direct='M',S_probability=p,genuine_S_feasible=movable,genuine_M_feasible=True,endpoint_intervals={'D':[d,d],'S':[s,s],'M':[m,m]},candidate_accuracy=[r,r],direct_accuracy=[m,m],random_expected_accuracy=[rn,rn],candidate_minus_direct=[r-m,r-m],gain=[g,g],candidate_bytes=100 if c=='S' else 300,direct_bytes=300,conditional_expected_bytes=300-200*p)
    rows=[]
    for i,(s,m,c,p,s4,m4,c4,p4,mov) in enumerate([(1,0,'S',.5,0,1,'M',.5,True),(0,0,'M',0,0,1,'M',0,False)]):
        x=one('2',s,m,c,p,mov);y=one('4',s4,m4,c4,p4,mov);h=x['gain'][0]-y['gain'][0]
        rows.append(dict(panel_id=str(i),domain='synthetic',movable=mov,formats={'2':x,'4':y},H=[h,h],route_flip=c+'->'+c4))
    a,g,h=independently_group(rows,{'2':2,'4':2});need(a['H']==0 and a['by_format']['2']['gain']==.25 and a['route_flips']=={'S->M':1,'M->M':1},'Synthetic paired arithmetic')
    with TemporaryDirectory() as t:
        p=Path(t);f={'summary.json':enc(a)};h1,h2=seal(p,f);need(sha(read(p/OUT/'manifest.json'))==h1 and sha(read(p/ARCHIVE))==h2,'Seal digest')
        try:seal(p,f)
        except ValueError:pass
        else:raise ValueError('Overwrite guard')
    return dict(status='step48c9_captionqa_evidence_self_test_passed',paired_arithmetic=True,fixed_route_cancellation=True,deterministic_archive=True,overwrite_guard=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('self-test','audit'));p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--analysis-manifest');p.add_argument('--confirm-local-noncommercial-research',action='store_true');args=p.parse_args();root=args.root.resolve()
    if args.action=='self-test':r=selftest()
    else:
        need(os.environ.get('HF_HUB_OFFLINE')=='1' and args.confirm_local_noncommercial_research,'Offline local noncommercial research only')
        need(args.analysis_manifest==ANALYSIS,'Exact C8 analysis pin')
        need(not (root/OUT).exists() and not (root/ARCHIVE).exists(),'Refusing overwrite')
        c=load_parent(root);g,f,m=c.deps(root)
        replay=c.run(root,g,f,m,c.DEC,c.ROUTE,c.RUN,True,replay_pin=ANALYSIS)
        need(replay['offline_analysis_replayed'] and replay['analysis_manifest_sha256']==ANALYSIS,'Exact C8 replay')
        raw=m.scout.read_seal(root/c.OUT,ANALYSIS,{'summary.json','paired_metrics_private.json'});s=json.loads(raw['summary.json']);rows=json.loads(raw['paired_metrics_private.json'])
        a=recheck(rows,s);print(json.dumps(dict(phase='frozen_paired_analysis_and_independent_aggregate_arithmetic_verified',pairs=89,model_calls=0)),flush=True)
        h,z=seal(root,report_files(s,a))
        r=dict(status='step48c9_captionqa_evidence_complete',source_analysis_manifest_sha256=ANALYSIS,script_sha256=sha(read(Path(__file__))),verified_endpoint_attempts=528,verified_writer_attempts=100,complete_verified_pairs=89,excluded_pairs=11,primary_positive_evidence=False,G_by_format=s['G_by_format_identification_bounds'],H=s['H_identification_bounds'],H_MC_adjusted=s['H_outer_95_MC_adjusted'],independent_aggregate_recompute=a,byte_break_even_passes={'2':5,'4':6,'joint':3},model_calls=0,judge_calls=0,new_sketch_writes=0,network_downloads=0,raw_or_derived_qa_exported=False,raw_or_rendered_images_exported=False,per_item_rows_exported=False,original_results_changed=False,method_tuned=False,independent_human_gold=False,independent_replication=False,aggregate_archive=str(root/ARCHIVE),aggregate_archive_sha256=z,evidence_manifest_sha256=h)
    print(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
