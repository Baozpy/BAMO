#!/usr/bin/env python3
"""Step38B: exploratory D vs S routing on the previously observed 40 components.
Use the original Step38A module next to this file. Standard library, Python 3.9+.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import tempfile

A_SHA = '4f270c51dee0a75e4922f5d1b4c547d2fc4f58da3ac5113a8fdf5069ed1dee9b'
SUMMARY = '20d3bc6830371e992f1fafb011407c2344c1c4fc91d30c71fdb0e724cda638f5'
A_DIR=Path('results/step33/yanami_step38_memory_headroom_v1')
OUT=Path('results/step33/yanami_step38b_prewrite_routing_v1')
K=6
PLAN={
 'scope':'Exploratory only. The 40 previously observed Step35 components influenced hypothesis generation. No held-out or calibration claim.',
 'unit':'One decision per component, shared by four questions and three budgets. Identical budget repetitions removed for D and S.',
 'inputs':'Before writing: number of historical images and serialized history bytes. No target QA, sketch outcomes, score, cap, identity or current question is a routing feature.',
 'model':'Leave one component out. For each feature use midrank among the other 39 rows, then sum absolute rank distances. Uniform nearest 6 with boundary ties included. Select S only if their sum of S minus D correct counts is positive. Zero selects D. No tuning.',
 'comparators':'Always D, always S, and an outcome-independent mixture with the same expected total representation bytes as the cross-fitted router. This mixture is an aggregate cost comparator, not a per-episode matched allocation.',
 'limits':'Recorded endpoints only. The costs exclude inference, write compute, latency and KV cache. No raw QA, images, generated text, or test split used. Labels are from the prior automatic judge.',
 'oracle':'Hindsight upper bounds use known scores. Full-budget pixel gains count each distinct episode-question once and only when both D and S fail. Unknown scores shared across budgets.'
}
def req(c,m):
    if not c:
        raise ValueError(m)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def pack(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
def load_a():
    p=Path(__file__).resolve().with_name('audit_step38_memory_headroom.py')
    req(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==A_SHA,'Original Step38A script required beside this file')
    spec=importlib.util.spec_from_file_location('pinned38a',p)
    a=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    return a

def verify(root,a):
    folder=root/A_DIR
    p=folder/'summary.json'
    mp=folder/'manifest.json'
    req(folder.is_dir() and not any(v.is_symlink() for v in (p,mp,folder)),'invalid Step38A directory')
    raw=p.read_bytes()
    req(sha(raw)==SUMMARY and json.loads(mp.read_bytes())['summary.json']==SUMMARY,'Step38A summary changed')
    s=json.loads(raw)
    req(s['script_sha256']==A_SHA and s['source_pins']==a.PINS,'source pins')
    x=a.c35(root)
    for anchor in ['all_S','hybrid','matched_bytes_pixels']:
        for scope in ['budget','anchor_bytes']:
            summary,_=a.opportunity(x,anchor,scope)
            req(pack(summary)==pack(s['previously_observed_exploratory_40'][anchor+'__'+scope]),'Step38A replay mismatch '+anchor)
    return x

def dataset(a,root,x):
    meta=a.load(root,'static_calibration_run','bound_generation_plan_private.json')
    cap={g['group']:g['capability'] for g in meta}
    rows=[]
    for e in x.eps:
        p=x.policy[e,1]
        d,s=p['all_D'],p['all_S']
        cd,gd=x.by[e][d]
        cs,gs=x.by[e][s]
        req(cd<cs and set(d)=={'D'} and s=='S'*len(d),'representation')
        for b in a.BUDGETS:
            req((x.policy[e,b]['all_D'],x.policy[e,b]['all_S'])==(d,s),'D or S not invariant')
            req(cs<=x.budget[e,b] and {arm for arm,(cost,_) in x.by[e].items() if cost<=cs}=={d,s},'unexpected third representation')
        req(all(x.val[g][0]==x.val[g][1] for g in gd+gs),'unknown D/S answer')
        y=tuple(x.val[g][0] for g in gd)
        z=tuple(x.val[g][0] for g in gs)
        names=[cap[g] for g in gd]
        req(len(set(names))==4,'capabilities')
        rows.append(dict(e=e,features=(len(d),cd),cost=(cd,cs),D=y,S=z,cap=names))
    return rows

def gain(r):
    return sum(r['S'])-sum(r['D'])

def route(features,train,k=K):
    req(len(train)>=k and k>0,'small training set')
    def rank(t,j):
        return sum(2*int(u[j]<t[j])+int(u[j]==t[j]) for u,_ in train)
    def distance(f):
        return sum(abs(rank(features,j)-rank(f,j)) for j in (0,1))
    distances=[(distance(f),delta) for f,delta in train]
    threshold=sorted(d for d,_ in distances)[k-1]
    near=[g for d,g in distances if d<=threshold]
    return (int(sum(near)>0),len(near),sum(near))

def classify(rows):
    out=[]
    for r in rows:
        train=[(t['features'],gain(t)) for t in rows if t['e']!=r['e']]
        req(len(train)==len(rows)-1,'duplicate component')
        out.append(route(r['features'],train))
    return out

def measure(rows,decisions):
    req(len(rows)==len(decisions) and set(decisions)<={0,1},'scope')
    costs=sum(t['cost'][v] for t,v in zip(rows,decisions))
    scores=[t['S' if v else 'D'] for t,v in zip(rows,decisions)]
    correct=sum(map(sum,scores))
    result=dict(correct=correct,questions=4*len(rows),S_dialogues=sum(decisions),
                S_images=sum(r['features'][0]*v for r,v in zip(rows,decisions)),
                total_bytes=costs,mean_bytes=round(costs/len(rows),4))
    for base in ('D','S'):
        fixes=[sum(a>b for a,b in zip(score,t[base])) for t,score in zip(rows,scores)]
        losses=[sum(a<b for a,b in zip(score,t[base])) for t,score in zip(rows,scores)]
        result['vs_'+base]=dict(fixed_questions=sum(fixes),lost_questions=sum(losses),
                      components_with_any_loss=sum(v>0 for v in losses))
    result['saving_vs_S_pct']=round(100*(1-costs/sum(t['cost'][1] for t in rows)),5)
    return result

def analyze(rows):
    folds=classify(rows)
    n=len(rows)
    wins=Counter()
    caps={}
    for t in rows:
        for d,s,cap in zip(t['D'],t['S'],t['cap']):
            label=('both_correct' if d else 'both_wrong') if d==s else ('D_only' if d else 'S_only')
            caps.setdefault(cap,Counter())[label]+=1
            wins[label]+=1
    d=measure(rows,[0]*n)
    s=measure(rows,[1]*n)
    oracle=measure(rows,[int(gain(r)>0) for r in rows])
    fitted=measure(rows,[v[0] for v in folds])
    f=Fraction(fitted['total_bytes']-d['total_bytes'],s['total_bytes']-d['total_bytes'])
    expected=d['correct']+f*(s['correct']-d['correct'])
    cmp=dict(probability_S=round(float(f),6),expected_correct=round(float(expected),6),
             router_minus_expected_correct=round(float(fitted['correct']-expected),6))
    out=dict(question_cross_table=wins,per_capability=caps,always_D=d,always_S=s,
        hindsight_DS=oracle,leave_one_component_out=fitted,byte_matched_random_mixture=cmp,
        episode_delta_S_minus_D=dict(sorted(Counter(gain(t) for t in rows).items())))
    details=[dict(episode=t['e'],features=t['features'],choice='S' if f[0] else 'D',neighbors=f[1],
                  neighbor_net_gain=f[2],observed_delta=gain(t)) for t,f in zip(rows,folds)]
    return out,details

def residual(a,x,rows):
    # Limit comparison to unique questions missed by BOTH endpoints.
    missed=[]
    for t in rows:
        for i,(d,s) in enumerate(zip(t['D'],t['S'])):
            if d or s:
                continue
            e=t['e']
            arms=x.by[e]
            for arm in arms:
                if arm not in (x.policy[e,1]['all_D'],x.policy[e,1]['all_S']):
                    req(any(c in 'LM' for c in arm),'unexpected non-pixel representation')
            possible=[]
            for b in a.BUDGETS:
                feasible=[ids[i] for arm,(cost,ids) in arms.items() if cost<=x.budget[e,b]]
                possible.append([max(x.val[g][j] for g in feasible) for j in (0,1)])
            missed.append(dict(episode=e,capability=t['cap'][i],can_fix_at_budget=possible))
    union=[sum(max(z[j] for z in m['can_fix_at_budget']) for m in missed) for j in (0,1)]
    return dict(unique_missed_by_both=len(missed),unique_fixable_with_observed_pixels=union,
                fixed_by_budget=[[sum(m['can_fix_at_budget'][b][j] for m in missed) for j in (0,1)] for b in range(3)]),missed

def seal(root,docs):
    files={k:pack(v) for k,v in docs.items()}
    files['manifest.json']=pack({k:sha(v) for k,v in files.items()})
    out=root/OUT
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            stage=Path(temp)/'new'
            stage.mkdir()
            for k,v in files.items():
                (stage/k).write_bytes(v)
            stage.rename(out)
    req(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(files)
        and all(not (out/k).is_symlink() and (out/k).read_bytes()==v for k,v in files.items()),'different existing output preserved')
    return sha(files['manifest.json'])

def audit(root):
    a=load_a()
    x=verify(root,a)
    rows=dataset(a,root,x)
    out,detail=analyze(rows)
    req(out['question_cross_table']==dict(both_correct=147,both_wrong=2,S_only=7,D_only=4),'question reconstruction')
    req(out['episode_delta_S_minus_D']=={-1:4,0:29,1:7},'dialogue reconstruction')
    req([out[k]['total_bytes'] for k in ('always_D','always_S','hindsight_DS')]==[126618,189732,139266],'cost reconstruction')
    extra,missed=residual(a,x,rows)
    out.update(status='step38b_prewrite_routing_exploratory_complete',pixel_diagnostic=extra,
               source_summary_sha256=SUMMARY,script_sha256=sha(Path(__file__).read_bytes()),
               model_calls=0,network_downloads=0,test_qa_values_read=0,raw_qa_values_read=0,
               original_results_changed=False,calibration_authorized=False,inference_authorized=False)
    pin=seal(root,{'summary.json':out,'protocol.json':PLAN,'folds_private.json':detail,'misses_private.json':missed})
    return dict(out,audit_manifest_sha256=pin)

def selftest():
    a=load_a()
    train=[((3,1500),g) for g in [1,1,0,0,-1,-1,1]]
    req(route((2,1100),train)==(1,7,1),'distance ties')
    req(route((2,1100),train[:-1])==(0,6,0),'zero net defaults to D')
    rows=[]
    for i in range(10):
        rows.append(dict(e=str(i),features=(i+1,1000+i),cost=(1000+i,1500+i),cap=list('abcd'),
                    D=(1,int(i<5),1,1),S=(1,int(i>=5),1,1)))
    before=classify(rows)
    other=[dict(t) for t in rows]
    other[1]['D'],other[1]['S']=other[1]['S'],other[1]['D']
    other[1]['cost']=(1001,999999)
    req(classify(other)[1]==before[1],'held-out score or sketch cost used')
    result,_=analyze(rows)
    req(result['hindsight_DS']['correct']==40 and result['byte_matched_random_mixture']['expected_correct']==35,'score bookkeeping')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/OUT.parent).mkdir(parents=True)
        req(seal(root,{'a':result})==seal(root,{'a':result}),'idempotence')
    return dict(status='step38b_self_test_passed',prewrite_inputs_only=True,held_out_label_check=True,model_calls=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','audit'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    v=p.parse_args()
    print(json.dumps(selftest() if v.action=='self-test' else audit(v.root.resolve()),indent=2))
