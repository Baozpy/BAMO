#!/usr/bin/env python3
"""H12b.1 development-only falsification of anchor-residual reward envelopes.
Fits on H9; LOEO on H9 and cross-cohort observed-cell checks on H11d.3.
Not a prospective transfer test or a confidence interval. No model calls.
"""
import argparse, csv, hashlib, importlib.util, io, itertools, json, statistics, zipfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

BASE=Path('results/memgallery')
H9='h9_full_allocation_matrix_audit_v1'; H11='h11d_real_scale_acquisition_v1'; H12='h12_box_identifiability_v1'
PINS={H9:'790788086e6d8254bcd7d2390824572e125a8679adadce8fa18a2fcb9ef53668',H11:'8e9dd2f234c29da464ae91166d75cf61f9083bce98138230782a357cc0a5c829',H12:'d93e44d4c8512f86436d130fd89a5cc25d37a8d5f4d21ed3c2f2052d41376804'}
SOLVER='881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31'
METHODS=('box','target_only','quality_residual','quality_anchor_residual'); TOL=1e-10

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def archive(path,name):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if not n.endswith('/')];require(len(names)==len(set(names)) and z.testzip() is None,'Bad ZIP');roots=[n[:-len('manifest.json')] for n in names if n.endswith('manifest.json')];require(len(roots)==1,'Manifest root');p=roots[0];m=z.read(p+'manifest.json');require(sha(m)==PINS[name],'Manifest pin '+name);d=json.loads(m);require(set(names)=={p+k for k in d}|{p+'manifest.json'}|({p+'.lock'} if name==H11 else set()),'Inventory '+name);out={k:z.read(p+k) for k in d};require(all(sha(out[k])==v for k,v in d.items()),'Hash '+name);return out

def anchor(a,t):return 'D'*t+a[t]+'D'*(len(a)-t-1)
def exact(v):return abs(v[1]-v[0])<=TOL

def load9(data):
    g=defaultdict(dict);cost=defaultdict(dict);target={}
    for r in csv.DictReader(io.StringIO(data['all_cells.csv'].decode())):
        ep,p,a=r['episode_alias'],r['probe_id'],r['allocation'];t=int(r['image_id'][1:])-1;require(a[t]==r['quality_state'],'Target mapping');v=tuple(float(r[k]) for k in ('reward_lower','reward_upper'));require(0<=v[0]<=v[1]<=1 and a not in g[ep,p],'Cell inventory');g[ep,p][a]=v;target[ep,p]=t;c=int(r['memory_bytes']);require(cost[ep].get(a,c)==c,'Cost mismatch');cost[ep][a]=c
    require(len(g)==13 and len(cost)==5 and sum(map(len,g.values()))==153,'H9 size')
    for k,d in g.items():require(set(d)==set(map(''.join,itertools.product('DLM',repeat=len(next(iter(d)))))),'Incomplete lattice')
    return g,target,cost

def fit(g,targets,train):
    env={m:{} for m in METHODS[2:]};counts={m:Counter() for m in METHODS[2:]}
    for k,d in g.items():
        if k[0] not in train:continue
        t=targets[k]
        for a,v in d.items():
            b=anchor(a,t);u=d[b]
            if a==b:continue
            delta=(v[0]-u[1],v[1]-u[0])
            for m,group in [('quality_residual',(a[t],)),('quality_anchor_residual',(a[t],u[0]))]:
                if m=='quality_anchor_residual' and not exact(u):continue
                l,h=env[m].get(group,(0.,0.));env[m][group]=(min(l,delta[0]),max(h,delta[1]));counts[m][group]+=1
    return env,counts

def predict(m,a,t,u,env):
    if a==anchor(a,t):return u
    if m=='box':return (0.,1.)
    if m=='target_only':return u
    if m=='quality_residual':delta=env[m].get((a[t],))
    else:delta=env[m].get((a[t],u[0])) if exact(u) else None
    if delta is None:return (0.,1.)
    return max(0.,u[0]+delta[0]),min(1.,u[1]+delta[1])

def check(pred,actual):
    l,h=pred;u,v=actual
    return dict(width=h-l,noncontainment=int(u<l-TOL or v>h+TOL),disjoint=int(v<l-TOL or u>h+TOL),lower_label_miss=int(u<l-TOL or u>h+TOL),midpoint_miss=int((u+v)/2<l-TOL or (u+v)/2>h+TOL))

def edges(g,targets):
    rows=[]
    for (ep,p),d in g.items():
        t=targets[ep,p]
        for a,u in d.items():
            for i,s in enumerate(a):
                if s=='M':continue
                v='L' if s=='D' else 'M';b=a[:i]+v+a[i+1:];w=d[b];lo=w[0]-u[1];hi=w[1]-u[0];rows.append(dict(episode=ep,probe=p,source=a,destination=b,role='target' if i==t else 'context',transition=s+v,delta_lo=lo,delta_hi=hi,certain_decrease=int(hi<0),certain_increase=int(lo>0)))
    return rows

def h9_eval(g,targets,cost,solver):
    rows=[];curves=[];epids=sorted(cost)
    for ep in epids:
        env,_=fit(g,targets,set(epids)-{ep});probes=sorted(k for k in g if k[0]==ep);A=sorted(cost[ep],key=lambda a:(cost[ep][a],a));C=np.array([cost[ep][a] for a in A]);ends=np.flatnonzero(np.r_[C[1:]!=C[:-1],True])+1;bs=C[ends-1];width=np.r_[np.diff(bs),0]/(bs[-1]-bs[0]);counts=Counter(targets[k] for k in probes);p0=np.array([1/(len(counts)*counts[targets[k]]) for k in probes]);Y=np.array([[g[k][a] for k in probes] for a in A]);mask=np.array([[a!=anchor(a,targets[k]) for k in probes] for a in A])
        for m in METHODS:
            P=np.array([[predict(m,a,targets[k],g[k][anchor(a,targets[k])],env) for k in probes] for a in A]);require(np.all(P[:,:,0]<=P[:,:,1]),'Invalid interval')
            for i,j in zip(*np.where(mask)):
                rows.append(dict(cohort='h9_loeo',episode=ep,probe=probes[j][1],allocation=A[i],method=m,pred_lo=P[i,j,0],pred_hi=P[i,j,1],true_lo=Y[i,j,0],true_hi=Y[i,j,1],**check(P[i,j],Y[i,j])))
            for end,w,b in zip(ends,width,bs):
                l,h=P[:end,:,0],P[:end,:,1];cert,_=solver.solve(l,h,p0,.5);idx=int(np.argmin(cert));lo=solver.exact_box(Y[:end,:,0],p0,.5)[idx];mid=solver.exact_box(Y[:end].mean(axis=2),p0,.5)[idx];valid=bool(np.all(l<=Y[:end,:,0]+TOL) and np.all(h>=Y[:end,:,1]-TOL));curves.append(dict(episode=ep,method=m,budget_bytes=int(b),weight=float(w),allocation=A[idx],conditional_certificate=float(cert[idx]),box_contains_all_archived_intervals=valid,lower_label_excess=float(lo),midpoint_excess=float(mid),lower_label_certificate_breach=bool(lo>cert[idx]+TOL),midpoint_certificate_breach=bool(mid>cert[idx]+TOL)))
    return rows,curves

def h11_eval(data,env):
    plan=json.loads(data['plan.json']);state=json.loads(data['state.json']);records=state['records'];cal=set(plan['common_calibration']);require(len(cal)==45 and len(records)==117 and len(state['batches'])==9,'H11 ledger');rows=[];widths=[]
    for cid in records:
        ep,a,j=cid.split('__');t=int(j[1:]);require(0<=t<len(a),'Task index');b=anchor(a,t);require(ep+'__'+b+'__'+j in cal,'Missing anchor')
        if cid in cal:continue
        u=tuple(records[ep+'__'+b+'__'+j]['reward_interval']);v=tuple(records[cid]['reward_interval']);require(exact(u) and exact(v),'Unexpected H11 score interval');batch=next(i for i,bl in enumerate(state['batches']) if cid in bl['cells']);require(batch>0,'Additional batch')
        for m in METHODS:
            pr=predict(m,a,t,u,env);rows.append(dict(cohort='h11_cross_cohort_observed',episode=ep,probe=j,allocation=a,method=m,batch=batch,pred_lo=pr[0],pred_hi=pr[1],true_lo=v[0],true_hi=v[1],**check(pr,v)))
    require(len(rows)==72*len(METHODS),'H11 extra size')
    for ep,n in [('h11dep03',3),('h11dep05',5),('h11dep07',7)]:
        for m in METHODS:
            v=[]
            for a in map(''.join,itertools.product('DLM',repeat=n)):
                for t in range(n):
                    if a==anchor(a,t):continue
                    b=anchor(a,t);u=tuple(records[f'{ep}__{b}__q{t:02d}']['reward_interval']);l,h=predict(m,a,t,u,env);v.append(h-l)
            widths.append(dict(episode=ep,method=m,noncalibration_cells=len(v),mean_predicted_width=statistics.mean(v),zero_width_cells=sum(x<=TOL for x in v)))
    return rows,widths

def aggregate(rows):
    out={}
    for m in METHODS:
        rr=[r for r in rows if r['method']==m];ep=sorted({r['episode'] for r in rr});d={}
        for e in ep:
            r=[x for x in rr if x['episode']==e];d[e]=dict(cells=len(r),mean_width=statistics.mean(x['width'] for x in r),noncontainment=sum(x['noncontainment'] for x in r),disjoint=sum(x['disjoint'] for x in r))
        out[m]=dict(cells=len(rr),mean_width=statistics.mean(x['width'] for x in rr),noncontainment=sum(x['noncontainment'] for x in rr),disjoint=sum(x['disjoint'] for x in rr),episode_macro_noncontainment=statistics.mean(x['noncontainment']/x['cells'] for x in d.values()),episodes=d)
    return out

def self_test():
    g={('a','p'):{'DD':(0,0),'DL':(1,1),'DM':(0,1),'LD':(.5,.5),'LL':(0,0),'LM':(.5,.5),'MD':(1,1),'ML':(1,1),'MM':(1,1)}};t={('a','p'):0};e,c=fit(g,t,{'a'});require(e['quality_anchor_residual'][('L',.5)]==(-.5,0),'Signed residual');require(predict('quality_anchor_residual','LL',0,(.5,.5),e)==(0,.5),'Envelope');require(predict('quality_anchor_residual','LL',0,(0,0),e)==(0,1),'Unseen anchor fallback');require(check((0,.5),(.25,.75))['noncontainment']==1 and check((0,.5),(.25,.75))['disjoint']==0,'Partial overlap');require(check((0,0),(1,1))['disjoint']==1,'Disjoint');require(predict('box','LD',0,(.5,.5),e)==(.5,.5),'Calibration preserved');require(fit(g,t,{'b'})[0]['quality_residual']=={},'Fold leakage');print('H12b.1 self-test passed: signed intervals, unknown-group fallback, partial-label containment, calibration preservation, fold isolation.')

def save_csv(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','run']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--h9',type=Path);p.add_argument('--h11',type=Path);p.add_argument('--h12',type=Path);p.add_argument('--solver',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.command=='self-test':self_test();return
    paths={H9:a.h9,H11:a.h11,H12:a.h12};ds={k:archive(v or a.root/BASE/(k+'.zip'),k) for k,v in paths.items()};require(json.loads(ds[H12]['summary.json'])['full_budget_audit'],'H12a incomplete');sp=a.solver or a.root/'experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py';require(sha(sp.read_bytes())==SOLVER,'Solver pin');spec=importlib.util.spec_from_file_location('h11d1',sp);solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
    g,t,cost=load9(ds[H9]);edge=edges(g,t);r9,curves=h9_eval(g,t,cost,solver);env,c=fit(g,t,set(cost));r11,width=h11_eval(ds[H11],env);out=a.output or a.root/BASE/'h12_structured_uncertainty_v1';require(not out.exists(),'Output already exists');out.mkdir(parents=True)
    ce={};
    for m in METHODS:
        x=[r for r in curves if r['method']==m];byep=[]
        for ep in cost:
            r=[v for v in x if v['episode']==ep];byep.append({k:sum(v['weight']*v[k] for v in r) for k in ['conditional_certificate','box_contains_all_archived_intervals','lower_label_excess','midpoint_excess','lower_label_certificate_breach','midpoint_certificate_breach']})
        ce[m]={k:statistics.mean(v[k] for v in byep) for k in byep[0]};ce[m]['budget_nodes_with_any_containment_failure']=sum(not v['box_contains_all_archived_intervals'] for v in x);ce[m]['lower_label_breach_nodes']=sum(v['lower_label_certificate_breach'] for v in x);ce[m]['midpoint_breach_nodes']=sum(v['midpoint_certificate_breach'] for v in x)
    groups={};
    for k in sorted({(x['role'],x['transition']) for x in edge}):
        r=[x for x in edge if (x['role'],x['transition'])==k];groups['/'.join(k)]=dict(edges=len(r),min_delta=min(x['delta_lo'] for x in r),max_delta=max(x['delta_hi'] for x in r),certain_decreases=sum(x['certain_decrease'] for x in r),certain_increases=sum(x['certain_increase'] for x in r))
    summary=dict(status='structured_uncertainty_development_audit_complete',scope='Retrospective development falsification only. H11 observed extra cells are adaptively sampled; no independent future tasks, no statistical coverage guarantee. H9 and H11 scoring rubrics differ. Conditional certificates require true box containment.',h9_loeo=aggregate(r9),h11_cross_cohort=aggregate(r11),h9_conditional_certificate=ce,edge_groups=groups,source_manifest_sha256=PINS,script_sha256=sha(Path(__file__).read_bytes()),model_calls=0,reward_calls=0,context_certified=False)
    for n,r in [('h9_edge_contrasts',edge),('h9_loeo_cells',r9),('h9_conditional_budget_curves',curves),('h11_observed_cells',r11),('h11_candidate_widths',width)]:save_csv(out/(n+'.csv'),r)
    (out/'envelopes.json').write_text(json.dumps({m:[dict(group=list(k),delta=list(v),training_cells=c[m][k]) for k,v in sorted(e.items())] for m,e in env.items()},indent=2)+'\n');(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');(out/'manifest.json').write_text(json.dumps({p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
