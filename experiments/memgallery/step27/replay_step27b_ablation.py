#!/usr/bin/env python3
"""Post-hoc H9 exploration-only ablation and risk sensitivity. No inference.
Reuse primary rho=.5 traces; only execute missing comparisons. No core edits.
"""
import argparse, csv, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
BASE_SHA='3807851df2bd58ce88387e6f1b02ddb4c6c83ddf7811bff08298225a9fb4cd25'
EXPL='exploration_only'
RHOS=(0.,.25,.5,1.)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(x,msg):
    if not x:raise ValueError(msg)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def verify(d):
    manifest=json.loads((d/'manifest.json').read_text())
    check(set(manifest)=={'trajectories.csv','acquisition_trace.csv','budget_decisions.csv','run_auc.csv','episode_auc.csv','macro_auc.csv','macro_checkpoints.csv','summary.json'},'Unexpected manifest')
    for n,h in manifest.items():check(sha(d/n)==h,'Manifest mismatch '+n)
    return json.loads((d/'summary.json').read_text())
def load_base(root):
    p=root/'experiments/memgallery/step27/replay_step27b_allocator.py'
    check(sha(p)==BASE_SHA,'Primary replay script changed')
    spec=importlib.util.spec_from_file_location('step27b_primary_pinned',p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def exploration(v,ends,w):
    # Match the pinned allocator's _explore exactly.
    weights=np.asarray(w,float);weights=weights/weights.sum();exposure=np.zeros(len(v.arms))
    for k,z in zip(ends,weights):exposure[:k]+=z
    score=exposure[:,None]*v.p[None,:];best=np.max(score[v.eligible]);cells=np.argwhere(v.eligible & (score>=best-1e-10))
    rc=v.attempted.sum(axis=1);tc=v.attempted.sum(axis=0)
    return tuple(map(int,min(cells,key=lambda x:(rc[x[0]],tc[x[1]],x[0],x[1]))))
def hook(base):
    original=base.selector
    def select(method,a,c,ends,w,prior,rng):
        if method==EXPL:return lambda v:exploration(v,ends,w)
        return original(method,a,c,ends,w,prior,rng)
    base.selector=select

def selftest(base,mods):
    comparisons=0
    for rho in RHOS:
        for e in mods[-1]:
            al,N,nc=base.make(e,rho,mods[0])
            for _ in range(nc):
                r=al.next_request();ij=(r.row,r.task);al.observe(r,e['L'][ij],e['H'][ij])
            for _ in range(N):
                v=al.view();a=exploration(v,e['ends'],e['w']);check(a==al._explore(v.eligible),'Exploration parity mismatch');comparisons+=1
                r=al.next_request(lambda view:exploration(view,e['ends'],e['w']));ij=(r.row,r.task);check(ij==a,'Reserved cell mismatch');al.observe(r,e['L'][ij],e['H'][ij])
            check(al.next_request() is None,'Call cap not enforced')
            rows,tr,detail,_,_=base.replay(e,rho,EXPL,0,mods,short=True);check(len(tr)==nc+min(N,2),'Short replay mismatch')
    print(json.dumps(dict(status='self_test_passed',exploration_parity_checks=comparisons,short_runs=20,model_calls=0)),flush=True)

def validate_primary(base,primary):
    s=verify(primary)
    check(s['status']=='step27b_development_replay_complete' and s['script_sha256']==BASE_SHA and s['pins']==base.PINS and s['rhos']==[.5] and s['acquisition_runs']==115,'Primary archive protocol mismatch')
    return s

def write_meta(base,output,primary,kind,rhos,methods):
    s=verify(output)
    s.update(status='step27b_'+kind+'_complete',protocol='bamo-step27b-ablation-v1',primary_script_sha256=BASE_SHA,script_sha256=sha(__file__),primary_manifest_sha256=sha(primary/'manifest.json'),primary_summary_sha256=sha(primary/'summary.json'),methods=list(methods),scope='Post-hoc H9 development only; no H12 or 26D reads; no population guarantee.')
    s['limits']+=['Exploration-only removes directed lookahead; all other policies unchanged.','No retuning or selection of primary rho. Existing rho=.5 primary results not recomputed.']
    (output/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    (output/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(output.iterdir()) if p.name!='manifest.json'},indent=2)+'\n');verify(output)
    print(json.dumps(s,indent=2),flush=True)

def combine(base,primary,ab,sen,out):
    check(not out.exists(),'Combined output exists; preserve archive')
    sources=[primary,ab,*sen];ss=[verify(d) for d in sources]
    for s,kind,rr,n in [(ss[1],'ablation',[.5],5),*[(v,'sensitivity',[rho],120) for v,rho in zip(ss[2:],(0.,.25,1.))]]:
        check(s['status']=='step27b_'+kind+'_complete' and s['script_sha256']==sha(__file__) and s['rhos']==rr and s['acquisition_runs']==n and s['primary_manifest_sha256']==sha(primary/'manifest.json'),'New archive protocol mismatch')
    import tempfile
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'combined';d.mkdir();counts={}
        for name in ('trajectories','acquisition_trace','budget_decisions','run_auc','episode_auc','macro_auc','macro_checkpoints'):
            rows=[r for source in sources for r in read(source/(name+'.csv'))];counts[name]=len(rows)
            with (d/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        metrics=[]
        for r in read(d/'macro_auc.csv'):
            if r['policy']=='certified':metrics.append({k:(r[k] if k=='method' else float(r[k])) for k in ('rho','method','excess_mid','excess_upper','improvement_lower','certified_weight','memory_bytes','selection_seconds','policy_view_seconds')})
        check(len(metrics)==20 and len({(r['rho'],r['method']) for r in metrics})==20,'Incomplete method/rho grid')
        summary=dict(status='step27b_ablation_sensitivity_complete',protocol='bamo-step27b-ablation-v1',script_sha256=sha(__file__),primary_script_sha256=BASE_SHA,source_manifest_sha256={k:sha(p/'manifest.json') for k,p in zip(('primary','ablation','sensitivity_rho0','sensitivity_rho025','sensitivity_rho1'),sources)},pins=base.PINS,rhos=list(RHOS),episodes=5,random_seeds=20,reused_primary_runs=115,new_runs=365,acquisition_runs=480,table_rows=counts,logical_replay_calls=counts['acquisition_trace'],model_calls=0,certified_macro_auc=metrics,scope='Post-hoc H9 development ablation; not independent. Original rho=.5 primary traces preserved. Only selector and rho vary.',limits=ss[0]['limits']+['Exploration-only removes directed lookahead; all other policies unchanged. Timing of reused primary runs is from original execution; no speedup claim.','Sensitivity compares methods within each rho, not equivalent tasks across rho. No retuning or selection of primary rho.'])
        (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(d/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in sorted(d.iterdir())},indent=2)+'\n');verify(d);d.rename(out)
    print(json.dumps(summary,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','ablation','sensitivity','combine']);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--primary',type=Path,default=Path('results/memgallery/step27b_controlled_replay_v1'));ap.add_argument('--prefix',type=Path,default=Path('results/memgallery/step27b_followup_v1'));ap.add_argument('--rho',type=float,choices=[0.,.25,1.]);a=ap.parse_args();root=a.root.resolve();base=load_base(root);mods=base.setup(root);hook(base)
    if a.action=='self-test':selftest(base,mods);return
    primary=root/a.primary;validate_primary(base,primary);prefix=root/a.prefix;ab=prefix/'ablation';sen=[prefix/n for n in ('sensitivity_rho0','sensitivity_rho025','sensitivity_rho1')]
    if a.action=='combine':combine(base,primary,ab,sen,prefix/'combined');return
    kind=a.action;check(kind!='sensitivity' or a.rho is not None,'Specify --rho 0, 0.25, or 1');rr=(.5,) if kind=='ablation' else (a.rho,);methods=(EXPL,) if kind=='ablation' else base.METHODS+(EXPL,);base.METHODS=methods;output=ab if kind=='ablation' else sen[(0.,.25,1.).index(a.rho)]
    base.run(root,output,mods,rr);write_meta(base,output,primary,kind,rr,methods)
if __name__=='__main__':main()
