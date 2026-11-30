"""Step 26C.2: baseline-anchored acquisition, development LOSO only."""
import argparse, csv, io, json, zipfile, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import train_memgallery_task_distribution as base
import evaluate_memgallery_joint_acquisition as prev

KAPPAS=(0.,1.,1.64)
BASELINE='text_first_recency'
TOL=1e-12
NEW=('anchored_cell_kg','anchored_allocation_kg')
def argmax(v): return int(np.flatnonzero(v>=v.max()-TOL)[0])
def design(ep,p,d):
    names,X,ends,cost=prev.decision_design(ep,p,d)
    b=np.array([names.index(base.pick(BASELINE,names[:i+1],ep['meta'],{})) for i in ends])
    return names,X,ends,b

def objectives(source,p,d):
    out=[]
    for ep in source.values():
        _,X,ends,b=design(ep,p,d)
        for j in sorted(set(b)):
            ii=ends[b==j];out.append((X[:ii.max()+1]-X[j],ii,1/(len(source)*len(ends))))
    return out

def kg(m,C,Z,noise,objs):
    CZ=C@Z.T;shift=CZ/np.sqrt(np.einsum('ij,ji->i',Z,CZ)+noise)
    v=np.zeros(len(Z))
    for D,ends,w in objs:
        mu=D@m;var=np.maximum(np.einsum('ij,ij->i',D@C,D),0.)
        delta=(D@shift).T;sd=np.sqrt(np.maximum(var[None,:]-delta**2,0.))
        draws=mu[None,None,:]-sd[:,None,:]+delta[:,None,:]*prev.NODES[None,:,None]
        v+=w*(np.einsum('j,ij->i',prev.WEIGHTS,np.maximum.accumulate(draws,axis=2)[:,:,ends].sum(axis=2))-np.maximum.accumulate(mu-np.sqrt(var))[ends].sum())
    return np.maximum(v,0.)

def evaluate(m,C,target,p,k):
    names,X,ends,b=design(target,p,len(m));chosen=[]
    for i,j in zip(ends,b):
        D=X[:i+1]-X[j];v=D@m-k*np.sqrt(np.maximum(np.einsum('ij,ij->i',D@C,D),0.));a=argmax(v)
        chosen.append(a if v[a]>TOL else j)
    # Reward access only after decisions are fixed.
    y=np.array([np.mean([r['score'] for r in target['reward'][a]]) for a in names]);oracle=np.maximum.accumulate(y)[ends];u=y[chosen];g=u-y[b]
    return dict(regret=float(np.mean(oracle-u)),utility=float(np.mean(u)),gain=float(np.mean(g)),overrides=int((np.array(chosen)!=b).sum()),wins=int((g>TOL).sum()),losses=int((g<-TOL).sum()),budgets=len(ends))

def checkpoint(rows,fold,method,seed,f,cap,count,N,m,C,target,p):
    for k in KAPPAS:rows.append(dict(fold=fold,method=method,seed=seed,fraction=f,kappa=k,cap=cap,labels=count,pool=N,**evaluate(m,C,target,p,k)))

def new(method,source,target,fold):
    X,y,keys,groups,m,C,p=prev.design(source);N=len(X);used=np.zeros(N,bool);objs=objectives(source,p,len(m));gm=np.array([X[g].mean(axis=0) for g in groups]);gs=np.array([len(g) for g in groups]);active=set(range(len(groups)));pending=None;count=0;rows=[];trace=[]
    for f in prev.FRACTIONS:
        cap=int(np.floor(N*f+1e-9))
        while count<cap:
            if pending is None:
                if method==NEW[0]:
                    ids=np.flatnonzero(~used);v=kg(m,C,X[ids],prev.NOISE**2,objs);j=argmax(v);pending=np.array([ids[j]])
                else:
                    ids=np.array(sorted(active));v=kg(m,C,gm[ids],prev.NOISE**2/gs[ids],objs)/gs[ids];j=argmax(v);g=int(ids[j]);pending=groups[g];active.remove(g)
                score=float(v[j])
            if count+len(pending)>cap:break
            assert not used[pending].any()
            for i in pending:
                m,C=prev.update(m,C,X[i],y[i]);used[i]=True;count+=1
                trace.append(dict(fold=fold,method=method,seed=prev.SEED,step=count,episode_id=keys[i][0],allocation=keys[i][1],query_id=keys[i][2],observed_score=y[i],acquisition_value=score))
            pending=None
        checkpoint(rows,fold,method,prev.SEED,f,cap,count,N,m,C,target,p)
    assert count==N and used.all()
    return rows,trace,m,C

def read_replay(path):
    with zipfile.ZipFile(path) as z:
        def read(n):return z.read(next(s for s in z.namelist() if s.endswith('/'+n)))
        cfg=json.loads(read('config.json'));assert cfg['score_sha256']==base.SCORED_SHA and cfg['observation_sha256']==base.OBS_SHA
        assert cfg['script_sha256']==hashlib.sha256(Path(prev.__file__).read_bytes()).hexdigest()
        assert cfg['base_sha256']==hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
        result=[]
        for name in ('acquisition_trace.csv','replay.csv'):
            d=defaultdict(list)
            for r in csv.DictReader(io.StringIO(read(name).decode())):d[r['fold'],r['method'],int(r['seed'])].append(r)
            result.append(d)
        assert result[0].keys()==result[1].keys() and len(result[0])==215
        return result

def control(source,target,key,trace,checks):
    X,y,keys,_,m,C,p=prev.design(source);N=len(X);index={k:i for i,k in enumerate(keys)};ids=[]
    for step,r in enumerate(trace,1):
        assert int(r['step'])==step;i=index[r['episode_id'],r['allocation'],r['query_id']];assert float(r['observed_score'])==y[i];ids.append(i)
    assert len(set(ids))==len(ids)==N
    rows=[];cursor=0
    for f,r in zip(prev.FRACTIONS,checks):
        cap=int(np.floor(N*f+1e-9));end=int(r['labels']);assert float(r['fraction'])==f and int(r['cap'])==cap and cursor<=end<=cap
        while cursor<end:
            i=ids[cursor];m,C=prev.update(m,C,X[i],y[i]);cursor+=1
        assert abs(prev.evaluate(m,target,p)[0]-float(r['regret']))<1e-9
        checkpoint(rows,*key,f,cap,cursor,N,m,C,target,p)
    assert cursor==N
    return rows,m,C

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('audit','prepared','replay'):ap.add_argument('--'+n+'-zip',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('results/memgallery/anchored_acquisition_development'));a=ap.parse_args();bank=base.load(a);traces,checks=read_replay(a.replay_zip);rows=[];newtraces=[];baselines=[]
    for fold,target in bank.items():
        source={e:ep for e,ep in bank.items() if ep['scenario']!=target['scenario']};assert len(source)==4
        for method in (BASELINE,'text_first_cost'):
            r,u=prev.baseline(target,method);baselines.append(dict(fold=fold,method=method,regret=r,utility=u))
        X,y,_,_,m0,C0,_=prev.design(source);P=np.linalg.inv(C0)+X.T@X/prev.NOISE**2;exactC=np.linalg.inv(P);exactm=np.linalg.solve(P,np.linalg.solve(C0,m0)+X.T@y/prev.NOISE**2)
        for key in sorted(k for k in traces if k[0]==fold):
            rr,m,C=control(source,target,key,traces[key],checks[key]);rows.extend(rr);assert np.allclose(m,exactm,atol=1e-9,rtol=0) and np.allclose(C,exactC,atol=1e-9,rtol=0)
        for method in NEW:
            rr,tt,m,C=new(method,source,target,fold);rows.extend(rr);newtraces.extend(tt);assert np.allclose(m,exactm,atol=1e-9,rtol=0) and np.allclose(C,exactC,atol=1e-9,rtol=0);print(fold,method,'complete',flush=True)
    summary=[];foldrows=[];aurc=[];metrics=('labels','cap','pool','regret','utility','gain','overrides','wins','losses','budgets')
    for method in prev.METHODS+NEW:
        for k in KAPPAS:
            curve=[]
            for f in prev.FRACTIONS:
                fs=[]
                for fold in bank:
                    sub=[r for r in rows if r['fold']==fold and r['method']==method and r['kappa']==k and r['fraction']==f];assert sub
                    ff=dict(fold=fold,method=method,kappa=k,fraction=f,**{v:float(np.mean([r[v] for r in sub])) for v in metrics});foldrows.append(ff);fs.append(ff)
                s=dict(method=method,kappa=k,fraction=f,**{v:float(np.mean([r[v] for r in fs])) for v in metrics});summary.append(s);curve.append(s)
                if f==0:assert abs(s['gain'])<TOL and s['overrides']==0
            area=sum((b-f)*(r['regret']+s['regret'])/2 for f,b,r,s in zip(prev.FRACTIONS,prev.FRACTIONS[1:],curve,curve[1:]));aurc.append(dict(method=method,kappa=k,aurc=area));print(f'{method:24s} k={k:4.2f} AURC={area:.6f} regret '+' '.join(f"{r['regret']:.6f}" for r in curve),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    for fn,data in [('replay.csv',rows),('new_acquisition_trace.csv',newtraces),('fold_summary.csv',foldrows),('summary.csv',summary),('aurc.csv',aurc),('baselines.csv',baselines)]:prev.write(a.output/fn,data)
    (a.output/'config.json').write_text(json.dumps(dict(protocol='Development LOSO only; 215 audited reference trajectories; 10 new trajectories; no validation/test data; source-only acquisition',baseline=BASELINE,kappas=KAPPAS,primary_kappa=1.,tie_tolerance=TOL,fractions=prev.FRACTIONS,score_sha256=base.SCORED_SHA,observation_sha256=base.OBS_SHA,replay_sha256=hashlib.sha256(a.replay_zip.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),caveat='Gaussian working posterior, uncalibrated LCB, no safety guarantee; block mean proxy; sparse observed oracle; nominal count budgets.'),indent=2)+'\n')
    print('Saved:',a.output)
if __name__=='__main__':main()
