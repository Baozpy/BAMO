#!/usr/bin/env python3
"""H7e locked exploratory transfer evaluation. No inference or test data."""
import argparse,csv,hashlib,json,re,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog

EPS=1e-10
LOCKS={'proxy':'7bde7623335a44088c3ae362eada0a3f54972cd848f6ff741caf04a9a8966bc4','target':'95c98709ef1d27d9b81a4bcf5746808072bb7cabaa471dbae69e28eee9f398ea','history':'ede6a707d55093844641fc4dd172f0c70ba18709434280c0bdfbf5043e6d7596'}
sha=lambda b:hashlib.sha256(b).hexdigest()
canon=lambda x:json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(z,k): return json.loads(z.read(k))
def verified(path,kind):
    check(sha(path.read_bytes())==LOCKS[kind],kind+' archive differs from lock')
    z=zipfile.ZipFile(path); check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),kind+' ZIP integrity')
    if kind!='history':
        m=read(z,'manifest.json')['files'];check(set(z.namelist())==set(m)|{'manifest.json'},'manifest inventory')
        check(all(sha(z.read(k))==v for k,v in m.items()),'manifest content')
    return z

def tokens(s): return set(re.findall(r'[a-z0-9]+',s.lower(),flags=re.ASCII))
def delta(S,y,rho):
    n,m=S.shape
    # x=[p,l,u]; S p-y <= u; l <= S p-y.
    A=np.vstack([np.column_stack([S,np.zeros(n),-np.ones(n)]),np.column_stack([-S,np.ones(n),np.zeros(n)])])
    c=np.r_[np.zeros(m),-1.,1.]; eq=np.r_[np.ones(m),0.,0.][None,:]
    r=linprog(c,A_ub=A,b_ub=np.r_[y,-y],A_eq=eq,b_eq=[1.],bounds=[((1-rho)/m,1.)]*m+[(None,None)]*2,method='highs')
    check(r.success,'LP failure: '+str(r.message)); p=r.x[:m]
    v=float(np.ptp(S@p-y));check(abs(v-r.fun)<1e-7 and abs(p.sum()-1)<1e-7 and p.min()>=(1-rho)/m-1e-7,'LP witness invalid')
    if rho==0:check(abs(v-np.ptp(S.mean(1)-y))<1e-7,'rho=0 identity')
    return v

def robust_regrets(S,rho=.5):
    d=S[None,:,:]-S[:,None,:]; return ((1-rho)*d.mean(2)+rho*d.max(2)).max(1)

def writecsv(path,rows):
    check(bool(rows),'empty rows: '+str(path))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def aggregate(rows,groups,metrics):
    # budget integration per target; then equal questions in episode; then scenario macro.
    level=defaultdict(list)
    for r in rows:level[tuple(r[k] for k in groups)+ (r['scenario'],r['episode'],r['target_id'])].append(r)
    question=[]
    for key,rs in level.items():
        check(abs(sum(r['weight'] for r in rs)-1)<1e-9,'budget weights')
        x=dict(zip(groups+['scenario','episode','target_id'],key))
        end=max(rs,key=lambda r:r['budget'])
        for m in metrics:x[m]=sum(r['weight']*r[m] for r in rs);x['terminal_'+m]=end[m]
        question.append(x)
    fields=metrics+['terminal_'+m for m in metrics]
    def reduce(data,keys,countname):
        gr=defaultdict(list)
        for r in data:gr[tuple(r[k] for k in keys)].append(r)
        return [dict(zip(keys,k))|{countname:len(v)}|{m:float(np.mean([r[m] for r in v])) for m in fields} for k,v in gr.items()]
    ep=reduce(question,groups+['scenario','episode'],'targets')
    sc=reduce(ep,groups+['scenario'],'episodes')
    macro=reduce(sc,groups,'scenarios')
    for r in macro:
        match=lambda x:all(x[k]==r[k] for k in groups)
        r['episodes']=sum(match(x) for x in ep);r['targets']=sum(match(x) for x in question)
    return question,ep,sc,macro

def run(args):
    with verified(args.proxy,'proxy') as p, verified(args.target,'target') as t, verified(args.history,'history') as h:
        S0=read(p,'audit/observed_matrices.json');Y0=read(t,'audit/observed_matrices.json'); audit=read(t,'audit/summary.json')
        check(sha(canon(S0))=='83232b5514945f1a0794194e05a9f80a3a3d993bc7117fdc82d59f157d19b1da','proxy matrix lock')
        check(sha(canon(Y0))==audit['observed_matrix_sha256']=='f5337aba4a7bbbb3bb7a4ef7ac327f551dad1a8b619fef94e24d05b8c5fbcc8c','target matrix lock')
        check(sha(canon({e:{k:r['reward'] for k,r in m.items()} for e,m in Y0.items()}))==audit['reward_matrix_sha256'],'reward-only lock')
        check(sha(t.read('protocol/h7e_prequery_decisions.json'))=='1c4abc5956bd7412a5a3d3b1bd137797f201d31904851bf8c9adb31407cb52ff','decision lock')
        check(sha(t.read('protocol/h7e_target_protocol.json'))=='a5db21a07832ef4254fbda13ff5aa6c7845c4a78672dec762c0867e4db2ab632','protocol lock')
        D=read(t,'protocol/h7e_prequery_decisions.json'); A=read(t,'inputs/allocations.json'); Q=read(t,'inputs/locked_targets.json');
        histories={r['episode_alias']:r['rounds'] for r in read(h,next(k for k in h.namelist() if k.endswith('/input/histories.json')))}
        check(sum(map(len,S0.values()))==760 and sum(map(len,Y0.values()))==164 and len(Q)==11,'matrix dimensions')
        rows=[];lp=[]; checks=[]; bounds=[]
        for ep,dec in D.items():
            arms=A[ep];check(arms==read(p,f'pool/{ep}/allocations.json'),'arm alignment '+ep)
            ids=[a['arm_id'] for a in arms];cost=np.array([a['memory_bytes'] for a in arms]);check(np.all(np.diff(cost)>=0),'cost order')
            probes=read(p,f'pool/{ep}/probes.json');qs=[q['probe_id'] for q in probes];S=np.array([[S0[ep][a+'_'+q]['reward'] for q in qs] for a in ids]);targets=[q for q in Q if q['episode_alias']==ep];Y=np.array([[Y0[ep][a+'_'+q['target_id']]['reward'] for q in targets] for a in ids]);check(Y.size==len(Y0[ep]),'target rectangle')
            check(set(S.ravel())<={0,.5,1} and set(Y.ravel())<={0,.5,1},'reward support')
            hist=histories[ep];rt={r['round_id']:r for r in hist}; ims=[f'i{i:03d}' for i in range(1,len({im for r in hist for im in r['image_ids']})+1)]
            rank=[tuple(int(r['round_id'] in a['kept_rounds']) for r in hist[::-1])+tuple(int(im in a['image_ids']) for im in ims[::-1]) for a in arms]
            texts=[tokens(' '.join(rt[r]['user']+' '+rt[r]['assistant'] for r in a['kept_rounds'])) for a in arms]
            budgets=sorted(set(cost));check(budgets==[b['budget'] for b in dec['budgets']],'budget inventory')
            for bi,b in enumerate(dec['budgets']):
                B=b['budget'];f=np.flatnonzero(cost<=B);w=b['weight'];check([ids[i] for i in f]==b['feasible'],'feasible lock');check(abs(w-((budgets[bi+1]-B)/budgets[-1] if bi+1<len(budgets) else 0))<EPS,'weight lock')
                r=robust_regrets(S[f]);rb=int(f[np.flatnonzero(r<=r.min()+EPS)[0]]);nm=int(f[np.flatnonzero(S[f].mean(1)>=S[f].mean(1).max()-EPS)[0]]);rc=max(map(int,f),key=lambda i:(rank[i],-i));check([ids[rb],ids[nm],ids[rc]]==[b[k] for k in ('proxy_robust','proxy_nominal','recent_first')],'prequery selection parity');check(abs(r.min()-b['proxy_robust_regret'])<EPS,'robust regret parity')
                check(b['wtm']['1.0']['arm']==ids[rb] and b['wtm']['1.0']['gap']<=EPS,'certified WTM parity')
                for frac,z in b['wtm'].items():check(z['arm'] in b['feasible'] and z['calls']<=int(float(frac)*S.size),'partial policy feasibility')
                for j,q in enumerate(targets):
                    y=Y[:,j];best=float(y[f].max());sub=q['subset'];point=q['point'];base=dict(subset=sub,point=point,scenario=dec['scenario'],episode=ep,target_id=q['target_id'],budget=B,weight=w)
                    subset_idx=[i for i,k in enumerate(targets) if k['subset']==sub];meanopt=int(f[np.argmax(Y[np.ix_(f,subset_idx)].mean(1))]);lex=max(map(int,f),key=lambda i:(len(tokens(q['question'])&texts[i]),-i));bestarm=int(f[np.argmax(y[f])]); recent=float(y[rc]);rob=float(y[rb]);
                    methods={'uniform_feasible':None,'recent_first':rc,'proxy_nominal':nm,'proxy_robust':rb,**{'wtm_'+frac:ids.index(z['arm']) for frac,z in b['wtm'].items()},'query_aware_lexical':lex,'target_oracle_per_question':bestarm,'target_oracle_subset_mean':meanopt}
                    for method,a in methods.items():
                        val=float(y[f].mean() if a is None else y[a]); z=b['wtm'].get(method[4:]) if method.startswith('wtm_') else None
                        rows.append(base|dict(method=method,arm_id='uniform' if a is None else ids[a],reward=val,regret=best-val,gain_vs_recent=val-recent,robust_minus_method=rob-val,mean_oracle_minus_method=float(y[meanopt])-val,proxy_calls=z['calls'] if z else S.size if method.startswith('proxy_') else '',proxy_gap=z['gap'] if z else '',proxy_upper=z['upper'] if z else b['proxy_robust_regret'] if method=='proxy_robust' else ''))
                    ds=[delta(S[f],y[f],rho) for rho in (0.,.25,.5,1.)];check(all(ds[k]>=ds[k+1]-1e-7 for k in range(3)),'nested LP monotonicity')
                    for rho,v in zip((0.,.25,.5,1.),ds):
                        R=robust_regrets(S[f],rho);u=float(R[list(f).index(rb)]);slack=u+v-(best-rob);check(slack>=-1e-7,'contrast transfer inequality');lp.append(base|dict(rho=rho,delta=v,proxy_regret=u,target_regret=best-rob,bound=u+v,slack=slack))
                    for frac,z in b['wtm'].items():
                        ar=ids.index(z['arm']);tr=best-float(y[ar]);slack=z['upper']+ds[2]-tr;check(slack>=-1e-7,'partial transfer inequality');bounds.append(base|dict(fraction=frac,calls=z['calls'],gap=z['gap'],upper=z['upper'],delta=ds[2],target_regret=tr,bound=z['upper']+ds[2],slack=slack))
            checks.append(dict(episode=ep,arms=len(arms),probes=len(probes),targets=len(targets),budgets=len(budgets),novel=sum(q['subset']=='novel' for q in targets),overlap=sum(q['subset']=='overlap' for q in targets)))
    metrics=['reward','regret','gain_vs_recent','robust_minus_method','mean_oracle_minus_method']; ag=aggregate(rows,['subset','method'],metrics);mod=aggregate(rows,['subset','point','method'],metrics);da=aggregate(lp,['subset','rho'],['delta','proxy_regret','target_regret','bound','slack']);ba=aggregate(bounds,['subset','fraction'],['calls','gap','upper','delta','target_regret','bound','slack'])
    # Additional paired effects for all primary comparators; exact rewards, same weights.
    check(all(abs(x['regret'])<EPS for x in ag[-1] if x['method']=='target_oracle_per_question'),'oracle regret')
    check(all(abs(x['robust_minus_method'])<EPS for x in ag[-1] if x['method']=='wtm_1.0'),'certified WTM utility parity')
    args.output.mkdir(parents=True,exist_ok=True);check(not any(args.output.iterdir()),'output must be empty')
    for name,data in [('budget_target_methods',rows),('contrast_by_budget_target',lp),('partial_bounds',bounds),('coverage',checks)]:writecsv(args.output/(name+'.csv'),data)
    for name,data in [('policy',ag),('modality',mod),('contrast',da),('partial',ba)]:
        for level,v in zip(['target','episode','scenario','macro'],data):writecsv(args.output/(name+'_'+level+'.csv'),v)
    summary=dict(protocol='bamo-h7e-transfer-evaluation-v1',scope='original-train exploratory; all rewards exact; no test data; no inference; discrepancy retrospective, not calibrated',archives=LOCKS,script_sha256=sha(Path(__file__).read_bytes()),coverage=checks,model_calls=0,method_rows=len(rows),lp_rows=len(lp),partial_bound_rows=len(bounds),policy_macro=ag[-1],modality_macro=mod[-1],contrast_macro=da[-1],partial_macro=ba[-1],min_lp_slack=min(r['slack'] for r in lp),min_partial_slack=min(r['slack'] for r in bounds))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print('H7e transfer completed:',len(rows),'policy rows;',len(lp),'LPs;',len(bounds),'partial bounds; zero model calls')
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);dl=Path.home()/'Downloads';ap.add_argument('--proxy',type=Path,default=dl/'bamo_h7_final_oracle_audit_v1.zip');ap.add_argument('--target',type=Path,default=dl/'bamo_h7e_final_target_oracle_audit_v1.zip');ap.add_argument('--history',type=Path,default=dl/'bamo_h7_history_probes_v1.zip');ap.add_argument('--output',type=Path,default=Path('results/memgallery/h7e_transfer_v1'));run(ap.parse_args())
