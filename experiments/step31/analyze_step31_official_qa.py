#!/usr/bin/env python3
"""Step31F: offline analysis of the locked, completed WorldMemArena run.
No inference, new labels, source history access, or outcome-dependent selection.
"""
from __future__ import annotations
import argparse, collections as C, csv, hashlib, itertools, json, math, os, tempfile, zipfile
from pathlib import Path
import numpy as np

BASE=Path('results/step31')
RUN=BASE/'worldmemarena_official_qa_run_v1'
LOCK=BASE/'worldmemarena_official_qa_protocol_v1'
REVIEW=BASE/'worldmemarena_support_decision_review_v1'
SUPPORT=BASE/'worldmemarena_support_acquisition_run_v1'
COHORT=BASE/'worldmemarena_cohort_lock_v1'
DESIGN=Path('results/step30/prospective_protocol_v1')
OUT=BASE/'worldmemarena_statistical_analysis_v1'
PINS={RUN:'049440cc3cd2ba8bb950a6d6e37c8c4ddad303866e75368d8506297bdfebb394',LOCK:'13bfcc35afda3d15432ad7942f953bb1ec06c5f057c2956c9e246c6853cbc826',REVIEW:'ed87907023035859aa750affbdd06825429d0778196c21ee8d6bd272d5fbc1ae',SUPPORT:'fbbe43a9df19c513032b0e3d2aee562d1b280080a9a5a42bed5b1c2c1d395ed0',COHORT:'428e079450dcef40ed9614f6652b055d4b658aaae6f93e5b71ad8c92c3328781',DESIGN:'1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'}
DEC_PIN='d4c05b2be375ac30f58216409baf015bf72ed75d5ef929821c845ae34f7251d1'
QA_SCRIPT_PIN='64f857806189e754e4f3358f0a854a02ce3c49d1724ee63804318636b308bc6d'
DESIGN_PIN='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
POLICIES=('fixed_reference','max_bytes','max_coverage_quality','singleton_robust','reference_directed/gated','reference_directed/ungated','exploration_only/gated','exploration_only/ungated','coupled_expected_shared/gated','coupled_expected_shared/ungated')
BAMO='reference_directed/gated'; SINGLE='singleton_robust'
TAGS=('qwen3.5:27b','gemma4:12b'); JUDGES=('primary','second'); BUDGETS=(1,2,3)
IV={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}
DRAWS=20000; SEED=20261209

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_bytes(canon(x)+b'\n')
def gid(g):return sha(canon(['official_generation_v1',g['model'],g['episode'],g['allocation']]))
def verify(d,pin):
    req(digest(d/'manifest.json')==pin,'Manifest pin mismatch: '+str(d));m=read(d/'manifest.json')
    req(isinstance(m,dict) and bool(m),'Invalid manifest')
    files=list(d.rglob('*'));req(not d.is_symlink() and not any(p.is_symlink() for p in files),'Unsafe manifest directory');req(set(m)=={p.relative_to(d).as_posix() for p in files if p.is_file()}-{'manifest.json'},'Manifest coverage mismatch '+str(d))
    for name,h in m.items():
        p=d/name;req(not Path(name).is_absolute() and '..' not in Path(name).parts and p.resolve().is_relative_to(d.resolve()) and p.is_file() and not p.is_symlink() and digest(p)==h,'Member mismatch '+str(p))
    return m

def receipts(d,phase,keys,ident):
    a=d/phase/'intents';b=d/phase/'receipts';req({x.stem for x in a.glob('*.json')}=={x.stem for x in b.glob('*.json')}==set(keys),'Journal coverage mismatch '+phase)
    results={}
    for k in sorted(keys):
        i=read(a/(k+'.json'));r=read(b/(k+'.json'));req(r['intent']==i and i['cell']==k,'Receipt linkage '+phase)
        req(i['model'] in ident and i['digest']==ident[i['model']],'Receipt identity '+phase)
        results[k]=(i,r['result'])
    return results

def load(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');manifests={str(p):verify(root/p,h) for p,h in PINS.items()}
    req(digest(root/DESIGN/'protocol.json')==DESIGN_PIN,'Original design changed')
    req(digest(root/'experiments/step31/run_step31_official_qa.py')==QA_SCRIPT_PIN,'QA script differs')
    design=read(root/DESIGN/'protocol.json');spec=read(root/LOCK/'protocol.json');req(spec['original_metrics']==design['metrics'] and spec['primary_contrast']==[BAMO,SINGLE] and spec['primary_model']==TAGS[0] and spec['primary_budget_weights']==[1/3]*3 and spec['bootstrap_draws']==DRAWS and spec['bootstrap_seed']==SEED,'Statistical contract mismatch')
    req(tuple(design['algorithms']['policies'])==POLICIES,'Policy mismatch')
    s=read(root/RUN/'summary.json');expected=dict(status='worldmemarena_official_qa_complete_statistical_analysis_pending',official_qa_protocol_manifest_sha256=PINS[LOCK],decision_review_manifest_sha256=PINS[REVIEW],generation_attempts=468,primary_judge_attempts=434,second_judge_attempts=434,model_calls=1336,logical_decisions=2160,unique_generation_groups=468,generation_status_counts={'generated':463,'context_flagged':5},primary_group_verdict_counts={'yes':375,'no':84,'uncertain':9},second_group_verdict_counts={'yes':312,'no':148,'uncertain':8},qa_question_fields_accessed=48,qa_answer_fields_accessed=48,support_calls=0,network_downloads=0,context_truncation_certified=False)
    req(all(s[k]==v for k,v in expected.items()),'Completed run summary differs')
    auth=read(root/RUN/'authorization.json');req(auth==dict(protocol_manifest_sha256=PINS[LOCK],script_sha256=QA_SCRIPT_PIN,generation_authorized=468,primary_judge_authorized=468,second_judge_authorized=468,support_calls_authorized=0),'Authorization mismatch')
    cohort=read(root/COHORT/'selected_cohort_private.json');ep={e['episode_id']:e for e in cohort};req(len(ep)==len(cohort)==48 and len({e['component_id'] for e in cohort})==48 and sum(e['cross_model'] for e in cohort)==24,'Cohort mismatch')
    groups=read(root/LOCK/'groups_private.json');req(groups==read(root/REVIEW/'official_allocation_groups_private.json'),'Lock/review grouping mismatch');locked={gid(g):g for g in groups};req(len(locked)==len(groups)==468,'Group mismatch')
    results=read(root/RUN/'official_group_results_private.json');res={g['group_id']:g for g in results};req(set(res)==set(locked) and len(res)==len(results),'Result coverage')
    plan=read(root/RUN/'generation_plan_private.json');pm={g['group_id']:g for g in plan};req(set(pm)==set(res) and len(pm)==len(plan),'Plan coverage')
    gen=receipts(root/RUN,'generation',res,{x['tag']:x['digest'] for x in spec['generators']})
    jrec={};links={}
    for j,phase,ident in zip(JUDGES,('primary_judge','second_judge'),spec['judges']):
        links[j]=read(root/RUN/(phase+'_links_private.json'));req(set(links[j])==set(res),'Judge links coverage');keys=set(links[j].values())-{None};req(len(keys)==434,'Judge dedup count')
        jrec[j]=receipts(root/RUN,phase,keys,{ident['tag']:ident['digest']});req(all(i['request_sha256']==k for k,(i,r) in jrec[j].items()),'Judge request linkage')
    req(digest(root/SUPPORT/'budget_decisions_private.json')==DEC_PIN,'Decision pin')
    decisions=read(root/SUPPORT/'budget_decisions_private.json');dm={(d['model'],d['episode'],d['budget'],d['policy']):d for d in decisions};req(len(dm)==len(decisions)==2160,'Duplicate decisions')
    table={};iv={j:{} for j in JUDGES};flat=[];fail=C.Counter()
    for k,g in sorted(res.items()):
        req({x:g[x] for x in ('model','episode','allocation','decisions')}==locked[k] and gid(g)==k,'Group data changed')
        i,r=gen[k];p=pm[k];req(all(p[x]==g[x] for x in ('model','episode','allocation')) and i['model']==g['model'] and i['request_sha256']==p['request_sha256'] and r['status']==g['generation_status'],'Generation linkage')
        req(r['scoreable']==(r['status']=='generated'),'Scoreability mismatch')
        if r['scoreable']:
            tele=r['telemetry'];req(r['operational_compatible'] and tele['operational_compatible'] and tele['done_reason']=='stop' and all(tele['checks'].values()) and sha(r['candidate_answer'].encode())==tele['output_sha256'],'Candidate or telemetry mismatch')
        if not r['scoreable']:fail[(g['model'],r.get('telemetry',{}).get('done_reason') or r['status'])]+=1
        for j in JUDGES:
            h=links[j][k];v=g[j];req(v['judge_request_sha256']==h,'Judge link mismatch')
            if r['scoreable']:
                req(h is not None,'Missing judge');jr=jrec[j][h][1];verdict=jr['verdict'];interval=jr['interval'];req(jr['operational_compatible'] or interval==[0,1],'Incompatible resolved judge');status=jr.get('error') or verdict
            else:
                req(h is None,'Unscoreable group judged');verdict='uncertain';interval=[0,1];status=r['status']
            req(v==dict(interval=interval,verdict=verdict,status=status,judge_request_sha256=h,unknown_variable_id=k if interval==[0,1] else None) and interval==IV[verdict],'Settlement mismatch');iv[j][k]=interval
        e=ep[g['episode']];req(g['model'] in TAGS and (g['model']==TAGS[0] or e['cross_model']),'Invalid cohort group')
        for z in g['decisions']:
            key=(g['model'],g['episode'],z['budget_index'],z['policy']);dk=(g['model'],g['episode'],z['budget'],z['policy']);d=dm.pop(dk)
            req(key not in table and z['budget_index'] in BUDGETS and z['policy'] in POLICIES and z['budget']==e['costs']['budget_caps'][z['budget_index']-1] and d['allocation']==g['allocation'] and d['memory_bytes']<=d['budget'],'Decision linkage/feasibility')
            if d['policy'].endswith('/gated'):req(d['allocation']==d['reference'] or (d['certified'] is True and d['signed_bound']<=-1e-8),'Gate violation')
            table[key]=k;flat.append(dict(**d,budget_index=z['budget_index'],group_id=k,task=e['task']))
    expected_keys={(t,e,b,p) for t in TAGS for e in ep if t==TAGS[0] or ep[e]['cross_model'] for b in BUDGETS for p in POLICIES}
    req(not dm and set(table)==expected_keys,'Logical coverage mismatch')
    req(C.Counter(g['generation_status'] for g in res.values())==s['generation_status_counts'],'Generation totals')
    for j in JUDGES:req(C.Counter(g[j]['verdict'] for g in res.values())==s[j+'_group_verdict_counts' if j=='primary' else 'second_group_verdict_counts'],'Verdict totals')
    counts={j:dict(C.Counter(r['verdict'] for i,r in jrec[j].values())) for j in JUDGES};req(counts=={'primary':{'yes':354,'no':76,'uncertain':4},'second':{'yes':292,'no':139,'uncertain':3}},'Physical judge counts differ')
    # Reuse sealed support receipts for physical costs and originally logged selector timings.
    sup=read(root/SUPPORT/'summary.json');req(sup['support_generation_attempts']==1940 and sup['primary_support_judge_attempts']==1921,'Support counts')
    for ph,n,ids in [('generation',1940,{x['tag']:x['digest'] for x in spec['generators']}),('judge',1921,{spec['judges'][0]['tag']:spec['judges'][0]['digest']})]:
        keys={f.stem for f in (root/SUPPORT/ph/'intents').glob('*.json')};req(len(keys)==n,'Support physical count');jrec['support_'+ph]=receipts(root/SUPPORT,ph,keys,ids)
    selector=[]
    for rnd in range(9):
        rows=read(root/SUPPORT/'selector_timings'/f'{rnd:02d}.json');req(len(rows)==(0 if rnd==0 else 216),'Selector count')
        for row in rows:req(math.isfinite(row['seconds']) and row['seconds']>=0,'Invalid selector timing')
        selector.extend(dict(**row,round=rnd) for row in rows)
    timing=[]
    for t in TAGS:
        for m in ('reference_directed','exploration_only','coupled_expected_shared'):
            v=[x['seconds'] for x in selector if x['model']==t and x['method']==m];req(len(v)==(48 if t==TAGS[0] else 24)*8,'Selector coverage');timing.append(dict(model=t,method=m,reservations=len(v),seconds_sum=sum(v),seconds_mean=avg(v)))
    return ep,res,table,iv,flat,gen,jrec,dict(selector_timings=timing,manifest_members_verified=sum(len(m) for m in manifests.values()),physical_judge_counts=counts,generation_unknown_reasons=[dict(model=t,reason=r,count=n) for (t,r),n in sorted(fail.items())],run_summary=s)

# Integer coefficients; divide only after aggregation. Each unknown belongs to a
# physical generation group, not a policy, budget or deduplicated judge text.
def bounds(c,iv):
    lo=hi=0
    for k,n in c.items():
        a,b=iv[k];lo+=n*(a if n>=0 else b);hi+=n*(b if n>=0 else a)
    return lo,hi

def coefficient(table,t,e,budgets,p,q=None):
    c=C.Counter()
    for b in budgets:
        c[table[t,e,b,p]]+=1
        if q is not None:c[table[t,e,b,q]]-=1
    return c

def measure(table,iv,t,episodes,budgets,p,q=None,bootstrap=False):
    cs=[coefficient(table,t,e,budgets,p,q) for e in episodes];c=C.Counter()
    for x in cs:c.update(x)
    den=len(episodes)*len(budgets);req(den>0,'Empty endpoint');lo,hi=bounds(c,iv)
    row=dict(n_components=len(episodes),budget_count=len(budgets),logical_pairs_or_decisions=den,lower=lo/den,upper=hi/den,point=lo/den if lo==hi else None,unknown_nonzero_groups=sum(n!=0 and iv[k]==[0,1] for k,n in c.items()))
    if q is not None:
        row['same_allocation_pairs']=sum(table[t,e,b,p]==table[t,e,b,q] for e in episodes for b in budgets)
        row['resolved_pair_wins']=sum(iv[table[t,e,b,p]]==[1,1] and iv[table[t,e,b,q]]==[0,0] for e in episodes for b in budgets)
        row['resolved_pair_losses']=sum(iv[table[t,e,b,p]]==[0,0] and iv[table[t,e,b,q]]==[1,1] for e in episodes for b in budgets)
        row['resolved_pair_ties']=sum(iv[table[t,e,b,p]]==iv[table[t,e,b,q]] and iv[table[t,e,b,p]][0]==iv[table[t,e,b,p]][1] for e in episodes for b in budgets)
    if bootstrap:
        # Distinct episode groups are disjoint by construction. Nonnegative
        # resampling multiplicities preserve extrema, so component sums are
        # exactly equivalent to recomputing shared coefficients each draw.
        seen=set();arr=[]
        for x in cs:
            req(not seen.intersection(x),'Cross-component group overlap');seen.update(x);arr.append(bounds(x,iv))
        a=np.array(arr,dtype=np.int64);rng=np.random.default_rng(SEED);ix=rng.integers(0,len(cs),size=(DRAWS,len(cs)));v=a[ix].sum(axis=1)/den
        req(np.all(v[:,0]<=v[:,1]),'Invalid bootstrap interval');row['bootstrap_outer_95']=[float(np.quantile(v[:,0],.025,method='linear')),float(np.quantile(v[:,1],.975,method='linear'))];row['bootstrap_draws']=DRAWS;row['bootstrap_seed']=SEED
    return row

def agreement(pairs):
    m={a:{b:0 for b in IV} for a in IV}
    for a,b in pairs:m[a][b]+=1
    n=sum(sum(x.values()) for x in m.values());known=sum(m[a][b] for a in ('yes','no') for b in ('yes','no'))
    def kappa(labels,n):
        if not n:return None
        po=sum(m[a][a] for a in labels)/n;pe=sum(sum(m[a][b] for b in labels)*sum(m[b][a] for b in labels) for a in labels)/(n*n)
        return (po-pe)/(1-pe) if pe<1 else None
    return dict(n=n,confusion=m,agreement=sum(m[a][a] for a in IV)/n if n else None,kappa_three_category=kappa(tuple(IV),n),both_known=known,both_known_agreement=(m['yes']['yes']+m['no']['no'])/known if known else None,both_known_kappa=kappa(('yes','no'),known),primary_yes_second_no=m['yes']['no'],primary_no_second_yes=m['no']['yes'])

def avg(v):return sum(v)/len(v) if v else None

def analyze(ep,res,table,iv,flat,gen,jrec,audit):
    full={t:sorted(e for e in ep if t==TAGS[0] or ep[e]['cross_model']) for t in TAGS};matched=full[TAGS[1]];acc=[];contr=[];cost=[];cert=[]
    scopes=[(t,'all_locked',full[t]) for t in TAGS]+[(TAGS[0],'matched24',matched)]
    for t,scope,es in scopes:
        for j in JUDGES:
            for b in (BUDGETS,(1,),(2,),(3,)):
                for p in POLICIES:
                    acc.append(dict(model=t,scope=scope,judge=j,budget='all' if len(b)==3 else b[0],policy=p,**measure(table,iv[j],t,es,b,p)))
                for q in POLICIES:
                    if q==BAMO:continue
                    main=t==TAGS[0] and scope=='all_locked' and j=='primary' and b==BUDGETS and q==SINGLE
                    sens=t==TAGS[0] and scope=='all_locked' and j=='second' and b==BUDGETS and q==SINGLE
                    contr.append(dict(model=t,scope=scope,judge=j,budget='all' if len(b)==3 else b[0],policy=BAMO,baseline=q,endpoint='primary' if main else 'judge_sensitivity' if sens else 'descriptive',**measure(table,iv[j],t,es,b,BAMO,q,bootstrap=main or sens)))
        for b in (BUDGETS,(1,),(2,),(3,)):
            for p in POLICIES:
                ds=[d for d in flat if d['model']==t and d['episode'] in es and d['budget_index'] in b and d['policy']==p];n=len(ds);req(n==len(es)*len(b),'Cost coverage')
                certified=[d for d in ds if d['certified'] is True and d['allocation']!=d['reference']];signed=[d['signed_bound'] for d in ds if d['signed_bound'] is not None]
                cost.append(dict(model=t,scope=scope,budget='all' if len(b)==3 else b[0],policy=p,n=n,mean_memory_bytes=avg([d['memory_bytes'] for d in ds]),mean_budget_utilization=avg([d['memory_bytes']/d['budget'] for d in ds]),mean_logical_support_calls_per_decision=avg([d['logical_calls'] for d in ds]),unique_generation_groups=len({d['group_id'] for d in ds}),reference_selected=sum(d['allocation']==d['reference'] for d in ds),certified_nonreference=len(certified) if signed else None,mean_signed_support_bound=avg(signed),mean_certified_regret_gap_lower_bound=avg([-d['signed_bound'] for d in certified])))
                if p==BAMO:
                    for j in JUDGES:
                        # Post-selection descriptive association only; no causal
                        # or confirmatory certificate transfer claim.
                        for state,subset in [('certified_nonreference',certified),('reference_fallback',[d for d in ds if d['allocation']==d['reference']])]:
                            c=C.Counter()
                            for d in subset:
                                c[d['group_id']]+=1;c[table[t,d['episode'],d['budget_index'],'fixed_reference']]-=1
                            low,high=bounds(c,iv[j]);m=len(subset);cert.append(dict(model=t,scope=scope,judge=j,budget='all' if len(b)==3 else b[0],state=state,n=m,qa_gap_vs_reference_lower=low/m if m else None,qa_gap_vs_reference_upper=high/m if m else None))
    task_rows=[]
    for t,scope,es in scopes:
        for task in sorted({ep[e]['task'] for e in es}):
            sub=[e for e in es if ep[e]['task']==task]
            for j in JUDGES:task_rows.append(dict(model=t,scope=scope,task=task,judge=j,**measure(table,iv[j],t,sub,BUDGETS,BAMO,SINGLE)))
    cross=[]
    for j in JUDGES:
        c=C.Counter()
        for e in matched:
            c.update(coefficient(table,TAGS[1],e,BUDGETS,BAMO,SINGLE));c.subtract(coefficient(table,TAGS[0],e,BUDGETS,BAMO,SINGLE))
        lo,hi=bounds(c,iv[j]);cross.append(dict(judge=j,n_matched_components=len(matched),contrast='Gemma BAMO effect minus Qwen BAMO effect on matched subset',lower=lo/(3*len(matched)),upper=hi/(3*len(matched))))
    agr=[]
    for t in ('all',*TAGS):
        gs=[g for g in res.values() if t=='all' or g['model']==t]
        agr.append(dict(model=t,unit='generation_group',**agreement([(g['primary']['verdict'],g['second']['verdict']) for g in gs])))
        agr.append(dict(model=t,unit='logical_decision',**agreement([(g['primary']['verdict'],g['second']['verdict']) for g in gs for _ in g['decisions']])))
    # Separate physical accounting. Report recorded token counts, not a claim
    # of uncached tokens or exact serialized context length.
    physical=[]
    for phase,records in [('generation',gen),('primary_judge',jrec['primary']),('second_judge',jrec['second']),('support_generation',jrec.get('support_generation',{})),('support_judge',jrec.get('support_judge',{}))]:
        for t in sorted({i['model'] for i,r in records.values()}):
            rr=[r for i,r in records.values() if i['model']==t];tele=[r.get('telemetry',r) for r in rr];v=dict(phase=phase,model=t,attempts=len(rr),wall_seconds_sum=round(sum(r.get('wall_seconds',0) for r in rr),6),wall_seconds_recorded=sum(isinstance(r.get('wall_seconds'),(int,float)) for r in rr))
            for field in ('prompt_eval_count','prompt_eval_cached_count','eval_count'):
                vals=[x[field] for x in tele if type(x.get(field)) is int];v[field+'_sum']=sum(vals);v[field+'_recorded']=len(vals)
            physical.append(v)
    primary=next(x for x in contr if x['endpoint']=='primary');sens=next(x for x in contr if x['endpoint']=='judge_sensitivity')
    summary=dict(status='worldmemarena_official_qa_statistical_analysis_complete',primary=primary,secondary_judge_sensitivity=sens,matched_cross_model_effect_difference=cross,judge_agreement_group_all=agr[0],actual_run=audit,bootstrap_method='PCG64 NumPy default_rng; linear percentiles of lower/upper endpoints; component resampling with replacement, seed 20261209; exploratory outer envelope, not confirmatory population inference',numpy_version=np.__version__,unknown_rule='One unknown variable per physical generation group per judge; same group cancels across policies/budgets; distinct groups remain distinct even if judge request shared.',limitations=['Single resource-bounded GUI subset; known exact-overlap exclusion is not semantic or training-set independence.','No independent human gold; Qwen3.8 related to primary generator; do not average judge labels.','Context truncation not certified. Unknown labels retained; no retries, replacements, or retrospective overrides.','Certificate concerns support-task uncertainty, not QA reward. Certificate subgroup comparisons are descriptive and post-selection.','Primary judge also scored support observations. Secondary judge is sensitivity, not a new independent experiment.','Physical runtime/token counts describe recorded receipts; recorded selector times omit recovery replay overhead and are not total wall-clock run time.','No reconstruction of raw official generation/judge request bytes from original QA strings in this analysis; checks sealed plans, journals and settlement linkage.'],model_calls=0,qa_source_fields_accessed=0,network_downloads=0,context_truncation_certified=False)
    return summary,dict(accuracy=acc,paired_contrasts=contr,policy_costs=cost,certificate_transfer=cert,task_sensitivity=task_rows,judge_agreement=agr,physical_call_costs=physical,selector_timings=audit.get('selector_timings',[]))

def self_test():
    # Shared unknown cancels across budgets and policies; different unknowns
    # sharing a judge label must remain separate variables.
    iv={'x':[0,1],'y':[0,1],'z':[1,1],'w':[0,0]};c=C.Counter({'x':0,'y':-2,'z':1,'w':4});req(bounds(c,iv)==(-1,1),'Signed bounds')
    for coeff in itertools.product(range(-2,3),repeat=4):
        c=dict(zip(iv,coeff));brute=[sum(c[k]*v for k,v in zip(iv,vals)) for vals in itertools.product(*(sorted(set(iv[k])) for k in iv))];req(bounds(c,iv)==(min(brute),max(brute)),'Exhaustive endpoint mismatch')
    t=TAGS[0];table={(t,'e',1,BAMO):'x',(t,'e',1,SINGLE):'y',(t,'e',2,BAMO):'y',(t,'e',2,SINGLE):'x',(t,'e',3,BAMO):'z',(t,'e',3,SINGLE):'w'}
    m=measure(table,iv,t,['e'],BUDGETS,BAMO,SINGLE,True);req(m['lower']==m['upper']==1/3 and m['bootstrap_outer_95']==[1/3,1/3],'Cross-budget cancellation')
    req(measure(table,iv,t,['e'],(1,),BAMO,SINGLE)['lower']==-1,'Distinct unknown variables')
    # Two components, one uncertain, one known: vectorized resampling equals
    # explicit coefficient aggregation for every possible two-component draw.
    iv.update({'a':[0,1],'b':[0,0]});table.update({(t,'f',1,BAMO):'a',(t,'f',1,SINGLE):'b'})
    cs=[coefficient(table,t,e,(1,),BAMO,SINGLE) for e in ('e','f')]
    for draw in itertools.product(range(2),repeat=2):
        c=C.Counter();[c.update(cs[i]) for i in draw];req(bounds(c,iv)==tuple(sum(bounds(cs[i],iv)[j] for i in draw) for j in (0,1)),'Bootstrap aggregation')
    a=agreement([('yes','yes'),('no','no'),('uncertain','uncertain'),('yes','no')]);req(a['agreement']==.75 and a['both_known']==3 and abs(a['both_known_kappa']-.4)<1e-12,'Kappa')
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);write(d/'x.json',{'a':1});write(d/'manifest.json',{'x.json':digest(d/'x.json')});pin=digest(d/'manifest.json');verify(d,pin);write(d/'x.json',{'a':2})
        try:verify(d,pin)
        except ValueError:pass
        else:raise AssertionError('Tamper accepted')
    # End-to-end synthetic analysis tables with a matched cross-model subset,
    # three budgets and ten policies; intentional different judge conclusions.
    ep={'e1':dict(cross_model=True,task='VFR'),'e2':dict(cross_model=False,task='VS')};table={};res={};flat=[];ivs={j:{} for j in JUDGES}
    for tag in TAGS:
        for eid,e in ep.items():
            if tag==TAGS[1] and not e['cross_model']:continue
            for b in BUDGETS:
                for pol in POLICIES:
                    allocation='LM' if pol==BAMO else 'DD';g=dict(model=tag,episode=eid,allocation=allocation,decisions=[]);k=gid(g)
                    if k not in res:
                        res[k]=g
                        for j in JUDGES:
                            verdict=('yes' if allocation=='LM' else 'no') if j=='primary' else ('no' if allocation=='LM' else 'yes');g[j]=dict(verdict=verdict);ivs[j][k]=IV[verdict]
                    res[k]['decisions'].append(dict(policy=pol,budget_index=b));table[tag,eid,b,pol]=k
                    flat.append(dict(model=tag,episode=eid,budget_index=b,policy=pol,allocation=allocation,reference='DD',group_id=k,memory_bytes=10 if allocation=='LM' else 5,budget=20,logical_calls=8,certified=pol==BAMO,signed_bound=-.2 if pol==BAMO else None))
    summary,tables=analyze(ep,res,table,ivs,flat,{},dict(primary={},second={}),{})
    req(len(flat)==90 and len(tables['accuracy'])==240 and len(tables['paired_contrasts'])==216 and summary['primary']['lower']==summary['primary']['upper']==1 and summary['secondary_judge_sensitivity']['lower']==-1 and summary['matched_cross_model_effect_difference'][0]['lower']==0,'Synthetic full analysis mismatch')
    return dict(status='worldmemarena_statistical_analysis_self_test_passed',synthetic_logical_decisions=len(flat),synthetic_accuracy_rows=len(tables['accuracy']),synthetic_contrast_rows=len(tables['paired_contrasts']),exhaustive_coefficient_cases=625,cross_budget_cancellation=True,distinct_unknown_groups=True,bootstrap_aggregation=True,judge_agreement=True,manifest_tamper_rejected=True,model_calls=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','analyze']);a=ap.parse_args()
    if a.action=='self-test':print(json.dumps(self_test(),indent=2));return
    root=Path.cwd();out=root/OUT;req(not out.exists() and not (out.parent/'worldmemarena_statistical_analysis_v1.zip').exists(),'Preserve existing analysis directory/archive');self_test();args=load(root);summary,tables=analyze(*args);summary['script_sha256']=digest(__file__);summary['input_manifest_pins']={str(p):h for p,h in PINS.items()}
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        d=Path(td)/'analysis';d.mkdir();write(d/'summary.json',summary)
        for name,rows in tables.items():
            write(d/(name+'.json'),rows)
            with (d/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
                keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,keys);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
        write(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir()) if p.is_file()});req(not out.exists(),'Analysis exists');d.rename(out)
    z=out.parent/'worldmemarena_statistical_analysis_v1.zip';req(not z.exists(),'Preserve existing archive')
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):f.write(p,arcname=out.name+'/'+p.name)
    print(json.dumps(dict(summary,analysis_manifest_sha256=digest(out/'manifest.json'),archive=str(z),archive_sha256=digest(z)),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
