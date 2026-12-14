#!/usr/bin/env python3
"""Step32B: post-result transfer diagnosis on sealed Step31/32A observations.
No new generation, scoring, policy selection, or changes to original endpoints.
Support gaps use only cells observed by the reference-directed trace itself.
"""
from __future__ import annotations
import argparse, collections as C, hashlib, importlib.util, json, math, os, re, sys, tempfile, zipfile
from pathlib import Path

ALIAS_SCRIPT='experiments/step32/audit_step32_image_alias_mapping.py'
ALIAS_PIN='d0daefcf2936b8aea445b73c518144d3c7d7423b2b8e239c93db3bfcb6c74037'
ALIAS_OUT=Path('results/step32/worldmemarena_image_alias_audit_v1')
PUBLIC_PINS={'accuracy.json':'e13a4652196e8cdeec5e02658d867989016e3227c3c1f334f007245de52c0fae','certificate_transfer.json':'2e7d64b0d00bc210139786d60f98908a30608f9d40f606bb021657d82a5e1e43','paired_contrasts.json':'94b0fdea4f3493caf8814f1fc5dfc6fcc8b4e6e9c5b63ba7d5c7a1959c59cbff','summary.json':'d09357b5a910870d07b65fc368de9c0b08bf3da004df818ce1cf097cc29668d9'}
ACQ_LOCK=Path('results/step31/worldmemarena_support_acquisition_protocol_v1')
ACQ_LOCK_PIN='7f97ef2414d2e508e01c040244d665f71736ca76497394f9be250020671061b2'
OUT=Path('results/step32/worldmemarena_transfer_failure_analysis_v1')
JUDGES=('primary','second','deepseek')
MODELS=('qwen3.5:27b','gemma4:12b')
ALIAS_RE=re.compile(r'(?<![A-Za-z0-9_])I[0-9]+(?![A-Za-z0-9_])')
UNKNOWN=(0,1)
POL='reference_directed/gated'
FIX='fixed_reference'
SINGLE='singleton_robust'
TOL=1e-10

def req(c,m):
    if not c: raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):Path(p).write_bytes(canon(x)+b'\n')
def cell(t,e,a,j):return sha(canon([t,e,a,j]))
def interval(v):
    req(tuple(v) in ((0,0),(1,1),UNKNOWN),'Invalid binary reward interval');return tuple(v)
def bounds(coeff,values):
    lo=hi=0
    for k,c in coeff.items():
        l,u=interval(values[k]);lo+=c*(l if c>=0 else u);hi+=c*(u if c>=0 else l)
    return lo,hi

def trace_cells(rounds,obs):
    """Use exactly common anchors and reference-directed paid reservations."""
    trace=C.defaultdict(set);all_seen=set();logical=0
    for rnd,rows in enumerate(rounds):
        for r in rows:
            t,e,m=r['model'],r['episode'],r['method'];x=r['request'];k=r['cell']
            req(k==cell(t,e,x['allocation'],x['task']) and k in obs,'Support reservation linkage')
            req((m=='common')==(rnd==0),'Wrong common anchor phase')
            all_seen.add(k)
            if m in ('common','reference_directed'):
                req(k not in trace[t,e],'Duplicate paid trace cell')
                trace[t,e].add(k);logical+=1
    req(all_seen==set(obs),'Support observation coverage')
    return trace,logical

def support_comparison(t,e,a,b,q,trace,obs,rho=.5):
    """Arm-level reward differences, not relative robust regret.
    Separate directly observed values from unobserved [0,1]. For a==b,
    identical support-cell variables cancel even if unobserved.
    """
    req(len(a)==len(b)==q and q>0 and set(a+b)<=set('DLM'),'Invalid allocation')
    lows=[];ups=[];known_a=known_b=known_pairs=0
    for j in range(q):
        ka,kb=cell(t,e,a,j),cell(t,e,b,j)
        va=interval(obs[ka]['interval']) if ka in trace else UNKNOWN
        vb=interval(obs[kb]['interval']) if kb in trace else UNKNOWN
        known_a+=va[0]==va[1];known_b+=vb[0]==vb[1];known_pairs+=va[0]==va[1] and vb[0]==vb[1]
        l,u=(0,0) if ka==kb else (va[0]-vb[1],va[1]-vb[0]);lows.append(l);ups.append(u)
    ml,mu=sum(lows)/q,sum(ups)/q
    # Original task distribution set (1-rho)*uniform + rho*simplex.
    # This is the interval for an arbitrary mixture's paired reward gap,
    # not the certificate's difference of two worst-case regrets.
    return dict(q=q,known_candidate_targets=known_a,known_reference_targets=known_b,known_paired_targets=known_pairs,mean_support_lower=ml,mean_support_upper=mu,all_mixture_gap_lower=(1-rho)*ml+rho*min(lows),all_mixture_gap_upper=(1-rho)*mu+rho*max(ups),task_gap_lower=lows,task_gap_upper=ups)

def sign(l,u):
    if l>TOL:return 'strict_positive'
    if u<-TOL:return 'strict_negative'
    if abs(l)<=TOL and abs(u)<=TOL:return 'exact_zero'
    if l>=-TOL:return 'nonnegative_including_zero'
    if u<=TOL:return 'nonpositive_including_zero'
    return 'sign_unresolved'

def edits(a,b):
    req(len(a)==len(b),'Arm length mismatch');rank={'D':0,'L':1,'M':2};ds=[rank[x]-rank[y] for x,y in zip(a,b)]
    return dict(upgraded=sum(x>0 for x in ds),downgraded=sum(x<0 for x in ds),unchanged=sum(x==0 for x in ds),more_dropped=a.count('D')-b.count('D'),more_medium=a.count('M')-b.count('M'),pattern='mixed' if min(ds)<0<max(ds) else 'upgrade_only' if max(ds)>0 else 'downgrade_only' if min(ds)<0 else 'same')

def unanimity(iv):
    return {k: list(iv[JUDGES[0]][k]) if all(iv[j][k]==iv[JUDGES[0]][k] for j in JUDGES) else [0,1] for k in iv[JUDGES[0]]}

def pair_summary(rows,values):
    co=C.Counter();wins=losses=ties=unknown=0
    for r in rows:
        a,b=r['candidate_group'],r['baseline_group'];co[a]+=1;co[b]-=1
        va,vb=interval(values[a]),interval(values[b])
        if a==b or (va==vb and va[0]==va[1]):ties+=1
        elif va==(1,1) and vb==(0,0):wins+=1
        elif va==(0,0) and vb==(1,1):losses+=1
        else:unknown+=1
    lo,hi=bounds(co,values);n=len(rows)
    return dict(n=n,components=len({r['episode'] for r in rows}),lower=lo/n if n else None,upper=hi/n if n else None,wins=wins,losses=losses,ties=ties,unresolved_pairs=unknown,nonzero_unknown_groups=sum(c!=0 and interval(values[k])==UNKNOWN for k,c in co.items()))

def stratify(rows,fields,iv):
    out=[]
    for field in fields:
        buckets=C.defaultdict(list)
        for r in rows:buckets[r[field]].append(r)
        for val,subset in sorted(buckets.items(),key=lambda x:str(x[0])):
            for judge,values in iv.items():out.append(dict(stratum=field,value=val,judge=judge,**pair_summary(subset,values)))
    return out

def diagnostic(ep,res,table,iv,flat,gen,obs,trace):
    """All comparisons are post-result descriptions. Never choose a policy."""
    req(set(iv)==set(JUDGES),'Unexpected judge set')
    vals={**iv,'unanimous_or_unknown':unanimity(iv)}
    mentions={k:bool(ALIAS_RE.search(v[1]['candidate_answer'])) if v[1]['scoreable'] else False for k,v in gen.items()}
    scoreable={k:v[1]['scoreable'] for k,v in gen.items()}
    lookup={(d['model'],d['episode'],d['budget_index'],d['policy']):d for d in flat}
    all_pairs=[];cert=[]
    for d in flat:
        if d['policy']!=POL:continue
        t,e,b=d['model'],d['episode'],d['budget_index'];a=d['allocation'];g=d['group_id'];q=ep[e]['unique_images'];is_cert=d['certified'] is True and a!=d['reference']
        for base in (FIX,SINGLE):
            other=lookup[t,e,b,base];h=other['group_id'];req(g==table[t,e,b,POL] and h==table[t,e,b,base],'Policy group mismatch')
            alias_status='unscoreable_side' if not(scoreable[g] and scoreable[h]) else 'alias_mentioned' if mentions[g] or mentions[h] else 'neither_mentions_alias'
            r=dict(model=t,episode=e,budget=b,task=ep[e]['task'],baseline=base,candidate_group=g,baseline_group=h,alias_status=alias_status,gate_state='certified_nonreference' if is_cert else 'reference_fallback',same_allocation=g==h)
            all_pairs.append(r)
            if base!=FIX or not is_cert:continue
            req(other['allocation']==d['reference'] and d['signed_bound']<=-1e-8,'Certificate reference mismatch')
            r={**r,**support_comparison(t,e,a,other['allocation'],q,trace[t,e],obs),**edits(a,other['allocation']), 'certificate_margin':-d['signed_bound'],'memory_delta_bytes':d['memory_bytes']-other['memory_bytes']}
            r['mean_support_sign']=sign(r['mean_support_lower'],r['mean_support_upper']);r['all_mixture_gap_sign']=sign(r['all_mixture_gap_lower'],r['all_mixture_gap_upper'])
            r['certificate_margin_band']='(0,0.1]' if r['certificate_margin']<=.1+TOL else '(0.1,0.25]' if r['certificate_margin']<=.25+TOL else '(0.25,1]'
            cert.append(r)
    all_rows=[];cert_rows=[];coverage=[]
    for t in sorted({r['model'] for r in all_pairs}):
        for base in (FIX,SINGLE):
            rs=[r for r in all_pairs if r['model']==t and r['baseline']==base]
            for judge,v in vals.items():all_rows.append(dict(model=t,baseline=base,stratum='all',value='all',judge=judge,**pair_summary(rs,v)))
            all_rows.extend(dict(model=t,baseline=base,**r) for r in stratify(rs,('task','budget','alias_status','gate_state'),vals))
        rs=[r for r in cert if r['model']==t]
        for judge,v in vals.items():cert_rows.append(dict(model=t,stratum='all',value='all',judge=judge,**pair_summary(rs,v)))
        cert_rows.extend(dict(model=t,**r) for r in stratify(rs,('task','budget','alias_status','pattern','mean_support_sign','all_mixture_gap_sign','certificate_margin_band'),vals))
        n=len(rs);avg=lambda k:sum(r[k] for r in rs)/n if n else None
        coverage.append(dict(model=t,certified_decisions=n,distinct_components=len({r['episode'] for r in rs}),candidate_target_slots=sum(r['q'] for r in rs),candidate_resolved_targets=sum(r['known_candidate_targets'] for r in rs),reference_resolved_targets=sum(r['known_reference_targets'] for r in rs),paired_resolved_targets=sum(r['known_paired_targets'] for r in rs),mean_support_sign_counts=dict(C.Counter(r['mean_support_sign'] for r in rs)),all_mixture_gap_sign_counts=dict(C.Counter(r['all_mixture_gap_sign'] for r in rs)),allocation_edit_patterns=dict(C.Counter(r['pattern'] for r in rs)),mean_certificate_margin=avg('certificate_margin'),mean_memory_delta_bytes=avg('memory_delta_bytes'),mean_support_gap_lower=avg('mean_support_lower'),mean_support_gap_upper=avg('mean_support_upper')))
    return dict(all_policy_pairs=all_rows,certificate_strata=cert_rows,support_coverage=coverage),cert

def analyze(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');out=root/OUT;archive=out.with_name(out.name+'_aggregate.zip');req(not out.exists() and not archive.exists(),'Preserve existing analysis')
    p=root/ALIAS_SCRIPT;req(digest(p)==ALIAS_PIN,'Alias audit script changed');sp=importlib.util.spec_from_file_location('step32b_alias',p);m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
    for f,h in PUBLIC_PINS.items():req(digest(root/ALIAS_OUT/f)==h,'Aggregate pin differs '+f)
    b,a,q,data,bs,binding,labels,reasons=m.load_blind(root)
    ep,res,table,iv,flat,gen,jrec,audit=data
    a.verify(root/ACQ_LOCK,ACQ_LOCK_PIN)
    protocol=read(root/ACQ_LOCK/'protocol.json');req(protocol['rho']==.5 and protocol['budget_weights']==[1/3]*3,'Support objective differs')
    gm=binding['group_to_review_id'];deep={k:labels[gm[k]] if k in gm else 'uncertain' for k in res};req(deep==read(root/m.REVIEW/'generation_group_labels_private.json'),'DeepSeek group labels differ');iv={**iv,'deepseek':{k:a.IV[v] for k,v in deep.items()}}
    obs=read(root/a.SUPPORT/'support_observations_private.json');rounds=[read(root/a.SUPPORT/'rounds'/f'{i:02d}.json')['reservations'] for i in range(9)]
    trace,logical=trace_cells(rounds,obs);req(len(trace)==72 and len(obs)==1940 and logical==801+576,'Reference-directed trace count differs')
    for (t,e),ks in trace.items():req(len(ks)==3*ep[e]['unique_images']+8,'Reference-directed paid cap differs')
    ag,private=diagnostic(ep,res,table,iv,flat,gen,obs,trace)
    req(C.Counter(r['model'] for r in private)=={MODELS[0]:45,MODELS[1]:7},'Certified coverage differs')
    # Reconcile the original all-budget certificate and all-policy endpoints
    # with the independently uploaded Step32A aggregate, not a new verdict.
    old=read(root/ALIAS_OUT/'certificate_transfer.json');oldpairs=read(root/ALIAS_OUT/'paired_contrasts.json')
    for r in ag['certificate_strata']:
        if r['stratum']!='all' or r['judge'] not in JUDGES:continue
        x=next(x for x in old if x['scenario']=='original' and x['scope']=='all_locked' and x['budget']=='all' and x['state']=='certified_nonreference' and x['model']==r['model'] and x['judge']==r['judge']);req((x['n'],x['lower'],x['upper'])==(r['n'],r['lower'],r['upper']),'Certificate endpoint changed')
    for r in ag['all_policy_pairs']:
        if r['stratum']!='all' or r['judge'] not in JUDGES:continue
        x=next(x for x in oldpairs if x['scenario']=='original' and x['scope']=='all_locked' and x['budget']=='all' and x['baseline']==r['baseline'] and x['model']==r['model'] and x['judge']==r['judge']);req((x['lower'],x['upper'])==(r['lower'],r['upper']),'Original endpoint changed')
    summary=dict(status='worldmemarena_transfer_failure_analysis_complete',script_sha256=digest(__file__),post_result_descriptive=True,original_primary_unchanged=True,reference_directed_paid_cells=logical,unique_support_cells=1940,certified_nonreference_decisions=52,support_coverage=ag['support_coverage'],certified_all=[r for r in ag['certificate_strata'] if r['stratum']=='all'],certified_by_task=[r for r in ag['certificate_strata'] if r['stratum']=='task'],certified_by_alias_mention=[r for r in ag['certificate_strata'] if r['stratum']=='alias_status'],model_calls=0,qa_source_fields_accessed=0,network_downloads=0,context_truncation_certified=False,limitations=['Post-result descriptive strata, not causal estimates or confirmatory inference; repeated budgets are not independent samples.','Support gaps use only each reference-directed trace’s paid cells; unobserved and unresolved values stay [0,1]. These are reward-gap bounds, not a recomputation of the robust regret certificate.','An alias mention is a textual marker, not proof of an identity error. No image-grounded review or new label.','Unanimous-or-unknown is an additional conservative sensitivity, not a combined judge or human gold; unanimous labels may still be wrong.','No transfer-error distribution or new algorithm is fitted on this test cohort.','Per-decision marginal support intervals may share cells; their averaged endpoints are descriptive and not asserted sharp across decisions.'])
    public={'summary.json':summary,**{k+'.json':v for k,v in ag.items()}}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'analysis';d.mkdir(mode=0o700)
        for f,v in public.items():write(d/f,v)
        write(d/'certified_pairs_private.json',private)
        b.manifest(d)
        zz=Path(tmp)/'aggregate.zip'
        with zipfile.ZipFile(zz,'w',zipfile.ZIP_DEFLATED) as z:
            for name in sorted(public):z.write(d/name,name)
            z.writestr('aggregate_manifest.json',canon({name:digest(d/name) for name in sorted(public)})+b'\n')
        req(not out.exists() and not archive.exists(),'Output exists');d.rename(out);zz.rename(archive)
    return dict(summary,analysis_manifest_sha256=digest(out/'manifest.json'),archive=str(archive),archive_sha256=digest(archive))

def self_test():
    t,e='m','e';a,b='ML','LM';obs={cell(t,e,a,0):{'interval':[1,1]},cell(t,e,b,0):{'interval':[0,0]},cell(t,e,a,1):{'interval':[0,0]},cell(t,e,b,1):{'interval':[1,1]}}
    v=support_comparison(t,e,a,b,2,set(obs),obs);assert v['mean_support_lower']==v['mean_support_upper']==0 and v['all_mixture_gap_lower']==-.5 and v['all_mixture_gap_upper']==.5
    # Other trace's observation must not tighten our trace's bounds.
    v=support_comparison(t,e,a,b,2,{cell(t,e,a,0),cell(t,e,b,0)},obs);assert (v['mean_support_lower'],v['mean_support_upper'])==(0,1) and v['known_paired_targets']==1
    v=support_comparison(t,e,a,a,2,set(),obs);assert v['mean_support_lower']==v['mean_support_upper']==0
    assert edits('MDL','LMD')['pattern']=='mixed'
    iv={'primary':{'x':[1,1],'y':[0,0]},'second':{'x':[1,1],'y':[1,1]},'deepseek':{'x':[1,1],'y':[0,1]}}
    assert unanimity(iv)=={'x':[1,1],'y':[0,1]}
    rows=[dict(candidate_group='x',baseline_group='y',episode='e'),dict(candidate_group='y',baseline_group='x',episode='e')];assert pair_summary(rows,unanimity(iv))['lower']==pair_summary(rows,unanimity(iv))['upper']==0
    rs=[dict(model=t,episode=e,method='common',cell=cell(t,e,a,0),request=dict(allocation=a,task=0)),dict(model=t,episode=e,method='common',cell=cell(t,e,b,0),request=dict(allocation=b,task=0))]
    rt=[dict(model=t,episode=e,method='reference_directed',cell=cell(t,e,a,1),request=dict(allocation=a,task=1)),dict(model=t,episode=e,method='exploration_only',cell=cell(t,e,b,1),request=dict(allocation=b,task=1))]
    trace,n=trace_cells([rs,rt],obs);assert n==3 and cell(t,e,b,1) not in trace[t,e]
    try:trace_cells([rs,rt+rt],obs);raise AssertionError('duplicate accepted')
    except ValueError:pass
    # End-to-end synthetic diagnostic, one certified and one fallback.
    ep={e:dict(task='VS',unique_images=2)};res={};flat=[];table={};gen={};ivs={j:{} for j in JUDGES}
    for i,arm in enumerate((a,b)):
        g=str(i);gen[g]=({},dict(scoreable=True,candidate_answer='I1' if i==0 else 'text'));res[g]={}
        for j in JUDGES:ivs[j][g]=[1-i,1-i]
    for budget in (1,2):
        for policy in (POL,FIX,SINGLE):
            chosen=a if budget==1 and policy==POL else b;g='0' if chosen==a else '1';d=dict(model=t,episode=e,budget_index=budget,policy=policy,allocation=chosen,reference=b,group_id=g,certified=chosen==a,signed_bound=-.2 if chosen==a else 0,memory_bytes=10);flat.append(d);table[t,e,budget,policy]=g
    ag,private=diagnostic(ep,res,table,ivs,flat,gen,obs,trace);assert len(private)==1 and private[0]['pattern']=='mixed';assert any(r['stratum']=='all' and r['judge']=='primary' and r['lower']==1 for r in ag['certificate_strata'])
    return dict(status='worldmemarena_transfer_failure_self_test_passed',support_gap_interval=True,trace_isolation=True,same_cell_cancellation=True,allocation_edit_classification=True,unanimity_sensitivity=True,paired_unknown_cancellation=True,duplicate_trace_rejected=True,synthetic_diagnostic=True,model_calls=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['self-test','analyze']);args=p.parse_args();out=self_test() if args.action=='self-test' else analyze(Path.cwd());print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
