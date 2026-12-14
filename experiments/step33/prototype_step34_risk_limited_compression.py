#!/usr/bin/env python3
"""Cost-first memory allocation + finite-grid monotone risk-envelope core.
Development replay uses sealed support intervals and already scored QA groups only.
No inference, new QA values, held-out calibration, or authorization.
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, os, random, tempfile
from fractions import Fraction
from pathlib import Path

BASE=Path('results/step33')
PINS={
 'yanami_context_plan_v1':'590fec312bcb8bfb1f1489743ce6161b765fcee38946ce80453a657b04eae5a8',
 'yanami_development_support_packet_v1':'0db20ad689560dcf7a1e5d1f017afc037366a34e206fd20c29721f7e586a5176',
 'yanami_development_support_lock_v1':'a9d52d40542d1c3796473fde295de0f3506d4f215c36ad5abd4f24cb92a084bb',
 'yanami_development_acquisition_run_v1':'b39ca1e5d92a76f0eef2f493d51f879b5955bec1578eca5495f7a37ab8162306',
 'yanami_development_qa_protocol_v1':'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',
 'yanami_development_qa_run_v1':'06298b66006ed839185fc860c6456854e72344f62b178147e388089200871b62',
 'yanami_development_transfer_diagnostic_v1':'6c8b36effde624249b27cefbc07a3d168ca1e57c3f05366d8591f4055c99b119',
 'yanami_development_ceiling_review_analysis_v1':'5f3f25befd4b6ebc4a1a7cd184ab00fbf9fb74da64dfaec18f14b9226057fdb8',
}
OUT=BASE/'yanami_development_risk_compression_v1'
METHODS=('shared_atomic','atomic_control','structured')
LEVELS=('reference','tau_0','tau_025','tau_050','tau_075','all_D')
ZERO=dict(model_calls=0,network_downloads=0,calibration_qa_values_read=0,test_qa_values_read=0,calibration_authorized=False,predictor_frozen_for_calibration=False,method_frozen_for_calibration=False)

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def verify(d,pin):
    req(d.is_dir() and not d.is_symlink() and not any(p.is_symlink() for p in d.rglob('*')),'invalid directory '+str(d));m=read(d/'manifest.json');req(digest(d/'manifest.json')==pin,'manifest pin mismatch '+str(d));req(set(m)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}-{'manifest.json'},'manifest coverage mismatch '+str(d))
    for k,v in m.items():req(not Path(k).is_absolute() and '..' not in Path(k).parts and digest(d/k)==v,'member mismatch '+str(d/k))
def valid_iv(x):return isinstance(x,(list,tuple)) and tuple(x) in ((0,0),(1,1),(0,1))
def panel_ids(q,m):
    a=[f'A{i+1:02d}' for i in range(q)]
    return a+([f'C{i}' for i in range(1,5)] if m=='atomic_control' else [f'S{i}' for i in range(1,5)] if m=='structured' else [])
def cost(p,a):
    req(len(a)==p['q'] and set(a)<=set('DLM'),'bad allocation')
    return p['history_bytes']+sum(p['payload_bytes'][i]['LM'.index(v)] for i,v in enumerate(a) if v!='D')
def arms(p):
    return sorted(map(''.join,itertools.product('DLM',repeat=p['q'])),key=lambda a:(cost(p,a),a))

def robust_loss_num(a,b,ids,observed):
    """Positive part of exact worst support utility loss in independent box,
    weights w=(p+e_j)/2, p uniform. Denominator 2*len(ids). Self cancels.
    No monotone reward assumption. Unobserved cells remain [0,1]."""
    if a==b:return 0
    d=[observed.get((b,j),(0,1))[1]-observed.get((a,j),(0,1))[0] for j in ids]
    return max(0,sum(d)+len(d)*max(d))

def select(p,b,cap,ids,observed):
    req(len(ids)>0 and len(set(ids))==len(ids),'bad support panel');req(cost(p,b)<=cap,'infeasible reference')
    candidates=[(cost(p,a),robust_loss_num(a,b,ids,observed),a) for a in arms(p) if a==b or cost(p,a)<cost(p,b)]
    candidates.sort();den=2*len(ids);out=[(cost(p,b),0,b)]
    for k in range(5):
        # tau=k/4. The reference is always feasible. Equal-cost ties use
        # smaller worst support loss, then lexicographic arm. Integer exact.
        out.append(next(x for x in candidates if 4*x[1]<=k*den))
    req(out[-1][2]=='D'*p['q'] and all(out[i][0]>=out[i+1][0] for i in range(len(out)-1)),'compression monotonicity failed')
    return [dict(level=LEVELS[i],allocation=a,memory_bytes=c,support_loss_upper_num=r,support_loss_upper_den=den) for i,(c,r,a) in enumerate(out)]

def paired_loss(a,b,e,by):
    # Four QA group intervals; cancel repeated physical allocations exactly.
    lo=hi=0;missing=set();unknown=set()
    if a==b:return (0,0),missing,unknown
    for qi in range(4):
        x,y=(e,a,qi),(e,b,qi)
        for k in (x,y):
            if k not in by:missing.add(k)
            elif tuple(by[k])==(0,1):unknown.add(k)
        al,au=by.get(x,(0,1));bl,bu=by.get(y,(0,1));lo+=bl-au;hi+=bu-al
    return (lo,hi),missing,unknown  # integer quarters; positive = degradation

def envelope(row):
    req(len(row)==len(LEVELS) and row[0]==0 and all(type(x) is int and x in (0,1) for x in row),'bad failure row')
    return list(itertools.accumulate(row,max))
def calibrate(raw_rows,alpha=Fraction(1,10)):
    """Mathematical core only. For exchangeable component loss vectors from
    a fixed family, control marginal probability of ANY budget degradation.
    No conditional-confidence or realized-test-fraction guarantee."""
    req(isinstance(alpha,Fraction) and 0<alpha<1 and len(raw_rows)>0,'bad calibration input');r=[envelope(x) for x in raw_rows];n=len(r)
    # Reference fallback has known exact zero loss, independent of data.
    return max([0]+[k for k in range(1,len(LEVELS)) if Fraction(1+sum(x[k] for x in r),n+1)<=alpha])

def reconstruct(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');
    for d,p in PINS.items():verify(root/BASE/d,p)
    get=lambda d,f:read(root/BASE/d/f)
    binding=get('yanami_development_support_packet_v1','private_binding.json');req(len(binding)==20,'dev binding count')
    pmap={(p['scenario'],p['sample_id']):p for p in get('yanami_context_plan_v1','context_plans_private.json')}
    plans={x['episode_id']:pmap[x['scenario'],x['sample_id']] for x in binding};req(len(plans)==20 and sum(p['q'] for p in plans.values())==87,'dev plan coverage')
    for x in binding:
        p=plans[x['episode_id']];req(p['component_id']==x['component_id'] and p['q']==x['q'] and p['history_sha256']==x['history_sha256'],'plan identity mismatch')
    anns=get('yanami_development_support_lock_v1','annotations_private.json');ann={x['episode_id']:x['probes'] for x in anns};req(set(ann)==set(plans),'annotation scope')
    for e,p in plans.items():req({x['slot_id'] for x in ann[e]}==set(panel_ids(p['q'],'structured'))|set(panel_ids(p['q'],'atomic_control')) and all(x['status']=='accepted' for x in ann[e]),'annotation scope/status mismatch')
    obs=get('yanami_development_acquisition_run_v1','support_observations_private.json');req(len(obs)==1080,'observation count')
    tr={(e,m):{} for e in plans for m in METHODS};seen=set();seq=collections.Counter();arr={e:arms(p) for e,p in plans.items()};anchor_maps={e:{x['slot_id']:x['images'] for x in a} for e,a in ann.items()};logical=0
    for r in range(9):
        rows=get('yanami_development_acquisition_run_v1',f'rounds/{r:02d}.json');req(rows['round']==r,'round number')
        for row in rows['reservations']:
            e,m,cell,request=row['episode'],row['method'],row['cell'],row['request'];p=plans[e];ids=panel_ids(p['q'],m);a,j=request['allocation'],request['probe_id'];key=(e,m);seq[key]+=1
            req(request['sequence']==seq[key] and request['row'] in range(len(arr[e])) and arr[e][request['row']]==a and request['task'] in range(len(ids)) and ids[request['task']]==j and cell==sha(canon(['step33_development_support_v1','qwen3.5:27b',e,a,j])),'reservation identity mismatch')
            req((a,j) not in tr[key] and cell in obs and valid_iv(obs[cell]['interval']),'duplicate/missing observation');
            if r==0:
                s=seq[key]-1;expected_j=ids[s//3];deps=anchor_maps[e][expected_j];expected_a=''.join('DLM'[s%3] if i in deps else 'D' for i in range(p['q']));req(request['phase']=='anchor' and j==expected_j and a==expected_a,'anchor mismatch')
            else:req(request['phase']=='adaptive' and cost(p,a)<=max(p['budget_caps']),'adaptive mismatch')
            tr[key][a,j]=tuple(obs[cell]['interval']);seen.add(cell);logical+=1
    req(logical==1741 and seen==set(obs),'support observation coverage');req(all(3*len(panel_ids(plans[e]['q'],m))<=len(v)<=3*len(panel_ids(plans[e]['q'],m))+8 for (e,m),v in tr.items()),'trace count')
    dec=get('yanami_development_acquisition_run_v1','budget_decisions_private.json');req(len(dec)==720,'decision coverage')
    ref={(x['episode'],x['budget_index']):x for x in dec if x['policy']=='fixed_reference'};req(set(ref)=={(e,k) for e in plans for k in (1,2,3)},'reference coverage')
    for x in dec:
        e=x['episode'];r=ref[e,x['budget_index']];p=plans[e];req(x['reference']==r['allocation'] and x['budget']==r['budget']==p['budget_caps'][x['budget_index']-1] and x['memory_bytes']==cost(p,x['allocation']),'decision/cost mismatch')
        if x['policy'] in [m+'/gated' for m in METHODS]:req(x['logical_calls']==len(tr[e,x['policy'].split('/')[0]]),'trace cost mismatch')
    groups=get('yanami_development_qa_protocol_v1','generation_plan_private.json');results=get('yanami_development_qa_run_v1','group_results_private.json');req(len(groups)==len(results)==752,'QA group coverage');by={}
    for g in groups:
        e,a,i,k=g['episode'],g['allocation'],g['qa_index'],g['group'];req(e in plans and i in range(4) and k==sha(canon(['step33_development_DSU_v1',e,a,i])) and valid_iv(results[k]['interval']) and (e,a,i) not in by,'QA group identity mismatch');by[e,a,i]=tuple(results[k]['interval'])
    req(len(by)==752,'QA scope')
    return plans,tr,ref,by

def preview(plans,tr,ref,by):
    rows=[];missing_all=set();summary={}
    for m in METHODS:
        selected=[];ss={};missing_method=set()
        for e,p in sorted(plans.items()):
            for k,cap in enumerate(p['budget_caps'],1):
                b=ref[e,k]['allocation'];ids=panel_ids(p['q'],m)
                for x in select(p,b,cap,ids,tr[e,m]):
                    iv,miss,unk=paired_loss(x['allocation'],b,e,by);missing_all|=miss;missing_method|=miss
                    selected.append(dict(method=m,episode=e,budget_index=k,budget=cap,reference=b,reference_bytes=cost(p,b),logical_support_calls_if_deployed=0 if x['level'] in ('reference','all_D') else len(tr[e,m]),**x,qa_loss_quarter_interval=list(iv),missing_generation_groups=[list(z) for z in sorted(miss)],existing_unknown_groups=[list(z) for z in sorted(unk)]))
        for level_index,lev in enumerate(LEVELS):
            rs=[r for r in selected if r['level']==lev];n=len(rs);req(n==len(plans)*3,'level coverage');comps={e:[r for r in rs if r['episode']==e] for e in plans};miss={tuple(z) for r in rs for z in r['missing_generation_groups']}
            low=sum(any(r['qa_loss_quarter_interval'][0]>0 for r in rr) for rr in comps.values());up=sum(any(r['qa_loss_quarter_interval'][1]>0 for r in rr) for rr in comps.values())
            prefix={e:[r for r in selected if r['episode']==e and LEVELS.index(r['level'])<=level_index] for e in plans};plow=sum(any(r['qa_loss_quarter_interval'][0]>0 for r in rr) for rr in prefix.values());pup=sum(any(r['qa_loss_quarter_interval'][1]>0 for r in rr) for rr in prefix.values());pmiss={tuple(z) for rr in prefix.values() for r in rr for z in r['missing_generation_groups']}
            ss[lev]=dict(prefix_envelope_loss_count_bounds=[plow,pup],prefix_distinct_missing_generation_groups=len(pmiss),mean_memory_bytes=sum(r['memory_bytes'] for r in rs)/n,relative_memory_saving=1-sum(r['memory_bytes'] for r in rs)/sum(r['reference_bytes'] for r in rs),nonreference_decisions=sum(r['allocation']!=r['reference'] for r in rs),mean_logical_support_calls=sum(r['logical_support_calls_if_deployed'] for r in rs)/n,comparisons_without_missing_generation=sum(not r['missing_generation_groups'] for r in rs),distinct_missing_generation_groups=len(miss),component_any_budget_loss_count_bounds=[low,up])
        summary[m]=dict(levels=ss,distinct_missing_generation_groups=len(missing_method));rows+=selected
    return rows,summary,sorted(missing_all)

def self_test():
    p=dict(q=2,history_bytes=10,payload_bytes=[[2,6],[3,8]],budget_caps=[12,15,19]);ids=['A01','A02'];o={('LD','A01'):(1,1),('LD','A02'):(0,1),('DD','A01'):(0,0),('DD','A02'):(1,1)}
    x=select(p,'LD',12,ids,o);req(x[0]['allocation']=='LD' and x[-1]['allocation']=='DD','endpoint selection');req(robust_loss_num('LD','LD',ids,o)==0 and robust_loss_num('DD','LD',ids,o)==3,'exact loss bound')
    # Independent exhaustive vertex/cell check of exact support-loss expression.
    rng=random.Random(20261214);cases=0
    for m in range(1,5):
        js=list(range(m))
        for _ in range(80):
            v={(a,j):rng.choice([(0,0),(1,1),(0,1)]) for a in ('a','b') for j in js};d=[v['b',j][1]-v['a',j][0] for j in js]
            expected=max([Fraction(0)]+[sum(Fraction(d[k],2*m) for k in js)+Fraction(d[j],2) for j in js]);req(Fraction(robust_loss_num('a','b',js,v),2*m)==expected,'robust vertex mismatch');cases+=1
    req(paired_loss('a','a','e',{})==((0,0),set(),set()),'unknown self cancellation');req(paired_loss('a','b','e',{})[0]==(-4,4),'missing QA bound')
    z=[0]*6;one=[0,0,1,0,0,0];req(envelope(one)==[0,0,1,1,1,1],'nonmonotone loss envelope');req(calibrate([z]*37+[one]*3)==5 and calibrate([z]*36+[one]*4)==1,'40-component correction');req(calibrate([z]*4)==0,'small sample fallback')
    # Exact finite-population leave-one-out inequality; random loss vectors
    # include arbitrary nonmonotone outcomes. Each held-out index equally likely.
    loo=0
    for n in (2,4,9,10,19,40):
        for alpha in (Fraction(1,10),Fraction(1,5),Fraction(1,2)):
            for _ in range(80):
                tab=[[0]+[rng.randrange(2) for _ in range(5)] for __ in range(n+1)];s=sum(envelope(row)[calibrate(tab[:i]+tab[i+1:],alpha)] for i,row in enumerate(tab));req(Fraction(s,n+1)<=alpha,'LOO risk inequality');loo+=1
    big=dict(q=8,history_bytes=100,payload_bytes=[[i+2,3*i+20] for i in range(8)],budget_caps=[120,150,300]);bigarms=arms(big);req(len(bigarms)==6561,'large arm enumeration');xx=select(big,'L'*8,300,list(range(12)),{});req(xx[-1]['allocation']=='D'*8,'large arm selection')
    # Preview fixture: no inference or held-out data.
    ps={'e':p};ts={('e',m):{} for m in METHODS};rs={('e',k):{'allocation':'DD'} for k in (1,2,3)};out,ss,missing=preview(ps,ts,rs,{});req(len(out)==54 and not missing and ss['structured']['levels']['reference']['component_any_budget_loss_count_bounds']==[0,0],'preview fixture')
    print(json.dumps(dict(status='step34_risk_compression_self_test_passed',support_vertex_cases=cases,finite_population_LOO_cases=loo,large_arm_pool=6561,monotone_cost=True,nonmonotone_loss_envelope=True,missing_qa_conservative=True,reference_fallback=True,forty_component_max_failure_count=3,**ZERO),indent=2))

def run(root):
    dest=root/OUT;req(not dest.exists(),'preserve existing preview');plans,tr,ref,by=reconstruct(root);rows,stats,missing=preview(plans,tr,ref,by)
    s=dict(status='step34_development_risk_compression_preview_complete_method_review_pending',development_components=20,policy_rows=len(rows),levels=list(LEVELS),primary_scoring='Original sealed Mistral scores; not extrapolated blind review. Missing generation groups treated unknown, not observed failures.',risk_event='Any strict mean QA loss vs feasible fixed reference across three budgets; epsilon=0; candidate proposal independent of QA.',proposed_alpha=0.1,primary_family_not_frozen='structured; atomic control and shared atomic matched variants also previewed',families=stats,distinct_missing_generation_groups_all_families=len(missing),additional_generation_authorized=0,additional_judge_authorized=0,calibration_executed=False,script_sha256=digest(Path(__file__)),source_manifests=PINS,**ZERO)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        d=Path(temp)/'out';d.mkdir()
        for name,val in [('summary.json',s),('candidate_decisions_private.json',rows),('missing_generation_groups_private.json',[list(z) for z in missing])]: (d/name).write_bytes(canon(val))
        (d/'manifest.json').write_bytes(canon({p.name:digest(p) for p in sorted(d.iterdir())}));pin=digest(d/'manifest.json');d.rename(dest)
    print(json.dumps(s|{'preview_manifest_sha256':pin},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','preview']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args()
    if a.action=='self-test':self_test()
    else:run(a.root.resolve())
