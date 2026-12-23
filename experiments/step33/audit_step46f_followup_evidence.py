#!/usr/bin/env python3
"""Step46F: independent arithmetic and aggregate-only evidence package.

Consumes sealed Step45/46 artifacts; no imported experiment code, request
generation, source QA, model, judge, new sketch writing, or policy changes.
The audit is not an independent experimental replication. Run at BAMO root.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
from tempfile import TemporaryDirectory
import zipfile

BASE=Path('results/step33')
OUT=BASE/'yanami_step46f_followup_evidence_v1'
ARCHIVE=BASE/'yanami_step46f_followup_evidence_v1_aggregate.zip'
PINS={
'yanami_step45a_onepass_prospective_design_v1':'97f51ac6407215447e88dafbb4e47ab3660ffd9978f197320910d10b5041ac5a',
'yanami_step45b_onepass_sketch_write_lock_v1':'d98144cb9b6d06eb3d61a8a5df5a99ee19b81a624cc3856e8623ccd99fe4bc09',
'yanami_step45b_onepass_sketch_write_run_v1':'39d6d3be1e4ea492a2db4ec86d28ad60b4e70f5960e39e7cd86742cd5ad78ba6',
'yanami_step46b_reauthored_decision_v1':'a6065c036b3ec7b4a7f264c148d2092e5d5d10ba2c7fad0257d292a73787d1a4',
'yanami_step46c_onepass_route_lock_v1':'6c98a5c58b6236e7c239844c987d18ac1dd9f1f882d133321007c6438fd137f6',
'yanami_step46d_onepass_endpoints_run_v1':'a7cbe6feb25736e6eb87a69b088bb08eca80ff7c98cf979330bbb83ed0f7345a',
'yanami_step46e_onepass_followup_analysis_v1':'0b6341947f4849fedf5f6077c608b1a5071738f3c88ecc50cdb79b1526338581'}
SCRIPTS={
'prepare_step45a_onepass_prospective_design.py':'cd920fbbf11f5eaf3081fcdca3c6d77dad8f0269988134c99fc83c876031e657',
'run_step45b_onepass_sketch_write.py':'b48e62bbe7249c7b374cab55d27cf39fda9b0f3a7af3b9a0b7e13c44c0954cb8',
'review_step46b_reauthored_panel.py':'19d7ecda71f42d70363120c797a00b53e64180779b6b073aab4fa713cfcf6721',
'prepare_step46c_onepass_route_lock.py':'e83c511edd41fcf648930fa04df95ca2502926324ea576282af836e454e45740',
'run_step46d_onepass_endpoints.py':'2a32e2b961494389e081a6a00817e5da0ee63f1e03cfedab668670b04cd319ec',
'analyze_step46e_onepass_followup.py':'60d6dc6656bd6c33f8756c6f4a6013a5626d8e7b2d529e3519fb793fec598460'}
ANALYSIS_PIN=PINS['yanami_step46e_onepass_followup_analysis_v1']
TAG='qwen3.5:27b'
DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
METRICS=('attempts','serialized_body_bytes','image_payload_bytes','prompt_eval_count_reported',
         'eval_count_reported','cached_count_reported','server_total_duration_ns','receipt_wall_seconds')
HORIZONS=(1,2,5,10,20,25,35,50,100)

def need(ok,msg):
    if not ok:raise ValueError(msg)
def enc(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def hash_ok(v):return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def own():return sha(Path(__file__).read_bytes())
def parse(b):
    def obj(pairs):
        d={}
        for k,v in pairs:
            need(k not in d,'Duplicate JSON key');d[k]=v
        return d
    def reject(v):raise ValueError('Nonfinite JSON: '+v)
    return json.loads(b,object_pairs_hook=obj,parse_constant=reject)
def checked(p,pin):
    need(p.is_file() and not p.is_symlink(),'Missing or unsafe member: '+str(p))
    b=p.read_bytes();need(sha(b)==pin,'SHA256 mismatch: '+str(p));return b
def tree(d,pin):
    need(d.is_dir() and not d.is_symlink(),'Missing or unsafe directory: '+str(d))
    tab=parse(checked(d/'manifest.json',pin))
    need(isinstance(tab,dict) and bool(tab) and 'manifest.json' not in tab,'Manifest shape')
    for k,v in tab.items():
        p=PurePosixPath(k)
        need(str(p)==k and not p.is_absolute() and '..' not in p.parts and k!='.' and hash_ok(v),'Safe manifest paths')
    actual=set()
    for p in d.rglob('*'):
        need(not p.is_symlink(),'Symlink in sealed tree')
        if p.is_file():actual.add(p.relative_to(d).as_posix())
        else:need(p.is_dir(),'Unsafe tree entry')
    need(actual==set(tab)|{'manifest.json'},'Sealed member coverage: '+d.name)
    return {k:checked(d/k,v) for k,v in tab.items()}
def get(x,k):return parse(x[k])
def close(a,b,why):
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        need(len(a)==len(b),why);[close(x,y,why) for x,y in zip(a,b)];return
    if type(a) in (int,float) and type(b) in (int,float):
        need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),why+f': {a} != {b}')
    else:need(a==b,why)
def receipt(files,folder,key,req):
    intent=get(files,f'{folder}/intents/{key}.json')
    rec=get(files,f'{folder}/receipts/{key}.json')
    need(intent==rec['intent']==dict(cell=key,model=TAG,digest=DIGEST,request_sha256=req),'Receipt identity')
    z=rec['result'];t=z['telemetry'];v=z['candidate_answer']
    need(z['scoreable'] is True and z['status']=='generated' and z['operational_compatible'] is True and
         t['operational_compatible'] is True and all(t['checks'].values()) and t['done_reason']=='stop'
         and t['reported_model']==dict(digest=DIGEST,context_length=32768,identity_matches=True)
         and isinstance(v,str) and t['output_sha256']==sha(v.encode()) and t['output_bytes']==len(v.encode())
         and hash_ok(z['response_sha256']) and type(z['wall_seconds']) in (int,float) and z['wall_seconds']>=0,
         'Scoreable receipt telemetry')
    return z
def exact_score(z,key):
    need(key in ('A','B') and z['scoreable'] is True,'Actual known-score panel only')
    v=z['candidate_answer'].strip()
    need(v in ('A','B','UNKNOWN'),'Actual exact score output only')
    return int(v==key), 'correct' if v==key else 'abstain' if v=='UNKNOWN' else 'wrong'
def metric(z,body,image):
    t=z['telemetry']
    a=dict(attempts=1,serialized_body_bytes=body,image_payload_bytes=image,
           prompt_eval_count_reported=t.get('prompt_eval_count'),eval_count_reported=t.get('eval_count'),
           cached_count_reported=t.get('prompt_eval_cached_count'),server_total_duration_ns=t.get('total_duration_ns'),
           receipt_wall_seconds=z['wall_seconds'])
    need(type(body) is int and type(image) is int and body>=image>=0,'Exact bytes')
    need(all(v is None or (type(v) in (int,float) and math.isfinite(v) and v>=0) for v in a.values()),'Metric values')
    return a
def total(a,k):
    v=[x[k] for x in a]
    if None in v:return None
    return math.fsum(v) if k=='receipt_wall_seconds' else sum(v)
def joins(lock,run):
    routes=get(lock,'routes_private.json');job=get(lock,'jobs_private.json')
    keys=get(lock,'answer_keys_private.json');schedule=get(lock,'physical_schedule_private.json')
    saved=get(run,'scores_private.json')
    auth=get(run,'authorization.json')
    need(auth['authorized_generation_attempt_slots']==592 and auth['authorized_judge_calls']==0
         and auth['script_sha256']==SCRIPTS['run_step46d_onepass_endpoints.py']
         and auth['route_lock_manifest_sha256']==PINS['yanami_step46c_onepass_route_lock_v1'],'Endpoint authorization')
    need(len(routes)==298 and len(job)==len(schedule)==len(saved)==592,'Exact endpoint counts')
    byid={j['logical_id']:j for j in job};bysha={p['request_sha256']:p for p in schedule}
    need(len(byid)==len(bysha)==592 and set(byid)==set(saved),'Unique endpoint identities')
    need(set(run)=={'authorization.json','summary.json','scores_private.json'}|
        {f'generation/{a}/{k}.json' for k in bysha for a in ('intents','receipts')},'Endpoint journal coverage')
    known={};tele={}
    for j in job:
        k=j['request_sha256'];lid=j['logical_id'];p=bysha[k]
        need(p['logical_ids']==[lid] and p['query_id']==j['query_id'] and j['memory_bytes']<=j['budget_caps'][2]
             and all(p[f]==j[f] for f in ('serialized_body_bytes','prompt_bytes','image_bytes','attachment_hashes'))
             and 'expected' not in j,'Exact schedule, request and cap joins')
        z=receipt(run,'generation',k,k);v,status=exact_score(z,keys[j['query_id']])
        want=dict(j,status=status,answer=z['candidate_answer'].strip(),interval=[v,v],explicit_unknown=status=='abstain')
        need(saved[lid]==want,'Exact endpoint score replay')
        known[lid]=(v,status);tele[lid]=metric(z,j['serialized_body_bytes'],j['image_bytes'])
    rows=[];seen=set()
    for r in sorted(routes,key=lambda x:(x['episode'],x['question_role'])):
        q=r['query_id'];ep=r['endpoints'];a=r['candidate'];d=r['direct']
        need(a in ep and d in ep and q==r['episode']+'/'+r['question_role'],'Route join')
        if r['movable']:
            need(set(ep)=={'S','M'} and d=='M' and a==('S' if r['feature']['exclusive_full_support'] else 'M')
                and r['S_feasible'] and r['M_feasible'],'Frozen exclusive support route')
        else:
            need(a==d and set(ep)=={d} and d==('M' if r['M_feasible'] else r['base']),'Frozen fallback route')
        vals={};cost={};sts={};mt={}
        for arm,e in ep.items():
            lid=e['logical_id'];j=byid[lid]
            need(lid not in seen and j['query_id']==q and j['arm']==arm and j['scenario']==r['scenario']
                 and all(j[k]==e[k] for k in ('request_sha256','memory_bytes','serialized_body_bytes','prompt_bytes')),'Route/score binding')
            seen.add(lid);vals[arm],sts[arm]=known[lid];cost[arm]=e['serialized_body_bytes'];mt[arm]=tele[lid]
        rows.append(dict(q=q,ep=r['episode'],role=r['question_role'],scenario=r['scenario'],movable=r['movable'],
            c=a,d=d,v=vals,st=sts,b=cost,m=mt,M_fits=r['M_feasible']))
    need(seen==set(byid) and set(keys)=={r['q'] for r in rows},'No dropped endpoints or keys')
    return rows,known
def null_replay(rows,n):
    # Independently rebuild strata, exact byte filter, draw digest and scores.
    pools=defaultdict(list)
    for i,r in enumerate(rows):
        if r['movable']:pools[r['scenario']].append(i)
    groups=[(s,tuple(p),sum(rows[i]['c']=='S' for i in p)) for s,p in sorted(pools.items())]
    for g,(s,p,k) in zip(n['stratum_rows'],groups):
        need(g['scenario']==s and g['query_ids']==[rows[i]['q'] for i in p] and
             g['movable_count']==len(p) and g['candidate_voluntary_S']==k,'Frozen stratum quotas')
    need(len(groups)==len(n['stratum_rows']),'Stratum coverage')
    cb=sum(r['b'][r['c']] for r in rows);db=sum(r['b'][r['d']] for r in rows)
    cc=sum(r['v'][r['c']] for r in rows);dc=sum(r['v'][r['d']] for r in rows)
    need((cb,db)==(n['candidate_query_body_bytes'],n['direct_query_body_bytes']),'Exact byte bound')
    ds={i:rows[i]['v']['S']-rows[i]['v']['M'] for _,p,_ in groups for i in p}
    costs={i:rows[i]['b']['S']-rows[i]['b']['M'] for i in ds}
    rand=random.Random(n['seed']);counts=Counter();digest=hashlib.sha256()
    a=ge=gt=correct=body=0
    for _ in range(n['draws']):
        ids=[i for _,p,k in groups for i in rand.sample(p,k)]
        b=db+sum(costs[i] for i in ids)
        if b>cb:continue
        score=dc+sum(ds[i] for i in ids)
        a+=1;counts.update(ids);digest.update(enc(ids)+b'\n')
        correct+=score;body+=b;ge+=score>=cc;gt+=score>cc
    need(a==n['accepted_draws'] and a>0 and digest.hexdigest()==n['accepted_draw_order_sha256']
         and {rows[i]['q']:counts[i] for i in ds}==n['accepted_S_selection_counts'],'Locked draw replay')
    p={i:Fraction(counts[i],a) for i in ds};p0={i:Fraction(k,len(g)) for _,g,k in groups for i in g}
    exp=Fraction(dc)+sum(p[i]*ds[i] for i in ds);exp0=Fraction(dc)+sum(p0[i]*ds[i] for i in ds)
    need(exp==Fraction(correct,a),'Marginal expectation identity')
    eps=math.sqrt(math.log(2*max(len(ds),1)/.01)/(2*a));close(eps,n['mc_allowance'],'MC allowance')
    return dict(p=p,p0=p0,accepted=a,correct=cc,direct_correct=dc,expected=exp,count_expected=exp0,
        candidate_bytes=cb,direct_bytes=db,expected_bytes=Fraction(body,a),ge=ge,gt=gt,eps=eps,draw_digest=digest.hexdigest())
def quantile(a,q):
    a=sorted(a);x=(len(a)-1)*q;i=int(x)
    return a[i]+(x-i)*(a[min(i+1,len(a)-1)]-a[i])
def component_stats(rows,n,draws=20000,seed=2026121706):
    ep=defaultdict(list)
    for i,r in enumerate(rows):
        c=r['v'][r['c']];d=r['v'][r['d']]
        expected=d+(n['p'][i]*(r['v']['S']-d) if r['movable'] else 0)
        ep[r['ep']].append((r['role'],c-expected,c-d,r['b'][r['c']],r['b'][r['d']]))
    cs=[]
    for e,a in sorted(ep.items()):
        need(len(a)==2 and {x[0] for x in a}=={'A','B'},'Complete component resampling')
        cs.append((float(sum(r[1] for r in a)/2),sum(r[2] for r in a)/2,sum(r[3] for r in a),sum(r[4] for r in a)))
    rng=random.Random(seed);c0=[];c1=[];c2=[];num=len(cs)
    for _ in range(draws):
        selected=[cs[rng.randrange(num)] for _ in range(num)]
        c0.append(sum(r[0] for r in selected)/num)
        c1.append(sum(r[1] for r in selected)/num)
        c2.append(1-sum(r[2] for r in selected)/sum(r[3] for r in selected))
    return [[quantile(v,.025),quantile(v,.975)] for v in (c0,c1,c2)]
def writer_metrics(wlock,wrun,lock,rows):
    jobs=get(wlock,'jobs_private.json');bindings=get(lock,'writer_cost_bindings_private.json')
    b={x['group']:x for x in bindings};records=get(wrun,'write_results_private.json')
    need(len(jobs)==len(b)==len(records)==300,'All writer targets')
    need(set(wrun)=={'authorization.json','write_results_private.json','sketches_private.json','summary.json'}|
        {f'write/{a}/{k}.json' for k in b for a in ('intents','receipts')},'Writer journal coverage')
    allw=[];eligible=[];direct=[];panel={(r['ep'],r['role']):r for r in rows};seen=set()
    for j in jobs:
        k=j['group'];w=b[k];z=receipt(wrun,'write',k,j['request_sha256']);target=(j['episode'],j['role'])
        v=records[k];fits=j['history_bytes']+j['M_bytes']<=j['budget_caps'][2]
        need(target not in seen and (w['episode'],w['role'])==target and
             w['writer_body_bytes']==j['serialized_body_bytes'] and w['writer_M_bytes']==j['M_bytes']
             and w['cap2_M_fits']==fits and w['eligible']==(target in panel) and w['note_status']==v['status'],'Writer binding')
        seen.add(target)
        a=metric(z,j['serialized_body_bytes'],j['M_bytes']);allw.append(a)
        if target in panel:
            need(panel[target]['M_fits']==fits,'Direct M geometry')
            eligible.append(a)
            if not fits:direct.append(a)
    need((len(allw),len(eligible),len(direct))==(300,298,2),'Actual cold writer counts')
    need(sum(v['serialized_body_bytes'] for v in allw)==16948416 and sum(v['serialized_body_bytes'] for v in direct)==131510,'Actual writer bytes')
    return allw,eligible,direct
def amortize(qa,qb,wa,wb):
    if None in (qa,qb,wa,wb):return dict(complete=False)
    delta=qb-qa;over=wa-wb
    threshold=max(1,math.floor(Fraction(over)/Fraction(delta))+1) if delta>0 else (1 if delta==0 and over<0 else None)
    return dict(complete=True,candidate_query_per_pass=qa,direct_query_per_pass=qb,
        candidate_writer_once=wa,direct_writer_once=wb,warm_saving_ratio=1-qa/qb if qb else None,
        sustained_strict_saving_min_integer_passes=threshold,
        horizons={str(h):dict(candidate=wa+h*qa,direct=wb+h*qb,saving_ratio=1-(wa+h*qa)/(wb+h*qb) if wb+h*qb else None) for h in HORIZONS})
def costs(rows,w,s):
    c=[r['m'][r['c']] for r in rows];d=[r['m'][r['d']] for r in rows];out={}
    for name,ww in (('cold_all_actual_writer',w[0]),('cold_verified_targets_only',w[1])):
        a={}
        for k in METRICS:
            v=amortize(total(c,k),total(d,k),total(ww,k),total(w[2],k))
            old=s['cost_accounting'][name][k]
            for field,calc in v.items():
                if field=='horizons':
                    for horizon,z in calc.items():
                        for f,x in z.items():close(x,old[field][horizon][f],'Cost '+k+' '+f)
                else:close(calc,old[field],'Cost '+k+' '+field)
            a[k]=v
        out[name]=a
    return out
def mechanism(rows):
    cells=Counter();route=Counter();abstain=Counter();errs=Counter()
    for r in rows:
        if r['movable']:
            label=f"S{r['v']['S']}_M{r['v']['M']}"
            cells[label]+=1;route[label+'/'+r['c']]+=1
            if r['st']['S']=='abstain':abstain[r['c']]+=1
            if r['st']['S']=='wrong':errs[r['c']]+=1
    return dict(movable_questions=sum(cells.values()),paired_endpoint_correctness=dict(cells),
        paired_endpoint_correctness_by_selected_arm=dict(route),
        S_abstentions_by_selected_arm=dict(abstain),S_wrong_by_selected_arm=dict(errs),
        scope='Post-outcome descriptive diagnostic of frozen route on the movable subset; not new confirmatory claim or causal evidence')
def csv_bytes(headers,rows):
    s=io.StringIO(newline='');w=csv.writer(s,lineterminator='\n');w.writerow(headers);w.writerows(rows);return s.getvalue().encode()
def seal(d,files):
    need(not d.is_symlink() and all(Path(k).name==k for k in files),'Safe export filenames')
    b=dict(files);b['manifest.json']=enc({k:sha(v) for k,v in files.items()})
    if not d.exists():
        with TemporaryDirectory(dir=d.parent) as t:
            p=Path(t)/'export';p.mkdir()
            for k,v in b.items():(p/k).write_bytes(v)
            p.rename(d)
    need(d.is_dir() and set(x.name for x in d.iterdir())==set(b) and
         all((d/k).is_file() and not (d/k).is_symlink() and (d/k).read_bytes()==v for k,v in b.items()),'Sealed output differs; preserved')
    return b
def zip_bytes(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,v in sorted(files.items()):
            info=zipfile.ZipInfo(k,date_time=(2026,12,18,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16
            z.writestr(info,v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    raw=b.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        need(z.testzip() is None and set(z.namelist())==set(files) and all(z.read(k)==v for k,v in files.items()),'Archive postcheck')
    return raw
def export(root,s):
    b=s['costs']['cold_all_actual_writer']['serialized_body_bytes']
    a=s['accuracy'];ci=s['confidence_intervals'];m=s['mechanism']
    md=f"""# Step46 remedial follow-up — evidence card

## Supported result
On 149 complete verified components (298 known-target two-option questions), frozen one-pass routing scored {a['candidate_correct']}/298 ({a['candidate_accuracy']:.4%}). Relative to the scenario-count-matched random policy conditioned on query body bytes no greater than the candidate ceiling, the accuracy difference was {a['matched_gap']*100:.2f} percentage points (approximate paired component-bootstrap outer interval with frozen Monte Carlo allowance: [{ci['matched_MC_adjusted'][0]*100:.2f}, {ci['matched_MC_adjusted'][1]*100:.2f}] pp).
Compared with direct M subject to the same feasibility rules, query request body bytes decreased by {s['warm_query_body_byte_saving_ratio']:.2%}, while accuracy decreased by {-a['direct_gap']*100:.2f} pp. No direct-M noninferiority claim.

## Descriptive rank
{a['accepted_random_at_least_candidate']} of {a['accepted_draws']} accepted draws reached or exceeded the candidate score. This describes the frozen finite draw sample, not a population p-value. Candidate cost is a ceiling; conditional random expected bytes may be smaller.

## Costs and validity
All 300 actual upfront writer attempts charged to candidate, two to direct M fallback. Serialized body bytes break even strictly at {b['sustained_strict_saving_min_integer_passes']} repeated complete panel passes, reported prompt eval count at 5, historical receipt wall time at 23. Same stationary panel and reusable notes assumed, not measured online latency or a universal per-query threshold. Model-call counts do not break even.

- Step45 original primary verification sample gate failed before endpoint evaluation; this result is the separately frozen outcome-blind remedial follow-up on the same locked panel, not independent replication.
- One local model/renderer, high cap, known target alias, model-assisted labels/verifiers, not independent human gold or official source QA.
- Approximate component bootstrap; missing-pair identification bounds are not confidence intervals. No calibrated risk guarantee or all-cost dominance.
- Audit reconstructs finite scoring, locked random draws, paired bootstrap and cost accounting from sealed records. It does not rerender image requests or establish unseen raw-data provenance beyond pinned records and earlier integrity checks.
"""
    table=[['BAMO',a['candidate_correct'],a['candidate_accuracy'],s['candidate_query_body_bytes']],
           ['Direct M else BASE',a['direct_correct'],a['direct_accuracy'],s['direct_query_body_bytes']],
           ['Conditional random expectation',a['conditional_expected_correct'],a['conditional_expected_accuracy'],s['conditional_expected_query_body_bytes']]]
    horizons=[]
    for k,v in s['costs']['cold_all_actual_writer'].items():
        for h,z in v.get('horizons',{}).items():horizons.append([k,h,z['candidate'],z['direct'],z['saving_ratio']])
    files={'summary.json':enc(s),'EVIDENCE.md':md.encode(),
           'main_results.csv':csv_bytes(['policy','correct_or_expected','accuracy','serialized_query_body_bytes'],table),
           'cold_amortization.csv':csv_bytes(['metric','complete_panel_passes','candidate_total','direct_total','saving_ratio'],horizons),
           'source_manifest_pins.json':enc(PINS)}
    data=seal(root/OUT,files);raw=zip_bytes(data);p=root/ARCHIVE
    need(not p.is_symlink(),'Unsafe archive')
    if not p.exists():
        with p.open('xb') as f:f.write(raw)
    # Validate existing ZIP by its exact contents. Compression bytes may
    # differ across zlib versions; do not replace a good prior export.
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None and len(z.namelist())==len(data) and set(z.namelist())==set(data)
             and all(z.read(k)==v for k,v in data.items()),'Existing archive differs')
    return sha(data['manifest.json']),sha(p.read_bytes())

def audit(root):
    need(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    for name,pin in SCRIPTS.items():checked(root/'experiments/step33'/name,pin)
    data={k:tree(root/BASE/k,v) for k,v in PINS.items()}
    design,wl,wr,decision,lock,run,analysis=[data[k] for k in PINS]
    need(design['protocol.json']==lock['step45a_protocol_frozen.json'],'Frozen full protocol bytes')
    proto=get(design,'protocol.json');ds=get(decision,'summary.json');ls=get(lock,'summary.json');es=get(run,'summary.json');s=get(analysis,'summary.json')
    need(proto['statistics']['bootstrap_draws']==20000 and proto['statistics']['bootstrap_seed']==2026121706
         and proto['matched_control']['draws']==100000 and proto['matched_control']['seed']==2026121705
         and proto['sample_size']['minimum_complete_verified_pairs']==135 and proto['matched_control']['minimum_accepted_draws']==10000,
         'Exact unchanged protocol')
    need(ds['complete_verified_pairs']==149 and ds['excluded_by_episode']=={'R073':{'B':'ambiguous'}}
         and ds['source_step45_primary_gate_failed'] is True and ds['source_step45_primary_evaluated'] is False
         and ls['matched_null_locked_before_endpoint_outcomes'] is True
         and s['followup_positive_evidence'] is True and not s['primary_positive_evidence'] and not s['primary_evaluated']
         and s['script_sha256']==SCRIPTS['analyze_step46e_onepass_followup.py']
         and s['endpoint_run_manifest_sha256']==PINS['yanami_step46d_onepass_endpoints_run_v1']
         and es['physical_generation_status_counts']=={'generated':592},'Actual stage scope')
    print(json.dumps(dict(phase='all_pinned_manifests_verified',model_calls=0)),flush=True)
    rows,known=joins(lock,run);counts=Counter(st for _,st in known.values())
    need(counts=={'correct':546,'wrong':6,'abstain':40}
         and len({r['ep'] for r in rows})==149 and 'R073' not in {r['ep'] for r in rows},'Exact actual scores')
    for arm in ('S','M'):
        vals=[r['v'][arm] for r in rows if arm in r['v']]
        need(len(vals)==296 and sum(vals)==es['endpoints'][arm]['correct_bounds'][0],'Arm totals')
    print(json.dumps(dict(phase='independent_endpoint_score_replay_complete',records=592,model_calls=0)),flush=True)
    null=get(lock,'matched_null_private.json');n=null_replay(rows,null)
    need(n['accepted']==42586 and n['correct']==288 and n['direct_correct']==296 and n['ge']==0 and n['gt']==0,'Known follow-up result')
    q=len(rows);g=float((n['correct']-n['expected'])/q);dg=(n['correct']-n['direct_correct'])/q
    save=1-n['candidate_bytes']/n['direct_bytes'];eps=n['eps']
    close(g,s['matched_candidate_minus_expected_accuracy_bounds'][0],'Matched mean')
    close(dg,s['candidate_minus_direct_accuracy_bounds'][0],'Direct mean')
    close(float(n['expected']),s['policy_scores']['conditional_expected_score_total_bounds'][0],'Expected score')
    close(float(n['count_expected']),s['policy_scores']['count_matched_expected_score_total_bounds'][0],'Count-only expected score')
    close(float(n['expected_bytes']),s['conditional_random_expected_query_body_bytes'],'Expected random bytes')
    close(save,s['warm_query_body_byte_saving_ratio'],'Warm bytes')
    fixed=sum(r['v'][r['c']]>r['v'][r['d']] for r in rows);lost=sum(r['v'][r['c']]<r['v'][r['d']] for r in rows)
    need((fixed,lost)==(0,8),'Direct wins/losses')
    ci=component_stats(rows,n);adj=[ci[0][0]-eps,ci[0][1]+eps]
    for a,k in zip(ci,('matched_gap_outer_95','direct_gap_outer_95','query_body_saving_95')):close(a,s['bootstrap'][k],'Paired bootstrap')
    close(adj,s['bootstrap']['matched_gap_outer_95_MC_adjusted'],'Adjusted bootstrap')
    gates=dict(sample_count=len({r['ep'] for r in rows})>=135,conditional_draw_count=n['accepted']>=10000,
       matched_accuracy_lower_after_MC_strictly_positive=adj[0]>0,query_byte_saving_bootstrap_lower_strictly_positive=ci[2][0]>0)
    need(gates==s['criterion_gates'] and all(gates.values()),'Frozen conjunctive criterion')
    missing=dict(matched=[(149*g-1)/150,(149*g+1)/150],
                 matched_MC_adjusted=[(149*(g-eps)-1)/150,(149*(g+eps)+1)/150],
                 direct=[(149*dg-1)/150,(149*dg+1)/150])
    for k,f in (('matched','matched_gap_over_all_locked_components'),('matched_MC_adjusted','matched_gap_over_all_MC_adjusted'),('direct','direct_gap_over_all_locked_components')):
        close(missing[k],s['missing_pair_sensitivity'][f],'Missing sensitivity')
    w=writer_metrics(wl,wr,lock,rows);c=costs(rows,w,s)
    result=dict(status='step46f_followup_evidence_audit_complete',script_sha256=own(),source_manifests=PINS,source_scripts=SCRIPTS,
        locked_components=150,verified_components=149,questions=q,excluded_components=1,attrition_by_scenario=ds['by_scenario'],
        endpoint_records_replayed=592,writer_receipts_replayed=300,primary_gate_checks=gates,
        accuracy=dict(candidate_correct=n['correct'],candidate_accuracy=n['correct']/q,direct_correct=n['direct_correct'],direct_accuracy=n['direct_correct']/q,
             conditional_expected_correct=float(n['expected']),conditional_expected_accuracy=float(n['expected']/q),
             count_matched_expected_accuracy=float(n['count_expected']/q),matched_gap=g,direct_gap=dg,
             direct_errors_fixed=fixed,direct_correct_lost=lost,accepted_draws=n['accepted'],
             accepted_random_at_least_candidate=n['ge'],accepted_random_strictly_better=n['gt'],
             mc_allowance=eps,accepted_draw_order_sha256=n['draw_digest']),
        confidence_intervals=dict(matched_unadjusted=ci[0],matched_MC_adjusted=adj,direct=ci[1],query_body_saving=ci[2],
                                  scope='Approximate paired complete-component percentile bootstrap, fixed null probabilities'),
        missing_pair_identification_bounds=missing,candidate_query_body_bytes=n['candidate_bytes'],direct_query_body_bytes=n['direct_bytes'],
        conditional_expected_query_body_bytes=float(n['expected_bytes']),warm_query_body_byte_saving_ratio=save,
        costs=c,mechanism=mechanism(rows),followup_positive_evidence=True,
        scope='Arithmetic and sealed receipt audit, not a rerender or independently replicated experiment. No claim beyond separately frozen remedial follow-up.',
        source_step45_primary_gate_failed=True,source_step45_primary_evaluated=False,primary_positive_evidence=False,
        independent_replication=False,independent_human_gold=False,risk_guarantee_claimed=False,official_evaluator_reproduced=False,
        prospective_evidence=False,context_truncation_certified=False,live_policy_latency_measured=False,
        model_calls=0,judge_calls=0,new_sketch_writes=0,source_qa_values_read=0,test_qa_read=0,network_downloads=0,
        original_results_changed=False,original_labels_changed=False,private_rows_exported=0)
    pin,h=export(root,result)
    return dict(status=result['status'],followup_positive_evidence=True,verified_components=149,questions=q,
        arithmetic_verified=True,all_cost_metrics_verified=True,matched_null_replayed=True,bootstrap_replayed=True,
        accuracy=result['accuracy'],confidence_intervals=result['confidence_intervals'],
        warm_query_body_byte_saving_ratio=save,mechanism=result['mechanism'],primary_gate_checks=gates,
        strict_cold_break_even_passes={k:v.get('sustained_strict_saving_min_integer_passes') for k,v in c['cold_all_actual_writer'].items()},
        aggregate_archive=str(ARCHIVE),archive_sha256=h,audit_manifest_sha256=pin,model_calls=0,private_rows_exported=0)

def selftest():
    need(exact_score({'scoreable':True,'candidate_answer':' A '},'A')==(1,'correct'),'Exact scoring')
    need(exact_score({'scoreable':True,'candidate_answer':'UNKNOWN'},'A')==(0,'abstain'),'Abstain')
    r=[dict(q='X/A',ep='X',role='A',scenario='A',movable=True,c='S',d='M',v={'S':1,'M':0},b={'S':10,'M':20}),
       dict(q='X/B',ep='X',role='B',scenario='A',movable=True,c='M',d='M',v={'S':0,'M':1},b={'S':10,'M':20})]
    h=hashlib.sha256();rng=random.Random(4);count=Counter()
    for _ in range(50):
        ids=rng.sample((0,1),1);count.update(ids);h.update(enc(ids)+b'\n')
    n=dict(stratum_rows=[dict(scenario='A',query_ids=['X/A','X/B'],movable_count=2,candidate_voluntary_S=1)],
       seed=4,draws=50,accepted_draws=50,accepted_draw_order_sha256=h.hexdigest(),
       candidate_query_body_bytes=30,direct_query_body_bytes=40,accepted_S_selection_counts={'X/A':count[0],'X/B':count[1]},
       mc_allowance=math.sqrt(math.log(400)/(2*50)))
    a=null_replay(r,n);need(a['expected']==Fraction(2*count[0],50) and a['ge']==count[0],'Known random expectation/rank')
    ci=component_stats(r,a,30,3);close(ci[0],[count[1]/50]*2,'One component bootstrap')
    need(amortize(10,20,25,5)['sustained_strict_saving_min_integer_passes']==3,'Strict break-even')
    need(amortize(10,10,25,5)['sustained_strict_saving_min_integer_passes'] is None,'No call savings')
    with TemporaryDirectory() as td:
        p=Path(td)/'d';blobs=seal(p,{'x.json':enc({'ok':True})})
        pin=sha(blobs['manifest.json']);need(tree(p,pin)=={'x.json':blobs['x.json']},'Manifest replay')
        need(zip_bytes(blobs)==zip_bytes(blobs),'Deterministic archive')
        (p/'x.json').write_bytes(b'bad')
        try:tree(p,pin)
        except ValueError:pass
        else:raise AssertionError('Tamper guard')
    return dict(status='step46f_evidence_self_test_passed',independent_arithmetic_fixture=True,
        known_random_rank=True,component_bootstrap=True,strict_break_even=True,manifest_tamper_rejected=True,
        deterministic_aggregate_archive=True,model_calls=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('self-test','audit'));p.add_argument('--analysis-manifest')
    x=p.parse_args()
    if x.action=='self-test':r=selftest()
    else:
        need(x.analysis_manifest==ANALYSIS_PIN,'Exact sealed Step46E analysis pin required')
        r=audit(Path.cwd())
    print(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
