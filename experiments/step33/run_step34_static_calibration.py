#!/usr/bin/env python3
"""Prospective static-only YANAMI boundary experiment. Freeze Reference/All-D
before opening the original calibration split. No adaptive support collection,
no test QA access, no data replacement. Risk is relative to the feasible reference,
not absolute accuracy or All-M. Retain every component including invalid QA.
"""
from __future__ import annotations
import argparse, collections, fcntl, hashlib, importlib.util, itertools, json, os, tempfile
from pathlib import Path
BASE=Path('results/step33'); SRC=Path('experiments/step33')
LOCK=BASE/'yanami_static_calibration_lock_v1'; RUN=BASE/'yanami_static_calibration_run_v1'
QA_SHA='3ace56a6ccd999373263aba2c44f5dce862dbd494d247a1e240255430fc8bb6f'
PINS={BASE/'yanami_development_compression_completion_run_v1':'3ad6418b70ffd9f3e4595f69a90e4cad36fe2e9dfef1697ffdca21c80438205b',BASE/'yanami_development_compression_completion_lock_v1':'cf14369b6256dd6b17f3a2930e7431b72016cbef8729e3ddf97fd83ef0f201ca',BASE/'yanami_development_qa_protocol_v1':'ed04dbb68003d75fb713a9a1889d8379a0a7c7b6ce504c6cfaa5d6c4997c365a',BASE/'yanami_development_acquisition_run_v1':'b39ca1e5d92a76f0eef2f493d51f879b5955bec1578eca5495f7a37ab8162306',BASE/'yanami_development_support_packet_v1':'0db20ad689560dcf7a1e5d1f017afc037366a34e206fd20c29721f7e586a5176'}
N=40; MAX_FAIL=3
FLAGS=dict(test_qa_values_read=0,network_downloads=0,adaptive_support_calls=0,independent_human_gold=False,context_truncation_certified=False,official_evaluator_reproduced=False,adaptive_method_frozen=False,predictor_frozen_for_calibration=False)
def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def eq(a,b,m):req(canon(a)==canon(b),m)
def load(root,fixture=False):
    p=root/SRC/'run_step33_development_qa.py'
    if fixture and not p.is_file():p=Path(__file__).parent/p.name
    req(p.is_file() and digest(p)==QA_SHA,'QA runner pin mismatch');s=importlib.util.spec_from_file_location('bamo34_static_qa',p);q=importlib.util.module_from_spec(s);s.loader.exec_module(q);a=q.load_acq(root,fixture);return q,a,a.load(root,fixture)
def cost(p,arm):
    req(len(arm)==p['q'] and set(arm)<=set('DLM'),'allocation');return p['history_bytes']+sum(p['payload_bytes'][i]['LM'.index(v)] for i,v in enumerate(arm) if v!='D')
def reference(p,b):
    # Identical coverage_reference ordering from the original pinned core.
    return min((a for a in map(''.join,itertools.product('DL',repeat=p['q'])) if cost(p,a)<=b),key=lambda a:(-a.count('L'),cost(p,a),a))
def decision_rows(plans):
    return [dict(episode=e,budget_index=i,budget=b,reference=reference(p,b),all_D='D'*p['q'],reference_bytes=cost(p,reference(p,b)),all_D_bytes=p['history_bytes']) for e,p in sorted(plans.items()) for i,b in enumerate(p['budget_caps'],1)]
def key(e,arm,i):return sha(canon(['step34_static_calibration_v1',e,arm,i]))
def skeleton(rows):
    return [dict(group=key(e,arm,i),episode=e,allocation=arm,qa_index=i) for e,arm,i in sorted({(x['episode'],arm,i) for x in rows for arm in (x['reference'],x['all_D']) for i in range(4)})]
def inputs(root,q,a,ms):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');d=ms['dev'];hmod=ms['history']
    for path,pin in {**d.PINS,**PINS}.items():hmod.verify(root/path,pin)
    sp=read(root/d.COHORT/'splits_private.json');req({k:len(v) for k,v in sp.items()}=={'development':20,'calibration':40,'test':40} and len({x['component_id'] for v in sp.values() for x in v})==100,'split mismatch')
    ps={(x['scenario'],x['sample_id']):x for x in read(root/d.PLAN/'context_plans_private.json')};hs={(x['scenario'],x['sample_id']):x for x in read(root/d.INV/'histories_private.json')};fps=read(root/d.INV/'media_fingerprints_private.json')
    binding=read(root/d.PACK/'private_binding.json');dp={x['episode_id']:ps[x['scenario'],x['sample_id']] for x in binding};old=[x for x in read(root/a.RUN/'budget_decisions_private.json') if x['policy']=='fixed_reference'];req(len(old)==60,'development reference coverage')
    for x in old:
        p=dp[x['episode']];b=p['budget_caps'][x['budget_index']-1];req(x['budget']==b and x['allocation']==reference(p,b) and x['memory_bytes']==cost(p,x['allocation']),'reference reproduction mismatch')
    plans={};hist={};ids={}
    for i,x in enumerate(sp['calibration'],1):
        e=f'C{i:03d}';k=x['scenario'],x['sample_id'];p=ps[k];h=hs[k];req(p['offline_cost_eligible'] and p['component_id']==x['component_id'] and p['q']==x['q'] and sha(canon(h['turns']))==h['history_sha256']==p['source_history_sha256'],'calibration context binding');plans[e]=p;hist[e]=h;ids[e]=dict(episode=e,scenario=k[0],sample_id=k[1],component_id=x['component_id'])
    req(len(plans)==N,'calibration count');spec=read(root/q.LOCK/'protocol.json');eq(spec['identity'],a.live(root,ms),'model identity changed');eq(spec['official_protocol'],a.official_protocol(ms),'judge protocol changed')
    return plans,hist,ids,fps,spec

def protocol(spec,rows,sk):
    return dict(version='step34_static_calibration_v1',script_sha256=digest(__file__),original_qa_runner_sha256=QA_SHA,identity=spec['identity'],official_protocol=spec['official_protocol'],families=['reference','all_D'],calibration_components=N,risk_event='Any strict mean four-capability QA decrease relative to feasible fixed reference across three budgets',alpha='1/10',epsilon=0,max_upper_failure_count=MAX_FAIL,unknown_rule='Possible failures count as failures; shared group cancels exactly; invalid or missing QA never replaced.',fallback='reference',decision_rule='all_D iff (1+upper_failure_count)/41 <= 0.1, otherwise reference',generation_cap=len(sk),judge_cap=len(sk)+4,source_manifest_pins={str(k):v for k,v in PINS.items()},decision_sha256=sha(canon(rows)),allocation_group_sha256=sha(canon(sk)),**FLAGS)
def lock(root,q,a,ms):
    plans,hist,ids,fps,spec=inputs(root,q,a,ms);rows=decision_rows(plans);sk=skeleton(rows);out=root/LOCK;req(not out.exists(),'Preserve static lock');out.parent.mkdir(parents=True,exist_ok=True)
    s=dict(status='step34_static_calibration_locked_authorization_pending',calibration_components=N,decision_rows=len(rows),logical_qa=2*len(rows)*4,unique_planned_generation_groups=len(sk),generation_authorization_required=len(sk),judge_authorization_required=len(sk)+4,calibration_qa_values_read=0,model_calls=0,static_family_frozen=True,calibration_authorized=False,**FLAGS)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        t=Path(tmp)/'lock';t.mkdir()
        for k,v in [('protocol.json',protocol(spec,rows,sk)),('decisions_private.json',rows),('allocation_groups_private.json',sk),('binding_private.json',ids),('summary.json',s)]:a.journal(t/k,v)
        pin=a.seal(t);t.rename(out)
    a.emit(s|{'static_lock_manifest_sha256':pin})

def valid_questions(items,h,aliases,a):
    if not isinstance(items,list) or len(items)!=4:return None
    if not all(isinstance(z,dict) and set(z) in ({'question','answer','capability'},{'question','answer','capability','reference_image'}) and all(isinstance(v,str) and v.strip() for v in z.values()) for z in items):return None
    if {z['capability'] for z in items}!=a.CAPABILITIES:return None
    table=a.identity_table(h);out=[]
    for i,z in enumerate(items):
        if 'reference_image' in z:
            r=z['reference_image'];match={t['alias'] for t in table if t['source_image_index']==r};other={v for p,v in aliases.items() if p==r or Path(p).name==r};explicit=set(a.explicit_source_matches(z['answer'],table))
            # Preserve the development-defined semantics, do not infer suffixes.
            if z['capability']!='reference_resolution_grounding' or len(match)!=1 or match!=explicit or (other and other!=match):return None
        out.append(dict(qa_index=i,**z))
    return out

def bind(root,q,a,ms,plans,hist,ids,fps,sk):
    from huggingface_hub import hf_hub_download
    import PIL
    req(PIL.__version__=='13.0.0','Pillow version changed');d=ms['dev'];eps={};qa={};invalid={};expected={(x['scenario'],x['sample_id']):e for e,x in ids.items()};seen=set();meta=read(root/d.INTAKE/'yanami_source_metadata_private.json');receipts={r['path']:r for r in meta['metadata_receipts']}
    for e,p in plans.items():
        h,aliases=ms['context'].materialize(hist[e]);levels={}
        for path in aliases:
            raw=Path(hf_hub_download(d.REPO,path,repo_type='dataset',revision=d.REV,local_files_only=True)).read_bytes();levels[path]=ms['renderer'].encode(raw,fps[path])
        eq(ms['context'].plan_row(hist[e]|{'component_id':ids[e]['component_id']},levels,ms['renderer']),p,'context plan mismatch');eps[e]=dict(history=h,aliases=aliases,levels=levels,plan=p)
    for sc in sorted({k[0] for k in expected}):
        rel=f'{sc}/dialogue/data.jsonl';raw=Path(hf_hub_download(d.REPO,rel,repo_type='dataset',revision=d.REV,local_files_only=True)).read_bytes();r=receipts[rel];req(len(raw)==r['bytes'] and sha(raw)==r['sha256'],'metadata receipt mismatch')
        for line in raw.splitlines():
            if not line.strip():continue
            row=json.loads(line);k=sc,row['sample_id']
            if k not in expected:continue # no QA leaf access outside calibration
            e=expected[k];req(e not in seen,'duplicate calibration record');seen.add(e);v=valid_questions(row.get('capability_vq'),eps[e]['history'],eps[e]['aliases'],a)
            if v is None:invalid[e]='schema_or_reference_semantics_not_bound'
            else:qa[e]=v
    for e in set(ids)-seen:invalid[e]='missing_source_record'
    req(set(qa)|set(invalid)==set(ids) and not set(qa)&set(invalid),'calibration binding coverage')
    groups=[]
    for g in sk:
        e=g['episode'];i=g['qa_index']
        if e not in qa:continue
        z=qa[e][i];groups.append(g|dict(capability=z['capability'],request_sha256=sha(canon(q.gen_body(a,ms,eps[e],g['allocation'],z)))))
    return eps,qa,invalid,groups

def report(q,rows,sk,results):
    req(set(results)=={x['group'] for x in sk},'group result coverage');per=collections.defaultdict(list);terms={'reference':[],'all_D':[]};bybudget={}
    for x in rows:
        e=x['episode'];r=[(key(e,x['reference'],i),1) for i in range(4)];d=[(key(e,x['all_D'],i),1) for i in range(4)];loss=q.bounds(r+[(k,-1) for k,_ in d],results,4);per[e].append(loss);terms['reference']+=r;terms['all_D']+=d
    detail=[dict(episode=e,loss_by_budget=v,failure_lower=int(any(x['lower']>0 for x in v)),failure_upper=int(any(x['upper']>0 for x in v))) for e,v in sorted(per.items())];lo=sum(x['failure_lower'] for x in detail);hi=sum(x['failure_upper'] for x in detail);n=len(detail);req(n==N,'40 component denominator required');choose='all_D' if 10*(1+hi)<=n+1 else 'reference';den=4*len(rows)
    for i in (1,2,3):
        rr=[x for x in rows if x['budget_index']==i];r=[(key(x['episode'],x['reference'],j),1) for x in rr for j in range(4)];d=[(key(x['episode'],x['all_D'],j),1) for x in rr for j in range(4)];bybudget[str(i)]=dict(reference=q.bounds(r,results,len(r)),all_D=q.bounds(d,results,len(d)),D_minus_reference=q.bounds(d+[(k,-1) for k,_ in r],results,len(r)))
    return detail,dict(component_failure_count_bounds=[lo,hi],components=n,alpha=.1,epsilon=0,calibration_upper_risk_criterion=(1+hi)/(n+1),selected_static_policy=choose,reference_accuracy=q.bounds(terms['reference'],results,den),all_D_accuracy=q.bounds(terms['all_D'],results,den),D_minus_reference=q.bounds(terms['all_D']+[(k,-1) for k,_ in terms['reference']],results,den),mean_reference_bytes=sum(x['reference_bytes'] for x in rows)/len(rows),mean_all_D_bytes=sum(x['all_D_bytes'] for x in rows)/len(rows),relative_memory_saving=1-sum(x['all_D_bytes'] for x in rows)/sum(x['reference_bytes'] for x in rows),by_budget=bybudget,guarantee_scope='Conditional on fixed static family and exchangeability of calibration and new component scores, marginal over calibration and new component; not conditional or empirical held-out guarantee. Unknown intervals conservative. Reference fallback has exactly zero relative loss.',test_authorized=False)

def run(root,q,a,ms,pin,ga,ja,resume):
    ms['history'].verify(root/LOCK,pin);plans,hist,ids,fps,spec=inputs(root,q,a,ms);rows=decision_rows(plans);sk=skeleton(rows);req(ga==len(sk) and ja==ga+4,'Explicit exact static call ceilings required');eq(protocol(spec,rows,sk),read(root/LOCK/'protocol.json'),'static protocol changed');eq(rows,read(root/LOCK/'decisions_private.json'),'allocation changed');eq(sk,read(root/LOCK/'allocation_groups_private.json'),'group changed');eq(ids,read(root/LOCK/'binding_private.json'),'split changed')
    out=root/RUN;auth=dict(static_lock_manifest_sha256=pin,script_sha256=digest(__file__),generation_authorized=ga,judge_authorized=ja,static_calibration_authorized=True,**FLAGS)
    with (out.parent/'.step34_static_calibration_guard').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:req(out.is_dir() and not (out/'manifest.json').exists(),'Resume requires unsealed static run');eq(auth,read(out/'authorization.json'),'authorization changed')
        else:req(not out.exists(),'Run exists; use resume');out.mkdir();a.journal(out/'authorization.json',auth)
        eps,qa,invalid,groups=bind(root,q,a,ms,plans,hist,ids,fps,sk)
        for k,v in [('bound_generation_plan_private.json',groups),('invalid_components_private.json',invalid),('qa_private.json',qa)]:a.save_equal(out/k,v)
        for kind in ('generation','judge','smoke'):
            for sub in ('intents','receipts'):(out/kind/sub).mkdir(parents=True,exist_ok=True)
            req({p.name for p in (out/kind/'receipts').glob('*.json')}<={p.name for p in (out/kind/'intents').glob('*.json')},'orphan receipt')
        ident=spec['identity']
        def api(path,body):
            diag=ms['diag'];req((path=='/api/ps' and body is None) or (path=='/api/chat' and body.get('model') in (a.TAG,a.JD)),'forbidden request')
            if body is None:return json.loads(diag.local_api(path))
            req(json.loads(diag.local_api('/api/version'))['version']==ident['ollama_version'],'runtime changed');tag=body['model'];tags=json.loads(diag.local_api('/api/tags'))['models'];req(ms['judge'].get_row(tags,tag)['digest']==(a.GDIG if tag==a.TAG else a.JDIG),'digest changed');return json.loads(diag.local_api(path,canon(body)))
        try:res,gs,js,_=q.execute(a,ms,out,eps,qa,spec,groups,api,resume)
        except a.Paused as e:a.emit(dict(status='step34_static_calibration_paused_resume_pending',reason=str(e),**FLAGS));return
        eq(a.live(root,ms),ident,'identity changed');req(len(gs)<=ga and len(js)+4<=ja,'attempt ceiling');req(set(res)=={g['group'] for g in groups},'executed coverage')
        for g in sk:
            if g['episode'] in invalid:res[g['group']]=dict(status='invalid_qa_binding',interval=[0,1])
        detail,s=report(q,rows,sk,res);s.update(status='step34_static_calibration_complete_test_pending',static_lock_manifest_sha256=pin,valid_qa_components=len(qa),invalid_qa_components=len(invalid),calibration_question_values_bound=4*len(qa),calibration_answer_values_bound=4*len(qa),calibration_components_planned=N,calibration_source_records_inspected=N-sum(v=='missing_source_record' for v in invalid.values()),generation_attempts=len(gs),judge_attempts=len(js),synthetic_judge_attempts=4,model_calls=len(gs)+len(js)+4,interval_counts=dict(collections.Counter(v['status'] for v in res.values())),static_family_frozen=True,calibration_executed=True,**FLAGS)
        for k,v in [('group_results_private.json',res),('component_risk_private.json',detail),('summary.json',s)]:a.save_equal(out/k,v)
        runpin=a.seal(out);a.emit(s|{'static_calibration_run_manifest_sha256':runpin})

def self_test(q,a,ms):
    q.self_test(a,ms);p=dict(q=2,history_bytes=10,payload_bytes=[[2,6],[3,8]],budget_caps=[12,15,19]);req([reference(p,b) for b in p['budget_caps']]==['LD','LL','LL'],'reference order');rows=decision_rows({f'C{i:03d}':p for i in range(1,41)});sk=skeleton(rows);req(len(sk)==480,'dedup');res={g['group']:{'interval':[1,1]} for g in sk};
    for i in range(1,4):res[key(f'C{i:03d}','DD',0)]={'interval':[0,0]}
    _,s=report(q,rows,sk,res);req(s['selected_static_policy']=='all_D' and s['component_failure_count_bounds']==[3,3],'three failures')
    res[key('C004','DD',0)]={'interval':[0,1]};_,s=report(q,rows,sk,res);req(s['selected_static_policy']=='reference' and s['component_failure_count_bounds']==[3,4],'conservative four failures')
    h=q.smoke_cases()[0][0]['history'];items=[dict(question='q',answer='a',capability=c) for c in sorted(a.CAPABILITIES)];req(valid_questions(items,h,{},a) is not None,'QA binding fixture');bad=[dict(z) for z in items];bad[0]['capability']=bad[1]['capability'];req(valid_questions(bad,h,{},a) is None,'bad QA accepted')
    a.emit(dict(status='step34_static_calibration_self_test_passed',original_QA_mock_and_resume=True,reference_order=True,synthetic_480_group_dedup=True,three_failure_accept=True,four_possible_failure_fallback=True,invalid_QA_guard=True,model_calls=0,**FLAGS))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','lock','run','resume']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--static-manifest');p.add_argument('--authorize-generation-calls',type=int);p.add_argument('--authorize-judge-calls',type=int);x=p.parse_args();root=x.root.resolve();q,a,ms=load(root,x.action=='self-test')
    if x.action=='self-test':self_test(q,a,ms)
    elif x.action=='lock':lock(root,q,a,ms)
    else:req(x.static_manifest and x.authorize_generation_calls is not None and x.authorize_judge_calls is not None,'Explicit authorization required');run(root,q,a,ms,x.static_manifest,x.authorize_generation_calls,x.authorize_judge_calls,x.action=='resume')
if __name__=='__main__':main()
