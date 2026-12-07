#!/usr/bin/env python3
"""H12b.2c: prospective finite-cohort decision calibration.
Three inference stages, explicit decision lock, split labels parsed only at finalization.
Local Ollama, manual blinded atomic scoring, no retries, no Step26D access.
"""
from __future__ import annotations
import argparse, base64, collections, fcntl, hashlib, importlib.util, json, os, random, sys, tempfile, time
from pathlib import Path
import numpy as np

P='bamo-h12-decision-calibration-v1'; BASE=Path('results/memgallery')
POOL=BASE/'h12_decision_calibration_pool_v1'; LOCK=BASE/'h12_decision_calibration_lock_v1'; OUT=BASE/'h12_decision_calibration_run_v1'
POOL_MAN='cec65524660357fff2ad87a60ca5f51dd3339a141c2533c9a7ffdaa3b5596cbe'; POOL_SUM='e2452ff295df38d291e4a2bbfe60ba7c416fe8b98f003644df485e37bceacae5'; ANN='a1ae72e1e4f95af7844aa989ad20055e3eccd791403122d0a55c877d48ffacd9'; ROLE='be465ae2c1d6c1cea0351d11c2ee362e6d79b631bc53f7a6cc6451be0b616d86'; SPLIT='33a535d567e7abb79167eaf21dae28def94ae18db35cdca0cd7c349c0cb041d6'; LOCK_SHA='fde6331a24ed69bce353eca829cb39a2e77c4d5308971b8e4ba9b477d2d9999e'
PINS={'runner':('h11/run_h11d_real_scale_acquisition.py','4c9b1494ec7e775ec14dab084132496f4a06ff1fe81ed6df2e91f3cbc0cf8b47'),'solver':('h11/benchmark_h11d_scalable_certificate.py','881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31'),'h7':('h8/prepare_h7_allocation_pools.py','202771d5ad6abd43eaaf72c1e61d64418ae42ed0e686f3cb34484f3fbe21c56b'),'prep':('h12/prepare_h12_decision_calibration.py','651f919f20a9dc7e41ef7c0df53e84288284868baa76cc8c9de25aaabdae5352')}
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'; OPTIONS=dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512)
EPS=1e-10; RHO=.5; MAX=240; METHODS=('box','target_only','all_L','quality_residual'); ENV={'D':(0.,0.),'L':(-1.,1.),'M':(-1.,0.)}; CLOSED={'scored','failed','context_flagged','interrupted'}; NAMES=('anchor','support','heldout')
RULE='Judge the single requested visual fact using the fixed reference and scoring key. yes: correct fact, including semantic paraphrases; no: wrong, absent, contradicted or explicitly insufficient answer; uncertain: genuinely ambiguous answer. Do not infer allocation or method. A single atomic fact is binary, with uncertain represented by [0,1].'

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write((json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,p)
def helpers(root,reference=None):
    out={}
    for k,(rel,pin) in PINS.items():
        p=root/'experiments/memgallery'/rel if reference is None else Path(reference)/Path(rel).name
        req(digest(p)==pin,'Helper hash mismatch '+str(p));spec=importlib.util.spec_from_file_location('h12_'+k,p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);out[k]=m
    req(out['h7'].MODEL==MODEL and out['h7'].DIGEST==DIGEST and out['h7'].OPTIONS==OPTIONS,'Model options changed')
    return out

def verify_dir(p,pin=None):
    if pin:req(digest(p/'manifest.json')==pin,'Manifest pin '+str(p))
    m=read(p/'manifest.json');req(m=={f.relative_to(p).as_posix():digest(f) for f in p.rglob('*') if f.is_file() and f!=p/'manifest.json'},'Manifest mismatch '+str(p));return m

def probes_from(path,eps,role):
    rows=read(path);req(len(rows)==24,'Probe count');q={a:[] for a in eps}
    for r in rows:
        a=r['episode_alias'];e=eps[a];i=r['image_id'];j=int(i[1:])-1
        req(r['role']==role and i in e['targets'] and e['history']['images'][j]['image_id']==i and r['original_sha256']==e['history']['images'][j]['sha256'],'Probe target mismatch')
        req(r['probe_id']==f'{a}__{i}__p{r["slot"]:02d}' and r['slot'] in (1,2) and r['question']==f'For historical image {i}, {r["standalone_question"][:1].lower()+r["standalone_question"][1:]}' and all(k in r['reference_answer'] for k in r['scoring_key']),'Probe schema mismatch')
        q[a].append(r)
    for a,rs in q.items():
        rs.sort(key=lambda r:r['image_id']);req([r['image_id'] for r in rs]==eps[a]['targets'],'Probe inventory')
    return q

def inputs(root,h):
    pool=root/POOL;lock=root/LOCK;verify_dir(pool,POOL_MAN);lm=verify_dir(lock);req(digest(pool/'summary.json')==POOL_SUM,'Pool summary mismatch')
    s=read(lock/'summary.json');expect=dict(status='decision_calibration_split_locked',protocol=P,pool_manifest_sha256=POOL_MAN,pool_summary_sha256=POOL_SUM,annotation_sha256=ANN,script_sha256=LOCK_SHA,split_drawn=True,semantic_gate_passed=True,eligible_episode_count=12,eligible_support_probes=24,eligible_heldout_probes=24,calibration_episode_count=9,test_episode_count=3,rank=9,alpha=.1,future_max_physical_calls=MAX,model_calls=0,reward_calls_authorized=0,role_assignment_sha256=ROLE,split_sha256=SPLIT,target_qa_fields_used=0,validation_test_dialogue_files_opened=0,independent_review=False)
    for k,v in expect.items():req(s.get(k)==v,'Lock summary mismatch '+k)
    req(lm['role_assignment_private.json']==ROLE and lm['episode_split_private.json']==SPLIT,'Randomization pin mismatch')
    # Manifest verification hashes the private files as opaque bytes; their JSON is not parsed here.
    ann=read(lock/'annotations_and_review.json');req(sha(canon(ann))=='a819265f300f9e5ce0f9a573b6841acb47ccc1842a9eb7811b659d6a662ba221' and len(ann['rows'])==48,'Annotation inventory')
    # The role-free annotation file contains both candidate facts. Verify support text only; do not parse the heldout-role or episode-split mapping here.
    design=read(pool/'design_protocol.json');req(design['protocol']==P and design['policy']['primary']=='quality_residual' and design['policy']['rho']==RHO and {r['group'][0]:tuple(r['delta']) for r in design['policy']['quality_residual']}==ENV and design['model']['options']==OPTIONS and design['model']['digest']==DIGEST,'Design mismatch')
    fam=read(pool/'candidate_families.json');targets=read(pool/'target_panel_private.json');eps={}
    expected=[f'h12ep{i:02d}' for i in range(1,13)];req(s['eligible_episodes']==expected and sorted(fam)==sorted(targets)==expected,'Episode inventory')
    for a in expected:
        hist=read(pool/a/'history.json');arms=read(pool/a/'allocations.json');f=fam[a];cal=read(pool/a/'calibration_states.json');req(h['prep'].candidate_family(hist,arms)==f,'Candidate family changed '+a);m=len(hist['images']);A=[r['allocation'] for r in f['candidates']];cost={r['allocation']:r['memory_bytes'] for r in f['candidates']};req(len(A)==4 and A==sorted(A,key=lambda z:(cost[z],z)) and len(targets[a])==2 and targets[a]==sorted(set(targets[a])),'Candidate inventory')
        for i in targets[a]:
            j=int(i[1:])-1;req(cal[i]==['D'*j+v+'D'*(m-j-1) for v in 'DLM'],'Anchor states changed')
        eps[a]=dict(history=hist,A=A,cost=cost,budget=f['budget_bytes'],cal=cal,targets=targets[a],all_L=f['all_L'])
    support=probes_from(lock/'locked_support_probes.json',eps,'support');by={(r['annotation_id'],r['slot']):r for r in ann['rows']}
    for rs in support.values():
        for q in rs:
            r=by[q['annotation_id'],q['slot']];req(r['review']['verdict']=='pass' and q['standalone_question']==r['question'] and q['reference_answer']==r['reference_answer'] and q['scoring_key']==r['scoring_key'],'Support annotation mismatch')
    pins=dict(pool_manifest=POOL_MAN,pool_summary=POOL_SUM,lock_manifest=digest(lock/'manifest.json'),lock_summary=digest(lock/'summary.json'),role_assignment=ROLE,episode_split=SPLIT,script=digest(Path(__file__)),helpers={k:v[1] for k,v in PINS.items()})
    return eps,support,pins

def heldout_inputs(root,eps,support):
    q=probes_from(root/LOCK/'locked_heldout_probes_private.json',eps,'heldout');ann=read(root/LOCK/'annotations_and_review.json');by={(r['annotation_id'],r['slot']):r for r in ann['rows']}
    for a,rs in q.items():
        for j,r in enumerate(rs):
            v=by[r['annotation_id'],r['slot']];req(r['slot']!=support[a][j]['slot'] and v['review']['verdict']=='pass' and r['standalone_question']==v['question'] and r['reference_answer']==v['reference_answer'] and r['scoring_key']==v['scoring_key'],'Heldout annotation mismatch')
    return q

def cid(role,a,z,j):return f'{role}__{a}__{z}__q{j:02d}'
def decode(x):r,a,z,j=x.split('__');return r,a,z,int(j[1:])
def stage_cells(eps,stage):
    cells=[]
    for a,e in sorted(eps.items()):
        for j,i in enumerate(e['targets']):
            cal=e['cal'][i]
            if stage==0:cells.extend(cid('S',a,z,j) for z in cal)
            elif stage==1:cells.extend(cid('S',a,z,j) for z in e['A'] if z not in cal)
            elif stage==2:cells.extend(cid('T',a,z,j) for z in e['A'])
            else:raise ValueError('Invalid stage')
    return cells

def interval(v):
    req(v in ('yes','no','uncertain'),'Invalid judgment');return {'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[v]
def iv(st,x):
    r=st['records'][x];req(r['status'] in CLOSED,'Unclosed reward '+x);return r['reward_interval']
def certificate(Y,solver):
    Y=np.asarray(Y,float);req(Y.shape==(4,2,2),'Candidate reward shape');v,_=solver.solve(Y[:,:,0],Y[:,:,1],np.array([.5,.5]),RHO);return np.clip(v,0,1)
def predict_matrix(e,a,st,method):
    req(method in METHODS,'Method');Y=[]
    for z in e['A']:
        row=[]
        for j,i in enumerate(e['targets']):
            t=int(i[1:])-1;s=z[t];anchor=e['cal'][i]['DLM'.index(s)];l,u=iv(st,cid('S',a,anchor,j))
            if z==anchor or method=='target_only':v=[l,u]
            elif method in ('box','all_L'):v=[0,1]
            else:lo,hi=ENV[s];v=[max(0.,l+lo),min(1.,u+hi)]
            row.append(v)
        Y.append(row)
    return Y

def decisions(eps,st,solver):
    req(st['stages']==[dict(number=0,name='anchor',status='closed',cells=stage_cells(eps,0))] and set(st['records'])==set(stage_cells(eps,0)),'Decision must use anchors only')
    rows=[]
    for a,e in sorted(eps.items()):
        for method in METHODS:
            Y=predict_matrix(e,a,st,method);v=certificate(Y,solver);idx=e['A'].index(e['all_L']) if method=='all_L' else int(np.flatnonzero(v<=v.min()+EPS)[0]);z=e['A'][idx]
            rows.append(dict(episode_alias=a,method=method,allocation=z,index=idx,memory_bytes=e['cost'][z],budget_bytes=e['budget'],candidate_allocations=e['A'],predicted_intervals=Y,candidate_certificates=v.tolist(),C_pred=float(v[idx]),conditional_model='box' if method=='all_L' else method))
    return rows

def anchor_snapshot(eps,st):return {x:st['records'][x] for x in stage_cells(eps,0)}
def seal_decisions(out,eps,st,solver):
    req(st.get('decision_sha256') is None,'Decision lock already exists');rows=decisions(eps,st,solver);doc=dict(protocol=P,plan_id=st['plan_id'],anchor_records_sha256=sha(canon(anchor_snapshot(eps,st))),decisions=rows,scope='Four candidates, support singleton anchors only. all_L fixed arm evaluated with independent box. No split labels or nonanchor/heldout outcomes.');path=out/'decision_lock.json'
    if path.exists():req(read(path)==doc,'Existing decision file differs from recomputation')
    else:save(path,doc)
    st['decision_sha256']=digest(path);save(out/'state.json',st);return doc

def verify_decisions(out,eps,st,solver):
    req(st.get('decision_sha256') and digest(out/'decision_lock.json')==st['decision_sha256'],'Decision lock missing or changed');d=read(out/'decision_lock.json');ar=anchor_snapshot(eps,st);req(d['plan_id']==st['plan_id'] and d['anchor_records_sha256']==sha(canon(ar)),'Anchor snapshot changed')
    mock=dict(stages=[dict(number=0,name='anchor',status='closed',cells=stage_cells(eps,0))],records=ar);req(d['decisions']==decisions(eps,mock,solver),'Decision recomputation mismatch');return d

def validate(st,eps,out):
    req(st['protocol']==P and len(st['stages'])<=3 and len(st['records'])<=MAX,'Ledger limit');seen=set()
    for k,b in enumerate(st['stages']):
        req(b['number']==k and b['name']==NAMES[k] and b['cells']==stage_cells(eps,k) and b['status'] in ('queued','awaiting_scores','closed') and (k==len(st['stages'])-1 or b['status']=='closed'),'Stage order or scope')
        req(not seen.intersection(b['cells']),'Repeated cell');seen.update(b['cells'])
        for x in b['cells']:
            r=st['records'][x];req(r['status'] in CLOSED|{'queued','started','answered'},'Record status')
            if b['status']=='closed':req(r['status'] in CLOSED,'Unclosed stage')
            if 'raw_sha256' in r:req(digest(out/'raw'/f'{x}.json')==r['raw_sha256'],'Raw hash mismatch')
            if r['status']=='scored':req(r['reward_interval']==interval(r['judgment']),'Score mismatch')
            elif r['status'] in CLOSED:req(r['reward_interval']==[0,1],'Unknown interval mismatch')
    req(seen==set(st['records']),'Orphan record');req(len(st['stages'])<=1 or st.get('decision_sha256'),'Evaluation started before decisions')

def start_stage(st,eps,out,k):
    req(k==len(st['stages']) and k<3 and (not k or st['stages'][-1]['status']=='closed'),'Stage transition');req(k==0 or st.get('decision_sha256'),'Decisions must be locked first');cells=stage_cells(eps,k);req(len(cells)<= (72,72,96)[k] and not set(cells)&set(st['records']) and len(st['records'])+len(cells)<=MAX,'Call cap');b=dict(number=k,name=NAMES[k],status='queued',cells=cells);st['stages'].append(b);st['records'].update({x:dict(status='queued') for x in cells});save(out/'state.json',st);return b

def question(x,support,heldout):
    role,a,z,j=decode(x);return (support if role=='S' else heldout)[a][j]
def payload(root,eps,x,q,h7):
    _,a,z,j=decode(x);hist=eps[a]['history'];ids=[];imgs=[]
    for im,s in zip(hist['images'],z):
        if s=='D':continue
        lv=im['levels'][s];raw=(root/POOL/a/lv['asset']).read_bytes();req(sha(raw)==lv['sha256'] and len(raw)==lv['bytes'],'Image payload mismatch');ids.append(im['image_id']);imgs.append(base64.b64encode(raw).decode('ascii'))
    msg=dict(role='user',content=h7.render(hist['rounds'],hist['rounds'],ids,q['question']))
    if imgs:msg['images']=imgs
    return dict(model=MODEL,stream=False,think=False,messages=[msg],options=OPTIONS)
def scoring_key(q,answer):return sha(canon({k:q[k] for k in ('question','reference_answer','scoring_key')}|{'answer':answer}))
def packet(st,b,support,heldout):
    ids=[x for x in b['cells'] if st['records'][x]['status'] in ('answered','scored')];random.Random(20261204+b['number']).shuffle(ids);mapping={f'R{i:03d}':x for i,x in enumerate(ids,1)};answers=[]
    for rid,x in mapping.items():
        q=question(x,support,heldout);answers.append(dict(response_id=rid,question=q['question'],reference_answer=q['reference_answer'],scoring_key=q['scoring_key'],answer=st['records'][x]['answer']))
    p=dict(protocol=P,batch=b['number'],scoring_rule=RULE,answers=answers);p['packet_id']=sha(canon(p));return p,mapping

def run_stage(root,eps,st,b,out,support,heldout,h,limit):
    req(b['status']=='queued' and not any(r['status']=='started' for r in st['records'].values()),'Use recover for interrupted call or score open packet');issued=0
    if any(st['records'][x]['status']=='queued' for x in b['cells']):h['runner'].health()
    for x in b['cells']:
        r=st['records'][x]
        if r['status']!='queued':continue
        if issued>=limit:break
        body=payload(root,eps,x,question(x,support,heldout),h['h7']);r.update(status='started',request_sha256=sha(canon(body)));save(out/'state.json',st);issued+=1;t=time.monotonic()
        try:
            raw=h['runner'].api('/api/chat',body);rp=out/'raw'/f'{x}.json';save(rp,raw);r['raw_sha256']=digest(rp);pt=raw.get('prompt_eval_count');gt=raw.get('eval_count');ans=raw.get('message',{}).get('content');req(raw.get('model')==MODEL and raw.get('done') is True and isinstance(ans,str) and ans.strip() and type(pt) is int and type(gt) is int and pt>=0 and gt>=0,'Response contract');flag=pt==0 or pt>=7680 or pt+gt>=8192 or gt>=512 or raw.get('done_reason')!='stop';r.update(status='context_flagged' if flag else 'answered',answer=ans,prompt_tokens=pt,generated_tokens=gt,done_reason=raw.get('done_reason'))
            if flag:r['reward_interval']=[0,1]
        except Exception as e:r.update(status='failed',error=repr(e),reward_interval=[0,1])
        r['seconds']=time.monotonic()-t;save(out/'state.json',st);print(x,r['status'],flush=True)
        if r['status']!='answered':print('Anomaly retained as [0,1]. No retry. Use run to continue queued cells.',flush=True);return
    if any(st['records'][x]['status']=='queued' for x in b['cells']):return
    p,m=packet(st,b,support,heldout);bd=out/f'batch_{b["number"]:02d}'
    if m:save(bd/'scoring_packet.json',p);save(bd/'mapping_private.json',m);b['status']='awaiting_scores';print('Upload only:',bd/'scoring_packet.json',flush=True)
    else:b['status']='closed'
    save(out/'state.json',st)

def ingest(st,b,out,support,heldout,path):
    req(b['status']=='awaiting_scores','No open scoring packet');p,m=packet(st,b,support,heldout);bd=out/f'batch_{b["number"]:02d}';req(read(bd/'scoring_packet.json')==p and read(bd/'mapping_private.json')==m,'Packet changed');d=read(path);req(d['protocol']==P and d['packet_id']==p['packet_id'] and isinstance(d['reviewer'],str) and d['reviewer'].strip(),'Score provenance');rr={r['response_id']:r for r in d['rows']};req(len(rr)==len(d['rows'])==len(m) and set(rr)==set(m),'Score inventory');known={}
    for x,r in st['records'].items():
        if r['status']=='scored':
            key=scoring_key(question(x,support,heldout),r['answer']);req(key not in known or known[key]==r['judgment'],'Previous score inconsistency');known[key]=r['judgment']
    updates={}
    for rid,x in m.items():
        row=rr[rid];req(isinstance(row['notes'],str) and row['notes'].strip(),'Missing score note');v=row['judgment'];r=st['records'][x];key=scoring_key(question(x,support,heldout),r['answer']);req(key not in known or known[key]==v,'Identical answer scored inconsistently');known[key]=v;updates[x]=dict(status='scored',reward_interval=interval(v),judgment=v,notes=row['notes'],reviewer=d['reviewer'],packet_id=p['packet_id'])
    save(bd/'score_decisions.json',d)
    for x,r in updates.items():st['records'][x].update(r)
    b['status']='closed';save(out/'state.json',st)

def potential_scores(eps,st,d,h):
    req(len(st['stages'])==3 and all(b['status']=='closed' for b in st['stages']),'All three stages must close');rows=[]
    for r in d['decisions']:
        a=r['episode_alias'];e=eps[a];S=[[iv(st,cid('S',a,z,j)) for j in range(2)] for z in e['A']];T=[[iv(st,cid('T',a,z,j)) for j in range(2)] for z in e['A']];i=r['index'];cs=float(certificate(S,h['solver'])[i]);ct=float(certificate(T,h['solver'])[i]);cp=r['C_pred'];scores=h['prep'].nonconformity(cp,cs,ct);rows.append(dict(episode_alias=a,method=r['method'],allocation=r['allocation'],memory_bytes=r['memory_bytes'],C_pred=cp,C_S=cs,C_T=ct,support_exact=all(l==u for row in S for l,u in row),heldout_exact=all(l==u for row in T for l,u in row),support_intervals=S,heldout_intervals=T,**scores))
    return rows

def calibrate(rows,split,prep):
    order=split['realized_order'];cal=split['calibration_episodes'];test=split['test_episodes'];eps=sorted({r['episode_alias'] for r in rows});req(len(order)==len(set(order))==12 and sorted(order)==eps and cal==order[:9] and test==order[9:] and split['execution_order']==eps and split['alpha']==.1 and split['rank']==9,'Split inventory');primary=[r for r in rows if r['method']=='quality_residual'];req(len(primary)==12,'Primary scores');q,k,ok=prep.rank_threshold([r['score'] for r in primary if r['episode_alias'] in cal]);req(k==9 and ok,'Rank');q2=min(1.,sorted(r['decomposed_score'] for r in primary if r['episode_alias'] in cal)[8]);out=[]
    for r in rows:
        r=dict(r);a=r['episode_alias'];r['split']='calibration' if a in cal else 'test';r['raw_covered']=r['C_T']<=r['C_pred']+EPS
        if r['method']=='quality_residual':
            r['calibrated_certificate']=min(1.,r['C_pred']+q);r['calibrated_covered']=r['C_T']<=r['calibrated_certificate']+EPS;r['nonvacuous']=r['calibrated_certificate']<1-EPS;r['decomposed_calibrated_certificate']=min(1.,r['C_pred']+q2)
        out.append(r)
    metrics={}
    for method in METHODS:
        r=[x for x in out if x['method']==method and x['split']=='test'];v=dict(test_episodes=len(r),mean_C_pred=float(np.mean([x['C_pred'] for x in r])),mean_C_S=float(np.mean([x['C_S'] for x in r])),mean_C_T=float(np.mean([x['C_T'] for x in r])),raw_covered=sum(x['raw_covered'] for x in r),heldout_exact=sum(x['heldout_exact'] for x in r))
        if method=='quality_residual':v.update(calibrated_covered=sum(x['calibrated_covered'] for x in r),nonvacuous=sum(x['nonvacuous'] for x in r),mean_calibrated=float(np.mean([x['calibrated_certificate'] for x in r])))
        metrics[method]=v
    return out,dict(alpha=.1,rank=k,threshold=q,decomposed_threshold=q2,calibration_count=len(cal),test_count=len(test),test_metrics=metrics,scope='90% marginal over randomized finite cohort split and uniformly selected test member under fixed split-independent potential scores; not simultaneous, population, or full-lattice coverage. Test counts descriptive.')

def summary(st,out):
    r=st['records'];s=dict(protocol=P,status='calibration_complete' if st.get('final_sha256') else 'decision_calibration_in_progress',plan_id=st['plan_id'],decision_locked=bool(st.get('decision_sha256')),physical_records=len(r),physical_attempts=sum(x['status']!='queued' for x in r.values()),record_statuses=dict(collections.Counter(x['status'] for x in r.values())),stages=[dict(number=b['number'],name=b['name'],status=b['status'],cells=len(b['cells'])) for b in st['stages']],cost={k:dict(known_sum=sum(x.get(k,0) for x in r.values()),missing_or_unknown=sum(x['status']!='queued' and k not in x for x in r.values())) for k in ('prompt_tokens','generated_tokens','seconds')},annotation_review_labor_seconds=None,scoring_labor_seconds=None,independent_review=False,context_certified=False,target_qa_fields_used=0,validation_test_dialogue_files_opened=0)
    if st.get('final_sha256'):req(digest(out/'calibration_result.json')==st['final_sha256'],'Final result changed');s.update(read(out/'calibration_result.json')['metrics'])
    save(out/'summary.json',s)
    if st.get('final_sha256'):save(out/'manifest.json',{f.relative_to(out).as_posix():digest(f) for f in out.rglob('*') if f.is_file() and f.name not in ('.lock','manifest.json')})
    return s

def self_test(h):
    # Synthetic reward ledger only. No pool/private split or network access.
    eps={}
    for n in range(1,13):
        a=f'h12ep{n:02d}';eps[a]=dict(A=['DDD','LLL','MLD','DMM'],cost={'DDD':0,'LLL':3,'MLD':4,'DMM':5},budget=5,targets=['i001','i002'],cal={'i001':['DDD','LDD','MDD'],'i002':['DDD','DLD','DMD']},all_L='LLL')
    rng=np.random.default_rng(20261204);support={a:[dict(question=f'{a} support {j}',reference_answer='Yes.',scoring_key=['Yes']) for j in range(2)] for a in eps};heldout={a:[dict(question=f'{a} heldout {j}',reference_answer='Yes.',scoring_key=['Yes']) for j in range(2)] for a in eps}
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);st=dict(protocol=P,plan_id='mock',records={},stages=[]);b=start_stage(st,eps,out,0);req(len(b['cells'])==72,'Anchor cap')
        # Verify gate before scores/lock; no new observation may enter decision input.
        try:start_stage(st,eps,out,1)
        except ValueError:pass
        else:raise AssertionError('Unlocked evaluation accepted')
        for x in b['cells']:st['records'][x].update(status='answered',answer='Yes.' if rng.integers(2) else 'No.')
        p,m=packet(st,b,support,None);save(out/'batch_00/scoring_packet.json',p);save(out/'batch_00/mapping_private.json',m);b['status']='awaiting_scores';dec=dict(protocol=P,packet_id=p['packet_id'],reviewer='mock',rows=[dict(response_id=k,judgment='yes' if st['records'][x]['answer']=='Yes.' else 'no',notes='synthetic only') for k,x in m.items()]);save(out/'mock.json',dec);ingest(st,b,out,support,None,out/'mock.json');validate(st,eps,out);d=seal_decisions(out,eps,st,h['solver']);req(len(d['decisions'])==48,'Decision count')
        for k in (1,2):
            b=start_stage(st,eps,out,k);req(len(b['cells'])==(72 if k==1 else 96),'Stage count')
            for x in b['cells']:
                v=int(rng.integers(2));st['records'][x].update(status='scored',judgment='yes' if v else 'no',reward_interval=[v,v])
            # Preserve one failed inference instead of dropping the episode.
            st['records'][b['cells'][0]]=dict(status='interrupted',reward_interval=[0,1]);b['status']='closed';validate(st,eps,out);req(verify_decisions(out,eps,st,h['solver'])==d,'Decision changed')
        req(len(st['records'])==240,'Physical budget');r=potential_scores(eps,st,d,h);req(len(r)==48 and not r[0]['support_exact'] and not r[0]['heldout_exact'],'Partial labels lost')
        for _ in range(40):
            order=list(eps);rng.shuffle(order);sp=dict(realized_order=order,calibration_episodes=order[:9],test_episodes=order[9:],execution_order=sorted(eps),alpha=.1,rank=9);rr,s=calibrate(r,sp,h['prep']);req(s['rank']==9 and len(rr)==48 and len([x for x in rr if x['split']=='test'])==12,'Calibration mismatch')
        # Tampering with the frozen anchor ledger is rejected.
        first=stage_cells(eps,0)[0];st['records'][first]['reward_interval']=[0,1]
        try:verify_decisions(out,eps,st,h['solver'])
        except ValueError:pass
        else:raise AssertionError('Changed anchors accepted')
    # Exercise inference wrapper with the real H7 renderer and a fake local API.
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);out=root/'mock';a='mock';x=cid('S',a,'DDD',0);y=cid('S',a,'DDD',1);z=cid('S',a,'LDD',0)
        asset=root/POOL/a/'images/test.bin';asset.parent.mkdir(parents=True);asset.write_bytes(b'mock image bytes');lv=dict(asset='images/test.bin',sha256=digest(asset),bytes=asset.stat().st_size)
        hist=dict(images=[dict(image_id=f'i{i:03d}',levels={'L':lv}) for i in range(1,4)],rounds=[dict(round_id='r001',user='Mock history',assistant='Mock reply',image_ids=['i001'])]);ee={a:dict(history=hist)}
        qq={a:[dict(question='First mock question?',reference_answer='Yes.',scoring_key=['Yes']),dict(question='Second mock question?',reference_answer='Yes.',scoring_key=['Yes'])]};b=dict(number=0,name='anchor',status='queued',cells=[x,y,z]);st=dict(records={w:dict(status='queued') for w in (x,y,z)})
        calls=[];runner=h['runner'];old_api,old_health=runner.api,runner.health
        def fake_api(endpoint,body):
            req(endpoint=='/api/chat' and body['options']==OPTIONS and body['model']==MODEL,'Mock API request');calls.append(body)
            if len(calls)==1:raise RuntimeError('mock error')
            return dict(model=MODEL,done=True,message={'content':'Yes.'},prompt_eval_count=120,eval_count=2,done_reason='stop')
        try:
            runner.api=fake_api;runner.health=lambda:None
            run_stage(root,ee,st,b,out,qq,None,h,MAX);req(st['records'][x]['status']=='failed' and st['records'][x]['reward_interval']==[0,1] and st['records'][y]['status']=='queued','Failure not retained')
            run_stage(root,ee,st,b,out,qq,None,h,MAX);req(len(calls)==3 and b['status']=='awaiting_scores' and len(calls[-1]['messages'][0]['images'])==1,'Mock resumed inference')
            pp,mm=packet(st,b,qq,None);req(len(mm)==2 and x not in mm.values() and all('reference_answer' not in c['messages'][0] for c in calls),'Blind packet or prompt leakage')
        finally:runner.api,runner.health=old_api,old_health
    print('H12b.2c self-test passed: 240 synthetic cells, stage gate, blind score ingestion, 48 frozen decisions, interrupted interval retention, 40 mock splits, anchor tamper rejection, mocked API failure/resume and real H7 rendering. No real inference or real split read.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['self-test','plan','run','score','lock-decisions','recover','status','finalize']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--reference-dir',type=Path);p.add_argument('--decisions',type=Path);p.add_argument('--limit',type=int,default=MAX);a=p.parse_args();root=a.root.resolve();h=helpers(root,a.reference_dir if a.command=='self-test' else None)
    if a.command=='self-test':self_test(h);return
    req(a.limit>0,'Positive limit required');eps,support,pins=inputs(root,h);out=root/OUT;plan=dict(protocol=P,pins=pins,model=MODEL,options=OPTIONS,rho=RHO,methods=list(METHODS),envelope=ENV,stage_limits=[72,72,96],actual_planned_cells=[len(stage_cells(eps,k)) for k in range(3)],physical_cap=MAX,all_L_prediction='independent box evaluated at fixed all-L',scoring_rule=RULE,execution_order=sorted(eps),scope='Split labels not parsed until finalization; no tuning.');plan=json.loads(canon(plan));pid=sha(canon(plan))
    if a.command=='plan':
        req(not out.exists(),'Plan already exists; use status');out.mkdir(parents=True);save(out/'plan.json',plan|{'plan_id':pid});save(out/'state.json',dict(protocol=P,plan_id=pid,records={},stages=[]));print(json.dumps(plan|{'plan_id':pid,'status':'plan_locked'},indent=2));return
    req(out.is_dir(),'Run plan first');req(read(out/'plan.json')==plan|{'plan_id':pid},'Plan/source changed')
    with (out/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);st=read(out/'state.json');req(st['plan_id']==pid,'State plan mismatch');validate(st,eps,out);d=verify_decisions(out,eps,st,h['solver']) if st.get('decision_sha256') else None
        if st.get('final_sha256'):req(a.command=='status','Terminal state; use status')
        if a.command=='lock-decisions':seal_decisions(out,eps,st,h['solver']);print('48 decisions locked; no evaluation rewards read.')
        elif a.command=='recover':
            for r in st['records'].values():
                if r['status']=='started':r.update(status='interrupted',reward_interval=[0,1],error='Interrupted call; charged, no retry')
            save(out/'state.json',st)
        elif a.command=='run':
            b=st['stages'][-1] if st['stages'] else None
            if b is None or b['status']=='closed':
                k=len(st['stages']);req(k<3,'All stages closed; use finalize');b=start_stage(st,eps,out,k)
            req(b['status']=='queued','Score current packet before running');heldout=heldout_inputs(root,eps,support) if b['number']==2 else None;run_stage(root,eps,st,b,out,support,heldout,h,a.limit)
        elif a.command=='score':
            req(a.decisions is not None and st['stages'],'--decisions required');b=st['stages'][-1];heldout=heldout_inputs(root,eps,support) if b['number']==2 else None;ingest(st,b,out,support,heldout,a.decisions)
        elif a.command=='finalize':
            req(d is not None,'Missing decision lock');rows=potential_scores(eps,st,d,h);pot=dict(protocol=P,decision_sha256=st['decision_sha256'],scores=rows);pp=out/'potential_scores.json'
            if pp.exists():req(read(pp)==pot,'Potential scores changed')
            else:save(pp,pot)
            # First parse of episode split; all decisions and potential scores now fixed.
            sp=root/LOCK/'episode_split_private.json';req(digest(sp)==SPLIT,'Split pin');split=read(sp);rr,metrics=calibrate(rows,split,h['prep']);save(out/'calibration_result.json',dict(protocol=P,potential_scores_sha256=digest(pp),split_sha256=SPLIT,split=split,rows=rr,metrics=metrics));st['final_sha256']=digest(out/'calibration_result.json');save(out/'state.json',st)
        validate(st,eps,out);print(json.dumps(summary(st,out),indent=2))
if __name__=='__main__':main()
