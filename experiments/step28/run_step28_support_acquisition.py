#!/usr/bin/env python3
"""Step28C.1: prospective support-only acquisition. No official QA reader.
Run from BAMO root with PYTHONPATH=. . Score packets require semantic review.
All stages are reserved before inference; no retries of attempted cells.
"""
from __future__ import annotations
import argparse, base64, collections, contextlib, dataclasses, hashlib, importlib.util, io, json, os, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np

P='bamo-step28-support-execution-v1'
LOCK=Path('results/step28/support_annotation_lock_v1')
MEDIA=Path('results/step28/history_preflight_v1')
OUT=Path('results/step28/support_acquisition_v1')
LOCK_PIN='56508db8a874baddb6f7f1736e935019bbf664c198ba3672f2e965fbf538bcfd'
MEDIA_PIN='8936270e5ef85119ea1989b4ca8a80282c96aea558019d9de76f107048be6dda'
PRE_PIN='b2c7d588411f451ed2f4af6076b7c106b776e2678755a0bcbf19fdf41022f355'
COHORT_PIN='95dfc5b5ed8b42778c36e3395130092a2a98f7795f8bceee41b30a34f3426727'
SUPPORT_PIN='dd913802dcd8101ca510b593e9b3152386109e5011250031857bd9a2a15ecdb8'
ALGO_PIN='b78664561caf5a171e3f3d4412a5a7057c36f7e5a610bc165feb69bccb8b50eb'
CROSS_PIN='f69f4248bdd7a8e6ea283c9a9d8a54cd04e33b2013b23cef2b696915ac4fc1dc'
METHODS=('random','active_witness','coupled_expected_shared','exploration_only','reference_directed')
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
RUBRIC='Judge only the requested atomic visual fact. Accept semantic equivalents and correct paraphrases; incorrect, contradicted, absent or explicitly insufficient answers are no; genuinely ambiguous answers are uncertain. Keys are semantic guides, not substring matching.'
FINAL={'scored','uncertain','failed','interrupted','context_flagged'}


def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='wb',dir=p.parent,delete=False) as f:
        f.write(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n');f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,p)
def safe(s):
    p=Path(s);require(not p.is_absolute() and '..' not in p.parts and '\\' not in s,'Unsafe path');return p

def verify(d,pin):
    require(digest(d/'manifest.json')==pin,'Manifest pin mismatch: '+str(d));m=read(d/'manifest.json')
    for k,h in m.items():require(digest(d/safe(k))==h,'Member hash mismatch '+k)
    return m

def module(path,pin):
    require(digest(path)==pin,'Source pin mismatch '+str(path));s=importlib.util.spec_from_file_location('step28_'+path.stem,path);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def audit_lock(d):
    m=verify(d,LOCK_PIN);require(len(m)==7,'Annotation lock file count');s=read(d/'summary.json');c=read(d/'cohort.json');a=read(d/'support_annotations.json');p=read(d/'cohort_protocol.json')
    require(s['status']=='support_annotations_locked_protocol_pending' and s['episodes']==29 and s['support_slots']==s['semantic_self_review_pass']==88 and s['reward_calls_authorized']==s['official_qa_fields_used']==s['model_calls']==0,'Unexpected support lock')
    require(a['independent_review'] is False and a['scoring_rule']==RUBRIC and p['methods']==list(METHODS) and p['model']==MODEL and p['model_digest']==DIGEST and p['num_ctx']==32768 and p['num_predict']==512 and p['rho']==.5 and p['reference_margin']==1e-8 and p['seed']==2026 and p['temperature']==0 and p['think'] is False,'Protocol mismatch')
    rows=a['rows'];require(len(rows)==len({r['slot_id'] for r in rows})==len({r['image_sha256'] for r in rows})==88,'Support identity mismatch')
    require(all(r['status']=='OK' and r['review']['verdict']=='pass' and r['slot_id']==r['episode']+'__'+r['image_id'] for r in rows),'Semantic gate mismatch')
    require(len(c)==29 and sum(r['anchor_calls'] for r in c)==264 and sum(r['adaptive_calls'] for r in c)==224 and sum(r['allocations'] for r in c)==1377,'Cohort inventory mismatch')
    return c,rows,p

def imports(root):
    sys.path.insert(0,str(root))
    from bamo.policies.budget_allocator import BudgetAllocator
    from bamo.policies.utility_proposal import singleton_anchor_bounds,anchor_predictions
    from bamo.policies.reference_certificate import reference_relative_certificate
    return BudgetAllocator,singleton_anchor_bounds,anchor_predictions,reference_relative_certificate

def setup(root):
    c,rows,p=audit_lock(root/LOCK);media=root/MEDIA;verify(media,MEDIA_PIN)
    lock=root/'results/step28/source_inventory_v1/algorithm_lock.json';require(digest(lock)==ALGO_PIN,'Algorithm lock mismatch');pins=read(lock)['implementation_pins']
    for name,h in pins.items():require(digest(root/safe(name))==h,'Fixed algorithm mismatch '+name)
    extra={'experiments/step28/prepare_step28_history_preflight.py':PRE_PIN,'experiments/step28/lock_step28_cohort.py':COHORT_PIN,'experiments/step28/lock_step28_support_annotations.py':SUPPORT_PIN,'experiments/memgallery/h11/benchmark_h11d_cross_budget_acquisition.py':CROSS_PIN}
    for n,h in extra.items():require(digest(root/n)==h,'Fixed helper mismatch '+n)
    pre=module(root/'experiments/step28/prepare_step28_history_preflight.py',PRE_PIN)
    cp=module(root/'experiments/step28/lock_step28_cohort.py',COHORT_PIN)
    h11=root/'experiments/memgallery/h11';witness=module(h11/'replay_h11_certificate_acquisition.py',pins['experiments/memgallery/h11/replay_h11_certificate_acquisition.py']);dense=module(h11/'replay_h11c_coupled_acquisition.py',pins['experiments/memgallery/h11/replay_h11c_coupled_acquisition.py']);solver=module(h11/'benchmark_h11d_scalable_certificate.py',pins['experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py']);cross=module(h11/'benchmark_h11d_cross_budget_acquisition.py',CROSS_PIN)
    A,anchor,predict,ref=imports(root);episodes={}
    by=collections.defaultdict(list)
    for r in rows:by[r['episode']].append(r)
    for ep in c:
        alias=ep['alias'];h=read(media/'histories'/f'{alias}.json');arms=read(media/'histories'/f'{alias}_allocations.json');q=sorted(by[alias],key=lambda r:r['image_id']);n=len(q)
        require(n==ep['unique_images']==len(h['images']) and [(r['image_id'],r['image_sha256']) for r in q]==[(im['image_id'],im['sha256']) for im in h['images']],'Media/annotation binding mismatch '+alias)
        require([im['sha256'] for im in h['images']]==ep['original_hashes'],'Original hashes mismatch')
        names=[r['allocation'] for r in arms];costs=[r['memory_bytes'] for r in arms];require(arms==sorted(arms,key=lambda r:(r['memory_bytes'],r['allocation'])),'Noncanonical arm order')
        B,k,eligible=cp.budgets_for(arms,n);require(B==ep['budgets'] and k==ep['adaptive_calls'] and eligible==ep['eligible_adaptive_cells'] and ep['budget_weights']==[1/3]*3,'Budget mismatch '+alias)
        textbytes=len(pre.history_text(h).encode());require(all(cost==textbytes+sum(im['levels'][s]['bytes'] for im,s in zip(h['images'],arm)) for arm,cost in zip(names,costs)),'Cost recomputation mismatch')
        episodes[alias]=dict(meta=ep,h=h,q=q,arms=names,costs=costs)
    mods=dict(A=A,anchor=anchor,predict=predict,ref=ref,pre=pre,witness=witness,dense=dense,solver=solver,cross=cross,media=media)
    plan=dict(protocol=P,script_sha256=digest(__file__),support_lock_manifest_sha256=LOCK_PIN,media_manifest_sha256=MEDIA_PIN,implementation_pins={**pins,**extra},model=MODEL,model_digest=DIGEST,num_ctx=32768,num_predict=512,temperature=0,seed=2026,think=False,rho=.5,reference_margin=1e-8,methods=list(METHODS),episode_ids=list(episodes),physical_support_cap=1384,logical_support_cap=2440,anchor_cap=264,adaptive_cap_per_method=224,scoring_rule=RUBRIC,score_labels={'yes':[1,1],'no':[0,0],'uncertain':[0,1]},scoring_review='Model-assisted semantic review; not independent; blind to method, allocation and quality; no automatic substring matching.',failure_rule='Any failed/interrupted/context-flagged call consumes its reservation and remains [0,1]. Empty completed answer is scored by rubric; generation length cap or near-context limit is flagged. No retries.',cache_rule='Exact episode/allocation/slot only, physical result may be shared only after all methods in that round independently reserve; no cross-episode cache.',selection_rule='One common anchor stage then synchronized adaptive rounds, no early stop except fixed cap. H11d.2 exact accelerated coupled objective; duplicate feasible prefix weights merged; original row order and 1e-10 numerical tie convention.',reporting_rule='Support: certified weight, certified improvement lower bound, fallback, memory, logical/physical calls and timings. No true support regret without full matrix. Official QA only after all decisions locked, paired gated/ungated and fixed reference; semantic correctness yes/no/uncertain; primary episode-equal mean across three budgets BAMO gated minus fixed reference; secondary matched acquisition baselines, ungated, memory and costs. No full heldout oracle or population certificate.',official_qa_fields_used=0,official_reward_calls_authorized=0,context_certified=False)
    return episodes,mods,plan


def allocator(e,mods):
    m=e['meta'];return mods['A'](e['arms'],e['costs'],m['budgets'],list(range(len(e['q']))),m['logical_calls_per_method'],weights=m['budget_weights'],rho=.5,margin=1e-8)

def cellkey(alias,req):return alias+'|'+req.allocation+'|'+str(req.task)

def reserve_record(alias,method,req,elapsed=0.):
    return dict(episode=alias,method=method,cell=cellkey(alias,req),request=dataclasses.asdict(req),selection_seconds=elapsed)

def settle(al,req,obs):
    require(obs['status'] in FINAL,'Unsettled observation')
    al.observe(req,*obs['interval'],status=obs['status'])

def pick_selector(method,al,prior,rng,mods):
    ends=np.searchsorted(al.costs,al.budgets,side='right');w=np.asarray(al.weights);n=int(ends[-1]);merged=collections.defaultdict(float)
    for k,z in zip(ends,w):merged[int(k)]+=float(z)
    ce=np.array(list(merged),int);cw=np.array(list(merged.values()),float)
    if method=='random':
        def pick(v):
            ij=np.argwhere(v.eligible);return tuple(map(int,ij[rng.integers(len(ij))]))
    elif method=='active_witness':
        def pick(v):return mods['witness'].witness(v.lower[:n],v.upper[:n],v.p,v.rho,ends,w,v.eligible[:n])
    elif method=='coupled_expected_shared':
        def pick(v):return mods['cross'].expected(v.lower[:n],v.upper[:n],v.p,v.rho,ce,cw,v.eligible[:n],prior[:n],mods['solver'])[0]
    elif method=='exploration_only':
        def pick(v):
            exposure=np.zeros(len(v.arms))
            for k,z in zip(ends,w):exposure[:k]+=z
            s=exposure[:,None]*v.p[None,:];best=np.max(s[v.eligible]);ij=np.argwhere(v.eligible & (s>=best-1e-10));rc=v.attempted.sum(axis=1);tc=v.attempted.sum(axis=0)
            return tuple(map(int,min(ij,key=lambda x:(rc[x[0]],tc[x[1]],x[0],x[1]))))
    else:
        require(method=='reference_directed','Unknown method');return None
    return pick

def replay(e,alias,method,mods,state):
    al=allocator(e,mods);rng=np.random.default_rng(e['meta']['random_seed']);prior=None
    for stage in state['stages']:
        for row in stage['requests']:
            if row['episode']!=alias or row['method'] not in ('common',method):continue
            old=row['request'];require(state['cells'][row['cell']]['status'] in FINAL,'Stage not settled')
            if old['phase']=='anchor':req=al.next_request()
            elif method=='random':
                # Preserve the exact RNG stream and verify selected index.
                req=al.next_request(pick_selector(method,al,prior,rng,mods))
            else:
                # Replay logged selections, not expensive lookahead or oracle.
                req=al.next_request(lambda v:(old['row'],old['task']))
            require(req is not None and (req.sequence,req.row,req.task,req.allocation,req.phase)==(old['sequence'],old['row'],old['task'],old['allocation'],old['phase']) and cellkey(alias,req)==row['cell'],'Replay reservation mismatch')
            settle(al,req,state['cells'][row['cell']])
            if prior is None and al.calibration_complete:
                L,U,_=al.evidence();l,u=mods['anchor'](al.arms,al.targets,L,U);prior=mods['predict'](al.arms,al.targets,L,U,l,u)
    return al,prior,rng

def decision_rows(alias,method,al,round_no):
    t=time.perf_counter();v=al.view();sec=time.perf_counter()-t;out=[]
    for d in v.decisions:
        for policy,ix,bound in [('certified',d.selected,d.selected_bound),('ungated',d.proposal,d.proposal_bound)]:
            require(ix in d.feasible,'Infeasible deployment')
            cert=ix!=d.reference and bound<=-al.margin
            if policy=='certified':require(ix==d.reference or cert,'Unsafe certified choice')
            out.append(dict(episode=alias,method=method,round=round_no,policy=policy,budget=d.budget,weight=d.weight,reference=al.arms[d.reference],proposal=al.arms[d.proposal],selected=al.arms[ix],memory_bytes=int(al.costs[ix]),signed_bound=float(bound),certified=bool(cert),fallback=bool(ix==d.reference),certified_count=d.certified_count,logical_calls=al.calls_used,policy_view_seconds=sec))
    return out

def queue_stage(episodes,mods,state):
    require(state['active_batch'] is None,'Score/import active batch first')
    require(not state['stages'] or all(state['cells'][r['cell']]['status'] in FINAL for r in state['stages'][-1]['requests']),'Previous stage not settled')
    r=len(state['stages']);rows=[];views=[]
    if r==0:
        for alias,e in episodes.items():
            al=allocator(e,mods)
            for _ in al.anchors:
                req=al.next_request();rows.append(reserve_record(alias,'common',req));al.abandon(req,status='uncertain') # scheduling only; not evidence
    else:
        for alias,e in episodes.items():
            for method in METHODS:
                al,prior,rng=replay(e,alias,method,mods,state);views.extend(decision_rows(alias,method,al,r-1))
                if al.calls_remaining==0:continue
                require(prior is not None,'Missing paid anchors')
                t=time.perf_counter();req=al.next_request(pick_selector(method,al,prior,rng,mods));elapsed=time.perf_counter()-t
                require(req is not None and req.phase=='adaptive','Missing adaptive reservation');rows.append(reserve_record(alias,method,req,elapsed))
    if r:state['checkpoints'].append(dict(round=r-1,rows=views))
    if not rows:
        state['complete']=True;return False
    for row in rows:
        key=row['cell']
        if key not in state['cells']:state['cells'][key]=dict(status='queued',first_stage=r)
    state['stages'].append(dict(round=r,requests=rows,selection_sha256=sha(canon(rows))))
    return True

def fresh(plan):return dict(protocol=P,plan_sha256=sha(canon(plan)),stages=[],cells={},checkpoints=[],batches=[],active_batch=None,complete=False)

def active_queued(state):
    if not state['stages']:return []
    return sorted({r['cell'] for r in state['stages'][-1]['requests'] if state['cells'][r['cell']]['status']=='queued'})

def prepare_body(key,episodes,mods,plan):
    alias,arm,task=key.split('|');e=episodes[alias];q=e['q'][int(task)];h=e['h'];imgs=[]
    require(arm in e['arms'],'Unknown allocation')
    for im,s in zip(h['images'],arm):
        if s=='D':continue
        level=im['levels'][s];b=(mods['media']/safe(level['asset'])).read_bytes();require(len(b)==level['bytes'] and sha(b)==level['sha256'],'Payload mismatch')
        imgs.append(base64.b64encode(b).decode())
    body=dict(model=plan['model'],messages=[dict(role='user',content=mods['pre'].render(h,arm,q['question'],alias),images=imgs)],stream=False,think=False,options=dict(temperature=0,seed=2026,num_ctx=32768,num_predict=512),keep_alive='5m')
    return body

def classify(raw):
    pt=raw.get('prompt_eval_count');gt=raw.get('eval_count');msg=raw.get('message',{});answer=msg.get('content')
    require(raw.get('model')==MODEL and raw.get('done') is True and type(pt) is int and pt>0 and type(gt) is int and 0<=gt<=512 and isinstance(answer,str),'Unexpected model response')
    flag=raw.get('done_reason')!='stop' or gt>=512 or pt+gt>=32768-1536
    return dict(status='context_flagged' if flag else 'awaiting_score',prompt_tokens=pt,generated_tokens=gt,done_reason=raw.get('done_reason'),answer_sha256=sha(answer.encode()),**({'interval':[0,1]} if flag else {}))

def run_batch(out,state,episodes,mods,plan,limit,call):
    require(not state['complete'],'Support acquisition complete')
    if state['active_batch'] is None:
        keys=active_queued(state)[:limit];require(keys,'No queued cells; advance after scores')
        state['active_batch']=dict(batch=len(state['batches']),stage=len(state['stages'])-1,keys=keys);save(out/'state.json',state)
    batch=state['active_batch'];bn=batch['batch'];packet_path=out/'packets'/f'packet_{bn:03d}.json'
    if packet_path.exists():
        if not read(packet_path)['items']:close_batch(out,state,dict(protocol=P,batch=bn,packet_sha256=digest(packet_path),reviewer='no scoreable outputs',independent_review=False,rows=[]))
        else:print('Score packet already exists:',packet_path)
        return
    mods['pre'].model_check(call)
    for key in batch['keys']:
        x=state['cells'][key]
        if x['status']=='started':
            x.update(status='interrupted',interval=[0,1])
            if (out/x['raw_file']).exists():x['raw_sha256']=digest(out/x['raw_file'])
            save(out/'state.json',state)
        if x['status']!='queued':continue
        body=prepare_body(key,episodes,mods,plan);rid=sha(key.encode());rawfile=f'raw/{rid}.json';x.update(status='started',request_sha256=sha(canon(body)),raw_file=rawfile,batch=bn);save(out/'state.json',state);t=time.monotonic()
        try:
            raw=call('/api/chat',body);save(out/rawfile,raw);x.update(raw_sha256=digest(out/rawfile));x.update(classify(raw));x['seconds']=time.monotonic()-t;save(out/'state.json',state)
            print(key,x['status'],x.get('prompt_tokens'),flush=True)
        except Exception as exc:
            x.update(status='failed',interval=[0,1],error_type=type(exc).__name__,seconds=time.monotonic()-t);save(out/'state.json',state);print('Failed; no retry. Re-run infer to continue remaining queued batch cells.',flush=True);return
    mods['pre'].model_check(call)
    # No method, allocation, quality, episode name or original image in packet.
    items=[]
    for key in batch['keys']:
        x=state['cells'][key]
        if x['status']!='awaiting_score':continue
        a,_,j=key.split('|');q=episodes[a]['q'][int(j)];raw=read(out/x['raw_file']);require(digest(out/x['raw_file'])==x['raw_sha256'],'Raw hash mismatch');answer=raw['message']['content']
        items.append(dict(item_id=sha((state['plan_sha256']+'|'+key).encode()),question=q['question'],reference_answer=q['reference_answer'],scoring_key=q['scoring_key'],answer=answer,answer_sha256=x['answer_sha256']))
    items.sort(key=lambda i:i['item_id']);packet=dict(protocol=P,batch=bn,plan_sha256=state['plan_sha256'],rubric=RUBRIC,items=items)
    save(packet_path,packet);print(json.dumps(dict(status='score_packet_ready',batch=bn,items=len(items),packet=str(packet_path),packet_sha256=digest(packet_path)),indent=2))
    # Empty packets can be closed without inventing score labels.
    if not items:close_batch(out,state,dict(protocol=P,batch=bn,packet_sha256=digest(packet_path),reviewer='no scoreable outputs',independent_review=False,rows=[]))

def close_batch(out,state,decisions):
    batch=state['active_batch'];require(batch is not None,'No active batch');bn=batch['batch'];path=out/'packets'/f'packet_{bn:03d}.json';packet=read(path)
    require(decisions['protocol']==P and decisions['batch']==bn and decisions['packet_sha256']==digest(path) and isinstance(decisions['reviewer'],str) and decisions['reviewer'].strip() and decisions['independent_review'] is False,'Score provenance mismatch')
    by={r['item_id']:r for r in decisions['rows']};items={r['item_id']:r for r in packet['items']};require(len(by)==len(decisions['rows']) and set(by)==set(items),'Missing, extra, or duplicate score rows')
    keys={sha((state['plan_sha256']+'|'+k).encode()):k for k in batch['keys'] if state['cells'][k]['status']=='awaiting_score'};require(set(keys)==set(items),'Packet state mismatch')
    for i,r in by.items():
        require(r['verdict'] in ('yes','no','uncertain') and r['answer_sha256']==items[i]['answer_sha256'] and isinstance(r['reason'],str) and r['reason'].strip(),'Invalid score')
        x=state['cells'][keys[i]];require(digest(out/x['raw_file'])==x['raw_sha256'] and sha(read(out/x['raw_file'])['message']['content'].encode())==r['answer_sha256'],'Answer hash mismatch')
    # Enforce consistency for identical response text on the same probe.
    prior={}
    for key,x in state['cells'].items():
        if 'verdict' in x:
            a,_,j=key.split('|');prior[(a,j,x['answer_sha256'])]=x['verdict']
    for i,r in by.items():
        a,_,j=keys[i].split('|');k=(a,j,r['answer_sha256']);require(k not in prior or prior[k]==r['verdict'],'Inconsistent scoring of identical probe/answer');prior[k]=r['verdict']
    for i,r in by.items():
        x=state['cells'][keys[i]];v=r['verdict'];x.update(status='uncertain' if v=='uncertain' else 'scored',interval={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[v],verdict=v,score_reason=r['reason'])
    require(all(state['cells'][k]['status'] in FINAL for k in batch['keys']),'Unfinished batch')
    sp=out/'scores'/f'scores_{bn:03d}.json';save(sp,decisions);state['batches'].append(dict(**batch,packet_sha256=digest(path),score_sha256=digest(sp)));state['active_batch']=None;save(out/'state.json',state)
    print(json.dumps(dict(status='batch_scored',batch=bn,scored=len(by),queued_remaining=len(active_queued(state))),indent=2))


def summary(state):
    counts=collections.Counter(x['status'] for x in state['cells'].values());logical=sum(len(s['requests']) if s['round'] else 5*len(s['requests']) for s in state['stages']);physical=len(state['cells'])-counts.get('queued',0)
    return dict(status='support_decisions_ready' if state['complete'] else 'support_acquisition_in_progress',stages=len(state['stages']),batches=len(state['batches']),logical_reserved=logical,unique_reserved=len(state['cells']),physical_attempts=physical,cache_savings_reserved=logical-len(state['cells']),statuses=dict(counts),current_stage_queued=len(active_queued(state)),active_batch=state['active_batch'],prompt_tokens_known=sum(x.get('prompt_tokens',0) for x in state['cells'].values()),generated_tokens_known=sum(x.get('generated_tokens',0) for x in state['cells'].values()),inference_seconds_known=sum(x.get('seconds',0) for x in state['cells'].values()),official_qa_fields_used=0,official_reward_calls_authorized=0,context_certified=False)

def validate_state(state,plan,out):
    require(state['protocol']==P and state['plan_sha256']==sha(canon(plan)),'State/plan mismatch')
    require(len(state['stages'])<=9 and len(state['cells'])<=plan['physical_support_cap'],'Stage or physical cap exceeded')
    known=set();seen=set()
    for i,s in enumerate(state['stages']):
        require(s['round']==i and s['selection_sha256']==sha(canon(s['requests'])),'Stage selection hash mismatch')
        for r in s['requests']:
            k=r['cell'];require(k in state['cells'],'Missing cell');known.add(k);t=(r['method'],k);require(t not in seen,'Duplicate logical request');seen.add(t)
            if i<len(state['stages'])-1:require(state['cells'][k]['status'] in FINAL,'Premature adaptive stage')
    require(known==set(state['cells']) and summary(state)['logical_reserved']<=plan['logical_support_cap'],'Ledger coverage or cap mismatch')
    for x in state['cells'].values():
        if 'raw_sha256' in x:require(digest(out/x['raw_file'])==x['raw_sha256'],'Raw provenance mismatch')
        if x['status'] in FINAL:require(x['interval'] in ([0,0],[1,1],[0,1]),'Invalid interval')
    scored_keys=set();batch_keys=set()
    for i,b in enumerate(state['batches']):
        pp=out/'packets'/f'packet_{i:03d}.json';sp=out/'scores'/f'scores_{i:03d}.json'
        require(b['batch']==i and digest(pp)==b['packet_sha256'] and digest(sp)==b['score_sha256'],'Batch provenance mismatch')
        packet=read(pp);sc=read(sp);require(packet['plan_sha256']==state['plan_sha256'] and packet['batch']==sc['batch']==i and sc['packet_sha256']==b['packet_sha256'],'Batch binding mismatch')
        keymap={sha((state['plan_sha256']+'|'+k).encode()):k for k in b['keys']}
        require(not batch_keys.intersection(b['keys']),'Duplicate physical batch membership');batch_keys.update(b['keys'])
        items={r['item_id']:r for r in packet['items']};labels={r['item_id']:r for r in sc['rows']}
        require(set(items)==set(labels) and set(items)<=set(keymap) and len(labels)==len(sc['rows']),'Score coverage mismatch')
        for item,lab in labels.items():
            k=keymap[item];x=state['cells'][k];v=lab['verdict'];require(v in plan.get('score_labels',{'yes':[1,1],'no':[0,0],'uncertain':[0,1]}),'Invalid score label')
            require(k not in scored_keys and x['batch']==i and x['verdict']==v and x['status']==('uncertain' if v=='uncertain' else 'scored') and x['interval']=={'yes':[1,1],'no':[0,0],'uncertain':[0,1]}[v] and x['answer_sha256']==lab['answer_sha256']==items[item]['answer_sha256'] and x['score_reason']==lab['reason'],'Score ledger mismatch')
            require(sha(items[item]['answer'].encode())==x['answer_sha256'],'Packet answer mismatch');scored_keys.add(k)
        require(all(state['cells'][k]['status'] in FINAL for k in b['keys']),'Closed batch incomplete')
    require(scored_keys=={k for k,x in state['cells'].items() if x['status'] in ('scored','uncertain')},'Unbound settled score')
    require(all(x['interval']==[0,1] for x in state['cells'].values() if x['status'] in ('failed','interrupted','context_flagged')),'Invalid failure interval')


def finish(out,state,plan,episodes,mods):
    require(state['complete'] and state['active_batch'] is None and all(x['status'] in FINAL for x in state['cells'].values()),'Not complete')
    require(summary(state)['logical_reserved']==plan['logical_support_cap'],'Incomplete logical cap')
    final=state['checkpoints'][-1]['rows'];require(len(final)==len(episodes)*len(METHODS)*3*2,'Final decision count mismatch')
    # Lock fixed reference separately: no paid acquisitions needed by this policy.
    refs=[]
    for alias,e in episodes.items():
        al=allocator(e,mods)
        for b,w,ix in zip(al.budgets,al.weights,al.references):refs.append(dict(episode=alias,method='fixed_reference',policy='fixed_reference',budget=b,weight=float(w),selected=al.arms[ix],memory_bytes=int(al.costs[ix])))
    # Reconstruct final decisions from the revealed evidence, independently of
    # stored checkpoint rows. Timings are intentionally excluded from equality.
    checked=[]
    for alias,e in episodes.items():
        for method in METHODS:
            al,_,_=replay(e,alias,method,mods,state);require(al.calls_remaining==0,'Final method cap mismatch');checked.extend(decision_rows(alias,method,al,len(state['stages'])-1))
    def without_time(rows):return [{k:v for k,v in x.items() if k!='policy_view_seconds'} for x in rows]
    require(without_time(checked)==without_time(final),'Final checkpoint recomputation mismatch')
    dest=out/'decision_lock';require(not dest.exists(),'Decision lock already exists')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        d=Path(tmp)/'lock';d.mkdir();save(d/'final_decisions.json',final+refs);save(d/'support_checkpoints.json',state['checkpoints']);save(d/'summary.json',summary(state));save(d/'provenance.json',dict(plan_sha256=digest(out/'plan.json'),state_sha256=digest(out/'state.json'),official_qa_fields_used=0,official_reward_calls_authorized=0));save(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir())});d.rename(dest)
    print(json.dumps(dict(status='support_decisions_locked',final_decisions=len(final)+len(refs),decision_manifest_sha256=digest(dest/'manifest.json')),indent=2))

@contextlib.contextmanager
def exclusive(out):
    lock=out/'execution.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:yield
    finally:lock.unlink()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','init','advance','infer','import-scores','status','finalize']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--limit',type=int,default=24);ap.add_argument('--scores',type=Path);args=ap.parse_args();root=args.root.resolve()
    if args.action=='self-test':selftest(root);return
    episodes,mods,plan=setup(root);out=root/OUT
    if args.action=='init':
        require(not out.exists(),'Execution output already exists; preserve it');out.mkdir(parents=True);save(out/'plan.json',plan);state=fresh(plan);queue_stage(episodes,mods,state);save(out/'state.json',state);print(json.dumps(summary(state),indent=2));return
    require(out.exists() and read(out/'plan.json')==plan,'Execution plan mismatch; do not change source or inputs after init')
    with exclusive(out):
        state=read(out/'state.json');validate_state(state,plan,out)
        if args.action=='advance':
            require(not state['complete'],'Already complete');queue_stage(episodes,mods,state);save(out/'state.json',state)
        elif args.action=='infer':
            require(1<=args.limit<=48,'Batch size must be 1..48');run_batch(out,state,episodes,mods,plan,args.limit,mods['pre'].api)
        elif args.action=='import-scores':
            require(args.scores is not None,'Supply --scores JSON');close_batch(out,state,read(args.scores))
        elif args.action=='finalize':finish(out,state,plan,episodes,mods)
        print(json.dumps(summary(state),indent=2))


def selftest(root):
    episodes,mods,plan=setup(root)
    synthetic_test(episodes,mods,plan)


def synthetic_test(episodes,mods,plan):
    # Use one real episode's metadata/history and payload binding, but a synthetic
    # response function. No Ollama, official QA or actual support reward inference.
    alias=next(a for a,e in episodes.items() if len(e['q'])==2);e=episodes[alias];eps={alias:e};testplan=dict(plan,episode_ids=[alias],physical_support_cap=e['meta']['anchor_calls']+5*e['meta']['adaptive_calls'],logical_support_cap=5*e['meta']['logical_calls_per_method'])
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);save(out/'plan.json',testplan);state=fresh(testplan);queue_stage(eps,mods,state);save(out/'state.json',state);calls=[];first=True
        def mock(path,body=None):
            nonlocal first
            if path=='/api/tags':return {'models':[{'name':MODEL,'digest':DIGEST}]}
            require(path=='/api/chat' and body['options']['num_ctx']==32768,'Mock request mismatch');calls.append(sha(canon(body)))
            if first:first=False;raise RuntimeError('Synthetic failed request')
            return dict(model=MODEL,done=True,done_reason='length' if len(calls)==4 else 'stop',prompt_eval_count=10000,eval_count=512 if len(calls)==4 else 1,message={'content':('synthetic yes','synthetic no','synthetic uncertain')[len(calls)%3]})
        while not state['complete']:
            while active_queued(state) or state['active_batch'] is not None:
                run_batch(out,state,eps,mods,testplan,3,mock);batch=state['active_batch']
                if batch is None:continue
                p=out/'packets'/f"packet_{batch['batch']:03d}.json"
                if not p.exists():continue
                packet=read(p);d=dict(protocol=P,batch=batch['batch'],packet_sha256=digest(p),reviewer='synthetic test',independent_review=False,rows=[dict(item_id=i['item_id'],answer_sha256=i['answer_sha256'],verdict=i['answer'].split()[-1],reason='synthetic test') for i in packet['items']]);
                bad={**d,'packet_sha256':'0'*64}
                try:close_batch(out,state,bad)
                except ValueError:pass
                else:raise AssertionError('Bad packet accepted')
                close_batch(out,state,d)
            validate_state(state,testplan,out);queue_stage(eps,mods,state);save(out/'state.json',state)
        require(len(calls)==len(state['cells'])==len(set(state['cells'])) and sum(x['status']=='failed' for x in state['cells'].values())==1,'Physical no-retry mismatch');require(summary(state)['logical_reserved']==testplan['logical_support_cap'],'Logical call mismatch');finish(out,state,testplan,eps,mods)
        print(json.dumps(dict(status='self_test_passed',synthetic_episode=alias,synthetic_attempts=len(calls),logical_calls=testplan['logical_support_cap'],synthetic_failure_preserved=True,synthetic_context_flag_preserved=sum(x['status']=='context_flagged' for x in state['cells'].values())==1,score_tamper_rejected=True,stages=len(state['stages']),model_calls=0,official_qa_fields_used=0)))

if __name__=='__main__':main()
