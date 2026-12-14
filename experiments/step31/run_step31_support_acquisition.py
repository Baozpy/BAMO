#!/usr/bin/env python3
"""Step31D.2b: prospective support-only experiment. Reuse pinned Step27/28 selectors.
No official QA text access, no full reward oracle. Lock before explicitly authorized calls.
Resume preserves all attempted requests; an intent without a receipt is never retried.
"""
from __future__ import annotations
import argparse, collections, dataclasses, fcntl, hashlib, importlib, importlib.util, itertools, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np

BASE=Path('results/step31'); LOCK=BASE/'worldmemarena_support_acquisition_protocol_v1'; RUN=BASE/'worldmemarena_support_acquisition_run_v1'
DESIGN=Path('results/step30/prospective_protocol_v1'); ANNOT=BASE/'worldmemarena_support_annotation_lock_v1'; COHORT=BASE/'worldmemarena_cohort_lock_v1'; IDENT=BASE/'worldmemarena_model_identity_v2'; PLAN=BASE/'worldmemarena_context_plan_v1'; JLOCK=BASE/'worldmemarena_judge_protocol_lock_v1'; SMOKE=BASE/'worldmemarena_judge_smoke_v1'
PINS={DESIGN:'1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445',ANNOT:'dec1477b8209aa4445ab2ebf741cc95bb91a7b71f4791574ff93c135378c3e30',COHORT:'428e079450dcef40ed9614f6652b055d4b658aaae6f93e5b71ad8c92c3328781',IDENT:'af247c0c6c3e800fb15937e841de5b9dd1c36adc49e00697b43528439d02e5c0',PLAN:'736a5745b329e7b423e1f69062180ea88e653358a9bf09225f88f6d8691de5dd',JLOCK:'684fc87779e77efaf3a7fedd60f22886ffe74d80e4b1ef7447c4d5b0149ecd27',SMOKE:'4dafcc70f73bcf345c7b9a041dfec118c74cb7564cefaa0923e9e7afe595228b'}
EXTRA={'experiments/step31/prepare_step31_context_plan_v3.py':'00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594','experiments/step31/prepare_step31_context_diagnostics.py':'b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006','experiments/step31/prepare_step31_model_identity_v2.py':'d94960482d26b8c84f1c45ddfe124beea88ffcb627d172371bf81308affdd55e','experiments/step31/lock_step31_judge_protocol.py':'1782d5166f6d76b6a352f42324e28e81ea2df778903a534573b94b19f424a813','experiments/step28/run_step28_support_acquisition.py':'881f49cb2828d01a7daf7ce2fc59fc3703bfe45c8523b7cad5fce3587ae8a715','experiments/memgallery/h11/benchmark_h11d_cross_budget_acquisition.py':'f69f4248bdd7a8e6ea283c9a9d8a54cd04e33b2013b23cef2b696915ac4fc1dc','experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py':'881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31'}
CORE={'bamo/policies/budget_allocator.py':'82d0f4d93163f1ac3955d5a8ca20159bb4697ea6fd9c1b5eaea35585f165d39d','bamo/policies/counterfactual_acquisition.py':'252e19b3faf7ed21af354e14aff8ce35ab3e201ff6f15f6a7619786ca30b99bb','bamo/policies/reference_certificate.py':'f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4','bamo/policies/utility_proposal.py':'c3a3ed6a63cfcff9242468778cf3481ff36ae4cce3130de86acb2bc2f0166871','experiments/step30/replay_step30b_strong_baselines.py':'a6c04aea298724ae614217c85805ee7e0275a2a4cb3db485de55a84851a11159'}
METHODS=('reference_directed','exploration_only','coupled_expected_shared'); TAGS=('qwen3.5:27b','gemma4:12b'); CAP=2529
ZERO=dict(official_qa_calls_authorized=0,qa_text_fields_accessed=0,official_reward_calls_authorized=0,network_downloads=0,context_truncation_certified=False)

def req(c,m):
    if not c:raise ValueError(m)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def journal(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(canon(x)+b'\n');f.flush();os.fsync(f.fileno())
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def module(root,rel,pin):
    p=root/rel;req(digest(p)==pin,'Source pin mismatch '+rel)
    name='step31_'+p.stem;s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def algorithms(root):
    for r,h in {**CORE,**EXTRA}.items():req(digest(root/r)==h,'Source pin mismatch '+r)
    sys.path.insert(0,str(root))
    mods={}
    for r,h in CORE.items():
        if r.startswith('bamo/'):
            m=importlib.import_module(r[:-3].replace('/','.'));req(Path(m.__file__).resolve()==(root/r).resolve() and digest(m.__file__)==h,'Imported wrong module '+r)
            mods[Path(r).stem]=m
    for k,r in [('old','experiments/step28/run_step28_support_acquisition.py'),('cross','experiments/memgallery/h11/benchmark_h11d_cross_budget_acquisition.py'),('solver','experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py'),('baseline','experiments/step30/replay_step30b_strong_baselines.py'),('plan','experiments/step31/prepare_step31_context_plan_v3.py'),('diag','experiments/step31/prepare_step31_context_diagnostics.py'),('identity','experiments/step31/prepare_step31_model_identity_v2.py'),('judge','experiments/step31/lock_step31_judge_protocol.py')]:mods[k]=module(root,r,({**CORE,**EXTRA})[r])
    return mods

def lattice(q,t,payloads,caps):
    req(2<=q<=5 and len(payloads)==q and len(set(caps))==3 and caps==sorted(caps),'Budget lattice input')
    cost=lambda a:t+sum(0 if s=='D' else int(p[s+'_bytes']) for s,p in zip(a,payloads))
    arms=sorted((''.join(a) for a in itertools.product('DLM',repeat=q)),key=lambda a:(cost(a),a));costs=[cost(a) for a in arms]
    anchors={(('D'*j)+s+('D'*(q-j-1)),j) for j in range(q) for s in 'DLM'}
    eligible=sum((a,j) not in anchors for a,c in zip(arms,costs) if c<=caps[-1] for j in range(q));k=min(8,eligible)
    return dict(arms=arms,costs=costs,budgets=caps,q=q,anchors=3*q,adaptive=k,eligible_nonanchor=eligible,physical_upper=3*q+3*k)

def prepare(root,mods):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');j=mods['judge'];p=mods['plan']
    j.verify_inputs(root)
    for d,h in {**PINS,**p.PINS}.items():j.verify(root/d,h)
    design=read(root/DESIGN/'protocol.json');req(design['algorithms']['implementation_pins']==CORE,'Original algorithm pins differ')
    req(tuple(design['algorithms']['adaptive_traces'])==METHODS,'Trace contract changed')
    a=read(root/ANNOT/'summary.json');req(a['annotation_gate_passed'] is True and a['support_slots']==179,'Annotation gate')
    js=read(root/JLOCK/'summary.json');judges=js['judges'];req(read(root/JLOCK/'judge_protocol.json')==j.protocol(judges),'Judge contract differs')
    s=read(root/SMOKE/'summary.json');req(s['judge_lock_manifest_sha256']==PINS[JLOCK] and s['synthetic_smoke_passed'] is True and s['expected_matches']==s['operational_compatible']==s['synthetic_smoke_attempts']==12,'Synthetic judge gate')
    for n in range(1,13):
        c=j.CASES[(n-1)%6];judge=judges[(n-1)//6];intent=read(root/SMOKE/'intents'/f'{n:03d}.json');rec=read(root/SMOKE/'receipts'/f'{n:03d}.json');body=j.make_request(judge,c['kind'],c['question'],c['reference_answer'],c['candidate_answer'],c.get('scoring_note'))
        req(intent['request_sha256']==sha(canon(body)) and intent['model']==rec['model']==judge['tag'] and intent['case_id']==rec['case_id']==c['id'] and rec['verdict']==c['expected'] and rec['operational_compatible'] is True,'Smoke receipt mismatch')
    req(p.PILLOW_VERSION=='13.0.0','Pillow version changed')
    cohort=read(root/COHORT/'selected_cohort_private.json');annotations=read(root/ANNOT/'support_annotations_private.json');req(len(cohort)==48 and len(annotations)==179 and sum(e['cross_model'] is True for e in cohort)==24,'Cohort/annotation coverage')
    by=collections.defaultdict(list)
    for r in annotations:by[r['episode_id']].append(r)
    req(set(by)=={e['episode_id'] for e in cohort},'Episode annotation keys')
    media=read(root/p.MEDIA/'media_hashes_private.json');source={r['path']:r for r in read(root/p.INV/'source_files.json')}
    plans={(r['sample_id'],r['checkpoint_id']):r for r in read(root/PLAN/'requests_private.json')}
    from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/p.REV
    docs={};levels={};episodes={};specs=[]
    for e in cohort:
        eid=e['episode_id'];path=e['source_path'];src=source[path]
        if path not in docs:docs[path]=json.loads(p.cached(snap,path,dict(bytes=src['bytes'],raw_sha256=src['sha256']),source_json=True))
        hist,aliases=p.materialize_history(docs[path],e);req(sha(canon(hist))==e['serialized_history_sha256'],'Serialized history mismatch '+eid)
        q=len(aliases);rows=sorted(by[eid],key=lambda r:r['image_alias']);req(len(rows)==q and [r['image_alias'] for r in rows]==list(aliases.values()),'Alias binding '+eid)
        for (rel,alias),r,im in zip(aliases.items(),rows,e['image_payloads']):
            req(r['source_path']==rel and r['image_alias']==im['alias']==alias and r['raw_sha256']==im['raw_sha256']==media[rel]['raw_sha256'] and r['rgb_sha256']==media[rel]['rgb_sha256'],'Support media mismatch')
            if rel not in levels:levels[rel]=p.encode(p.cached(snap,rel,media[rel]),media[rel])
            for k in ('L','M'):req(sha(levels[rel][k])==im[k+'_sha256']==r[k+'_sha256'] and len(levels[rel][k])==im[k+'_bytes'],'Payload mismatch')
            req(r['status']=='PROPOSED' and all(isinstance(r[k],str) and r[k].strip() for k in ('question','reference_answer','scoring_note')),'Annotation invalid')
        costs=p.budget(hist,aliases,levels);req(costs==e['costs'],'Budget mismatch')
        old=plans[(e['sample_id'],e['checkpoint_id'])];req(old['costs']==costs and old['image_payloads']==e['image_payloads'],'Context plan mismatch')
        for job in old['diagnostic_requests']:
            body=p.body(job['model'],hist,aliases,levels,'M'*q);req(sha(canon(body))==job['request_sha256'],'All-M reconstruction differs')
        spec=lattice(q,costs['history_bytes'],e['image_payloads'],costs['budget_caps']);episodes[eid]=dict(spec=spec,history=hist,aliases=aliases,levels={x:levels[x] for x in aliases},rows=rows,cross=e['cross_model'])
        specs.append(dict(episode_id=eid,cross_model=e['cross_model'],serialized_history_sha256=e['serialized_history_sha256'],support_ids=[r['annotation_id'] for r in rows],**spec))
    req(len(levels)==179 and sum(e['spec']['q'] for e in episodes.values())==179,'Image coverage')
    caps={tag:sum(e['spec']['physical_upper'] for e in episodes.values() if tag==TAGS[0] or e['cross']) for tag in TAGS};req(caps[TAGS[0]]<=1689 and caps[TAGS[1]]<=840,'Physical ceiling exceeded')
    spec=dict(protocol='bamo-step31-support-execution-v1',script_sha256=digest(__file__),pins={str(k):v for k,v in {**PINS,**p.PINS}.items()},source_pins={**CORE,**EXTRA},generation_tags=list(TAGS),generator_identity=read(root/IDENT/'summary.json')['models'],primary_judge=judges[0],secondary_judge_not_used=True,quality='D/L/M as locked context plan; exact bytes; no upscale',question_binding='Regarding historical image I{index}: {locked support question}',generation_flags=dict(truncate=False,shift=False),generation_options=p.OPTIONS,judge_protocol_sha256=digest(root/JLOCK/'judge_protocol.json'),methods=list(METHODS),rho=.5,margin=1e-8,tie=1e-10,budget_weights=[1/3]*3,physical_caps=caps,physical_combined_upper=sum(caps.values()),authorization_ceiling=CAP,anchor_physical=801,rounds='Common 3q paid anchors; then up to eight synchronized adaptive rounds, independent trace reservations before sharing. Same model/episode/allocation/task only; no sharing across models or episodes.',failure_rule='Any attempted generation or judgment without a valid receipt remains [0,1]; no automatic retry. On explicit resume, existing intent without receipt becomes interrupted, never resend. API transport failures persist a receipt then pause. Invalid scored response remains unknown. Reserve before call. No official QA access.',execution_order='Round-major, generation model-major and episode order, then primary judge for new scoreable cells. All selections recorded before any generation in the round.',numpy_version=np.__version__,pillow_version=p.PILLOW_VERSION,**ZERO)
    return episodes,spec,specs

def allocator(e,mods):
    s=e['spec'];return mods['budget_allocator'].BudgetAllocator(s['arms'],s['costs'],s['budgets'],list(range(s['q'])),s['anchors']+s['adaptive'],weights=[1/3]*3,rho=.5,margin=1e-8)
def key(tag,eid,arm,task):return sha(canon([tag,eid,arm,task]))
def reservation(tag,eid,method,r):return dict(model=tag,episode=eid,method=method,cell=key(tag,eid,r.allocation,r.task),request=dataclasses.asdict(r))
def selectors(method,al,prior,mods):return mods['old'].pick_selector(method,al,prior,None,mods)
def generation_body(e,tag,r,mods):
    a=e['rows'][r['task']];question=f"Regarding historical image {a['image_alias']}: {a['question']}"
    return dict(mods['plan'].body(tag,e['history'],e['aliases'],e['levels'],r['allocation'],question),truncate=False,shift=False)
def judge_body(e,r,candidate,judge,mods):
    a=e['rows'][r['task']];return mods['judge'].make_request(judge,'support',a['question'],a['reference_answer'],candidate,a['scoring_note'])
def instances(episodes,mods):return {(tag,eid):{m:allocator(e,mods) for m in METHODS} for tag in TAGS for eid,e in episodes.items() if tag==TAGS[0] or e['cross']}

def schedule(round_no,inst,priors,mods):
    rows=[];pending=[];timings=[]
    for (tag,eid),als in inst.items():
        if round_no==0:
            # Schedule anchors using a temporary allocator, not synthetic evidence in real traces.
            a=als[METHODS[0]]
            req(a.calls_used==0,'Anchor state nonempty')
            for i,j in a.anchors:
                rows.append(dict(model=tag,episode=eid,method='common',cell=key(tag,eid,a.arms[i],j),request=dict(row=int(i),task=int(j),allocation=a.arms[i],phase='anchor')))
        else:
            for m,al in als.items():
                if al.calls_remaining==0:continue
                start=time.perf_counter();r=al.next_request(selectors(m,al,priors[(tag,eid)],mods));elapsed=time.perf_counter()-start;req(r is not None and r.phase=='adaptive','Missing adaptive reservation')
                row=reservation(tag,eid,m,r);rows.append(row);pending.append((al,r,row));timings.append(dict(cell=row['cell'],method=m,model=tag,episode=eid,seconds=elapsed))
    return rows,pending,timings

def settle_round(round_no,rows,pending,inst,priors,observations,mods):
    if round_no==0:
        for row in rows:
            for al in inst[(row['model'],row['episode'])].values():
                r=al.next_request();req(r is not None and r.phase=='anchor' and (r.row,r.task,r.allocation)==(row['request']['row'],row['request']['task'],row['request']['allocation']),'Anchor order mismatch')
                o=observations[row['cell']];al.observe(r,*o['interval'],status=o['status'])
        for k,als in inst.items():
            al=als[METHODS[0]];L,U,_=al.evidence();u=mods['utility_proposal'];lo,hi=u.singleton_anchor_bounds(al.arms,al.targets,L,U);priors[k]=u.anchor_predictions(al.arms,al.targets,L,U,lo,hi)
    else:
        for al,r,row in pending:
            o=observations[row['cell']];al.observe(r,*o['interval'],status=o['status'])

def observation(g,j):
    if not g['scoreable']:return dict(status=g['status'],interval=[0,1])
    req(j is not None,'Missing judge receipt')
    if j['operational_compatible'] and j['verdict'] in ('yes','no'):
        req(j['interval']==([1,1] if j['verdict']=='yes' else [0,0]),'Judge interval mismatch');return dict(status='scored',interval=j['interval'])
    return dict(status='uncertain' if j['operational_compatible'] else 'failed',interval=[0,1])

def call_once(out,kind,cell,body,identity,api,parse,resume):
    d=out/kind;ip=d/'intents'/f'{cell}.json';rp=d/'receipts'/f'{cell}.json';intent=dict(cell=cell,model=identity['tag'],digest=identity['digest'],request_sha256=sha(canon(body)))
    if ip.exists():
        req(read(ip)==intent,'Intent mismatch '+cell)
        if rp.exists():
            rec=read(rp);req(rec['intent']==intent,'Receipt intent mismatch');return rec['result']
        req(resume,'Incomplete intent; explicitly resume, never retry')
        result=dict(scoreable=False,status='interrupted',operational_compatible=False,verdict='uncertain',interval=[0,1],error='intent_without_receipt_never_retried')
        journal(rp,dict(intent=intent,result=result));return result
    req(not rp.exists(),'Orphan receipt');journal(ip,intent)
    start=time.perf_counter()
    try:
        raw=api('/api/chat',body);ps=api('/api/ps',None);result=parse(raw,ps,identity);result['response_sha256']=sha(canon(raw));result['wall_seconds']=time.perf_counter()-start
    except Exception as exc:
        result=dict(scoreable=False,status='failed',operational_compatible=False,verdict='uncertain',interval=[0,1],error=type(exc).__name__,wall_seconds=time.perf_counter()-start)
        journal(rp,dict(intent=intent,result=result));raise RuntimeError('Attempt consumed; receipt retained. Resume explicitly after resolving transport/runtime issue.') from exc
    journal(rp,dict(intent=intent,result=result));return result

def parse_generation(raw,ps,identity,mods):
    d=mods['diag'].classify(raw,ps,identity['tag'],identity['digest']);msg=raw.get('message',{});valid=d['operational_compatible'] and d['done_reason']=='stop' and not msg.get('tool_calls')
    return dict(scoreable=bool(valid),status='generated' if valid else 'context_flagged',candidate_answer=msg['content'] if valid else None,telemetry=d,operational_compatible=bool(valid))

def process_round(out,rows,episodes,mods,spec,observations,api,resume,verbose=True):
    unique={}
    for r in rows:unique.setdefault(r['cell'],r)
    gen={r['tag']:r for r in spec['generator_identity']};judge=spec['primary_judge'];new=sorted((r for k,r in unique.items() if k not in observations),key=lambda r:(TAGS.index(r['model']),r['episode'],r['request']['allocation'],r['request']['task']))
    results={}
    for r in new:
        cell=r['cell'];tag=r['model'];e=episodes[r['episode']];b=generation_body(e,tag,r['request'],mods)
        results[cell]=call_once(out,'generation',cell,b,gen[tag],api,lambda a,p,i:parse_generation(a,p,i,mods),resume)
        if verbose:emit(dict(phase='generation',model=tag,episode=r['episode'],cell=cell,scoreable=results[cell]['scoreable'],round_new_cells=len(new)))
    for r in new:
        cell=r['cell'];g=results[cell];j=None
        if g['scoreable']:
            b=judge_body(episodes[r['episode']],r['request'],g['candidate_answer'],judge,mods);j=call_once(out,'judge',cell,b,judge,api,mods['judge'].parse_response,resume)
        observations[cell]=observation(g,j)
        if verbose:emit(dict(phase='support_observation',cell=cell,**observations[cell]))
    req(all(r['cell'] in observations for r in rows),'Unsettled round')

def final_decisions(inst,priors,mods):
    result=[];b=mods['baseline'];u=mods['utility_proposal'];ref=mods['reference_certificate'].reference_relative_certificate
    for (tag,eid),als in inst.items():
        # Reconstruct a fresh anchors-only view; static/Singleton cannot see adaptive outcomes.
        al=als[METHODS[0]];anchor=mods['budget_allocator'].BudgetAllocator(al.arms,al.costs,al.budgets,al.targets,len(al.anchors),weights=al.weights,rho=.5,margin=1e-8)
        for old in al.ledger[:len(al.anchors)]:
            r=anchor.next_request();req(r==old.request,'Anchor replay mismatch');anchor.observe(r,old.lower,old.upper,status=old.status)
        v=anchor.view();P=priors[(tag,eid)]
        req(np.array_equal(v.prior,P),'Anchor prior mismatch')
        for d in v.decisions:
            choices,_=b.choose(v,d,P,P,ref,u.predicted_robust_regret,d.budget)
            for pol in ('fixed_reference','max_bytes','max_coverage_quality','singleton_robust'):
                ix=choices[pol];req(ix in d.feasible,'Static infeasible');result.append(dict(model=tag,episode=eid,policy=pol,budget=d.budget,allocation=v.arms[ix],memory_bytes=int(v.costs[ix]),reference=v.arms[d.reference],logical_calls=0 if pol!='singleton_robust' else len(al.anchors),signed_bound=None,certified=None))
        for m,a in als.items():
            req(a.calls_remaining==0,'Incomplete trace')
            for d in a.decisions():
                for gate,ix,bound in [('gated',d.selected,d.selected_bound),('ungated',d.proposal,d.proposal_bound)]:
                    req(ix in d.feasible and (gate!='gated' or ix==d.reference or bound<=-a.margin),'Gate violation')
                    result.append(dict(model=tag,episode=eid,policy=m+'/'+gate,budget=d.budget,allocation=a.arms[ix],memory_bytes=int(a.costs[ix]),reference=a.arms[d.reference],logical_calls=a.calls_used,signed_bound=float(bound),certified=bool(ix!=d.reference and bound<=-a.margin)))
    return result

def lock(root,mods):
    out=root/LOCK;req(not out.exists(),'Preserve existing lock');episodes,spec,specs=prepare(root,mods)
    anchor_rows,_,_=schedule(0,instances(episodes,mods),{},mods);req(len(anchor_rows)==801,'Anchor coverage')
    for r in anchor_rows:r['request_sha256']=sha(canon(generation_body(episodes[r['episode']],r['model'],r['request'],mods)))
    summary=dict(status='worldmemarena_support_acquisition_protocol_locked_authorization_pending',primary_episodes=48,secondary_episodes=24,support_slots=179,common_anchor_calls=len(anchor_rows),physical_caps=spec['physical_caps'],combined_support_calls_upper=spec['physical_combined_upper'],combined_primary_judge_calls_upper=spec['physical_combined_upper'],logical_trace_calls=sum(3*(e['spec']['anchors']+e['spec']['adaptive'])*(1+int(e['cross'])) for e in episodes.values()),model_calls=0,support_calls_authorized=0,experimental_judge_calls_authorized=0,reward_calls_authorized=0,**ZERO)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'lock';d.mkdir()
        for n,x in [('protocol.json',spec),('episode_lattices_private.json',specs),('anchor_requests_private.json',anchor_rows),('summary.json',summary)]:journal(d/n,x)
        mods['judge'].write_manifest(d);req(not out.exists(),'Lock already exists');d.rename(out)
    return dict(summary,acquisition_lock_manifest_sha256=digest(out/'manifest.json'))

def run(root,mods,pin,genauth,judgeauth,resume):
    req(genauth==judgeauth==CAP,'Require explicit 2529 generation and 2529 judge ceiling authorization');mods['judge'].verify(root/LOCK,pin)
    episodes,spec,specs=prepare(root,mods);req(spec==read(root/LOCK/'protocol.json') and specs==read(root/LOCK/'episode_lattices_private.json'),'Execution plan differs')
    inst=instances(episodes,mods);priors={};observations={};rows,_,_=schedule(0,inst,priors,mods)
    req([dict(r,request_sha256=sha(canon(generation_body(episodes[r['episode']],r['model'],r['request'],mods)))) for r in rows]==read(root/LOCK/'anchor_requests_private.json'),'Anchor requests differ')
    mods['diag'].check_live(mods['identity'],read(root/IDENT/'summary.json'));live=mods['judge'].inspect();req(live==read(root/JLOCK/'summary.json')['judges'],'Judge identity changed')
    out=root/RUN;auth=dict(acquisition_lock_manifest_sha256=pin,script_sha256=digest(__file__),support_calls_authorized=genauth,primary_judge_calls_authorized=judgeauth,**ZERO)
    if resume:req(out.is_dir() and read(out/'authorization.json')==auth and not (out/'manifest.json').exists(),'No matching incomplete run')
    else:out.mkdir();journal(out/'authorization.json',auth)
    guard=(out/'.run_guard').open('a+b');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def api(path,body):
        if body is not None:
            tag=body.get('model');allowed={r['tag']:r['digest'] for r in spec['generator_identity']};allowed[spec['primary_judge']['tag']]=spec['primary_judge']['digest'];req(tag in allowed and path=='/api/chat','Forbidden model or endpoint')
            tags=json.loads(mods['diag'].local_api('/api/tags'))['models'];req(mods['judge'].get_row(tags,tag)['digest']==allowed[tag],'Tag changed before attempt')
            return json.loads(mods['diag'].local_api(path,canon(body)))
        req(path=='/api/ps','Forbidden metadata');return json.loads(mods['diag'].local_api(path))
    try:
        for rnd in range(9):
            rows,pending,timings=schedule(rnd,inst,priors,mods)
            if not rows:break
            sp=out/'rounds'/f'{rnd:02d}.json';stage=dict(round=rnd,reservations=rows)
            if sp.exists():req(read(sp)==stage,'Round reservation replay mismatch')
            else:journal(sp,stage);journal(out/'selector_timings'/f'{rnd:02d}.json',timings)
            new={r['cell'] for r in rows}-set(observations);req(len(observations)+len(new)<=spec['physical_combined_upper']<=CAP,'Support call ceiling')
            rp=out/'round_complete'/f'{rnd:02d}.json'
            if rp.exists():
                previous=read(rp);req(previous['reservation_sha256']==digest(sp),'Completed round reservation changed')
                for rel,h in previous['journal_sha256'].items():req(digest(out/rel)==h,'Completed round journal changed: '+rel)
                req(all((out/'generation'/'receipts'/f'{cell}.json').is_file() for cell in new),'Completed round receipt missing')
            process_round(out,rows,episodes,mods,spec,observations,api,resume)
            settle_round(rnd,rows,pending,inst,priors,observations,mods)
            links={}
            for cell in sorted(new):
                for kind in ('generation','judge'):
                    for sub in ('intents','receipts'):
                        f=out/kind/sub/f'{cell}.json'
                        if f.is_file():links[f.relative_to(out).as_posix()]=digest(f)
            receipt=dict(round=rnd,reservation_sha256=digest(sp),journal_sha256=links,unique_observations=len(observations),logical_trace_calls=sum(a.calls_used for als in inst.values() for a in als.values()),interval_counts=dict(collections.Counter(o['status'] for o in observations.values())))
            if rp.exists():req(read(rp)==receipt,'Round receipt mismatch')
            else:journal(rp,receipt)
            emit({k:v for k,v in receipt.items() if k!='journal_sha256'})
        decisions=final_decisions(inst,priors,mods);req(len(decisions)==2160,'Decision row coverage')
        gfiles=list((out/'generation'/'intents').glob('*.json'));jfiles=list((out/'judge'/'intents').glob('*.json'));req(len(gfiles)==len(observations) and len(jfiles)<=len(gfiles),'Physical accounting')
        by_model={}
        for tag in TAGS:
            keys={key(tag,eid,arm,task) for (m,eid),als in inst.items() if m==tag for al in als.values() for arm,task in [(o.request.allocation,o.request.task) for o in al.ledger]}
            by_model[tag]=dict(physical_support_cells=len(keys),primary_judge_attempts=sum((out/'judge'/'intents'/f'{k}.json').is_file() for k in keys),logical_trace_calls=sum(a.calls_used for (m,_),als in inst.items() if m==tag for a in als.values()),interval_counts=dict(collections.Counter(observations[k]['status'] for k in keys)))
            req(len(keys)<=spec['physical_caps'][tag],'Model physical cap exceeded')
        summary=dict(by_model=by_model,status='worldmemarena_support_acquisition_complete_decisions_review_pending',acquisition_lock_manifest_sha256=pin,support_generation_attempts=len(gfiles),primary_support_judge_attempts=len(jfiles),model_calls=len(gfiles)+len(jfiles),support_calls_authorized=genauth,primary_judge_calls_authorized=judgeauth,unique_support_cells=len(observations),logical_trace_calls=sum(a.calls_used for als in inst.values() for a in als.values()),interval_counts=dict(collections.Counter(o['status'] for o in observations.values())),decision_rows=len(decisions),official_qa_calls_authorized=0,qa_text_fields_accessed=0,context_truncation_certified=False)
        for n,x in [('support_observations_private.json',observations),('budget_decisions_private.json',decisions),('summary.json',summary)]:
            p=out/n
            if p.exists():req(read(p)==x,'Final receipt differs')
            else:journal(p,x)
        mods['judge'].write_manifest(out);return dict(summary,acquisition_run_manifest_sha256=digest(out/'manifest.json'))
    finally:guard.close()

def self_test(mods):
    # Genuine pinned algorithm integration, synthetic rewards only. No API calls.
    e=dict(spec=lattice(2,100,[dict(L_bytes=10,M_bytes=25),dict(L_bytes=12,M_bytes=30)],[111,122,138]),cross=True)
    episodes={'SYN':e};inst=instances(episodes,mods);priors={};obs={};rounds=0;shared=0
    for rnd in range(9):
        rows,pending,_=schedule(rnd,inst,priors,mods)
        if not rows:break
        for row in rows:
            k=row['cell'];r=row['request'];v=int(r['allocation'][r['task']]!='D');o=dict(status='scored',interval=[v,v])
            if k in obs:shared+=1;req(obs[k]==o,'Shared observation mismatch')
            else:obs[k]=o
        settle_round(rnd,rows,pending,inst,priors,obs,mods);rounds+=1
    dec=final_decisions(inst,priors,mods);req(len(dec)==60 and shared>0,'Synthetic parity/dedup')
    req(all(d['memory_bytes']<=d['budget'] for d in dec),'Budget violation')
    # Injected failed request and interruption recovery, no external calls.
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);identity=dict(tag='synthetic',digest='a'*64);body={'model':'synthetic'};cell='c'*64;counter=[0]
        def fake(path,b):counter[0]+=1;return {}
        parser=lambda raw,ps,i:dict(scoreable=True,status='generated',candidate_answer='42')
        first=call_once(out,'generation',cell,body,identity,fake,parser,False);second=call_once(out,'generation',cell,body,identity,fake,parser,True);req(first==second and counter[0]==2,'Retry guard')
        cell='d'*64;journal(out/'generation'/'intents'/f'{cell}.json',dict(cell=cell,model='synthetic',digest='a'*64,request_sha256=sha(canon(body))))
        interrupted=call_once(out,'generation',cell,body,identity,fake,parser,True);req(interrupted['status']=='interrupted' and counter[0]==2 and observation(interrupted,None)['interval']==[0,1],'Intent recovery guard')
    # End-to-end mock with pinned renderer, telemetry classifier and judge contract.
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);tag=TAGS[0];gid=dict(tag=tag,digest='e'*64);jid=dict(tag='mistral-small3.2:24b',digest='f'*64,think_setting=None)
        episode=dict(history=[[dict(role='user',timestamp=None,content='synthetic history',image_ids=['I1','I2'])]],aliases={'path1':'I1','path2':'I2'},levels={'path1':{'L':b'l1','M':b'm1'},'path2':{'L':b'l2','M':b'm2'}},rows=[dict(image_alias='I1',question='What width is visible?',reference_answer='42',scoring_note='Accept 42 pixels.'),dict(image_alias='I2',question='What color?',reference_answer='blue',scoring_note='Accept blue.')])
        rows=[dict(model=tag,episode='SYN',method=m,cell=key(tag,'SYN','LD',0),request=dict(allocation='LD',task=0)) for m in METHODS]
        spec=dict(generator_identity=[gid],primary_judge=jid);seen=[];active=[None]
        def fake_api(path,body):
            if path=='/api/ps':
                j=active[0];return {'models':[dict(name=j['tag'],digest=j['digest'],context_length=32768 if j==gid else 8192)]}
            assert path=='/api/chat';seen.append(body);active[0]=gid if body['model']==gid['tag'] else jid
            content='42 px' if active[0]==gid else '{"verdict":"yes","reason":"Equivalent."}'
            return dict(model=active[0]['tag'],done=True,done_reason='stop',message=dict(content=content),prompt_eval_count=100,prompt_eval_cached_count=0,eval_count=6)
        observed={};process_round(out,rows,{'SYN':episode},mods,spec,observed,fake_api,False,verbose=False)
        req(len(seen)==2 and len(observed)==1 and next(iter(observed.values()))==dict(status='scored',interval=[1,1]),'Mock round failure')
        req('Regarding historical image I1:' in seen[0]['messages'][0]['content'] and len(seen[0]['messages'][0]['images'])==1 and seen[0]['truncate'] is False and seen[0]['shift'] is False,'Generation rendering failure')
        fields=json.loads(seen[1]['messages'][1]['content']);req(fields==dict(question='What width is visible?',reference_answer='42',candidate_answer='42 px',scoring_note='Accept 42 pixels.'),'Judge blinding failure')
        again={};process_round(out,rows,{'SYN':episode},mods,spec,again,fake_api,True,verbose=False);req(again==observed and len(seen)==2,'Mock replay made extra calls')
        req(observation(dict(scoreable=False,status='context_flagged'),None)==dict(status='context_flagged',interval=[0,1]),'Unknown generation rule')
        req(observation(dict(scoreable=True),dict(operational_compatible=True,verdict='uncertain',interval=[0,1]))==dict(status='uncertain',interval=[0,1]),'Unknown judge rule')
    return dict(status='worldmemarena_support_acquisition_self_test_passed',synthetic_rounds=rounds,synthetic_decisions=len(dec),synthetic_unique_cells=len(obs),synthetic_shared_reservations=shared,pinned_algorithm_integration=True,anchor_only_baselines=True,independent_reservations=True,exact_dedup=True,no_retry=True,interrupted_unknown=True,mock_generation_judge_round=True,mock_blind_judgment=True,mock_round_resume_no_calls=True,model_calls=0,**ZERO)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock','run','resume']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--acquisition-manifest');ap.add_argument('--authorize-support-calls',type=int,default=0);ap.add_argument('--authorize-primary-judge-calls',type=int,default=0);a=ap.parse_args();root=a.root.resolve();mods=algorithms(root)
    if a.action=='self-test':out=self_test(mods)
    elif a.action=='lock':self_test(mods);out=lock(root,mods)
    else:out=run(root,mods,a.acquisition_manifest,a.authorize_support_calls,a.authorize_primary_judge_calls,a.action=='resume')
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
