#!/usr/bin/env python3
"""BAMO 42A: compare one stored target note with its exact M image.

Same 76 authored/verified questions from Step41, same historical text and
option order. A newly worded common instruction accepts either modality.
No source QA, new cohort, judge, or new sketch generation. The M image is a
reference representation, not an accuracy upper bound. Lock before inference.
"""
import argparse
import base64
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE = Path('results/step33')
LOCK = BASE/'yanami_step42a_visual_reference_lock_v1'
RUN = BASE/'yanami_step42a_visual_reference_run_v1'
PARENT = '41bc076e12dc0f77882e3a0541352f3362aec562721f3b7cfa209038468dd3a7'
AUDIT_SCRIPT = 'ee1665a302c50d7410061ff7e3108c844b6b11f487dba915d40c65bc26991e42'
AUDIT = 'fedaa016f03fd14f4fa845f0bdd6770736f1feb5fc26b9b6e9a7db698b087d7a'
DEC = '11f1dd8dc40fd9c1328ee43a71844b114ecf5733096359022e91796b097c1d00'
OLD_LOCK = 'e7abbd3f21b8f4cbfdc72fb1d2baa3ee55efa26ecae2a4b3bb2c435c326ef63e'
OLD_RUN = '009679300668e8087b688751ec32e23373639f3e99e8670d4a299207b01a89d3'
Q = ('A','B')
ARMS = ('S_target_bridge','M_target')
OLD = ('D','target','peer','both')
CAP = 152
TASK = ('For the specified historical image, answer the visual multiple-choice question using only '
        'the recorded history and available image attachments or stored notes, if any. '
        'Return exactly A or B, or UNKNOWN if the available evidence is insufficient. '
        'Do not include any explanation.')
FLAGS = dict(source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,
             network_downloads=0,new_sketch_writes=0,judge_calls=0,original_results_changed=False,
             prospective_evidence=False,calibration_authorized=False,independent_human_gold=False,
             context_truncation_certified=False)
PLAN = dict(version='step42a_visual_reference_v1',
    scope='Same 38 old C components excluding C002/C034 and same 76 newly authored and model-verified visual questions as Step41D. Post hoc exploratory, not an independent cohort.',
    task=TASK,
    allocations='Per question, full original historical text plus either its one previously stored target semantic note (S_target_bridge), or its exact target M JPEG from the sealed Step41A author archive (M_target). No peer image, peer note, other notes, or new writes. Both use the same new task, options, target alias, model and decoding parameters. Attachment mapping and note block differ by modality.',
    primary='M_target minus S_target_bridge across the 76 paired outcomes. Equal weight per episode, exact interval bounds with UNKNOWN scored 0 and failed/invalid responses unresolved [0,1]. Descriptive outer percentile bootstrap over components, same seed and draws as Step41D.',
    secondary='The existing Step41D D/target/peer/both scores are only frozen historical comparators. S_target_bridge minus old target diagnoses sensitivity to wording, including any repeat-run variation. M success when S fails is representation-dependent recovery, not proof of a missing fact in S. M failure is not proof the image lacks the fact.',
    costs='Canonical UTF-8 historical JSON plus exact serialized note block or decoded JPEG bytes; separate prompt UTF-8 and encoded request bytes. No equal-byte, equal-token, actual write savings or runtime-memory claim. Report context telemetry descriptively; pixel reference may exceed the old byte budgets.',
    limits='Image authoring and verification were model-assisted. Target access is query-informed, not a deployable prewrite selector. Direct M is not a universal or strict accuracy ceiling. No original benchmark score update, calibration, risk, or held-out claim.')

def check(c,s):
    if not c: raise ValueError(s)
def enc(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def own(): return sha(Path(__file__).read_bytes())
def load(root,name,pin):
    p=root/'experiments/step33'/name
    check(p.is_file() and not p.is_symlink(),'Missing or unsafe '+str(p))
    raw=p.read_bytes();check(sha(raw)==pin,'Source script changed '+str(p))
    ns={'__name__':'pinned42a','__file__':str(p)}
    exec(compile(raw,str(p),'exec'),ns)
    return SimpleNamespace(**ns)
def dependencies(root):
    d=load(root,'run_step41d_visual_memory_cross.py',PARENT)
    e=load(root,'audit_step41e_visual_memory_cross.py',AUDIT_SCRIPT)
    check((e.PARENT,e.DEC,e.LOCK,e.RUN)==(PARENT,DEC,OLD_LOCK,OLD_RUN),'Parent identity')
    return d,e,d.dependencies(root)

def source(root,d,e,m):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    ad,ar=e.tree_reader(root/e.OUT,AUDIT)
    audit=ar('summary.json')
    check(set(ad)=={'summary.json','episode_capacity_private.json'} and
        audit['status']=='step41e_visual_memory_cross_audit_complete' and audit['exact_summary_replay'] is True and
        audit['source_run_manifest_sha256']==OLD_RUN and audit['source_lock_manifest_sha256']==OLD_LOCK and
        audit['decision_manifest_sha256']==DEC and audit['script_sha256']==AUDIT_SCRIPT,'Step41E audit pin')
    ld,lr=e.tree_reader(root/d.LOCK,OLD_LOCK)
    rd,rr=e.tree_reader(root/d.RUN,OLD_RUN)
    old=d.prepare(root,m,DEC)
    sm,sc,rs=e.replay(d,old,ld,lr,rd,rr,DEC,OLD_LOCK)
    info,details=e.analyze(old.jobs,sc,rs,old.cost)
    check(all(audit[k]==v for k,v in info.items()) and details==ar('episode_capacity_private.json'),'Step41E independent replay')
    check({a:info['per_policy'][a]['correct'] for a in OLD}==dict(D=19,target=52,peer=15,both=53),'Previous outcomes')
    # Only the already sealed author archives, author JSON and old histories.
    eps=d.sources(root,m,DEC)
    rows,refs,review=m.rv.prepare(root,Path.home()/'Downloads')
    check(review['review_manifest_sha256']==d.REVIEW,'Review binding')
    pixels=bind_pixels(eps,rows)
    olds=old_scores(e,old.jobs,sc,rs)
    # Reconstruct the bridge and require that changing its terminal instruction
    # back to the Step41D wording reproduces the exact old target request.
    for (ep,q),v in olds.items():
        body,_=make(d,m,eps[ep],q,'S_target_bridge',pixels[ep,q])
        msg=body['messages'][0]
        prefix='\n\nEvaluation question: '+TASK
        check(msg['content'].count(prefix)==1,'Bridge instruction boundary')
        msg['content']=msg['content'].replace(prefix,'\n\nEvaluation question: '+d.TASK,1)
        original=v['target']['request_sha256']
        check(sha(enc(body))==original and body==old.bodies[original],'Bridge differs beyond terminal instruction')
    return eps,pixels,olds

def bind_pixels(eps,rows):
    check(set(rows)=={(ep,q) for ep in eps for q in Q},'Author image coverage')
    pixels={}
    for (ep,q),row in rows.items():
        x=eps[ep];y=x['items'][q];item=row['item']
        check(row['author_id']==y['author_id'] and row['M_sha256']==y['M_sha256'] and
            row['alias']==y['alias'] and row['correct_position']==y['correct_position'] and
            item['question']==y['question'] and y['options'][y['correct_position']]==item['correct'] and
            y['options']['B' if y['correct_position']=='A' else 'A']==item['foil'],'Question/image identity')
        p=x['plan'];index=list(x['aliases'].values()).index(y['alias'])
        payload=p['image_payloads'][index];img=row['image']
        check(len(img)==payload['M_bytes'] and sha(img)==payload['M_sha256']==y['M_sha256'] and
            img[:2]==b'\xff\xd8','Exact M JPEG identity')
        pixels[ep,q]=img
    check(len({sha(b) for b in pixels.values()})==len(pixels),'Repeated pixel payload')
    return pixels

def old_scores(e,jobs,scores,results):
    index={(j['episode'],j['question_role'],j['arm']):j for j in jobs}
    out={}
    for ep,q in sorted({(j['episode'],j['question_role']) for j in jobs}):
        out[ep,q]={}
        for a in OLD:
            j=index[ep,q,e.arm_for(q,a)];k=j['request_sha256']
            v=scores[k];r=results[k]
            out[ep,q][a]=dict(expected=j['expected'],scenario=j['scenario'],score=v,
                memory_bytes=j['memory_bytes'],request_sha256=k,
                prompt_eval_count=r['telemetry']['prompt_eval_count'])
    return out

def make(d,m,x,q,arm,pixel):
    check(arm in ARMS,'Unknown arm')
    y=x['items'][q];alias=y['alias'];opts=y['options']
    check(set(opts)==set(Q) and y['question'].endswith('?') and alias in x['aliases'].values(),'Question scope')
    question=TASK+'\nHistorical image alias: '+alias+'\n'+y['question']+'\nA. '+opts['A']+'\nB. '+opts['B']
    # The renderer never receives the answer key or verifier explanations.
    levels={};allocation='D'*len(x['aliases']);block=''
    if arm=='M_target':
        path=next(p for p,a in x['aliases'].items() if a==alias)
        levels={path:{'M':pixel}}
        allocation=''.join('M' if a==alias else 'D' for a in x['aliases'].values())
    else:block=m.w.block({alias:x['notes'][q]})
    prompt,images=m.ctx.render(x['history'],x['aliases'],levels,allocation,question)
    check(images==([pixel] if arm=='M_target' else []),'Unexpected image payload')
    suffix='\n\nEvaluation question: '+question+'\nAnswer:'
    check(prompt.endswith(suffix),'Renderer boundary')
    prompt=prompt[:-len(suffix)]+block+suffix
    body=dict(model=d.TAG,messages=[dict(role='user',content=prompt,images=[base64.b64encode(b).decode('ascii') for b in images])],
        stream=False,think=False,truncate=False,shift=False,
        options=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026),keep_alive='5m')
    hb=len(enc(x['history']));nb=len(block.encode());ib=sum(map(len,images))
    return body,dict(history_bytes=hb,note_block_bytes=nb,image_bytes=ib,memory_bytes=hb+nb+ib,
                     prompt_bytes=len(prompt.encode()),serialized_body_bytes=len(enc(body)),
                     attachment_hashes=[sha(b) for b in images],question_sha256=sha(question.encode()))

def schedule(d,m,eps,pixels,olds):
    jobs=[];bodies={}
    check(set(pixels)==set(olds)=={(ep,q) for ep in eps for q in Q},'Panel binding')
    for ep,x in sorted(eps.items()):
        for q in Q:
            y=x['items'][q];prior=olds[ep,q]
            check(all(v['expected']==y['correct_position'] and v['scenario']==x['plan']['scenario'] for v in prior.values()),'Old/new evaluation key')
            check(y['correct_position'] in Q,'Invalid key')
            hashes=set()
            for a in ARMS:
                b,c=make(d,m,x,q,a,pixels[ep,q])
                k=sha(enc(b));check(k not in bodies and all(k!=v['request_sha256'] for v in prior.values()),'Duplicate/prior request')
                bodies[k]=b;hashes.add(c['question_sha256'])
                if a=='S_target_bridge':
                    check(c['memory_bytes']==prior['target']['memory_bytes'] and c['note_block_bytes']>0 and c['image_bytes']==0,'Bridge note cost differs')
                else:
                    check(c['image_bytes']==len(pixels[ep,q]) and c['note_block_bytes']==0,'Pixel cost')
                fits=[i for i,cap in enumerate(x['plan']['budget_caps']) if c['memory_bytes']<=cap]
                jobs.append(dict(episode=ep,scenario=x['plan']['scenario'],question_role=q,arm=a,alias=y['alias'],
                    expected=y['correct_position'],target_M_sha256=y['M_sha256'],
                    budget_fits_zero_based_indices=fits,request_sha256=k,**c))
            check(len(hashes)==1,'Question or instruction changed across modalities')
    check(len(jobs)==len(bodies)==4*len(eps),'Schedule coverage')
    jobs.sort(key=lambda j:sha(enc(['step42a-order',j['request_sha256']])))
    return jobs,bodies

def cost_report(jobs):
    out={}
    for a in ARMS:
        rows=[j for j in jobs if j['arm']==a];n=len(rows)
        out[a]=dict(queries=n,**{k+'_total':sum(j[k] for j in rows) for k in
            ('memory_bytes','history_bytes','note_block_bytes','image_bytes','prompt_bytes','serialized_body_bytes')},
            mean_memory_bytes=sum(j['memory_bytes'] for j in rows)/n,
            min_memory_bytes=min(j['memory_bytes'] for j in rows),max_memory_bytes=max(j['memory_bytes'] for j in rows),
            budget_fit_counts=dict(sorted(Counter(str(i) for j in rows for i in j['budget_fits_zero_based_indices']).items())))
    s,p=out[ARMS[0]],out[ARMS[1]]
    return dict(per_query_arms=out,sketch_to_pixel_total_memory_ratio=s['memory_bytes_total']/p['memory_bytes_total'],
                payload_and_note_byte_contract=PLAN['costs'])

def prepare(root,d,e,m):
    eps,pixels,olds=source(root,d,e,m)
    jobs,bodies=schedule(d,m,eps,pixels,olds)
    check(len(eps)==38 and len(pixels)==76 and len(jobs)==CAP and
        Counter(j['expected'] for j in jobs)=={'A':76,'B':76},'Fixed panel count')
    info=dict(status='step42a_visual_reference_locked_authorization_pending',components=38,questions=76,
        unique_pinned_M_images=76,logical_slots=CAP,unique_requests=CAP,generation_authorization_required=CAP,
        old_reference_slots_reused=304,model_calls=0,costs=cost_report(jobs),**FLAGS)
    proto=dict(PLAN,script_sha256=own(),parent_script_sha256=PARENT,audit_script_sha256=AUDIT_SCRIPT,
        audit_manifest_sha256=AUDIT,old_lock_manifest_sha256=OLD_LOCK,old_run_manifest_sha256=OLD_RUN,
        decision_manifest_sha256=DEC,generator=d.TAG,digest=d.DIGEST,ollama_version=d.VERSION,
        generation_cap=CAP,judge_cap=0,bootstrap_seed=d.SEED,bootstrap_draws=d.DRAWS)
    old_rows=[dict(episode=ep,question_role=q,arms=v) for (ep,q),v in sorted(olds.items())]
    files={'protocol.json':proto,'jobs_private.json':jobs,'prior_scores_private.json':old_rows,'summary.json':info}
    return SimpleNamespace(jobs=jobs,bodies=bodies,olds=olds,info=info,files=files)

def category(score):
    if score['interval']==[0,1]:return 'unresolved'
    check(score['interval'] in ([0,0],[1,1]),'Invalid interval')
    if score['answer']=='UNKNOWN':return 'abstain'
    return 'correct' if score['interval']==[1,1] else 'wrong'

def report(d,x,results,with_bootstrap=True):
    check(set(results)=={j['request_sha256'] for j in x.jobs},'Incomplete outcomes')
    by={k:{a:v['score'] for a,v in old.items()} for k,old in x.olds.items()}
    scores={};scenarios={};keys={}
    for j in x.jobs:
        k=j['request_sha256'];t=(j['episode'],j['question_role']);a=j['arm']
        s=d.score(j,results[k]);scores[k]=s;check(a not in by[t],'Duplicate cell')
        by[t][a]=s;scenarios[t[0]]=j['scenario'];keys[t]=j['expected']
    policies=OLD+ARMS
    contrasts=[('M_target','S_target_bridge'),('S_target_bridge','target'),('M_target','target'),
               ('M_target','D'),('M_target','both')]
    def panel(es,boot=False):
        ts=[(ep,q) for ep in es for q in Q];n=len(ts);out={}
        for a in policies:
            values=[by[t][a] for t in ts]
            c=Counter(category(v) for v in values)
            totals=[sum(v['interval'][i] for v in values) for i in (0,1)]
            out[a]=dict(**{k:c[k] for k in ('correct','wrong','abstain','unresolved')},correct_bounds=totals,
                accuracy_bounds=[v/n for v in totals],known_answer_coverage=(c['correct']+c['wrong'])/n,
                correct_given_known_answer=c['correct']/(c['correct']+c['wrong']) if c['correct']+c['wrong'] else None)
        gaps={}
        for a,b in contrasts:
            term=[(a,1),(b,-1)]
            g={t:d.bound({k:v['interval'] for k,v in by[t].items()},term) for t in ts}
            vals=[tuple(sum(g[ep,q][i] for q in Q) for i in (0,1)) for ep in es]
            net=[sum(v[i] for v in vals) for i in (0,1)]
            signs=lambda z: 'win' if z[0]>0 else 'loss' if z[1]<0 else 'tie' if z==(0,0) else 'ambiguous'
            transitions=Counter(category(by[t][b])+'->'+category(by[t][a]) for t in ts)
            row=dict(net_correct=net,mean_gap=[v/n for v in net],question_sign_counts=dict(Counter(signs(v) for v in g.values())),
                component_sign_counts=dict(Counter(signs(v) for v in vals)),transitions_from_second_to_first=dict(transitions))
            if boot:row['descriptive_bootstrap_outer_95_pct']=d.bootstrap(vals)
            gaps[a+'_minus_'+b]=row
        return dict(components=len(es),questions=n,policies=out,contrasts=gaps)
    es=sorted(scenarios);main=panel(es,with_bootstrap)
    # Exact resolved recovery vs ambiguity-aware identification; abstention is a known noncorrect answer.
    recovery=Counter()
    for t,v in by.items():
        l,u=v['S_target_bridge']['interval'];p,r=v['M_target']['interval']
        if l!=u or p!=r:recovery['unresolved_pair']+=1
        elif p and not l:recovery['M_only_correct']+=1
        elif l and not p:recovery['S_only_correct']+=1
        elif p and l:recovery['both_correct']+=1
        else:recovery['both_noncorrect']+=1
    telemetry={}
    for a in ARMS:
        rs=[results[j['request_sha256']] for j in x.jobs if j['arm']==a]
        ts=[v.get('telemetry',{}) for v in rs]
        def numbers(k):
            return [v[k] for v in ts if type(v.get(k)) is int]
        pc=numbers('prompt_eval_count');cc=numbers('prompt_eval_cached_count')
        wall=[v['wall_seconds'] for v in rs if isinstance(v.get('wall_seconds'),(int,float))]
        telemetry[a]=dict(known_prompt_count=len(pc),prompt_eval_count_range=[min(pc),max(pc)] if pc else None,
            prompt_eval_count_sum=sum(pc),known_cache_count=len(cc),prompt_eval_cached_count_sum=sum(cc),
            known_wall_seconds=len(wall),wall_seconds_total=sum(wall))
    return dict(status='step42a_visual_reference_exploratory_complete',overall=main,
        by_scenario={s:panel([ep for ep in es if scenarios[ep]==s]) for s in sorted(set(scenarios.values()))},
        primary_resolved_recovery={k:recovery[k] for k in ('both_correct','M_only_correct','S_only_correct','both_noncorrect','unresolved_pair')},
        costs=cost_report(x.jobs),telemetry=telemetry,generation_attempt_slots=len(x.jobs),model_calls=len(x.jobs),
        call_count_scope='Journal attempt slots, including interrupted intents; no retries.',
        generation_status_counts=dict(Counter(s['status'] for s in scores.values())),bootstrap_seed=d.SEED,
        bootstrap_draws=d.DRAWS if with_bootstrap else 0,scope=PLAN['scope'],limits=PLAN['limits'],**FLAGS),scores

def execute(d,m,x,out,api,verify,resume,verbose=True):
    check(out.is_dir() and not out.is_symlink(),'Unsafe run directory')
    gen=out/'generation';check(not gen.is_symlink(),'Unsafe generation path')
    for sub in ('intents','receipts'):
        path=gen/sub;check(not path.is_symlink(),'Unsafe journal');path.mkdir(exist_ok=True,parents=True)
        check(all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'Unsafe journal member')
    names=lambda sub:{p.name for p in (gen/sub).iterdir()}
    order=[j['request_sha256']+'.json' for j in x.jobs];existing=names('intents')
    check(names('receipts')<=existing and existing==set(order[:len(existing)]),'Bad journal prefix')
    results={}
    for i,j in enumerate(x.jobs,1):
        k=j['request_sha256'];b=x.bodies[k];messages=b['messages']
        check(sha(enc(b))==k and b['model']==d.TAG and len(messages)==1 and messages[0]['role']=='user','Request guard')
        imgs=[base64.b64decode(v,validate=True) for v in messages[0]['images']]
        check([sha(v) for v in imgs]==j['attachment_hashes'] and sum(map(len,imgs))==j['image_bytes'] and
            (len(imgs)==1 and sha(imgs[0])==j['target_M_sha256'] if j['arm']=='M_target' else not imgs),'Attachment guard')
        if k+'.json' not in existing:verify()
        v=m.a.call_once(out,'generation',k,b,dict(tag=d.TAG,digest=d.DIGEST),api,
            lambda raw,ps,ident:m.a.parse_generation(raw,ps,ident,{'diag':m.diag}),resume,len(x.jobs))
        results[k]=v
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(completed=i,total=len(x.jobs),status=d.score(j,v)['status'])),flush=True)
    check(names('intents')==names('receipts')==set(order),'Run coverage')
    return results

def run(root,d,e,m,pin,cap,resume):
    check(pin and cap==CAP,'Exact authorization of 152 generation calls and lock manifest required')
    ld,lr=e.tree_reader(root/LOCK,pin)
    x=prepare(root,d,e,m)
    check(set(ld)==set(x.files) and all(lr(n)==v for n,v in x.files.items()),'Locked input changed')
    api,verify=m.p.api_for(m.diag);out=root/RUN
    auth=dict(lock_manifest_sha256=pin,audit_manifest_sha256=AUDIT,script_sha256=own(),authorized_generation=cap,authorized_judge=0)
    with (root/BASE/'.step42a_guard').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Existing sealed run preserved')
        if resume:
            check(out.is_dir() and m.a.read(out/'authorization.json')==auth,'Resume authorization mismatch')
        else:
            check(not out.exists(),'Run exists; use resume only for unfinished run')
            verify();out.mkdir();m.a.journal(out/'authorization.json',auth)
        try:results=execute(d,m,x,out,api,verify,resume)
        except m.a.Paused:return dict(status='step42a_paused_attempt_consumed',resume_only=True,**FLAGS)
        verify();summary,scores=report(d,x,results)
        summary.update(lock_manifest_sha256=pin,audit_manifest_sha256=AUDIT,old_run_manifest_sha256=OLD_RUN)
        m.a.save_equal(out/'scores_private.json',scores)
        m.a.save_equal(out/'summary.json',summary)
        return dict(summary,run_manifest_sha256=m.a.seal(out))

def selftest(d,m):
    eps={};pixels={};old={}
    for i in range(38):
        ep=f'X{i:03d}';aliases={'pathA':'I1','pathB':'I2'}
        history=[dict(round=0,role='user',parts=[dict(type='image',alias=a,source_image_index=p) for p,a in aliases.items()]),
                 dict(round=0,role='assistant',parts=[dict(type='text',text='synthetic '+ep)])]
        notes={'A':'red square','B':'blue circle 雪'};items={}
        for q in Q:
            pixel=b'\xff\xd8'+enc([ep,q])+b'\xff\xd9' # mock bytes; only real sealed JPEGs reach production.
            pixels[ep,q]=pixel
            alias=aliases['path'+q]
            items[q]=dict(alias=alias,M_sha256=sha(pixel),options={'A':'red','B':'blue'},question='Which color?',
                correct_position=q,review={'reason':'PRIVATE KEY EXPLANATION'})
            old[ep,q]={a:dict(expected=q,scenario='synthetic',request_sha256=sha(enc(['old',ep,q,a])),
                score=dict(answer=q if a in ('target','both') else 'UNKNOWN',interval=[int(a in ('target','both'))]*2,
                status='scored' if a in ('target','both') else 'abstain'),
                memory_bytes=len(enc(history))+len(m.w.block({alias:notes[q]}).encode())) for a in OLD}
        eps[ep]=dict(history=history,aliases=aliases,items=items,notes=notes,plan=dict(scenario='synthetic',budget_caps=[500,1000,10000]))
    jobs,bodies=schedule(d,m,eps,pixels,old)
    check(len(jobs)==CAP and all(b'PRIVATE KEY EXPLANATION' not in enc(b) for b in bodies.values()),'Question-only')
    # Both expected positions can flip without affecting any request bytes.
    for ep,x in eps.items():
        for q,y in x['items'].items():
            flipped='B' if q=='A' else 'A';y['correct_position']=flipped
            for a in OLD:old[ep,q][a]['expected']=flipped
    check(schedule(d,m,eps,pixels,old)[1]==bodies,'Answer key leak')
    # Restore old key and verify one failed intent consumes its slot, never retried.
    for ep,x in eps.items():
        for q,y in x['items'].items():
            y['correct_position']=q
            for a in OLD:old[ep,q][a]['expected']=q
    js={j['request_sha256']:j for j in jobs};seen=set()
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=d.TAG,digest=d.DIGEST,context_length=32768)])
        k=sha(enc(body));check(path=='/api/chat' and k in js and k not in seen,'Mock retry or request')
        seen.add(k)
        if len(seen)==5:raise TimeoutError('mock consumed')
        j=js[k];ans=j['expected'] if j['arm']=='M_target' else 'UNKNOWN'
        return dict(model=d.TAG,done=True,done_reason='stop',prompt_eval_count=300,eval_count=1,message=dict(content=ans))
    x=SimpleNamespace(jobs=jobs,bodies=bodies,olds=old)
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        try:execute(d,m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:check(len(seen)==5,'Mock pause')
        else:raise ValueError('No pause')
        rs=execute(d,m,x,out,mock,lambda:None,True,False)
        check(rs==execute(d,m,x,out,mock,lambda:None,True,False) and len(seen)==CAP,'No retry/replay')
        s,sc=report(d,x,rs,False);b=s['overall']['contrasts']['M_target_minus_S_target_bridge']['net_correct']
        check(b==[75,76] and s['primary_resolved_recovery']['M_only_correct']==75 and
            s['primary_resolved_recovery']['unresolved_pair']==1,'Paired unknown bounds')
        check(category(d.score(jobs[0],dict(scoreable=True,candidate_answer='A explanation')))=='unresolved','Invalid format')
    return dict(status='step42a_self_test_passed',synthetic_components=38,synthetic_slots=CAP,same_question_hash=True,
        independent_key_rendering=True,exact_pixel_binding=True,strict_no_retry=True,paired_unknown_bounds=True,model_calls=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','lock','run','resume'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--lock-manifest');p.add_argument('--authorize-generation-calls',type=int)
    args=p.parse_args();root=args.root.resolve();d,e,m=dependencies(root)
    if args.action=='self-test':res=selftest(d,m)
    elif args.action=='lock':
        x=prepare(root,d,e,m)
        pin=m.rv.a.seal(root/LOCK,{n:enc(v) for n,v in x.files.items()})
        res=dict(x.info,lock_manifest_sha256=pin)
    else:res=run(root,d,e,m,args.lock_manifest,args.authorize_generation_calls,args.action=='resume')
    print(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),flush=True)

if __name__=='__main__':main()
