#!/usr/bin/env python3
"""BAMO Step41D. Cross two verified visual questions with four note allocations.
Use only the previously opened C panel and already stored Step35 sketches.
No source QA, pixels, judge, or new writes. Lock before local generation.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
LOCK=BASE/'yanami_step41d_visual_memory_cross_lock_v1'
RUN=BASE/'yanami_step41d_visual_memory_cross_run_v1'
REVIEW='6c55c5c9503ac6a46564570ef91ac0013ca399c96d618231c56e15aebc832af6'
VERIFIERS={
    'V1':'a8a4ffc117a561b461f7f99c04de24061e6c1de4630f3d37af23a39b6f8e4663',
    'V2':'01ffa2a4b0dc10e653fb28515f7fb2bba44372aa4ac63883e114e6870c1fed3e'}
PINS={
    'review_step41c_visual_pairs.py':'8ec7e3c61bf393e46f5fa84b8cbe5eacc6436d44f43575e8dd24c16540178690',
    'audit_step39b_history_routing.py':'9231e5221d599706edd73e57683dd223b7a0b71a667af729d20323bc4702bd6c',
    'prepare_step33_yanami_context.py':'6fbe18b9204d6de6d6d72e5cfae2734427111708549b69d7999a4f5bd3721c55',
    'run_step35_semantic_sketch_pilot.py':'721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8',
    'run_step40a_sketch_ablation.py':'18bbe63b0016544c120bd8da5c8611233fff61f26a6a9301ad4e259807a46909'}
WR='417d1d2195b25ba75548d4a2813f2998b3598e6e8bee394c15ef00250c32158e'
WL='aab7c5a8f8f2823586226bd7cf363c2b60989b3b1802f8b1263d3a675511ba6d'
TAG='qwen3.5:27b'
DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
VERSION='0.40.18'
Q=('A','B')
ARMS=('D','note_A','note_B','both')
SEED=20261216
DRAWS=20000
FLAGS=dict(source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,
           original_scores_read=0,network_downloads=0,new_sketch_writes=0,judge_calls=0,
           original_results_changed=False,prospective_evidence=False,calibration_authorized=False,
           independent_human_gold=False,context_truncation_certified=False)
TASK=('For the specified historical image, answer the visual multiple-choice question using only '
      'the recorded history and stored notes if present. Return exactly A or B, or UNKNOWN '
      'if the available evidence is insufficient. Do not include any explanation.')
PLAN=dict(version='step41d_visual_memory_cross_v1',
    scope='38 previously observed C components, excluding C002/C034 before image selection. Newly authored and separately model-verified questions, no official QA score changes. Exploratory, not a new held-out sample.',
    allocation='Each episode has two fixed M image identities A/B (private roles). Four allocations D=text only, note_A, note_B, both. Both questions use all four allocations. Keep complete original history and option order fixed. Use original Step35 UTF-8 note serialization. No pixel payloads, no other notes.',
    primary='Equal-weight episode contrast: (Y(A|note_A)+Y(B|note_B)-Y(A|note_B)-Y(B|note_A))/2. Report interval bounds, resolved/tied/ambiguous episodes and target/peer differences from D. Target uses the question identity and is an oracle diagnostic, not deployable pre-write selection.',
    controls='Report D, note_A, note_B, both as fixed per-episode allocations, and uniformly random one-note expected accuracy. Target/peer use each single-note allocation once in every episode, so aggregate bytes match exactly, including history. Single requests need not match tokens or bytes.',
    scoring='Strip surrounding whitespace. Exact A/B compared with preassigned key, UNKNOWN scored zero. Any malformed output or operational failure unknown [0,1]. No judge. Strict no retry; exact request identity and stable schedule.',
    uncertainty='Identification bounds from linear expressions in binary unknown slots. Episode resampling 20000 draws with fixed Python Random seed; outer percentile envelope is descriptive and approximate. No calibration, noninferiority or population claim.',
    limits='Image-only questions may be answered from history, choice cues or correlated images. No pixel baseline in this locked design. No independent human gold. Two same-model blind sessions do not imply independent errors. No writes saved by this retrospective diagnostic.',
    task=TASK,seed=SEED,bootstrap_draws=DRAWS,model=TAG,digest=DIGEST,ollama_version=VERSION)
def check(c,m):
    if not c:raise ValueError(m)
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def checked(p,pin):
    check(p.is_file() and not p.is_symlink(),'Missing or unsafe '+str(p))
    b=p.read_bytes();check(sha(b)==pin,'SHA256 mismatch '+str(p));return b
def module(path,pin):
    ns=dict(__name__='pinned41d',__file__=str(path))
    exec(compile(checked(path,pin),str(path),'exec'),ns)
    return SimpleNamespace(**ns)

def dependencies(root):
    src=root/'experiments/step33'
    m={name:module(src/name,pin) for name,pin in PINS.items() if name!='review_step41c_visual_pairs.py'}
    # Step41C resolves its own pinned parent script in this directory.
    rv=module(src/'review_step41c_visual_pairs.py',PINS['review_step41c_visual_pairs.py'])
    p=m['run_step40a_sketch_ablation.py']
    a,diag=p.deps(root)
    check((p.TAG,p.DIGEST,p.VERSION,a.TAG,a.GDIG)==(TAG,DIGEST,VERSION,TAG,DIGEST),'Generator identity')
    return SimpleNamespace(rv=rv,p=p,a=a,diag=diag,b=m['audit_step39b_history_routing.py'],
        ctx=m['prepare_step33_yanami_context.py'],w=m['run_step35_semantic_sketch_pilot.py'])

def verified_pairs(root,m,pin):
    rv=m.rv
    # Replay the actual author/verification packages and the local alias mapping.
    rows,refs,report=rv.prepare(root,Path.home()/'Downloads')
    check(report['review_manifest_sha256']==REVIEW,'Review packet manifest')
    d=m.p.reader(root/rv.RESULT,pin)
    submissions={v:d(v+'_private.json',True) for v in rv.VS}
    check({v:sha(b) for v,b in submissions.items()}==VERIFIERS,'Verification submission changed')
    pairs,s=rv.decide(rows,refs,submissions)
    s.update(review_manifest_sha256=REVIEW,script_sha256=PINS['review_step41c_visual_pairs.py'])
    check(d('summary.json')==s and d('pairs_private.json')==pairs,'Decision replay')
    check(s['item_counts']=={'pass':76} and s['complete_pairs']==38,'Verified pair count')
    return pairs

def bind_histories(m,pairs,ids,plans,records,notes,write_jobs,write_protocol,write_read):
    eps={}
    by={(p['scenario'],p['sample_id']):p for p in plans}
    jobs={(j['episode'],j['alias']):j for j in write_jobs}
    ident=write_protocol['identity']['generator']
    check(ident['tag']==TAG and ident['digest']==DIGEST and write_protocol['identity']['ollama_version']==VERSION,'Writer identity')
    check(len(jobs)==len(write_jobs)==183,'Writer job count')
    for e,t in sorted(pairs.items()):
        if not t['eligible']:continue
        i=ids[e];p=by[i['scenario'],i['sample_id']]
        raw=records[p['source_history_sha256']]
        check(i['episode']==e and i['component_id']==p['component_id'] and p['offline_cost_eligible'] and
              all(raw[k]==p[k] for k in ('scenario','sample_id','history_image_paths')),'Old component/history binding')
        h,aliases=m.ctx.materialize(raw)
        check(sha(pack(h))==p['history_sha256'] and len(pack(h))==p['history_bytes'] and len(aliases)==p['q'],'History byte/hash replay')
        check(p['alias_map']==[dict(path=k,alias=v) for k,v in aliases.items()],'Alias order')
        image_hash={a:x['M_sha256'] for a,x in zip(aliases.values(),p['image_payloads'])}
        check(len(image_hash)==p['q'] and len(p['image_payloads'])==p['q'] and set(notes[e])==set(image_hash),'Note table')
        selected={}
        for r in Q:
            y=t['items'][r];alias=y['alias'];j=jobs[e,alias]
            check(y['review']['outcome']=='pass' and image_hash[alias]==y['M_sha256']==j['image_sha256'],'M binding')
            check(j['group']==sha(pack(['step35_sketch_write_v1',e,alias])),'Writer group')
            intent=write_read('write/intents/'+j['group']+'.json')
            receipt=write_read('write/receipts/'+j['group']+'.json')
            check(intent==receipt['intent']==dict(cell=j['group'],model=TAG,digest=DIGEST,request_sha256=j['request_sha256']),'Writer journal binding')
            v=m.w.sketch_result(receipt['result'])
            check(v['status']=='stored' and v['text']==notes[e][alias],'Stored note mismatch')
            selected[r]=v['text']
        check(t['items']['A']['alias']!=t['items']['B']['alias'] and t['items']['A']['M_sha256']!=t['items']['B']['M_sha256'],'Distinct physical images')
        eps[e]=dict(history=h,aliases=aliases,plan=p,notes=selected,items=t['items'])
    check(len(eps)==38 and len({x['plan']['component_id'] for x in eps.values()})==38,'Eligible component scope')
    return eps

def sources(root,m,pin):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    check(pin and len(pin)==64,'Pass Step41C decision manifest')
    pairs=verified_pairs(root,m,pin)
    b,w=m.b,m.w
    ids=b.source(root,'static_calibration_lock','binding_private.json')
    plans=b.source(root,'context_plan','context_plans_private.json')
    by={(p['scenario'],p['sample_id']):p for p in plans}
    check(len(by)==len(plans)==377 and set(pairs)==set(ids)-{'C002','C034'},'Old-panel scope')
    wanted={by[ids[e]['scenario'],ids[e]['sample_id']]['source_history_sha256'] for e in pairs}
    check(len(wanted)==38,'Unique histories')
    records=b.extract(b.source(root,'history_inventory','histories_private.json',True),wanted,400)
    wl=m.p.reader(root/w.WL,WL);wr=m.p.reader(root/w.WR,WR)
    wp=wl('protocol.json');ws=wr('summary.json')
    check(wp['script_sha256']==PINS['run_step35_semantic_sketch_pilot.py'] and wp['input']=='one M JPEG, no history, no alias, no QA' and
          wp['prompt']==w.PROMPT and wp['write_cap']==183 and ws['write_lock_manifest_sha256']==WL and
          ws['stored_sketches']==ws['write_attempts']==183,'Writer protocol')
    jobs=wl('write_plan_private.json')
    check(sha(pack(jobs))==wp['jobs_sha256'],'Writer plan hash')
    notes=wr('sketches_private.json')
    return bind_histories(m,pairs,ids,plans,records,notes,jobs,wp,wr)

def make(m,x,question,aliases):
    y=x['items'][question]
    # No answer key or author/verifier explanation is passed to this function's renderer.
    # Its only question input is the target alias and two display choices.
    opts=y['options']
    check(set(opts)==set(Q) and isinstance(y['question'],str) and y['question'].endswith('?'),'Question schema')
    question_text=TASK+'\nHistorical image alias: '+y['alias']+'\n'+y['question']+'\nA. '+opts['A']+'\nB. '+opts['B']
    prompt,images=m.ctx.render(x['history'],x['aliases'],{},'D'*len(x['aliases']),question_text)
    check(not images,'Pixels leaked')
    suffix='\n\nEvaluation question: '+question_text+'\nAnswer:'
    check(prompt.endswith(suffix),'Renderer boundary')
    selected={x['items'][r]['alias']:x['notes'][r] for r in aliases}
    block=m.w.block(selected)
    text=prompt[:-len(suffix)]+block+suffix
    body=dict(model=TAG,messages=[dict(role='user',content=text,images=[])],stream=False,think=False,
              truncate=False,shift=False,options=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026),keep_alive='5m')
    return body,len(pack(x['history']))+len(block.encode()),len(text.encode())

def schedule(m,eps):
    jobs=[];bodies={};cost={}
    allocation={'D':[],'note_A':['A'],'note_B':['B'],'both':['A','B']}
    for e,x in sorted(eps.items()):
        cost[e]={}
        for q in Q:
            target=x['items'][q]
            check(target['correct_position'] in Q,'Evaluation key')
            for arm,roles in allocation.items():
                b,mem,pb=make(m,x,q,roles)
                k=sha(pack(b))
                check(k not in bodies,'Duplicate physical request')
                bodies[k]=b
                check(cost[e].setdefault(arm,mem)==mem,'Question dependent memory cost')
                jobs.append(dict(episode=e,scenario=x['plan']['scenario'],question_role=q,arm=arm,
                    aliases=[x['items'][r]['alias'] for r in roles],expected=target['correct_position'],
                    memory_bytes=mem,prompt_bytes=pb,request_sha256=k))
        v=cost[e]
        check(v['D']<min(v['note_A'],v['note_B'])<=max(v['note_A'],v['note_B'])<v['both'],'Storage monotonicity')
    check(len(jobs)==len(bodies)==8*len(eps),'Schedule coverage')
    jobs.sort(key=lambda j:sha(pack(['step41d-order',j['request_sha256']])))
    return jobs,bodies,cost

def cost_report(cost):
    totals={a:sum(x[a] for x in cost.values()) for a in ARMS}
    # In each component both target and peer use the identical two single-note bodies across two queries.
    single=totals['note_A']+totals['note_B']
    return dict(per_dialogue_fixed_allocations_total_bytes=totals,
                target_two_query_bytes=single,peer_two_query_bytes=single,
                mean_one_note_dialogue_bytes=single/(2*len(cost)),
                both_notes_dialogue_bytes=totals['both']/len(cost),text_dialogue_bytes=totals['D']/len(cost),
                memory_byte_matched_primary=True,actual_note_writes_saved_claimed=False)

def prepare(root,m,pin):
    eps=sources(root,m,pin)
    jobs,bodies,cost=schedule(m,eps)
    check(len(jobs)==304 and Counter(j['expected'] for j in jobs)=={'A':152,'B':152},'Pinned question/option coverage')
    protocol=dict(PLAN,script_sha256=own(),decision_manifest_sha256=pin,review_manifest_sha256=REVIEW,
                  write_lock_manifest_sha256=WL,write_run_manifest_sha256=WR,dependencies=PINS,
                  generation_cap=len(jobs),judge_cap=0)
    info=dict(status='step41d_visual_memory_cross_locked_authorization_pending',
              components=len(eps),questions=2*len(eps),logical_slots=len(jobs),unique_requests=len(bodies),
              generation_authorization_required=len(jobs),model_calls=0,
              minimum_budget_fits_both=sum(cost[e]['both']<=min(x['plan']['budget_caps']) for e,x in eps.items()),
              costs=cost_report(cost),**FLAGS)
    files={'protocol.json':protocol,'jobs_private.json':jobs,'costs_private.json':cost,'summary.json':info}
    return SimpleNamespace(jobs=jobs,bodies=bodies,cost=cost,files=files,info=info)

def score(j,v):
    if not v.get('scoreable'):
        return dict(status=v['status'],answer=None,interval=[0,1])
    t=v['candidate_answer'].strip()
    if t in ('A','B','UNKNOWN'):
        n=int(t==j['expected'])
        return dict(status='abstain' if t=='UNKNOWN' else 'scored',answer=t,interval=[n,n])
    return dict(status='invalid_format',answer=None,interval=[0,1])

def bound(cells,terms):
    # Repeated unknown cells cancel by net coefficient before bounding.
    c=Counter()
    for k,w in terms:c[k]+=w
    lo=hi=0
    for k,w in c.items():
        l,u=cells[k]
        lo+=min(w*l,w*u);hi+=max(w*l,w*u)
    return lo,hi

def bootstrap(vals):
    rng=random.Random(SEED);lo=[];hi=[];n=len(vals)
    for _ in range(DRAWS):
        sample=[vals[rng.randrange(n)] for _ in range(n)]
        lo.append(sum(x[0] for x in sample)/(2*n));hi.append(sum(x[1] for x in sample)/(2*n))
    lo.sort();hi.sort()
    return [lo[int(.025*DRAWS)],hi[int(.975*DRAWS)-1]]

def report(jobs,results,cost,with_bootstrap=True):
    check(set(results)=={j['request_sha256'] for j in jobs},'Run coverage')
    by={};all_scores={};scenarios={}
    for j in jobs:
        e,q,arm=j['episode'],j['question_role'],j['arm'];k=j['request_sha256']
        v=score(j,results[k]);all_scores[k]=v
        check((q,arm) not in by.setdefault(e,{}),'Repeated evaluation cell')
        by[e][q,arm]=v['interval'];scenarios[e]=j['scenario']
    def target(q):return 'note_'+q
    def peer(q):return 'note_'+('B' if q=='A' else 'A')
    methods={a:[(q,a) for q in Q] for a in ARMS}
    methods.update(target=[(q,target(q)) for q in Q],peer=[(q,peer(q)) for q in Q])
    contrasts=[('target','peer'),('target','D'),('peer','D'),('both','D'),('both','target'),('note_A','D'),('note_B','D')]
    def panel(es,do_bootstrap=False):
        n=len(es);d=2*n
        totals={a:[sum(by[e][k][i] for e in es for k in ks) for i in (0,1)] for a,ks in methods.items()}
        correct={a:dict(correct=v,accuracy=[g/d for g in v]) for a,v in totals.items()}
        correct['uniform_random_single_note']=dict(expected_correct=[(totals['note_A'][i]+totals['note_B'][i])/2 for i in (0,1)],
            accuracy=[(totals['note_A'][i]+totals['note_B'][i])/(2*d) for i in (0,1)])
        out={}
        for a,b in contrasts:
            terms=[(k,1) for k in methods[a]]+[(k,-1) for k in methods[b]]
            vals=[bound(by[e],terms) for e in es]
            net=[sum(v[i] for v in vals) for i in (0,1)]
            signs=Counter('win' if l>0 else 'loss' if u<0 else 'tie' if l==u==0 else 'ambiguous' for l,u in vals)
            row=dict(net_correct=net,mean_gap=[x/d for x in net],episode_sign_counts={k:signs[k] for k in ('win','loss','tie','ambiguous')})
            if a=='target' and b=='peer':
                per=[bound(by[e],[((q,target(q)),1),((q,peer(q)),-1)]) for e in es for q in Q]
                row['question_counts']=dict(Counter('win' if l>0 else 'loss' if u<0 else 'tie' if l==u==0 else 'ambiguous' for l,u in per))
                if do_bootstrap:row['descriptive_bootstrap_outer_95_pct']=bootstrap(vals)
            out[a+'_minus_'+b]=row
        patterns=Counter()
        for e in es:
            for q in Q:
                v=[by[e][q,a] for a in ('D',target(q),peer(q),'both')]
                patterns[''.join(str(l) if l==u else '?' for l,u in v)]+=1
        return dict(components=n,questions=d,policies=correct,contrasts=out,question_patterns_D_target_peer_both=dict(patterns))
    es=sorted(by)
    out=dict(status='step41d_visual_memory_cross_exploratory_complete',overall=panel(es,with_bootstrap),
             by_scenario={s:panel([e for e in es if scenarios[e]==s]) for s in sorted(set(scenarios.values()))},
             generation_attempt_slots=len(jobs),model_calls=len(jobs),generation_status_counts=dict(Counter(x['status'] for x in all_scores.values())),
             costs=cost_report(cost),bootstrap_seed=SEED,bootstrap_draws=DRAWS if with_bootstrap else 0,
             scope=PLAN['scope'],limits=PLAN['limits'],**FLAGS)
    return out,all_scores

def execute(m,x,out,api,verify,resume,verbose=True):
    check(out.is_dir() and not out.is_symlink(),'Run directory')
    for sub in ('intents','receipts'):
        d=out/'generation'/sub
        check(not d.is_symlink(),'Unsafe journal')
        d.mkdir(exist_ok=True,parents=True)
        check(all(p.is_file() and not p.is_symlink() for p in d.iterdir()),'Unsafe journal member')
    order=[j['request_sha256']+'.json' for j in x.jobs]
    def names(s):return {p.name for p in (out/'generation'/s).iterdir()}
    existing=names('intents')
    check(names('receipts')<=existing and existing==set(order[:len(existing)]),'Bad journal prefix')
    results={}
    for i,j in enumerate(x.jobs,1):
        k=j['request_sha256'];b=x.bodies[k]
        check(sha(pack(b))==k and b['model']==TAG and b['messages'][0]['images']==[],'Request changed')
        if k+'.json' not in existing:verify()
        v=m.a.call_once(out,'generation',k,b,dict(tag=TAG,digest=DIGEST),api,
            lambda raw,ps,ident:m.a.parse_generation(raw,ps,ident,{'diag':m.diag}),resume,len(x.jobs))
        results[k]=v
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(completed=i,total=len(x.jobs),status=score(j,v)['status'])),flush=True)
    check(names('intents')==names('receipts')==set(order),'Run coverage')
    return results

def run(root,m,decision,pin,cap,resume):
    check(pin and cap==304,'Exact generation authorization of 304 and lock manifest required')
    locked=m.p.reader(root/LOCK,pin)
    x=prepare(root,m,decision)
    check(all(locked(n)==v for n,v in x.files.items()),'Locked request or scope changed')
    api,verify=m.p.api_for(m.diag)
    out=root/RUN
    auth=dict(lock_manifest_sha256=pin,decision_manifest_sha256=decision,script_sha256=own(),authorized_generation=cap,authorized_judge=0)
    with (root/BASE/'.step41d_guard').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Existing sealed run preserved')
        if resume:
            check(out.is_dir() and m.a.read(out/'authorization.json')==auth,'Resume requires identical authorization')
        else:
            check(not out.exists(),'Run exists; use resume only for unfinished run')
            verify();out.mkdir();m.a.journal(out/'authorization.json',auth)
        try:results=execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            return dict(status='step41d_paused_attempt_consumed',resume_only=True,**FLAGS)
        verify()
        summary,scores=report(x.jobs,results,x.cost)
        summary.update(lock_manifest_sha256=pin,decision_manifest_sha256=decision)
        m.a.save_equal(out/'scores_private.json',scores)
        m.a.save_equal(out/'summary.json',summary)
        return dict(summary,run_manifest_sha256=m.a.seal(out))

def selftest(m):
    eps={}
    for i in range(38):
        e=f'C{i:03d}'
        history=[dict(round=0,role='user',parts=[dict(type='image',alias='I1',source_image_index='src1'),dict(type='image',alias='I2',source_image_index='src2')]),dict(round=0,role='assistant',parts=[dict(type='text',text='history '+e)])]
        items={r:dict(alias='I'+str(j+1),question='Which color?',options={'A':'Red','B':'Blue'},
                      correct_position=r,private_evidence='DO NOT EXPORT') for j,r in enumerate(Q)}
        eps[e]=dict(history=history,aliases={'path1':'I1','path2':'I2'},items=items,notes={'A':'red ','B':'a blue square 雪'},plan=dict(scenario='synthetic'))
    jobs,bodies,cost=schedule(m,eps)
    check(len(jobs)==304 and all(b'DO NOT EXPORT' not in pack(b) and not b['messages'][0]['images'] for b in bodies.values()),'Question-only input')
    # Swapping evaluation keys must leave the *entire* request set unchanged.
    for x in eps.values():
        for y in x['items'].values():y['correct_position']='A' if y['correct_position']=='B' else 'B'
    check(schedule(m,eps)[1]==bodies,'Answer key entered renderer')
    js={j['request_sha256']:j for j in jobs}
    counts=set()
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=TAG,digest=DIGEST,context_length=32768)])
        k=sha(pack(body));check(path=='/api/chat' and k in js and k not in counts,'Mock request')
        counts.add(k);j=js[k]
        if len(counts)==5:raise TimeoutError('mock')
        ans=j['expected'] if j['arm'] in ('note_'+j['question_role'],'both') else 'UNKNOWN'
        return dict(model=TAG,done=True,done_reason='stop',prompt_eval_count=300,eval_count=1,message=dict(content=ans))
    x=SimpleNamespace(jobs=jobs,bodies=bodies,cost=cost)
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        try:execute(m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:check(len(counts)==5,'Pause')
        else:raise ValueError('Expected mock interruption')
        r=execute(m,x,out,mock,lambda:None,True,False)
        check(len(counts)==304 and r==execute(m,x,out,mock,lambda:None,True,False),'No retry/replay')
        s,scores=report(jobs,r,cost,False)
        gap=s['overall']['contrasts']['target_minus_peer']['net_correct']
        check(gap[0]>=75 and gap[1]==76 and s['generation_status_counts']['failed']==1,'Paired bounds')
        check(score(jobs[0],dict(scoreable=True,candidate_answer='A explanation'))['interval']==[0,1],'Malformed output')
        check(bound({'k':[0,1]},[('k',1),('k',-1)])==(0,0),'Unknown cancellation')
    return dict(status='step41d_self_test_passed',synthetic_components=38,synthetic_slots=304,
                isolated_answer_key=True,equal_aggregate_primary_bytes=True,exact_scoring=True,
                strict_no_retry=True,model_calls=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','lock','run','resume'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--decision-manifest')
    p.add_argument('--lock-manifest')
    p.add_argument('--authorize-generation-calls',type=int)
    args=p.parse_args();root=args.root.resolve();m=dependencies(root)
    if args.action=='self-test':res=selftest(m)
    elif args.action=='lock':
        x=prepare(root,m,args.decision_manifest)
        pin=m.rv.a.seal(root/LOCK,{n:pack(v) for n,v in x.files.items()})
        res=dict(x.info,lock_manifest_sha256=pin)
    else:res=run(root,m,args.decision_manifest,args.lock_manifest,args.authorize_generation_calls,args.action=='resume')
    print(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
