#!/usr/bin/env python3
"""BAMO 42C: all 76 L representations on the frozen Step41/42 panel.
Compare S/L/M and replay query-time exact UNKNOWN ladders under three byte caps.
Never read official/source QA, new histories or generate new notes. L is the
original pinned 128-side JPEG, not a resize of the M JPEG. Lock before inference.
"""
import argparse
import base64
from collections import Counter, defaultdict
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
LOCK=BASE/'yanami_step42c_low_image_reference_lock_v1'
RUN=BASE/'yanami_step42c_low_image_reference_run_v1'
PARENT='eda9da795e21c136e34cd781ebdf4be424cf4f6313214da492b469ebf80796ac'
AUDIT='d8bd7e01ad50f5b4eb2970b427cc28f5d811dc3af57cb929374d35d6fd6679b7'
SOURCE_LOCK='bab8121b58e587255665158e04c5ab0a95941aeb65a263e4002dd42bf2a382ed'
SOURCE_RUN='70c73650df679cc81ecc432996a5d463679d7b118a25a0b9ac4a376cf058acde'
RENDER_PIN='00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'
CAP=76
Q=('A','B')
FLAGS=dict(source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,network_downloads=0,
    new_sketch_writes=0,judge_calls=0,original_results_changed=False,prospective_evidence=False,
    calibration_authorized=False,independent_human_gold=False,context_truncation_certified=False)
PLAN=dict(version='step42c_low_image_reference_v1',
    scope='Exactly all 76 authored and separately model-assisted verified items from the old 38 C components, same target image as Step42A. No filtering by S/M outcomes, no independent held-out cohort.',
    input='Only the image field of the reconstructed Step42A M request changes: replace exact pinned M JPEG with its exact pinned L JPEG (original source RGB, max side 128, JPEG quality 90). Full text, question, alias, options, model and decoding parameters are byte-identical otherwise. Reconstruct L and M from cached raw bytes under original renderer fingerprint and pin both. Never derive L from M.',
    primary='L minus S and M minus L on the full panel as paired descriptive representation contrasts; retain malformed or failed output as [0,1], exact UNKNOWN is 0. Episode bootstrap outer percentile bounds with original seed/draws. No noninferiority or universal ordering claim.',
    secondary='Replay fixed S, L-if-feasible-else-S, M-if-feasible-else-S, S->M, S->L, S->L->M, and L-if-feasible-else-S then M. Each transition requires the current response be exact UNKNOWN and the next representation fit the original per-request logical memory cap. Never inspect ground truth to select. If L unavailable, an M-only fallback is permissible if feasible; strict L<M means that case cannot arise. Malformed, failed, and wrong explicit outputs do not trigger fallback. No actual sequential pipeline run.',
    costs='Logical per-request bytes = canonical full historical text bytes + one serialized note or one JPEG payload. Cumulative charge across all reached requests including repeated history; final request and max single request reported separately. Physical retained storage, GPU, token limits, sequential latency and request concurrency not certified. All representations must remain accessible; no persistent-memory savings claim.',
    limits='Authored questions are model-assisted and target access is query-informed. S, L, M observed on old examples. Selection among policy variants here is exploratory only. No new QA or held-out claim, no calibration, no risk guarantee.')

def check(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def load(root,name,pin):
    p=root/'experiments/step33'/name
    check(p.is_file() and not p.is_symlink(),'Missing or unsafe '+str(p))
    b=p.read_bytes();check(sha(b)==pin,'Changed dependency '+str(p))
    ns={'__name__':'pinned42c','__file__':str(p)}
    exec(compile(b,str(p),'exec'),ns)
    return SimpleNamespace(**ns)
def dependencies(root):
    w=load(root,'audit_step42b_budgeted_fallback.py',PARENT)
    check((w.LOCK,w.RUN)==(SOURCE_LOCK,SOURCE_RUN),'Step42B parent identity')
    v=w.parent(root);d,e,m=v.dependencies(root)
    check(m.ctx.RENDER_PIN==RENDER_PIN,'Renderer identity')
    return w,v,d,e,m

def source(root,w,v,d,e,m):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    ad,ar=e.tree_reader(root/w.OUT,AUDIT)
    audit=ar('summary.json')
    check(set(ad)=={'summary.json','query_replay_private.json'} and
        audit['status']=='step42b_budgeted_fallback_audit_complete' and audit['exact_summary_replay'] is True and
        audit['script_sha256']==PARENT and audit['source_lock_manifest_sha256']==SOURCE_LOCK and
        audit['source_run_manifest_sha256']==SOURCE_RUN,'Step42B audit identity')
    ld,lr=e.tree_reader(root/v.LOCK,SOURCE_LOCK);rd,rr=e.tree_reader(root/v.RUN,SOURCE_RUN)
    old=v.prepare(root,d,e,m)
    summary,scores=w.replay(v,d,old,ld,lr,rd,rr,SOURCE_LOCK)
    plans=w.plan_lookup(root,m)
    rows=w.make_rows(v,old.jobs,scores,plans)
    check(rows==ar('query_replay_private.json'),'Prior query-level replay changed')
    replay=w.analyze(rows)
    check(all(audit[k]==val for k,val in replay.items()),'Prior budget replay changed')
    check(audit['representation_cost_metadata']['L_payload_bytes']==413479 and
        audit['representation_cost_metadata']['L_query_memory_bytes']==653227 and
        [audit['budget_replay'][str(i)]['L_metadata_fits'] for i in range(3)]==[73,76,76],'L metadata counts')
    check(summary['primary_resolved_recovery']==dict(both_correct=51,M_only_correct=19,S_only_correct=1,both_noncorrect=4,unresolved_pair=1),'Prior endpoint')
    return old,rows,plans

def fetcher(root,m):
    import PIL
    from huggingface_hub import hf_hub_download
    # Same local-cache access as Step41A; fingerprints cover original raw bytes and RGB.
    fps=m.b.source(root,'history_inventory','media_fingerprints_private.json')
    summary=m.b.source(root,'history_inventory','summary.json')
    check(PIL.__version__==summary['pillow_version'],'Pillow version differs from pinned inventory')
    renderer=m.rv.a.module(root/'experiments/step31/prepare_step31_context_plan_v3.py',RENDER_PIN)
    def fetch(path):
        check(path in fps,'Unpinned image path')
        raw=Path(hf_hub_download(m.ctx.REPO,path,repo_type='dataset',revision=m.ctx.REV,local_files_only=True)).read_bytes()
        result=renderer.encode(raw,fps[path]);check(set(result)=={'L','M'},'Renderer levels')
        return result
    return fetch

def schedule(old,rows,plans,fetch):
    idx={(j['episode'],j['question_role'],j['arm']):j for j in old.jobs}
    check(len(idx)==len(old.jobs)==2*len(rows),'Prior request coverage')
    jobs=[];bodies={};seen_paths=set()
    for r in rows:
        ep,q=r['episode'],r['q'];p=plans[ep];j=idx[ep,q,'M_target']
        aliases=[a['alias'] for a in p['alias_map']]
        i=aliases.index(r['alias']);path=p['alias_map'][i]['path'];payload=p['image_payloads'][i]
        check(path==p['history_image_paths'][i] and r['M_sha256']==j['target_M_sha256']==payload['M_sha256'] and
              r['L_sha256']==payload['L_sha256'] and r['budget_caps']==p['budget_caps'],'Image identity join')
        check(path not in seen_paths,'Duplicate target path')
        seen_paths.add(path)
        lv=fetch(path);l,mp=lv['L'],lv['M']
        check(0<len(l)<len(mp) and l[:2]==mp[:2]==b'\xff\xd8','Strict JPEG levels')
        check(len(l)==r['L_image_bytes']==payload['L_bytes'] and sha(l)==r['L_sha256'],'L payload pin')
        check(len(mp)==r['M_image_bytes']==payload['M_bytes'] and sha(mp)==r['M_sha256'],'M payload pin')
        orig=old.bodies[j['request_sha256']]
        check(sha(enc(orig))==j['request_sha256'] and len(orig['messages'])==1 and
              orig['messages'][0]['images']==[base64.b64encode(mp).decode('ascii')],'Original M body changed')
        body=copy.deepcopy(orig);body['messages'][0]['images']=[base64.b64encode(l).decode('ascii')]
        # Reverse replacement must recreate the exact prior M request.
        inverse=copy.deepcopy(body);inverse['messages'][0]['images']=orig['messages'][0]['images']
        check(inverse==orig and sha(enc(inverse))==j['request_sha256'],'Non-image body difference')
        k=sha(enc(body));check(k not in old.bodies and k not in bodies,'Unexpected request alias')
        cost=j['history_bytes']+len(l)
        check(cost==r['L_memory_bytes'] and j['note_block_bytes']==0 and
              len(body['messages'][0]['content'].encode())==j['prompt_bytes'],'Byte replay')
        fits=[b for b,cap in enumerate(p['budget_caps']) if cost<=cap]
        new=dict(j,arm='L_target',request_sha256=k,image_bytes=len(l),memory_bytes=cost,
            serialized_body_bytes=len(enc(body)),attachment_hashes=[sha(l)],target_L_sha256=sha(l),
            prior_M_request_sha256=j['request_sha256'],budget_fits_zero_based_indices=fits)
        jobs.append(new);bodies[k]=body
    check(len(jobs)==len(bodies)==len(rows),'L request coverage')
    jobs.sort(key=lambda j:sha(enc(['step42c-order',j['request_sha256']])))
    return jobs,bodies

def costs(jobs):
    n=len(jobs); fits=[sum(i in j['budget_fits_zero_based_indices'] for j in jobs) for i in (0,1,2)]
    mem=sum(j['memory_bytes'] for j in jobs);pixels=sum(j['image_bytes'] for j in jobs)
    return dict(queries=n,history_bytes_total=sum(j['history_bytes'] for j in jobs),
        image_bytes_total=pixels,memory_bytes_total=mem,mean_memory_bytes=mem/n,
        serialized_body_bytes_total=sum(j['serialized_body_bytes'] for j in jobs),
        prompt_bytes_total=sum(j['prompt_bytes'] for j in jobs),
        min_memory_bytes=min(j['memory_bytes'] for j in jobs),max_memory_bytes=max(j['memory_bytes'] for j in jobs),
        budget_fit_counts=dict(zip(('0','1','2'),fits)))

def prepare(root,w,v,d,e,m):
    old,rows,plans=source(root,w,v,d,e,m)
    jobs,bodies=schedule(old,rows,plans,fetcher(root,m));c=costs(jobs)
    check(len(jobs)==CAP and len({j['episode'] for j in jobs})==38 and
        Counter(j['expected'] for j in jobs)=={'A':38,'B':38},'Fixed panel coverage')
    check(c['image_bytes_total']==413479 and c['memory_bytes_total']==653227 and
        c['budget_fit_counts']=={'0':73,'1':76,'2':76},'Pinned L cost')
    info=dict(status='step42c_low_image_reference_locked_authorization_pending',components=38,questions=76,
        unique_requests=CAP,logical_slots=CAP,generation_authorization_required=CAP,reused_S_M_slots=152,
        pixel_payloads_verified=CAP,unique_L_payload_hashes=len({j['target_L_sha256'] for j in jobs}),
        M_payloads_reproduced=CAP,L_costs=c,exact_non_image_request_replay=True,
        model_calls=0,**FLAGS)
    protocol=dict(PLAN,script_sha256=own(),step42b_script_sha256=PARENT,step42b_manifest_sha256=AUDIT,
        source_lock_manifest_sha256=SOURCE_LOCK,source_run_manifest_sha256=SOURCE_RUN,
        renderer_sha256=RENDER_PIN,model=d.TAG,digest=d.DIGEST,ollama_version=d.VERSION,
        generation_cap=CAP,judge_cap=0,bootstrap_seed=d.SEED,bootstrap_draws=d.DRAWS)
    files={'protocol.json':protocol,'jobs_private.json':jobs,'prior_replay_private.json':rows,'summary.json':info}
    return SimpleNamespace(jobs=jobs,bodies=bodies,rows=rows,info=info,files=files)

def sign(b):
    lo,hi=b
    return 'win' if lo>0 else 'loss' if hi<0 else 'tie' if lo==hi==0 else 'ambiguous'

def score_panel(d,rows,a,b,boot=False):
    # Same physical result reused across aliases cancels exactly.
    vals=[];episodes=defaultdict(lambda:[0,0]);trans=Counter()
    for r in rows:
        aa=a(r) if callable(a) else a;bb=b(r) if callable(b) else b
        c1=r[aa+'_interval'];c2=r[bb+'_interval']
        g=(0,0) if aa==bb else (c1[0]-c2[1],c1[1]-c2[0])
        vals.append(g)
        for k in (0,1):episodes[r['episode']][k]+=g[k]
        trans[r[bb]+'->'+r[aa]]+=1
    total=[sum(z[k] for z in vals) for k in (0,1)];n=len(rows)
    out=dict(net_correct=total,mean_gap=[g/n for g in total],
        question_sign_counts=dict(Counter(sign(z) for z in vals)),
        episode_sign_counts=dict(Counter(sign(z) for z in episodes.values())),
        transitions_from_second_to_first=dict(trans))
    if boot:
        check(n==2*len(episodes),'Two questions per component for bootstrap')
        out['descriptive_bootstrap_outer_95_pct']=d.bootstrap([episodes[e] for e in sorted(episodes)])
    return out

def fit(r,a,b):return b is None or r[a+'_memory_bytes']<=r['budget_caps'][b]
NAMES=('S_only','direct_L_else_S','direct_M_else_S','S_then_M','S_then_L','S_then_L_then_M','L_else_S_then_M')
def route(r,b,name):
    check(name in NAMES and fit(r,'S',b),'Unknown policy or infeasible S')
    if name=='S_only':path=['S']
    elif name=='direct_L_else_S':path=['L' if fit(r,'L',b) else 'S']
    elif name=='direct_M_else_S':path=['M' if fit(r,'M',b) else 'S']
    elif name=='S_then_M':
        path=['S'];path+=['M'] if r['S']=='abstain' and fit(r,'M',b) else []
    elif name in ('S_then_L','S_then_L_then_M'):
        path=['S'];path+=['L'] if r['S']=='abstain' and fit(r,'L',b) else []
        if name=='S_then_L_then_M' and r[path[-1]]=='abstain' and fit(r,'M',b):path.append('M')
    else:
        path=['L' if fit(r,'L',b) else 'S']
        if r[path[-1]]=='abstain' and fit(r,'M',b):path.append('M')
    check(len(set(path))==len(path) and all(fit(r,a,b) for a in path),'Budget or retry guard')
    check(all(r[a]=='abstain' for a in path[:-1]),'Non-UNKNOWN escalation')
    return path

def policy(d,rows,b,name):
    paths=[route(r,b,name) for r in rows];n=len(rows)
    c=Counter(r[p[-1]] for r,p in zip(rows,paths));calls=Counter(a for p in paths for a in p)
    correct=[sum(r[p[-1]+'_interval'][i] for r,p in zip(rows,paths)) for i in (0,1)]
    transitions=Counter(a+'->'+b+':'+r[a]+'->'+r[b] for r,p in zip(rows,paths) for a,b in zip(p,p[1:]))
    out=dict(correct_bounds=correct,accuracy_bounds=[v/n for v in correct],
        categories={k:c[k] for k in ('correct','wrong','abstain','unresolved')},
        request_count=sum(calls.values()),requests_by_representation={a:calls[a] for a in ('S','L','M')},
        path_counts=dict(Counter('->'.join(p) for p in paths)),
        transitions=dict(transitions),
        sum_logical_request_memory_bytes=sum(r[a+'_memory_bytes'] for r,p in zip(rows,paths) for a in p),
        sum_serialized_request_body_bytes=sum(r[a+'_body_bytes'] for r,p in zip(rows,paths) for a in p),
        sum_final_request_memory_bytes=sum(r[p[-1]+'_memory_bytes'] for r,p in zip(rows,paths)),
        max_single_request_memory_bytes=max(r[a+'_memory_bytes'] for r,p in zip(rows,paths) for a in p),
        retrieved_L_payload_bytes=sum(r['L_image_bytes'] for r,p in zip(rows,paths) if 'L' in p),
        retrieved_M_payload_bytes=sum(r['M_image_bytes'] for r,p in zip(rows,paths) if 'M' in p))
    pair=score_panel(d,rows,lambda r:route(r,b,name)[-1],'S')
    out['net_correct_vs_S']=pair['net_correct'];out['episode_sign_counts_vs_S']=pair['episode_sign_counts']
    return out

def report(v,d,x,results,with_bootstrap=True):
    check(set(results)=={j['request_sha256'] for j in x.jobs},'Incomplete L run')
    idx={(r['episode'],r['q']):copy.deepcopy(r) for r in x.rows};scores={}
    for j in x.jobs:
        k=j['request_sha256'];t=j['episode'],j['question_role'];r=idx[t];s=d.score(j,results[k]);scores[k]=s
        check('L' not in r and r['L_memory_bytes']==j['memory_bytes'],'L row coverage')
        r.update(L=v.category(s),L_interval=s['interval'],L_body_bytes=j['serialized_body_bytes'],L_request_sha256=k)
    rows=[idx[k] for k in sorted(idx)]
    check(all('L' in r for r in rows),'Missing L results')
    def panel(rs,boot=False):
        n=len(rs);out={}
        for a in ('S','L','M'):
            c=Counter(r[a] for r in rs);bounds=[sum(r[a+'_interval'][i] for r in rs) for i in (0,1)]
            out[a]=dict(categories={k:c[k] for k in ('correct','wrong','abstain','unresolved')},correct_bounds=bounds,
                accuracy_bounds=[v/n for v in bounds])
        return dict(questions=n,components=len({r['episode'] for r in rs}),representations=out,
            L_minus_S=score_panel(d,rs,'L','S',boot),M_minus_L=score_panel(d,rs,'M','L',boot))
    main=panel(rows,with_bootstrap)
    tables={}
    for b in (0,1,2,None):
        ps={name:policy(d,rows,b,name) for name in NAMES}
        gap=score_panel(d,rows,lambda r:route(r,b,'S_then_L_then_M')[-1],lambda r:route(r,b,'S_then_M')[-1])
        tables['unrestricted' if b is None else str(b)]=dict(S_fits=len(rows),
            L_fits=sum(fit(r,'L',b) for r in rows),M_fits=sum(fit(r,'M',b) for r in rows),policies=ps,
            ladder_minus_direct_M_fallback=gap)
        # First S exact abstention-only policies cannot discard an already
        # correct S answer, regardless of unresolved L/M completions.
        for name in ('S_then_M','S_then_L','S_then_L_then_M'):
            check(ps[name]['net_correct_vs_S'][0]>=0,'Known-correct S degraded in abstention policy')
    scenarios={r['scenario'] for r in rows}
    telemetry=[z.get('telemetry',{}) for z in results.values()]
    def nums(key):return [t[key] for t in telemetry if type(t.get(key)) is int]
    pc=nums('prompt_eval_count');cc=nums('prompt_eval_cached_count')
    elapsed=[z['wall_seconds'] for z in results.values() if isinstance(z.get('wall_seconds'),(int,float))]
    # Triple outcome patterns, including unknown intervals, are descriptive;
    # no hindsight choice is used to route a query.
    patterns=Counter('/'.join(r[a] for a in ('S','L','M')) for r in rows)
    summary=dict(status='step42c_low_image_reference_exploratory_complete',overall=main,
        by_scenario={s:panel([r for r in rows if r['scenario']==s]) for s in sorted(scenarios)},
        patterns_S_L_M=dict(patterns),budget_replay=tables,L_costs=costs(x.jobs),
        generation_attempt_slots=len(x.jobs),model_calls=len(x.jobs),
        generation_status_counts=dict(Counter(s['status'] for s in scores.values())),
        call_count_scope='Journal attempt slots including interrupted intents; no retries.',
        L_telemetry=dict(known_prompt_counts=len(pc),prompt_eval_count_range=[min(pc),max(pc)] if pc else None,
            prompt_eval_count_sum=sum(pc),known_cache_counts=len(cc),prompt_eval_cached_count_sum=sum(cc),
            known_wall_seconds=len(elapsed),wall_seconds_total=sum(elapsed)),
        bootstrap_seed=d.SEED,bootstrap_draws=d.DRAWS if with_bootstrap else 0,
        scope=PLAN['scope'],cost_scope=PLAN['costs'],limits=PLAN['limits'],**FLAGS)
    return summary,scores,rows

def execute(d,m,x,out,api,verify,resume,verbose=True):
    check(out.is_dir() and not out.is_symlink(),'Unsafe run folder')
    gen=out/'generation';check(not gen.is_symlink(),'Unsafe generation folder')
    for sub in ('intents','receipts'):
        path=gen/sub;check(not path.is_symlink(),'Unsafe journal');path.mkdir(exist_ok=True,parents=True)
        check(all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'Unsafe journal member')
    names=lambda sub:{p.name for p in (gen/sub).iterdir()}
    order=[j['request_sha256']+'.json' for j in x.jobs];exist=names('intents')
    check(names('receipts')<=exist and exist==set(order[:len(exist)]),'Journal prefix')
    results={}
    for i,j in enumerate(x.jobs,1):
        k=j['request_sha256'];b=x.bodies[k];ms=b['messages']
        check(sha(enc(b))==k and b['model']==d.TAG and len(ms)==1 and ms[0]['role']=='user' and
            len(ms[0]['images'])==1 and j['arm']=='L_target','Request guard')
        l=base64.b64decode(ms[0]['images'][0],validate=True)
        check(sha(l)==j['target_L_sha256'] and j['attachment_hashes']==[sha(l)] and len(l)==j['image_bytes'],'L payload guard')
        if k+'.json' not in exist:verify()
        result=m.a.call_once(out,'generation',k,b,dict(tag=d.TAG,digest=d.DIGEST),api,
            lambda raw,ps,ident:m.a.parse_generation(raw,ps,ident,{'diag':m.diag}),resume,len(x.jobs))
        results[k]=result
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(completed=i,total=len(x.jobs),status=d.score(j,result)['status'])),flush=True)
    check(names('intents')==names('receipts')==set(order),'Complete journal coverage')
    return results

def run(root,w,v,d,e,m,pin,cap,resume):
    check(pin and cap==CAP,'Exact authorization of 76 generation calls and lock manifest required')
    ld,lr=e.tree_reader(root/LOCK,pin);x=prepare(root,w,v,d,e,m)
    check(set(ld)==set(x.files) and all(lr(n)==z for n,z in x.files.items()),'Locked input changed')
    api,verify=m.p.api_for(m.diag);out=root/RUN
    auth=dict(lock_manifest_sha256=pin,step42b_manifest_sha256=AUDIT,script_sha256=own(),authorized_generation=cap,authorized_judge=0)
    with (root/BASE/'.step42c_guard').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Existing sealed run preserved')
        if resume:check(out.is_dir() and m.a.read(out/'authorization.json')==auth,'Resume authorization mismatch')
        else:
            check(not out.exists(),'Run exists; use resume only for unfinished run')
            verify();out.mkdir();m.a.journal(out/'authorization.json',auth)
        try:rs=execute(d,m,x,out,api,verify,resume)
        except m.a.Paused:return dict(status='step42c_paused_attempt_consumed',resume_only=True,**FLAGS)
        verify();summary,scores,rows=report(v,d,x,rs)
        summary.update(lock_manifest_sha256=pin,step42b_manifest_sha256=AUDIT,source_run_manifest_sha256=SOURCE_RUN)
        m.a.save_equal(out/'scores_private.json',scores)
        m.a.save_equal(out/'query_replay_private.json',rows)
        m.a.save_equal(out/'summary.json',summary)
        return dict(summary,run_manifest_sha256=m.a.seal(out))

def selftest(root,w,v,d,e,m):
    # Exact pinned renderer on synthetic raw PNG images, with verified raw
    # and RGB fingerprints. No HF access and no model calls.
    import io,struct
    from PIL import Image
    renderer=m.rv.a.module(root/'experiments/step31/prepare_step31_context_plan_v3.py',RENDER_PIN)
    oldjobs=[];bodies={};rows=[];plans={};levels={}
    for ep in ('E0','E1','E2','E3'):
        paths=[];payloads=[];aliases=[]
        n=int(ep[-1])
        for q in Q:
            i=ord(q)-65;path=ep+'/'+q+'.png'
            raw_rgb=bytes((j*13+j//181+n*17+i*43)%256 for j in range(256*256*3))
            im=Image.frombytes('RGB',(256,256),raw_rgb);buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue()
            fp=dict(bytes=len(raw),raw_sha256=sha(raw),width=256,height=256,rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',256,256)+raw_rgb))
            lv=renderer.encode(raw,fp);levels[path]=lv
            check(len(lv['L'])<len(lv['M']),'Synthetic L smaller')
            paths.append(path);aliases.append(dict(path=path,alias='I'+str(i+1)))
            payloads.append({a+b:z for a in ('L','M') for b,z in (('_sha256',sha(lv[a])),('_bytes',len(lv[a])))})
        hb=100;caps=[hb+max(p['L_bytes'] for p in payloads)//2,hb+max(p['L_bytes'] for p in payloads),hb+max(p['M_bytes'] for p in payloads)]
        plans[ep]=dict(alias_map=aliases,history_image_paths=paths,image_payloads=payloads,budget_caps=caps)
        for q,am,p in zip(Q,aliases,payloads):
            l,mp=levels[am['path']]['L'],levels[am['path']]['M']
            # Models/options same as existing Step42A request.
            text='Synthetic question '+ep+' '+q
            body=dict(model=d.TAG,messages=[dict(role='user',content=text,images=[base64.b64encode(mp).decode()])],
                stream=False,think=False,truncate=False,shift=False,
                options=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026),keep_alive='5m')
            k=sha(enc(body));bodies[k]=body
            j=dict(episode=ep,question_role=q,arm='M_target',alias=am['alias'],target_M_sha256=sha(mp),
                expected=q,scenario='mock',request_sha256=k,history_bytes=hb,note_block_bytes=0,image_bytes=len(mp),
                memory_bytes=hb+len(mp),prompt_bytes=len(text.encode()),serialized_body_bytes=len(enc(body)),
                attachment_hashes=[sha(mp)],budget_fits_zero_based_indices=[2],question_sha256=sha(text.encode()))
            oldjobs.append(j);oldjobs.append(dict(j,arm='S_target_bridge',request_sha256=sha(enc(['mock S',ep,q]))))
            # All old S abstain on question A, correct on B; M correct for all.
            rows.append(dict(episode=ep,q=q,alias=am['alias'],scenario='mock',M_sha256=sha(mp),L_sha256=sha(l),
                budget_caps=caps,S='abstain' if q=='A' else 'correct',S_interval=[int(q=='B')]*2,M='correct',M_interval=[1,1],
                S_memory_bytes=hb+1,L_memory_bytes=hb+len(l),M_memory_bytes=hb+len(mp),
                S_note_bytes=1,L_image_bytes=len(l),M_image_bytes=len(mp),S_body_bytes=150,M_body_bytes=len(enc(body))))
    old=SimpleNamespace(jobs=oldjobs,bodies=bodies)
    jobs,bs=schedule(old,rows,plans,levels.__getitem__);check(len(jobs)==8,'Synthetic schedule')
    fake=copy.deepcopy(levels);p=next(iter(fake));fake[p]['L']+=b'bad'
    try:schedule(old,rows,plans,fake.__getitem__)
    except ValueError:pass
    else:raise ValueError('Corrupt L accepted')
    # Changing only the answer key must leave every request untouched.
    for j in old.jobs:j['expected']='B' if j['expected']=='A' else 'A'
    check(schedule(old,rows,plans,levels.__getitem__)[1]==bs,'Answer key leak')
    js={j['request_sha256']:j for j in jobs};seen=set()
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=d.TAG,digest=d.DIGEST,context_length=32768)])
        k=sha(enc(body));check(k in js and k not in seen and path=='/api/chat','Unexpected mock call')
        seen.add(k)
        if len(seen)==3:raise TimeoutError('mock')
        j=js[k];ans=j['expected'] if j['question_role']=='A' else 'UNKNOWN'
        return dict(model=d.TAG,done=True,done_reason='stop',prompt_eval_count=100,eval_count=1,message=dict(content=ans))
    x=SimpleNamespace(jobs=jobs,bodies=bs,rows=rows)
    with TemporaryDirectory() as td:
        out=Path(td)
        try:execute(d,m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:check(len(seen)==3,'Expected pause')
        else:raise ValueError('Expected mock interruption')
        rs=execute(d,m,x,out,mock,lambda:None,True,False)
        check(len(seen)==8 and rs==execute(d,m,x,out,mock,lambda:None,True,False),'No retry')
        summary,sc,outrows=report(v,d,x,rs,False)
        lo,hi=summary['overall']['representations']['L']['correct_bounds']
        check(hi-lo==1 and summary['generation_status_counts']['failed']==1,'Unresolved preserved')
        gate=summary['budget_replay']['unrestricted']['policies']['S_then_L_then_M']
        check(gate['net_correct_vs_S'][0]>=0 and gate['requests_by_representation']['S']==8,'Strict trigger')
        row=copy.deepcopy(outrows[0]);row['S']='abstain';row['L']='unresolved'
        check(route(row,None,'S_then_L_then_M')==['S','L'],'Invalid output must not trigger M')
        row['L']='abstain';check(route(row,None,'S_then_L_then_M')==['S','L','M'],'UNKNOWN triggers M')
        # Shared unknown L result cancels exactly.
        row['L_interval']=[0,1];check(score_panel(d,[row],'L','L')['net_correct']==[0,0],'Shared unknown cancellation')
    return dict(status='step42c_self_test_passed',synthetic_queries=8,pinned_original_renderer=True,
        exact_L_M_binding=True,only_image_payload_changed=True,isolated_answer_key=True,
        strict_unknown_ladder=True,shared_unknown_cancellation=True,interruption_no_retry=True,model_calls=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('self-test','lock','run','resume'))
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--lock-manifest');p.add_argument('--authorize-generation-calls',type=int)
    a=p.parse_args();root=a.root.resolve();w,v,d,e,m=dependencies(root)
    if a.action=='self-test':res=selftest(root,w,v,d,e,m)
    elif a.action=='lock':
        x=prepare(root,w,v,d,e,m)
        pin=m.rv.a.seal(root/LOCK,{n:enc(z) for n,z in x.files.items()})
        res=dict(x.info,lock_manifest_sha256=pin)
    else:res=run(root,w,v,d,e,m,a.lock_manifest,a.authorize_generation_calls,a.action=='resume')
    print(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
