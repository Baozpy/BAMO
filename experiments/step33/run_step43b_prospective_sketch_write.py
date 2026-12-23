#!/usr/bin/env python3
"""BAMO Step43B: query-blind semantic sketch writing on the locked Step43A targets.

Only pinned cached historical target image pixels are decoded. No history text,
source QA, new question, answer key, author submission, or evaluator is read.
Lock exact original Step35 writer bodies; explicit cap and no retry.
"""
import argparse
import base64
from collections import Counter
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

BASE=Path('results/step33')
DESIGN=BASE/'yanami_step43a_prospective_design_v1'
LOCK=BASE/'yanami_step43b_sketch_write_lock_v1'
RUN=BASE/'yanami_step43b_sketch_write_run_v1'
DESIGN_PIN='c39700c6119ded7f550addeed9aa7ded5d340de5d1c05ce890bdf6cff91884ef'
DESIGN_SCRIPT='d4545ec34481af14bbd946167daafca69805115dcaa2c48caa073848660991c7'
SELECT_PIN='d4c9e3d9cc7f4db9b27dffa42b6524fc00e530ad6be81a7a0319feda2fa6172d'
HISTORY='yanami_history_inventory_v1'
HISTORY_PIN='77ce5e28e24a028f0e29f21517cfc2312b1fdfa6fb1e179abedf2f11e0ab2a91'
PINS={
 'experiments/step33/prepare_step43a_prospective_design.py':DESIGN_SCRIPT,
 'experiments/step33/run_step35_semantic_sketch_pilot.py':'721218e560bd886afb96b87d91167bc90fef1d3a72032bcc063fa422126a85a8',
 'experiments/step33/run_step33_development_acquisition.py':'1df7859555175ebd797808d2b1288c23a67ed1a9714f059a97ddcc732fd9bc86',
 'experiments/step31/prepare_step31_context_diagnostics.py':'b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006',
 'experiments/step31/prepare_step31_context_plan_v3.py':'00d34a683d4bbdcf535c61a8e14094f8b225361e4a53686cbe1826da8b5f8594'}
REPO='wsy-w1k/YANAMI_Bench'
REV='7ebf2b96517472bc16da0ad255b060873d21514c'
TAG='qwen3.5:27b'
DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
VERSION='0.40.18'
N=200
ROLES=('A','B')
OPTIONS=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026)
FLAGS=dict(source_qa_values_read=0,test_qa_read=0,new_pool_histories_decoded=0,
           new_question_values_read=0,new_answer_keys_read=0,author_submissions_read=0,
           network_downloads=0,judge_calls=0,official_qa_generation_calls=0,
           original_results_changed=False,method_frozen_for_new_test=True,
           prospective_evidence=False,calibration_authorized=False,
           independent_human_gold=False,risk_guarantee_claimed=False,
           context_truncation_certified=False,evaluation_authorized=False,
           author_export_authorized=False,complete_prior_exposure_certified=False)
HEX=re.compile(r'[0-9a-f]{64}')

def check(c,m):
    if not c:raise ValueError(m)
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def own():return sha(Path(__file__).read_bytes())
def valid_hash(h):return isinstance(h,str) and HEX.fullmatch(h) is not None
def checked(path,pin):
    check(path.is_file() and not path.is_symlink(),'Missing or unsafe '+str(path))
    raw=path.read_bytes();check(sha(raw)==pin,'SHA mismatch '+str(path));return raw
def module(root,rel):
    p=root/rel;ns={'__name__':'pinned_step43b','__file__':str(p)}
    exec(compile(checked(p,PINS[rel]),str(p),'exec'),ns)
    return SimpleNamespace(**ns)

def dependencies(root):
    g=module(root,'experiments/step33/prepare_step43a_prospective_design.py')
    w=module(root,'experiments/step33/run_step35_semantic_sketch_pilot.py')
    a=module(root,'experiments/step33/run_step33_development_acquisition.py')
    diag=module(root,'experiments/step31/prepare_step31_context_diagnostics.py')
    renderer=module(root,'experiments/step31/prepare_step31_context_plan_v3.py')
    check(g.N==100 and g.ROLES==ROLES and g.MODEL['tag']==a.TAG==TAG and
          g.MODEL['digest']==a.GDIG==DIGEST and g.MODEL['ollama_version']==VERSION and
          g.MODEL['options']==OPTIONS and g.WRITER==w.PROMPT and g.HEADER==w.HEADER and w.LIMIT==512,
          'Pinned writer contract changed')
    return SimpleNamespace(g=g,w=w,a=a,diag=diag,renderer=renderer)

def tree_reader(d,pin):
    check(valid_hash(pin) and d.is_dir() and not d.is_symlink(),'Missing or unsafe sealed directory '+str(d))
    table=json.loads(checked(d/'manifest.json',pin))
    check(isinstance(table,dict) and bool(table) and 'manifest.json' not in table and
          all(valid_hash(v) and str(PurePosixPath(n))==n and not PurePosixPath(n).is_absolute() and
              '..' not in PurePosixPath(n).parts and '.' not in PurePosixPath(n).parts for n,v in table.items()),
          'Manifest schema')
    actual=set()
    for p in d.rglob('*'):
        check(not p.is_symlink(),'Symlink in sealed directory')
        if p.is_file():actual.add(p.relative_to(d).as_posix())
        else:check(p.is_dir(),'Unsafe sealed entry')
    check(actual==set(table)|{'manifest.json'},'Manifest member coverage')
    data={n:checked(d/n,h) for n,h in table.items()}
    return data,lambda name:json.loads(data[name])

def design(root,m,pin):
    check(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1')
    check(pin==DESIGN_PIN,'Use exact Step43A design manifest')
    data,r=tree_reader(root/DESIGN,pin)
    check(set(data)=={'summary.json','protocol.json','selection_private.json','strata.json','candidate_disposition_private.json'},'Design members')
    info=r('summary.json');protocol=r('protocol.json');sel=r('selection_private.json')
    check(info['status']=='step43a_prospective_design_locked_no_inference' and
          info['method_frozen_for_new_test'] is True and info['inference_authorized'] is False and
          info['selected_components']==100 and info['selected_target_images']==N and
          info['selected_historical_images']==447 and info['selection_sha256']==SELECT_PIN and
          sha(enc(sel))==SELECT_PIN and info['exact_target_pixel_fit_counts']=={'L':[191,200,200],'M':[1,35,197]} and
          protocol['writer']==m.g.PROTOCOL['writer'],'Design/selection mismatch')
    # Recompute the metadata-only selection and all parent pins. Because the
    # exact sealed design was already verified, the parent seal can only
    # validate its identical existing files; it cannot create a new selection.
    replay=m.g.lock(root)
    check(replay['design_manifest_sha256']==pin and replay['selection_sha256']==SELECT_PIN,'Step43A replay mismatch')
    check(set(sel)=={f'P{i:03d}' for i in range(1,101)} and
          len({x['plan']['component_id'] for x in sel.values()})==100,'Component scope')
    return sel

def image_fetcher(root,m):
    from huggingface_hub import hf_hub_download
    import PIL
    r=m.g.reader(root,HISTORY,HISTORY_PIN)
    fp=r('media_fingerprints_private.json');s=r('summary.json')
    check(PIL.__version__==s['pillow_version'] and len(fp)==1883 and s['repository']==REPO and s['revision']==REV,
          'Pinned source/Pillow identity')
    def fetch(target):
        path=target['path'];f=fp[path]
        check(all(f[k]==target[k] for k in ('raw_sha256','rgb_sha256')),'Original target fingerprint')
        raw=Path(hf_hub_download(REPO,path,repo_type='dataset',revision=REV,local_files_only=True)).read_bytes()
        return m.renderer.encode(raw,f)
    return fetch

def verify_body(m,body,j):
    check(set(body)=={'model','messages','stream','think','truncate','shift','options','keep_alive'} and
          body['model']==TAG and body['options']==OPTIONS and body['keep_alive']=='5m' and
          all(body[k] is False for k in ('stream','think','truncate','shift')),'Writer request contract')
    msgs=body['messages']
    check(isinstance(msgs,list) and len(msgs)==1,'Single writer message')
    msg=msgs[0]
    check(set(msg)=={'role','content','images'} and msg['role']=='user' and msg['content']==m.w.PROMPT and
          isinstance(msg['images'],list) and len(msg['images'])==1,'Single image; fixed prompt only')
    image=base64.b64decode(msg['images'][0],validate=True)
    check(image[:2]==b'\xff\xd8' and sha(image)==j['M_sha256'] and len(image)==j['M_bytes'] and
          len(enc(body))==j['serialized_body_bytes'] and sha(enc(body))==j['request_sha256'],'Writer image/body binding')
    return image

def schedule(m,sel,fetch):
    jobs=[];bodies={};seen=set();hashes={k:set() for k in ('L_sha256','M_sha256','raw_sha256','rgb_sha256')}
    for ep,x in sorted(sel.items()):
        p=x['plan'];targets=x['targets'];am=p['alias_map']
        check(ep==x['episode'] and set(targets)==set(ROLES) and len(am)==len(p['image_payloads'])==p['q'] and
              p['history_bytes']<=p['budget_caps'][0]<p['budget_caps'][1]<p['budget_caps'][2],'Writer selection binding')
        for role in ROLES:
            t=targets[role];idx=[i for i,a in enumerate(am) if a=={'path':t['path'],'alias':t['alias']}]
            check(len(idx)==1 and p['history_image_paths'][idx[0]]==t['path'] and
                  all(t[k]==v for k,v in p['image_payloads'][idx[0]].items()),'Target metadata join')
            check(t['path'] not in seen,'Duplicate target path');seen.add(t['path'])
            for field,hs in hashes.items():
                check(valid_hash(t[field]) and t[field] not in hs,'Duplicate or invalid target '+field);hs.add(t[field])
            levels=fetch(t);check(set(levels)=={'L','M'},'Pinned renderer levels')
            for level in ('L','M'):
                b=levels[level]
                check(b[:2]==b'\xff\xd8' and sha(b)==t[level+'_sha256'] and len(b)==t[level+'_bytes'],'Pinned '+level+' payload')
            check(len(levels['L'])<len(levels['M']),'Strict pixel cost')
            # The writer receives ONLY this one M image and the old constant
            # prompt. It never sees episode, pair, role, alias, choice or key.
            body=m.w.write_body(m.a,levels['M']);k=sha(enc(body))
            check(k not in bodies,'Duplicate writer request')
            group=sha(enc(['step43b_sketch_write_v1',ep,t['alias']]))
            j=dict(group=group,episode=ep,role=role,alias=t['alias'],path=t['path'],
                M_sha256=t['M_sha256'],M_bytes=t['M_bytes'],L_sha256=t['L_sha256'],L_bytes=t['L_bytes'],
                raw_sha256=t['raw_sha256'],rgb_sha256=t['rgb_sha256'],request_sha256=k,
                history_bytes=p['history_bytes'],budget_caps=p['budget_caps'],serialized_body_bytes=len(enc(body)))
            verify_body(m,body,j);bodies[group]=body;jobs.append(j)
    check(len(jobs)==len(bodies)==2*len(sel) and len({j['request_sha256'] for j in jobs})==len(jobs),'Writer physical coverage')
    jobs.sort(key=lambda j:(sha(enc(['step43b-order-v1',j['request_sha256']])),j['request_sha256']))
    return jobs,bodies

def protocol(m,pin,jobs):
    return dict(version='step43b_query_blind_target_sketch_write_v1',
        design_manifest_sha256=pin,selection_sha256=SELECT_PIN,script_sha256=own(),
        source_history_inventory_manifest_sha256=HISTORY_PIN,source_scripts=PINS,
        repository=REPO,revision=REV,identity=m.g.MODEL,
        writer_prompt=m.w.PROMPT,sketch_block_header=m.w.HEADER,per_description_UTF8_cap=m.w.LIMIT,
        writer_input='Exactly one pinned M JPEG and fixed original Step35 prompt; no alias, text history, QA, options or target methods.',
        failures='No retry. Empty, failed, context flagged, interrupted and over-cap descriptions omitted; all target identities retained. Future D fallback as frozen in Step43A.',
        scope='All 200 locked target images before new questions are ingested. Query-target identities already selected by Step43A. Not a write-time selector for arbitrary future questions; no persistent storage or runtime claim.',
        write_cap=len(jobs),judge_cap=0,job_table_sha256=sha(enc(jobs)),**FLAGS)

def prepare(root,m,pin):
    sel=design(root,m,pin);jobs,bodies=schedule(m,sel,image_fetcher(root,m))
    check(len(jobs)==N and len({j['episode'] for j in jobs})==100,'Frozen target count')
    fits={a:[sum(j['history_bytes']+j[a+'_bytes']<=j['budget_caps'][b] for j in jobs) for b in range(3)] for a in ('L','M')}
    check(fits=={'L':[191,200,200],'M':[1,35,197]},'Pixel feasibility replay')
    info=dict(status='step43b_prospective_sketch_write_locked_authorization_pending',components=100,
        target_images=N,unique_writer_requests=N,write_authorization_required=N,
        exact_L_M_payloads_verified=N,raw_rgb_fingerprints_verified=N,
        image_pixels_decoded=N,model_calls=0,new_sketch_writes=0,write_authorized=False,
        design_manifest_sha256=pin,selection_sha256=SELECT_PIN,pixel_fit_counts=fits,
        M_payload_bytes=sum(j['M_bytes'] for j in jobs),writer_body_bytes=sum(j['serialized_body_bytes'] for j in jobs),
        **FLAGS)
    files={'protocol.json':protocol(m,pin,jobs),'jobs_private.json':jobs,'summary.json':info}
    return SimpleNamespace(jobs=jobs,bodies=bodies,files=files,info=info)

def seal_lock(dest,files):
    data={n:enc(v) for n,v in files.items()}
    data['manifest.json']=enc({n:sha(b) for n,b in data.items()})
    check(not dest.is_symlink(),'Unsafe lock')
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as td:
            d=Path(td)/'lock';d.mkdir()
            for n,b in data.items():(d/n).write_bytes(b)
            d.rename(dest)
    check(dest.is_dir() and {p.name for p in dest.iterdir()}==set(data) and
          all((dest/n).is_file() and not (dest/n).is_symlink() and (dest/n).read_bytes()==b for n,b in data.items()),
          'Existing write lock differs; preserved')
    return sha(data['manifest.json'])

def api_for(m):
    def api(path,body=None):
        check((path in ('/api/version','/api/tags','/api/ps') and body is None) or
              (path=='/api/chat' and body and body['model']==TAG),'Writer endpoint guard')
        return json.loads(m.diag.local_api(path,enc(body) if body is not None else None))
    def verify():
        check(api('/api/version')['version']==VERSION,'Ollama version changed')
        models=[r for r in api('/api/tags')['models'] if r.get('name')==TAG or r.get('model')==TAG]
        check(len(models)==1 and models[0]['digest']==DIGEST,'Local writer model digest changed')
    return api,verify

def execute(m,x,out,api,verify,resume,verbose=True):
    check(out.is_dir() and not out.is_symlink(),'Unsafe run dir')
    wd=out/'write';check(not wd.is_symlink(),'Unsafe write journal')
    for sub in ('intents','receipts'):
        path=wd/sub;check(not path.is_symlink(),'Unsafe journal')
        path.mkdir(parents=True,exist_ok=True)
        check(all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'Unsafe journal member')
    names=lambda sub:{p.name for p in (wd/sub).iterdir()}
    order=[j['group']+'.json' for j in x.jobs];stored=names('intents')
    check(len(set(order))==len(order) and names('receipts')<=stored and stored==set(order[:len(stored)]),'Strict attempt prefix')
    results={}
    for i,j in enumerate(x.jobs,1):
        k=j['group'];body=x.bodies[k];verify_body(m,body,j)
        if k+'.json' not in stored:verify()
        result=m.a.call_once(out,'write',k,body,dict(tag=TAG,digest=DIGEST),api,
            lambda raw,ps,ident:m.a.parse_generation(raw,ps,ident,{'diag':m.diag}),resume,len(x.jobs))
        results[k]=result
        if verbose and (i%10==0 or i==len(x.jobs)):
            print(json.dumps(dict(completed=i,total=len(x.jobs),stored=sum(m.w.sketch_result(v)['status']=='stored' for v in results.values()))),flush=True)
    check(names('intents')==names('receipts')==set(order),'Journal coverage')
    return results

def report(m,x,rs,pin,lock_pin):
    check(set(rs)=={j['group'] for j in x.jobs},'Incomplete writer results')
    sketches={j['episode']:{} for j in x.jobs};records={};fits=[0,0,0];blocks=[];sizes=[]
    for j in x.jobs:
        k=j['group'];z=m.w.sketch_result(rs[k]);text=z['text']
        check(z['status'] in ('stored','empty','over_byte_cap','failed','context_flagged','interrupted'),'Unexpected writer result')
        block_bytes=0
        if z['status']=='stored':
            check(isinstance(text,str) and 0<len(text.encode())<=m.w.LIMIT,'Description size')
            check(j['alias'] not in sketches[j['episode']],'Repeated stored alias')
            sketches[j['episode']][j['alias']]=text
            block=m.w.block({j['alias']:text})
            check(block==m.w.HEADER+enc({j['alias']:text}).decode(),'Original block accounting')
            block_bytes=len(block.encode());sizes.append(len(text.encode()));blocks.append(block_bytes)
            for b,cap in enumerate(j['budget_caps']):
                fits[b]+=int(j['history_bytes']+block_bytes<=cap)
        else:check(text is None,'Failed sketch retained')
        records[k]=dict(episode=j['episode'],role=j['role'],alias=j['alias'],status=z['status'],
                        text=text,note_text_bytes=len(text.encode()) if text else 0,note_block_bytes=block_bytes)
    all_count=len(x.jobs);kept=len(blocks)
    summary=dict(status='step43b_prospective_sketch_write_complete_authoring_pending',
        design_manifest_sha256=pin,write_lock_manifest_sha256=lock_pin,script_sha256=own(),
        components=len(sketches),target_images=all_count,write_attempts=all_count,stored_sketches=kept,
        write_status_counts=dict(Counter(z['status'] for z in records.values())),
        generation_status_counts=dict(Counter(z['status'] for z in rs.values())),
        components_two_notes=sum(len(v)==2 for v in sketches.values()),
        components_one_note=sum(len(v)==1 for v in sketches.values()),
        components_no_notes=sum(not v for v in sketches.values()),
        stored_note_text_bytes_total=sum(sizes),stored_single_note_block_bytes_total=sum(blocks),
        mean_single_note_block_bytes=sum(blocks)/kept if kept else None,
        future_S_feasible_targets_by_budget=fits,
        future_D_fallback_targets_by_budget=[all_count-i for i in fits],
        writer_request_M_payload_bytes=sum(j['M_bytes'] for j in x.jobs),
        writer_request_serialized_body_bytes=sum(j['serialized_body_bytes'] for j in x.jobs),
        model_calls=all_count,new_sketch_writes=all_count,write_authorized=True,image_pixels_decoded=all_count,
        note_failures_preserved_without_replacement=True,
        **FLAGS)
    return summary,records,sketches

def auth(pin,lock_pin,cap):
    return dict(design_manifest_sha256=pin,write_lock_manifest_sha256=lock_pin,
                script_sha256=own(),authorized_write_calls=cap,authorized_judge_calls=0)

def check_lock(root,m,pin,lock_pin):
    data,r=tree_reader(root/LOCK,lock_pin)
    x=prepare(root,m,pin)
    check(set(data)==set(x.files) and all(r(n)==z for n,z in x.files.items()),'Exact write lock replay mismatch')
    return x

def run(root,m,pin,lock_pin,cap,resume):
    check(pin==DESIGN_PIN and valid_hash(lock_pin) and cap==N,'Exact lock and explicit authorization of 200 write attempts required')
    x=check_lock(root,m,pin,lock_pin)
    api,verify=api_for(m);out=root/RUN;authorization=auth(pin,lock_pin,cap)
    guard=root/BASE/'.step43b_sketch_writer_guard'
    check(not guard.is_symlink(),'Unsafe guard')
    with guard.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.is_symlink() and not (out/'manifest.json').exists(),'Preserve sealed write run')
        # Writer must precede authoring; later author stage must check the
        # completed sealed writer run. Never read author results here.
        check(not any((root/BASE).glob('yanami_step43c_*')),'Step43C artifact already exists; inspect ordering')
        if resume:
            check(out.is_dir() and not (out/'authorization.json').is_symlink() and
                  m.a.read(out/'authorization.json')==authorization,'Resume authorization mismatch')
        else:
            check(not out.exists(),'Existing unfinished run: use resume')
            verify();out.mkdir();m.a.journal(out/'authorization.json',authorization)
        try:rs=execute(m,x,out,api,verify,resume)
        except m.a.Paused:
            used=len(list((out/'write/intents').glob('*.json')))
            return dict(status='step43b_paused_attempt_consumed',attempt_slots_consumed=used,
                        remaining_attempt_slots=N-used,resume_only=True,**FLAGS)
        verify()
        summary,records,sketches=report(m,x,rs,pin,lock_pin)
        m.a.save_equal(out/'write_results_private.json',records)
        m.a.save_equal(out/'sketches_private.json',sketches)
        m.a.save_equal(out/'summary.json',summary)
        # Do not seal arbitrary extra files in a resumed run.
        wanted={'authorization.json','write_results_private.json','sketches_private.json','summary.json'}
        for j in x.jobs:
            for s in ('intents','receipts'):wanted.add('write/'+s+'/'+j['group']+'.json')
        check({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}==wanted and
              not any(p.is_symlink() for p in out.rglob('*')),'Write run member scope')
        return dict(summary,write_run_manifest_sha256=m.a.seal(out))

def replay_write(root,m,pin,lock_pin,run_pin):
    """No model call. Reconstruct locked images, requests, receipts and notes."""
    x=check_lock(root,m,pin,lock_pin)
    data,r=tree_reader(root/RUN,run_pin)
    check(r('authorization.json')==auth(pin,lock_pin,N),'Writer authorization binding')
    wanted={'authorization.json','write_results_private.json','sketches_private.json','summary.json'}
    rs={}
    for j in x.jobs:
        k=j['group'];ip='write/intents/'+k+'.json';rp='write/receipts/'+k+'.json'
        wanted.update((ip,rp));receipt=r(rp);intent=r(ip)
        check(intent==receipt['intent']==dict(cell=k,model=TAG,digest=DIGEST,request_sha256=j['request_sha256']),'Writer receipt identity')
        z=receipt['result']
        check(type(z['scoreable']) is bool,'Scoreability field')
        if z['scoreable']:
            t=z['telemetry'];answer=z['candidate_answer']
            check(z['status']=='generated' and z['operational_compatible'] is True and
                  t['operational_compatible'] is True and t['done_reason']=='stop' and all(t['checks'].values()) and
                  t['reported_model']['digest']==DIGEST and t['reported_model']['context_length']==32768 and
                  t['reported_model']['identity_matches'] is True and
                  isinstance(answer,str) and t['output_sha256']==sha(answer.encode()) and t['output_bytes']==len(answer.encode()) and
                  valid_hash(z['response_sha256']) and type(z['wall_seconds']) in (int,float) and
                  math.isfinite(z['wall_seconds']) and z['wall_seconds']>=0,'Writer stored answer telemetry')
        else:
            check(z['status'] in ('failed','interrupted','context_flagged') and z['operational_compatible'] is False,
                  'Unexpected failed receipt')
        rs[k]=z
    check(set(data)==wanted,'Writer run sealed coverage')
    summary,records,sketches=report(m,x,rs,pin,lock_pin)
    check(summary==r('summary.json') and records==r('write_results_private.json') and
          sketches==r('sketches_private.json'),'Exact writer replay mismatch')
    return summary,records,sketches,x

def selftest(m):
    # Actual pinned renderer, writer request body, parser, receipt machinery
    # on synthetic PNGs and mocked Ollama responses. No user pixels/API.
    import io,struct
    from PIL import Image
    sel={};levels={}
    for i in range(4):
        ep=f'P{i+1:03d}';paths=[];pv=[];targets={}
        for j,role in enumerate(ROLES,1):
            path='mock/'+ep+'/'+role+'.png'
            rgb=bytes((k*13+k//181+i*17+j*41)%256 for k in range(256*256*3))
            im=Image.frombytes('RGB',(256,256),rgb);buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue()
            fp=dict(bytes=len(raw),raw_sha256=sha(raw),rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',256,256)+rgb),width=256,height=256)
            lv=m.renderer.encode(raw,fp);levels[path]=lv
            v={a+b:z for a in ('L','M') for b,z in (('_sha256',sha(lv[a])),('_bytes',len(lv[a])))}
            paths.append(path);pv.append(v)
            targets[role]=dict(alias='I'+str(j),path=path,**v,raw_sha256=fp['raw_sha256'],rgb_sha256=fp['rgb_sha256'],
                               correct_position=role,author_id='PRIVATE_'+ep+role)
        plan=dict(q=2,alias_map=[dict(path=p,alias='I'+str(j+1)) for j,p in enumerate(paths)],history_image_paths=paths,
                  image_payloads=pv,history_bytes=100,budget_caps=[300,1000,100000])
        sel[ep]=dict(episode=ep,plan=plan,targets=targets)
    jobs,bodies=schedule(m,sel,lambda t:levels[t['path']])
    check(len(jobs)==8,'Mock writer schedule')
    alt=copy.deepcopy(sel)
    for x in alt.values():
        for t in x['targets'].values():t.update(correct_position='B' if t['correct_position']=='A' else 'A',
                                                 author_id='different',question='NEVER IN WRITER',answer='PRIVATE')
    check(schedule(m,alt,lambda t:levels[t['path']])==(jobs,bodies),'Answer-key/author metadata leak')
    bad=copy.deepcopy(levels);p=next(iter(bad));bad[p]['M']+=b'corrupt'
    try:schedule(m,sel,lambda t:bad[t['path']])
    except ValueError:pass
    else:raise AssertionError('Corrupt JPEG accepted')
    seen=[]
    def mock(path,body):
        if path=='/api/ps':return dict(models=[dict(name=TAG,digest=DIGEST,context_length=32768)])
        check(path=='/api/chat' and sha(enc(body)) not in seen,'Mock retry')
        seen.append(sha(enc(body)));i=len(seen)
        if i==3:raise TimeoutError('mock failure')
        ans='测'*180 if i==2 else '  ' if i==4 else 'A visible red geometric object.'
        return dict(model=TAG,done=True,done_reason='length' if i==5 else 'stop',
                    prompt_eval_count=120,eval_count=2,message=dict(content=ans))
    x=SimpleNamespace(jobs=jobs,bodies=bodies)
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        try:execute(m,x,out,mock,lambda:None,False,False)
        except m.a.Paused:check(len(seen)==3,'Failure should consume one attempt')
        else:raise AssertionError('Failure did not pause')
        # Simulate a crash after a fourth intent was fsynced but before a
        # receipt; resume must never retry this ambiguous attempt either.
        j=jobs[3];k=j['group']
        m.a.journal(out/'write/intents'/f'{k}.json',dict(cell=k,model=TAG,digest=DIGEST,request_sha256=j['request_sha256']))
        rs=execute(m,x,out,mock,lambda:None,True,False)
        check(len(seen)==7 and len(rs)==8 and rs==execute(m,x,out,mock,lambda:None,True,False),'Strict no retry')
        info,records,notes=report(m,x,rs,'mock-design','mock-lock')
        check(info['write_status_counts']=={'stored':3,'over_byte_cap':1,'failed':1,'interrupted':1,'empty':1,'context_flagged':1},'Writer omission paths')
        check(info['stored_sketches']==3 and sum(len(z) for z in notes.values())==3 and
              info['future_D_fallback_targets_by_budget'][-1]==5,'Future fallback accounting')
    return dict(status='step43b_self_test_passed',synthetic_targets=8,synthetic_attempt_slots=8,
                mocked_chat_posts=7,single_image_fixed_prompt=True,pinned_L_M_renderer=True,
                author_key_question_isolation=True,exact_byte_cap=True,failed_sketch_omitted=True,
                context_flagged_omitted=True,interruption_no_retry=True,no_model_calls=True,
                model_calls=0,new_sketch_writes=0,**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('self-test','lock','write','resume','verify'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--design-manifest');p.add_argument('--write-lock-manifest')
    p.add_argument('--write-run-manifest');p.add_argument('--authorize-write-calls',type=int)
    a=p.parse_args();root=a.root.resolve();m=dependencies(root)
    if a.action=='self-test':res=selftest(m)
    elif a.action=='lock':
        check(a.design_manifest==DESIGN_PIN,'Pass exact Step43A manifest')
        check(not (root/RUN).exists() and not any((root/BASE).glob('yanami_step43c_*')),'Later artifacts already exist')
        x=prepare(root,m,a.design_manifest);pin=seal_lock(root/LOCK,x.files)
        res=dict(x.info,write_lock_manifest_sha256=pin)
    elif a.action=='verify':
        check(a.design_manifest==DESIGN_PIN and valid_hash(a.write_lock_manifest) and valid_hash(a.write_run_manifest),'Three manifest pins required')
        s,_,_,_=replay_write(root,m,a.design_manifest,a.write_lock_manifest,a.write_run_manifest)
        res=dict(status='step43b_prospective_sketch_write_exact_replay_verified',target_images=s['target_images'],
                 stored_sketches=s['stored_sketches'],write_run_manifest_sha256=a.write_run_manifest,
                 model_calls=0,new_sketch_writes=0,**FLAGS)
    else:res=run(root,m,a.design_manifest,a.write_lock_manifest,a.authorize_write_calls,a.action=='resume')
    print(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
