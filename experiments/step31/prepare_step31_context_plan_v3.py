#!/usr/bin/env python3
"""Step31B.2: offline rendering and diagnostic request planning, no inference.
Only pinned cached source histories and eligible original images are accessed.
No official question/answer strings, prompt export, downloads or cohort selection.
"""
from __future__ import annotations
import argparse, base64, collections, hashlib, importlib.util, io, json, os, re, struct, tempfile, warnings
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

BASE=Path('results/step31')
DESIGN=Path('results/step30/prospective_protocol_v1')
ELIG=BASE/'worldmemarena_eligibility_lock_v1'
IDENT=BASE/'worldmemarena_model_identity_v2'
INV=BASE/'worldmemarena_inventory_v2'
MEDIA=BASE/'worldmemarena_media_audit_v1'
OUT=BASE/'worldmemarena_context_plan_v1'
PINS={DESIGN:'1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445',ELIG:'2dcbcb3d7d619e1374c1f04d8adfe8af64f273e5701b549af65ce096f708c29c',IDENT:'af247c0c6c3e800fb15937e841de5b9dd1c36adc49e00697b43528439d02e5c0',INV:'e0f7c802f5ba6f112a76aee5e6a182864955e49c512b3e9a18e2fac8d00398e9',MEDIA:'9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0'}
PROTOCOL='310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
REV='e2148757921fc7e2d66d8ed899823b763227c341'
MODELS={'qwen3.5:27b':'7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e','gemma4:12b':'c7597fc90b86aff6965317f37dd5465402284e26382d9b4bf2dfe3ef1491f4b6'}
OPTIONS=dict(num_ctx=32768,num_predict=512,temperature=0,seed=2026)
QUESTION='This is an input compatibility diagnostic, not a historical question. Return exactly BAMO_CONTEXT_OK.'
ZERO=dict(model_calls=0,context_diagnostic_calls_authorized=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0,context_fit_audited=False)

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_bytes(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n')
def verify(d,pin):
    req(d.is_dir() and not d.is_symlink() and (d/'manifest.json').is_file() and not (d/'manifest.json').is_symlink(),'Missing receipt: '+str(d))
    req(digest(d/'manifest.json')==pin,'Manifest pin mismatch: '+str(d))
    m=read(d/'manifest.json');req(isinstance(m,dict) and set(m)=={p.name for p in d.iterdir() if p.name!='manifest.json'},'Manifest coverage mismatch')
    for name,h in m.items():
        p=d/name;req(Path(name).name==name and name not in ('','.','..') and p.is_file() and not p.is_symlink() and digest(p)==h,'Member mismatch: '+name)

def safe(s):
    req(isinstance(s,str) and s and '\\' not in s and '\x00' not in s,'Bad path')
    p=PurePosixPath(s);req(not p.is_absolute() and '..' not in p.parts and str(p)==s and p.parts[:2]==('agent','gui'),'Outside locked GUI source scope');return p

def cached(snap,rel,expected=None,stats=None,*,source_json=False):
    """Read locked snapshot bytes; support repository and sharded Hub blobs.

    Shared targets must be reached through a repository blob alias and must
    resolve to HF_HUB_CACHE/blobs/<two hex>/<64 hex>, with matching shard.
    Only pinned byte counts and SHA256 authorize shared reads. No network or
    cache mutation; neither blob filename nor symlink existence proves content.
    """
    base=snap.parent.parent.resolve()
    p=base/'snapshots'/snap.name/safe(rel)
    hub_blobs=base.parent/'blobs'
    if expected is not None:
        h=expected['raw_sha256'];n=expected['bytes']
        req(isinstance(h,str) and re.fullmatch(r'[0-9a-f]{64}',h) is not None and type(n) is int and n>0,'Invalid pinned file receipt')
    def checked(path,method):
        if expected is not None:
            req(path.stat().st_size==n,'Pinned file size mismatch ('+method+'): '+rel)
        raw=path.read_bytes()
        if expected is not None:
            req(len(raw)==n and sha(raw)==h,'Pinned file bytes mismatch ('+method+'): '+rel)
        if stats is not None:stats[method]+=1
        return raw
    def shared_target(alias):
        # The alias itself is a named member of this repository, not a path
        # chosen by a remote attachment. Only media aliases use the raw digest.
        if expected is None or alias.parent!=base/'blobs':return None
        if source_json:
            if re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})',alias.name) is None:return None
        elif alias.name!=h:return None
        if alias.parent.resolve()!=alias.parent or not alias.is_symlink():return None
        target=alias.resolve()
        if hub_blobs.resolve()!=hub_blobs or not target.is_relative_to(hub_blobs):return None
        parts=target.relative_to(hub_blobs).parts
        if len(parts)!=2 or re.fullmatch(r'[0-9a-f]{64}',parts[1]) is None or parts[0]!=parts[1][:2]:return None
        if target.parent.is_symlink() or target.is_symlink() or not target.is_file():return None
        # Also validate the immediate alias destination. A chain through an
        # arbitrary outside directory is not the observed two-level layout.
        immediate=Path(os.path.abspath(os.path.join(alias.parent,os.readlink(alias))))
        if immediate!=target:return None
        return target
    try:
        q=p.resolve();inside=q.is_relative_to(base);present=q.is_file() if inside else False
        reason='snapshot_missing_or_not_regular_file' if inside else 'snapshot_target_outside_repo_cache'
    except (OSError,RuntimeError):
        q=None;present=False;reason='snapshot_resolution_error'
    if present:
        # Do not silently recover from an existing but corrupted snapshot.
        return checked(q,'snapshot_reads')
    shared=None
    if expected is not None and q is not None and p.is_symlink():
        try:
            alias=Path(os.path.abspath(os.path.join(p.parent,os.readlink(p))))
            target=shared_target(alias)
            if target is not None and target==q:shared=target
        except (OSError,RuntimeError):pass
    if shared is not None:
        return checked(shared,'shared_snapshot_reads')
    blob_reason='no_media_blob_authorization'
    if expected is not None and not source_json:
        blob=base/'blobs'/h
        try:
            target=blob.resolve()
            blob_ok=target==blob and not blob.is_symlink() and target.is_file()
            shared=shared_target(blob)
            blob_reason='blob_missing_or_unsafe'
        except (OSError,RuntimeError):
            blob_ok=False;shared=None;blob_reason='blob_resolution_error'
        if blob_ok or shared is not None:
            method='verified_blob_fallback_reads' if blob_ok else 'shared_blob_fallback_reads'
            raw=checked(target if blob_ok else shared,method)
            print(json.dumps(dict(cache_recovery=method,relative_path=rel,snapshot_issue=reason,raw_sha256=h,bytes=n)),flush=True)
            return raw
    detail=dict(status='worldmemarena_context_cache_blocked',relative_path=rel,snapshot_issue=reason,
                snapshot_path=str(p),repo_cache=str(base),shared_blob_root=str(hub_blobs),snapshot_symlink=p.is_symlink(),
                resolved_inside_repo=(q is not None and q.is_relative_to(base)),blob_issue=blob_reason,
                expected_raw_sha256=expected['raw_sha256'] if expected is not None else None,
                expected_bytes=expected['bytes'] if expected is not None else None,
                cache_mutated=False,network_downloads=0,**ZERO)
    print(json.dumps(detail,ensure_ascii=False),flush=True)
    raise ValueError('Pinned local cache entry unavailable: '+rel+'; see cache diagnostic above. Do not delete the cache.')

def materialize_history(record,row):
    req(record['sample_id']==row['sample_id'],'Parent mismatch')
    sessions=record['sessions'];n=row['covered_session_count'];req(type(n) is int and 2<=n<=len(sessions),'Prefix length mismatch')
    cs=[c for c in record['qa_checkpoints'] if c['checkpoint_id']==row['checkpoint_id']]
    req(len(cs)==1 and cs[0]['covered_sessions']==[s['_v2_session_id'] for s in sessions[:n]],'Official prefix mismatch')
    # Never index questions or answers. Preserve exact history text, roles, null timestamps, order and all references.
    rawhist=[];hist=[];aliases={};occ=0;turns=0
    for s in sessions[:n]:
        raw=[];out=[]
        for t in s['dialogue']:
            role=t['role'];stamp=t['timestamp'];content=t['content'];req(role in ('user','assistant') and (stamp is None or isinstance(stamp,str)) and isinstance(content,str),'History schema mismatch')
            refs=[]
            for a in t.get('attachments',[]):
                value=a['file_path'];p=PurePosixPath(value);req(isinstance(value,str) and not p.is_absolute() and '..' not in p.parts and '\\' not in value,'Invalid attachment path')
                rel=str(PurePosixPath(row['source_path']).parent/p);safe(rel);refs.append(rel)
                if rel not in aliases:aliases[rel]='I'+str(len(aliases)+1)
            raw.append([role,stamp,content,refs]);out.append(dict(role=role,timestamp=stamp,content=content,image_ids=[aliases[p] for p in refs]));occ+=len(refs);turns+=1
        rawhist.append(raw);hist.append(out)
    req(sha(canon(rawhist))==row['history_sha256'],'Source history hash changed')
    req(n==row['sessions'] and turns==row['turns'] and occ==row['image_occurrences'] and len(aliases)==row['unique_images'] and sorted(aliases)==row['image_paths'],'History accounting mismatch')
    req(2<=len(aliases)<=5 and len(aliases)<=occ<=8 and turns>=12,'Eligibility contract changed')
    return hist,aliases

def encode(raw,expected):
    req(len(raw)==expected['bytes'] and sha(raw)==expected['raw_sha256'],'Original image bytes mismatch')
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as im:
            req(getattr(im,'n_frames',1)==1,'Multi-frame image not authorized');rgb=ImageOps.exif_transpose(im).convert('RGB');w,h=rgb.size
            req((w,h)==(expected['width'],expected['height']) and sha(b'RGBv1\0'+struct.pack('>QQ',w,h)+rgb.tobytes())==expected['rgb_sha256'],'RGB fingerprint mismatch')
            levels={}
            for k,side in [('L',128),('M',512)]:
                im2=rgb.copy();im2.thumbnail((side,side),Image.Resampling.LANCZOS);b=io.BytesIO();im2.save(b,format='JPEG',quality=90);levels[k]=b.getvalue()
                req(max(im2.size)<=side and im2.width<=w and im2.height<=h,'Resize contract violation')
    return levels

def render(history,aliases,levels,arm,question):
    ids=list(aliases.values());req(len(arm)==len(ids) and set(arm)<=set('DLM'),'Invalid allocation')
    kept=[(iid,levels[path][state]) for (path,iid),state in zip(aliases.items(),arm) if state!='D']
    table='; '.join(f'attachment {i+1} = {iid}' for i,(iid,_) in enumerate(kept)) or 'none'
    prompt=('Use the historical conversation and available attachments as evidence. Historical image aliases refer to the same asset at every occurrence. If evidence is insufficient, say so.\nAvailable image attachments in order: '+table+'.\nHistorical conversation (JSON):\n'+canon(history).decode()+'\n\nEvaluation question: '+question+'\nAnswer:')
    return prompt,[b for _,b in kept]

def body(tag,history,aliases,levels,arm,question=QUESTION):
    req(tag in MODELS,'Model not locked');p,imgs=render(history,aliases,levels,arm,question)
    return dict(model=tag,messages=[dict(role='user',content=p,images=[base64.b64encode(b).decode('ascii') for b in imgs])],stream=False,think=False,options=OPTIONS.copy(),keep_alive='5m')

def budget(history,aliases,levels):
    t=len(canon(history));q=len(aliases);cd=t;cl=t+sum(len(levels[p]['L']) for p in aliases);cm=t+sum(len(levels[p]['M']) for p in aliases)
    caps=[cd+(cl-cd)//2,cl,cl+(cm-cl)//2]
    return dict(history_bytes=t,C_D=cd,C_L=cl,C_M=cm,budget_caps=caps,distinct_caps=len(set(caps))==3,strictly_increasing_caps=caps[0]<caps[1]<caps[2],equal_L_M_payload_pairs=sum(levels[p]['L']==levels[p]['M'] for p in aliases),nonmonotone_quality_cost_pairs=sum(len(levels[p]['L'])>len(levels[p]['M']) for p in aliases))

def self_test():
    class Guard(dict):
        def __getitem__(self,k):
            req(k not in ('questions','question','answer','caption','evidence'),'Forbidden field');return super().__getitem__(k)
        def get(self,k,*args):
            req(k not in ('questions','question','answer','caption','evidence'),'Forbidden field');return super().get(k,*args)
    path='agent/gui/test/sample.json';a='agent/gui/test/a.png';b='agent/gui/test/b.png'
    sessions=[];rawhist=[]
    for i in range(2):
        ts=[];raw=[]
        for j in range(6):
            names=['a.png','b.png','a.png'] if i==j==0 else [];role='user' if j%2==0 else 'assistant';content=f'历史 {i} {j}'
            ts.append(Guard(role=role,timestamp=None,content=content,attachments=[Guard(file_path=x,caption='PRIVATE') for x in names]));raw.append([role,None,content,[str(PurePosixPath(path).parent/x) for x in names]])
        sessions.append(dict(_v2_session_id=str(i),dialogue=ts));rawhist.append(raw)
    rec=dict(sample_id='s',sessions=sessions,qa_checkpoints=[Guard(checkpoint_id='c',covered_sessions=['0','1'],questions='PRIVATE')]);row=dict(sample_id='s',checkpoint_id='c',covered_session_count=2,source_path=path,sessions=2,turns=12,image_occurrences=3,unique_images=2,image_paths=[a,b],history_sha256=sha(canon(rawhist)))
    h,alias=materialize_history(rec,row);req(h[0][0]['image_ids']==['I1','I2','I1'] and h[0][0]['timestamp'] is None,'Repeated reference or null lost')
    lev={}
    for p,color in [(a,'red'),(b,'blue')]:
        im=Image.new('RGB',(640,480),color);buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue();expected=dict(bytes=len(raw),raw_sha256=sha(raw),rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',640,480)+im.tobytes()),width=640,height=480);lev[p]=encode(raw,expected)
    r=body(next(iter(MODELS)),h,alias,lev,'MM');msg=r['messages'][0];req(len(msg['images'])==2 and 'PRIVATE' not in msg['content'] and 'a.png' not in msg['content'] and 'BAMO_CONTEXT_OK' in msg['content'],'Rendering privacy or image mapping failed')
    req(base64.b64decode(msg['images'][0])==lev[a]['M'] and base64.b64decode(msg['images'][1])==lev[b]['M'],'Attachment order mismatch')
    _,d=render(h,alias,lev,'DL',QUESTION);req(d==[lev[b]['L']],'D/L representation mismatch');req(budget(h,alias,lev)['strictly_increasing_caps'],'Budget accounting failure')
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Expected rejection')
    reject(lambda:materialize_history(rec,dict(row,history_sha256='0'*64)));reject(lambda:safe('agent/gui/../bad'));reject(lambda:encode(raw,dict(expected,raw_sha256='0'*64)))
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);dump(d/'x.json',{'ok':True});dump(d/'manifest.json',{'x.json':digest(d/'x.json')});pin=digest(d/'manifest.json');verify(d,pin);dump(d/'x.json',{'ok':False});reject(lambda:verify(d,pin))
    import contextlib
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        d=Path(td);repo=d/'datasets--LCZZZZ--WorldMemArena';snap=repo/'snapshots'/REV
        rel='agent/gui/excel/images/excel_01/excel_01_img_001.png'
        member=snap/rel;member.parent.mkdir(parents=True);(repo/'blobs').mkdir()
        payload=b'locked media fixture';h=sha(payload);e=dict(raw_sha256=h,bytes=len(payload));blob=repo/'blobs'/h;blob.write_bytes(payload)
        stats=collections.Counter();member.symlink_to(blob)
        req(cached(snap,rel,e,stats)==payload and stats['snapshot_reads']==1,'Normal HF blob symlink failed')
        member.unlink();req(cached(snap,rel,e,stats)==payload,'Missing pointer fallback failed')
        member.symlink_to(repo/'blobs'/'missing');req(cached(snap,rel,e,stats)==payload,'Dangling pointer fallback failed')
        member.unlink();outside=d/'outside.png';outside.write_bytes(b'wrong outside bytes');member.symlink_to(outside)
        req(cached(snap,rel,e,stats)==payload and stats['verified_blob_fallback_reads']==3,'Unsafe pointer fallback failed')
        reject(lambda:cached(snap,rel));blob.unlink();reject(lambda:cached(snap,rel,e))
        blob.write_bytes(b'corrupted blob');reject(lambda:cached(snap,rel,e))
        blob.unlink();blob.symlink_to(outside);reject(lambda:cached(snap,rel,e))
        blob.unlink();blob.write_bytes(payload);member.unlink();member.write_bytes(b'bad snapshot');reject(lambda:cached(snap,rel,e))
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        d=Path(td).resolve();repo=d/'datasets--LCZZZZ--WorldMemArena';snap=repo/'snapshots'/REV
        rel='agent/gui/excel/images/excel_01/excel_01_img_001.png'
        member=snap/rel;member.parent.mkdir(parents=True);(repo/'blobs').mkdir()
        payload=b'locked media shared fixture';h=sha(payload);e=dict(raw_sha256=h,bytes=len(payload))
        other='27'+'4'*62;req(other!=h,'Fixture must have different storage identifier')
        target=d/'blobs'/other[:2]/other;target.parent.mkdir(parents=True);target.write_bytes(payload)
        alias=repo/'blobs'/h;alias.symlink_to(os.path.relpath(target,alias.parent));member.symlink_to(os.path.relpath(alias,member.parent))
        stats=collections.Counter();req(cached(snap,rel,e,stats)==payload and stats['shared_snapshot_reads']==1,'Shared HF chain failed')
        reject(lambda:cached(snap,rel)) # no unpinned shared access
        member.unlink();req(cached(snap,rel,e,stats)==payload and stats['shared_blob_fallback_reads']==1,'Shared alias fallback failed')
        member.symlink_to(os.path.relpath(alias,member.parent));target.write_bytes(b'X'*len(payload));reject(lambda:cached(snap,rel,e));target.write_bytes(payload)
        # Wrong repository alias, no authorized fallback, even if exact bytes.
        member.unlink();alias.unlink();wrong=repo/'blobs'/('a'*64);wrong.symlink_to(target);member.symlink_to(wrong);reject(lambda:cached(snap,rel,e))
        # Source JSON may use a Git object ID; actual bytes still pinned.
        js=snap/'agent/gui/excel/sample.json';j=b'{"sessions":[]}';jt=d/'blobs'/'ab'/('ab'+'3'*62);jt.parent.mkdir();jt.write_bytes(j)
        ja=repo/'blobs'/('f'*40);ja.symlink_to(os.path.relpath(jt,ja.parent));js.symlink_to(os.path.relpath(ja,js.parent))
        req(cached(snap,'agent/gui/excel/sample.json',dict(raw_sha256=sha(j),bytes=len(j)),stats,source_json=True)==j,'Pinned source shared read failed')
        # Arbitrary external location and malformed shard cannot be read.
        member.unlink();bad=d/'elsewhere';bad.write_bytes(payload);alias.symlink_to(bad);member.symlink_to(alias);reject(lambda:cached(snap,rel,e))
        alias.unlink();malformed=d/'blobs'/'ff'/other;malformed.parent.mkdir();malformed.write_bytes(payload);alias.symlink_to(malformed);reject(lambda:cached(snap,rel,e))
        alias.unlink();alias.symlink_to(target);member.unlink();member.symlink_to(alias);target.unlink();reject(lambda:cached(snap,rel,e))
    return dict(status='worldmemarena_context_plan_self_test_passed',official_prefix_and_hash_guard=True,qa_fields_blocked=True,repeated_occurrence_preserved=True,null_timestamp_preserved=True,opaque_alias_mapping=True,attachment_order_verified=True,dlm_encoding_and_budget=True,media_hash_guard=True,manifest_guard=True,hf_snapshot_symlink_verified=True,missing_pointer_verified_blob_fallback=True,dangling_pointer_verified_blob_fallback=True,outside_pointer_not_read=True,missing_or_corrupt_blob_rejected=True,corrupt_snapshot_rejected=True,shared_hub_two_level_symlink_verified=True,shared_storage_id_not_assumed_raw_hash=True,shared_alias_fallback_verified=True,shared_corruption_rejected=True,shared_wrong_alias_and_shard_rejected=True,shared_unpinned_and_external_read_rejected=True,pinned_source_json_shared_read_verified=True,**ZERO)

def plan(root):
    req(os.environ.get('HF_HUB_OFFLINE')=='1','Set HF_HUB_OFFLINE=1');req(not (root/OUT).exists(),'Preserve existing context plan')
    for d,pin in PINS.items():verify(root/d,pin)
    req(digest(root/DESIGN/'protocol.json')==PROTOCOL,'Protocol mismatch');p=read(root/DESIGN/'protocol.json');m=p['models'];req(m['primary_digest']==MODELS[m['primary']] and m['num_ctx_initial']==OPTIONS['num_ctx'] and m['num_predict']==OPTIONS['num_predict'] and m['seed']==OPTIONS['seed'] and m['temperature']==OPTIONS['temperature'],'Model protocol mismatch')
    for f,h in p['algorithms']['implementation_pins'].items():req(digest(root/f)==h,'Algorithm pin mismatch: '+f)
    ident=read(root/IDENT/'summary.json');req(ident['status']=='worldmemarena_model_identity_locked_context_diagnostics_pending' and ident['ollama_version']=='0.40.18' and {r['tag']:r['digest'] for r in ident['models']}==MODELS and ident['model_calls']==0 and ident['context_diagnostic_calls_authorized']==0,'Identity mismatch')
    rows=read(root/ELIG/'candidate_checkpoints_private.json');keys={(r['sample_id'],r['checkpoint_id']) for r in rows};req(len(rows)==len(keys)==82 and len({r['component_id'] for r in rows})==52 and sum(len(r['visual_question_indices']) for r in rows)==320,'Candidate inventory changed')
    media=read(root/MEDIA/'media_hashes_private.json');source={r['path']:r for r in read(root/INV/'source_files.json')};req(len(media)==15595 and len(source)==461,'Source inventory mismatch')
    from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/REV
    plans=[];levcache={};records={};cache_stats=collections.Counter();source_cache_stats=collections.Counter()
    for row in sorted(rows,key=lambda r:(r['sample_id'],r['checkpoint_id'])):
        path=row['source_path'];safe(path)
        if path not in records:
            e=source[path];b=cached(snap,path,dict(bytes=e['bytes'],raw_sha256=e['sha256']),source_cache_stats,source_json=True);req(len(b)==e['bytes'] and sha(b)==e['sha256'],'Source JSON hash mismatch');records[path]=json.loads(b)
        hist,aliases=materialize_history(records[path],row);req(len({media[x]['rgb_sha256'] for x in aliases})==len(aliases),'Alias mismatch reintroduced')
        for x in aliases:
            if x not in levcache:levcache[x]=encode(cached(snap,x,media[x],cache_stats),media[x])
        costs=budget(hist,aliases,levcache);arm='M'*len(aliases);qids=[]
        for tag in MODELS:
            r=body(tag,hist,aliases,levcache,arm);qids.append(dict(model=tag,request_sha256=sha(canon(r)),request_bytes=len(canon(r)),prompt_utf8_bytes=len(r['messages'][0]['content'].encode()),image_attachments=len(r['messages'][0]['images'])))
        plans.append(dict(sample_id=row['sample_id'],checkpoint_id=row['checkpoint_id'],component_id=row['component_id'],history_sha256=row['history_sha256'],serialized_history_sha256=sha(canon(hist)),image_occurrences=row['image_occurrences'],unique_images=len(aliases),image_payloads=[dict(alias=iid,raw_sha256=media[x]['raw_sha256'],L_sha256=sha(levcache[x]['L']),M_sha256=sha(levcache[x]['M']),L_bytes=len(levcache[x]['L']),M_bytes=len(levcache[x]['M'])) for x,iid in aliases.items()],costs=costs,diagnostic_requests=qids))
        if len(plans)%10==0:print(json.dumps(dict(prepared_checkpoints=len(plans),total=82)),flush=True)
    req(sum(cache_stats.values())==len(levcache),'Media cache read accounting mismatch');req(sum(source_cache_stats.values())==len(records),'Source cache read accounting mismatch')
    flags=[dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],costs=r['costs']) for r in plans if not r['costs']['strictly_increasing_caps'] or r['costs']['nonmonotone_quality_cost_pairs'] or r['costs']['equal_L_M_payload_pairs']]
    protocol=dict(status='proposal_only_not_authorized',options=OPTIONS,think=False,stream=False,keep_alive='5m',endpoint='local Ollama /api/chat',question=QUESTION,request_hash_rule='SHA256(canonical JSON body; UTF-8 sorted keys compact separators)',proposed_max_diagnostic_calls=164,execution='One All-M request per candidate checkpoint per model, no retries. Sequential model runs, no scored QA. Separate authorization and runner required. Record model identity, runtime errors, completion reason, prompt_eval_count, eval_count and output marker; marker is not a reward or proof of vision understanding. No silent truncation, no settings changes. Runtime token counts are not proof of no truncation; investigate truncation observability before finalizing compatibility classification. Reserve 512 output tokens (prompt budget 32256). No selection based on task answer quality.',cost_rule='Exact serialized history bytes plus one encoded payload per retained distinct image. All repeated references remain in history. Prompt framing and base64 transport bytes reported separately, not counted as memory. All source content retained; opaque aliases replace structured path/ID references, not free-text content.',pillow_version=PILLOW_VERSION,**ZERO)
    summary=dict(status='worldmemarena_context_plan_ready_authorization_pending',script_sha256=digest(Path(__file__)),pins={str(k):v for k,v in PINS.items()},candidate_checkpoints=82,candidate_components=52,unique_source_images_encoded=len(levcache),source_json_files_read=len(records),media_snapshot_reads=cache_stats['snapshot_reads'],media_verified_blob_fallback_reads=cache_stats['verified_blob_fallback_reads'],media_shared_snapshot_reads=cache_stats['shared_snapshot_reads'],media_shared_blob_fallback_reads=cache_stats['shared_blob_fallback_reads'],source_cache_read_counts=dict(source_cache_stats),planned_requests=164,models=list(MODELS),num_ctx=32768,num_predict=512,history_bytes_min=min(r['costs']['history_bytes'] for r in plans),history_bytes_max=max(r['costs']['history_bytes'] for r in plans),all_M_bytes_min=min(r['costs']['C_M'] for r in plans),all_M_bytes_max=max(r['costs']['C_M'] for r in plans),checkpoints_with_non_distinct_or_non_increasing_caps=sum(not r['costs']['strictly_increasing_caps'] for r in plans),checkpoints_with_nonmonotone_quality_cost=sum(bool(r['costs']['nonmonotone_quality_cost_pairs']) for r in plans),checkpoints_with_equal_L_M_payload=sum(bool(r['costs']['equal_L_M_payload_pairs']) for r in plans),pillow_version=PILLOW_VERSION,**ZERO)
    out=root/OUT;out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir()
        for k,v in {'summary.json':summary,'diagnostic_protocol_proposal.json':protocol,'requests_private.json':plans,'cost_diagnostics_private.json':flags,'self_test.json':self_test()}.items():dump(d/k,v)
        dump(d/'manifest.json',{f.name:digest(f) for f in sorted(d.iterdir())});req(not out.exists(),'Preserve existing plan');d.rename(out)
    return dict(summary,context_plan_manifest_sha256=digest(out/'manifest.json'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','plan']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();t=self_test();print(json.dumps(t if a.action=='self-test' else plan(a.root.resolve()),indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
