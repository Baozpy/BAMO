#!/usr/bin/env python3
"""Read-only cached MemLens schema audit. No QA field access, text output, network or inference."""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ORIGINAL_SHA = '93f847f13265032fa347f76d1d28c6c3afa2cea3792d51c655728466a338e74e'
LOCK_SHA = '1f0c341351e7eb6b33b47c9a88cad276e90e09b2ccfb4a422c1ed41b4fe8a445'
PROTOCOL_SHA = '310f5ad7a42907c185c00bc434b3bc55a0d217f2c2e3c823e6153aa074b88442'
MISSING = object()
def check(x, message):
    if not x: raise ValueError(message)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def kind(x): return 'missing' if x is MISSING else type(x).__name__
def role_kind(x):
    if isinstance(x,str):
        if x in ('user','assistant','system','tool','human','gpt','bot','model','function',''): return x or 'empty_string'
        return 'other_string_sha256:'+hashlib.sha256(x.encode()).hexdigest()
    return kind(x)
def audit(records):
    check(isinstance(records,list),'Source must be JSON array')
    counts=collections.Counter(); signatures=collections.Counter(); imgtypes=collections.Counter(); problems=collections.Counter(); examples={}; bad=set(); session_count=turn_count=0
    def flag(reason, r, s=None, t=None, i=None):
        problems[reason]+=1;bad.add(r)
        loc={k:v for k,v in [('record_index',r),('session_index',s),('turn_index',t),('image_index',i)] if v is not None}
        if reason not in examples:examples[reason]=[]
        if len(examples[reason])<3:examples[reason].append(loc)
    for r,record in enumerate(records):
        if not isinstance(record,dict):flag('record_not_dict',r);continue
        sessions=record.get('haystack_sessions',MISSING);ids=record.get('haystack_session_ids',MISSING);dates=record.get('haystack_dates',MISSING)
        if not all(isinstance(x,list) for x in (sessions,ids,dates)):flag('session_metadata_type',r);continue
        if len(sessions)!=len(ids) or len(sessions)!=len(dates):flag('session_metadata_length',r)
        if not all(isinstance(x,str) and x for x in ids) or not all(isinstance(x,str) for x in dates):flag('session_id_or_date_type',r)
        for s,session in enumerate(sessions):
            session_count+=1
            if not isinstance(session,list):flag('session_not_list',r,s);continue
            for t,turn in enumerate(session):
                turn_count+=1
                if not isinstance(turn,dict):flag('turn_not_dict',r,s,t);continue
                role=turn.get('role',MISSING);content=turn.get('content',MISSING);imgs=turn.get('images',MISSING)
                rk,ck,ik=role_kind(role),kind(content),kind(imgs)
                counts['role:'+rk]+=1;counts['content:'+ck]+=1;counts['images:'+ik]+=1
                signatures[(rk,ck,ik)]+=1
                if not isinstance(role,str) or role not in ('user','assistant'):flag('role:'+rk,r,s,t)
                if not isinstance(content,str):flag('content:'+ck,r,s,t)
                if imgs is not MISSING and not isinstance(imgs,list):flag('images:'+ik,r,s,t)
                if isinstance(imgs,list):
                    for i,img in enumerate(imgs):
                        file=img.get('file',MISSING) if isinstance(img,dict) else MISSING
                        imgtypes[(kind(img),kind(file))]+=1
                        if not isinstance(img,dict) or not isinstance(file,str):flag('image_reference_type:'+kind(img)+'/'+kind(file),r,s,t,i)
    return {'records':len(records),'sessions':session_count,'turns':turn_count,'records_with_schema_violations':len(bad),'field_type_counts':dict(sorted(counts.items())),'turn_signatures':[{'role':a,'content_type':b,'images_type':c,'count':n} for (a,b,c),n in sorted(signatures.items())],'image_reference_signatures':[{'reference_type':a,'file_type':b,'count':n} for (a,b),n in sorted(imgtypes.items())],'violations':dict(sorted(problems.items())),'example_indices':examples,'model_calls':0,'reward_calls_authorized':0,'qa_text_fields_accessed':0,'history_text_exported':False,'cohort_selected':0}
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--revision');ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        class Guard(dict):
            def get(self,k,*args):
                check(k not in ('question','answer','has_answer','answer_session_ids','blip_caption','image_url'),'QA access');return super().get(k,*args)
        r=Guard(question='PRIVATE',answer='PRIVATE',haystack_session_ids=['s'],haystack_dates=['date'],haystack_sessions=[[Guard(role='user',content='SECRET',images=None),Guard(role='assistant',content=None),Guard(role='system',content='SECRET',images=[]),Guard(role='user',content='SECRET',images=[Guard(file='x',blip_caption='PRIVATE')])]])
        out=audit([r]);check(out['violations']=={'content:NoneType':1,'images:NoneType':1,'role:system':1},'Self-test count mismatch');check('SECRET' not in json.dumps(out) and 'PRIVATE' not in json.dumps(out),'Data leak');print(json.dumps({'status':'schema_diagnostic_self_test_passed','model_calls':0}));return
    root=a.root.resolve();src=root/'experiments/step30/prepare_step30b2_prospective_protocol.py';lock=root/'results/step30/prospective_protocol_v1'
    check(sha(src)==ORIGINAL_SHA,'Original source hash mismatch');check(sha(lock/'manifest.json')==LOCK_SHA,'Design manifest pin mismatch');check(sha(lock/'protocol.json')==PROTOCOL_SHA,'Design protocol pin mismatch')
    spec=importlib.util.spec_from_file_location('locked_step30b2',src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);check(mod.verify_dir(lock)==LOCK_SHA,'Design directory verification failed');mod.verify_pins(root)
    from huggingface_hub.constants import HF_HUB_CACHE
    repo=Path(HF_HUB_CACHE)/'datasets--xiyuRenBill--MEMLENS';snap=repo/'snapshots'
    candidates=sorted(p for p in snap.glob('*/dataset_32k.json') if p.is_file() and re.fullmatch('[0-9a-f]{40}',p.parent.name))
    if a.revision: candidates=[p for p in candidates if p.parent.name==a.revision]
    check(candidates,'No matching cached 32K snapshot; no download attempted')
    if len(candidates)!=1:
        print(json.dumps({'status':'multiple_cached_revisions_halt','revisions':[p.parent.name for p in candidates],'model_calls':0},indent=2));return
    source=candidates[0];source_sha=sha(source)
    with source.open(encoding='utf-8') as f:records=json.load(f)
    out=audit(records);out.update(status='memlens_schema_diagnostic_complete',revision=source.parent.name,source_sha256=source_sha,design_manifest_sha256=LOCK_SHA,protocol_sha256=PROTOCOL_SHA,expected_row_count_matches=len(records)==789,script_sha256=sha(__file__))
    check(sha(source)==source_sha,'Source changed during audit')
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
