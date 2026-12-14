#!/usr/bin/env python3
"""Offline, metadata-only diagnostic for the WorldMemArena inventory parser.
No network, media decoding, question/answer/evidence access, or reward requests.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re

PIN = '0d96ef9ddb5b055bec7f54de862041b8fcb820e7f88170f6b20bef1f37a70d72'
REPO_CACHE = 'datasets--LCZZZZ--WorldMemArena'
MISSING = object()
SAFE_ROLES = {'user','assistant','User','Assistant','AI Assistant','agent','Agent','system','System','human','Human','AI','ai','observation','Observation','action','Action','tool','Tool','environment','Environment','USER','ASSISTANT','AGENT','robot','Robot'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def typ(value):
    return 'missing' if value is MISSING else type(value).__name__


def role_label(value):
    if isinstance(value, str):
        if value in SAFE_ROLES:
            return value
        return 'other_string_sha256:' + hashlib.sha256(value.encode()).hexdigest()
    return typ(value)


def candidate(path):
    parts = PurePosixPath(path).parts
    return path.endswith('.json') and 'images' not in parts and ((path.startswith('agent/') and len(parts)==4) or (path.startswith('lifelong/') and len(parts) in {3,4}))


def select_snapshot(cache, revision):
    snapshots = cache / REPO_CACHE / 'snapshots'
    require(snapshots.is_dir(), f'Cache missing: {snapshots}; use --cache-dir if customized')
    choices = []
    for d in sorted(snapshots.iterdir()):
        if not d.is_dir() or not re.fullmatch('[0-9a-f]{40}', d.name):
            continue
        files = sorted(p.relative_to(d).as_posix() for p in d.rglob('*.json') if p.is_file() and candidate(p.relative_to(d).as_posix()))
        if revision is None or d.name == revision:
            choices.append((d, files))
    complete = [(d, fs) for d, fs in choices if len(fs)==461]
    require(len(complete)==1, 'Expected one complete 461-file cached revision; use --revision if ambiguous. Cached counts: '+str([(d.name,len(fs)) for d,fs in choices]))
    return complete[0]


def inspect(records, path_guard):
    counts = collections.Counter(); bad = collections.Counter(); domains = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list); signatures = collections.Counter(); roles = collections.Counter(); records_bad = set()
    def issue(code, loc):
        bad[code]+=1; records_bad.add(loc['path'])
        if len(examples[code])<3: examples[code].append(dict(loc))
    def field(obj,key,where,expected,loc,optional=False):
        v=obj.get(key,MISSING); counts[f'{where}.{key}:{typ(v)}']+=1
        if not isinstance(v,expected) and not(optional and v is MISSING): issue(f'{where}.{key}:{typ(v)}',loc)
        return v
    for path,r in records:
        loc={'path':path}; domain='/'.join(PurePosixPath(path).parts[:2]); d=domains[domain]; d['records']+=1
        if not isinstance(r,dict): issue('record_not_dict',loc); continue
        sid=field(r,'sample_id','record',str,loc)
        ss=field(r,'sessions','record',list,loc)
        if isinstance(ss,list):
            ids=[]
            for i,s in enumerate(ss):
                sl={**loc,'session_index':i}; d['sessions']+=1
                if not isinstance(s,dict): issue('session_not_dict',sl); continue
                si=field(s,'_v2_session_id','session',str,sl)
                if isinstance(si,str):
                    if not si or si in ids: issue('session_id_empty_or_duplicate',sl)
                    ids.append(si)
                ts=field(s,'dialogue','session',list,sl)
                if not isinstance(ts,list): continue
                for j,t in enumerate(ts):
                    tl={**sl,'turn_index':j}; d['turns']+=1
                    if not isinstance(t,dict): issue('turn_not_dict',tl); continue
                    role=field(t,'role','turn',str,tl); rl=role_label(role); roles[rl]+=1
                    if not isinstance(role,str) or role not in {'user','assistant'}: issue('role:'+rl,tl)
                    content=field(t,'content','turn',str,tl)
                    stamp=field(t,'timestamp','turn',str,tl,optional=True)
                    atts=field(t,'attachments','turn',list,tl,optional=True)
                    signatures[(rl,typ(content),typ(stamp),typ(atts))]+=1
                    # Inspect attachment structure only, never its caption.
                    if isinstance(atts,list):
                        for k,a in enumerate(atts):
                            al={**tl,'attachment_index':k}; d['attachments']+=1
                            if not isinstance(a,dict): issue('attachment_not_dict',al); continue
                            fp=field(a,'file_path','attachment',str,al)
                            if isinstance(fp,str):
                                try: path_guard(path,fp)
                                except ValueError: issue('attachment_path_rejected',al)
        cps=field(r,'qa_checkpoints','record',list,loc)
        if isinstance(cps,list):
            seen=set()
            for i,c in enumerate(cps):
                cl={**loc,'checkpoint_index':i}; d['checkpoints']+=1
                if not isinstance(c,dict): issue('checkpoint_not_dict',cl); continue
                ci=field(c,'checkpoint_id','checkpoint',str,cl)
                if isinstance(ci,str):
                    if not ci or ci in seen: issue('checkpoint_id_empty_or_duplicate',cl)
                    seen.add(ci)
                cv=field(c,'covered_sessions','checkpoint',list,cl)
                if isinstance(cv,list) and not all(isinstance(z,str) for z in cv): issue('covered_sessions_nonstring',cl)
                qs=field(c,'questions','checkpoint',list,cl)
                if isinstance(qs,list):
                    for j,q in enumerate(qs):
                        ql={**cl,'question_index':j}; d['question_metadata_rows']+=1
                        if not isinstance(q,dict): issue('question_metadata_not_dict',ql); continue
                        tag=q.get('question_type_abbrev',MISSING)
                        counts['question.question_type_abbrev:'+typ(tag)]+=1
                        if tag is not MISSING and tag is not None and not isinstance(tag,str): issue('question_type_abbrev_invalid',ql)
    return dict(records_with_schema_violations=len(records_bad),field_type_counts=dict(sorted(counts.items())),role_counts=dict(sorted(roles.items())),turn_signatures=[dict(role=r,content_type=c,timestamp_type=s,attachments_type=a,count=n) for (r,c,s,a),n in sorted(signatures.items())],violations=dict(sorted(bad.items())),example_indices=dict(sorted(examples.items())),domain_counts={k:dict(v) for k,v in sorted(domains.items())},qa_text_fields_accessed=0,history_text_exported=False,model_calls=0,reward_calls_authorized=0,cohort_selected=0)


def load_original(root):
    p=root/'experiments/step31/prepare_step31_worldmemarena_inventory.py'
    require(digest(p)==PIN,'Original inventory source hash mismatch')
    spec=importlib.util.spec_from_file_location('worldmem_original',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def self_test():
    class Guard(dict):
        def get(self,k,*args):
            require(k not in {'question','answer','evidence','caption','memory_points'}, 'Private field accessed')
            return super().get(k,*args)
    def guard_path(path,fp):
        require('..' not in PurePosixPath(fp).parts,'bad path')
    data=[('agent/embodied/x/a.json',Guard(sample_id='a',sessions=[Guard(_v2_session_id='S0',dialogue=[Guard(role='Agent',content='PRIVATE',timestamp=None,attachments=[]),Guard(role='user',content='PRIVATE',attachments=[Guard(file_path='../x.png',caption='PRIVATE')]),Guard(role='assistant',content='PRIVATE')])],qa_checkpoints=[Guard(checkpoint_id='Q0',covered_sessions=['S0'],questions=[Guard(question='PRIVATE',answer='PRIVATE',evidence='PRIVATE',question_type_abbrev='VFR')])]))]
    result=inspect(data,guard_path)
    require(result['violations']=={'attachment_path_rejected':1,'role:Agent':1,'turn.timestamp:NoneType':1},str(result['violations']))
    require('PRIVATE' not in json.dumps(result),'Private data exported')
    return dict(status='worldmemarena_schema_diagnostic_self_test_passed',synthetic_records=1,unknown_role_detected=True,null_timestamp_detected=True,optional_fields_preserved=True,path_guard=True,qa_guard=True,model_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',nargs='?',default='diagnose',choices=['self-test','diagnose']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--cache-dir',type=Path);p.add_argument('--revision');a=p.parse_args()
    if a.action=='self-test': print(json.dumps(self_test(),indent=2)); return
    root=a.root.resolve(); old=load_original(root);old.verify_previous(root); mh=old.verify_dir(root/old.AMEND);require(old.read(root/old.AMEND/'amendment.json')==old.amendment(),'Original amendment mismatch')
    if a.cache_dir is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache=Path(HF_HUB_CACHE)
    else: cache=a.cache_dir.expanduser()
    snapshot,files=select_snapshot(cache,a.revision)
    source=[]
    def records():
        for f in files:
            p=snapshot/f; raw=p.read_bytes(); source.append(dict(path=f,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)));yield f,json.loads(raw)
    s=inspect(records(),old.safe_path);s.update(status='worldmemarena_schema_diagnostic_complete',source_samples=len(files),revision=snapshot.name,source_json_bytes=sum(x['bytes'] for x in source),source_amendment_manifest_sha256=mh,design_manifest_sha256=old.DESIGN_MANIFEST,original_script_sha256=PIN,diagnostic_script_sha256=digest(__file__),scope='Offline cached source diagnostics only; parser loads full JSON but does not access official QA text, evidence, captions, or memory annotations; no inventory eligibility decision.')
    out=root/'results/step31/worldmemarena_schema_diagnostic_v1'; h=old.write_dir(out,{'summary.json':s,'source_files.json':source});s['diagnostic_manifest_sha256']=h
    print(json.dumps(s,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
