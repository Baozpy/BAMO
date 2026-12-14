#!/usr/bin/env python3
"""Preserve the sealed Step33C.3 runner and lock; compare JSON data semantics.
No relaxed model identity check, request change, retry, or new call budget.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json
from pathlib import Path
from types import SimpleNamespace

RUNNER=Path('experiments/step33/run_step33_development_acquisition.py')
RUNNER_SHA='1df7859555175ebd797808d2b1288c23a67ed1a9714f059a97ddcc732fd9bc86'
LOCK_PIN='34a35a7c546d9a3f02dca0063af0c95339eadd4a9970eed35cd4deed8de56cc4'
PROOF=Path('results/step33/yanami_development_acquisition_json_compatibility_v1.json')

def req(c,m):
    if not c: raise ValueError(m)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def load_runner(root,fixture=False):
    p=root/RUNNER
    if fixture and not p.is_file():p=Path(__file__).parent/RUNNER.name
    req(p.is_file() and digest(p)==RUNNER_SHA,'original runner source hash changed')
    s=importlib.util.spec_from_file_location('bamo33_original_acquisition',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def differences(a,b,path='$'):
    if isinstance(a,dict) and isinstance(b,dict):
        if set(a)!=set(b):return [path+' (keys)']
        return [v for k in sorted(a) for v in differences(a[k],b[k],path+'.'+k)]
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        if len(a)!=len(b):return [path+' (length)']
        return [v for i,(x,y) in enumerate(zip(a,b)) for v in differences(x,y,f'{path}[{i}]')]
    return [] if type(a)==type(b) and a==b else [path]

def tuple_paths(a,b,path='$'):
    if isinstance(a,dict) and isinstance(b,dict):return [v for k in sorted(a) for v in tuple_paths(a[k],b[k],path+'.'+k)]
    if isinstance(a,(tuple,list)) and isinstance(b,list):return ([path] if isinstance(a,tuple) else [])+[v for i,(x,y) in enumerate(zip(a,b)) for v in tuple_paths(x,y,f'{path}[{i}]')]
    return []

def normalize_checked(live,locked):
    norm=json.loads(canon(live))
    # Full byte equality in canonical JSON; type-only change, not field filtering.
    # JSON equality alone in Python would allow bool/int equivalence; bytes do not.
    if canon(live)!=canon(locked):
        raise ValueError('Actual locked protocol differs after JSON normalization; BLOCKED. Differing paths: '+', '.join(differences(norm,locked)[:30]))
    req(norm==locked,'normalized protocol mismatch')
    return norm,tuple_paths(live,locked)

def self_test(m):
    ms={'dev':SimpleNamespace(REV='fixture',PINS={}), 'judge':SimpleNamespace(COMMON='fixture')}
    ident={'generator':{'digest':m.GDIG},'judge':{'digest':m.JDIG},'ollama_version':'0.40.18'}
    p=m.protocol(ms,ident);locked=json.loads(canon(p));req(p!=locked,'original bug not reproduced')
    n,paths=normalize_checked(p,locked);req(n==locked and set(paths)=={'$.modules.'+k for k in m.MODS},'unexpected normalization')
    for key in ('identity','physical_generation_cap','support_prompt','script_sha256','anchor_logical','official_protocol'):
        x=json.loads(canon(locked));x[key]='tampered'
        try:normalize_checked(p,x)
        except ValueError:pass
        else:raise AssertionError('changed protocol accepted: '+key)
    try:normalize_checked({'a':True},{'a':1})
    except ValueError:pass
    else:raise AssertionError('bool/int mismatch accepted')
    return {'status':'step33_development_acquisition_json_compat_self_test_passed','original_tuple_list_failure_reproduced':True,'normalized_paths':paths,'actual_protocol_changes_rejected':7,'original_runner_sha256':RUNNER_SHA,'model_calls':0}

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('action',choices=['self-test','run','resume']);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--acquisition-manifest');a.add_argument('--authorize-generation-calls',type=int);a.add_argument('--authorize-judge-calls',type=int);x=a.parse_args();root=x.root.resolve();m=load_runner(root,x.action=='self-test')
    if x.action=='self-test': print(json.dumps(self_test(m),indent=2));return
    req(x.acquisition_manifest==LOCK_PIN,'expected exact original acquisition lock manifest');req(x.authorize_generation_calls==m.CAP and x.authorize_judge_calls==m.CAP+m.SMOKE_N,'original call ceilings required')
    ms=m.load(root);core=ms['core'].load_core(root)
    # The original run verifies the sealed manifest and live identities before invoking protocol().
    # Preserve __file__, source digest, and all original guards and journals.
    original=m.protocol
    def checked_protocol(modules,identity):
        raw=original(modules,identity);locked=m.read(root/m.LOCK/'protocol.json')
        norm,paths=normalize_checked(raw,locked)
        req(set(paths)=={'$.modules.'+k for k in m.MODS},'unexpected tuple normalization paths')
        proof=dict(status='step33_development_acquisition_json_equivalence_verified',original_runner_sha256=RUNNER_SHA,compatibility_script_sha256=digest(__file__),acquisition_lock_manifest_sha256=LOCK_PIN,locked_protocol_file_sha256=digest(root/m.LOCK/'protocol.json'),canonical_protocol_sha256=m.sha(canon(raw)),tuple_to_list_paths=paths,all_protocol_fields_equal=True,identity_checks_preserved=True,model_calls_in_proof=0)
        m.save_equal(root/PROOF,proof);m.emit(proof);return norm
    m.protocol=checked_protocol
    m.run(root,ms,core,x.acquisition_manifest,x.authorize_generation_calls,x.authorize_judge_calls,x.action=='resume')
if __name__=='__main__':main()
