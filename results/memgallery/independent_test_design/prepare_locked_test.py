#!/usr/bin/env python3
"""Verify prospective test lock; prepare structural candidates only on explicit request."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import prepare_memgallery_observations as prep

HERE=Path(__file__).resolve().parent

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['plan','prepare','self-test'],default='plan')
    p.add_argument('--input-dir',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--audit',type=Path,default=Path('results/memgallery/structural_audit'))
    p.add_argument('--data',type=Path,default=Path('data/memgallery'))
    p.add_argument('--output',type=Path,default=Path('results/memgallery/prepared'))
    a=p.parse_args()
    if a.stage=='self-test': prep.self_test(); return
    lock=json.loads((HERE/'test_protocol_lock.json').read_bytes())
    for n,h in lock['prep_hashes'].items(): require(sha(HERE/n)==h,'Preparation dependency mismatch: '+n)
    require(sha(HERE/'frozen_weights.json')==lock['weights_sha256'],'Frozen weights mismatch')
    for n,h in lock['archives'].items(): require(sha(a.input_dir/n)==h,'Locked development archive mismatch: '+n)
    for n,h in lock['structural_hashes'].items(): require(sha(a.audit/n)==h,'Structural audit mismatch: '+n)
    original,rows=prep.load_lock(a.audit)
    require(original['membership']==lock['membership'] and original['hashes']==lock['source_hashes'] and original['revision']==lock['revision'],'Source split mismatch')
    selected=prep.eligible(rows,'test'); cs=[]
    for r in selected:
        n,q=int(r['images']),int(r['scoped_no_query_image'])
        cs.append(dict(episode_id=r['scenario']+'::'+r['session_id'],scenario=r['scenario'],session_id=r['session_id'],rounds=int(r['rounds']),text_bytes=int(r['text_bytes']),images=n,queries=q,allocations=2*n+10,endpoint_calls=4*q,singleton_calls=2*n*q,new_text_calls=6*q,requests=(2*n+10)*q))
    require(cs==lock['candidates'],'Structural candidate inventory mismatch')
    for c in cs: print(c['episode_id'], 'images',c['images'],'queries',c['queries'],'allocations',c['allocations'],'requests',c['requests'])
    print('Locked structural candidates:',len(cs),'sessions;',sum(c['queries'] for c in cs),'queries;',sum(c['allocations'] for c in cs),'allocations;',sum(c['requests'] for c in cs),'maximum reward calls.')
    if a.stage=='plan': print('Plan verified; no test question or answer content accessed.'); return
    # The only stage that reads test question/answer content. Source hashes are checked by prep.build.
    prep.build(a.data/'data'/'dialog',a.audit,a.output,'test')
    out=a.output/'test'; summary=json.loads((out/'summary.json').read_bytes())
    require(summary['observations']==len(cs) and summary['queries']==sum(c['queries'] for c in cs),'Prepared inventory mismatch')
    require(all(sha(out/n)==h for n,h in summary['output_hashes'].items()),'Prepared file hash mismatch')
    print('Scope review pending. No image download, policy fitting or inference. Preserve this directory.')

if __name__=='__main__': main()
