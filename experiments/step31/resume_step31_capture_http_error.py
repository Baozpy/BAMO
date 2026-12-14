#!/usr/bin/env python3
"""Diagnostic-only wrapper for the existing BAMO recovery entrypoint.
Preserves request bytes, timeout, identity checks, failure accounting and no-retry.
Stores local /api/chat HTTP error bodies in private sidecar receipts only.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import time
import urllib.error
import urllib.request

WRAPPER_SHA = 'a21bd2f439a6e6b40b80a3eabf77ecb86563527791004147f3edfb58918b8d8c'
RUNNER_SHA = '40bb66d11b22be0fdebbe86127fea44dfc783b33c72edda0d55a27e106938786'
DIAG_SHA = 'b7fb7970b9917244402484ddfeaea5ed1d47ab2e822886c40f1a95d0d3a7c006'
LIMIT = 65536


def sha(data):
    return hashlib.sha256(data).hexdigest()


def capture(opener, save):
    def wrapped(self, fullurl, data=None, timeout=__import__('socket')._GLOBAL_DEFAULT_TIMEOUT):
        try:
            return opener(self, fullurl, data, timeout)
        except urllib.error.HTTPError as exc:
            url = getattr(fullurl, 'full_url', fullurl)
            if url == 'http://127.0.0.1:11434/api/chat':
                try:
                    request = getattr(fullurl, 'data', data)
                    request = request if isinstance(request, bytes) else b''
                    # No request body or successful response is retained here.
                    raw = exc.read(LIMIT + 1)
                    retained = raw[:LIMIT]
                    try:
                        message = json.loads(retained).get('error')
                    except (ValueError, AttributeError):
                        message = None
                    receipt = dict(
                        captured_at_ns=time.time_ns(), http_status=exc.code,
                        endpoint='/api/chat', request_sha256=sha(request),
                        response_prefix_sha256=sha(retained),
                        body_truncated=len(raw)>LIMIT,
                        response_body=retained.decode('utf-8', errors='replace'),
                        error=message if isinstance(message,str) else None,
                        original_request_unchanged=True, retry=False,
                    )
                    save(receipt)
                except Exception as capture_error:
                    print('HTTP diagnostic capture failed:', type(capture_error).__name__, file=sys.stderr, flush=True)
            # Always propagate the original HTTPError. No second request.
            raise
    return wrapped


def self_test():
    saved=[]; calls=[]
    err=urllib.error.HTTPError('http://127.0.0.1:11434/api/chat',500,'Internal Server Error',{},io.BytesIO(b'{"error":"synthetic parser error"}'))
    def fake(*args):
        calls.append(args); raise err
    f=capture(fake,saved.append)
    request=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=b'{"model":"test"}')
    try:
        f(None,request,timeout=1800)
    except urllib.error.HTTPError as got:
        assert got is err
    else: raise AssertionError('original exception swallowed')
    assert len(calls)==len(saved)==1
    assert calls[0][1] is request and calls[0][3]==1800
    assert saved[0]['request_sha256']==sha(request.data)
    assert saved[0]['error']=='synthetic parser error'
    assert saved[0]['retry'] is False
    marker=object()
    assert capture(lambda *a:marker,saved.append)(None,request) is marker
    assert len(saved)==1
    print(json.dumps({'status':'step31_http_capture_self_test_passed','original_exception_preserved':True,'request_unchanged':True,'timeout_unchanged':True,'no_retry':True,'success_passthrough':True,'model_calls':0},indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['self-test','resume'])
    ap.add_argument('--acquisition-manifest')
    ap.add_argument('--authorize-support-calls',type=int,default=0)
    ap.add_argument('--authorize-primary-judge-calls',type=int,default=0)
    args=ap.parse_args()
    if args.action=='self-test':
        self_test();return
    root=Path.cwd(); scripts=root/'experiments/step31'
    target=scripts/'resume_step31_parameter_order.py'
    for path,expected in [(target,WRAPPER_SHA),(scripts/'run_step31_support_acquisition.py',RUNNER_SHA),(scripts/'prepare_step31_context_diagnostics.py',DIAG_SHA)]:
        if sha(path.read_bytes())!=expected: raise SystemExit('Pinned source differs: '+str(path))
    out=root/'results/step31/worldmemarena_support_acquisition_run_v1'
    if not out.is_dir() or (out/'manifest.json').exists(): raise SystemExit('No incomplete support run')
    if args.authorize_support_calls!=2529 or args.authorize_primary_judge_calls!=2529 or not args.acquisition_manifest:
        raise SystemExit('Original manifest and authorization required')
    def save(row):
        directory=out/'http_error_diagnostics_private';directory.mkdir(exist_ok=True)
        path=directory/(str(row['captured_at_ns'])+'.json')
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(row,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        print(json.dumps({'status':'step31_http_error_body_captured','http_status':row['http_status'],'request_sha256':row['request_sha256'],'private_receipt':str(path.relative_to(root))},ensure_ascii=False),flush=True)
    original=urllib.request.OpenerDirector.open
    old_argv=sys.argv[:];old_path=sys.path[:]
    try:
        urllib.request.OpenerDirector.open=capture(original,save)
        sys.path.insert(0,str(scripts))
        sys.argv=[str(target),'resume','--acquisition-manifest',args.acquisition_manifest,'--authorize-support-calls','2529','--authorize-primary-judge-calls','2529']
        runpy.run_path(str(target),run_name='__main__')
    finally:
        urllib.request.OpenerDirector.open=original
        sys.argv=old_argv;sys.path[:]=old_path

if __name__=='__main__':main()
