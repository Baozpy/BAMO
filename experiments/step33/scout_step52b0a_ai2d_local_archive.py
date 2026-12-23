#!/usr/bin/env python3
"""BAMO Step52B.0A local-archive transport amendment (no change to eligibility).

Reuse frozen source_plan/raw_structural from prior metadata scout verbatim.
Download one version-pinned official ZIP only with explicit exact byte authorization.
No image extraction, pixel decoding, question export, endpoint or split assignment.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

PREV_NAME = 'scout_step52b0a_ai2d_metadata.py'
PREV_SHA = '210bf717894e432589cf37ab8388873c02f1f0bbc083ba4207b3b62940295f02'
PARENT = 'b989204426750b4fa218c92a93ad1da541d35dd7446755eedff0718b4502b97a'
URL = 'https://ai2-public-datasets.s3.amazonaws.com/diagrams/ai2d-all.zip'
SIZE = 990965374
ETAG = '"58ab3b088a50371fc02a276ad3ad4b9d-119"'
VERSION = 'fztzU0wa.FQ_QkMG_qRUDKDguSJUFROF'
MODIFIED = 'Thu, 04 Feb 2021 19:48:17 GMT'
DIRECTORY = '4486ad87f84293a8d4845c76fa27562c02ad2736fdcb8ea03458ffb307bcad69'
EXPECTED = dict(archive_members=28757,image_members=4903,question_metadata_members=4563,
                planned_metadata_ranges=4565,planned_metadata_bytes=1832556)
OLD_PLAN = dict(directory_range_requests=3,directory_bytes_received=2565756,
                planned_total_range_requests=4568,planned_total_transfer_mib=4.194557189941406,
                request_budget=128,transfer_budget_mib=32.0,request_budget_exceeded=True,
                byte_budget_exceeded=False,question_members_opened=0,image_members_opened=0)
OUT = Path('results/step33/ai2d_step52b0a_source_scout_local_v1')
ARCHIVE = 'ai2d-all.zip'
CACHE = Path.home()/'.cache/bamo/ai2d-step52b0a-source-v1'
CHUNK = 1024**2
PIN = dict(url=URL,content_length=SIZE,etag=ETAG,s3_version_id=VERSION,last_modified=MODIFIED,
           zip_directory_digest=DIRECTORY,**EXPECTED)

class Guard(ValueError): pass
def need(ok, msg):
    if not ok: raise Guard(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def enc(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def own(): return sha(Path(__file__).read_bytes())
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''): h.update(b)
    return h.hexdigest()
def read_member(p):
    need(p.is_file() and not p.is_symlink(),'Missing or unsafe local file')
    return p.read_bytes()

def predecessor():
    p=Path(__file__).resolve().with_name(PREV_NAME)
    need(sha(read_member(p))==PREV_SHA,'Frozen predecessor script mismatch')
    spec=importlib.util.spec_from_file_location('_bamo52b0a_frozen_scout',p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    need(m.URL==URL and m.PARENT_PIN==PARENT,'Frozen predecessor identity mismatch')
    return m

def protocol(m):
    return dict(stage='Step52B.0A.2', amendment='Transport only. Original metadata-range attempt stopped at frozen cap; engineering budget amended before reading question members. One exact-version full compressed archive GET instead of 4568 disjoint GETs. No unzip of images.',
                prior_budget_stop='Metadata ranges exceed predeclared budget; stop before requesting the question members',
                source_pin=PIN, observed_previous_plan=OLD_PLAN,
                predecessor_script_sha256=PREV_SHA, predecessor_protocol_sha256=sha(enc(m.protocol())),
                parent_manifest_sha256=PARENT, eligibility_rule=m.protocol()['counting_policy'],
                raw_only_rule=m.protocol()['primary_structural_pool'],
                source_scope=m.protocol()['scope'],
                maximum_full_archive_gets=1,authorized_response_body_bytes=SIZE,
                no_retry=True,no_redirect=True,whole_archive_sha256_local_only=True,
                raw_images_stored_inside_unextracted_zip=True,images_decoded=0,
                official_registry_image_count_reported_separately=4817,
                source_license_certified=False,source_selection_authorized=False,
                large_sample_collection_authorized=False,endpoint_inference_authorized=False,
                evaluation_authorized=False,calibration_authorized=False)

def layout_guard(z,m):
    layout=m.source_plan(z)
    images,q,cats,lic,spans,digest,n=layout
    observed=dict(archive_members=n,image_members=len(images),question_metadata_members=len(q),
                  planned_metadata_ranges=len(spans),planned_metadata_bytes=sum(b-a for a,b in spans))
    need(digest==DIRECTORY and observed==EXPECTED,'Official archive directory or member-count pin mismatch')
    return layout

def response_check(r,pin):
    need(r.status==200 and r.geturl()==pin['url'],'Unexpected full GET status or URL')
    h=r.headers
    need(h.get('ETag')==pin['etag'] and h.get('x-amz-version-id')==pin['s3_version_id'],
         'Archive version or ETag mismatch, before reading body')
    need(h.get('Last-Modified')==pin['last_modified'],'Archive timestamp differs')
    need(h.get('Content-Encoding','identity').lower()=='identity','Unexpected content encoding')
    need(h.get('Content-Length','')==str(pin['content_length']),'Archive length mismatch before reading body')

def receive(r,target,pin,progress=False):
    response_check(r,pin)
    need(not target.exists() and not target.is_symlink(),'Refuse overwrite')
    h=hashlib.sha256(); received=0; size=pin['content_length']; milestone=64*CHUNK
    with target.open('xb') as f:
        while received<size:
            b=r.read(min(CHUNK,size-received))
            need(bool(b),'Truncated archive body')
            need(received+len(b)<=size,'Archive body exceeds authorized size')
            f.write(b);h.update(b);received+=len(b)
            if progress and (received>=milestone or received==size):
                print(json.dumps(dict(phase='official_archive_download',downloaded_bytes=received,total_bytes=size)),file=sys.stderr,flush=True)
                milestone=(received//(64*CHUNK)+1)*64*CHUNK
        # Content-Length was already checked; enforce exact body accounting.
        need(not r.read(1),'Archive has trailing bytes beyond pinned length')
        f.flush();os.fsync(f.fileno())
    need(received==size and target.stat().st_size==size,'Incorrect saved archive length')
    return h.hexdigest()

def download(root,cache,m):
    m.parent_check(root)
    need(not cache.exists() and not cache.is_symlink(),'Cache already exists; do not re-download or overwrite')
    cache.parent.mkdir(parents=True,exist_ok=True)
    need(shutil.disk_usage(cache.parent).free>=SIZE+100*CHUNK,'Insufficient disk space for compressed archive')
    opener=urllib.request.build_opener(m.NoRedirect())
    request=urllib.request.Request(URL,headers={'Accept-Encoding':'identity','If-Match':ETAG,
                  'User-Agent':'BAMO-Step52B0A-PinnedArchiveScout/1.0'},method='GET')
    # Atomic cache commit; a failed request never leaves a completed cache receipt.
    with TemporaryDirectory(dir=cache.parent) as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        with opener.open(request,timeout=120) as r:
            digest=receive(r,stage/ARCHIVE,PIN,progress=True)
        with zipfile.ZipFile(stage/ARCHIVE,'r') as z:
            layout_guard(z,m) # ZIP central directory only: no member opened.
        receipt=dict(status='step52b0a_official_archive_cached_verified_directory',
                     source_pin=PIN,archive_sha256=digest,received_bytes=SIZE,
                     full_archive_gets=1,image_members_opened=0,question_members_opened=0,
                     full_zip_crc_verified=False,
                     source_scout_authorized=True,large_sample_collection_authorized=False,
                     endpoint_inference_authorized=False,model_calls=0,
                     script_sha256=own(),protocol_sha256=sha(enc(protocol(m))))
        (stage/'download_receipt.json').write_bytes(enc(receipt))
        need(not cache.exists() and not cache.is_symlink(),'Refuse overwrite')
        stage.rename(cache)
    print(json.dumps({**receipt,'cache_path':str(cache/ARCHIVE),
                      'download_receipt_sha256':sha((cache/'download_receipt.json').read_bytes())},indent=2))

def validated_cache(cache,m):
    p=cache/ARCHIVE;receipt_bytes=read_member(cache/'download_receipt.json')
    receipt=m.jload(receipt_bytes)
    need(receipt.get('status')=='step52b0a_official_archive_cached_verified_directory' and
         receipt.get('source_pin')==PIN and receipt.get('received_bytes')==SIZE and
         receipt.get('image_members_opened')==0 and receipt.get('question_members_opened')==0 and
         receipt.get('script_sha256')==own() and receipt.get('protocol_sha256')==sha(enc(protocol(m))),
         'Cache receipt/provenance mismatch')
    need(p.is_file() and not p.is_symlink() and p.stat().st_size==SIZE,'Cached archive size/path mismatch')
    need(file_sha(p)==receipt.get('archive_sha256'),'Cached full file SHA256 mismatch')
    return p,receipt,sha(receipt_bytes)

def scout(root,cache,m):
    m.parent_check(root)
    need(not (root/OUT).exists(),'Scout output already exists; refuse overwrite')
    p,receipt,rsha=validated_cache(cache,m)
    with zipfile.ZipFile(p,'r') as z:
        layout=layout_guard(z,m)
        result,license_raw=m.raw_structural(z,layout)
    summary=dict(status='step52b0a_ai2d_metadata_scout_complete_source_selection_pending',
                 transport='Single explicitly authorized complete official archive GET, unextracted local cache. Only questions/categories/license members opened by frozen scout.',
                 script_sha256=own(),protocol_sha256=sha(enc(protocol(m))),
                 predecessor_script_sha256=PREV_SHA,parent_manifest_sha256=PARENT,
                 original_metadata_range_budget_stop_preserved=True,source_identity=PIN,
                 source_archive_sha256=receipt['archive_sha256'],download_receipt_sha256=rsha,
                 archive_download_bytes=SIZE,archive_download_gets=1,
                 new_network_requests_during_scout=0,metadata_members_crc_verified=len(layout[1])+2,
                 full_zip_crc_verified=False,full_zip_sha256_computed=True,full_zip_downloaded=True,
                 zip_central_member_count=EXPECTED['archive_members'],zip_directory_digest=DIRECTORY,
                 official_registry_reported_images=4817,archive_image_members=EXPECTED['image_members'],
                 **result,source_license_certified=False,historical_independence_certified=False,
                 pretrained_model_exposure_certified=False,independent_human_gold=False,
                 source_data_selected=False,samples_locked=0,samples_assigned_to_splits=0,
                 images_decoded=0,model_calls=0,judge_calls=0,endpoint_inference_authorized=False,
                 evaluation_authorized=False,calibration_authorized=False,
                 large_sample_collection_authorized=False,prospective_evidence=False)
    pin=m.seal(root/OUT,{'protocol.json':enc(protocol(m)),'summary.json':enc(summary),
                         'source_license.txt':license_raw})
    print(json.dumps({**summary,'source_scout_manifest_sha256':pin},indent=2,ensure_ascii=False))

def export(root,pin,m):
    out=root/OUT;manifest=read_member(out/'manifest.json')
    need(sha(manifest)==pin,'Scout manifest pin mismatch')
    members=m.jload(manifest)
    need(set(members)=={'protocol.json','summary.json','source_license.txt'},'Scout members mismatch')
    raw={k:read_member(out/k) for k in members}
    need(all(sha(raw[k])==v for k,v in members.items()),'Scout member digest mismatch')
    s=m.jload(raw['summary.json'])
    need(raw['protocol.json']==enc(protocol(m)) and s.get('script_sha256')==own() and
         s.get('parent_manifest_sha256')==PARENT and s.get('source_identity')==PIN,
         'Scout protocol or source mismatch')
    raw['manifest.json']=manifest
    target=root/(str(OUT)+'_aggregate.zip')
    need(not target.exists() and not target.is_symlink(),'Refuse to overwrite aggregate')
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(raw.items()): z.writestr(k,v)
    with zipfile.ZipFile(target,'r') as z:
        need(z.testzip() is None and set(z.namelist())==set(raw) and
             all(z.read(k)==v for k,v in raw.items()),'Aggregate verification failed')
    print(json.dumps(dict(status='step52b0a_ai2d_local_archive_aggregate_export_complete',
                          path=str(target.relative_to(root)),archive_sha256=file_sha(target),
                          source_scout_manifest_sha256=pin,model_calls=0),indent=2))

def self_test(m):
    # Test response gates BEFORE reading untrusted body; no network activity.
    dummy=b'fictional synthetic bytes for local transfer test'
    testpin={**PIN,'content_length':len(dummy)}
    class Fake:
        status=200
        def __init__(self,body,overrides=None):
            self.body=io.BytesIO(body);self.read_count=0
            self.headers={'ETag':ETAG,'x-amz-version-id':VERSION,'Last-Modified':MODIFIED,
                          'Content-Length':str(len(dummy)),**(overrides or {})}
        def geturl(self):return URL
        def read(self,k):self.read_count+=1;return self.body.read(k)
    with TemporaryDirectory() as t:
        q=Path(t)/'valid';got=receive(Fake(dummy),q,testpin)
        need(got==file_sha(q)==sha(dummy) and q.read_bytes()==dummy,'Synthetic byte/hash mismatch')
        for key,value in [('ETag','"changed"'),('x-amz-version-id','changed'),('Content-Length','999')]:
            r=Fake(dummy,{key:value})
            try:receive(r,Path(t)/'rejected',testpin)
            except Guard:need(r.read_count==0 and not (Path(t)/'rejected').exists(),'Unsafe response opened')
            else:raise Guard('Bad transport header accepted')
        try:receive(Fake(dummy[:-1]),Path(t)/'short',testpin)
        except Guard:pass
        else:raise Guard('Truncated body accepted')
    # Re-execute frozen code's self-test without mutating its rule or source.
    m.self_test()
    print(json.dumps(dict(status='step52b0a_ai2d_local_archive_self_test_passed',
                          predecessor_sha256_verified=True,predecessor_self_test_passed=True,
                          conditional_response_guards=True,wrong_content_length_rejected_before_body=True,
                          truncated_body_rejected=True,byte_sha256_exact=True,
                          protocol_sha256=sha(enc(protocol(m))),script_sha256=own(),
                          model_calls=0,network_requests=0),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['self-test','download','scout','export'])
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--cache-dir',type=Path,default=CACHE)
    p.add_argument('--authorize-full-archive-bytes',type=int)
    p.add_argument('--cascade-audit-manifest')
    p.add_argument('--source-scout-manifest')
    p.add_argument('--confirm-local-noncommercial-research',action='store_true')
    a=p.parse_args();m=predecessor();root=a.root.resolve();cache=a.cache_dir.expanduser().resolve()
    if a.action=='self-test':return self_test(m)
    need(a.confirm_local_noncommercial_research,'Explicit local noncommercial research confirmation required')
    if a.action=='export':return export(root,a.source_scout_manifest,m)
    need(a.cascade_audit_manifest==PARENT,'Exact Step52B.-1 parent manifest required')
    if a.action=='download':
        need(a.authorize_full_archive_bytes==SIZE,'Explicit exact whole-archive byte authorization required')
        return download(root,cache,m)
    need(a.authorize_full_archive_bytes is None,'Scout is offline; no download authorization needed')
    return scout(root,cache,m)

if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except Exception as e:
        # Do not print dataset question/option/key values in errors.
        msg=str(e) if isinstance(e,Guard) or type(e).__name__=='ScoutError' else type(e).__name__
        print('LOCAL ARCHIVE SCOUT STOPPED: '+msg+'; no automatic retry',file=sys.stderr);sys.exit(2)
