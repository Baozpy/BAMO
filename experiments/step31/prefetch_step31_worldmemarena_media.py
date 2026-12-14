#!/usr/bin/env python3
"""Transport-only concurrent prefetch for the frozen Step31A.3 plan.
No QA, model calls, cohort selection, or audit-result writes.
Stop the serial audit before running this program.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import time

AUDIT_SHA = 'aac1ec236ce99645cb8a960dddd41393126aecd334173dc6b6ee29451c4d0323'
PLAN_SHA = '8511eb5e667711eb48ac21c0b6e5ed2335f4ce50f744becd6d88a4aa20cb897f'
REPO = 'LCZZZZ/WorldMemArena'
REV = 'e2148757921fc7e2d66d8ed899823b763227c341'
TOTAL = 9875989838
COUNT = 15595
RESERVE = TOTAL + 1024**3  # original audit's conservative restart guard


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False), flush=True)


def partition(files, snapshot):
    present, pending = [], []
    for f in files:
        p = snapshot / f['path']
        if p.is_file():
            require(p.stat().st_size == f['bytes'], 'Cached size mismatch: ' + f['path'])
            present.append(f)
        else:
            pending.append(f)
    return present, pending


def fetch_one(f, fetch):
    p = Path(fetch(f['path']))
    require(p.is_file() and p.stat().st_size == f['bytes'], 'Downloaded size mismatch: ' + f['path'])
    # The original audit verifies the raw LFS SHA256 and decodes every image.
    return f['bytes']


def run_pool(pending, fetch, workers, report):
    count, size = 0, 0
    items = iter(pending)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        def submit():
            f = next(items, None)
            if f is not None:
                jobs[pool.submit(fetch_one, f, fetch)] = f
        for _ in range(workers):
            submit()
        try:
            while jobs:
                done, _ = cf.wait(jobs, return_when=cf.FIRST_COMPLETED)
                for future in done:
                    f = jobs.pop(future)
                    try:
                        n = future.result()
                    except Exception as exc:
                        raise RuntimeError(f"Prefetch failed at {f['path']}: {type(exc).__name__}: {exc}") from exc
                    count += 1
                    size += n
                    report(count, size)
                for _ in done:
                    submit()
        except BaseException:
            for future in jobs:
                future.cancel()
            raise
    return count, size


def self_test():
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td)
        files = [{'path': f'agent/{i}.png', 'bytes': i+1} for i in range(8)]
        (snap/'agent').mkdir()
        (snap/files[0]['path']).write_bytes(b'x')
        present, pending = partition(files, snap)
        require(len(present)==1 and len(pending)==7, 'Cache partition test failed')
        lookup = {f['path']: f['bytes'] for f in files}
        def fetch(path):
            p = snap/path
            p.write_bytes(b'x'*lookup[path])
            return p
        count, size = run_pool(pending, fetch, 3, lambda *_: None)
        require(count==7 and size==35, 'Parallel accounting failed')
        require(len(partition(files,snap)[0])==8,'Final coverage failed')
        (snap/files[0]['path']).write_bytes(b'wrong size')
        try:
            partition(files, snap)
        except ValueError:
            pass
        else:
            raise AssertionError('Bad cache accepted')
        try:
            run_pool([files[1]], lambda _: snap/files[0]['path'], 2, lambda *_:None)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Bad download accepted')
    return {'status':'worldmemarena_prefetch_self_test_passed','cached_skip':True,'parallel_accounting':True,'coverage_guard':True,'size_mismatch_rejected':True,'download_failure_rejected':True,'model_calls':0}


def load_plan(root):
    p = root/'experiments/step31/audit_step31_worldmemarena_media.py'
    require(digest(p)==AUDIT_SHA,'Original audit script SHA256 mismatch')
    spec=importlib.util.spec_from_file_location('worldmem_media_pinned',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    require(mod.REPO==REPO and mod.REV==REV,'Source mismatch')
    old, parents, rows, comps, refs, prefix = mod.inputs(root)
    require(not (root/mod.OUT).exists(), 'Media audit output already exists; preserve and inspect it')
    plan=root/mod.PLAN
    old.verify_dir(plan,PLAN_SHA)
    summary=old.read(plan/'summary.json')
    files=old.read(plan/'media_files_private.json')
    require(summary['status']=='worldmemarena_media_plan_ready' and summary['revision']==REV and summary['repo']==REPO and summary['script_sha256']==AUDIT_SHA and summary['inventory_manifest_sha256']==mod.INV_PIN and summary['hash_rule']==mod.HASH_RULE,'Plan receipt mismatch')
    require(len(files)==COUNT and [f['path'] for f in files]==list(refs),'Plan coverage mismatch')
    require(all(mod.safe(f['path'])==f['path'] and isinstance(f['bytes'],int) and f['bytes']>0 and isinstance(f['lfs_sha256'],str) and len(f['lfs_sha256'])==64 for f in files),'Bad file metadata')
    require(sum(f['bytes'] for f in files)==TOTAL==summary['total_source_bytes'],'Source byte total mismatch')
    return files


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['self-test','status','prefetch'])
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    require(1<=args.workers<=8,'Workers must be between 1 and 8')
    if args.action=='self-test':
        emit(self_test());return
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE
    files=load_plan(args.root.resolve())
    cache=Path(HF_HUB_CACHE).expanduser().resolve();cache.mkdir(parents=True,exist_ok=True)
    snapshot=cache/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/REV
    present,pending=partition(files,snapshot)
    cached_bytes=sum(f['bytes'] for f in present)
    remaining=TOTAL-cached_bytes
    free=shutil.disk_usage(cache).free
    # Keep the original audit's guard satisfiable after prefetch. Xet overhead is extra.
    required=remaining+RESERVE
    emit(dict(status='worldmemarena_prefetch_preflight',cached_files=len(present),pending_files=len(pending),cached_bytes=cached_bytes,remaining_bytes=remaining,free_bytes=free,required_free_bytes=required,original_audit_restart_reserve_bytes=RESERVE,disk_check='PASS' if free>=required else 'FAIL',workers=args.workers,plan_manifest_sha256=PLAN_SHA,model_calls=0))
    if args.action=='status':return
    require(free>=required,'Insufficient disk space to preserve original audit restart guard; do not delete cached media')
    start=time.monotonic()
    def fetch(path):
        return hf_hub_download(REPO,path,repo_type='dataset',revision=REV,cache_dir=str(cache))
    def report(count,size):
        if count%50==0 or count==len(pending):
            print(json.dumps(dict(prefetched_this_run=count,cached_files=len(present)+count,total_files=COUNT,cached_bytes=cached_bytes+size,total_bytes=TOTAL,byte_progress_pct=round(100*(cached_bytes+size)/TOTAL,2),mean_new_file_MBps=round(size/max(time.monotonic()-start,1e-6)/1e6,3))),flush=True)
    n,b=run_pool(pending,fetch,args.workers,report)
    final,missing=partition(files,snapshot)
    require(not missing and len(final)==COUNT and sum(f['bytes'] for f in final)==TOTAL,'Incomplete cache after prefetch')
    free=shutil.disk_usage(cache).free
    emit(dict(status='worldmemarena_prefetch_complete' if free>=RESERVE else 'worldmemarena_prefetch_complete_audit_disk_guard_blocked',cached_files=COUNT,cached_bytes=TOTAL,new_files=n,new_bytes=b,free_bytes=free,original_audit_restart_reserve_bytes=RESERVE,original_audit_disk_check='PASS' if free>=RESERVE else 'FAIL',plan_manifest_sha256=PLAN_SHA,sha256_audit_pending=True,model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,cohort_selected=0))

if __name__=='__main__':main()
