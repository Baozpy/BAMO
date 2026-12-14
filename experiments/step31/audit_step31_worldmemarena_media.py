#!/usr/bin/env python3
"""Step31A.3: pinned media scope planning and exact-content component audit.
No QA or history text reads, no prior-exposure claim, no model calls/selection.
Run plan first; audit requires explicit source-byte cap. All parents included.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, json, re, shutil, struct, warnings
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps, __version__ as PILLOW_VERSION

REPO = 'LCZZZZ/WorldMemArena'
REV = 'e2148757921fc7e2d66d8ed899823b763227c341'
INV = Path('results/step31/worldmemarena_inventory_v2')
INV_PIN = 'e0f7c802f5ba6f112a76aee5e6a182864955e49c512b3e9a18e2fac8d00398e9'
COMPAT = Path('results/step31/worldmemarena_schema_compatibility_v1')
COMPAT_PIN = '90249c916cab64ff50225a7a6e8f398073d0d6f52d524c74a40c2f2fa0ccc14f'
SOURCE_PIN = '3487a950c73922fa12d1d8739e1d08ad5b5d8d204a330768f80de47f3297c18c'
DIAG_PIN = 'd0747bff1f8de546c336cb69752af4d8e6fae3f20db525699a70a0df2822ffc9'
ORIG = '0d96ef9ddb5b055bec7f54de862041b8fcb820e7f88170f6b20bef1f37a70d72'
V2 = '24f20889408b4e749842c6ce4f5510ee2d91d212aab6ba69bc5d143b40d4ddbf'
PLAN = Path('results/step31/worldmemarena_media_plan_v1')
OUT = Path('results/step31/worldmemarena_media_audit_v1')
HASH_RULE = 'SHA256(raw file bytes); SHA256(b"RGBv1\\0" + uint64be(width) + uint64be(height) + EXIF-transposed RGB row-major bytes), single-frame only'
ZERO = dict(model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0)


def require(ok, msg):
    if not ok: raise ValueError(msg)


def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def emit(x): print(json.dumps(x,indent=2,ensure_ascii=False),flush=True)


def safe(s):
    require(isinstance(s,str) and bool(s) and '\\' not in s and '\x00' not in s, 'Bad media path')
    p=PurePosixPath(s)
    require(not p.is_absolute() and '..' not in p.parts and str(p)==s and p.parts[0] in ('agent','lifelong') and p.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp','.gif'}, 'Unsafe or unsupported media path: '+s)
    return s


def fingerprint(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as im:
            require(getattr(im,'n_frames',1)==1,'Multi-frame media requires explicit protocol review')
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            w,h=rgb.size
            return dict(raw_sha256=sha(raw),rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',w,h)+rgb.tobytes()),width=w,height=h)


def scope(parents, rows, components):
    ids={p['sample_id']:p for p in parents}
    require(len(ids)==len(parents),'Duplicate parent IDs')
    covered=[]; good={}
    for r in rows:
        sid=r['sample_id'];require(sid in ids,'Unknown checkpoint parent')
        if r['eligible']:
            require(r['exact_prefix'] and r['structural_eligible'] and bool(r['visual_question_indices']),'Bad checkpoint eligibility')
            require(set(r['image_paths'])<=set(ids[sid]['image_paths']),'Checkpoint images outside parent')
            good.setdefault(sid,[]).append(r['checkpoint_id'])
    for sid,p in ids.items():
        require(sorted(p['eligible_checkpoint_ids'])==sorted(good.get(sid,[])),'Parent eligibility mismatch')
    for c in components:
        m=c['member_ids'];require(len(m)==len(set(m)) and set(m)<=set(ids),'Bad component members')
        require(c['component_id']==sha(canon(sorted(m))),'Component ID mismatch')
        require(sorted(c['eligible_parent_ids'])==sorted(set(m)&set(good)),'Component eligibility mismatch')
        covered.extend(m)
    require(len(covered)==len(set(covered))==len(ids) and set(covered)==set(ids),'Incomplete partition')
    refs=collections.defaultdict(set)
    for p in parents:
        for path in p['image_paths']: refs[safe(path)].add(p['sample_id'])
    eligible_prefix_paths=sorted({safe(x) for r in rows if r['eligible'] for x in r['image_paths']})
    return {p:sorted(v) for p,v in sorted(refs.items())},eligible_prefix_paths


def merge(parents, components, refs, hashes):
    ids={p['sample_id']:p for p in parents}; uf={s:s for s in ids}
    def find(s):
        while uf[s]!=s:
            uf[s]=uf[uf[s]];s=uf[s]
        return s
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: uf[max(a,b)]=min(a,b)
    for c in components:
        for s in c['member_ids'][1:]: union(c['member_ids'][0],s)
    require(set(hashes)==set(refs),'Incomplete media hash coverage')
    shared={k:collections.defaultdict(set) for k in ('raw_sha256','rgb_sha256')}
    for path, members in refs.items():
        for k, table in shared.items():
            h=hashes[path][k];require(bool(re.fullmatch('[a-f0-9]{64}',h)),'Invalid hash')
            table[h].update(members)
    for table in shared.values():
        for members in table.values():
            m=sorted(members)
            for s in m[1:]:union(m[0],s)
    groups=collections.defaultdict(list)
    for s in sorted(ids):groups[find(s)].append(s)
    oldid={s:c['component_id'] for c in components for s in c['member_ids']}
    out=[]
    for m in groups.values():
        out.append(dict(component_id=sha(canon(m)),member_ids=m,eligible_parent_ids=[s for s in m if ids[s]['eligible_checkpoint_ids']],metadata_component_ids=sorted({oldid[s] for s in m})))
    return sorted(out,key=lambda c:c['component_id']), {k:sum(len(v)>1 for v in table.values()) for k,table in shared.items()}


def self_test():
    def img(fmt,color):
        b=io.BytesIO();Image.new('RGB',(3,2),color).save(b,format=fmt);return b.getvalue()
    a=img('PNG','red');b=img('BMP','red');c=img('PNG','blue')
    fa,fb,fc=map(fingerprint,(a,b,c))
    require(fa['raw_sha256']!=fb['raw_sha256'] and fa['rgb_sha256']==fb['rgb_sha256'],'RGB re-encoding check failed')
    require(fa['rgb_sha256']!=fc['rgb_sha256'] and fa==fingerprint(a),'Hash discrimination failed')
    try: fingerprint(b'not an image')
    except (OSError,ValueError):pass
    else: raise AssertionError('Corrupt image accepted')
    for p in ['../bad.png','agent/../bad.png','/agent/a.png','agent/a.txt']:
        try:safe(p)
        except ValueError:pass
        else:raise AssertionError('Unsafe path accepted')
    # A and C eligible, B ineligible. A--B via equal pixels, B--C via raw hash.
    paths=['agent/gui/a.png','agent/gui/b.bmp','agent/gui/b2.png','agent/gui/c.png','agent/gui/d.png']
    parents=[dict(sample_id=s,eligible_checkpoint_ids=['q'] if s!='B' else [],image_paths=ps) for s,ps in [('A',[paths[0]]),('B',paths[1:3]),('C',[paths[3]]),('D',[paths[4]])]]
    comps=[dict(component_id=sha(canon([p['sample_id']])),member_ids=[p['sample_id']],eligible_parent_ids=[p['sample_id']] if p['eligible_checkpoint_ids'] else []) for p in parents]
    rows=[dict(sample_id=p['sample_id'],checkpoint_id='q',eligible=True,structural_eligible=True,exact_prefix=True,visual_question_indices=[0],image_paths=p['image_paths']) for p in parents if p['eligible_checkpoint_ids']]
    refs,_=scope(parents,rows,comps)
    hs=dict(zip(paths,[fa,fb,fc,fc,fingerprint(img('PNG','green'))]))
    merged,stats=merge(parents,comps,refs,hs)
    require(len(merged)==2 and any(x['member_ids']==['A','B','C'] for x in merged),'Ineligible bridge lost')
    require(stats=={'raw_sha256':1,'rgb_sha256':2},'Duplicate hash count failed')
    try:merge(parents,comps,refs,{k:v for k,v in hs.items() if k!=paths[1]})
    except ValueError:pass
    else:raise AssertionError('Incomplete media audit accepted')
    return dict(status='worldmemarena_media_self_test_passed',raw_rgb_distinguished=True,ineligible_bridge_verified=True,invalid_media_rejected=True,path_guard=True,complete_coverage_guard=True,**ZERO)


def inputs(root):
    op=root/'experiments/step31/prepare_step31_worldmemarena_inventory.py'
    vp=root/'experiments/step31/prepare_step31_worldmemarena_inventory_v2.py'
    require(digest(op)==ORIG and digest(vp)==V2,'Inventory code pin mismatch')
    spec=importlib.util.spec_from_file_location('worldmem_original_media',op);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    old.verify_previous(root);old.verify_dir(root/old.AMEND,SOURCE_PIN)
    old.verify_dir(root/'results/step31/worldmemarena_schema_diagnostic_v1',DIAG_PIN)
    old.verify_dir(root/COMPAT,COMPAT_PIN);old.verify_dir(root/INV,INV_PIN)
    s=old.read(root/INV/'summary.json')
    for k,v in dict(status='worldmemarena_metadata_ready_for_media_audit',revision=REV,source_samples=461,checkpoints=2285,visual_eligible_checkpoints=85,visual_eligible_parents=55,visual_eligible_question_indices=332,metadata_components=254,metadata_components_with_eligible_records=55,compatibility_manifest_sha256=COMPAT_PIN,script_sha256=V2,**ZERO).items():require(s.get(k)==v,'Inventory receipt mismatch: '+k)
    parents,rows,comps=[old.read(root/INV/f) for f in ('parents_private.json','checkpoints_private.json','components_private.json')]
    require((len(parents),len(rows),len(comps))==(461,2285,254),'Inventory row count mismatch')
    refs,prefix=scope(parents,rows,comps)
    require(sum(bool(c['eligible_parent_ids']) for c in comps)==55,'Eligible component count mismatch')
    return old,parents,rows,comps,refs,prefix


def plan(root,old,parents,refs,prefix):
    from huggingface_hub import HfApi
    require(not (root/PLAN).exists(),'Preserve existing media plan')
    api=HfApi(); paths=list(refs);info={}
    # Request metadata only for paths already locked in the inventory.
    for i in range(0,len(paths),100):
        batch=paths[i:i+100]
        for f in api.get_paths_info(REPO,batch,repo_type='dataset',revision=REV):
            require(f.path in batch and f.path not in info and isinstance(getattr(f,'size',None),int) and f.size>0,'Unexpected repo path or size')
            lfs=getattr(f,'lfs',None);h=getattr(lfs,'sha256',None) if lfs else None
            require(h is None or bool(re.fullmatch('[a-f0-9]{64}',h)),'Bad LFS SHA256')
            info[f.path]=dict(path=f.path,bytes=f.size,lfs_sha256=h)
        if (i//100+1)%10==0:print(json.dumps(dict(metadata_paths_checked=min(i+100,len(paths)),total=len(paths))),flush=True)
    missing=sorted(set(paths)-set(info)); files=[info[p] for p in sorted(info)]
    s=dict(status='worldmemarena_media_plan_ready' if not missing else 'worldmemarena_media_plan_missing_paths',repo=REPO,revision=REV,inventory_manifest_sha256=INV_PIN,script_sha256=digest(__file__),source_parents=len(parents),all_referenced_paths=len(paths),eligible_prefix_paths=len(prefix),bridge_and_other_paths=len(paths)-len(prefix),remote_paths_resolved=len(files),missing_paths=len(missing),total_source_bytes=sum(x['bytes'] for x in files),max_single_file_bytes=max((x['bytes'] for x in files),default=0),lfs_sha256_available=sum(x['lfs_sha256'] is not None for x in files),media_downloaded=0,hash_rule=HASH_RULE,**ZERO)
    h=old.write_dir(root/PLAN,{'summary.json':s,'media_files_private.json':files,'missing_paths_private.json':missing});return dict(s,plan_manifest_sha256=h)


def audit(root,old,parents,rows,comps,refs,prefix,cap,plan_pin):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE
    require(not (root/OUT).exists(),'Preserve existing media audit')
    require(cap is not None and cap>0 and plan_pin is not None,'Explicit --max-source-bytes and --plan-manifest required')
    mh=old.verify_dir(root/PLAN,plan_pin);ps=old.read(root/PLAN/'summary.json');files=old.read(root/PLAN/'media_files_private.json')
    require(ps['status']=='worldmemarena_media_plan_ready' and ps['revision']==REV and ps['inventory_manifest_sha256']==INV_PIN and ps['script_sha256']==digest(__file__) and ps['hash_rule']==HASH_RULE,'Media plan mismatch')
    require(len(files)==len(refs) and [x['path'] for x in files]==list(refs),'Media plan coverage mismatch')
    total=sum(x['bytes'] for x in files);require(total==ps['total_source_bytes'] and total<=cap,'Source byte ceiling exceeded')
    cache=Path(HF_HUB_CACHE).expanduser();cache.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(cache).free>=total+1024**3,'Insufficient disk space (conservative full-source bound + 1 GiB)')
    hashes={};failures=[];consumed=0
    for i,f in enumerate(files):
        path=safe(f['path'])
        try:
            p=Path(hf_hub_download(REPO,path,repo_type='dataset',revision=REV));require(p.stat().st_size==f['bytes'],'Size mismatch')
            raw=p.read_bytes();h=fingerprint(raw)
            require(f['lfs_sha256'] is None or h['raw_sha256']==f['lfs_sha256'],'LFS hash mismatch')
            hashes[path]=dict(h,bytes=len(raw));consumed+=len(raw)
        except Exception as exc:
            # Fail closed. Keep prior cached files for a later explicitly reviewed attempt.
            failures.append(dict(path=path,error_type=type(exc).__name__));break
        if (i+1)%100==0:print(json.dumps(dict(media_hashed=i+1,total=len(files),source_bytes_hashed=consumed)),flush=True)
    s=dict(repo=REPO,revision=REV,inventory_manifest_sha256=INV_PIN,plan_manifest_sha256=mh,script_sha256=digest(__file__),source_parents=len(parents),media_paths_expected=len(files),media_paths_hashed=len(hashes),source_bytes_hashed=consumed,source_byte_ceiling=cap,hash_rule=HASH_RULE,pillow_version=PILLOW_VERSION,prior_exposure_audited=False,context_fit_audited=False,**ZERO)
    if failures:
        s.update(status='worldmemarena_media_audit_blocked',failed_paths=len(failures),media_gate_passed=False)
        h=old.write_dir(root/OUT,{'summary.json':s,'media_hashes_private.json':hashes,'failures_private.json':failures});return dict(s,media_manifest_sha256=h)
    merged,shared=merge(parents,comps,refs,hashes);n=sum(bool(c['eligible_parent_ids']) for c in merged)
    require(n<=55 and len(merged)<=254,'Component monotonicity violated')
    # Diagnostic only: a path-based checkpoint may contain fewer unique RGB images.
    hist=collections.Counter();flagged=[]
    for r in rows:
        if r['eligible']:
            q=len({hashes[x]['rgb_sha256'] for x in r['image_paths']});hist[str(q)]+=1
            if q!=r['unique_images']:flagged.append(dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],distinct_paths=r['unique_images'],distinct_rgb=q))
    s.update(status='worldmemarena_media_components_ready_prior_exposure_pending' if n>=30 else 'insufficient_media_components',media_gate_passed=n>=30,metadata_components=254,eligible_metadata_components=55,media_components=len(merged),eligible_media_components=n,eligible_component_loss=55-n,largest_media_component=max(len(c['member_ids']) for c in merged),cross_parent_duplicate_hash_groups=shared,unique_raw_hashes=len({v['raw_sha256'] for v in hashes.values()}),unique_rgb_hashes=len({v['rgb_sha256'] for v in hashes.values()}),eligible_checkpoint_rgb_count_histogram=dict(hist),eligible_checkpoints_with_path_rgb_count_mismatch=len(flagged),scope='Exact-content grouping only; no previous exposure, semantic similarity, context fit or statistical independence certification. Candidate eligibility not silently redefined.')
    h=old.write_dir(root/OUT,{'summary.json':s,'media_hashes_private.json':hashes,'components_private.json':merged,'checkpoint_rgb_diagnostic_private.json':flagged});return dict(s,media_manifest_sha256=h)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','plan','audit']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--max-source-bytes',type=int);p.add_argument('--plan-manifest');a=p.parse_args()
    t=self_test()
    if a.action=='self-test':emit(t);return
    root=a.root.resolve();old,parents,rows,comps,refs,prefix=inputs(root)
    emit(plan(root,old,parents,refs,prefix) if a.action=='plan' else audit(root,old,parents,rows,comps,refs,prefix,a.max_source_bytes,a.plan_manifest))

if __name__=='__main__':main()
