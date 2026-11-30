"""Plan a train-only expansion and export image review previews plus exact L bytes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
from collections import Counter
from PIL import Image, ImageOps, __version__ as pillow_version

REPO='Ethan-Bei/Mem-Gallery'
REVISION='af912daba984e896e253016b7c7e334ef92c2a6f'
PLAN_SHA='f17eb0eb2cc5efab65f9db41fbefbc3682a36222c2eb31e2b601c3fda8e46603'
ALLOWED={'provisional_text_scope','pending_image_review'}


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(b): return hashlib.sha256(b).hexdigest()


def canonical(x): return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def safe_path(p):
    require(isinstance(p,str) and not any(c in p for c in '\\:%?#') and not any(ord(c)<32 or ord(c)==127 for c in p),'Unsafe path characters')
    parts=p.split('/')
    require(len(parts)==4 and parts[:2]==['data','image'] and all(s not in ('','.','..') for s in parts),'Unsafe path')
    require(PurePosixPath(p).suffix.lower() in {'.jpg','.jpeg','.png','.webp'},'Unsupported image format')
    return p


def plan(prepared,audit):
    pb=(audit/'pilot_plan.json').read_bytes(); require(sha(pb)==PLAN_SHA,'Pilot plan hash mismatch')
    old=json.loads(pb); require(old['repo']==REPO and old['revision']==REVISION,'Source mismatch')
    for name,digest in old['prepared_hashes'].items(): require(sha((prepared/name).read_bytes())==digest,f'Prepared hash mismatch: {name}')
    require(json.loads((prepared/'config.json').read_bytes())['split']=='train','Not training data')
    rb=(audit/'scope_review_audited.csv').read_bytes(); require(sha(rb)==old['review_sha256'],'Scope review changed')
    reviews=list(csv.DictReader(io.StringIO(rb.decode()))); byq={r['query_id']:r for r in reviews}
    obs=json.loads((prepared/'observations.json').read_bytes()); queries=json.loads((prepared/'evaluation_queries.json').read_bytes())
    require(len(obs)==12 and len(queries)==len(reviews)==len(byq)==68,'Unexpected inventory')
    require({q['query_id'] for q in queries}==set(byq),'Review coverage mismatch')
    episodes=[]; excluded=[]; images=[]; qids=[]; pending=[]
    for o in sorted(obs,key=lambda o:o['episode_id']):
        e=o['episode_id']
        if e in old['episode_ids']: continue
        qs=[q for q in queries if q['episode_id']==e]; require(all(byq[q['query_id']]['episode_id']==e for q in qs),'Episode mismatch')
        kept=[q for q in qs if byq[q['query_id']]['scope_status'] in ALLOWED]
        if len(kept)<4:
            excluded.append(dict(episode_id=e,candidate_queries=len(kept),reason='Fewer than four remaining candidate queries after scope review'));continue
        pp=[q['query_id'] for q in kept if byq[q['query_id']]['scope_status']=='pending_image_review']
        ids=[q['query_id'] for q in kept]; qids.extend(ids); pending.extend(pp)
        n=len(o['memories']); require(3<=n<=5,'Unexpected image count')
        t=len(o['history']); recent=o['history'][-((t+1)//2):]
        bytecount=lambda rr:sum(len(r['user'].encode())+len(r['assistant'].encode()) for r in rr)
        episodes.append(dict(episode_id=e,scenario=o['scenario'],images=n,queries=len(ids),pending_image_queries=len(pp),recent_text_bytes=bytecount(recent),full_text_bytes=bytecount(o['history']),query_ids=ids))
        for m in o['memories']:
            path=safe_path(m['path']); require(path.split('/')[2]==o['scenario'],'Image/scenario mismatch')
            images.append(dict(episode_id=e,image_id=m['image_id'],source_path=path))
    require(len(episodes)==6 and len(qids)==34 and len(pending)==9 and len(images)==26 and len(excluded)==3,'Unexpected expansion counts')
    require(len({r['source_path'] for r in images})==len(images),'Duplicate image path')
    return dict(protocol='memgallery-train-expansion-v1',repo=REPO,revision=REVISION,split='train',pilot_plan_sha256=PLAN_SHA,prepared_hashes=old['prepared_hashes'],review_sha256=old['review_sha256'],selection='All non-pilot sessions with at least four provisional or pending image questions; no model rewards used.',episodes=episodes,excluded=excluded,query_ids=qids,pending_image_query_ids=pending,images=images,endpoint_calls_upper_bound=4*len(qids),status='Image scope review pending; no inference authorized')


def encode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB'); original=rgb.size
        low=rgb.copy();low.thumbnail((128,128),Image.Resampling.LANCZOS)
        preview=rgb.copy();preview.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        b=io.BytesIO();low.save(b,format='JPEG',quality=90)
        p=io.BytesIO();preview.save(p,format='JPEG',quality=90)
        return b.getvalue(),p.getvalue(),original,low.size,preview.size


def export(data,output,p,download):
    require(not output.exists(),f'Output already exists: {output}')
    output.parent.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True); records=[]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest=Path(tmp)/'bundle.zip'
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for i,r in enumerate(p['images'],1):
                rel=safe_path(r['source_path']); local=data/rel
                require(local.resolve().is_relative_to(data.resolve()),'Path escapes data root')
                if download:
                    from huggingface_hub import hf_hub_download
                    d=Path(hf_hub_download(repo_id=REPO,repo_type='dataset',revision=REVISION,filename=rel,local_dir=str(data)))
                    require(d.resolve()==local.resolve(),'Unexpected download path')
                require(local.is_file() and local.resolve().is_relative_to(data.resolve()),f'Missing/unsafe {local}')
                raw=local.read_bytes();low,preview,size,ls,ps=encode(raw)
                suffix=PurePosixPath(rel.removeprefix('data/image/')).with_suffix('.jpg').as_posix()
                ln='L/'+suffix;pn='preview/'+suffix
                require(ln not in z.namelist() and pn not in z.namelist(),'Duplicate archive entry')
                z.writestr(ln,low);z.writestr(pn,preview)
                records.append(dict(**r,original_sha256=sha(raw),original_bytes=len(raw),original_size=size,low_archive_path=ln,low_sha256=sha(low),low_bytes=len(low),low_size=ls,preview_archive_path=pn,preview_sha256=sha(preview),preview_bytes=len(preview),preview_size=ps))
                print(f'{i}/{len(p["images"])} {r["episode_id"]} {r["image_id"]} L={ls[0]}x{ls[1]} bytes={len(low)}',flush=True)
            z.writestr('expansion_plan.json',canonical(p))
            z.writestr('manifest.json',canonical(dict(protocol=p['protocol'],repo=REPO,revision=REVISION,plan_sha256=sha(canonical(p)),pillow_version=pillow_version,source='pinned HF download' if download else 'local-only (not remote verified)',encoding='EXIF transpose RGB; L max128 LANCZOS JPEG90; preview max1024 LANCZOS JPEG90',images=records)))
        with zipfile.ZipFile(dest) as z:
            require(z.testzip() is None and len(z.namelist())==2*len(records)+2,'Archive integrity error')
            for r in records:
                for kind in ('low','preview'): require(sha(z.read(r[kind+'_archive_path']))==r[kind+'_sha256'],'Image hash mismatch')
        require(not output.exists(),'Output appeared during export');dest.replace(output)
    print(f'Saved: {output}; {len(records)} low images and review previews; no inference.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared',type=Path,default=Path('results/memgallery/prepared/train'))
    ap.add_argument('--audit',type=Path,default=Path('results/memgallery/scope_audit/train'))
    ap.add_argument('--data',type=Path,default=Path('data/memgallery'))
    ap.add_argument('--output',type=Path,default=Path.home()/'Downloads/bamo_memgallery_expansion_images.zip')
    ap.add_argument('--plan',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--local-only',action='store_true')
    a=ap.parse_args();p=plan(a.prepared,a.audit)
    if a.self_test:
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'data'
            for r in p['images']:
                dest=root/r['source_path'];dest.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(256,128),'blue').save(dest)
            export(root,Path(d)/'mock.zip',p,False)
            with zipfile.ZipFile(Path(d)/'mock.zip') as z: assert len(z.namelist())==54
        try: safe_path('data/image/../a.jpg')
        except ValueError: pass
        else: raise AssertionError('Unsafe path accepted')
        print('Self-test passed: real locked plan, 26 mock image exports, path safety, manifest hashes.');return
    if a.plan:
        print(json.dumps({k:p[k] for k in ('episodes','excluded','endpoint_calls_upper_bound')},indent=2)); print('6 sessions; 34 candidate queries (9 pending visual review); 26 images; no inference.');return
    export(a.data,a.output,p,not a.local_only)

if __name__=='__main__':main()
