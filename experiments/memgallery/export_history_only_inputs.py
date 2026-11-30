#!/usr/bin/env python3
"""Export the five fixed MemGallery train-development histories; no QA input."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

EPISODES = (
    'Architecture_Art_Culture_Exhibition_Technology::D8',
    'Baking_Dessert_Daily_Life_Skill::D13',
    'Education_Career_Research_Lifestyle::D12',
    'Nature_Economics_Programming_Student_Life::D6',
    'Python_Botany_AI_Student_Life::D3',
)
PROTOCOL = 'bamo-history-only-input-v1'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def normalize(path):
    check(isinstance(path, str) and path == path.strip(), 'Invalid image path')
    check(not any(c in path for c in '\\:%?#') and not any(ord(c)<32 or ord(c)==127 for c in path), 'Unsafe image path')
    parts = path.split('/')
    check(parts[:2] == ['data', 'image'] and len(parts)>=4 and all(p not in ('', '.', '..') for p in parts), 'Unexpected image path: '+path)
    return PurePosixPath(*parts).as_posix()


def asset_bytes(root, source, archive):
    root = root.resolve()
    p = (root / source).resolve()
    check(p.is_relative_to(root), 'Image escapes data root')
    if p.is_file():
        return p.read_bytes(), 'local_raw'
    # Only exact dataset-relative members; never infer a low-resolution representation.
    if archive is not None and source in archive.namelist():
        return archive.read(source), 'exact_zip_member'
    return None, 'missing'


def export(observations, data, out, image_zip=None, episodes=EPISODES):
    check(not out.exists(), f'Output already exists: {out}')
    raw = observations.read_bytes()
    obs = json.loads(raw)
    check(isinstance(obs, list), 'Expected list of observations')
    by_id = {o['episode_id']: o for o in obs}
    check(len(by_id)==len(obs), 'Duplicate episode IDs')
    check(set(episodes)<=set(by_id), 'Missing fixed development episodes')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'bundle'; stage.mkdir(); (stage/'images').mkdir()
        index, histories, missing = [], [], []
        archive = zipfile.ZipFile(image_zip) if image_zip else None
        try:
            if archive:
                check(len(set(archive.namelist()))==len(archive.namelist()), 'Duplicate ZIP members')
            for k, eid in enumerate(episodes,1):
                o=by_id[eid]; scenario, sid=eid.split('::')
                check(o['scenario']==scenario and o['session_id']==sid, 'Episode metadata mismatch')
                alias=f'ep{k:02d}'; index.append({'episode_id':eid,'episode_alias':alias,'split':'train'})
                hist=o['history']; mem=o['memories']; check(hist, 'Empty history')
                rounds=[r['round'] for r in hist]; check(len(set(rounds))==len(rounds),'Duplicate rounds')
                rmap={rid:f'r{i:03d}' for i,rid in enumerate(rounds,1)}
                mids=[m['image_id'] for m in mem]; check(len(set(mids))==len(mids),'Duplicate images')
                imap={mid:f'i{i:03d}' for i,mid in enumerate(mids,1)}
                occurrences={mid:[] for mid in mids}; clean=[]
                for r in hist:
                    ids=r['image_ids']; check(isinstance(ids,list) and len(ids)==len(set(ids)) and set(ids)<=set(mids),'Invalid image IDs')
                    check(all(isinstance(r[field],str) for field in ('user','assistant')), 'Invalid history text')
                    for mid in ids: occurrences[mid].append(r['round'])
                    clean.append({'round_id':rmap[r['round']], 'user':r['user'],'assistant':r['assistant'],'image_ids':[imap[mid] for mid in ids]})
                images=[]
                for m in mem:
                    mid=m['image_id']; source=normalize(m['path']); refs=occurrences[mid]
                    check(refs and refs==m['rounds'] and refs[0]==m['first_round'],'Image occurrence mismatch')
                    payload, origin=asset_bytes(data,source,archive)
                    entry={'image_id':imap[mid],'round_ids':[rmap[r] for r in refs], 'asset':None,'sha256':None,'bytes':0}
                    if payload is not None:
                        # Validate actual raster data; preserve original bytes for generation provenance.
                        from PIL import Image
                        import io
                        with Image.open(io.BytesIO(payload)) as im:
                            fmt=im.format; im.verify()
                        check(fmt in ('JPEG','PNG','WEBP'), f'Unsupported raster format: {fmt}')
                        ext={'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt]
                        dest=f'images/{alias}_{imap[mid]}.{ext}'
                        (stage/dest).write_bytes(payload)
                        entry.update(asset=dest, sha256=sha(payload), bytes=len(payload))
                    else:
                        missing.append({'episode_alias':alias,'image_id':imap[mid],'source_path':source})
                    images.append(entry)
                histories.append({'episode_alias':alias,'rounds':clean,'images':images})
                print(f'{alias} | rounds={len(clean)} images={len(images)} available={sum(x["asset"] is not None for x in images)}',flush=True)
            dump(stage/'histories.json',histories)
            dump(stage/'episode_index.json',index)
            dump(stage/'missing_images.json',missing)
            dump(stage/'config.json',{'protocol':PROTOCOL,'split':'train','episode_count':len(histories),'observations_sha256':sha(raw),'histories_sha256':sha((stage/'histories.json').read_bytes()),'missing_image_count':len(missing),'image_zip_used':image_zip is not None,'source_scope':'within selected session only; no profile, caption, QA, reward or decision records exported','cohort':'fixed prior benchmark development episodes, not an independent sample'})
            stage.rename(out)
        finally:
            if archive: archive.close()
    print(f'Saved: {out}; missing images={len(missing)}; no model calls')


def self_test():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); obs=root/'observations.json'; out=root/'bundle'
        e={'episode_id':'S::D1','scenario':'S','session_id':'D1','history':[{'round':'R1','user':'A fact','assistant':'Reply','image_ids':['I']}], 'memories':[{'image_id':'I','path':'data/image/S/a.jpg','first_round':'R1','rounds':['R1']}], 'question':'DO_NOT_EXPORT'}
        dump(obs,[e]); export(obs,root,out,episodes=('S::D1',))
        h=(out/'histories.json').read_text(); assert 'DO_NOT_EXPORT' not in h and 'S::D1' not in h
        assert json.loads(h)[0]['images'][0]['asset'] is None
        try: normalize('data/image/../x.jpg')
        except ValueError: pass
        else: raise AssertionError('Traversal accepted')
        try: export(obs,root,out,episodes=('S::D1',))
        except ValueError: pass
        else: raise AssertionError('Overwrite accepted')
    print('History exporter self-tests passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations',type=Path,default=Path('results/memgallery/prepared/train/observations.json'))
    p.add_argument('--data',type=Path,default=Path('data/memgallery'))
    p.add_argument('--image-zip',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if not a.output: p.error('--output required')
    export(a.observations,a.data,a.output,a.image_zip)

if __name__=='__main__': main()
