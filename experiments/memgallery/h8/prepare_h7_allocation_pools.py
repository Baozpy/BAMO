#!/usr/bin/env python3
"""H7c: lock finite candidate pools from audited history-only archive. No model calls."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
from PIL import Image, ImageOps, __version__ as PIL_VERSION, features

PROTOCOL = 'bamo-h7-allocation-pools-v1'
PREFIX = 'results/memgallery/history_evaluation_probes_v1/'
ARCHIVE_SHA = 'ede6a707d55093844641fc4dd172f0c70ba18709434280c0bdfbf5043e6d7596'
LOCKED_SHA = 'e68622f786e7d7b4c0c5067707a1d0f9dc9b5c00113baff6d0a530fbd81b31f9'
REVIEW_SHA = '4bb42f2dfee61305a6488bcdd9e6c44d55d865165478cb662a5586ffe63851d9'
COHORT_SHA = '7f36e4f3ff0f618a96709b87139a397c679e015533d787ce22c817b1e8e1e5bd'
INPUT_LOCK_SHA = '7f540b668d7bf4bfd9fe0cb71b6270fca04d3b64b48eab1a6e826225e08b2692'
GEN_SUMMARY_SHA = '28d506240a190e174e1738e15d181678c494f5a5b8d712d137ee933337f71dee'
EXPECTED = {'ep01':(11,2,12),'ep02':(19,7,6),'ep03':(14,2,10),'ep04':(12,2,7),'ep05':(13,2,10),'ep06':(11,2,5)}
MODEL = 'qwen3.5:27b'
DIGEST = '7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
OPTIONS = dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512)
INSTRUCTION = ('Answer the evaluation question using the provided historical conversation and available images. '
               'Treat historical image IDs as fixed identifiers, not as proof that an image is available. '
               'Use historical text when sufficient. If evidence is insufficient, say so. Do not invent facts. '
               'Answer directly in at most 80 words. For a question asking which image, return the exact historical image ID or IDs only.')

def check(ok,msg):
    if not ok: raise ValueError(msg)

def sha(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads(p.read_bytes())
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')

def encode(raw):
    with Image.open(io.BytesIO(raw)) as original:
        rgb=ImageOps.exif_transpose(original).convert('RGB'); original_size=rgb.size
        rgb.thumbnail((128,128),Image.Resampling.LANCZOS)
        low=io.BytesIO(); rgb.save(low,format='JPEG',quality=90)
        return low.getvalue(),list(original_size),list(rgb.size)

def blocks(rounds):
    n=len(rounds); cut=n//2; mid=cut//2
    return (rounds[:mid],rounds[mid:cut],rounds[cut:])

def masks(m):
    zero='D'*m
    out=[(''.join(t),zero) for t in itertools.product('01',repeat=3)]
    for t in ('001','111'):
        out.extend((t,'D'*i+'L'+'D'*(m-i-1)) for i in range(m))
        out.append((t,'L'*m))
    check(len(out)==len(set(out))==8+2*m+2,'Duplicate masks')
    return out

def render(rounds,kept,available,question):
    keep={r['round_id'] for r in kept}; lines=[]
    for r in rounds:
        line='Round '+r['round_id']
        if r['round_id'] in keep: line+='\nUser: '+r['user']
        lines.append(line)
        if r['image_ids']: lines.append('Historical image IDs: '+', '.join(r['image_ids']))
        if r['round_id'] in keep: lines.append('Assistant: '+r['assistant'])
    attachments='; '.join(f'attachment {i} = {x}' for i,x in enumerate(available,1)) if available else 'none'
    # Same instruction and block layout as H5; IDs follow the H7 audited history aliases.
    return INSTRUCTION+'\nAvailable image attachments in order: '+attachments+'.\n\nHistorical conversation:\n'+'\n\n'.join(lines)+'\n\nEvaluation question: '+question+'\nAnswer:'

def build(z,ep,probes,out):
    alias=ep['episode_alias']; rounds=ep['rounds']; images=ep['images']; n,m,q=EXPECTED[alias]
    check((len(rounds),len(images),len(probes))==(n,m,q),'Episode dimensions changed')
    check([r['round_id'] for r in rounds]==[f'r{i:03d}' for i in range(1,n+1)],'Round order mismatch')
    check([im['image_id'] for im in images]==[f'i{i:03d}' for i in range(1,m+1)],'Image order mismatch')
    check([p['probe_id'] for p in probes]==[f'Q{i:02d}' for i in range(1,q+1)],'Probe order mismatch')
    ids={im['image_id'] for im in images}; rids={r['round_id'] for r in rounds}
    check(all(set(r['image_ids'])<=ids for r in rounds),'Unknown history image')
    out.mkdir(); (out/'images').mkdir(); (out/'prompts').mkdir()
    meta={}; blobs={}; assets=[]
    for im in images:
        aid=im['image_id']; raw=z.read(PREFIX+'input/'+im['asset'])
        check(sha(raw)==im['sha256'] and len(raw)==im['bytes'],'Source asset hash mismatch')
        check(im['round_ids']==[r['round_id'] for r in rounds if aid in r['image_ids']],'Image occurrence mismatch')
        b,size,low=encode(raw); h=sha(b); blobs[aid]=h
        (out/'images'/f'{h}.jpg').write_bytes(b)
        meta[h]=dict(bytes=len(b),dimensions=low)
        assets.append(dict(image_id=aid,original_sha256=im['sha256'],original_bytes=len(raw),original_dimensions=size,low_sha256=h,low_bytes=len(b),low_dimensions=low))
    for p in probes:
        check(p['dependency']=='SINGLETON' and len(p['rubric'])==2 and len(p['evidence_groups'])==1 and len(p['evidence_groups'][0])==1,'Unexpected probe structure')
        src=p['evidence_groups'][0][0]
        check(src in ids or (src.split(':')[0] in rids and src.split(':')[-1] in ('user','assistant')),'Unknown evidence source')
    bs=blocks(rounds); arms=[]; cells=[]; max_prompt=0
    for t,v in masks(m):
        kept=[r for bit,block in zip(t,bs) if bit=='1' for r in block]
        available=[im['image_id'] for bit,im in zip(v,images) if bit=='L']; hashes=[blobs[i] for i in available]
        u=sum(len(r['user'].encode('utf-8')) for r in kept); a=sum(len(r['assistant'].encode('utf-8')) for r in kept); b=sum(meta[h]['bytes'] for h in hashes)
        arms.append(dict(allocation=t+':'+v,memory_bytes=u+a+b,user_bytes=u,answer_bytes=a,image_bytes=b,retained_rounds=len(kept),total_rounds=n,kept_rounds=[r['round_id'] for r in kept],image_ids=available,image_hashes=hashes))
    arms.sort(key=lambda a:(a['memory_bytes'],a['allocation']))
    for i,a in enumerate(arms):
        a['arm_id']=f'A{i:02d}'; kept=[r for r in rounds if r['round_id'] in a['kept_rounds']]
        for p in probes:
            cid=a['arm_id']+'_'+p['probe_id']; prompt=render(rounds,kept,a['image_ids'],p['question']).encode('utf-8'); max_prompt=max(max_prompt,len(prompt)); (out/'prompts'/f'{cid}.txt').write_bytes(prompt)
            src=p['evidence_groups'][0][0]; available=(src in a['image_ids']) if src in ids else (src.split(':')[0] in a['kept_rounds'])
            cells.append(dict(cell_id=cid,arm_id=a['arm_id'],probe_id=p['probe_id'],allocation=a['allocation'],memory_bytes=a['memory_bytes'],image_hashes=a['image_hashes'],prompt_sha256=sha(prompt),prompt_bytes=len(prompt),declared_evidence_available=available))
    check(len(arms)==8+2*m+2 and len(cells)==len(arms)*q and len({c['cell_id'] for c in cells})==len(cells),'Cell inventory mismatch')
    check(arms[0]['memory_bytes']==0 and arms[-1]['allocation']=='111:'+'L'*m,'Budget endpoints mismatch')
    for name,obj in [('probes.json',probes),('allocations.json',arms),('cells.json',cells),('image_manifest.json',assets)]: dump(out/name,obj)
    files={f.relative_to(out).as_posix():sha(f.read_bytes()) for f in sorted(out.rglob('*')) if f.is_file()}
    cfg=dict(protocol=PROTOCOL,episode_alias=alias,arm_count=len(arms),probe_count=q,cell_count=len(cells),model=MODEL,model_digest=DIGEST,options=OPTIONS,think=False,answer_endpoint='/api/chat',block_rounds=[[r['round_id'] for r in b] for b in bs],images=meta,manifest_hashes={k:files[k] for k in ('probes.json','allocations.json','cells.json')},files=files,primary_reward='answer correctness only; all intervals initially unknown; evidence availability is diagnostic metadata only',budget='UTF-8 retained user and assistant payload bytes plus compressed JPEG bytes; excludes fixed scaffold and question',source_archive_sha256=ARCHIVE_SHA,locked_probes_sha256=LOCKED_SHA)
    dump(out/'config.json',cfg)
    return dict(episode_alias=alias,rounds=n,images=m,probes=q,arms=len(arms),cells=len(cells),block_sizes=list(map(len,bs)),budget_max=arms[-1]['memory_bytes'],max_prompt_bytes=max_prompt,unique_budget_points=len({a['memory_bytes'] for a in arms}),low_image_bytes=sum(a['low_bytes'] for a in assets),declared_evidence_available_cells=sum(c['declared_evidence_available'] for c in cells),config_sha256=sha((out/'config.json').read_bytes()))

def prepare(args):
    check(sha(args.archive.read_bytes())==ARCHIVE_SHA,'Generation archive changed')
    s=load(args.review/'summary.json'); p=args.review/'locked_probes.json'
    check(s['status']=='semantic_review_and_rubrics_locked' and s['review_sha256']==REVIEW_SHA and s['files']['locked_probes.json']==LOCKED_SHA and sha(p.read_bytes())==LOCKED_SHA,'Review lock mismatch')
    check(s['sources']==dict(archive_sha256=ARCHIVE_SHA,cohort_sha256=COHORT_SHA,generation_summary_sha256=GEN_SUMMARY_SHA,input_lock_sha256=INPUT_LOCK_SHA),'Review provenance mismatch')
    check(s['usable_episodes']==6 and s['retained']==50,'Probe totals mismatch')
    ps=load(p); check(set(ps)==set(EXPECTED),'Probe episode inventory mismatch')
    check(not args.output.exists(),'Output exists; refuse overwrite')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.archive) as z, tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'Bad archive')
        lockraw=z.read(PREFIX+'input_lock.json'); check(sha(lockraw)==INPUT_LOCK_SHA,'Input lock mismatch')
        lock=json.loads(lockraw); check(lock['cohort_sha256']==COHORT_SHA,'Cohort mismatch')
        for name,digest in lock['files'].items():
            check(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts,'Bad input path')
            check(sha(z.read(PREFIX+'input/'+name))==digest,'Input manifest mismatch '+name)
        hist=json.loads(z.read(PREFIX+'input/histories.json')); index=json.loads(z.read(PREFIX+'input/episode_index.json'))
        check([e['episode_alias'] for e in hist]==list(EXPECTED) and [e['episode_alias'] for e in index]==list(EXPECTED),'History inventory mismatch')
        stage=Path(tmp)/'pools';stage.mkdir(); rows=[]
        for ep,idx in zip(hist,index):
            alias=ep['episode_alias']; check(idx['split']=='train' and idx['episode_id']==ps[alias]['episode_id'],'Episode mapping mismatch')
            row=build(z,ep,ps[alias]['probes'],stage/alias);row['episode_id']=idx['episode_id'];rows.append(row); print(alias,'arms',row['arms'],'probes',row['probes'],'cells',row['cells'],'max bytes',row['budget_max'])
        check(sum(r['arms'] for r in rows)==94 and sum(r['cells'] for r in rows)==760,'Unexpected cohort totals')
        summary=dict(protocol=PROTOCOL,status='allocation_pools_locked',episodes=rows,total_arms=94,total_probes=50,total_cells=760,model_calls=0,source_archive_sha256=ARCHIVE_SHA,locked_probes_sha256=LOCKED_SHA,cohort_sha256=COHORT_SHA,script_sha256=sha(Path(__file__).read_bytes()),encoder=dict(pillow=PIL_VERSION,jpeg_codec=features.version_codec('jpg'),libjpeg_turbo=features.version_feature('libjpeg_turbo') if features.check_feature('libjpeg_turbo') else None,resize='EXIF transpose, RGB, thumbnail 128x128 LANCZOS, JPEG quality 90'),scope='fixed finite candidate pools; no target data or reward access; aliases differ from H5 original IDs; no acquisition performed')
        dump(stage/'summary.json',summary); stage.rename(args.output)
    print('Saved:',args.output,'; 760 cells locked; no model calls.')

def selftest():
    for m in range(2,9): check(len(masks(m))==8+2*m+2,'Mask count')
    r=[dict(round_id='r001',user='secret',assistant='answer',image_ids=['i001'])]
    p=render(r,[],[],'Q?'); check('secret' not in p and '\nAssistant: answer' not in p and 'Historical image IDs: i001' in p and 'attachments in order: none.' in p,'Discard leakage')
    p=render(r,r,['i001'],'Q?');check('attachment 1 = i001.' in p and 'User: secret' in p,'Render test')
    x=io.BytesIO();Image.new('RGB',(256,128)).save(x,format='PNG'); b,s,l=encode(x.getvalue());check(s==[256,128] and l==[128,64] and b[:2]==b'\xff\xd8','Encoder test')
    print('H7 allocation pool self-tests passed.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path);p.add_argument('--review',type=Path,default=Path('results/memgallery/history_semantic_review_v1'));p.add_argument('--output',type=Path,default=Path('results/memgallery/history_allocation_pools_v1'));p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test:selftest();return
    check(a.archive is not None,'--archive required');prepare(a)
if __name__=='__main__':main()
