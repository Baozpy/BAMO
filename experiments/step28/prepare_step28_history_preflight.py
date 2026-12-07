#!/usr/bin/env python3
"""History-only media preparation and optional context diagnostics for Step28.
No future QA strings, scoring, allocation selection, or reward acquisition.
Run prepare then measure. Measurement uses one generated token, no judge.
"""
from __future__ import annotations
import argparse, base64, collections, hashlib, importlib.util, io, itertools, json, os, re, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path, PurePosixPath

P='bamo-step28-history-preflight-v1'
INV=Path('results/step28/source_inventory_v1')
OUT=Path('results/step28/history_preflight_v1')
MEAS=Path('results/step28/context_diagnostics_v1')
INV_SHA='369103d92d0aa44b804b5c6724b1706c829a7e7f264e322c0c16469de7d38338'
INV_SCRIPT='bec77a844112bba2c88ef7a891444ddcfe9643faa30a6655484875e6f60ee04b'
ENC_SHA='fa0cd5323ea3c4d1ba8032dd709f1e9b3d23d820b4270dc25a468efdd5c445b4'
REV='b9ec71b0a22dc36f08c28b51e4cdaf9979213a68'
MODEL='qwen3.5:27b'; DIGEST='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e'
CTX=32768; RESERVE=1536
SENTINEL='Context diagnostic only. Reply OK.'
PRIOR={
'h9_quality_pool_v1':('bb95aa36981eb8150645cda55a20abf69abbc02c5c8bcd471bef2956d4ce6766',None),
'h10b_quality_pool_v1':('fce5ec3ad16ba3dce2611df60cb55fb2ad75e5776708bbc4c5e0b7c581e59740','1d956f6d4662bf29c234060f0f039cf0a6c593ce64097f431ec62bc5e9f124ba'),
'h11d_real_scale_pilot_v1':('7e0f299e24c83f3d54e30d6eeba977aaed60547331e86db11093d89405c7bb36','a36c3922cc4f244771e4b41005687e373ad1b2a99bfb3e4946e5649f5b82cd61'),
'h12_decision_calibration_pool_v1':('e2452ff295df38d291e4a2bbfe60ba7c416fe8b98f003644df485e37bceacae5','cec65524660357fff2ad87a60ca5f51dd3339a141c2533c9a7ffdaa3b5596cbe')}

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def load(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,delete=False) as f:
        f.write(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,p)
def safe(rel):
    p=PurePosixPath(rel);req(bool(p.parts) and not p.is_absolute() and '..' not in p.parts and '\\' not in rel,'Unsafe path');return rel
def module(name,path,pin):
    req(digest(path)==pin,'Source pin mismatch '+str(path));s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def verify(d,pin=None):
    if pin:req(digest(d/'manifest.json')==pin,'Manifest pin mismatch '+str(d))
    m=load(d/'manifest.json');req(isinstance(m,dict) and m,'Empty manifest')
    for k,h in m.items():req(digest(d/safe(k))==h,'Manifest mismatch '+k)
    return m
def make_manifest(d):
    save(d/'manifest.json',{p.relative_to(d).as_posix():digest(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name!='manifest.json'})
def inputs(root):
    inv=module('step28_inventory',root/'experiments/step28/prepare_step28_source_inventory.py',INV_SCRIPT)
    verify(root/INV,INV_SHA);s=load(root/INV/'summary.json');rows=load(root/INV/'source_inventory.json')
    req(s['revision']==REV and s['structural_eligible']==67 and s['trajectories']==493 and s['qa_text_fields_used']==0,'Unexpected source inventory')
    req(inv.freeze(root)==load(root/INV/'algorithm_lock.json'),'Algorithm lock mismatch')
    agg=inv.aggregate(rows);req(canon(agg)==canon({k:s[k] for k in agg}),'Inventory aggregate mismatch')
    return inv,s,rows

def prior_hashes(root):
    hashes=set();pins={};counts={}
    for name,(sp,mp) in PRIOR.items():
        d=root/'results/memgallery'/name;req(digest(d/'summary.json')==sp,'Prior summary mismatch '+name);s=load(d/'summary.json')
        req(digest(d/'manifest.json')==(mp or s['manifest_sha256']),'Prior manifest mismatch '+name)
        m=load(d/'manifest.json');hs=[]
        # Read only history/summary image hash metadata, never old reward ledgers.
        if name.startswith(('h9_','h10b_')):
            for k,v in m.items():
                if k.endswith('/history.json'):
                    p=d/safe(k);req(digest(p)==v,'Prior history mismatch');hs.extend(x['sha256'] for x in load(p)['images'])
        else:
            hs=[h for ep in s['episodes'] for h in ep['original_hashes']]
        req(hs and all(re.fullmatch('[a-f0-9]{64}',h) for h in hs),'Prior image hashes unavailable '+name)
        hashes.update(hs);counts[name]=len(set(hs));pins[name]=digest(d/'manifest.json')
    return hashes,pins,counts

def history_only(inv,record,fetch,encoder,assets):
    from PIL import Image,ImageOps
    paths={};images=[];sessions=[];occ=0;content_bytes=0
    for s in record['conversation']:
        turns=[]
        for t in s['turns']:
            ids=[];content_bytes+=len(t['content'].encode('utf-8'))
            for path in inv.media_paths(t.get('media')):
                if path not in paths:
                    rel='benchmark/'+safe(path);raw=fetch(rel);h=sha(raw)
                    with Image.open(io.BytesIO(raw)) as im:
                        fmt=im.format;im.verify()
                    req(fmt in ('JPEG','PNG','WEBP'),'Unsupported image format')
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb=ImageOps.exif_transpose(im).convert('RGB');px=sha(canon(list(rgb.size))+rgb.tobytes())
                    iid=f'i{len(images)+1:03d}';paths[path]=iid;levels={'D':dict(bytes=0,sha256=None,asset=None)}
                    orig='assets/'+h+'.'+{'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt]
                    (assets.parent/orig).write_bytes(raw)
                    for state,size in [('L',128),('M',512)]:
                        b,od,dim=encoder(raw,size);bh=sha(b);asset='assets/'+bh+'.jpg';(assets.parent/asset).write_bytes(b)
                        levels[state]=dict(bytes=len(b),sha256=bh,asset=asset,dimensions=dim)
                    images.append(dict(image_id=iid,source_path=path,sha256=h,pixel_sha256=px,original_asset=orig,original_bytes=len(raw),original_dimensions=od,levels=levels))
                ids.append(paths[path]);occ+=1
            turns.append(dict(person=t['person'],content=t['content'],timestamp=t.get('timestamp'),image_ids=ids))
        sessions.append(dict(date=s['date'],turns=turns))
    return dict(sessions=sessions,images=images,content_bytes=content_bytes,image_occurrences=occ)

def history_text(h):return canon(h['sessions']).decode('utf-8')
def render(h,arm,question,alias):
    req(len(arm)==len(h['images']) and set(arm)<=set('DLM'),'Invalid allocation')
    present=[im['image_id'] for im,s in zip(h['images'],arm) if s!='D']
    table='; '.join(f'attachment {i+1} = {iid}' for i,iid in enumerate(present)) or 'none'
    # Full content, dates, order, and all repeated image references remain visible.
    return f'History {alias}. Use the historical conversation and available attachments as evidence. Historical image IDs refer to the same asset at every occurrence. If evidence is insufficient, say so.\nAvailable image attachments in order: {table}.\nHistorical conversation (JSON):\n{history_text(h)}\n\nEvaluation question: {question}\nAnswer:'

def inventory_entry(meta,h,prior):
    ims=h['images'];n=len(ims);text=len(history_text(h).encode());hs=[im['sha256'] for im in ims];ps=[im['pixel_sha256'] for im in ims]
    req(n==meta['unique_images'] and h['content_bytes']==meta['text_bytes'] and h['image_occurrences']==meta['image_occurrences'],'History accounting mismatch')
    arms=[]
    for states in itertools.product('DLM',repeat=n):
        arm=''.join(states);cost=text+sum(im['levels'][s]['bytes'] for im,s in zip(ims,states));arms.append(dict(allocation=arm,memory_bytes=cost))
    arms.sort(key=lambda x:(x['memory_bytes'],x['allocation']))
    alias_collision=len(set(ps))!=n
    non_distinct=sum(im['levels']['L']['sha256']==im['levels']['M']['sha256'] for im in ims)
    monotone=all(im['levels']['L']['bytes']<=im['levels']['M']['bytes'] for im in ims)
    reasons=[]
    if set(hs)&prior:reasons.append('prior_exact_byte_overlap')
    if alias_collision:reasons.append('within_history_duplicate_decoded_pixels')
    if non_distinct:reasons.append('equal_L_M_payload')
    if not monotone:reasons.append('nonmonotone_quality_cost')
    return dict(**meta,history_text_bytes=text,all_D_bytes=text,all_M_bytes=next(a['memory_bytes'] for a in arms if a['allocation']=='M'*n),allocations=len(arms),unique_budget_nodes=len({a['memory_bytes'] for a in arms}),original_hashes=hs,pixel_hashes=ps,prior_overlap_count=len(set(hs)&prior),equal_L_M_payload_pairs=non_distinct,preflight_reasons=reasons,media_eligible=not reasons),arms

def components(rows):
    # Connected components by shared original bytes OR decoded RGB pixels.
    parents=list(range(len(rows)));seen={}
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,r in enumerate(rows):
        for k in [('raw',v) for v in r['original_hashes']]+[('rgb',v) for v in r['pixel_hashes']]:
            if k in seen:parents[find(i)]=find(seen[k])
            else:seen[k]=i
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[find(i)].append(r['alias'])
    return sorted([sorted(v) for v in groups.values()])

def prepare(root):
    inv,s,rows=inputs(root);prior,pins,counts=prior_hashes(root);enc=module('step28_h9_encoder',root/'experiments/memgallery/h9/prepare_h9_quality_pool.py',ENC_SHA)
    from huggingface_hub import hf_hub_download
    out=root/OUT;req(not out.exists(),'Output exists; preserve preflight');out.parent.mkdir(parents=True,exist_ok=True)
    def fetch(path):return Path(hf_hub_download(inv.REPO,safe(path),repo_type='dataset',revision=REV)).read_bytes()
    known={(r['task'],r['trajectory_id']):r for r in rows};new=[];records=[]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'pool';d.mkdir();(d/'assets').mkdir();(d/'histories').mkdir()
        for task,pin in sorted(s['source_file_sha256'].items()):
            raw=fetch(task);req(sha(raw)==pin,'Pinned source JSON mismatch');data=json.loads(raw)
            for record in data:
                meta=inv.inspect(task,record);req(known[(task,meta['trajectory_id'])]==meta,'Source row mismatch');new.append(meta)
                if not meta['structural_eligible']:continue
                alias=f'br{len(records)+1:03d}';h=history_only(inv,record,fetch,enc.encode,d/'assets');row,arms=inventory_entry(meta,h,prior);row['alias']=alias
                save(d/'histories'/f'{alias}.json',h);save(d/'histories'/f'{alias}_allocations.json',arms);records.append(row)
                print(alias,meta['unique_images'],row['history_text_bytes'],row['preflight_reasons'],flush=True)
        req(len(new)==493 and len(records)==67 and len({(r['task'],r['trajectory_id']) for r in new})==493,'Inventory coverage mismatch')
        groups=components(records);ok=[r for r in records if r['media_eligible']]
        summary=dict(protocol=P,status='history_media_preflight_complete',inventory_manifest_sha256=INV_SHA,source_revision=REV,script_sha256=digest(Path(__file__)),prior_hash_metadata_pins=pins,prior_hash_counts=counts,prior_hash_union=len(prior),histories=len(records),image_paths=sum(r['unique_images'] for r in records),distinct_original_hashes=len({v for r in records for v in r['original_hashes']}),media_eligible=len(ok),preflight_exclusions=dict(collections.Counter(x for r in records for x in r['preflight_reasons'])),shared_image_components=groups,eligible_image_components=components(ok),qa_text_fields_used=0,model_calls=0,reward_calls_authorized=0,cohort_selected=0,context_certified=False,scope='Full serialized history fixed; one asset per distinct source path with repeated references preserved; memory cost is canonical UTF-8 session serialization plus encoded JPEG bytes, excluding request envelope. Exact byte overlap checked against H9/B2/H11/H12 image metadata only, not all prior datasets or semantic near duplicates. No 26D or prior QA/reward read. No final selection.')
        save(d/'inventory.json',records);save(d/'summary.json',summary);make_manifest(d);d.rename(out)
    print(json.dumps(summary,indent=2))

def api(path,body=None):
    url='http://127.0.0.1:11434'+path;data=None if body is None else json.dumps(body).encode();request=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=600) as r:return json.loads(r.read())

def model_check(call):
    tags=call('/api/tags');ms=[m for m in tags['models'] if m.get('name')==MODEL or m.get('model')==MODEL];req(len(ms)==1 and ms[0].get('digest')==DIGEST,'Local model digest mismatch; do not substitute model')

def request_body(d,h,alias):
    arm='M'*len(h['images']);imgs=[]
    for im in h['images']:
        x=im['levels']['M'];b=(d/safe(x['asset'])).read_bytes();req(sha(b)==x['sha256'] and len(b)==x['bytes'],'M payload mismatch');imgs.append(base64.b64encode(b).decode())
    return dict(model=MODEL,messages=[dict(role='user',content=render(h,arm,SENTINEL,alias),images=imgs)],stream=False,think=False,options=dict(temperature=0,seed=2026,num_ctx=CTX,num_predict=1),keep_alive='5m')

def classify_response(raw):
    pt=raw.get('prompt_eval_count');gt=raw.get('eval_count');req(raw.get('model')==MODEL and raw.get('done') is True and type(pt) is int and pt>0 and type(gt) is int and 0<=gt<=1,'Unexpected diagnostic response')
    # 'length' is expected for a one-token diagnostic. Do not retain answer text.
    flag=pt+gt>=CTX-RESERVE
    return dict(status='context_near_limit' if flag else 'measured',prompt_tokens=pt,generated_tokens=gt,done_reason=raw.get('done_reason'),screening_windows=[c for c in (8192,16384,32768) if not flag and pt+RESERVE<=c])

def measure(root,call=api):
    inputs(root);d=root/OUT;verify(d);s=load(d/'summary.json');req(s['inventory_manifest_sha256']==INV_SHA and s['script_sha256']==digest(Path(__file__)),'Preflight pin mismatch');rows=[r for r in load(d/'inventory.json') if r['media_eligible']];out=root/MEAS;out.mkdir(parents=True,exist_ok=True)
    plan=dict(protocol=P,preflight_manifest_sha256=digest(d/'manifest.json'),script_sha256=digest(Path(__file__)),model=MODEL,model_digest=DIGEST,num_ctx=CTX,num_predict=1,reserve_tokens=RESERVE,aliases=[r['alias'] for r in rows],max_diagnostic_calls=len(rows),reward_calls_authorized=0)
    pp=out/'plan.json';lp=out/'ledger.json';lock=out/'execution.lock'
    # Exclusive process lock. A stale lock is deliberately not auto-removed.
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        if pp.exists():req(load(pp)==plan,'Measurement plan mismatch')
        else:save(pp,plan)
        led=load(lp) if lp.exists() else {a:dict(status='queued') for a in plan['aliases']};req(set(led)==set(plan['aliases']),'Ledger alias mismatch')
        for a,v in led.items():
            if v['status']=='started':v['status']='interrupted'
        save(lp,led);model_check(call)
        for a in plan['aliases']:
            if led[a]['status']!='queued':continue
            h=load(d/'histories'/f'{a}.json');body=request_body(d,h,a);led[a]=dict(status='started',request_sha256=sha(canon(body)));save(lp,led);t=time.monotonic()
            try:
                r=classify_response(call('/api/chat',body));led[a].update(r,seconds=time.monotonic()-t);save(lp,led);print(a,r,flush=True)
            except Exception as e:
                led[a].update(status='failed',error_type=type(e).__name__,seconds=time.monotonic()-t);save(lp,led);print(a,'failed; no retry; run measure to continue',flush=True);break
        statuses=collections.Counter(v['status'] for v in led.values());complete=not statuses.get('queued') and not statuses.get('started');screen={str(c):sum(c in v.get('screening_windows',[]) for v in led.values()) for c in (8192,16384,32768)}
        summary=dict(protocol=P,status='context_diagnostics_complete' if complete else 'context_diagnostics_in_progress',plan=plan,record_statuses=dict(statuses),physical_diagnostic_attempts=len(led)-statuses.get('queued',0),screening_counts=screen,prompt_tokens_known=sum(v.get('prompt_tokens',0) for v in led.values()),generated_tokens_known=sum(v.get('generated_tokens',0) for v in led.values()),inference_seconds_known=sum(v.get('seconds',0) for v in led.values()),qa_text_fields_used=0,reward_calls=0,cohort_selected=0,context_certified=False,scope='All-M history with one-token sentinel at requested 32768 context. Prompt counts are runtime diagnostics, not proof of no truncation, tokenizer parity, cache behavior, or fit of all allocations/actual future QA. Smaller windows are projections only. No official QA/reward input. All attempted anomalies retained, no retry.')
        save(out/'summary.json',summary);print(json.dumps(summary,indent=2))
    finally:lock.unlink()

def report(root):
    d=root/OUT;verify(d);out=root/'results/step28/history_preflight_report_v1.zip';m=root/MEAS
    files={'media_summary.json':d/'summary.json','media_inventory.json':d/'inventory.json','media_manifest.json':d/'manifest.json'}
    for n in ('plan.json','ledger.json','summary.json'):
        if (m/n).exists():files['context_'+n]=m/n
    req(not (m/'execution.lock').exists(),'Diagnostic process active')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,p in files.items():z.write(p,n)
        z.writestr('manifest.json',json.dumps({n:digest(p) for n,p in files.items()},indent=2,sort_keys=True))
    print(out)

def selftest():
    from PIL import Image
    inv=module('step28_inventory_test',Path(__file__).with_name('prepare_step28_source_inventory.py'),INV_SCRIPT) if Path(__file__).with_name('prepare_step28_source_inventory.py').exists() else None
    if inv is None:raise ValueError('Inventory script missing')
    def encode(raw,size):
        from PIL import ImageOps
        with Image.open(io.BytesIO(raw)) as im:
            r=ImageOps.exif_transpose(im).convert('RGB');orig=list(r.size);r.thumbnail((size,size),Image.Resampling.LANCZOS);b=io.BytesIO();r.save(b,format='JPEG',quality=90);return b.getvalue(),orig,list(r.size)
    class NoGold(dict):
        def __getitem__(self,k):req(k not in ('question','answer'),'Gold access');return super().__getitem__(k)
        def get(self,k,*a):req(k not in ('question','answer'),'Gold access');return super().get(k,*a)
    def pic(color):
        b=io.BytesIO();Image.new('RGB',(640,480),color).save(b,format='PNG');return b.getvalue()
    sources={'benchmark/a.png':pic('red'),'benchmark/b.png':pic('blue')};r=dict(id='test',conversation=[dict(date='2020-01-01',turns=[dict(person='A',content='history',media=['a.png','b.png','a.png'])]+[dict(person='B',content='hello') for _ in range(11)])],questions=[NoGold(question='GOLD_Q',answer='GOLD_A')]);meta=inv.inspect('task',r)
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);(d/'assets').mkdir();h=history_only(inv,r,sources.__getitem__,encode,d/'assets');entry,arms=inventory_entry(meta,h,set());req(len(h['images'])==2 and h['image_occurrences']==3 and len(arms)==9 and entry['media_eligible'],'Media/accounting');req(h['sessions'][0]['turns'][0]['image_ids']==['i001','i002','i001'],'Repeated reference');body=request_body(d,h,'br001');req(len(body['messages'][0]['images'])==2 and 'GOLD_' not in str(body),'Isolation');req('i001' in render(h,'DD',SENTINEL,'br001'),'Dropped ID disappeared');entry['alias']='a';e2={**entry,'alias':'b'};req(components([entry,e2])==[['a','b']],'Overlap component');entry2,_=inventory_entry(meta,h,{sha(sources['benchmark/a.png'])});req(not entry2['media_eligible'],'Prior overlap');req(classify_response(dict(model=MODEL,done=True,prompt_eval_count=7000,eval_count=1,done_reason='length'))['screening_windows']==[16384,32768],'Context projection');req(classify_response(dict(model=MODEL,done=True,prompt_eval_count=32000,eval_count=1,done_reason='length'))['status']=='context_near_limit','Context flag');make_manifest(d);verify(d)
    print(json.dumps(dict(status='self_test_passed',synthetic_histories=1,allocation_count=9,repeated_reference_check=True,gold_guard=True,prior_overlap_check=True,component_check=True,context_projection_check=True,model_calls=0)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','prepare','measure','report']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();root=a.root.resolve()
    if a.action=='self-test':selftest()
    elif a.action=='prepare':prepare(root)
    elif a.action=='measure':measure(root)
    else:report(root)
if __name__=='__main__':main()
