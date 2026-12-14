#!/usr/bin/env python3
"""Pinned YANAMI DSU history-only feasibility + full media identity audit.
No capability_vq/image_vqa/source_metadata values are read. End-of-record
history is a proposed DSU context, not a verified per-question cutoff.
No split, annotation, inference, or official score access is authorized.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, hashlib, io, json, os, re, struct, tempfile, warnings
from pathlib import Path, PurePosixPath

REPO='wsy-w1k/YANAMI_Bench'
REV='7ebf2b96517472bc16da0ad255b060873d21514c'
SCENARIOS=('Image Editing','Multi-Image Fusion','Visual Reasoning','World Modeling')
INTAKE=Path('results/step33/fresh_source_intake_v1')
INTAKE_PIN='f5713a5741ffc52fc89f903e201c4aaafd04f4861c08ce0ba66d11ddb2300bee'
OUT=Path('results/step33/yanami_history_inventory_v1')
BASE=Path('results/step31')
PINS={'worldmemarena_inventory_v2':'e0f7c802f5ba6f112a76aee5e6a182864955e49c512b3e9a18e2fac8d00398e9','worldmemarena_media_audit_v1':'9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0','worldmemarena_prior_coverage_v1':'667e4372e738eb2518afef5934ff923b7ef46cc4a137474cf878329d0fddd370'}
WMA_REV='e2148757921fc7e2d66d8ed899823b763227c341'
HEX=re.compile(r'[a-f0-9]{64}\Z')
EXT={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff','.gif'}
MEDIA_CAP=1024**3
TARGET=100

def require(c,m):
    if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def canon(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(Path(p).read_bytes())
def safe(s):
    require(isinstance(s,str) and s and '\\' not in s and '\0' not in s,'unsafe_path')
    p=PurePosixPath(s);require(not p.is_absolute() and '..' not in p.parts,'unsafe_path');return p.as_posix()
def verify(d,pin):
    require(d.is_dir() and not d.is_symlink() and digest(d/'manifest.json')==pin,'manifest pin mismatch '+str(d))
    m=read(d/'manifest.json');require(isinstance(m,dict) and bool(m),'bad manifest')
    require(not any(p.is_symlink() for p in d.rglob('*')),'symlink in manifest')
    require(set(m)=={p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}-{'manifest.json'},'manifest coverage mismatch')
    for k,h in m.items():require(safe(k)==k and HEX.fullmatch(h) and digest(d/k)==h,'manifest member mismatch '+k)

def text_hash(flat):return sha(b'SessionTextv1\0'+canon([flat]))
def index_key(v):
    require(type(v) in (str,int) and (type(v) is int or bool(v)),'invalid_image_index');return (type(v).__name__,v)
def bind_path(path,scenario,sid,allowed):
    p=safe(path);base=f'{scenario}/images/{sid}/'
    # Only exact path interpretations inside the owning directory; never use
    # numerical suffix or approximate basename search, never another sample.
    candidates={p,f'{scenario}/{p}',f'{scenario}/images/{p}',base+p}
    matches={x for x in candidates if x in allowed and x.startswith(base)}
    require(len(matches)==1,'unresolved_or_ambiguous_image_path');return next(iter(matches))

def history(row,scenario,allowed):
    sid=row['sample_id'];require(isinstance(sid,str) and sid and '/' not in sid and sid not in ('.','..'),'invalid_sample_id')
    table=row['images'];require(isinstance(table,list) and table,'invalid_image_table')
    mapping={};pathset=set()
    for e in table:
        require(isinstance(e,dict),'invalid_image_record');k=index_key(e['image_index']);p=bind_path(e['path'],scenario,sid,allowed)
        require(k not in mapping and p not in pathset,'duplicate_index_or_path');mapping[k]=p;pathset.add(p)
    dialog=row['dialogue'];require(isinstance(dialog,list) and dialog,'invalid_dialogue')
    turns=[];order=[];seen=set();flat=[];nested=0;empty=0;occ=0;roles=collections.Counter();refer_shapes=collections.Counter()
    for t,r in enumerate(dialog):
        require(isinstance(r,dict),'invalid_turn')
        for role in ('user','assistant'):
            entries=r[role];require(isinstance(entries,list),'invalid_role_parts');parts=[];texts=[]
            if not entries:empty+=1
            for e in entries:
                if isinstance(e,list):
                    # Exactly the observed exceptional one-level singleton
                    # assistant list, preserving original nesting provenance.
                    require(role=='assistant' and len(e)==1 and isinstance(e[0],dict),'unsupported_nested_part');e=e[0];nested+=1
                require(isinstance(e,dict),'invalid_part')
                typ=e.get('type')
                if typ=='text':
                    require(isinstance(e.get('text'),str) and 'image_index' not in e,'invalid_text_part')
                    text=e['text'];parts.append({'type':'text','text':text});texts.append(text)
                elif typ=='image':
                    require('image_index' in e and 'text' not in e,'invalid_image_part');k=index_key(e['image_index']);require(k in mapping,'unknown_history_image_index');p=mapping[k]
                    if p not in seen:seen.add(p);order.append(p)
                    occ+=1;parts.append({'type':'image','path':p,'source_image_index':e['image_index']})
                    # refer is generation provenance, never an attachment;
                    # preserve only its type counts pending format review.
                    if 'refer' in e:refer_shapes[type(e['refer']).__name__]+=1
                else:raise ValueError('unsupported_part_type')
            if parts:roles[role]+=1
            flat.append('\n'.join(texts));turns.append({'turn':t,'role':role,'parts':parts})
    require(len(turns)==2*len(dialog),'role order mismatch')
    structural=2<=len(order)<=8 and len(order)<=occ<=12 and len(dialog)>=6 and sum(roles.values())>=12
    # No directory-only asset can enter the rendered history.
    return dict(scenario=scenario,sample_id=sid,turns=turns,dialogue_rounds=len(dialog),nonempty_role_messages=sum(roles.values()),unique_history_images=len(order),image_occurrences=occ,history_image_paths=order,table_only_paths=sorted(pathset-seen),directory_only_paths=sorted(allowed-pathset),text_sha256=text_hash(flat),history_sha256=sha(canon(turns)),nested_singletons=nested,empty_roles=empty,refer_shape_counts=dict(refer_shapes),structural_eligible=structural)

def fingerprint(b):
    from PIL import Image,ImageOps
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(b)) as im:
            require(getattr(im,'n_frames',1)==1,'unsupported_multiframe_image')
            rgb=ImageOps.exif_transpose(im).convert('RGB');w,h=rgb.size
            return dict(raw_sha256=sha(b),rgb_sha256=sha(b'RGBv1\0'+struct.pack('>QQ',w,h)+rgb.tobytes()),width=w,height=h)

def components(groups,meta,history_rows,fps,prior):
    # Entire directories, not only selected history images, are included in
    # overlap graph; excluded or ineligible members remain bridge nodes.
    parent={k:k for k in groups};by=collections.defaultdict(list);blocked=set();hist={ (r['scenario'],r['sample_id']):r for r in history_rows }
    def find(k):
        while k!=parent[k]:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for c in meta:
        gs=[tuple(g) for g in c['directories']];require(gs and all(g in groups for g in gs),'bad provisional component')
        for g in gs[1:]:join(gs[0],g)
        if c['known_prior_raw_overlap']:blocked.update(gs)
    for g,paths in groups.items():
        for p in paths:
            f=fps[p]
            for k in ('raw_sha256','rgb_sha256'):
                v=f[k];by[(k,v)].append(g)
                if v in prior[k]:blocked.add(g)
        if g in hist:
            h=hist[g]['text_sha256'];by[('text',h)].append(g)
            if h in prior['text']:blocked.add(g)
    for gs in by.values():
        for g in gs[1:]:join(gs[0],g)
    comps=collections.defaultdict(list)
    for g in sorted(groups):comps[find(g)].append(g)
    blocked_roots={find(g) for g in blocked};bad_roots={find(g) for g in groups if g not in hist};rows=[];out=[];counts=collections.Counter()
    for k,gs in sorted(comps.items()):
        cid=sha(canon(gs));elig=[]
        for g in gs:
            r=hist.get(g)
            if k in blocked_roots:counts['known_prior_overlap']+=1;continue
            if k in bad_roots:counts['component_has_unparsed_history']+=1;continue
            if not r['structural_eligible']:counts['outside_resource_envelope']+=1;continue
            paths=r['history_image_paths']
            if len({fps[p]['rgb_sha256'] for p in paths})!=len(paths):counts['rgb_alias_mismatch']+=1;continue
            elig.append(g);rows.append({k:v for k,v in r.items() if k!='turns'}|{'component_id':cid});counts['structural_media_candidate']+=1
        out.append(dict(component_id=cid,directories=[list(g) for g in gs],known_prior_overlap=k in blocked_roots,unparsed_member=k in bad_roots,eligible_directories=[list(g) for g in elig]))
    return rows,out,dict(counts)

def prior_sets(root):
    for d,p in PINS.items():verify(root/BASE/d,p)
    prior=read(root/BASE/'worldmemarena_prior_coverage_v1/prior_hash_index_private.json')
    wma=read(root/BASE/'worldmemarena_media_audit_v1/media_hashes_private.json');require(len(wma)==15595,'WMA media count changed')
    raw=set(prior['raw'])|{r['raw_sha256'] for r in wma.values()};rgb=set(prior['rgb'])|{r['rgb_sha256'] for r in wma.values()};text=set(prior['text'])
    # Reuse pinned WMA source JSON from local cache only. Compare full and
    # known official-prefix flattened histories in addition to prior hashes.
    from huggingface_hub import hf_hub_download
    inv=root/BASE/'worldmemarena_inventory_v2';sources=read(inv/'source_files.json');rows=read(inv/'checkpoints_private.json');parents=read(inv/'parents_private.json');require(len(sources)==461 and len(parents)==461,'WMA source count mismatch')
    lengths=collections.defaultdict(set)
    for r in rows:
        if r['exact_prefix']:lengths[r['sample_id']].add(r['covered_session_count'])
    by={p['source_path']:p['sample_id'] for p in parents}
    for f in sources:
        path=safe(f['path']);p=Path(hf_hub_download('LCZZZZ/WorldMemArena',path,repo_type='dataset',revision=WMA_REV,local_files_only=True));b=p.read_bytes();require(len(b)==f['bytes'] and sha(b)==f['sha256'],'WMA source pin mismatch')
        x=json.loads(b);sid=x['sample_id'];require(sid==by[path],'WMA source identity mismatch');sessions=x['sessions'];n=len(sessions)
        content=[[t['content'] for t in s['dialogue']] for s in sessions];require(all(isinstance(t,str) for s in content for t in s),'WMA text schema mismatch')
        for k in lengths[sid]|{n}:
            require(0<k<=n,'WMA prefix length mismatch');text.add(sha(b'SessionTextv1\0'+canon(content[:k])));text.add(text_hash([t for s in content[:k] for t in s]))
    require(all(HEX.fullmatch(v) for group in (raw,rgb,text) for v in group),'bad prior fingerprint')
    return {'raw_sha256':raw,'rgb_sha256':rgb,'text':text}

def load_metadata(root):
    from huggingface_hub import hf_hub_download
    d=root/INTAKE;verify(d,INTAKE_PIN);s=read(d/'summary.json');require(s['yanami']['repository']==REPO and s['yanami']['revision']==REV and s['cohort_selected']==0,'source identity mismatch')
    p=read(d/'yanami_source_metadata_private.json');files={f['path']:f for f in p['repository_files']};require(len(files)==len(p['repository_files']),'duplicate repository path')
    groups=collections.defaultdict(set);media={}
    for path,f in files.items():
        pp=PurePosixPath(path);ps=pp.parts
        if len(ps)>=4 and ps[0] in SCENARIOS and ps[1]=='images' and pp.suffix.lower() in EXT:
            require(safe(path)==path and HEX.fullmatch(f['lfs_sha256'] or '') and type(f['size']) is int and f['size']>0,'unbound media file');groups[(ps[0],ps[2])].add(path);media[path]=f
    require(len(groups)==400 and len(media)==1883 and sum(f['size'] for f in media.values())<=MEDIA_CAP,'pinned media count/cap mismatch')
    meta=p['provisional_components'];members=[tuple(g) for c in meta for g in c['directories']];require(len(meta)==396 and len(members)==len(set(members))==400 and set(members)==set(groups),'provisional partition mismatch')
    receipts={x['path']:x for x in p['metadata_receipts']};hist=[];fail=[];seen=set();counts=collections.defaultdict(collections.Counter)
    for sc in SCENARIOS:
        rel=f'{sc}/dialogue/data.jsonl';r=receipts[rel];path=Path(hf_hub_download(REPO,rel,repo_type='dataset',revision=REV,local_files_only=True));b=path.read_bytes();require(len(b)==r['bytes'] and sha(b)==r['sha256'],'metadata receipt mismatch')
        rr=[json.loads(line) for line in b.splitlines() if line.strip()];require(len(rr)==100,'dialogue row count changed')
        for row in rr:
            g=(sc,row['sample_id']);require(g in groups and g not in seen,'directory binding mismatch');seen.add(g)
            try:r=history(row,sc,groups[g])
            except (ValueError,TypeError,KeyError) as e:
                # Record bounded error code, not source content.
                code=str(e) if isinstance(e,ValueError) and re.fullmatch(r'[a-z_]+',str(e)) else type(e).__name__
                fail.append(dict(scenario=sc,sample_id=g[1],reason=code));counts[sc]['parse_rejected']+=1;continue
            hist.append(r);counts[sc]['parsed']+=1;counts[sc]['structural_candidate' if r['structural_eligible'] else 'outside_resource_envelope']+=1
    require(seen==set(groups),'incomplete history directory coverage')
    return groups,media,meta,hist,fail,{k:dict(v) for k,v in counts.items()}

def download_media(media,workers):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    def one(path):
        f=media[path];new=False
        try:p=hf_hub_download(REPO,path,repo_type='dataset',revision=REV,local_files_only=True)
        except LocalEntryNotFoundError:p=hf_hub_download(REPO,path,repo_type='dataset',revision=REV);new=True
        b=Path(p).read_bytes();require(len(b)==f['size'] and sha(b)==f['lfs_sha256'],'media receipt mismatch '+path)
        return path,fingerprint(b)|{'bytes':len(b),'cache_miss_at_start':new}
    fps={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i,(p,f) in enumerate(ex.map(one,sorted(media)),1):
            fps[p]=f
            if i%100==0 or i==len(media):print(f'Verified media {i}/{len(media)}',flush=True)
    return fps

def self_test():
    from PIL import Image
    class Guard(dict):
        def __getitem__(self,k):
            require(k not in ('capability_vq','image_vqa','source_metadata'),'QA value read');return super().__getitem__(k)
        def get(self,k,*a):
            require(k not in ('capability_vq','image_vqa','source_metadata'),'QA value read');return super().get(k,*a)
    sc=SCENARIOS[0];sid='x';base=f'{sc}/images/{sid}/';a,b,c=[base+x+'.png' for x in 'abc'];allowed={a,b,c}
    def im(i):return dict(type='image',image_index=i)
    def tx(s):return dict(type='text',text=s)
    row=Guard(sample_id=sid,images=[{'image_index':i,'path':p} for i,p in [(0,'a.png'),(1,f'images/{sid}/b.png'),(2,c)]],dialogue=[{'user':[tx('u'+str(i)),im(0)] if i==0 else [tx('u'+str(i))],'assistant':[[im(1)]] if i==1 else [tx('a'+str(i))]} for i in range(6)],capability_vq='SECRET',image_vqa='SECRET')
    r=history(row,sc,allowed);require(r['history_image_paths']==[a,b] and r['table_only_paths']==[c] and r['nested_singletons']==1 and r['structural_eligible'],'history order/target exclusion failure');require(b'SECRET' not in canon(r),'QA leakage')
    bad=dict(row);bad['dialogue']=[{'user':[im(9)],'assistant':[]}]
    try:history(bad,sc,allowed)
    except ValueError as e:require(str(e)=='unknown_history_image_index','wrong error')
    else:raise AssertionError('unbound index accepted')
    try:bind_path('../a.png',sc,sid,allowed)
    except ValueError:pass
    else:raise AssertionError('unsafe path accepted')
    # Different lossless encodings of identical pixels must merge components.
    buf=io.BytesIO();Image.new('RGB',(3,3),(12,34,56)).save(buf,format='PNG');f=fingerprint(buf.getvalue());buf=io.BytesIO();Image.new('RGB',(3,3),(12,34,56)).save(buf,format='BMP');g=fingerprint(buf.getvalue());require(f['raw_sha256']!=g['raw_sha256'] and f['rgb_sha256']==g['rgb_sha256'],'RGB exact hash failure')
    z=(sc,'z');w=(sc,'w');groups={(sc,sid):{a,b,c},z:{'z'},w:{'w'}};fps={a:f,b:{'raw_sha256':'1','rgb_sha256':'2'},c:{'raw_sha256':'3','rgb_sha256':'4'},'z':g,'w':{'raw_sha256':'3','rgb_sha256':'5'}}
    rows,comp,counts=components(groups,[dict(directories=[list(k)],known_prior_raw_overlap=False) for k in groups],[r],fps,{'raw_sha256':{'3'},'rgb_sha256':set(),'text':set()});require(len(comp)==1 and comp[0]['known_prior_overlap'] and not rows,'transitive whole-component exclusion failed')
    return dict(status='step33_yanami_history_self_test_passed',qa_guard=True,history_order=True,unreferenced_target_excluded=True,nested_assistant_singleton=True,unsafe_path_rejected=True,unknown_index_rejected=True,raw_rgb_distinction=True,transitive_prior_overlap_exclusion=True,model_calls=0)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','audit']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    if a.action=='self-test':print(json.dumps(self_test(),indent=2));return
    require(1<=a.workers<=8,'workers must be 1..8');root=a.root.resolve();out=root/OUT;require(not out.exists(),'Preserve previous inventory')
    groups,media,meta,hist,fail,counts=load_metadata(root);eligible={(r['scenario'],r['sample_id']) for r in hist if r['structural_eligible']};rejected={(r['scenario'],r['sample_id']) for r in fail};upper=sum(not c['known_prior_raw_overlap'] and any(tuple(g) in eligible for g in c['directories']) for c in meta);possible=sum(not c['known_prior_raw_overlap'] and any(tuple(g) in eligible or tuple(g) in rejected for g in c['directories']) for c in meta);reasons=dict(collections.Counter(r['reason'] for r in fail))
    print(json.dumps(dict(stage='history_only_precheck',parsed=len(hist),rejected=len(fail),rejection_reasons=reasons,by_scenario=counts,parsed_structural_component_upper_bound=upper,possible_upper_bound_including_unparsed=possible,planned_media_bytes=sum(f['size'] for f in media.values()),media_download_authorized=(upper>=TARGET)),indent=2),flush=True)
    summary=dict(status='step33_yanami_history_inventory_complete',repository=REPO,revision=REV,source_intake_manifest_sha256=INTAKE_PIN,script_sha256=digest(__file__),parsed_histories=len(hist),rejected_histories=len(fail),history_counts_by_scenario=counts,parsed_structural_component_upper_bound=upper,possible_upper_bound_including_unparsed=possible,rejection_reasons=reasons,history_resource_rule='2..8 distinct explicitly referenced historical image paths; <=12 occurrences; >=6 user-assistant rounds and >=12 nonempty role messages; entire recorded dialogue, no session claims',official_qa_cutoff_verified=False,official_qa_schema_bound=False,qa_text_values_dereferenced=0,model_calls=0,context_fit_audited=False,complete_prior_exposure_certified=False,cohort_selected=0,calibration_test_exchangeability_established=False)
    result={'history_parse_rejections_private.json':fail,'histories_private.json':hist}
    if upper>=TARGET:
        require(os.environ.get('HF_HUB_OFFLINE') not in ('1','true','TRUE'),'Use HF_HUB_OFFLINE=0 for pinned media acquisition');prior=prior_sets(root);fps=download_media(media,a.workers);rows,comps,exclusions=components(groups,meta,hist,fps,prior);cids={r['component_id'] for r in rows}
        bysc={s:len({r['component_id'] for r in rows if r['scenario']==s}) for s in SCENARIOS};n=len(cids)
        import PIL
        summary.update(raw_media_bytes_verified=True,media_files_verified=len(fps),verified_media_bytes=sum(x['bytes'] for x in fps.values()),media_cache_misses=sum(x['cache_miss_at_start'] for x in fps.values()),pillow_version=PIL.__version__,known_prior_hash_counts={k:len(v) for k,v in prior.items()},components_after_rgb_text_union=len(comps),candidate_histories=len(rows),candidate_components=n,candidate_components_by_scenario=bysc,exclusions=exclusions,target_inventory_met=n>=TARGET,decision='Structural and exact media/text candidates only; no official question cutoff, semantic visual necessity, context fit, or annotation feasibility established.')
        result.update({'media_fingerprints_private.json':fps,'components_private.json':comps,'candidates_private.json':rows})
    else:
        summary.update(status=('step33_yanami_history_schema_review_pending' if possible>=TARGET else 'step33_yanami_history_inventory_insufficient_before_media'),raw_media_bytes_verified=False,media_files_verified=0,target_inventory_met=False,decision=('Parsed candidates below target but rejected schema rows could change feasibility; inspect schema without QA and preserve original receipt.' if possible>=TARGET else 'Even the upper bound including unparsed histories is below planning target; no media download and no replacement source search.'))
    result['summary.json']=summary;out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir()
        for name,value in result.items():(d/name).write_bytes(canon(value))
        (d/'manifest.json').write_bytes(canon({f.name:digest(f) for f in sorted(d.iterdir())}));d.rename(out)
    print(json.dumps(dict(summary,inventory_manifest_sha256=digest(out/'manifest.json')),indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
