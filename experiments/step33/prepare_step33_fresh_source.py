#!/usr/bin/env python3
"""Bounded source feasibility: existing WMA domains + YANAMI DSU metadata.
Does not select a cohort or dereference official QA text values. The YANAMI
repository index is not proof of eligible histories or RGB/semantic independence.
Online action downloads only explicitly named small JSON/JSONL files, not media.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, os, re, tempfile
from pathlib import Path, PurePosixPath

BASE=Path('results/step31')
OLD_SCOUT=Path('results/step33/worldmemarena_fresh_component_scout_v1')
OUT=Path('results/step33/fresh_source_intake_v1')
OLD_PIN='270c86d58f055460e6fcfbd4ad0cbd79e9879b0e174ede641c5bba39c6a5e2d1'
SCRIPT_PIN='dc5b537211af1d6ff314e369bce2d7c2be4c9c33954463a0dba91030e974a582'
REPO='wsy-w1k/YANAMI_Bench'
SCENARIOS=('Image Editing','Multi-Image Fusion','Visual Reasoning','World Modeling')
DOMAINS=('agent/gui','agent/embodied','lifelong/personal','lifelong/project')
IMAGE_EXT={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff','.gif'}
HEX64=re.compile(r'[a-f0-9]{64}\Z')
HEX40=re.compile(r'[a-f0-9]{40}\Z')
SAFE_KEY=re.compile(r'[A-Za-z_][A-Za-z_0-9 -]{0,59}\Z')
HISTORY_NAMES={'conversation','conversations','dialogue','dialogues','messages','turns','history','rounds','content','parts','segments','sessions','input','inputs','output','outputs','images','image','reference_images','input_images','output_images','image_paths','image_path','attachments','user','assistant','text'}
ID_NAMES=('id','sample_id','dialogue_id','conversation_id','uid','data_id','uuid','sample_hash','hash')
MAX_METADATA=24*1024*1024

def require(c,msg):
    if not c: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def canon(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def load_previous(root):
    p=root/'experiments/step33/prepare_step33_structured_support.py'
    require(digest(p)==SCRIPT_PIN,'Structured support script pin mismatch')
    spec=importlib.util.spec_from_file_location('step33_structured_pinned',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def wma_inventory(rows,components,media,old_ids):
    by={};blocked=set();groups=collections.defaultdict(set);counts=collections.defaultdict(collections.Counter);cand=[];seen=set()
    all_ids={c['component_id'] for c in components};require(len(all_ids)==len(components) and old_ids<=all_ids,'Bad component IDs')
    for c in components:
        k=c['component_id'];require(bool(c['known_overlap_parent_ids'])==c['excluded_by_known_overlap'],'Prior overlap classification mismatch')
        if c['excluded_by_known_overlap']:blocked.add(k)
        for p in c['member_ids']:
            require(p not in by,'Duplicate parent membership');by[p]=k
    for r in rows:
        key=(r['sample_id'],r['checkpoint_id']);require(key not in seen and key[0] in by,'Bad checkpoint identity');seen.add(key)
        domain='/'.join(r['source_path'].split('/')[:2]);require(domain in DOMAINS,'Unknown source domain');z=counts[domain];z['total']+=1
        c=by[key[0]];q=r.get('unique_images',0);occ=r.get('image_occurrences',0)
        if not r['exact_prefix']:z['not_prefix']+=1;continue
        if not (2<=q<=8 and q<=occ<=12 and r['sessions']>=2 and r['turns']>=12):z['outside_resource_envelope']+=1;continue
        if not r['visual_question_indices']:z['no_visual_task']+=1;continue
        if c in blocked:z['known_prior_overlap']+=1;continue
        paths=r['image_paths'];require(len(paths)==len(set(paths))==q,'Bad image path counts')
        if len({media[p]['rgb_sha256'] for p in paths})!=q:z['rgb_alias_mismatch']+=1;continue
        if c in old_ids:z['old_diagnostic_component']+=1;continue
        groups[domain].add(c);z['eligible_checkpoints']+=1
        cand.append(dict(domain=domain,component_id=c,sample_id=key[0],checkpoint_id=key[1],unique_images=q,image_occurrences=occ,source_path=r['source_path'],visual_question_indices=r['visual_question_indices']))
    total=set().union(*groups.values()) if groups else set()
    return cand,dict(by_domain={d:dict(counts[d],fresh_components=len(groups[d])) for d in DOMAINS},unique_components_across_domains=len(total),cross_domain_components=sum(sum(c in groups[d] for d in DOMAINS)>1 for c in total),fresh_checkpoints=len(cand),target_100_met_in_single_domain=any(len(groups[d])>=100 for d in DOMAINS),scope='Metadata only. No pool mixing. Different domains require an explicit new prospective design; no context or semantic eligibility established.')

def local(root):
    m=load_previous(root)
    for d,p in m.PINS.items():m.verify(root/BASE/d,p)
    m.verify(root/OLD_SCOUT,OLD_PIN)
    get=lambda d,f:read(root/BASE/d/f)
    rows=get('worldmemarena_inventory_v2','checkpoints_private.json');comps=get('worldmemarena_prior_coverage_v1','components_private.json');media=get('worldmemarena_media_audit_v1','media_hashes_private.json');old=get('worldmemarena_eligibility_lock_v1','candidate_checkpoints_private.json')
    require((len(rows),len(comps),len(media))==(2285,232,15595),'Pinned counts changed')
    old_ids={r['component_id'] for r in old};require(len(old_ids)==52,'Old diagnostic count changed')
    cand,summary=wma_inventory(rows,comps,media,old_ids)
    earlier=read(root/OLD_SCOUT/'candidates_private.json')
    key=lambda r:(r['component_id'],r['sample_id'],r['checkpoint_id'])
    require({key(r) for r in earlier}=={key(r) for r in cand if r['domain']=='agent/gui'} and summary['by_domain']['agent/gui']['fresh_components']==9,'Existing GUI result not reproduced')
    known=set(get('worldmemarena_prior_coverage_v1','prior_hash_index_private.json')['raw']) | {r['raw_sha256'] for r in media.values()}
    require(all(HEX64.fullmatch(x) for x in known),'Bad prior raw SHA')
    return cand,summary,known

def keyname(k):
    return k if isinstance(k,str) and SAFE_KEY.fullmatch(k) else '<dynamic_key>'
def history_shape(rows):
    # Inspect top-level key names; descend only into known history containers.
    # No retrieval of question/answer/QA/rubric values, even for reporting types.
    top=collections.Counter();paths=collections.defaultdict(collections.Counter);lengths=collections.defaultdict(collections.Counter)
    def walk(v,p,depth):
        if depth>8:return
        paths[p][type(v).__name__]+=1
        if isinstance(v,list):
            lengths[p][str(len(v))]+=1
            for x in v:walk(x,p+'[]',depth+1)
        elif isinstance(v,dict):
            for k in v:
                kk=keyname(k);paths[p+'.'+kk]['present']+=1
                if k.lower() in HISTORY_NAMES:walk(v[k],p+'.'+kk,depth+1)
    for row in rows:
        for k in row:
            kk=keyname(k);top[kk]+=1
            if k.lower() in HISTORY_NAMES:walk(row[k],kk,0)
    return dict(top_level_key_counts=dict(sorted(top.items())),history_paths={k:dict(v) for k,v in sorted(paths.items())},history_list_lengths={k:dict(v) for k,v in sorted(lengths.items())})

def lfs_sha(entry):
    v=getattr(entry,'lfs',None)
    x=v.get('sha256') if isinstance(v,dict) else getattr(v,'sha256',None)
    return x if isinstance(x,str) and HEX64.fullmatch(x) else None

def media_index(files,known):
    # Repository metadata, not media bytes. LFS SHA256 and Git blob IDs are
    # distinct identity namespaces; never equate a Git hash with raw SHA256.
    groups=collections.defaultdict(list);by_content=collections.defaultdict(set);by_id=collections.defaultdict(set);blocked=set();seen=set()
    for f in files:
        p=PurePosixPath(f['path']);parts=p.parts
        if len(parts)<4 or parts[0] not in SCENARIOS or parts[1]!='images' or p.suffix.lower() not in IMAGE_EXT:continue
        require(not p.is_absolute() and '..' not in parts and f['path'] not in seen,'Bad media path');seen.add(f['path'])
        gid=(parts[0],parts[2]);groups[gid].append(f);by_id[parts[2]].add(gid)
        if f['lfs_sha256']:
            by_content['raw:'+f['lfs_sha256']].add(gid)
            if f['lfs_sha256'] in known:blocked.add(gid)
        elif f['git_blob_id']:
            by_content['git:'+f['git_blob_id']].add(gid)
    parent={g:g for g in groups}
    def find(x):
        while x!=parent[x]:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(gs):
        gs=sorted(gs)
        for g in gs[1:]:parent[find(g)]=find(gs[0])
    for gs in itertools_chain(by_id.values(),by_content.values()):join(gs)
    comp=collections.defaultdict(list)
    for g in sorted(groups):comp[find(g)].append(g)
    excluded={find(g) for g in blocked};remaining=set(comp)-excluded
    summary=dict(image_files=len(seen),media_directories=len(groups),metadata_components=len(comp),known_prior_raw_overlap_directories=len(blocked),known_prior_raw_overlap_components=len(excluded),remaining_metadata_components_upper_bound=len(remaining),lfs_raw_sha_files=sum(bool(f['lfs_sha256']) for fs in groups.values() for f in fs),directories_by_scenario=dict(collections.Counter(g[0] for g in groups)),file_count_distribution_by_scenario={s:dict(collections.Counter(str(len(fs)) for g,fs in groups.items() if g[0]==s)) for s in SCENARIOS},scope='Includes reference and generated/target images. Metadata components are provisional upper bounds, not eligible histories. No RGB/text overlap, causal cutoff, visual necessity, or context fit verified.')
    private=[dict(component_id=sha(canon(sorted(gs))),directories=[list(g) for g in sorted(gs)],known_prior_raw_overlap=(r in excluded)) for r,gs in sorted(comp.items())]
    return summary,private,groups

def itertools_chain(*x):
    for i in x:yield from i

def source(known):
    require(os.environ.get('HF_HUB_OFFLINE') not in ('1','true','TRUE'),'This metadata-only intake needs network; use HF_HUB_OFFLINE=0')
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi();info=api.dataset_info(REPO,revision='main',files_metadata=False);rev=info.sha;require(isinstance(rev,str) and HEX40.fullmatch(rev),'Expected full source revision')
    files=[]
    for x in api.list_repo_tree(REPO,repo_type='dataset',revision=rev,recursive=True,expand=False):
        size=getattr(x,'size',None)
        if size is None:continue
        path=getattr(x,'path',None);require(isinstance(path,str) and isinstance(size,int) and size>=0,'Bad repository file record')
        blob=getattr(x,'blob_id',None);files.append(dict(path=path,size=size,git_blob_id=blob if isinstance(blob,str) and HEX40.fullmatch(blob) else None,lfs_sha256=lfs_sha(x)))
    files.sort(key=lambda f:f['path']);by={f['path']:f for f in files};require(len(by)==len(files),'Duplicate repository file paths')
    needed=['summary.json','benchmark_ids.json']+[f'{s}/dialogue/data.jsonl' for s in SCENARIOS]
    require(all(p in by for p in needed),'Expected source metadata file missing');require(sum(by[p]['size'] for p in needed)<=MAX_METADATA,'Metadata size exceeds 24 MiB safety cap')
    receipts=[];contents={}
    for p in needed:
        file=Path(hf_hub_download(REPO,p,repo_type='dataset',revision=rev));b=file.read_bytes();require(len(b)==by[p]['size'],'Source metadata size mismatch: '+p)
        h=sha(b);require(not by[p]['lfs_sha256'] or h==by[p]['lfs_sha256'],'Source metadata raw hash mismatch')
        receipts.append(dict(path=p,bytes=len(b),sha256=h));contents[p]=b
    declared=json.loads(contents['summary.json']);require(declared.get('total_samples')==400 and declared.get('total_image_files')==1883,'Published inventory changed; inspect revised release')
    idx_summary,comp,groups=media_index(files,known)
    require(idx_summary['image_files']==1883,'Media inventory differs from published 1883 files')
    schemas={};match={}
    for s in SCENARIOS:
        rows=[json.loads(line) for line in contents[f'{s}/dialogue/data.jsonl'].splitlines() if line.strip()]
        require(len(rows)==100 and all(isinstance(r,dict) for r in rows),'Expected 100 dictionary dialogues: '+s)
        schemas[s]=history_shape(rows)
        ids={g[1] for g in groups if g[0]==s}
        matches={}
        for k in ID_NAMES:
            n=sum(isinstance(r.get(k),str) and r[k] in ids for r in rows)
            if n:matches[k]=n
        match[s]=dict(dialogue_rows=len(rows),matching_directory_id_fields=matches)
    card=getattr(info,'card_data',None);license_value=getattr(card,'license',None) if card is not None else None
    if license_value is not None and not isinstance(license_value,(str,list)):license_value=str(license_value)
    summary=dict(repository=REPO,revision=rev,declared_card_license=license_value,published_dialogues=400,metadata_files_downloaded_or_cached=len(needed),metadata_bytes=sum(x['bytes'] for x in receipts),media_files_downloaded=0,dialogue_directory_binding=match,**idx_summary)
    return summary,dict(metadata_receipts=receipts,repository_files=files,provisional_components=comp,schemas=schemas)

def self_test():
    base=dict(exact_prefix=True,unique_images=2,image_occurrences=2,sessions=2,turns=12,visual_question_indices=[{'task':'VU','question_index':0}],image_paths=['a','b'])
    cps=[dict(component_id=c,member_ids=[c,c+'2'],known_overlap_parent_ids=[c] if c=='P' else [],excluded_by_known_overlap=c=='P') for c in ('S','P','F')]
    rr=[dict(base,sample_id='S2',checkpoint_id='0',source_path='agent/embodied/s.json'),dict(base,sample_id='P2',checkpoint_id='0',source_path='lifelong/project/p.json'),dict(base,sample_id='F',checkpoint_id='0',source_path='agent/gui/f.json'),dict(base,sample_id='F2',checkpoint_id='0',source_path='agent/embodied/f.json')]
    c,z=wma_inventory(rr,cps,{'a':{'rgb_sha256':'a'},'b':{'rgb_sha256':'b'}},{'S'});require(len(c)==2 and z['unique_components_across_domains']==1 and z['cross_domain_components']==1,'Whole component/domain dedup failure')
    class Guard(dict):
        def __getitem__(self,k):
            require(k not in ('question','answer','qa','evaluation'),'QA value dereference');return super().__getitem__(k)
        def get(self,k,*a):
            require(k not in ('question','answer','qa','evaluation'),'QA value dereference');return super().get(k,*a)
    z=history_shape([Guard(dialogue=[Guard(role='user',content='PRIVATE',question='SECRET')],qa=[{'answer':'SECRET'}])]);require(b'PRIVATE' not in canon(z) and b'SECRET' not in canon(z),'Text exported')
    a,b,c='a'*64,'b'*64,'c'*64
    def f(sc,i,j,h=None,g=None):return dict(path=f'{sc}/images/{i}/{j}.png',lfs_sha256=h,git_blob_id=g)
    fs=[f(SCENARIOS[0],'a',1,a),f(SCENARIOS[1],'b',1,a),f(SCENARIOS[1],'b',2,b),f(SCENARIOS[2],'c',1,b),f(SCENARIOS[3],'d',1,c)]
    z,_,_=media_index(fs,{a});require(z['metadata_components']==2 and z['known_prior_raw_overlap_components']==1 and z['remaining_metadata_components_upper_bound']==1,'Raw overlap transitive exclusion failure')
    z,_,_=media_index([f(SCENARIOS[0],'x',1,None,'d'*40),f(SCENARIOS[1],'y',1,None,'d'*40)],set());require(z['metadata_components']==1,'Git blob identity union failure')
    return dict(status='step33_fresh_source_intake_self_test_passed',whole_component_exclusion=True,domain_dedup=True,qa_guard=True,raw_overlap_transitive=True,git_blob_identity=True,model_calls=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','intake']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();root=a.root.resolve()
    if a.action=='self-test':print(json.dumps(self_test(),indent=2));return
    out=root/OUT;require(not out.exists(),'Preserve existing source intake');cand,wma,known=local(root)
    # Publish useful local result even before attempting online intake.
    print(json.dumps(dict(stage='local_worldmemarena',**wma),indent=2),flush=True)
    y,priv=source(known)
    summary=dict(status='step33_fresh_source_intake_complete',worldmemarena=wma,yanami=y,scout_pin=OLD_PIN,script_sha256=digest(__file__),cohort_selected=0,model_calls=0,qa_text_values_dereferenced=0,context_fit_audited=False,raw_media_bytes_verified=False,complete_prior_exposure_certified=False,calibration_test_exchangeability_established=False,planning_only={'development':20,'calibration':40,'test':40},decision='Source feasibility only. YANAMI DSU is a separate multi-turn, not multi-session, scope. Do not mix with WorldMemArena calibration/test or claim eligible components yet.')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir()
        for name,value in [('summary.json',summary),('wma_candidates_private.json',cand),('yanami_source_metadata_private.json',priv)]: (d/name).write_bytes(canon(value))
        (d/'manifest.json').write_bytes(canon({f.name:digest(f) for f in sorted(d.iterdir())}));d.rename(out)
    print(json.dumps(dict(summary,source_intake_manifest_sha256=digest(out/'manifest.json'),yanami_schema_shapes=priv['schemas']),indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
