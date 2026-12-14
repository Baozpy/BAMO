#!/usr/bin/env python3
"""Step31A.4a: partial, provenance-pinned prior exposure audit + coverage inventory.
Does not certify complete prior exposure coverage, select cohort, or call models.
No Step26D traversal, no prior reward/QA reads, no network requests.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, re, sys, tempfile
from pathlib import Path, PurePosixPath

MEDIA_SCRIPT='aac1ec236ce99645cb8a960dddd41393126aecd334173dc6b6ee29451c4d0323'
MEDIA_PIN='9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0'
PLAN_PIN='8511eb5e667711eb48ac21c0b6e5ed2335f4ce50f744becd6d88a4aa20cb897f'
PRE28_SCRIPT='b2c7d588411f451ed2f4af6076b7c106b776e2678755a0bcbf19fdf41022f355'
PRE28_PIN='8936270e5ef85119ea1989b4ca8a80282c96aea558019d9de76f107048be6dda'
PRE28=Path('results/step28/history_preflight_v1')
OUT=Path('results/step31/worldmemarena_prior_scope_v1')
ZERO=dict(model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0)
TEXT_RULE='SHA256(b"SessionTextv1\\0" + canonical JSON array of sessions, each a list of exact turn content strings; retain session boundaries and order, ignore source-specific role names/timestamps/media identifiers). Exact full history or official prefix vs Step28 full preflight histories; not semantic similarity.'


def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p): return json.loads(Path(p).read_bytes())
def emit(x): print(json.dumps(x,ensure_ascii=False,indent=2),flush=True)

def load_module(name,p,pin):
    require(digest(p)==pin,'Script pin mismatch: '+str(p))
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def safe(s):
    require(isinstance(s,str) and bool(s) and '\\' not in s and '\x00' not in s,'Invalid relative path')
    p=PurePosixPath(s)
    # Keep the Step26D deny rule for directory names and ordinary filenames.
    # Only the basename of a strictly shaped content-addressed asset may
    # contain the hex substring 26d; it is not a stage identifier.
    content_asset = re.fullmatch(r'assets/[a-f0-9]{64}\.(jpg|png|webp)', s) is not None
    guarded_parts = p.parts[:-1] if content_asset else p.parts
    require(not p.is_absolute() and '..' not in p.parts and str(p)==s and all('26d' not in x.lower() for x in guarded_parts),'Unsafe or prohibited path: '+s)
    return s

def file_from_manifest(d,m,k):
    k=safe(k);p=d/k
    require(k in m and p.is_file() and p.resolve().is_relative_to(d.resolve()),'Missing or escaped manifest member: '+k)
    require(digest(p)==m[k],'Manifest member mismatch: '+k)
    return p

def text_hash(sessions,turn_key):
    content=[]
    require(isinstance(sessions,list) and bool(sessions),'Invalid sessions')
    for s in sessions:
        turns=s[turn_key];require(isinstance(turns,list),'Invalid turns')
        seq=[]
        for t in turns:
            v=t['content'];require(isinstance(v,str),'Invalid history content');seq.append(v)
        content.append(seq)
    return sha(b'SessionTextv1\0'+canon(content))

def fingerprints_for_parent(parents,hashes):
    return {p['sample_id']:{k:{hashes[x][k] for x in p['image_paths']} for k in ('raw_sha256','rgb_sha256')} for p in parents}

def classify(comps,rows,parent_fps,prior_raw,prior_rgb,prior_text,world_text,hashes):
    # Full parent media + full history / official exact-prefix text comparisons.
    by_parent={};match_sources=collections.Counter();flagged=[]
    for sid,fps in parent_fps.items():
        raw=sorted(fps['raw_sha256'] & set(prior_raw));rgb=sorted(fps['rgb_sha256'] & set(prior_rgb));txt=sorted(set(world_text[sid]) & set(prior_text))
        sources=sorted({s for h in raw for s in prior_raw[h]}|{s for h in rgb for s in prior_rgb[h]}|{s for h in txt for s in prior_text[h]})
        if sources:
            by_parent[sid]=dict(raw_matches=raw,rgb_matches=rgb,text_matches=txt,sources=sources);match_sources.update(sources)
    eligible={r['sample_id'] for r in rows if r['eligible']}
    # Candidate count without silently changing eligibility. A conservative
    # duplicate-RGB exclusion sensitivity is reported but NOT adopted here.
    eligible_no_alias=set()
    for r in rows:
        if not r['eligible']:continue
        q=len({hashes[x]['rgb_sha256'] for x in r['image_paths']})
        require(2<=q<=5 and q<=r['unique_images'],'Unexpected distinct RGB count')
        if q!=r['unique_images']:
            flagged.append(dict(sample_id=r['sample_id'],checkpoint_id=r['checkpoint_id'],distinct_paths=r['unique_images'],distinct_rgb=q))
        else:eligible_no_alias.add(r['sample_id'])
    out=[]
    for c in comps:
        members=set(c['member_ids']);hits=sorted(members&set(by_parent));good=sorted(members&eligible)
        out.append(dict(component_id=c['component_id'],member_ids=c['member_ids'],eligible_parent_ids=good,known_overlap_parent_ids=hits,excluded_by_known_overlap=bool(hits),remaining_eligible=bool(good) and not hits,remaining_eligible_if_alias_mismatch_excluded=bool(members&eligible_no_alias) and not hits))
    stats=dict(known_overlap_parents=len(by_parent),known_overlap_parent_counts_by_source=dict(sorted(match_sources.items())),known_overlap_components=sum(c['excluded_by_known_overlap'] for c in out),eligible_components_excluded_by_known_overlap=sum(c['excluded_by_known_overlap'] and bool(c['eligible_parent_ids']) for c in out),remaining_eligible_components_known_scope_only=sum(c['remaining_eligible'] for c in out),remaining_eligible_components_if_alias_mismatch_excluded=sum(c['remaining_eligible_if_alias_mismatch_excluded'] for c in out),eligible_checkpoint_rgb_count_mismatches=len(flagged))
    return out,by_parent,flagged,stats

def prior28(root,media):
    # Read only manifest-pinned histories and original images, not allocations,
    # annotations, prior QA, reward ledgers, or model output files.
    d=root/PRE28;require(digest(d/'manifest.json')==PRE28_PIN,'Step28 manifest pin mismatch')
    m=read(d/'manifest.json');s=read(file_from_manifest(d,m,'summary.json'))
    require(s['status']=='history_media_preflight_complete' and s['histories']==67,'Unexpected Step28 preflight summary')
    entries=sorted(k for k in m if re.fullmatch(r'histories/br\d{3}\.json',k))
    require(len(entries)==67,'Step28 history coverage mismatch')
    raw={};rgb=set();text=set();n=0
    for k in entries:
        h=read(file_from_manifest(d,m,k));text.add(text_hash(h['sessions'],'turns'))
        for im in h['images']:
            n+=1;rel=im['original_asset'];require(re.fullmatch(r'assets/[a-f0-9]{64}\.(jpg|png|webp)',rel) is not None,'Unexpected original asset')
            v=im['sha256'];require(rel.split('/')[-1].split('.')[0]==v,'Original asset name/hash mismatch')
            if v not in raw:
                p=file_from_manifest(d,m,rel);b=p.read_bytes();require(len(b)==im['original_bytes'] and sha(b)==v,'Step28 original asset mismatch')
                f=media.fingerprint(b);raw[v]=f['rgb_sha256'];rgb.add(f['rgb_sha256'])
            else:require(m[rel]==v,'Duplicate original asset manifest mismatch')
    require(n==s['image_paths'] and len(raw)==s['distinct_original_hashes'],'Step28 original image coverage mismatch')
    return set(raw),rgb,text,dict(histories=len(entries),image_slots=n,unique_raw=len(raw),unique_rgb=len(rgb),unique_text_hashes=len(text),manifest_sha256=PRE28_PIN)

def world_text_hashes(root,media,old,rows,parents):
    # Pinned cached JSON, same revision, no downloads. No access to QA payloads.
    from huggingface_hub.constants import HF_HUB_CACHE
    snap=Path(HF_HUB_CACHE).expanduser()/'datasets--LCZZZZ--WorldMemArena'/'snapshots'/media.REV
    source=old.read(root/media.INV/'source_files.json')
    require(len(source)==461,'World source coverage mismatch')
    by_source={p['source_path']:p['sample_id'] for p in parents};prefix_lengths=collections.defaultdict(set)
    for r in rows:
        if r['exact_prefix']:prefix_lengths[r['sample_id']].add(r['covered_session_count'])
    result={}
    for entry in source:
        rel=safe(entry['path']);require(rel in by_source,'Unknown source path')
        b=(snap/rel).read_bytes();require(len(b)==entry['bytes'] and sha(b)==entry['sha256'],'World source pin mismatch')
        r=json.loads(b);sid=r['sample_id'];require(sid==by_source[rel] and sid not in result,'Parent mismatch');sessions=r['sessions']
        lengths=prefix_lengths[sid]|{len(sessions)};require(all(0<x<=len(sessions) for x in lengths),'Invalid prefix lengths')
        result[sid]={text_hash(sessions[:n],'dialogue') for n in lengths}
    require(set(result)=={p['sample_id'] for p in parents},'World text coverage mismatch')
    return result

def directory_receipt(root):
    # Names only, no recursion or arbitrary JSON reads; don't inspect Step26D.
    out={}
    for rel in ('data','data/mmdu','data/memgallery','results','results/memgallery','results/mmdu_reward','results/step28'):
        p=root/rel
        if not p.is_dir() or p.is_symlink():out[rel]=dict(present=False);continue
        names=[]
        for child in sorted(p.iterdir()):
            if '26d' in child.name.lower() or child.is_symlink():continue
            if child.is_dir():names.append(child.name)
        out[rel]=dict(present=True,child_directories=names)
    return out

def audit(root):
    require(not (root/OUT).exists(),'Preserve existing prior-scope directory')
    media=load_module('wma_media_pinned',root/'experiments/step31/audit_step31_worldmemarena_media.py',MEDIA_SCRIPT)
    old,parents,rows,comps,refs,prefix=media.inputs(root)
    old.verify_dir(root/media.PLAN,PLAN_PIN);old.verify_dir(root/media.OUT,MEDIA_PIN)
    s=old.read(root/media.OUT/'summary.json')
    for k,v in dict(status='worldmemarena_media_components_ready_prior_exposure_pending',revision=media.REV,plan_manifest_sha256=PLAN_PIN,script_sha256=MEDIA_SCRIPT,media_paths_hashed=15595,source_bytes_hashed=9875989838,media_components=232,eligible_media_components=54,media_gate_passed=True,prior_exposure_audited=False,context_fit_audited=False,**ZERO).items():require(s.get(k)==v,'Media receipt mismatch: '+k)
    hashes=old.read(root/media.OUT/'media_hashes_private.json');merged=old.read(root/media.OUT/'components_private.json')
    recomputed,counts=media.merge(parents,comps,refs,hashes);require(recomputed==merged and counts==s['cross_parent_duplicate_hash_groups'],'Component recomputation mismatch')
    require(set(hashes)==set(refs),'Incomplete media coverage')
    pre=load_module('step28_preflight_pinned',root/'experiments/step28/prepare_step28_history_preflight.py',PRE28_SCRIPT)
    earlier,pins,coverage=pre.prior_hashes(root)
    raw28,rgb28,text28,c28=prior28(root,media)
    # The historic function returns a verified union (not per-source hash sets).
    # Label this union honestly; don't infer which earlier pool matched.
    raw=collections.defaultdict(set);rgb=collections.defaultdict(set);text=collections.defaultdict(set)
    for h in earlier:raw[h].add('H9_H10b_H11d_H12_union')
    for h in raw28:raw[h].add('Step28_preflight_67')
    for h in rgb28:rgb[h].add('Step28_preflight_67')
    for h in text28:text[h].add('Step28_preflight_67')
    world=world_text_hashes(root,media,old,rows,parents)
    c,match,flagged,stats=classify(merged,rows,fingerprints_for_parent(parents,hashes),raw,rgb,text,world,hashes)
    expected=old.read(root/media.OUT/'checkpoint_rgb_diagnostic_private.json')
    require(flagged==expected,'RGB alias diagnostics mismatch')
    require(stats['remaining_eligible_components_known_scope_only']<=54,'Overlap gate monotonicity violation')
    dirs=directory_receipt(root)
    summary=dict(status='worldmemarena_prior_scope_ready_coverage_review_pending',media_manifest_sha256=MEDIA_PIN,plan_manifest_sha256=PLAN_PIN,prior_step28_preflight=c28,prior_earlier_raw_hash_counts=coverage,prior_earlier_manifest_pins=pins,prior_earlier_raw_union=len(earlier),prior_total_raw_union=len(raw),prior_total_rgb_union=len(rgb),prior_total_text_union=len(text),world_parents_text_checked=len(world),text_hash_rule=TEXT_RULE,**stats,prior_exposure_audited=False,context_fit_audited=False,gate_locked=False,coverage_limitations=['H9/H10b/H11d/H12: verified original raw hashes only; decoded RGB and cross-source history coverage not yet established.','Step28: all 67 prepared histories and original assets checked; exact session-bounded text hashes ignore role names and timestamps.','Early MMDU and other development/test artifacts: coverage not yet established. Directory listing is discovery only, not evidence of exposure.','No Step26D access; no semantic/near-duplicate or model-training independence claims.','RGB path-alias mismatch sensitivity is diagnostic only; no checkpoint eligibility change.'],**ZERO,script_sha256=digest(__file__))
    if stats['remaining_eligible_components_known_scope_only']<30:summary['status']='insufficient_components_after_known_prior_overlap'
    mh=old.write_dir(root/OUT,{'summary.json':summary,'known_overlap_parents_private.json':match,'components_private.json':c,'rgb_alias_diagnostic_private.json':flagged,'local_coverage_discovery_private.json':dirs})
    # Only directory names, counts, and hashes; no raw history or QA text.
    return dict(summary,local_coverage_discovery=dirs,prior_scope_manifest_sha256=mh)

def self_test():
    class Guard(dict):
        def __getitem__(self,k):
            require(k not in {'question','answer','evidence','caption','memory_points'},'QA access');return super().__getitem__(k)
    a=[Guard(turns=[Guard(content='private-a'),Guard(content='private-b')])]
    b=[Guard(dialogue=[Guard(content='private-a'),Guard(content='private-b')])]
    h=text_hash(a,'turns');require(h==text_hash(b,'dialogue'),'Cross-schema history hash mismatch')
    require(h!=text_hash([Guard(dialogue=[Guard(content='private-b'),Guard(content='private-a')])],'dialogue'),'Order lost')
    require(h!=text_hash([Guard(dialogue=[Guard(content='private-a')]),Guard(dialogue=[Guard(content='private-b')])],'dialogue'),'Session boundaries lost')
    parents={'A':{'raw_sha256':{'rA'},'rgb_sha256':{'pA'}},'B':{'raw_sha256':{'rB'},'rgb_sha256':{'pB'}},'C':{'raw_sha256':{'rC'},'rgb_sha256':{'pC'}},'D':{'raw_sha256':{'rD'},'rgb_sha256':{'pD'}}}
    comps=[dict(component_id='1',member_ids=['A','B']),dict(component_id='2',member_ids=['C']),dict(component_id='3',member_ids=['D'])]
    hashes={'a':{'rgb_sha256':'pA'},'b':{'rgb_sha256':'pB'},'c':{'rgb_sha256':'pC'},'d':{'rgb_sha256':'pC'}}
    rows=[dict(sample_id='A',checkpoint_id='q1',eligible=True,image_paths=['a','b'],unique_images=2),dict(sample_id='C',checkpoint_id='q2',eligible=True,image_paths=['a','c','d'],unique_images=3),dict(sample_id='D',checkpoint_id='q3',eligible=True,image_paths=['a','b'],unique_images=2)]
    c,match,flag,s=classify(comps,rows,parents,{'rB':{'prior_raw'}},{},{h:{'prior_text'}},{'A':set(),'B':set(),'C':set(),'D':{h}},hashes)
    require(c[0]['excluded_by_known_overlap'] and c[0]['known_overlap_parent_ids']==['B'],'Ineligible bridge exposure not propagated')
    require(c[2]['excluded_by_known_overlap'] and s['remaining_eligible_components_known_scope_only']==1,'History exclusion failed')
    require(s['remaining_eligible_components_if_alias_mismatch_excluded']==0 and len(flag)==1,'Alias sensitivity failed')
    # Regression: the real failing asset basename is a SHA256, not Step26D.
    actual = 'assets/4955e0aa7430f019510c93ab5c02fc42926d62543a08c6f9ce83c329cd829b92.jpg'
    require(safe(actual)==actual,'Legitimate content-addressed asset rejected')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);(d/'assets').mkdir()
        # Deterministic synthetic bytes whose digest includes the same substring.
        for i in range(100000):
            b=f'asset-regression-{i}'.encode();h2=sha(b)
            if '26d' in h2:break
        else:raise AssertionError('Could not construct regression fixture')
        rel=f'assets/{h2}.jpg';(d/rel).write_bytes(b)
        require(file_from_manifest(d,{rel:h2},rel).read_bytes()==b,'Manifest-pinned asset rejected')
        try:file_from_manifest(d,{rel:'0'*64},rel)
        except ValueError:pass
        else:raise AssertionError('Invalid asset hash accepted')
    for x in ('../bad','results/step26D/x','/etc/passwd',
              'assets/step26D.jpg','step26D/'+actual,
              'assets/step26D/'+actual.split('/')[-1],
              'assets/../'+actual, 'assets/26d.jpg'):
        try:safe(x)
        except ValueError:pass
        else:raise AssertionError('Unsafe path accepted')
    require('private-a' not in json.dumps([c,match,flag,s]),'History text leak')
    return dict(status='worldmemarena_prior_scope_self_test_passed',cross_schema_text_hash=True,session_order_preserved=True,ineligible_bridge_excluded=True,history_match_excluded=True,alias_sensitivity=True,path_guard=True,content_hash_26d_regression=True,manifest_hash_guard=True,step26d_still_blocked=True,**ZERO)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['self-test','audit']);p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();t=self_test()
    emit(t if a.action=='self-test' else audit(a.root.resolve()))

if __name__=='__main__':main()
