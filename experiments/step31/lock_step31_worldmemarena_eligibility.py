#!/usr/bin/env python3
"""Step31A.4c: lock bounded known-overlap and RGB-alias eligibility rules.
Recompute from pinned receipts and cached source histories. No QA payload,
model calls, media download, selection or modification of previous artifacts.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, re, sys, tempfile
from pathlib import Path

COVERAGE=Path('results/step31/worldmemarena_prior_coverage_v1')
COVERAGE_PIN='667e4372e738eb2518afef5934ff923b7ef46cc4a137474cf878329d0fddd370'
COVERAGE_SCRIPT='0a212201eaa65f9c80882061639abd2df9a6671566eec2eeff746b65597366ca'
PRIOR_PIN='5290f8370e99578169c2d173654c7367abf1bcdb7e3b91da41e6bd37a9279ca9'
MEDIA_PIN='9105f57a89928e12ef8a8eddeef5094c91c6f086b48a789a7bf4f3735aeaa0a0'
PLAN_PIN='8511eb5e667711eb48ac21c0b6e5ed2335f4ce50f744becd6d88a4aa20cb897f'
OUT=Path('results/step31/worldmemarena_eligibility_lock_v1')
ZERO=dict(model_calls=0,reward_calls_authorized=0,qa_text_fields_accessed=0,history_text_exported=False,cohort_selected=0)
ALIAS_POLICY='Exclude checkpoint when distinct source paths differ from distinct RGB content. Preserve repeated occurrences of same path. Do not remove whole component solely for alias mismatch. No eligibility change in original inventory.'

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def read(p):return json.loads(Path(p).read_bytes())
def dump(p,v):p.write_text(json.dumps(v,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def emit(v):print(json.dumps(v,ensure_ascii=False,indent=2),flush=True)
def verify(d,pin):
    require(d.is_dir() and not d.is_symlink(),'Missing or symlinked receipt directory')
    p=d/'manifest.json';require(p.is_file() and not p.is_symlink() and digest(p)==pin,'Manifest pin mismatch: '+str(d))
    m=read(p);require(isinstance(m,dict) and set(m)=={x.name for x in d.iterdir() if x.name!='manifest.json'},'Unexpected receipt members')
    for k,h in m.items():
        require(isinstance(k,str) and Path(k).name==k and k not in ('','.','..') and isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h),'Invalid manifest member')
        f=d/k;require(f.is_file() and not f.is_symlink() and digest(f)==h,'Member mismatch: '+k)
    return m

def load(name,p,pin):
    require(digest(p)==pin,'Script pin mismatch: '+str(p))
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def candidate_rows(rows,components,flags):
    allkeys=[(r['sample_id'],r['checkpoint_id']) for r in rows]
    require(len(allkeys)==len(set(allkeys)),'Duplicate checkpoint keys')
    bad={(r['sample_id'],r['checkpoint_id']) for r in flags}
    require(len(bad)==len(flags),'Duplicate alias flags')
    eligible={(r['sample_id'],r['checkpoint_id']) for r in rows if r['eligible']}
    require(bad<=eligible,'Alias flag outside original eligible pool')
    allmembers=[p for c in components for p in c['member_ids']]
    require(len(allmembers)==len(set(allmembers)),'Overlapping component partition')
    require({p for p,_ in allkeys}<=set(allmembers),'Parent missing from partition')
    parent_to_comp={}
    for c in components:
        require(bool(c['known_overlap_parent_ids'])==c['excluded_by_known_overlap'],'Overlap policy mismatch')
        require(set(c['known_overlap_parent_ids'])<=set(c['member_ids']),'Overlap outside component')
        require(set(c['eligible_parent_ids'])==set(c['member_ids'])&{p for p,_ in eligible},'Component eligibility mismatch')
        if not c['excluded_by_known_overlap']:
            for p in c['eligible_parent_ids']:parent_to_comp[p]=c['component_id']
    out=[]
    for r in rows:
        p,k=r['sample_id'],r['checkpoint_id']
        if not r['eligible'] or p not in parent_to_comp or (p,k) in bad:continue
        require(r['exact_prefix'] and r['structural_eligible'] and 2<=r['unique_images']<=5 and 2<=r['sessions'] and 12<=r['turns'] and r['unique_images']<=r['image_occurrences']<=8,'Structural contract violation')
        qs=r['visual_question_indices'];ids=[q['question_index'] for q in qs]
        require(ids and len(ids)==len(set(ids)) and all(type(i) is int and 0<=i<r['qa_count'] for i in ids) and all(q['task'] in ('VFR','VS','VU','CMR') for q in qs),'Invalid visual metadata')
        # Preserve source ordering. Include metadata only, not question text.
        out.append(dict(sample_id=p,checkpoint_id=k,component_id=parent_to_comp[p],source_path=r['source_path'],covered_session_count=r['covered_session_count'],sessions=r['sessions'],turns=r['turns'],unique_images=r['unique_images'],image_occurrences=r['image_occurrences'],image_paths=r['image_paths'],history_sha256=r['history_sha256'],visual_question_indices=qs))
    return out

def projection(rows):return [{k:r[k] for k in ('sample_id','checkpoint_id','component_id')} for r in rows]

def self_test():
    base=dict(eligible=True,exact_prefix=True,structural_eligible=True,unique_images=2,sessions=2,turns=12,image_occurrences=3,visual_question_indices=[{'question_index':0,'task':'VFR'}],qa_count=1,source_path='agent/gui/a.json',covered_session_count=2,image_paths=['a','b'],history_sha256='a'*64)
    rows=[dict(base,sample_id='A',checkpoint_id='1'),dict(base,sample_id='A',checkpoint_id='2'),dict(base,sample_id='B',checkpoint_id='1'),dict(base,sample_id='C',checkpoint_id='1',eligible=False)]
    cc=[dict(component_id='x',member_ids=['A'],eligible_parent_ids=['A'],known_overlap_parent_ids=[],excluded_by_known_overlap=False),dict(component_id='y',member_ids=['B','C'],eligible_parent_ids=['B'],known_overlap_parent_ids=['C'],excluded_by_known_overlap=True)]
    out=candidate_rows(rows,cc,[dict(sample_id='A',checkpoint_id='1')]);require(projection(out)==[dict(sample_id='A',checkpoint_id='2',component_id='x')],'Alias / bridge exclusion failure')
    require(out[0]['image_occurrences']==3 and out[0]['unique_images']==2,'Repeated path occurrence count changed')
    try:candidate_rows(rows+rows[:1],cc,[])
    except ValueError:pass
    else:raise AssertionError('Duplicate checkpoint accepted')
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);dump(d/'summary.json',{'ok':True});dump(d/'manifest.json',{'summary.json':digest(d/'summary.json')});pin=digest(d/'manifest.json');verify(d,pin);dump(d/'summary.json',{'ok':False})
        try:verify(d,pin)
        except ValueError:pass
        else:raise AssertionError('Tampered receipt accepted')
    return dict(status='worldmemarena_eligibility_lock_self_test_passed',alias_checkpoint_only=True,ineligible_bridge_whole_component=True,repeated_occurrence_preserved=True,duplicate_checkpoint_rejected=True,manifest_tamper_rejected=True,**ZERO)

def lock(root):
    require(not (root/OUT).exists(),'Preserve existing eligibility lock')
    cov=load('coverage_pinned',root/'experiments/step31/audit_step31_worldmemarena_prior_coverage_v2.py',COVERAGE_SCRIPT)
    p=cov.load_module('prior_scope_pinned',cov.local(root,'experiments/step31/audit_step31_worldmemarena_prior_scope_v2.py'),cov.PRIOR_SCRIPT)
    media=p.load_module('media_pinned',root/'experiments/step31/audit_step31_worldmemarena_media.py',p.MEDIA_SCRIPT)
    old,parents,rows,comps,refs,prefix=media.inputs(root)
    verify(root/cov.PRIOR,PRIOR_PIN);verify(root/media.PLAN,PLAN_PIN);verify(root/media.OUT,MEDIA_PIN);verify(root/COVERAGE,COVERAGE_PIN)
    d=root/COVERAGE;s=read(d/'summary.json')
    expected=dict(status='worldmemarena_prior_coverage_ready_gate_review_pending',prior_scope_manifest_sha256=PRIOR_PIN,media_manifest_sha256=MEDIA_PIN,script_sha256=COVERAGE_SCRIPT,prior_total_raw_union=552,prior_total_rgb_union=465,prior_total_text_union=155,earlier_107_raw_with_verified_local_rgb=107,known_overlap_parents=0,known_overlap_components=0,remaining_eligible_components_known_scope_only=54,remaining_eligible_components_if_alias_mismatch_excluded=52,eligible_checkpoint_rgb_count_mismatches=3,candidate_checkpoints_after_proposed_alias_policy=82,candidate_components_after_proposed_alias_policy=52,proposed_alias_policy=ALIAS_POLICY,prior_exposure_audited=False,gate_locked=False,context_fit_audited=False,**ZERO)
    for k,v in expected.items():require(s.get(k)==v,'Coverage summary mismatch: '+k)
    hs=read(root/media.OUT/'media_hashes_private.json');merged=read(root/media.OUT/'components_private.json');recomputed,_=media.merge(parents,comps,refs,hs);require(recomputed==merged,'Media components mismatch')
    idx=read(d/'prior_hash_index_private.json');require(set(idx)=={'raw','rgb','text'},'Bad prior index')
    for k,n in [('raw',552),('rgb',465),('text',155)]:
        require(len(idx[k])==n and all(re.fullmatch('[a-f0-9]{64}',h) and isinstance(v,list) and v and all(isinstance(z,str) for z in v) for h,v in idx[k].items()),'Prior index mismatch: '+k)
    world=p.world_text_hashes(root,media,old,rows,parents)
    c,m,f,stats=p.classify(merged,rows,p.fingerprints_for_parent(parents,hs),idx['raw'],idx['rgb'],idx['text'],world,hs)
    require(c==read(d/'components_private.json') and m==read(d/'known_overlap_parents_private.json') and f==read(d/'rgb_alias_diagnostic_private.json'),'Prior classification mismatch')
    for k,v in stats.items():require(s.get(k)==v,'Recomputed statistic mismatch: '+k)
    kept=candidate_rows(rows,c,f);require(projection(kept)==read(d/'candidate_checkpoints_private.json'),'Candidate list mismatch')
    n=len({r['component_id'] for r in kept});require(len(kept)==82 and n==52,'Candidate count mismatch')
    protocol=old.read(root/old.LOCK/'protocol.json');selection=protocol['selection'];require(selection['primary_min_components']==30 and selection['primary_target_components']==48 and selection['cross_model_target_components']==24,'Selection thresholds changed')
    require(n>=selection['primary_min_components'],'Minimum cohort feasibility failed')
    limitation=dict(coverage_by_source=s['coverage_by_source'],coverage_gap_records=s['coverage_gap_records'],unparseable_metadata_receipts_detail=s['unparseable_metadata_receipts_detail'],coverage_limitations=s['coverage_limitations'],scope='Bounded available-artifact audit; recorded missing references, unrecognized receipts, and missing originals are accepted limitations, not evidence of independence. Prior source coverage is frozen as of this receipt. No model-training or semantic independence claim.')
    amendment=dict(protocol='bamo-step31-worldmemarena-bounded-eligibility-lock-v1',parent_protocol_manifest_sha256=old.DESIGN_MANIFEST,inventory_manifest_sha256=media.INV_PIN,media_manifest_sha256=MEDIA_PIN,prior_scope_manifest_sha256=PRIOR_PIN,prior_coverage_manifest_sha256=COVERAGE_PIN,prior_coverage_script_sha256=COVERAGE_SCRIPT,lock_script_sha256=digest(__file__),revision=media.REV,alias_policy=ALIAS_POLICY,prior_policy=protocol['source_rules']['previous_exposure_exclusion'],selection_rule=selection,unchanged='All budgets, policies, resource caps, primary endpoint, scoring and model constraints unchanged. Original inventory and prior receipts preserved. No official QA text or reward read; no model diagnostic authorized.',next_gate='Separate authorization for all-M nonreward model compatibility and context diagnostics; no final cohort selection before compatibility gate.',**ZERO)
    summary=dict(status='worldmemarena_bounded_eligibility_locked_context_preflight_pending',revision=media.REV,prior_coverage_manifest_sha256=COVERAGE_PIN,media_manifest_sha256=MEDIA_PIN,script_sha256=digest(__file__),prior_total_raw_union=552,prior_total_rgb_union=465,prior_total_text_union=155,known_overlap_parents=0,known_overlap_components=0,alias_checkpoints_excluded=len(f),candidate_checkpoints=len(kept),candidate_components=n,candidate_visual_question_indices=sum(len(r['visual_question_indices']) for r in kept),task_counts=dict(collections.Counter(q['task'] for r in kept for q in r['visual_question_indices'])),minimum_components=30,target_components=48,cross_model_target_components=24,gate_locked=True,known_scope_prior_exposure_audited=True,complete_prior_exposure_certified=False,context_fit_audited=False,context_diagnostic_calls_authorized=0,**ZERO)
    # Components can span domains, so report checkpoint counts by domain instead.
    summary['candidate_checkpoints_by_domain']=dict(collections.Counter('/'.join(r['source_path'].split('/')[:2]) for r in kept))
    mh=old.write_dir(root/OUT,{'summary.json':summary,'amendment.json':amendment,'coverage_limitations.json':limitation,'candidate_checkpoints_private.json':kept,'excluded_alias_checkpoints_private.json':f,'self_test.json':self_test()})
    return dict(summary,eligibility_manifest_sha256=mh)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock']);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args();t=self_test();emit(t if a.action=='self-test' else lock(a.root.resolve()))
if __name__=='__main__':main()
