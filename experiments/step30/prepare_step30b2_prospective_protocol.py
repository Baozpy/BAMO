#!/usr/bin/env python3
"""Freeze a prospective design and inventory MemLens 32K metadata only.
No generation calls, no QA content extraction, no image downloads, no cohort selection.
Source parsing necessarily loads records that contain QA; never access QA content,
evidence flags, answer-session IDs, captions, or URLs. Inventory is evaluator-private.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, re, tempfile, zipfile
from pathlib import Path, PurePosixPath

PINS = {
    'bamo/policies/reference_certificate.py': 'f667b4accd2b2874fdc81efa8599b4aaf2128ed15647f1743883ab24e9f530f4',
    'bamo/policies/utility_proposal.py': 'c3a3ed6a63cfcff9242468778cf3481ff36ae4cce3130de86acb2bc2f0166871',
    'bamo/policies/counterfactual_acquisition.py': '252e19b3faf7ed21af354e14aff8ce35ab3e201ff6f15f6a7619786ca30b99bb',
    'bamo/policies/budget_allocator.py': '82d0f4d93163f1ac3955d5a8ca20159bb4697ea6fd9c1b5eaea35585f165d39d',
    'experiments/step30/replay_step30b_strong_baselines.py': 'a6c04aea298724ae614217c85805ee7e0275a2a4cb3db485de55a84851a11159',
}
ARCHIVE_SHA = 'e10eb95c5f60979ed1825cd90d6bdc2ffcf3ac05ea4916eb44d69a7c824e8fe8'
ARCHIVE_MANIFEST = 'cccefeb1b7597496743e628f96dbb834e8fc3a182fd62edad10c164fbee18af3'
LOCK = Path('results/step30/prospective_protocol_v1')
INV = Path('results/step31/memlens_inventory_v1')
REPO = 'xiyuRenBill/MEMLENS'
FILE = 'dataset_32k.json'
SEED = 'BAMO-STEP31-2026-12-09-v1'
POLICIES = ['fixed_reference','max_bytes','max_coverage_quality','singleton_robust',
            'reference_directed/gated','reference_directed/ungated',
            'exploration_only/gated','exploration_only/ungated',
            'coupled_expected_shared/gated','coupled_expected_shared/ungated']

def check(ok, message):
    if not ok: raise ValueError(message)
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(p): return sha(Path(p).read_bytes())
def canonical(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(p): return json.loads(Path(p).read_bytes())
def emit(x): print(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def write_dir(out, contents):
    check(not out.exists(),f'Output already exists; preserve it: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d=Path(tmp)/'payload';d.mkdir()
        for k,v in contents.items(): dump(d/k,v)
        dump(d/'manifest.json',{p.name:digest(p) for p in sorted(d.iterdir())})
        d.rename(out)
    return digest(out/'manifest.json')
def verify_dir(d):
    m=read(d/'manifest.json');check(set(m)=={p.name for p in d.iterdir() if p.name!='manifest.json'},'Unexpected directory members')
    for k,h in m.items(): check(digest(d/k)==h,'Directory member mismatch: '+k)
    return digest(d/'manifest.json')
def verify_pins(root):
    for f,h in PINS.items(): check((root/f).is_file() and digest(root/f)==h,'Pinned file missing or changed: '+f)
def verify_archive(path):
    check(digest(path)==ARCHIVE_SHA,'Step30B local archive SHA mismatch')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'ZIP CRC failure');m=json.loads(z.read('manifest.json'))
        check(sha(z.read('manifest.json'))==ARCHIVE_MANIFEST,'Manifest pin mismatch')
        check(len(m)==6 and set(z.namelist())==set(m)|{'manifest.json'},'Unexpected ZIP members')
        for f,h in m.items():check(sha(z.read(f))==h,'ZIP member mismatch: '+f)
        s=json.loads(z.read('summary.json'))
        check(s['status']=='step30b_strong_baselines_complete' and s['budget_policy_rows']==68400 and s['baseline_gate_matches']==3600 and s['model_calls']==0,'Incomplete baseline audit')
    return {'archive_sha256':ARCHIVE_SHA,'manifest_sha256':ARCHIVE_MANIFEST,'members_verified':len(m)}
def protocol():
    return dict(protocol='bamo-step30b2-prospective-design-v1',status='design_locked_cohort_and_execution_pending',
        source_candidate={'repo':REPO,'file':FILE,'tier':'32K','revision':'resolve_and_pin_on_inventory','scope':'Full original history only; no truncation or evidence-based selection. Metadata inventory can fail; alternative source requires a separately recorded design amendment before any rewards.'},
        source_rules={'min_distinct_images':2,'max_distinct_images':5,'max_image_occurrences':8,'min_sessions':2,'min_turns':12,'one_record_per_overlap_component':True,'overlap_edges':['shared session ID','shared history hash','shared image path','raw image SHA256','decoded RGB SHA256'],'previous_exposure_exclusion':'Exclude known prior development/test history and image hashes, report exact prior coverage and limitations; no access to Step26D. Exclude an entire connected component when a prior overlap is detected. No claim of semantic or training-set independence.'},
        selection={'seed':SEED,'primary_target_components':48,'primary_min_components':30,'cross_model_target_components':24,'rule':'After structural, overlap and model-compatibility gates, select the minimum SHA256(seed|question_id) within each component; rank component representatives by same hash, take up to 48. If fewer than 30, halt. Cross-model subset is first 24 from a separate seed suffix |cross-model on primary cohort, locked before any QA rewards. All selected image support slots must pass annotation gate; no replacement after annotation lock. Halt and document if gate fails. No outcome-based exclusions.'},
        models={'primary':'qwen3.5:27b','primary_digest':'7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e','secondary_candidate':'different model family, e.g. Gemma 3 12B, actual installed tag/digest and native-image/context feasibility to be pinned before execution','secondary_scope':'same locked 24 histories, independent support outcomes and decisions, not a second independent cohort','num_ctx_initial':32768,'num_predict':512,'temperature':0,'seed':2026,'context_policy':'Full all-M nonreward context preflight on both models before cohort lock, only after a separate diagnostic authorization; shared compatible rendering/limits. A successful diagnostic is not proof of no truncation for every future request. Any changed context or model setting requires a recorded pre-reward amendment. Do not truncate or retry failed scored requests.'},
        algorithms={'implementation_pins':PINS,'primary':'original Step27 continuous BAMO','rho':0.5,'margin':1e-8,'tie_tolerance':1e-10,'quality':['D','L','M'],'quality_rule':'Step28 D omit image bytes; L/M max side 128/512 JPEG90 no upscale; full text and all repeated occurrences retained. Use exact serialized history plus image bytes. No QA-specific allocation. Replace source paths and original IDs by opaque image aliases in model and allocator inputs; never expose evidence flags or path roles.','budget_rule':'Three independent endpoint-based caps: C_D+floor((C_L-C_D)/2), C_L, C_L+floor((C_M-C_L)/2); equal weights. No BAMO-conditioned cap in primary analysis. Require distinct caps.','policies':POLICIES,'static_rules':'Use Step30B max_bytes and max_coverage_quality tie rules, Step27 coverage reference; zero evidence cost.','singleton_rule':'Step30B singleton_robust using paid anchors only; no adaptive evidence.','adaptive_traces':['reference_directed','exploration_only','coupled_expected_shared'],'adaptive_rules':'Step28/Step27 pinned selectors; independent reservation per round, shared cache only after independently selected requests; same logical cap; ungated and gated share each trace; no sharing across models/episodes.','support_rule':'One reviewed atomic visual fact per distinct image, exact binary correctness; 3q common paid anchors then min(8,eligible nonanchor cells) adaptive calls per trace; failed/ambiguous/length-terminated observation remains [0,1] and counts against cap. No retries.','oracle_rule':'No full reward matrix required or inferred. Support certificate conditional on observed label correctness and finite support set.'},
        metrics={'primary':'BAMO gated minus Singleton Robust, paired mean official QA correctness across three budgets then equal weight per selected independent component, primary model','secondary':['BAMO gated vs exploration gated (acquisition effect)','BAMO gated vs coupled gated','BAMO gated vs fixed reference','BAMO gated vs max bytes','BAMO gated vs max coverage quality','BAMO gated vs paired ungated','cross-model paired replication on locked subset','certified coverage and lower improvement on support tasks','memory bytes, logical evidence, physical calls, tokens, inference and selector wall time'],'scoring':'All decisions locked before reading official question/answer strings. Blind semantic rubric yes=1,no=0,uncertain=[0,1]. Second judge on all deduplicated official QA triples; preserve both verdicts. Shared exact request outcomes use one variable, never independently impute per policy. Primary judge and second judge model/version must be pinned before rewards. No retrospective override.','unknown_rule':'Report sharp min/max of paired linear accuracy contrasts by aggregating coefficients of each unique unknown request then choosing each endpoint; no dropping missing outcomes.','sampling_rule':'Episode/component-level bootstrap percentile 95% of the lower and upper paired bounds recomputed within each resample (shared unknown coefficients), 20000 draws fixed seed 20261209, report outer percentile envelope as exploratory sampling sensitivity; secondary descriptive unless multiplicity plan fixed in final execution lock. No statistical significance or population guarantee from positive finite-cohort bounds alone.','cost_rule':'Report independent cap curves and logical policy-level cost vs physical deduplicated execution cost separately; no claim of equal realized bytes.','interpretation':'Target cohort is resource-bounded design choice, not a power calculation. No outcome-dependent stopping or sample extension. Preserve negative results.'},
        resource_ceiling={'support_unique_upper_per_episode':39,'qa_unique_upper_per_episode':30,'primary_max_model_calls':48*69,'secondary_max_model_calls':24*69,'combined_max_model_calls_excluding_preflight':72*69,'model_calls_authorized':0,'reward_calls_authorized':0},
        restrictions=['No Step26D access','No modification of Step27/28','No new H9 tuning','No inference in this phase; context diagnostics and reward execution require separate authorizations','No new cohort claim at metadata stage'])
def lock(root,archive):
    verify_pins(root);audit=verify_archive(archive);p=protocol();p['baseline_archive']=audit;p['script_sha256']=digest(__file__)
    h=write_dir(root/LOCK,{'protocol.json':p});return {'status':p['status'],'manifest_sha256':h,'protocol_sha256':digest(root/LOCK/'protocol.json'),'baseline_archive':audit,'model_calls':0,'reward_calls_authorized':0}
def image_path(x):
    check(isinstance(x,str) and x and '\\' not in x,'Invalid image path')
    p=PurePosixPath(x);check(not p.is_absolute() and '..' not in p.parts,'Unsafe image path')
    if p.parts[0]=='release_images': p=PurePosixPath(*p.parts[1:])
    check(len(p.parts)>=2 and p.parts[0] in ('haystack_images','needle_images') and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'),'Unexpected image reference schema')
    return str(PurePosixPath('release_images')/p)
def inspect(r):
    qid=r['question_id'];typ=r['question_type'];sessions=r['haystack_sessions'];ids=r['haystack_session_ids'];dates=r['haystack_dates']
    check(isinstance(qid,str) and qid and isinstance(typ,str),'Invalid metadata')
    check(isinstance(sessions,list) and isinstance(ids,list) and isinstance(dates,list) and len(sessions)==len(ids)==len(dates),'Invalid sessions')
    check(all(isinstance(x,str) and x for x in ids) and all(isinstance(x,str) for x in dates),'Invalid session IDs/dates')
    hist=[];paths=[];turns=0;text_bytes=0
    for sid,date,session in zip(ids,dates,sessions):
        check(isinstance(session,list),'Unexpected session schema');st=[]
        for t in session:
            role=t['role'];content=t['content'];imgs=t.get('images',[])
            check(role in ('user','assistant') and isinstance(content,str) and isinstance(imgs,list),'Unexpected turn schema')
            refs=[image_path(i['file']) for i in imgs];paths.extend(refs);turns+=1;text_bytes+=len(content.encode())
            st.append([role,content,refs])
        hist.append([sid,date,st])
    n=len(set(paths));reasons=[]
    if not 2<=n<=5:reasons.append('unique_images_outside_2_5')
    if len(paths)>8:reasons.append('more_than_8_image_occurrences')
    if len(set(ids))<2:reasons.append('fewer_than_2_distinct_sessions')
    if turns<12:reasons.append('fewer_than_12_turns')
    return dict(question_id=qid,question_type=typ,history_sha256=sha(canonical(hist)),sessions=len(sessions),session_ids=sorted(set(ids)),turns=turns,text_bytes=text_bytes,unique_images=n,image_occurrences=len(paths),image_paths=sorted(set(paths)),structural_eligible=not reasons,reasons=reasons)
def components(rows):
    # All rows participate in grouping, even structurally ineligible bridge rows.
    parent=list(range(len(rows))); seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        keys=[('history',r['history_sha256'])]+[('session',v) for v in r['session_ids']]+[('image_path',v) for v in r['image_paths']]
        for k in keys:
            if k in seen:parent[find(i)]=find(seen[k])
            else:seen[k]=i
    g=collections.defaultdict(list)
    for i,r in enumerate(rows):g[find(i)].append(r)
    out=[]
    for v in g.values():
        ids=sorted(r['question_id'] for r in v);eligible=sorted(r['question_id'] for r in v if r['structural_eligible'])
        out.append(dict(component_id=sha(canonical(ids)),records=len(v),eligible_records=len(eligible),member_ids=ids,eligible_ids=eligible))
    return sorted(out,key=lambda r:r['component_id'])
def analyze(records):
    check(isinstance(records,list),'Source must be JSON array');rows=[inspect(r) for r in records]
    check(len({r['question_id'] for r in rows})==len(rows),'Duplicate question IDs');groups=components(rows);good=[r for r in rows if r['structural_eligible']];ng=sum(g['eligible_records']>0 for g in groups)
    s=dict(records=len(rows),structural_eligible=len(good),eligible_by_image_count=dict(collections.Counter(str(r['unique_images']) for r in good)),eligible_by_task=dict(collections.Counter(r['question_type'] for r in good)),exclusion_reasons=dict(collections.Counter(x for r in rows for x in r['reasons'])),metadata_components=len(groups),metadata_components_with_eligible_records=ng,largest_component=max((g['records'] for g in groups),default=0),status='metadata_inventory_ready_for_media_audit' if ng>=30 else 'insufficient_metadata_components',cohort_selected=0,qa_text_fields_accessed=0,model_calls=0,reward_calls_authorized=0,scope='Upper bound on independent components before raw/RGB and previous-exposure audit. Full history only. No official QA fields accessed; parser loads records with QA. No image download, no context-fit claim.')
    return rows,groups,s
def inventory(root):
    verify_pins(root);d=root/LOCK;mh=verify_dir(d);p=read(d/'protocol.json');check(p['script_sha256']==digest(__file__) and p['status']=='design_locked_cohort_and_execution_pending','Design/script mismatch');check(not (root/INV).exists(),'Preserve existing inventory')
    from huggingface_hub import HfApi,hf_hub_download
    revision=HfApi().dataset_info(REPO).sha;check(isinstance(revision,str) and re.fullmatch('[0-9a-f]{40}',revision),'No immutable revision')
    source=Path(hf_hub_download(REPO,FILE,repo_type='dataset',revision=revision));rows,groups,s=analyze(read(source));check(len(rows)==789,'Unexpected source row count; halt for explicit amendment')
    s.update(repo=REPO,revision=revision,source_file=FILE,source_sha256=digest(source),design_manifest_sha256=mh)
    h=write_dir(root/INV,{'summary.json':s,'records_private.json':rows,'components_private.json':groups});s['inventory_manifest_sha256']=h;return s
def selftest():
    class Guard(dict):
        def __getitem__(self,k):
            check(k not in {'question','answer','reference_answer','answer_session_ids','has_answer','blip_caption','image_url'},'Prohibited field access');return super().__getitem__(k)
        def get(self,k,*a):
            check(k not in {'question','answer','reference_answer','answer_session_ids','has_answer','blip_caption','image_url'},'Prohibited field access');return super().get(k,*a)
    def make(q,ids,paths):
        return Guard(question_id=q,question_type='information_extraction',question='PRIVATE',answer='PRIVATE',haystack_session_ids=ids,haystack_dates=['date']*2,haystack_sessions=[[Guard(role='user',content='text',images=[Guard(file=p,blip_caption='PRIVATE') for p in paths],has_answer=True)]+[Guard(role='assistant',content='text',images=[]) for _ in range(5)], [Guard(role='assistant',content='text',images=[]) for _ in range(6)]])
    a=make('a',['s1','s2'],['haystack_images/a.jpg','needle_images/b.jpg']); b=make('b',['s2','s3'],['haystack_images/c.jpg']); c=make('c',['s4','s5'],['haystack_images/c.jpg','needle_images/d.jpg']); d=make('d',['s6','s7'],['haystack_images/e.jpg','needle_images/f.jpg']);r,g,s=analyze([a,b,c,d]);check(s['structural_eligible']==3 and s['metadata_components_with_eligible_records']==2 and s['largest_component']==3,'Component bridge test');check(b'PRIVATE' not in canonical(r),'Private field leak')
    try:image_path('../bad.jpg')
    except ValueError:pass
    else:raise AssertionError('Unsafe path accepted')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'lock';h=write_dir(p,{'protocol.json':protocol()});check(h==verify_dir(p),'Manifest mismatch')
    return dict(status='step30b2_self_test_passed',synthetic_records=4,transitive_overlap_bridge_verified=True,qa_field_guard=True,path_validation=True,manifest_verified=True,model_calls=0)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['self-test','lock','inventory']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--archive',type=Path,default=Path.home()/'Downloads/step30b_strong_baselines_local_v1.zip');a=ap.parse_args()
    if a.action=='self-test':emit(selftest())
    elif a.action=='lock':emit(lock(a.root.resolve(),a.archive))
    else:emit(inventory(a.root.resolve()))
if __name__=='__main__':main()
