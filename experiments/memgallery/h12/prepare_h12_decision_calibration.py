#!/usr/bin/env python3
"""H12b.2a: lock a finite-cohort decision-calibration pilot before reward access.
Uses only remaining original-train sessions. No inference or evaluation QA.
The rank guarantee is marginal over a random split of a fixed eligible cohort,
not a claim about arbitrary future episodes or the full allocation lattice.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, itertools, json, math, sys, tempfile, zipfile
from fractions import Fraction
from pathlib import Path, PurePosixPath

BASE=Path('results/memgallery'); OUT=BASE/'h12_decision_calibration_pool_v1'
PILOT=BASE/'h11d_real_scale_pilot_v1'; PRIOR=BASE/'h12_structured_uncertainty_v1'
PILOT_SHA='05bdad53d4c18d93b0935e955ad2f50d2586bb7303167dc02b3e2902cd281f3b'
PILOT_MAN='a36c3922cc4f244771e4b41005687e373ad1b2a99bfb3e4946e5649f5b82cd61'
PILOT_SUM='7e0f299e24c83f3d54e30d6eeba977aaed60547331e86db11093d89405c7bb36'
PRIOR_MAN='712c7ca4c6899bd52c6080d9e0230278468a9844255040456bd93fd8caa6ea00'
PRIOR_SUM='c51a37483604e9b6497f14b2ba6ade7036be1eeb9bf35d6975f4eb6270bf2c9b'
H9_SUM='bb95aa36981eb8150645cda55a20abf69abbc02c5c8bcd471bef2956d4ce6766'
B2_SUM='fce5ec3ad16ba3dce2611df60cb55fb2ad75e5776708bbc4c5e0b7c581e59740'
B2_MAN='1d956f6d4662bf29c234060f0f039cf0a6c593ce64097f431ec62bc5e9f124ba'
SOLVER='881fc37c235eb52042ec0a70b2eef7150a57be1837750bb99d4d4c9dbe41cc31'
P='bamo-h12-decision-calibration-v1'; SEED='BAMO-H12B2-2026-12-04-v1'

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def load(p,h=None):
    b=Path(p).read_bytes();req(h is None or sha(b)==h,f'Hash mismatch: {p}');return json.loads(b)
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def module(name,p,h):
    req(digest(p)==h,f'Helper mismatch: {p}');s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def rank_threshold(scores,alpha=Fraction(1,10)):
    # Scores are bounded by 1. Return the vacuous bound when the rank is unavailable.
    req(all(math.isfinite(x) and 0<=x<=1 for x in scores),'Invalid scores')
    k=math.ceil((len(scores)+1)*(1-alpha))
    return (sorted(scores)[k-1] if k<=len(scores) else 1.0),k,k<=len(scores)

def nonconformity(c_pred,c_support,c_heldout):
    req(all(math.isfinite(x) and 0<=x<=1+1e-10 for x in (c_pred,c_support,c_heldout)),'Invalid certificate')
    c_pred,c_support,c_heldout=map(lambda x:min(1.,x),(c_pred,c_support,c_heldout))
    return dict(score=max(0.,c_heldout-c_pred),support_gap=c_support-c_pred,heldout_gap=c_heldout-c_support,
                decomposed_score=max(0.,c_support-c_pred)+max(0.,c_heldout-c_support))

def remaining(rows,used):
    req(len(rows)==15 and len(used)==3 and used<={r['episode_id'] for r in rows},'Prior cohort inventory mismatch')
    left=sorted((r for r in rows if r['episode_id'] not in used),key=lambda r:(r['images'],r['episode_id']))
    req(collections.Counter(r['images'] for r in left)=={3:3,4:1,5:2,6:1,7:2,8:3},'Unexpected remaining inventory')
    return [{**r,'episode_alias':f'h12ep{i:02d}'} for i,r in enumerate(left,1)]

def target_ids(epid,ids):
    req(len(ids)>=3 and len(set(ids))==len(ids),'Invalid image IDs')
    return sorted(sorted(ids,key=lambda x:(sha(f'{SEED}|{epid}|{x}'.encode()),x))[:2])

def candidate_family(hist,arms):
    imgs=hist['images'];m=len(imgs);c={r['allocation']:r['memory_bytes'] for r in arms};d='D'*m;l='L'*m;mm='M'*m
    req(len(c)==3**m and c[d]<=c[l]<=c[mm]==max(c.values()),'Invalid cost lattice')
    B=(c[l]+c[mm])//2
    def key(a):return tuple(im['levels'][s]['sha256'] for s,im in zip(a,imgs))
    def high(a):return sum(s=='M' and im['levels']['M']['sha256']!=im['levels']['L']['sha256'] for s,im in zip(a,imgs))
    # No target IDs or outcomes are used here. Two physically distinct M-containing configurations.
    pool=[a for a in c if c[a]<=B and high(a)>0 and key(a) not in (key(d),key(l))]
    req(key(d)!=key(l) and pool,'No distinct mixed-quality candidate: stop, no replacement')
    a=max(pool,key=lambda a:(high(a),sum(s!='D' for s in a),c[a],a))
    pool=[b for b in pool if key(b)!=key(a)];req(pool,'No second distinct mixed-quality candidate: stop, no replacement')
    b=max(pool,key=lambda b:(sum(x!=y for x,y in zip(key(a),key(b))),high(b),sum(s!='D' for s in b),c[b],b))
    family=sorted([d,l,a,b],key=lambda x:(c[x],x));req(len(set(map(key,family)))==4 and all(c[x]<=B for x in family),'Family mismatch')
    return dict(budget_bytes=B,all_D=d,all_L=l,candidates=[dict(allocation=x,memory_bytes=c[x]) for x in family],full_lattice_size=len(c),feasible_lattice_size=sum(x<=B for x in c.values()),scope='four fixed payload-distinct candidates only')

def design(selected,envelopes):
    return dict(protocol=P,selection_seed=SEED,cohort='All 12 previously unused eligible original-train sessions from pinned H7/B2/H11 inventory; session-disjoint, not scenario-heldout. No substitutions.',
        allocation='One budget per episode: floor((all-L bytes+all-M bytes)/2). Four candidates: all-D, all-L, M-containing max effective-M/retained/bytes/state; second maximizes payload Hamming distance from first then same tie keys. Costs and image encodings only. Full-lattice claims forbidden.',
        tasks='After family construction select two target image IDs by fixed SHA ranking, no reward or QA access. Two distinct evidence-first atomic facts per target, two fixed role-free slots; both pass independent review if available, then randomly assign one to support and one to heldout, before reward access. No repair or substitution after review; incomplete episodes excluded with counts before split. Same-model review must be labeled exploratory. Target panel is restricted to two targets; not all future queries.',
        split='After semantic gate and before any reward, use uniform random permutation (OS randomness, store full realized order); first 9 eligible episodes calibration, remaining test. At least 10 eligible required for a nontrivial 90% rank. If fewer, stop; no replacements, report failed gate. Keep split labels out of model/decision inputs; fixed execution order independent of split; no cal/test tuning.',
        policy=dict(primary='quality_residual',baselines=['box','target_only','all_L'],rho=.5,nominal='Uniform over two support probes, and separately two heldout probes.',envelope_source='Pinned H12b.1 H9-only fit; already falsified, treated only as conditional prediction.',quality_residual=envelopes,
                    decision='Observe 3 singleton anchors per support probe. On four candidates use pinned H12b.1 interval construction and H11d.1 min coupled certificate, ties first in cost/lexicographic order within 1e-10. Freeze decisions and conditional C_pred before non-anchor support or heldout rewards. all_L fixed baseline. Anchor inference may be outside deployment candidate family/budget; charge equally. No H12b.2 fitting or acquisition tuning.'),
        evaluation=dict(support='All four candidate rewards for two support probes after decision lock; reuse 2 all-D cells. Not used to change decisions.',heldout='All four candidate rewards for two separate heldout probes; no access before decision lock. C_S and C_T computed by exact coupled certificate of fully scored interval matrices at the fixed decision. If exact scores, equal true robust excess within four candidates; failed/uncertain remain [0,1] and counted. No missing reward dropped.',
                       primary_score='max(0,C_T(a)-C_pred(a)), one score per eligible episode for the primary frozen rule.',diagnostics='C_S-C_pred and C_T-C_S; positive-part sum sensitivity. Report exact vs interval labels, all baselines and coverage failures, threshold and vacuity. No test tuning or post-hoc method selection.',
                       calibration='9 calibration scores; alpha=0.1; k=ceil((n+1)*(1-alpha)); unavailable rank => 1. q=score order statistic. Bound min(1,C_pred+q). 90% marginal coverage for a uniformly selected heldout member under random split of fixed potential scores and no split-dependent execution. Not simultaneous coverage of all test episodes, not conditional coverage, not new-population or full-lattice guarantee.'),
        model=dict(name='qwen3.5:27b',digest='7653528ba5cba4dd8e19da24aaddc7f4d0b5ecd93571c0825dfd4137958ec06e',options=dict(temperature=0,seed=2026,num_ctx=8192,num_predict=512),think=False,stream=False,scoring='Atomic fact yes/no/uncertain, failed or context flagged [0,1], no retry; allocation/method blind; fixed role-independent evaluation order, log costs.'),
        limits=dict(episodes=len(selected),images=sum(r['images'] for r in selected),target_images=2*len(selected),annotation_slots=4*len(selected),support_probes=2*len(selected),heldout_probes=2*len(selected),candidate_arms=4*len(selected),anchor_calls_max=6*len(selected),extra_support_calls_max=6*len(selected),heldout_calls_max=8*len(selected),physical_calls_max=20*len(selected),reward_calls_authorized=0,model_calls_authorized=0),
        isolation='No target QA, validation/test, Step26D, or prior heldout rewards. Freeze later scoring/decision runner before inference. No guarantee for unobserved allocations or arbitrary future tasks.')

def prior_hashes(root,h):
    # H9 and B2 manifests exclude their own summary; verify both pinned summaries and all listed hashes.
    orig=set();sources={}
    for name,pin,mpin in [('h9_quality_pool_v1',H9_SUM,None),('h10b_quality_pool_v1',B2_SUM,B2_MAN)]:
        d=root/BASE/name;s=load(d/'summary.json',pin);m=load(d/'manifest.json',mpin or s['manifest_sha256']);req(digest(d/'manifest.json')==s['manifest_sha256'],'Manifest linkage')
        for rel,v in m.items():req(digest(h.local(d,rel))==v,'Prior quality pool mismatch '+rel)
        for rel in m:
            if rel.endswith('/history.json'):
                for im in load(d/rel)['images']:orig.add(im['sha256'])
        sources[name]=digest(d/'manifest.json')
    # H11 pool manifest includes summary.
    d=root/PILOT;h.verify_manifest(d,PILOT_MAN,PILOT_SUM)
    for ep in load(d/'summary.json')['episodes']:orig.update(ep['original_hashes'])
    sources['h11d_real_scale_pilot_v1']=PILOT_MAN
    return orig,sources

def inputs(root):
    h=module('h11_pilot_ref',root/'experiments/memgallery/h11/prepare_h11d_real_scale_pilot.py',PILOT_SHA)
    rows,selected,_=h.source_lock(root);h.verify_manifest(root/PILOT,PILOT_MAN,PILOT_SUM)
    old=load(root/PILOT/'selected_episodes.json');req(old==selected,'H11 selected cohort mismatch');left=remaining(rows,{r['episode_id'] for r in old})
    h.verify_manifest(root/PRIOR,PRIOR_MAN,PRIOR_SUM);s=load(root/PRIOR/'summary.json');req(s['status']=='structured_uncertainty_development_audit_complete','H12b.1 incomplete')
    env=load(root/PRIOR/'envelopes.json')['quality_residual'];req({tuple(r['group']):r['delta'] for r in env}=={('D',):[0.,0.],('L',):[-1.,1.],('M',):[-1.,0.]},'Envelope mismatch')
    split=load(root/BASE/'structural_audit/scenario_split.json',h.SPLIT);inv=load(root/BASE/'history_evaluation_cohort_v2/summary.json',h.H7_SUM)
    sources={r['scenario']+'.json':split['hashes'][r['scenario']+'.json'] for r in left};req(all(split['membership'][r['scenario']]=='train' for r in left) and all(inv['source_hashes'][k]==v for k,v in sources.items()),'Source isolation')
    req(digest(root/'experiments/memgallery/h11/benchmark_h11d_scalable_certificate.py')==SOLVER,'Solver pin')
    return h,left,env,sources

def packet(stage,selected,targets):
    ix=[];slots=[]
    with zipfile.ZipFile(stage/'evidence_annotation_packet.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for r in selected:
            ep=r['episode_alias'];hist=load(stage/ep/'history.json')
            for im in hist['images']:
                if im['image_id'] not in targets[ep]:continue
                aid=ep+'__'+im['image_id'];asset='images/'+aid+Path(im['asset']).suffix;raw=(stage/ep/im['asset']).read_bytes();req(sha(raw)==im['sha256'],'Image hash')
                z.writestr(asset,raw);ix.append(dict(annotation_id=aid,asset=asset,sha256=im['sha256'],dimensions=im['original_dimensions']))
                for j in (1,2):slots.append(dict(annotation_id=aid,slot=j,status='',visible_fact='',evidence_location='',question='',reference_answer='',scoring_key=[]))
        z.writestr('image_index.json',json.dumps(ix,indent=2));z.writestr('annotation_template.json',json.dumps(slots,indent=2));z.writestr('instructions.txt','For each image write two distinct directly observable atomic visual facts, each with a separate non-overlapping question, answer, and evidence location. No other history, allocation, role, reward or QA is available. Both slots must pass semantic review; use ABSTAIN otherwise. No role assignment until review lock; no revision or replacement after lock. Record annotator/reviewer independence and labor.\n')
    req(len(ix)==24 and len(slots)==48,'Annotation packet size')

def run(root,command):
    h,selected,env,sources=inputs(root);p=design(selected,env)
    if command=='plan':print(json.dumps(dict(status='metadata_plan_only',episodes=selected,limits=p['limits'],sources=sources),indent=2));return
    out=root/OUT;req(not out.exists(),'Output exists; preserve lock or verify');prior,prior_pins=prior_hashes(root,h)
    h9=h.load_module('h9_h12_ref',root/'experiments/memgallery/h9/prepare_h9_quality_pool.py',h.H9_SHA);h7,h8=h9.helpers(root/'experiments/memgallery/h8')
    docs={name:load(root/'data/memgallery/data/dialog'/name,v) for name,v in sources.items()}
    from huggingface_hub import hf_hub_download
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'pool';stage.mkdir();records=[];paths=set();targets={};families={};allhash=[]
        for r in selected:
            ep,_=h8.extract(docs[r['scenario']+'.json'],r);alias=r['episode_alias'];req(ep['episode_alias']==alias and len(ep['rounds'])==r['rounds'] and len(ep['images'])==r['images'],'Extraction mismatch');data={}
            for im in ep['images']:
                path=im['source_path'];parts=PurePosixPath(path).parts;req(parts[:2]==('data','image') and r['scenario'] in parts and path not in paths,'Invalid/duplicate source path');paths.add(path)
                raw=Path(hf_hub_download(repo_id=h9.REPO,repo_type='dataset',revision=h9.REVISION,filename=path)).read_bytes();cached=h.local(root/'data/memgallery',path)
                if cached.exists():req(cached.is_file() and cached.read_bytes()==raw,'Local image differs from pinned source')
                data[im['image_id']]=raw
            row=h.build_episode(ep,alias,data,stage/alias,h9,h7);records.append(row);allhash.extend(row['original_hashes']);hist=load(stage/alias/'history.json')
            families[alias]=candidate_family(hist,load(stage/alias/'allocations.json'));targets[alias]=target_ids(r['episode_id'],[im['image_id'] for im in hist['images']]);print(alias,families[alias]['budget_bytes'],[x['allocation'] for x in families[alias]['candidates']],flush=True)
        req(len(allhash)==67,'Unexpected image total');duplicates=sorted(k for k,v in collections.Counter(allhash).items() if v>1);overlap=sorted(set(allhash)&prior)
        for n,v in [('selected_episodes.json',selected),('design_protocol.json',p),('candidate_families.json',families),('target_panel_private.json',targets)]:dump(stage/n,v)
        packet(stage,selected,targets)
        summary=dict(protocol=P,status='evidence_packet_ready' if not (duplicates or overlap) else 'duplicate_content_gate_failed',episodes=records,limits=p['limits'],sources=sources,prior_quality_pool_manifest_sha256=prior_pins,h12b1_manifest_sha256=PRIOR_MAN,h11_pool_manifest_sha256=PILOT_MAN,script_sha256=digest(Path(__file__)),packet_sha256=digest(stage/'evidence_annotation_packet.zip'),duplicate_original_hashes_within_cohort=duplicates,original_hash_overlap_h9_b2_h11=overlap,scope='Session disjoint; exact original content checked against H9, B2, H11 only; no semantic independence claim. No reward authorization. Split not yet drawn.',raw_dialogue_files_opened=len(docs),target_qa_fields_used=0,validation_test_dialogue_files_opened=0,model_calls=0,reward_calls_authorized=0,context_certified=False)
        dump(stage/'summary.json',summary);dump(stage/'manifest.json',{f.relative_to(stage).as_posix():digest(f) for f in sorted(stage.rglob('*')) if f.is_file()});stage.rename(out)
    print(json.dumps(summary,indent=2))

def self_test(root,reference_dir=None):
    # Exact random-split rank verification for every calibration subset and heldout member.
    for n in (10,11,12):
        scores=[i/(n-1) for i in range(n)];tot=miss=0
        for cal in itertools.combinations(range(n),9):
            t,k,ok=rank_threshold([scores[i] for i in cal]);req(k==9 and ok,'Rank')
            for j in set(range(n))-set(cal):tot+=1;miss+=scores[j]>t
        req(Fraction(miss,tot)==Fraction(1,10),'Finite split rank failure')
    req(rank_threshold([0.]*8)==(1.,9,False),'Small-n fallback');req(nonconformity(.25,.5,.75)['score']==.5,'Score');req(nonconformity(.5,.2,.6)['decomposed_score']>=nonconformity(.5,.2,.6)['score'],'Decomposition')
    rows=[dict(episode_id=f'S::D{i}',images=m) for i,m in enumerate([3]*4+[4]+[5]*3+[6]+[7]*3+[8]*3)];used={'S::D0','S::D5','S::D9'};left=remaining(rows,used);req(len(left)==12 and sum(r['images'] for r in left)==67,'Remaining inventory')
    for m in range(3,9):
        imgs=[dict(image_id=f'i{i:03d}',levels={s:dict(sha256=None if s=='D' else f'{i}{s}') for s in 'DLM'}) for i in range(1,m+1)];arms=[dict(allocation=''.join(a),memory_bytes=100+sum({'D':0,'L':i+2,'M':5*(i+2)}[s] for i,s in enumerate(a))) for a in itertools.product('DLM',repeat=m)];hist=dict(images=imgs);f=candidate_family(hist,arms);req(f==candidate_family(hist,arms[::-1]) and len(f['candidates'])==4,'Candidate invariance');ids=[i['image_id'] for i in imgs];req(target_ids('s',ids)==target_ids('s',ids[::-1]),'Target rank')
    # Exercise exact previous encoder and renderer on a synthetic 3-image episode; no repository data read.
    ref=Path(reference_dir) if reference_dir else root/'experiments/memgallery/h9';pilot=Path(__file__).with_name('prepare_h11d_real_scale_pilot.py') if reference_dir else root/'experiments/memgallery/h11/prepare_h11d_real_scale_pilot.py';h=module('pilot_test',pilot,PILOT_SHA);h9=h.load_module('h9_test',ref/'prepare_h9_quality_pool.py',h.H9_SHA)
    h7=h.load_module('h7_test',ref/'prepare_h7_allocation_pools.py',h9.H7_HELPER_SHA) if reference_dir else h9.helpers(root/'experiments/memgallery/h8')[0]
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        ids=['i001','i002','i003'];rounds=[dict(round_id=f'r{i:03d}',user='user',assistant='answer',image_ids=[iid]) for i,iid in enumerate(ids,1)];ep=dict(episode_alias='test',rounds=rounds,images=[dict(image_id=iid,round_ids=[r['round_id']]) for iid,r in zip(ids,rounds)]);data={}
        for i,iid in enumerate(ids):
            b=io.BytesIO();Image.new('RGB',(800,400),(20+i*50,100,150)).save(b,format='PNG');data[iid]=b.getvalue()
        d=Path(tmp)/'ep';h.build_episode(ep,'test',data,d,h9,h7);f=candidate_family(load(d/'history.json'),load(d/'allocations.json'));req(len(f['candidates'])==4,'Encoded family')
    print('H12b.2a self-test passed: exhaustive 10/11/12-episode rank coverage, small-n fallback, score decomposition, cohort exclusion, deterministic 3..8-image families, target ranking, pinned encoder/renderer. No inference.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['self-test','plan','run','verify']);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--reference-dir',type=Path);a=ap.parse_args();root=a.root.resolve()
    if a.command=='self-test':self_test(root,a.reference_dir)
    elif a.command=='verify':
        d=root/OUT;m=load(d/'manifest.json');req(m=={p.relative_to(d).as_posix():digest(p) for p in d.rglob('*') if p.is_file() and p.relative_to(d).as_posix()!='manifest.json'},'Pool manifest mismatch');print(json.dumps(load(d/'summary.json'),indent=2))
    else:run(root,a.command)
if __name__=='__main__':main()
